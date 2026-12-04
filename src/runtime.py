from dataclasses import asdict
from datetime import timedelta
import contextlib
import os
import socket
import threading
import time
import traceback
import numpy as np
import torch
import torch.distributed as dist
import nvshmem.core
import cuda.bindings.driver as cuda
from cuda.core import Device
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.typing import Int32

from config import (
    REQUIRED_COMPUTE_CAPABILITY,
    REQUIRED_DEVICE_NAME_TOKEN,
    ProjectionConfig,
)
from kernel import FusedProjectionKernel, cta_count
from symmetric import ProjectionBuffers, make_cute_ptr

_BARRIER_TIMEOUT = timedelta(seconds=900)
_DEVICE_WAIT_TIMEOUT_SECONDS = 600.0
_DEVICE_POLL_SECONDS = 0.05
_ALIGN_BYTES = 16
_NVSHMEM_LOCK = threading.RLock()
_NVSHMEM_STATE = {"users": 0, "rank": None, "world_size": None}
_CPU_GROUPS: dict[tuple[int, ...], dict] = {}


def _acquire_cpu_group(ranks: tuple[int, ...]) -> dist.ProcessGroup:
    with _NVSHMEM_LOCK:
        entry = _CPU_GROUPS.get(ranks)
        if entry is not None:
            entry["users"] += 1
            return entry["group"]
        if ranks == tuple(range(dist.get_world_size())):
            pg = dist.new_group(backend="gloo")
        else:
            pg = dist.new_group(ranks=list(ranks), backend="gloo")
        _CPU_GROUPS[ranks] = {"group": pg, "users": 1}
        return pg


def _describe_operand(tensor: torch.Tensor, device: torch.device) -> dict:
    """Rank-invariant operand metadata verified across peers during prepare."""
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device_type": tensor.device.type,
        "on_owned_device": tensor.device == device,
        "contiguous": bool(tensor.is_contiguous()),
    }


def _check_aligned(tensor: torch.Tensor, name: str) -> None:
    offset = int(tensor.data_ptr()) % _ALIGN_BYTES
    if offset:
        raise ValueError(
            f"{name} must start at a {_ALIGN_BYTES}-byte aligned address, "
            f"got data_ptr % {_ALIGN_BYTES} == {offset}"
        )


class NvlsFusedProjection:
    """Owns the distributed context, symmetric workspace and compiled kernel."""

    def __init__(
        self,
        config: ProjectionConfig = ProjectionConfig(),
        *,
        group: dist.ProcessGroup | None = None,
    ) -> None:
        config.validate_kernel()
        self.config = config
        self.rank: int | None = None
        self.local_rank: int | None = None
        self.world_size: int | None = None
        self.device: torch.device | None = None
        self.device_name: str | None = None
        self.compute_capability: tuple[int, int] | None = None
        self.compile_time_s: float | None = None
        self.num_stages_ab: int | None = None
        self.threads_per_cta: int | None = None
        self._group = group
        self._cpu_group: dist.ProcessGroup | None = None
        self._cpu_group_key: tuple[int, ...] | None = None
        self._owns_process_group = False
        self._nvshmem_ready = False
        self._closed = False
        self._buffers: ProjectionBuffers | None = None
        self._local_out: torch.Tensor | None = None
        self._compiled = None
        self._max_active_clusters: int | None = None
        self._partial_ptr = None
        self._partial_mc_ptr = None
        self._out_ptr = None
        self._out_mc_ptr = None
        self._flags_ptr = None
        self._flags_mc_ptr = None
        self._last_stream: torch.cuda.Stream | None = None
        self._launch_lock = threading.RLock()
        self._capture_lock = threading.Lock()
        self._capture_count = 0

        try:
            self._init_process_group()
            self._validate_hardware()
            self._init_nvshmem()
        except BaseException:
            self._abandon_bringup()
            raise

    def _init_process_group(self) -> None:
        if self._group is not None:
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError(
                    "an initialized torch.distributed process group is required"
                )
            self.rank = int(dist.get_rank(self._group))
            self.world_size = int(dist.get_world_size(self._group))
            self.local_rank = (
                int(os.environ["LOCAL_RANK"])
                if "LOCAL_RANK" in os.environ
                else int(torch.cuda.current_device())
            )
            self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.device)
            ranks = tuple(dist.get_process_group_ranks(self._group))
            self._cpu_group_key = ranks
            self._cpu_group = _acquire_cpu_group(ranks)
            return

        for var in ("LOCAL_RANK", "RANK", "WORLD_SIZE"):
            if var not in os.environ:
                raise RuntimeError(
                    f"{var} is not set; pass an explicit group or launch with torchrun"
                )
        self.local_rank = int(os.environ["LOCAL_RANK"])
        self.rank = int(os.environ["RANK"])
        self.world_size = int(os.environ["WORLD_SIZE"])
        self.device = torch.device("cuda", self.local_rank)
        torch.cuda.set_device(self.device)
        if not dist.is_initialized():
            dist.init_process_group(backend="cpu:gloo,cuda:nccl")
            self._owns_process_group = True
        if dist.get_world_size() != self.world_size:
            raise RuntimeError(
                f"process group reports world_size={dist.get_world_size()} but "
                f"WORLD_SIZE={self.world_size}"
            )
        ranks = tuple(range(self.world_size))
        self._cpu_group_key = ranks
        self._cpu_group = _acquire_cpu_group(ranks)

    def _validate_hardware(self) -> None:
        if self.world_size < 2:
            raise RuntimeError(
                f"fused projection requires at least two ranks, got {self.world_size}"
            )
        visible = torch.cuda.device_count()
        if self.local_rank >= visible:
            raise RuntimeError(
                f"local_rank={self.local_rank} exceeds {visible} visible CUDA devices"
            )
        disabled = [
            name
            for name in ("NVSHMEM_DISABLE_NVLS", "NVSHMEM_DISABLE_CUDA_VMM")
            if os.environ.get(name, "").lower() not in ("", "0", "false")
        ]
        if disabled:
            raise RuntimeError(
                f"{', '.join(disabled)} disables the multicast or symmetric-memory "
                "path this kernel requires"
            )
        multicast_status, multicast_supported = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED,
            self.local_rank,
        )
        if multicast_status != cuda.CUresult.CUDA_SUCCESS or not multicast_supported:
            raise RuntimeError(
                f"device {self.local_rank} does not report multicast support "
                f"(status={multicast_status}, supported={multicast_supported})"
            )
        capability = torch.cuda.get_device_capability(self.device)
        if capability != REQUIRED_COMPUTE_CAPABILITY:
            raise RuntimeError(
                f"device {self.local_rank} has compute capability {capability}; "
                f"this kernel targets {REQUIRED_COMPUTE_CAPABILITY} (sm_90a) only"
            )
        device_name = torch.cuda.get_device_name(self.device)
        if REQUIRED_DEVICE_NAME_TOKEN not in device_name:
            raise RuntimeError(
                f"device {self.local_rank} is {device_name!r}, expected {REQUIRED_DEVICE_NAME_TOKEN}"
            )

        peer_info = [None] * self.world_size
        dist.all_gather_object(
            peer_info,
            (socket.gethostname(), self.local_rank),
            group=self._cpu_group,
        )
        local_host = socket.gethostname()
        for peer_rank, (peer_host, peer_dev) in enumerate(peer_info):
            if peer_rank == self.rank:
                continue
            if peer_host != local_host:
                raise RuntimeError(
                    f"rank {self.rank} on {local_host} cannot reach rank {peer_rank} "
                    f"on {peer_host}; NVLS multicast is intra-node"
                )
            if not torch.cuda.can_device_access_peer(self.device, peer_dev):
                raise RuntimeError(
                    f"device {self.local_rank} cannot reach rank {peer_rank}'s device "
                    f"{peer_dev} over peer-to-peer; NVLink is required"
                )
        self.device_name = device_name
        self.compute_capability = capability

    def _init_nvshmem(self) -> None:
        with _NVSHMEM_LOCK:
            if _NVSHMEM_STATE["users"]:
                if (
                    _NVSHMEM_STATE["rank"] != self.rank
                    or _NVSHMEM_STATE["world_size"] != self.world_size
                ):
                    raise RuntimeError(
                        "NVSHMEM is already initialised for rank "
                        f"{_NVSHMEM_STATE['rank']}/{_NVSHMEM_STATE['world_size']}, "
                        f"not {self.rank}/{self.world_size}"
                    )
                _NVSHMEM_STATE["users"] += 1
                self._nvshmem_ready = True
                return

            dev = Device(self.local_rank)
            dev.set_current()
            uid = nvshmem.core.get_unique_id(empty=(self.rank != 0))
            uid_bytes = uid._data.view(np.uint8).copy()
            uid_tensor = torch.from_numpy(uid_bytes)
            src_global_rank = dist.get_global_rank(self._cpu_group, 0)
            dist.broadcast(uid_tensor, src=src_global_rank, group=self._cpu_group)
            dist.barrier(group=self._cpu_group)
            uid._data[:] = uid_tensor.numpy().view(uid._data.dtype)
            nvshmem.core.init(
                device=dev,
                uid=uid,
                rank=self.rank,
                nranks=self.world_size,
                initializer_method="uid",
            )
            _NVSHMEM_STATE.update(
                users=1, rank=self.rank, world_size=self.world_size
            )
            self._nvshmem_ready = True

    def _release_nvshmem(self) -> None:
        with _NVSHMEM_LOCK:
            if not self._nvshmem_ready:
                return
            self._nvshmem_ready = False
            if _NVSHMEM_STATE["users"] <= 0:
                return
            _NVSHMEM_STATE["users"] -= 1
            if _NVSHMEM_STATE["users"] == 0:
                try:
                    nvshmem.core.finalize()
                finally:
                    _NVSHMEM_STATE["rank"] = None
                    _NVSHMEM_STATE["world_size"] = None

    def _validate_operands(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        row_limit: int | None,
    ) -> tuple[int, int, int, int]:
        if a.dim() != 2 or b.dim() != 2:
            raise ValueError(
                f"A and B must be 2-D, got {tuple(a.shape)} and {tuple(b.shape)}"
            )
        m, k_shard = int(a.shape[0]), int(a.shape[1])
        n, b_k = int(b.shape[0]), int(b.shape[1])
        if b_k != k_shard:
            raise ValueError(
                f"A and B disagree on K shard: {tuple(a.shape)} versus {tuple(b.shape)}"
            )
        effective_rows = m if row_limit is None else int(row_limit)
        if not 1 <= effective_rows <= m:
            raise ValueError(
                f"row_limit={effective_rows} must be between 1 and {m}"
            )
        self.config.validate_problem(
            m=effective_rows, n=n, k_shard=k_shard, num_ranks=self.world_size
        )

        if scale_a.dim() != 1 or int(scale_a.shape[0]) not in (m, effective_rows):
            raise ValueError(
                f"scale_a must have shape ({m},) or ({effective_rows},), "
                f"got {tuple(scale_a.shape)}"
            )
        if tuple(scale_b.shape) != (n,):
            raise ValueError(
                f"scale_b must have shape ({n},), got {tuple(scale_b.shape)}"
            )

        for name, tensor, dtype in (
            ("a", a, torch.float8_e4m3fn),
            ("b", b, torch.float8_e4m3fn),
            ("scale_a", scale_a, torch.float32),
            ("scale_b", scale_b, torch.float32),
        ):
            if tensor.dtype != dtype:
                raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
            if tensor.device != self.device:
                raise ValueError(
                    f"{name} is on {tensor.device}, expected {self.device}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
        for name, tensor in (("a", a), ("b", b), ("scale_b", scale_b)):
            _check_aligned(tensor, name)

        return m, n, k_shard, effective_rows

    def _agree_on_problem(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        row_limit: int | None,
        max_m: int | None,
    ) -> tuple[int, int, int, int, int]:
        local = {
            "operands": {
                "a": _describe_operand(a, self.device),
                "b": _describe_operand(b, self.device),
                "scale_a": _describe_operand(scale_a, self.device),
                "scale_b": _describe_operand(scale_b, self.device),
            },
            "config": asdict(self.config),
            "row_limit": row_limit,
            "max_m": max_m,
            "error": None,
        }
        parsed: tuple[int, int, int, int] | None = None
        capacity_m = 0
        try:
            parsed = self._validate_operands(a, b, scale_a, scale_b, row_limit)
            _, _, _, effective_rows = parsed
            capacity_m = effective_rows if max_m is None else int(max_m)
            if capacity_m < effective_rows:
                raise ValueError(
                    f"max_m={capacity_m} must be at least row_limit={effective_rows}"
                )
            local["row_limit"] = effective_rows
            local["max_m"] = capacity_m
        except Exception as error:
            local["error"] = f"{type(error).__name__}: {error}"

        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, local, group=self._cpu_group)
        rejections = [
            (rank, (item or {}).get("error") or "no descriptor returned")
            for rank, item in enumerate(gathered)
            if item is None or item["error"]
        ]
        if rejections:
            raise RuntimeError(
                "operand validation failed on rank(s) "
                + "; ".join(f"{rank}: {detail}" for rank, detail in rejections)
            )
        mismatched = [
            rank
            for rank, item in enumerate(gathered)
            if item["operands"] != local["operands"]
            or item["config"] != local["config"]
            or item["row_limit"] != local["row_limit"]
            or item["max_m"] != local["max_m"]
        ]
        if mismatched:
            raise RuntimeError(
                f"rank {self.rank} problem disagrees with rank(s) {mismatched}: "
                f"operands={local['operands']} config={local['config']}"
            )
        assert parsed is not None
        return (*parsed, capacity_m)

    def _collective_barrier(self) -> None:
        if self._cpu_group is None:
            dist.barrier()
            return
        dist.monitored_barrier(
            group=self._cpu_group, timeout=_BARRIER_TIMEOUT, wait_all_ranks=True
        )

    def _device_is_poisoned(self) -> bool:
        if self.device is None:
            return False
        try:
            probe = torch.cuda.Event()
            probe.record(torch.cuda.current_stream(self.device))
            probe.query()
        except BaseException:
            return True
        return False

    def prepare(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        row_limit: int | None = None,
        *,
        max_m: int | None = None,
    ) -> None:
        """Allocate capacity-sized symmetric buffers and compile the kernel once."""
        self._require_open()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "prepare() allocates and synchronises, so it cannot run inside a "
                "CUDA Graph capture"
            )
        with self._launch_lock:
            m, n, k_shard, effective_rows, capacity_m = self._agree_on_problem(
                a, b, scale_a, scale_b, row_limit, max_m
            )
            if (
                self._buffers is not None
                and self._compiled is not None
                and self._buffers.can_serve(capacity_m, n)
            ):
                return

            with self._capture_lock:
                live_captures = self._capture_count
            if live_captures:
                raise RuntimeError(
                    f"{live_captures} captured graph(s) still reference the active "
                    "symmetric workspace; close them before resizing"
                )

            torch.cuda.synchronize(self.device)
            self._collective_barrier()
            self._teardown_binding(keep_compiled=True)

            if self._max_active_clusters is None:
                local_clusters = int(
                    utils.HardwareInfo(device_id=self.local_rank).get_max_active_clusters(
                        self.config.cluster_size
                    )
                )
                cluster_limits = [None] * self.world_size
                dist.all_gather_object(
                    cluster_limits, local_clusters, group=self._cpu_group
                )
                if any(value != local_clusters for value in cluster_limits):
                    raise RuntimeError(
                        "ranks disagree on max_active_clusters: "
                        + ", ".join(
                            f"rank {r}={v}" for r, v in enumerate(cluster_limits)
                        )
                    )
                self._max_active_clusters = local_clusters

            max_exit_ctas = self._max_active_clusters * self.config.cluster_size
            allocation_error = None
            try:
                self._buffers = ProjectionBuffers(
                    self.config,
                    max_m=capacity_m,
                    n=n,
                    max_exit_ctas=max_exit_ctas,
                )
                if self.config.reduction_mode == "one_shot":
                    self._local_out = torch.empty(
                        (self._buffers.max_padded_rows, n),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
            except BaseException:
                allocation_error = traceback.format_exc()[-4000:]

            statuses = [None] * self.world_size
            dist.all_gather_object(statuses, allocation_error, group=self._cpu_group)
            failures = [
                f"rank {r}: {detail}" for r, detail in enumerate(statuses) if detail
            ]
            if failures:
                torch.cuda.synchronize(self.device)
                self._teardown_binding(keep_compiled=True)
                raise RuntimeError(
                    "symmetric buffer allocation failed on " + "; ".join(failures)
                )

            torch.cuda.synchronize(self.device)
            self._collective_barrier()

            partial_cute_dtype = (
                cutlass.BFloat16
                if self.config.reduction_payload == "bf16x2"
                else cutlass.Float32
            )
            self._partial_ptr = make_cute_ptr(
                self._buffers.slab.local, partial_cute_dtype
            )
            self._partial_mc_ptr = make_cute_ptr(
                self._buffers.slab.multicast, partial_cute_dtype
            )
            self._flags_ptr = make_cute_ptr(self._buffers.flags.local, cutlass.Int32)
            self._flags_mc_ptr = make_cute_ptr(
                self._buffers.flags.multicast, cutlass.Int32
            )
            if self._buffers.out is not None:
                self._out_ptr = make_cute_ptr(
                    self._buffers.out.local, cutlass.BFloat16
                )
                self._out_mc_ptr = make_cute_ptr(
                    self._buffers.out.multicast, cutlass.BFloat16
                )
            else:
                self._out_ptr = make_cute_ptr(self._local_out, cutlass.BFloat16)
                self._out_mc_ptr = self._out_ptr

            cu_stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
            a_ptr = make_cute_ptr(a, cutlass.Float8E4M3FN)
            b_ptr = make_cute_ptr(b, cutlass.Float8E4M3FN)
            scale_a_ptr = make_cute_ptr(scale_a, cutlass.Float32, assumed_align=4)
            scale_b_ptr = make_cute_ptr(scale_b, cutlass.Float32)

            if self._compiled is None:
                kernel = FusedProjectionKernel(self.config)
                compile_started = time.monotonic()
                compile_error = None
                try:
                    self._compiled = cute.compile(
                        kernel,
                        a_ptr,
                        b_ptr,
                        scale_a_ptr,
                        scale_b_ptr,
                        self._partial_ptr,
                        self._partial_mc_ptr,
                        self._out_ptr,
                        self._out_mc_ptr,
                        self._flags_ptr,
                        self._flags_mc_ptr,
                        Int32(n),
                        Int32(k_shard),
                        Int32(effective_rows),
                        Int32(self._buffers.max_tiles),
                        self._max_active_clusters,
                        self.rank,
                        self.world_size,
                        cu_stream,
                    )
                except BaseException:
                    compile_error = traceback.format_exc()[-4000:]

                statuses = [None] * self.world_size
                dist.all_gather_object(statuses, compile_error, group=self._cpu_group)
                failures = [
                    f"rank {r}: {detail}" for r, detail in enumerate(statuses) if detail
                ]
                if failures:
                    self._teardown_binding(keep_compiled=False)
                    raise RuntimeError(
                        "kernel compilation failed on " + "; ".join(failures)
                    )
                self.compile_time_s = time.monotonic() - compile_started
                self.num_stages_ab = kernel.num_stages_ab
                self.threads_per_cta = kernel.threads_per_cta

            self._collective_barrier()
            warmup_error = None
            try:
                self._compiled(
                    a_ptr,
                    b_ptr,
                    scale_a_ptr,
                    scale_b_ptr,
                    self._partial_ptr,
                    self._partial_mc_ptr,
                    self._out_ptr,
                    self._out_mc_ptr,
                    self._flags_ptr,
                    self._flags_mc_ptr,
                    Int32(n),
                    Int32(k_shard),
                    Int32(effective_rows),
                    Int32(self._buffers.max_tiles),
                    cu_stream,
                )
                self._wait_for_launch("warmup fused launch")
            except BaseException:
                warmup_error = traceback.format_exc()[-4000:]

            statuses = [None] * self.world_size
            dist.all_gather_object(statuses, warmup_error, group=self._cpu_group)
            failures = [
                f"rank {r}: {detail}" for r, detail in enumerate(statuses) if detail
            ]
            if failures:
                self._teardown_binding(keep_compiled=True)
                raise RuntimeError(
                    "warmup fused launch failed on " + "; ".join(failures)
                )
            self._last_stream = torch.cuda.current_stream(self.device)

    def run(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        row_limit: int | None = None,
    ) -> torch.Tensor:
        """Launch the fused projection on the current stream with zero host sync."""
        self._require_open()
        with self._launch_lock:
            if self._buffers is None or self._compiled is None:
                raise RuntimeError(
                    "projection is not prepared; call prepare(a, b, scale_a, scale_b) "
                    "outside CUDA Graph capture first"
                )
            m, n, k_shard, effective_rows = self._validate_operands(
                a, b, scale_a, scale_b, row_limit
            )
            if not self._buffers.can_serve(effective_rows, n):
                raise RuntimeError(
                    f"workspace has capacity max_m={self._buffers.max_m}, n={self._buffers.n}, "
                    f"cannot serve rows={effective_rows}, n={n}; re-run prepare()"
                )

            if self.config.reduction_mode == "two_shot":
                symm_out = self._buffers.out.local[:effective_rows]
                if out is not None:
                    if (
                        out.device != self.device
                        or out.dtype != torch.bfloat16
                        or tuple(out.shape) != (effective_rows, n)
                        or not out.is_contiguous()
                        or out.data_ptr() != symm_out.data_ptr()
                    ):
                        raise ValueError(
                            "two_shot mode writes directly into its symmetric output "
                            "buffer; omit out or pass the prepared symmetric slice"
                        )
                out_ptr = self._out_ptr
                out_mc_ptr = self._out_mc_ptr
                result = symm_out
            else:
                if out is not None:
                    if out.dtype != torch.bfloat16:
                        raise TypeError(f"out must be torch.bfloat16, got {out.dtype}")
                    if out.device != self.device:
                        raise ValueError(
                            f"out is on {out.device}, expected {self.device}"
                        )
                    if tuple(out.shape) != (effective_rows, n) or not out.is_contiguous():
                        raise ValueError(
                            f"out must be contiguous with shape ({effective_rows}, {n}), "
                            f"got {tuple(out.shape)}"
                        )
                    _check_aligned(out, "out")
                    out_ptr = make_cute_ptr(out, cutlass.BFloat16)
                    result = out
                else:
                    out_ptr = self._out_ptr
                    result = self._local_out[:effective_rows]
                out_mc_ptr = out_ptr

            current_stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing:
                if self._last_stream is not None and current_stream != self._last_stream:
                    current_stream.wait_stream(self._last_stream)
                self._last_stream = current_stream

            self._compiled(
                make_cute_ptr(a, cutlass.Float8E4M3FN),
                make_cute_ptr(b, cutlass.Float8E4M3FN),
                make_cute_ptr(scale_a, cutlass.Float32, assumed_align=4),
                make_cute_ptr(scale_b, cutlass.Float32),
                self._partial_ptr,
                self._partial_mc_ptr,
                out_ptr,
                out_mc_ptr,
                self._flags_ptr,
                self._flags_mc_ptr,
                Int32(n),
                Int32(k_shard),
                Int32(effective_rows),
                Int32(self._buffers.max_tiles),
                cuda.CUstream(current_stream.cuda_stream),
            )
            return result

    def max_cta_count(self, m: int, n: int) -> int:
        if self._max_active_clusters is None:
            raise RuntimeError("prepare() must run before querying cta_count")
        return cta_count(self.config, m, n, self._max_active_clusters)

    def _wait_for_launch(self, label: str) -> None:
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(self.device))
        started = time.monotonic()
        while not done.query():
            if time.monotonic() - started > _DEVICE_WAIT_TIMEOUT_SECONDS:
                raise RuntimeError(
                    f"{label} exceeded {_DEVICE_WAIT_TIMEOUT_SECONDS:.0f}s on rank "
                    f"{self.rank}; the kernel stalled on a peer or barrier"
                )
            time.sleep(_DEVICE_POLL_SECONDS)
        torch.cuda.synchronize(self.device)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("this projection has been closed")

    def _release_cpu_group(self) -> None:
        if self._cpu_group is None:
            return
        pg = self._cpu_group
        key = self._cpu_group_key
        self._cpu_group = None
        self._cpu_group_key = None
        with _NVSHMEM_LOCK:
            if key is not None and key in _CPU_GROUPS:
                entry = _CPU_GROUPS[key]
                entry["users"] -= 1
                if entry["users"] > 0:
                    return
                _CPU_GROUPS.pop(key, None)
        dist.destroy_process_group(pg)

    def _abandon_bringup(self) -> None:
        self._closed = True
        rank = self.rank if self.rank is not None else "?"
        if self._nvshmem_ready:
            try:
                self._release_nvshmem()
            except BaseException as error:
                print(
                    f"[bringup] rank={rank} nvshmem finalize failed: "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )
        if dist.is_initialized():
            if self._cpu_group is not None:
                try:
                    self._release_cpu_group()
                except BaseException as error:
                    print(
                        f"[bringup] rank={rank} rendezvous group destroy failed: "
                        f"{type(error).__name__}: {error}",
                        flush=True,
                    )
            if self._owns_process_group:
                try:
                    dist.destroy_process_group()
                except BaseException as error:
                    print(
                        f"[bringup] rank={rank} process group destroy failed: "
                        f"{type(error).__name__}: {error}",
                        flush=True,
                    )
                self._owns_process_group = False

    def _teardown_binding(self, *, keep_compiled: bool = False) -> None:
        if self._device_is_poisoned():
            print(
                f"[teardown] rank={self.rank} sticky CUDA error detected; "
                "leaving symmetric buffers to the driver to preserve failure context",
                flush=True,
            )
            self._buffers = None
        if self._buffers is not None:
            self._buffers.free()
            self._buffers = None
        self._local_out = None
        self._partial_ptr = None
        self._partial_mc_ptr = None
        self._out_ptr = None
        self._out_mc_ptr = None
        self._flags_ptr = None
        self._flags_mc_ptr = None
        self._last_stream = None
        if not keep_compiled:
            self._compiled = None
            self.compile_time_s = None
            self.num_stages_ab = None
            self.threads_per_cta = None

    def _register_capture(self) -> None:
        with self._capture_lock:
            self._capture_count += 1

    def _unregister_capture(self) -> None:
        with self._capture_lock:
            self._capture_count = max(0, self._capture_count - 1)

    def _agree_on_capture(self, error: BaseException | None) -> None:
        local = None if error is None else f"{type(error).__name__}: {error}"
        gathered = [None] * self.world_size
        dist.all_gather_object(gathered, local, group=self._cpu_group)
        failures = [
            f"rank {r}: {detail}" for r, detail in enumerate(gathered) if detail
        ]
        if failures:
            raise RuntimeError("CUDA Graph capture failed on " + "; ".join(failures))

    @contextlib.contextmanager
    def replay_guard(self):
        with self._launch_lock:
            stream = torch.cuda.current_stream(self.device)
            if self._last_stream is not None and stream != self._last_stream:
                stream.wait_stream(self._last_stream)
            try:
                yield
            finally:
                self._last_stream = stream

    def close(self) -> None:
        with self._launch_lock:
            if self._closed:
                return
            with self._capture_lock:
                live_captures = self._capture_count
            if live_captures:
                raise RuntimeError(
                    f"{live_captures} captured graph(s) still reference this "
                    "projection; close them before closing it"
                )
            self._closed = True
            errors: list[BaseException] = []
            rank = self.rank if self.rank is not None else "?"

            def attempt(step: str, action, *args) -> None:
                try:
                    action(*args)
                except BaseException as error:
                    errors.append(error)
                    print(
                        f"[close] rank={rank} {step} failed: "
                        f"{type(error).__name__}: {error}",
                        flush=True,
                    )

            if self._device_is_poisoned():
                print(
                    f"[close] rank={rank} sticky CUDA error detected; "
                    "skipping teardown so driver reclaims the symmetric heap",
                    flush=True,
                )
                return

            if self.device is not None:
                attempt("device synchronise", torch.cuda.synchronize, self.device)
            if dist.is_initialized():
                attempt("rendezvous", self._collective_barrier)
            attempt("buffer teardown", self._teardown_binding)
            if self._nvshmem_ready:
                attempt("nvshmem finalize", self._release_nvshmem)
            if dist.is_initialized() and self._cpu_group is not None:
                attempt("rendezvous group destroy", self._release_cpu_group)
            if dist.is_initialized() and self._owns_process_group:
                attempt("process group destroy", dist.destroy_process_group)
                self._owns_process_group = False
            if errors:
                raise errors[0]
