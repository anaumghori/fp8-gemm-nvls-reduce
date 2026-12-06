from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import argparse
import contextlib
import csv
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from config import (
    REQUIRED_COMPUTE_CAPABILITY,
    REQUIRED_DEVICE_NAME_TOKEN,
    ProjectionConfig,
)
from projection import FusedProjection

_SCRIPT_PATH = Path(__file__).resolve()
_RESULTS_ROOT = _SCRIPT_PATH.parent / "profiler_results"
_NCU_NVTX_PREFIX = "NVLS_NCU"
_NCU_COMMAND = "ncu"
_NCU_TIMEOUT_S = 3600.0
_WARMUP_ITERS = 3
_SEED = 42

_NCU_SECTIONS = (
    "SpeedOfLight",
    "ComputeWorkloadAnalysis",
    "MemoryWorkloadAnalysis",
    "LaunchStats",
    "Occupancy",
    "SchedulerStats",
    "WarpStateStats",
    "Nvlink",
)

_EXTRA_NCU_METRICS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
)

_DEFAULT_SHAPES = (
    (1, 4096, 2048),
    (1024, 4096, 2048),
    (16, 8192, 14336),
    (512, 8192, 14336),
)


class ProfilerError(RuntimeError):
    """Raised when an Nsight Compute profiling or export step fails."""


@dataclass(frozen=True)
class ProfileCase:
    label: str
    m: int
    n: int
    k_shard: int
    reduction_payload: str = "bf16x2"
    reduction_mode: str | None = None


def _resolve_cases(args: argparse.Namespace) -> tuple[ProfileCase, ...]:
    raw_shapes: list[tuple[int, int, int]] = []
    if args.shapes:
        for token in args.shapes.split(","):
            stripped = token.strip()
            if not stripped:
                continue
            parts = stripped.lower().split("x")
            if len(parts) != 3:
                raise ValueError(f"invalid shape {token!r}; expected MxNxK_SHARD")
            m, n, k_shard = int(parts[0]), int(parts[1]), int(parts[2])
            if m <= 0 or n <= 0 or k_shard <= 0:
                raise ValueError(f"shape dimensions must be positive, got {token!r}")
            raw_shapes.append((m, n, k_shard))
        if not raw_shapes:
            raise ValueError("--shapes resolved to no shapes")
    else:
        raw_shapes.extend(_DEFAULT_SHAPES)

    deduped_shapes = list(dict.fromkeys(raw_shapes))
    payloads = ("bf16x2", "fp32") if args.payload == "both" else (args.payload,)
    cases: list[ProfileCase] = []
    for m, n, k_shard in deduped_shapes:
        for payload in payloads:
            cases.append(
                ProfileCase(
                    label=f"{m}x{n}x{k_shard}_{payload}",
                    m=m,
                    n=n,
                    k_shard=k_shard,
                    reduction_payload=payload,
                    reduction_mode=args.mode,
                )
            )
    return tuple(cases)


def _case_from_dict(item: dict) -> ProfileCase:
    return ProfileCase(
        label=item["label"],
        m=int(item["m"]),
        n=int(item["n"]),
        k_shard=int(item["k_shard"]),
        reduction_payload=item.get("reduction_payload", "bf16x2"),
        reduction_mode=item.get("reduction_mode"),
    )


def _build_config(case: ProfileCase, num_ranks: int) -> ProjectionConfig:
    return ProjectionConfig.for_problem(
        case.m,
        case.n,
        case.k_shard,
        num_ranks=num_ranks,
        reduction_payload=case.reduction_payload,
        reduction_mode=case.reduction_mode,
    )


def _validate_local_gpus(world_size: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for profiling")
    visible = torch.cuda.device_count()
    if visible < world_size:
        raise RuntimeError(f"profiling requires {world_size} CUDA devices, found {visible}")
    for index in range(world_size):
        name = torch.cuda.get_device_name(index)
        capability = torch.cuda.get_device_capability(index)
        if REQUIRED_DEVICE_NAME_TOKEN not in name or capability != REQUIRED_COMPUTE_CAPABILITY:
            raise RuntimeError(
                f"device {index} is {name!r} with capability {capability}; "
                f"this profiler targets {REQUIRED_DEVICE_NAME_TOKEN} ({REQUIRED_COMPUTE_CAPABILITY})"
            )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _create_run_dir(label: str) -> Path:
    _RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in label).strip("-_")
    suffix = f"-{cleaned}" if cleaned else ""
    for attempt in range(100):
        name = f"{stamp}{suffix}" if attempt == 0 else f"{stamp}{suffix}-{attempt + 1}"
        candidate = _RESULTS_ROOT / name
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError(f"could not create a unique run directory under {_RESULTS_ROOT}")


def _tool_version(command: str) -> str:
    if shutil.which(command) is None:
        return "not found"
    try:
        completed = subprocess.run(
            [command, "--version"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable ({type(error).__name__}: {error})"
    text = (completed.stdout or completed.stderr).strip()
    if completed.returncode != 0:
        return f"exit {completed.returncode}"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "unknown"
    for line in lines:
        if "version" in line.lower():
            return line
    return lines[0]


def _parse_ncu_version(version_text: str) -> tuple[int, int] | None:
    """Extract (major, minor) from an `ncu --version` line."""
    match = re.search(r"(\d+)\.(\d+)", version_text)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


@contextlib.contextmanager
def _nvtx_range(name: str):
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


def _make_inputs(case: ProfileCase, device: torch.device, generator: torch.Generator):
    a = torch.randn((case.m, case.k_shard), device=device, generator=generator).to(
        torch.float8_e4m3fn
    )
    b = torch.randn((case.n, case.k_shard), device=device, generator=generator).to(
        torch.float8_e4m3fn
    )
    scale_a = 0.5 + torch.rand(
        (case.m,), device=device, dtype=torch.float32, generator=generator
    )
    scale_b = (
        0.5
        + torch.rand(
            (case.n,), device=device, dtype=torch.float32, generator=generator
        )
    ) / math.sqrt(case.k_shard)
    return a, b, scale_a, scale_b


def _launch_workers(workload: dict) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_find_free_port())
    mp.spawn(
        _rank_worker,
        args=(workload,),
        nprocs=int(workload["world_size"]),
        join=True,
        start_method="spawn",
    )


def _rank_worker(rank: int, workload: dict) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(workload["world_size"])

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    group = dist.group.WORLD
    anchor = FusedProjection(ProjectionConfig(), group=group)
    try:
        cases = [_case_from_dict(item) for item in workload["cases"]]
        profile_rank = workload.get("profile_rank")
        _run_ncu_worker(
            rank,
            int(workload["world_size"]),
            cases,
            group,
            device,
            profile_rank=None if profile_rank is None else int(profile_rank),
        )
    finally:
        try:
            anchor.close()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def _run_ncu_worker(
    rank: int,
    world_size: int,
    cases: Sequence[ProfileCase],
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    profile_rank: int | None = None,
) -> None:
    should_profile = (profile_rank is None) or (rank == profile_rank)
    for case in cases:
        config = _build_config(case, world_size)
        gen = torch.Generator(device=device).manual_seed(_SEED + rank * 1009)
        a, b, scale_a, scale_b = _make_inputs(case, device, gen)
        with FusedProjection(config, group=group) as proj:
            proj.prepare(a, b, scale_a, scale_b)
            for _ in range(_WARMUP_ITERS):
                proj(a, b, scale_a, scale_b)
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            if should_profile:
                with _nvtx_range(_NCU_NVTX_PREFIX):
                    with _nvtx_range(case.label):
                        out = proj(a, b, scale_a, scale_b)
            else:
                out = proj(a, b, scale_a, scale_b)
            torch.cuda.synchronize(device)
            if not bool(torch.isfinite(out).all()):
                raise RuntimeError(f"{case.label}: rank={rank} produced non-finite output")


def _invoke(command: Sequence[str], log_path: Path, timeout: float) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"$ {' '.join(command)}\n")
        log.flush()
        try:
            completed = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout
            )
        except FileNotFoundError as error:
            raise ProfilerError(f"{command[0]!r} was not found on PATH") from error
        except subprocess.TimeoutExpired as error:
            raise ProfilerError(f"command exceeded {timeout:.0f}s: {' '.join(command)}") from error
    if completed.returncode != 0:
        tail = "\n".join(
            log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        )
        raise ProfilerError(
            f"command exited with {completed.returncode}: {' '.join(command)}\n{tail}"
        )


def _invoke_capture(
    command: Sequence[str],
    output_path: Path,
    log_path: Path,
    timeout: float,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"$ {' '.join(command)}\n")
        log.flush()
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout
            )
        except FileNotFoundError as error:
            raise ProfilerError(f"{command[0]!r} was not found on PATH") from error
        except subprocess.TimeoutExpired as error:
            raise ProfilerError(f"command exceeded {timeout:.0f}s: {' '.join(command)}") from error
        log.write(completed.stderr)
    if completed.returncode != 0:
        raise ProfilerError(
            f"command exited with {completed.returncode}: {' '.join(command)}\n"
            f"{completed.stderr.strip()[-4000:]}"
        )
    output_path.write_text(completed.stdout, encoding="utf-8")


def _run_ncu(args: argparse.Namespace, run_dir: Path, workload: dict) -> Path:
    ncu_dir = run_dir / "ncu"
    ncu_dir.mkdir(parents=True, exist_ok=True)
    report_path = ncu_dir / "kernel.ncu-rep"
    log_path = ncu_dir / "console.txt"
    sections = [
        section
        for section in _NCU_SECTIONS
        if not (args.no_nvlink and section == "Nvlink")
    ]
    if args.source_stalls:
        sections.append("SourceCounters")

    profile_rank = workload.get("profile_rank")
    command = [
        _NCU_COMMAND,
        "--target-processes",
        "all",
        "--replay-mode",
        args.replay_mode,
        "--nvtx",
        "--nvtx-include",
        f"{_NCU_NVTX_PREFIX}/",
        "--cache-control",
        "all",
        "--clock-control",
        args.clock_control,
        "--force-overwrite",
        "--export",
        str(report_path),
    ]
    for section in sections:
        command.extend(("--section", section))
    command.extend(("--metrics", ",".join(_EXTRA_NCU_METRICS)))
    if args.replay_mode == "kernel":
        command.extend(
            (
                "--communicator",
                "shmem",
                "--communicator-shmem-num-peers",
                str(workload["world_size"]),
                "--lockstep-kernel-launch",
                "--lockstep-nvtx-include",
                f"{_NCU_NVTX_PREFIX}/",
            )
        )
    else:
        command.extend(("--app-replay-mode", "balanced"))
        if profile_rank is None:
            version_line = _tool_version(_NCU_COMMAND)
            ncu_ver = _parse_ncu_version(version_line)
            if ncu_ver is not None and ncu_ver < (2026, 4):
                raise ProfilerError(
                    f"--replay-mode application with --profile-rank all requires "
                    f"Nsight Compute >= 2026.4 for --communicator shmem support "
                    f"(found {version_line!r}); upgrade Nsight Compute or pass --profile-rank 0."
                )
            command.extend(
                (
                    "--communicator",
                    "shmem",
                    "--communicator-shmem-num-peers",
                    str(workload["world_size"]),
                    "--lockstep-kernel-launch",
                    "--lockstep-nvtx-include",
                    f"{_NCU_NVTX_PREFIX}/",
                )
            )
    command.extend(
        (
            sys.executable,
            "-u",
            str(_SCRIPT_PATH),
            "--workload-json",
            json.dumps(workload, separators=(",", ":")),
        )
    )
    try:
        _invoke(command, log_path, _NCU_TIMEOUT_S)
    except ProfilerError as error:
        hint = (
            "If NCU reported ERR_NVGPUCTRPERM, run inside a container with "
            "CAP_SYS_ADMIN / NVreg_RestrictProfilingToAdminUsers=0; if lockstep "
            "kernel replay hung or failed, retry with --replay-mode application."
        )
        raise ProfilerError(f"{error}\n{hint}") from error
    if not report_path.exists():
        raise ProfilerError(
            f"ncu produced no report at {report_path}; see {log_path}"
        )

    csv_path = ncu_dir / "metrics.csv"
    export_cmd = [_NCU_COMMAND, "--import", str(report_path), "--csv", "--page", "raw"]
    _invoke_capture(export_cmd, csv_path, log_path, _NCU_TIMEOUT_S)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise ProfilerError(f"ncu raw CSV export produced no data; see {log_path}")
    return csv_path


def _as_float(text: str | None) -> float | None:
    if text is None:
        return None
    token = str(text).strip().replace(",", "")
    if not token or token.lower() in ("n/a", "nan"):
        return None
    token = token.rstrip("%").strip()
    try:
        value = float(token)
        return value if math.isfinite(value) else None
    except ValueError:
        if ";" not in token:
            return None
        values = [_as_float(part) for part in token.split(";") if part.strip()]
        numeric = [value for value in values if value is not None]
        return statistics.fmean(numeric) if numeric else None


def _parse_launch_size(text: str | None) -> float | None:
    if text is None:
        return None
    stripped = str(text).strip()
    if stripped.startswith("(") and stripped.endswith(")"):
        parts = [part.strip() for part in stripped[1:-1].split(",") if part.strip()]
        if parts:
            try:
                return float(math.prod(int(part) for part in parts))
            except ValueError:
                pass
    return _as_float(text)


def _pick_launch_size(row: dict, candidates: Sequence[str]) -> float | None:
    """Resolve grid/block launch dimensions from exact or substring CSV columns."""
    for name in candidates:
        if name in row:
            parsed = _parse_launch_size(row.get(name))
            if parsed is not None:
                return parsed
    for candidate in candidates:
        for key in row:
            if candidate in key:
                parsed = _parse_launch_size(row.get(key))
                if parsed is not None:
                    return parsed
    return None


def _scale_to_unit(value: float | None, unit: str, family: str) -> float | None:
    if value is None:
        return None
    u = unit.strip().lower()
    if family == "us":
        if u in ("ns", "nsecond"):
            return value / 1e3
        if u in ("us", "usecond"):
            return value
        if u in ("ms", "msecond"):
            return value * 1e3
        if u in ("s", "second"):
            return value * 1e6
        return value / 1e3
    if family == "bytes":
        if u in ("", "byte", "bytes"):
            return value
        if u in ("kbyte", "kbytes", "kb", "kib"):
            return value * (1024.0 if "ib" in u else 1000.0)
        if u in ("mbyte", "mbytes", "mb", "mib"):
            return value * (1024.0**2 if "ib" in u else 1e6)
        if u in ("gbyte", "gbytes", "gb", "gib"):
            return value * (1024.0**3 if "ib" in u else 1e9)
        if u in ("tbyte", "tbytes", "tb", "tib"):
            return value * (1024.0**4 if "ib" in u else 1e12)
        return value
    if family == "gbps":
        if u in ("byte/s", "bytes/s"):
            return value / 1e9
        if u in ("kbyte/s", "kbytes/s", "kb/s"):
            return value / 1e6
        if u in ("mbyte/s", "mbytes/s", "mb/s"):
            return value / 1e3
        if u in ("gbyte/s", "gbytes/s", "gb/s"):
            return value
        if u in ("tbyte/s", "tbytes/s", "tb/s"):
            return value * 1e3
        return value
    return value


def _read_ncu_raw_csv(csv_path: Path) -> tuple[list[str], dict[str, str], list[dict]]:
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    header_index = None
    for index, row in enumerate(rows):
        cells = [cell.strip() for cell in row]
        if "Kernel Name" in cells and ("ID" in cells or "Process ID" in cells):
            header_index = index
            break
    if header_index is None:
        raise ProfilerError(f"could not locate header row in {csv_path}")
    header = [cell.strip() for cell in rows[header_index]]
    units: dict[str, str] = {}
    data: list[dict] = []
    for row in rows[header_index + 1 :]:
        if not row:
            continue
        first_cell = row[0].strip()
        if not first_cell.lstrip("-").isdigit():
            if not units and len(row) == len(header):
                units = dict(zip(header, (cell.strip() for cell in row)))
            continue
        data.append(dict(zip(header, row)))
    return header, units, data


def _extract_nvtx_case(row: dict, known_labels: set[str]) -> str | None:
    for key, value in row.items():
        if "nvtx" not in key.lower() or not value:
            continue
        segments = {seg.strip() for seg in re.split(r"[/:;,\s]+", str(value)) if seg.strip()}
        matches = segments & known_labels
        if matches:
            return next(iter(matches))
    return None


def _pick_metric(
    row: dict,
    candidates: Sequence[str],
    *,
    exact: bool = False,
) -> tuple[float | None, str | None]:
    for name in candidates:
        if name in row:
            value = _as_float(row.get(name))
            if value is not None:
                return value, name
    if not exact:
        for candidate in candidates:
            for key in row:
                if candidate in key:
                    value = _as_float(row.get(key))
                    if value is not None:
                        return value, key
    return None, None


def _parse_ncu_metrics(
    csv_path: Path, cases: Sequence[ProfileCase]
) -> dict[str, dict]:
    header, units, rows = _read_ncu_raw_csv(csv_path)
    if not rows:
        raise ProfilerError(f"ncu CSV {csv_path} contains no profiled kernel launches")

    known_labels = {case.label for case in cases}
    target_order = [case.label for case in cases]
    launches: list[dict] = []
    for index, row in enumerate(rows):
        raw_id = _as_float(row.get("ID"))
        launches.append(
            {
                "index": index,
                "id": raw_id if raw_id is not None else float(index),
                "process": (row.get("Process ID") or row.get("Process Name") or "0").strip(),
                "case": _extract_nvtx_case(row, known_labels),
                "row": row,
            }
        )

    if any(launch["case"] is None for launch in launches):
        by_proc: dict[str, list[dict]] = {}
        for launch in launches:
            by_proc.setdefault(launch["process"], []).append(launch)
        for proc, items in by_proc.items():
            if not any(launch["case"] is None for launch in items):
                continue
            if len(items) != len(target_order):
                raise ProfilerError(
                    f"ncu CSV {csv_path} process {proc!r} recorded {len(items)} "
                    f"launches without NVTX labels, expected {len(target_order)}"
                )
            items.sort(key=lambda item: item["id"])
            for pos, launch in enumerate(items):
                if launch["case"] is None:
                    launch["case"] = target_order[pos]

    stall_cols = [
        name
        for name in header
        if name.startswith("smsp__average_warps_issue_stalled_")
        and name.endswith("_per_issue_active.ratio")
    ]

    parsed: dict[str, dict] = {}
    for case in cases:
        subset = [launch for launch in launches if launch["case"] == case.label]
        if not subset:
            continue
        per_launch: list[dict] = []
        stall_accum: dict[str, list[float]] = {}
        for launch in subset:
            row = launch["row"]
            dur_val, dur_col = _pick_metric(row, ("gpu__time_duration.sum",), exact=True)
            dur_us = _scale_to_unit(dur_val, units.get(dur_col or "", "ns"), "us")
            sm_pct, _ = _pick_metric(row, ("sm__throughput.avg.pct_of_peak_sustained_elapsed",))
            tensor_pct, _ = _pick_metric(
                row,
                (
                    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
                    "sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
                    "sm__pipe_fp8_cycles_active.avg.pct_of_peak_sustained_active",
                ),
            )
            fma_pct, _ = _pick_metric(
                row,
                (
                    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
                    "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active",
                    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
                ),
            )
            issue_pct, _ = _pick_metric(
                row, ("smsp__issue_active.avg.pct_of_peak_sustained_active",)
            )
            if issue_pct is None:
                issue_raw, issue_col = _pick_metric(
                    row, ("smsp__issue_active.avg.per_cycle_active",), exact=True
                )
                if issue_raw is not None:
                    issue_unit = units.get(issue_col or "", "")
                    issue_pct = issue_raw if "%" in issue_unit else issue_raw * 100.0

            mem_pct, _ = _pick_metric(
                row,
                (
                    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
                    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
                ),
            )
            l1_pct, _ = _pick_metric(
                row,
                (
                    "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
                    "l1tex__throughput.avg.pct_of_peak_sustained_active",
                ),
            )
            l2_hit, _ = _pick_metric(row, ("lts__t_sector_hit_rate.pct",))

            dram_rd, dram_rd_col = _pick_metric(row, ("dram__bytes_read.sum",), exact=True)
            dram_wr, dram_wr_col = _pick_metric(row, ("dram__bytes_write.sum",), exact=True)
            rd_bytes = _scale_to_unit(dram_rd, units.get(dram_rd_col or "", "byte"), "bytes")
            wr_bytes = _scale_to_unit(dram_wr, units.get(dram_wr_col or "", "byte"), "bytes")
            rd_mb = rd_bytes / 1e6 if rd_bytes is not None else None
            wr_mb = wr_bytes / 1e6 if wr_bytes is not None else None
            dram_gbps = None
            if rd_bytes is not None and wr_bytes is not None and dur_us and dur_us > 0:
                dram_gbps = (rd_bytes + wr_bytes) / (dur_us * 1e-6) / 1e9
            if dram_gbps is None:
                dram_rate, dram_rate_col = _pick_metric(
                    row, ("dram__bytes.sum.per_second",), exact=True
                )
                dram_gbps = _scale_to_unit(
                    dram_rate, units.get(dram_rate_col or "", "gbyte/s"), "gbps"
                )
            ideal_out_bytes = case.m * case.n * 2.0
            wr_amp = (wr_bytes / ideal_out_bytes) if wr_bytes is not None else None

            nvl_tx_pct, _ = _pick_metric(
                row,
                (
                    "nvltx__throughput.avg.pct_of_peak_sustained_elapsed",
                    "nvltx__bytes.sum.pct_of_peak_sustained_elapsed",
                ),
            )
            nvl_rx_pct, _ = _pick_metric(
                row,
                (
                    "nvlrx__throughput.avg.pct_of_peak_sustained_elapsed",
                    "nvlrx__bytes.sum.pct_of_peak_sustained_elapsed",
                ),
            )
            nvl_tx_raw, nvl_tx_col = _pick_metric(row, ("nvltx__bytes.sum",), exact=True)
            nvl_rx_raw, nvl_rx_col = _pick_metric(row, ("nvlrx__bytes.sum",), exact=True)
            nvl_tx_bytes = _scale_to_unit(
                nvl_tx_raw, units.get(nvl_tx_col or "", "byte"), "bytes"
            )
            nvl_rx_bytes = _scale_to_unit(
                nvl_rx_raw, units.get(nvl_rx_col or "", "byte"), "bytes"
            )
            nvl_mb = None
            nvl_gbps = None
            if nvl_tx_bytes is not None or nvl_rx_bytes is not None:
                nvl_total = (nvl_tx_bytes or 0.0) + (nvl_rx_bytes or 0.0)
                nvl_mb = nvl_total / 1e6
                if dur_us and dur_us > 0:
                    nvl_gbps = nvl_total / (dur_us * 1e-6) / 1e9

            grid = _pick_launch_size(row, ("launch__grid_size", "Grid Size"))
            block = _pick_launch_size(row, ("launch__block_size", "Block Size"))
            occ_pct, _ = _pick_metric(
                row, ("sm__warps_active.avg.pct_of_peak_sustained_active",)
            )

            loc_ld, _ = _pick_metric(
                row, ("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",), exact=True
            )
            loc_st, _ = _pick_metric(
                row, ("l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",), exact=True
            )
            spill_kb = None
            if loc_ld is not None or loc_st is not None:
                spill_kb = ((loc_ld or 0.0) + (loc_st or 0.0)) * 32.0 / 1024.0
            if spill_kb is None:
                spill_raw, spill_col = _pick_metric(
                    row, ("sass__inst_executed_register_spilling_mem_local",), exact=True
                )
                spill_bytes = _scale_to_unit(
                    spill_raw, units.get(spill_col or "", "byte"), "bytes"
                )
                if spill_bytes is not None:
                    spill_kb = spill_bytes / 1024.0

            bank_ld, _ = _pick_metric(
                row,
                ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",),
                exact=True,
            )
            bank_st, _ = _pick_metric(
                row,
                ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",),
                exact=True,
            )
            bank_conf = None
            if bank_ld is not None or bank_st is not None:
                bank_conf = (bank_ld or 0.0) + (bank_st or 0.0)

            gst_eff, _ = _pick_metric(
                row, ("smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",)
            )

            for col in stall_cols:
                val = _as_float(row.get(col))
                if val is not None:
                    stall_name = (
                        col.removesuffix(".ratio")
                        .split("issue_stalled_", 1)[1]
                        .split("_per_issue_active", 1)[0]
                    )
                    stall_accum.setdefault(stall_name, []).append(val)

            per_launch.append(
                {
                    "dur_us": dur_us,
                    "sm_pct": sm_pct,
                    "tensor_pct": tensor_pct,
                    "fma_pct": fma_pct,
                    "issue_pct": issue_pct,
                    "mem_pct": mem_pct,
                    "l1_pct": l1_pct,
                    "l2_hit": l2_hit,
                    "dram_gbps": dram_gbps,
                    "rd_mb": rd_mb,
                    "wr_mb": wr_mb,
                    "wr_amp": wr_amp,
                    "nvl_tx_pct": nvl_tx_pct,
                    "nvl_rx_pct": nvl_rx_pct,
                    "nvl_mb": nvl_mb,
                    "nvl_gbps": nvl_gbps,
                    "grid": grid,
                    "block": block,
                    "occ_pct": occ_pct,
                    "spill_kb": spill_kb,
                    "bank_conf": bank_conf,
                    "gst_eff": gst_eff,
                }
            )

        agg: dict[str, object] = {"rank_count": len(per_launch)}
        durs = [entry["dur_us"] for entry in per_launch if entry["dur_us"] is not None]
        dur_max_us = max(durs) if durs else None
        agg["dur_us"] = dur_max_us
        agg["skew_us"] = (
            (max(durs) - min(durs)) if len(durs) > 1 else (0.0 if len(durs) == 1 else None)
        )
        agg["tflops"] = (
            (2.0 * case.m * case.n * case.k_shard) / (dur_max_us * 1e6)
            if dur_max_us and dur_max_us > 0
            else None
        )
        for key in per_launch[0]:
            if key == "dur_us":
                continue
            vals = [entry[key] for entry in per_launch if entry[key] is not None]
            agg[key] = statistics.fmean(vals) if vals else None
        stalls = sorted(
            ((name, statistics.fmean(vals)) for name, vals in stall_accum.items()),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
        agg["top_stalls"] = stalls
        parsed[case.label] = agg
    missing = [case.label for case in cases if case.label not in parsed]
    if missing:
        raise ProfilerError(
            f"ncu CSV {csv_path} is missing metrics for case(s): {', '.join(missing)}"
        )
    return parsed


def _fmt(value: float | None, spec: str = ".1f", suffix: str = "") -> str:
    if value is None:
        return "-"
    return f"{value:{spec}}{suffix}"


def _render_report(
    run_dir: Path,
    args: argparse.Namespace,
    cases: Sequence[ProfileCase],
    ncu_data: dict[str, dict],
    *,
    profile_rank: int | None = None,
) -> str:
    gpu_name = torch.cuda.get_device_name(0)
    section_mode = "default+source" if args.source_stalls else "default"
    if args.no_nvlink:
        section_mode += "-nvlink"
    clock_note = "base clocks" if args.clock_control == "base" else "unmodified clocks"
    rank_tag = "all" if profile_rank is None else f"rank{profile_rank}"
    dur_note = "dur=max across ranks" if profile_rank is None else f"rank {profile_rank}"
    mem_note = "mean across ranks" if profile_rank is None else f"rank {profile_rank}"
    case_w = max(22, *(len(case.label) for case in cases))
    lines = [
        f"Profiler: {gpu_name} x{args.world_size} | replay={args.replay_mode} | "
        f"ranks={rank_tag} | clock={args.clock_control} | sections={section_mode}",
        f"Tool: ncu={_tool_version(_NCU_COMMAND)}",
        f"Run Dir: {run_dir}",
        "",
        f"Compute & Launch ({clock_note}, cold cache; {dur_note})",
        f"  {'case':<{case_w}} {'cfg':<12} {'dur_us':>8} {'skew_us':>8} {'tflops':>7} "
        f"{'sm%':>6} {'tens%':>6} {'fma%':>6} {'iss%':>6} {'grid':>5} {'blk':>5} {'occ%':>6}",
    ]
    for case in cases:
        row = ncu_data.get(case.label)
        if row is None:
            continue
        cfg = _build_config(case, args.world_size)
        mode_tag = "2s" if cfg.reduction_mode == "two_shot" else "1s"
        cfg_s = f"{cfg.tile_shape_mn[0]}x{cfg.tile_shape_mn[1]}/{mode_tag}"
        lines.append(
            f"  {case.label:<{case_w}} {cfg_s:<12} "
            f"{_fmt(row['dur_us'], '.2f'):>8} {_fmt(row['skew_us'], '.2f'):>8} "
            f"{_fmt(row['tflops'], '.1f'):>7} {_fmt(row['sm_pct'], '.1f', '%'):>6} "
            f"{_fmt(row['tensor_pct'], '.1f', '%'):>6} {_fmt(row['fma_pct'], '.1f', '%'):>6} "
            f"{_fmt(row['issue_pct'], '.1f', '%'):>6} {_fmt(row['grid'], '.0f'):>5} "
            f"{_fmt(row['block'], '.0f'):>5} {_fmt(row['occ_pct'], '.1f', '%'):>6}"
        )

    lines.extend(
        [
            "",
            f"Memory, Staging & NVLink ({mem_note})",
            f"  {'case':<{case_w}} {'mem%':>6} {'l1%':>6} {'l2_hit':>7} {'dram_gb/s':>9} "
            f"{'rd_mb':>7} {'wr_mb':>7} {'wr_amp':>7} {'nvl_tx%':>8} {'nvl_rx%':>8} "
            f"{'nvl_mb':>7} {'nvl_gb/s':>9}",
        ]
    )
    for case in cases:
        row = ncu_data.get(case.label)
        if row is None:
            continue
        lines.append(
            f"  {case.label:<{case_w}} {_fmt(row['mem_pct'], '.1f', '%'):>6} "
            f"{_fmt(row['l1_pct'], '.1f', '%'):>6} {_fmt(row['l2_hit'], '.1f', '%'):>7} "
            f"{_fmt(row['dram_gbps'], '.1f'):>9} {_fmt(row['rd_mb'], '.2f'):>7} "
            f"{_fmt(row['wr_mb'], '.2f'):>7} {_fmt(row['wr_amp'], '.2f', 'x'):>7} "
            f"{_fmt(row['nvl_tx_pct'], '.1f', '%'):>8} {_fmt(row['nvl_rx_pct'], '.1f', '%'):>8} "
            f"{_fmt(row['nvl_mb'], '.2f'):>7} {_fmt(row['nvl_gbps'], '.1f'):>9}"
        )

    lines.extend(
        [
            "",
            "Spills, Coalescing & Top Warp Stalls (cycles per issued instruction; blended across specialized warps)",
            f"  {'case':<{case_w}} {'spill_kb':>8} {'bank_cnf':>9} {'gst_eff':>8}  top_stalls",
        ]
    )
    for case in cases:
        row = ncu_data.get(case.label)
        if row is None:
            continue
        stalls = row.get("top_stalls") or []
        stall_s = (
            ", ".join(f"{name}={val:.2f}" for name, val in stalls)
            if stalls
            else "unavailable"
        )
        lines.append(
            f"  {case.label:<{case_w}} {_fmt(row['spill_kb'], '.2f'):>8} "
            f"{_fmt(row['bank_conf'], '.0f'):>9} {_fmt(row['gst_eff'], '.1f', '%'):>8}  {stall_s}"
        )

    artifacts = [
        str(path.relative_to(run_dir))
        for path in sorted(run_dir.rglob("*"))
        if path.is_file()
    ]
    if "report.txt" not in artifacts:
        artifacts.append("report.txt")
    lines.extend(["", "Saved Artifacts"])
    for item in artifacts:
        lines.append(f"  {item}")
    return "\n".join(lines) + "\n"


def _parse_profile_rank(raw: str, world_size: int) -> int | None:
    token = raw.strip().lower()
    if token == "all":
        return None
    try:
        rank = int(token)
    except ValueError as error:
        raise ValueError(
            f"--profile-rank must be 'all' or an integer rank in 0..{world_size - 1}, got {raw!r}"
        ) from error
    if not 0 <= rank < world_size:
        raise ValueError(
            f"--profile-rank={rank} is out of range for world_size={world_size}"
        )
    return rank


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Profile the fused NVLS FP8 projection kernel with Nsight Compute."
    )
    parser.add_argument(
        "--shapes",
        default=None,
        help="Comma-separated MxNxK_SHARD shapes (default: 4-shape decode/prefill/K-heavy suite).",
    )
    parser.add_argument(
        "--payload",
        choices=("bf16x2", "fp32", "both"),
        default="bf16x2",
        help="Reduction payload(s) to profile (default: bf16x2).",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        default=2,
        help="Number of GPUs / ranks, >= 2 (default: 2).",
    )
    parser.add_argument(
        "--mode",
        choices=("one_shot", "two_shot"),
        default=None,
        help="Override auto-selected reduction mode.",
    )
    parser.add_argument(
        "--label",
        default="",
        help="Optional suffix appended to the output directory under profiler_results/.",
    )
    parser.add_argument(
        "--replay-mode",
        choices=("kernel", "application"),
        default="kernel",
        help="Nsight Compute replay mode (use application if multi-GPU lockstep hangs).",
    )
    parser.add_argument(
        "--clock-control",
        choices=("base", "none"),
        default="base",
        help="Nsight Compute GPU clock control mode (use none in containers that forbid clock locking).",
    )
    parser.add_argument(
        "--profile-rank",
        default="all",
        help=(
            "Rank to profile ('all' or an integer rank index 0..world_size-1; default: all). "
            "Single-rank profiling with --replay-mode application avoids cross-process NCU "
            "serialization on Nsight Compute < 2026.4."
        ),
    )
    parser.add_argument(
        "--no-nvlink",
        action="store_true",
        help="Skip the Nvlink NCU section (useful in containers without NVLink PM counter access).",
    )
    parser.add_argument(
        "--source-stalls",
        action="store_true",
        help="Also collect SourceCounters PC-sampling stall data into the .ncu-rep artifact.",
    )
    parser.add_argument("--workload-json", default=None, help=argparse.SUPPRESS)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.workload_json is not None:
        _launch_workers(json.loads(args.workload_json))
        return

    if args.world_size < 2:
        raise ValueError(f"--world-size must be at least 2, got {args.world_size}")

    profile_rank = _parse_profile_rank(args.profile_rank, args.world_size)
    if profile_rank is not None and args.replay_mode == "kernel":
        raise ValueError(
            "--profile-rank <int> requires --replay-mode application; single-rank "
            "kernel replay would deadlock peer ranks"
        )

    _validate_local_gpus(args.world_size)
    cases = _resolve_cases(args)
    run_dir = _create_run_dir(args.label)
    workload = {
        "world_size": args.world_size,
        "profile_rank": profile_rank,
        "cases": [
            {
                "label": case.label,
                "m": case.m,
                "n": case.n,
                "k_shard": case.k_shard,
                "reduction_payload": case.reduction_payload,
                "reduction_mode": case.reduction_mode,
            }
            for case in cases
        ],
    }

    csv_path = _run_ncu(args, run_dir, workload)
    ncu_data = _parse_ncu_metrics(csv_path, cases)
    report = _render_report(run_dir, args, cases, ncu_data, profile_rank=profile_rank)
    (run_dir / "report.txt").write_text(report, encoding="utf-8")
    print(report, end="", flush=True)


if __name__ == "__main__":
    main()
