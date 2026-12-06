from __future__ import annotations

from pathlib import Path
import argparse
import math
import os
import socket
import statistics
import subprocess
import sys

DEFAULT_SHAPES = (
    (1, 4096, 2048),
    (4, 4096, 2048),
    (16, 4096, 2048),
    (32, 4096, 2048),
    (64, 4096, 2048),
    (128, 4096, 2048),
    (256, 4096, 2048),
    (512, 4096, 2048),
    (1, 8192, 14336),
    (16, 8192, 14336),
    (64, 8192, 14336),
    (256, 8192, 14336),
    (1024, 4096, 2048),
    (512, 8192, 14336),
)
_L2_FLUSH_BYTES = 128 * 1024 * 1024
_CONTAINER_PROJECT = "/root/nvls-reduce-fp8-gemm"
_CONTAINER_REQUIREMENTS = (
    "torch>=2.9",
    "numpy>=1.26",
    "nvidia-cutlass-dsl==4.8.1",
    "cuda-python>=12.9",
    "nvshmem4py-cu12>=0.1.3",
    "nvidia-nvshmem-cu12",
)


def _import_gpu_stack() -> None:
    global torch, dist, symm_mem, mp
    global TWO_SHOT_THRESHOLD_BYTES, ProjectionConfig, CapturedProjection, FusedProjection

    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem
    import torch.multiprocessing as mp

    from config import TWO_SHOT_THRESHOLD_BYTES, ProjectionConfig
    from projection import CapturedProjection, FusedProjection


def _parse_shapes(spec: str | None) -> tuple[tuple[int, int, int], ...]:
    if not spec:
        return DEFAULT_SHAPES
    shapes: list[tuple[int, int, int]] = []
    for token in spec.split(","):
        parts = token.strip().lower().split("x")
        if len(parts) != 3:
            raise ValueError(f"invalid shape {token!r}; expected MxNxK_SHARD")
        shapes.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return tuple(shapes)


def _capture_callable(fn, device: torch.device) -> tuple[torch.cuda.CUDAGraph, object]:
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        warm = fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    del warm
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn()
    return graph, out


def _measure_us(
    fn,
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    warmup: int,
    iters: int,
    flush_buf: torch.Tensor | None,
    sync_scalar: torch.Tensor,
) -> dict[str, float]:
    stream = torch.cuda.current_stream(device)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    dist.barrier(group=group)

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for idx in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        dist.all_reduce(sync_scalar, group=group)
        starts[idx].record(stream)
        fn()
        ends[idx].record(stream)
    torch.cuda.synchronize(device)

    local_us = [starts[i].elapsed_time(ends[i]) * 1000.0 for i in range(iters)]
    gathered = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, local_us, group=group)
    step_us = [max(samples[i] for samples in gathered) for i in range(iters)]
    ordered = sorted(step_us)
    p95_idx = min(iters - 1, max(0, int(math.ceil(0.95 * iters)) - 1))
    return {
        "median_us": statistics.median(step_us),
        "p95_us": ordered[p95_idx],
    }


def _check_correctness(
    label: str,
    actual: torch.Tensor,
    reference: torch.Tensor,
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    *,
    rel_limit: float,
    check_bitwise: bool,
) -> None:
    actual_f = actual.float()
    ref_f = reference.float()
    rel_l2 = float((actual_f - ref_f).norm().item() / max(float(ref_f.norm().item()), 1e-12))
    if rel_l2 > rel_limit:
        raise AssertionError(
            f"[{label}] rank={rank} shape={tuple(actual.shape)} rel_l2={rel_l2:.3e} > {rel_limit:.3e}"
        )
    if check_bitwise:
        gathered = [torch.empty_like(actual) for _ in range(world_size)]
        dist.all_gather(gathered, actual.contiguous(), group=group)
        for peer_rank, peer_out in enumerate(gathered):
            if not torch.equal(peer_out, gathered[0]):
                raise AssertionError(
                    f"[{label}] cross-rank bitwise mismatch: rank {peer_rank} != rank 0"
                )


def run_benchmark(rank: int, world_size: int, args: argparse.Namespace) -> None:
    _import_gpu_stack()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    group = dist.group.WORLD
    group_name = group.group_name

    symm_mem.enable_symm_mem_for_group(group_name)
    shapes = _parse_shapes(args.shapes)
    flush_buf = (
        None
        if args.warm_l2
        else torch.empty((_L2_FLUSH_BYTES,), dtype=torch.uint8, device=device)
    )
    sync_scalar = torch.zeros((1,), dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(args.seed + rank * 1009)

    anchor = FusedProjection(ProjectionConfig(), group=group)
    summary_rows: list[dict] = []
    try:
        if rank == 0:
            gpu_name = torch.cuda.get_device_name(device)
            launch_mode = "Eager" if args.eager else "CUDA Graph"
            l2_mode = "warm" if args.warm_l2 else f"cold ({_L2_FLUSH_BYTES // (1024 * 1024)} MiB flush)"
            print(
                f"Benchmark: {gpu_name} | ranks={world_size} | launch={launch_mode} | "
                f"l2={l2_mode} | baseline_fast_accum={args.fast_accum} | "
                f"kernel=2xAcc(promo=4) | warmup={args.warmup} iters={args.iters}",
                flush=True,
            )
            print("", flush=True)
            print("Latency (us, max across ranks per iteration)", flush=True)
            print(
                f"  {'shape':<17} {'tile':<8} {'clst':<5} {'mode':<8} "
                f"{'fp32_med':>8} {'fp32_p95':>8} {'bf16_med':>8} {'bf16_p95':>8} "
                f"{'nvls_med':>8} {'nccl_med':>8} {'gemm_us':>8} {'nvls_ar':>8} {'nccl_ar':>8}",
                flush=True,
            )

        for m, n, k_shard in shapes:
            a = torch.randn((m, k_shard), device=device, generator=gen).to(torch.float8_e4m3fn)
            b = torch.randn((n, k_shard), device=device, generator=gen).to(torch.float8_e4m3fn)
            scale_a = 0.5 + torch.rand((m,), device=device, dtype=torch.float32, generator=gen)
            scale_b = (
                0.5 + torch.rand((n,), device=device, dtype=torch.float32, generator=gen)
            ) / math.sqrt(k_shard)
            b_t = b.t()
            scale_a_2d = scale_a.view(m, 1)
            scale_b_2d = scale_b.view(1, n)

            ref_fp32 = (a.float() @ b.float().t()) * scale_a[:, None] * scale_b[None, :]
            dist.all_reduce(ref_fp32, op=dist.ReduceOp.SUM, group=group)
            ref_bf16 = ref_fp32.to(torch.bfloat16)

            proj_fp32 = FusedProjection.for_problem(
                m,
                n,
                k_shard,
                num_ranks=world_size,
                reduction_payload="fp32",
                group=group,
            )
            proj_bf16 = FusedProjection.for_problem(
                m,
                n,
                k_shard,
                num_ranks=world_size,
                reduction_payload="bf16x2",
                group=group,
            )
            symm_in = symm_mem.empty((m, n), dtype=torch.bfloat16, device=device)
            symm_out = symm_mem.empty((m, n), dtype=torch.bfloat16, device=device)
            handle_in = symm_mem.rendezvous(symm_in, group_name)
            handle_out = symm_mem.rendezvous(symm_out, group_name)
            if handle_in.multicast_ptr == 0 or handle_out.multicast_ptr == 0:
                raise RuntimeError(
                    f"torch.distributed._symmetric_memory has no multicast mapping for ({m}, {n})"
                )

            nccl_buf = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            gemm_buf = torch.empty((m, n), dtype=torch.bfloat16, device=device)
            nccl_ar_buf = torch.zeros((m, n), dtype=torch.bfloat16, device=device)
            use_one_shot_nvls = m * n * 2 <= TWO_SHOT_THRESHOLD_BYTES

            def run_unfused_nccl():
                torch._scaled_mm(
                    a,
                    b_t,
                    scale_a=scale_a_2d,
                    scale_b=scale_b_2d,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=args.fast_accum,
                    out=nccl_buf,
                )
                dist.all_reduce(nccl_buf, op=dist.ReduceOp.SUM, group=group)
                return nccl_buf

            def run_nvls_ar_only():
                if use_one_shot_nvls:
                    return torch.ops.symm_mem.multimem_one_shot_all_reduce_out(
                        symm_in, "sum", group_name, symm_out
                    )
                return torch.ops.symm_mem.multimem_all_reduce_(symm_in, "sum", group_name)

            def run_unfused_nvls():
                torch._scaled_mm(
                    a,
                    b_t,
                    scale_a=scale_a_2d,
                    scale_b=scale_b_2d,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=args.fast_accum,
                    out=symm_in,
                )
                return run_nvls_ar_only()

            def run_gemm_only():
                return torch._scaled_mm(
                    a,
                    b_t,
                    scale_a=scale_a_2d,
                    scale_b=scale_b_2d,
                    out_dtype=torch.bfloat16,
                    use_fast_accum=args.fast_accum,
                    out=gemm_buf,
                )

            def run_nccl_ar_only():
                dist.all_reduce(nccl_ar_buf, op=dist.ReduceOp.SUM, group=group)
                return nccl_ar_buf

            cap_fp32 = None
            cap_bf16 = None
            graphs: list[torch.cuda.CUDAGraph] = []
            try:
                if args.eager:
                    proj_fp32.prepare(a, b, scale_a, scale_b)
                    proj_bf16.prepare(a, b, scale_a, scale_b)
                    fn_fp32 = lambda: proj_fp32(a, b, scale_a, scale_b)
                    fn_bf16 = lambda: proj_bf16(a, b, scale_a, scale_b)
                    fn_nccl = run_unfused_nccl
                    fn_nvls = run_unfused_nvls
                    fn_gemm = run_gemm_only
                    fn_nccl_ar = run_nccl_ar_only
                    fn_nvls_ar = run_nvls_ar_only
                else:
                    cap_fp32 = CapturedProjection(proj_fp32, a, b, scale_a, scale_b)
                    cap_bf16 = CapturedProjection(proj_bf16, a, b, scale_a, scale_b)
                    g_nccl, out_nccl_g = _capture_callable(run_unfused_nccl, device)
                    g_nvls, out_nvls_g = _capture_callable(run_unfused_nvls, device)
                    g_gemm, _ = _capture_callable(run_gemm_only, device)
                    g_nccl_ar, _ = _capture_callable(run_nccl_ar_only, device)
                    g_nvls_ar, _ = _capture_callable(run_nvls_ar_only, device)
                    graphs.extend([g_nccl, g_nvls, g_gemm, g_nccl_ar, g_nvls_ar])
                    fn_fp32 = cap_fp32.replay
                    fn_bf16 = cap_bf16.replay
                    fn_nccl = lambda: (g_nccl.replay(), out_nccl_g)[1]
                    fn_nvls = lambda: (g_nvls.replay(), out_nvls_g)[1]
                    fn_gemm = g_gemm.replay
                    fn_nccl_ar = g_nccl_ar.replay
                    fn_nvls_ar = g_nvls_ar.replay

                out_fp32 = fn_fp32()
                out_bf16 = fn_bf16()
                out_nccl = fn_nccl()
                out_nvls = fn_nvls()
                torch.cuda.synchronize(device)
                _check_correctness(
                    f"fused_fp32_{m}x{n}x{k_shard}",
                    out_fp32,
                    ref_bf16,
                    group,
                    rank,
                    world_size,
                    rel_limit=2.0**-7,
                    check_bitwise=True,
                )
                _check_correctness(
                    f"fused_bf16x2_{m}x{n}x{k_shard}",
                    out_bf16,
                    ref_bf16,
                    group,
                    rank,
                    world_size,
                    rel_limit=2.0**-6,
                    check_bitwise=True,
                )
                _check_correctness(
                    f"unfused_nccl_{m}x{n}x{k_shard}",
                    out_nccl,
                    ref_bf16,
                    group,
                    rank,
                    world_size,
                    rel_limit=2.0**-6,
                    check_bitwise=False,
                )
                _check_correctness(
                    f"unfused_nvls_{m}x{n}x{k_shard}",
                    out_nvls,
                    ref_bf16,
                    group,
                    rank,
                    world_size,
                    rel_limit=2.0**-6,
                    check_bitwise=False,
                )

                stats_fp32 = _measure_us(
                    fn_fp32,
                    group,
                    device,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_buf=flush_buf,
                    sync_scalar=sync_scalar,
                )
                stats_bf16 = _measure_us(
                    fn_bf16,
                    group,
                    device,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_buf=flush_buf,
                    sync_scalar=sync_scalar,
                )
                stats_nccl = _measure_us(
                    fn_nccl,
                    group,
                    device,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_buf=flush_buf,
                    sync_scalar=sync_scalar,
                )
                stats_nvls = _measure_us(
                    fn_nvls,
                    group,
                    device,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_buf=flush_buf,
                    sync_scalar=sync_scalar,
                )
                stats_gemm = _measure_us(
                    fn_gemm,
                    group,
                    device,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_buf=flush_buf,
                    sync_scalar=sync_scalar,
                )
                # Zero standalone AR buffers so repeated in-place sums do not overflow BF16.
                symm_in.zero_()
                nccl_ar_buf.zero_()
                stats_nvls_ar = _measure_us(
                    fn_nvls_ar,
                    group,
                    device,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_buf=flush_buf,
                    sync_scalar=sync_scalar,
                )
                stats_nccl_ar = _measure_us(
                    fn_nccl_ar,
                    group,
                    device,
                    warmup=args.warmup,
                    iters=args.iters,
                    flush_buf=flush_buf,
                    sync_scalar=sync_scalar,
                )

                fp32_med = stats_fp32["median_us"]
                fp32_p95 = stats_fp32["p95_us"]
                bf16_med = stats_bf16["median_us"]
                bf16_p95 = stats_bf16["p95_us"]
                nccl_med = stats_nccl["median_us"]
                nvls_med = stats_nvls["median_us"]
                gemm_med = stats_gemm["median_us"]
                nvls_ar_med = stats_nvls_ar["median_us"]
                nccl_ar_med = stats_nccl_ar["median_us"]

                fp32_vs_nccl = nccl_med / fp32_med
                fp32_vs_nvls = nvls_med / fp32_med
                bf16_vs_nccl = nccl_med / bf16_med
                bf16_vs_nvls = nvls_med / bf16_med
                bf16_exp_us = bf16_med - gemm_med
                unfused_nvls_comm_us = nvls_med - gemm_med
                bf16_hide_pct = (
                    100.0 * (1.0 - max(0.0, bf16_exp_us) / unfused_nvls_comm_us)
                    if unfused_nvls_comm_us > 0.0
                    else 0.0
                )
                fp32_tflops = (2.0 * m * n * k_shard) / (fp32_med * 1e6)
                bf16_tflops = (2.0 * m * n * k_shard) / (bf16_med * 1e6)
                bf16_hbm_gbps = (
                    m * k_shard + n * k_shard + (m + n) * 4.0 + m * n * 2.0
                ) / (bf16_med * 1e3)
                bf16_algbw_gbps = (m * n * 2.0) / (bf16_med * 1e3)
                cfg_fp32 = proj_fp32.runtime.config
                cfg_bf16 = proj_bf16.runtime.config
                if cfg_fp32.reduction_mode == cfg_bf16.reduction_mode:
                    mode_str = cfg_fp32.reduction_mode
                else:
                    m_fp32 = "2s" if cfg_fp32.reduction_mode == "two_shot" else "1s"
                    m_bf16 = "2s" if cfg_bf16.reduction_mode == "two_shot" else "1s"
                    mode_str = f"{m_fp32}/{m_bf16}"

                if rank == 0:
                    shape_str = f"{m}x{n}x{k_shard}"
                    tile_str = f"{cfg_fp32.tile_shape_mn[0]}x{cfg_fp32.tile_shape_mn[1]}"
                    clst_str = f"{cfg_fp32.cluster_shape_mn[0]}x{cfg_fp32.cluster_shape_mn[1]}"
                    print(
                        f"  {shape_str:<17} {tile_str:<8} {clst_str:<5} {mode_str:<8} "
                        f"{fp32_med:8.2f} {fp32_p95:8.2f} {bf16_med:8.2f} {bf16_p95:8.2f} "
                        f"{nvls_med:8.2f} {nccl_med:8.2f} {gemm_med:8.2f} "
                        f"{nvls_ar_med:8.2f} {nccl_ar_med:8.2f}",
                        flush=True,
                    )
                    summary_rows.append(
                        {
                            "shape": shape_str,
                            "fp32_vs_nccl": fp32_vs_nccl,
                            "fp32_vs_nvls": fp32_vs_nvls,
                            "bf16_vs_nccl": bf16_vs_nccl,
                            "bf16_vs_nvls": bf16_vs_nvls,
                            "bf16_exp_us": bf16_exp_us,
                            "bf16_hide_pct": bf16_hide_pct,
                            "fp32_tflops": fp32_tflops,
                            "bf16_tflops": bf16_tflops,
                            "bf16_hbm_gbps": bf16_hbm_gbps,
                            "bf16_algbw_gbps": bf16_algbw_gbps,
                        }
                    )
            finally:
                # A graph that replays an all-reduce has to be destroyed while its
                # NCCL communicator and NVSHMEM buffers are still alive. Deleting the
                # loop variable left every graph to interpreter shutdown instead.
                for graph in graphs:
                    graph.reset()
                graphs.clear()
                if cap_fp32 is not None:
                    cap_fp32.close()
                if cap_bf16 is not None:
                    cap_bf16.close()
                proj_fp32.close()
                proj_bf16.close()
                del handle_in, handle_out, symm_in, symm_out

        if rank == 0 and summary_rows:
            print("", flush=True)
            print("Speedup, Overlap & Throughput", flush=True)
            print(
                f"  {'shape':<17} {'fp32/nccl':>9} {'fp32/nvls':>9} "
                f"{'bf16/nccl':>9} {'bf16/nvls':>9} {'bf16_exp':>9} {'bf16_hide':>9} "
                f"{'fp32_tf':>8} {'bf16_tf':>8} {'hbm_gbps':>9} {'ar_gbps':>8}",
                flush=True,
            )
            for row in summary_rows:
                print(
                    f"  {row['shape']:<17} {row['fp32_vs_nccl']:8.2f}x {row['fp32_vs_nvls']:8.2f}x "
                    f"{row['bf16_vs_nccl']:8.2f}x {row['bf16_vs_nvls']:8.2f}x "
                    f"{row['bf16_exp_us']:9.2f} {row['bf16_hide_pct']:8.1f}% "
                    f"{row['fp32_tflops']:8.1f} {row['bf16_tflops']:8.1f} "
                    f"{row['bf16_hbm_gbps']:9.2f} {row['bf16_algbw_gbps']:8.2f}",
                    flush=True,
                )
            count = len(summary_rows)
            geo_fp32_nccl = math.exp(sum(math.log(r["fp32_vs_nccl"]) for r in summary_rows) / count)
            geo_fp32_nvls = math.exp(sum(math.log(r["fp32_vs_nvls"]) for r in summary_rows) / count)
            geo_bf16_nccl = math.exp(sum(math.log(r["bf16_vs_nccl"]) for r in summary_rows) / count)
            geo_bf16_nvls = math.exp(sum(math.log(r["bf16_vs_nvls"]) for r in summary_rows) / count)
            peak_fp32_tf = max(r["fp32_tflops"] for r in summary_rows)
            peak_bf16_tf = max(r["bf16_tflops"] for r in summary_rows)
            print("", flush=True)
            print("Summary", flush=True)
            print(
                f"  shapes_verified={count}/{len(shapes)} | "
                f"geomean_fp32: vs_nccl={geo_fp32_nccl:.2f}x, vs_nvls={geo_fp32_nvls:.2f}x | "
                f"geomean_bf16x2: vs_nccl={geo_bf16_nccl:.2f}x, vs_nvls={geo_bf16_nvls:.2f}x | "
                f"peak_per_rank_tflops: fp32={peak_fp32_tf:.1f}, bf16x2={peak_bf16_tf:.1f}",
                flush=True,
            )

    finally:
        anchor.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn_worker(local_rank: int, world_size: int, port: int, args: argparse.Namespace) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    run_benchmark(local_rank, world_size, args)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _run_on_modal(world_size: int) -> None:
    import modal

    project_dir = Path(__file__).resolve().parent
    image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
        .apt_install("libibverbs1", "ibverbs-providers", "libnuma1")
        .pip_install(*_CONTAINER_REQUIREMENTS)
        .workdir(_CONTAINER_PROJECT)
        .add_local_dir(
            str(project_dir / "src"),
            f"{_CONTAINER_PROJECT}/src",
            ignore=["**/__pycache__/**"],
        )
        .add_local_file(
            str(project_dir / "bench_projection.py"),
            f"{_CONTAINER_PROJECT}/bench_projection.py",
        )
        .add_local_file(
            str(project_dir / "pyproject.toml"),
            f"{_CONTAINER_PROJECT}/pyproject.toml",
        )
    )
    app = modal.App("nvls-reduce-fp8-gemm-bench-projection")

    @app.function(
        image=image,
        gpu=f"H100!:{world_size}",
        cpu=16.0,
        memory=65536,
        timeout=14400,
        env={
            "PYTHONPATH": f"{_CONTAINER_PROJECT}/src",
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "8",
            "CUTE_DSL_LOG_TO_CONSOLE": "1",
            "CUTE_DSL_LOG_LEVEL": "30",
        },
        serialized=True,
    )
    def run_bench(cli_args: tuple[str, ...]) -> None:
        command = [sys.executable, "-u", "bench_projection.py", *cli_args]
        subprocess.run(command, cwd=_CONTAINER_PROJECT, check=True)

    forwarded = tuple(arg for arg in sys.argv[1:] if arg != "--modal")
    with modal.enable_output(), app.run():
        run_bench.remote(forwarded)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark fused NVLS FP8 projection against unfused NCCL and NVLS baselines."
    )
    parser.add_argument(
        "--shapes",
        type=str,
        default=None,
        help="Comma-separated MxNxK_SHARD shapes (default: curated decode-to-prefill LLM suite).",
    )
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations per measurement.")
    parser.add_argument("--iters", type=int, default=100, help="Timed iterations per measurement.")
    parser.add_argument(
        "--eager",
        action="store_true",
        help="Measure eager launches instead of CUDA Graph replay.",
    )
    parser.add_argument(
        "--warm-l2",
        action="store_true",
        help="Skip the 128 MiB L2 cache flush before each timed iteration.",
    )
    parser.add_argument(
        "--fast-accum",
        action="store_true",
        help="Enable use_fast_accum in torch._scaled_mm baselines (default: False to match 2xAcc FP32 promotion).",
    )
    parser.add_argument("--world-size", type=int, default=2, help="Number of GPUs when self-spawning.")
    parser.add_argument("--seed", type=int, default=42, help="Base PRNG seed.")
    parser.add_argument(
        "--modal",
        action="store_true",
        help="Run on Modal H100s (one per --world-size rank) instead of this machine.",
    )
    args = parser.parse_args()

    if args.modal:
        _run_on_modal(args.world_size)
        return

    _import_gpu_stack()
    if "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        run_benchmark(rank, world_size, args)
        return

    if not torch.cuda.is_available() or torch.cuda.device_count() < args.world_size:
        raise RuntimeError(
            f"benchmark requires {args.world_size} CUDA devices, "
            f"found {torch.cuda.device_count() if torch.cuda.is_available() else 0}"
        )
    port = _find_free_port()
    mp.spawn(_spawn_worker, args=(args.world_size, port, args), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
