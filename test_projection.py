from __future__ import annotations

from pathlib import Path
import argparse
import math
import os
import socket
import subprocess
import sys
import time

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
    global torch, dist, mp
    global REGISTER_FILE_PER_SM, SUPPORTED_CLUSTER_SHAPES, SUPPORTED_TILE_SHAPES
    global TWO_SHOT_THRESHOLD_BYTES, ProjectionConfig, cta_count
    global CapturedProjection, FusedProjection

    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp

    from config import (
        REGISTER_FILE_PER_SM,
        SUPPORTED_CLUSTER_SHAPES,
        SUPPORTED_TILE_SHAPES,
        TWO_SHOT_THRESHOLD_BYTES,
        ProjectionConfig,
    )
    from kernel import cta_count
    from projection import CapturedProjection, FusedProjection


def _assert_raises(exc_types: tuple[type[BaseException], ...], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_types:
        return
    raise AssertionError(
        f"expected {tuple(e.__name__ for e in exc_types)} from {fn}, but call succeeded"
    )


def run_cpu_tests() -> None:
    _import_gpu_stack()
    ProjectionConfig().validate_kernel()
    for tile_shape in SUPPORTED_TILE_SHAPES:
        for cluster_shape in SUPPORTED_CLUSTER_SHAPES:
            cfg = ProjectionConfig(
                tile_shape_mn=tile_shape,
                cluster_shape_mn=cluster_shape,
                mma_register_requirement=0 if tile_shape[0] == 128 else 232,
                aux_register_requirement=0 if tile_shape[0] == 128 else 40,
            )
            cfg.validate_kernel()
            cfg.validate_problem(
                m=max(64, tile_shape[0] * cluster_shape[0]),
                n=tile_shape[1] * cluster_shape[1],
                k_shard=128,
                num_ranks=2,
            )

    _assert_raises((ValueError,), ProjectionConfig(tile_shape_mn=(32, 64)).validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(cluster_shape_mn=(1, 4)).validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(mma_promotion_interval=0).validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(mma_promotion_interval=6).validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(swizzle_size=0).validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(reduction_payload="fp8").validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(reduction_mode="ring").validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(mma_register_requirement=230).validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(aux_register_requirement=16).validate_kernel)
    _assert_raises((ValueError,), ProjectionConfig(mma_register_requirement=264).validate_kernel)
    ProjectionConfig(mma_register_requirement=0, aux_register_requirement=0).validate_kernel()
    assert 240 * 256 + 48 * 128 > REGISTER_FILE_PER_SM
    _assert_raises(
        (ValueError,),
        ProjectionConfig(
            tile_shape_mn=(128, 128),
            mma_register_requirement=240,
            aux_register_requirement=48,
        ).validate_kernel,
    )

    base = ProjectionConfig(tile_shape_mn=(64, 128), cluster_shape_mn=(1, 2))
    _assert_raises((ValueError,), base.validate_problem, 0, 256, 128)
    _assert_raises((ValueError,), base.validate_problem, 16, 256, 192)
    _assert_raises((ValueError,), base.validate_problem, 16, 192, 128)
    _assert_raises((ValueError,), base.validate_problem, 16, 128, 128)
    _assert_raises(
        (ValueError,),
        ProjectionConfig(tile_shape_mn=(64, 64), cluster_shape_mn=(2, 1)).validate_problem,
        64,
        128,
        128,
    )
    _assert_raises(
        (ValueError,),
        ProjectionConfig(reduction_mode="two_shot").validate_problem,
        64,
        128,
        128,
        1,
    )
    two_shot_64 = ProjectionConfig(tile_shape_mn=(64, 64), reduction_mode="two_shot")
    two_shot_64.validate_problem(64, 128, 128, 8)
    _assert_raises((ValueError,), two_shot_64.validate_problem, 64, 128, 128, 3)
    _assert_raises((ValueError,), two_shot_64.validate_problem, 64, 128, 128, 16)

    decode_cfg = ProjectionConfig.for_problem(1, 4096, 2048, num_ranks=2)
    assert decode_cfg.tile_shape_mn[0] == 64
    assert decode_cfg.cluster_shape_mn == (1, 1)
    assert decode_cfg.reduction_mode == "one_shot"

    batch64_cfg = ProjectionConfig.for_problem(64, 4096, 2048, num_ranks=2)
    assert batch64_cfg.tile_shape_mn == (64, 64)
    assert batch64_cfg.cluster_shape_mn == (1, 2)
    assert batch64_cfg.reduction_mode == "two_shot"

    wide_batch64_cfg = ProjectionConfig.for_problem(64, 16384, 2048, num_ranks=2)
    assert wide_batch64_cfg.tile_shape_mn == (64, 128)
    assert wide_batch64_cfg.cluster_shape_mn == (1, 2)
    assert wide_batch64_cfg.reduction_mode == "two_shot"

    crossover_fp32 = ProjectionConfig.for_problem(8, 4096, 2048, reduction_payload="fp32")
    crossover_bf16 = ProjectionConfig.for_problem(8, 4096, 2048, reduction_payload="bf16x2")
    assert 8 * 4096 * 4 > TWO_SHOT_THRESHOLD_BYTES
    assert 8 * 4096 * 2 <= TWO_SHOT_THRESHOLD_BYTES
    assert crossover_fp32.reduction_mode == "two_shot"
    assert crossover_bf16.reduction_mode == "one_shot"

    prefill_cfg = ProjectionConfig.for_problem(256, 4096, 2048, num_ranks=2)
    assert prefill_cfg.tile_shape_mn == (128, 128)
    assert prefill_cfg.cluster_shape_mn == (1, 2)
    assert prefill_cfg.reduction_mode == "two_shot"

    unswizzled = ProjectionConfig(tile_shape_mn=(64, 128), cluster_shape_mn=(1, 1), swizzle_size=1)
    assert cta_count(unswizzled, 128, 384, 132) == 6
    assert cta_count(unswizzled, 2048, 4096, 132) == 132

    swizzled_m = ProjectionConfig(
        tile_shape_mn=(64, 128), cluster_shape_mn=(1, 1), swizzle_size=4, raster_along_m=True
    )
    assert cta_count(swizzled_m, 64, 640, 132) == 8

    swizzled_n = ProjectionConfig(
        tile_shape_mn=(64, 128), cluster_shape_mn=(1, 1), swizzle_size=4, raster_along_m=False
    )
    assert cta_count(swizzled_n, 320, 128, 132) == 8

    clustered = ProjectionConfig(tile_shape_mn=(64, 128), cluster_shape_mn=(1, 2), swizzle_size=1)
    assert cta_count(clustered, 128, 512, 66) == 8
    assert cta_count(clustered, 2048, 4096, 65) == 130
    _assert_raises((ValueError,), cta_count, clustered, 64, 256, 0)

    print("CPU Contract Checks", flush=True)
    print("  kernel config validation          PASS", flush=True)
    print("  problem geometry & alignment      PASS", flush=True)
    print("  auto-routing heuristics           PASS", flush=True)
    print("  persistent cta_count math         PASS", flush=True)


def _make_inputs(
    m: int,
    n: int,
    k_shard: int,
    device: torch.device,
    generator: torch.Generator,
    *,
    scale_a_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    a = torch.randn((m, k_shard), device=device, generator=generator).to(torch.float8_e4m3fn)
    b = torch.randn((n, k_shard), device=device, generator=generator).to(torch.float8_e4m3fn)
    rows = m if scale_a_rows is None else scale_a_rows
    scale_a = 0.5 + torch.rand((rows,), device=device, dtype=torch.float32, generator=generator)
    scale_b = (
        0.5 + torch.rand((n,), device=device, dtype=torch.float32, generator=generator)
    ) / math.sqrt(k_shard)
    return a, b, scale_a, scale_b


def _refill_inputs(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    generator: torch.Generator,
) -> None:
    k_shard = a.shape[1]
    a.copy_(torch.randn(a.shape, device=a.device, generator=generator).to(torch.float8_e4m3fn))
    b.copy_(torch.randn(b.shape, device=b.device, generator=generator).to(torch.float8_e4m3fn))
    scale_a.copy_(
        0.5 + torch.rand(scale_a.shape, device=scale_a.device, dtype=torch.float32, generator=generator)
    )
    scale_b.copy_(
        (0.5 + torch.rand(scale_b.shape, device=scale_b.device, dtype=torch.float32, generator=generator))
        / math.sqrt(k_shard)
    )


def _reference_outputs(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    row_limit: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = a.shape[0] if row_limit is None else row_limit
    a_f = a[:rows].float()
    b_f = b.float()
    sa = scale_a[:rows]

    partial = (a_f @ b_f.t()) * sa[:, None] * scale_b[None, :]
    total = partial.clone()
    dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)

    bf16_partial = partial.bfloat16().float()
    dist.all_reduce(bf16_partial, op=dist.ReduceOp.SUM, group=group)

    sum_abs_partial = partial.abs()
    dist.all_reduce(sum_abs_partial, op=dist.ReduceOp.SUM, group=group)

    sq = (a_f.square() @ b_f.square().t()) * sa.square()[:, None] * scale_b.square()[None, :]
    dist.all_reduce(sq, op=dist.ReduceOp.SUM, group=group)

    return total.to(torch.bfloat16), bf16_partial.to(torch.bfloat16), sum_abs_partial, sq.sqrt()


def _assert_flags_zero(proj: FusedProjection, label: str) -> None:
    flags = proj.runtime._buffers.flags.local
    nonzero = int(torch.count_nonzero(flags).item())
    if nonzero != 0:
        sample = flags[:16].cpu().tolist()
        raise AssertionError(
            f"[{label}] rank={proj.runtime.rank} expected all barrier flags reset to 0, "
            f"found {nonzero}/{flags.numel()} non-zero (first 16: {sample})"
        )


def _verify_output(
    actual: torch.Tensor,
    ref_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    group: dist.ProcessGroup,
    rank: int,
    world_size: int,
    *,
    payload: str,
    label: str,
) -> tuple[float, float]:
    fp32_ref, bf16_partial_ref, sum_abs_partial, q_floor = ref_tuple
    if actual.dtype != torch.bfloat16:
        raise AssertionError(f"[{label}] rank={rank} expected bfloat16 output, got {actual.dtype}")
    if tuple(actual.shape) != tuple(fp32_ref.shape):
        raise AssertionError(
            f"[{label}] rank={rank} shape mismatch: actual={tuple(actual.shape)} ref={tuple(fp32_ref.shape)}"
        )
    if not bool(torch.isfinite(actual).all()):
        non_finite = int((~torch.isfinite(actual)).sum().item())
        raise AssertionError(f"[{label}] rank={rank} output contains {non_finite} non-finite elements")

    actual_f = actual.float()
    fp32_f = fp32_ref.float()
    target_ref = bf16_partial_ref if payload == "bf16x2" else fp32_ref
    target_f = target_ref.float()

    elem_err = (actual_f - target_f).abs()
    max_abs_err = float(elem_err.max().item())
    scale_tol = 2.0**-6 if payload == "bf16x2" else 1e-2
    elem_bound = 1e-2 + scale_tol * sum_abs_partial + (2.0**-10) * q_floor
    violations = elem_err > elem_bound
    if bool(violations.any()):
        worst_flat = int(torch.argmax(elem_err - elem_bound).item())
        cols = actual.shape[1]
        r_idx, c_idx = divmod(worst_flat, cols)
        raise AssertionError(
            f"[{label}] rank={rank} payload={payload} elementwise bound failed: "
            f"shape={tuple(actual.shape)} failing={int(violations.sum().item())}/{actual.numel()} "
            f"worst=({r_idx},{c_idx}) actual={actual_f[r_idx, c_idx].item():.6f} "
            f"target_ref={target_f[r_idx, c_idx].item():.6f} err={elem_err[r_idx, c_idx].item():.6f} "
            f"bound={elem_bound[r_idx, c_idx].item():.6f}"
        )

    rel_l2 = float(
        (actual_f - fp32_f).norm().item() / max(float(fp32_f.norm().item()), 1e-12)
    )
    rel_limit = 2.0**-6 if payload == "bf16x2" else 2.0**-7
    if rel_l2 > rel_limit:
        raise AssertionError(
            f"[{label}] rank={rank} payload={payload} relative L2 {rel_l2:.3e} > {rel_limit:.3e} "
            f"(shape={tuple(actual.shape)} max_err={(actual_f - fp32_f).abs().max().item():.6f})"
        )

    gathered = [torch.empty_like(actual) for _ in range(world_size)]
    dist.all_gather(gathered, actual.contiguous(), group=group)
    ref_rank0 = gathered[0]
    for peer_rank, peer_out in enumerate(gathered):
        if not torch.equal(peer_out, ref_rank0):
            diff_mask = peer_out.view(torch.int16) != ref_rank0.view(torch.int16)
            first_flat = int(torch.nonzero(diff_mask.view(-1), as_tuple=False)[0].item())
            r_idx, c_idx = divmod(first_flat, actual.shape[1])
            raise AssertionError(
                f"[{label}] cross-rank bitwise mismatch: rank {peer_rank} != rank 0 at "
                f"({r_idx},{c_idx}) ({peer_out[r_idx, c_idx].item():.6f} vs "
                f"{ref_rank0[r_idx, c_idx].item():.6f})"
            )
    return rel_l2, max_abs_err


def _gpu_sleep_ms(device: torch.device, milliseconds: float) -> None:
    clock_khz = getattr(torch.cuda.get_device_properties(device), "clock_rate", 1_980_000)
    cycles = int((milliseconds / 1000.0) * clock_khz * 1000)
    torch.cuda._sleep(cycles)


def _test_execution_matrix(rank: int, world_size: int, device: torch.device, group: dist.ProcessGroup, gen: torch.Generator) -> None:
    matrix = [
        (
            "decode_oneshot_fp32_1wg",
            1,
            2048,
            512,
            ProjectionConfig(
                tile_shape_mn=(64, 64),
                cluster_shape_mn=(1, 1),
                reduction_payload="fp32",
                reduction_mode="one_shot",
                mma_promotion_interval=4,
            ),
            False,
        ),
        (
            "decode_oneshot_bf16x2_custom_out",
            17,
            4096,
            512,
            ProjectionConfig(
                tile_shape_mn=(64, 128),
                cluster_shape_mn=(1, 1),
                reduction_payload="bf16x2",
                reduction_mode="one_shot",
                mma_promotion_interval=4,
            ),
            True,
        ),
        (
            "batch64_twoshot_fp32_cluster12",
            64,
            4096,
            1024,
            ProjectionConfig(
                tile_shape_mn=(64, 128),
                cluster_shape_mn=(1, 2),
                reduction_payload="fp32",
                reduction_mode="two_shot",
                mma_promotion_interval=4,
            ),
            False,
        ),
        (
            "prefill_2wg_twoshot_bf16x2_cluster21_swizzle",
            256,
            4096,
            512,
            ProjectionConfig(
                tile_shape_mn=(128, 128),
                cluster_shape_mn=(2, 1),
                swizzle_size=2,
                raster_along_m=False,
                reduction_payload="bf16x2",
                reduction_mode="two_shot",
                mma_promotion_interval=4,
            ),
            False,
        ),
        (
            "promo8_residue_and_boundary_m",
            100,
            2048,
            384,
            ProjectionConfig(
                tile_shape_mn=(64, 128),
                cluster_shape_mn=(1, 1),
                reduction_payload="fp32",
                reduction_mode="one_shot",
                mma_promotion_interval=8,
            ),
            False,
        ),
        (
            "prefill_2wg_twoshot_fp32_cluster22_boundary",
            250,
            512,
            512,
            ProjectionConfig(
                tile_shape_mn=(128, 64),
                cluster_shape_mn=(2, 2),
                reduction_payload="fp32",
                reduction_mode="two_shot",
                mma_promotion_interval=4,
            ),
            False,
        ),
        ("auto_for_problem_decode", 16, 4096, 2048, None, False),
        ("auto_for_problem_prefill", 256, 4096, 2048, None, False),
        (
            "persistent_multiwave_twoshot_cluster12_swizzle",
            515,
            4096,
            256,
            ProjectionConfig(
                tile_shape_mn=(64, 128),
                cluster_shape_mn=(1, 2),
                swizzle_size=2,
                raster_along_m=True,
                reduction_payload="bf16x2",
                reduction_mode="two_shot",
                mma_promotion_interval=4,
            ),
            False,
        ),
        (
            "min_k128_promo8_oneshot_fp32",
            64,
            2048,
            128,
            ProjectionConfig(
                tile_shape_mn=(64, 64),
                cluster_shape_mn=(1, 1),
                reduction_payload="fp32",
                reduction_mode="one_shot",
                mma_promotion_interval=8,
            ),
            False,
        ),
    ]

    if rank == 0:
        print("", flush=True)
        print("Test 1: Execution Matrix", flush=True)
        print(
            f"  {'case':<48} {'shape':<15} {'tile':<8} {'clst':<5} {'mode':<9} "
            f"{'payload':<7} {'stg':>3} {'comp_s':>6} {'rel_l2':>9} {'max_err':>8} "
            f"{'bitwise':<7} {'flags':>5} {'status':<6}",
            flush=True,
        )

    for label, m, n, k_shard, cfg, use_custom_out in matrix:
        a, b, scale_a, scale_b = _make_inputs(m, n, k_shard, device, gen)
        ref = _reference_outputs(a, b, scale_a, scale_b, group)
        proj = (
            FusedProjection(cfg, group=group)
            if cfg is not None
            else FusedProjection.for_problem(m, n, k_shard, num_ranks=world_size, group=group)
        )
        try:
            proj.prepare(a, b, scale_a, scale_b)
            custom_out = (
                torch.empty((m, n), dtype=torch.bfloat16, device=device)
                if use_custom_out
                else None
            )
            actual = proj(a, b, scale_a, scale_b, out=custom_out)
            torch.cuda.synchronize(device)
            if custom_out is not None and actual is not custom_out:
                raise AssertionError(f"[{label}] expected caller-supplied out tensor to be returned")
            rel_l2, max_err = _verify_output(
                actual,
                ref,
                group,
                rank,
                world_size,
                payload=proj.runtime.config.reduction_payload,
                label=label,
            )
            _assert_flags_zero(proj, label)
            if rank == 0:
                resolved = proj.runtime.config
                shape_s = f"{m}x{n}x{k_shard}"
                tile_s = f"{resolved.tile_shape_mn[0]}x{resolved.tile_shape_mn[1]}"
                clst_s = f"{resolved.cluster_shape_mn[0]}x{resolved.cluster_shape_mn[1]}"
                stg = proj.runtime.num_stages_ab or 0
                comp_s = proj.runtime.compile_time_s or 0.0
                print(
                    f"  {label:<48} {shape_s:<15} {tile_s:<8} {clst_s:<5} "
                    f"{resolved.reduction_mode:<9} {resolved.reduction_payload:<7} "
                    f"{stg:>3d} {comp_s:>6.2f} {rel_l2:>9.2e} {max_err:>8.4f} "
                    f"{'exact':<7} {'0':>5} {'PASS':<6}",
                    flush=True,
                )
        finally:
            proj.close()


def _test_dynamic_row_limit(rank: int, world_size: int, device: torch.device, group: dist.ProcessGroup, gen: torch.Generator) -> None:
    max_m, n, k_shard = 128, 2048, 512
    row_sequence = (128, 1, 65, 128, 33)
    burst_sequence = (1, 128, 33, 128)
    worst_rel_l2 = 0.0
    for mode in ("one_shot", "two_shot"):
        cfg = ProjectionConfig(
            tile_shape_mn=(64, 128),
            cluster_shape_mn=(1, 1),
            reduction_payload="fp32",
            reduction_mode=mode,
        )
        a_cap, b, scale_a_cap, scale_b = _make_inputs(max_m, n, k_shard, device, gen)
        with FusedProjection(cfg, group=group) as proj:
            proj.prepare(a_cap, b, scale_a_cap, scale_b, max_m=max_m)
            for idx, row_limit in enumerate(row_sequence):
                _refill_inputs(a_cap, b, scale_a_cap, scale_b, gen)
                exact_scale_a = scale_a_cap[:row_limit].contiguous() if idx % 2 == 1 else scale_a_cap
                ref = _reference_outputs(a_cap, b, exact_scale_a, scale_b, group, row_limit=row_limit)
                actual = proj(a_cap, b, exact_scale_a, scale_b, row_limit=row_limit)
                torch.cuda.synchronize(device)
                rel_l2, _ = _verify_output(
                    actual,
                    ref,
                    group,
                    rank,
                    world_size,
                    payload="fp32",
                    label=f"row_limit_{mode}_{row_limit}",
                )
                _assert_flags_zero(proj, f"row_limit_{mode}_{row_limit}")
                worst_rel_l2 = max(worst_rel_l2, rel_l2)

            # Queue distinct row_limits back-to-back without host sync to stress exit-flag isolation.
            _refill_inputs(a_cap, b, scale_a_cap, scale_b, gen)
            burst_ref = _reference_outputs(a_cap, b, scale_a_cap, scale_b, group, row_limit=burst_sequence[-1])
            burst_out = None
            for row_limit in burst_sequence:
                burst_out = proj(a_cap, b, scale_a_cap, scale_b, row_limit=row_limit)
            torch.cuda.synchronize(device)
            assert burst_out is not None
            rel_l2, _ = _verify_output(
                burst_out,
                burst_ref,
                group,
                rank,
                world_size,
                payload="fp32",
                label=f"row_limit_{mode}_burst",
            )
            _assert_flags_zero(proj, f"row_limit_{mode}_burst")
            worst_rel_l2 = max(worst_rel_l2, rel_l2)

            grown_m = 192
            a_grown, _, sa_grown, _ = _make_inputs(grown_m, n, k_shard, device, gen)
            prev_compiled = proj.runtime._compiled
            proj.prepare(a_grown, b, sa_grown, scale_b, max_m=grown_m)
            if proj.runtime._compiled is not prev_compiled:
                raise AssertionError(
                    f"[row_limit_{mode}_resize_{grown_m}] expected workspace resize to reuse compiled kernel"
                )
            grown_ref = _reference_outputs(a_grown, b, sa_grown, scale_b, group)
            grown_out = proj(a_grown, b, sa_grown, scale_b)
            torch.cuda.synchronize(device)
            rel_l2, _ = _verify_output(
                grown_out,
                grown_ref,
                group,
                rank,
                world_size,
                payload="fp32",
                label=f"row_limit_{mode}_resize_{grown_m}",
            )
            _assert_flags_zero(proj, f"row_limit_{mode}_resize_{grown_m}")
            worst_rel_l2 = max(worst_rel_l2, rel_l2)

    if rank == 0:
        print("", flush=True)
        print("Test 2: Dynamic row_limit & Workspace Reuse", flush=True)
        print(
            f"  modes=one_shot,two_shot | max_m={max_m} | seq={row_sequence} + unsynced_burst={burst_sequence} + "
            f"resize({grown_m}) | worst_rel_l2={worst_rel_l2:.2e} | flags=0 | PASS",
            flush=True,
        )


def _test_straggler_stress(rank: int, world_size: int, device: torch.device, group: dist.ProcessGroup, gen: torch.Generator) -> None:
    m, n, k_shard = 64, 2048, 512
    iterations = 12
    skew_ms = 2.0
    worst_rel_l2 = 0.0
    for mode in ("one_shot", "two_shot"):
        cfg = ProjectionConfig(
            tile_shape_mn=(64, 128),
            cluster_shape_mn=(1, 1),
            reduction_payload="fp32",
            reduction_mode=mode,
        )
        a, b, scale_a, scale_b = _make_inputs(m, n, k_shard, device, gen)
        with FusedProjection(cfg, group=group) as proj:
            proj.prepare(a, b, scale_a, scale_b)
            for it in range(iterations):
                _refill_inputs(a, b, scale_a, scale_b, gen)
                ref = _reference_outputs(a, b, scale_a, scale_b, group)
                dist.barrier(group=group)
                if rank == (it % world_size):
                    _gpu_sleep_ms(device, skew_ms)
                actual = proj(a, b, scale_a, scale_b)
                torch.cuda.synchronize(device)
                rel_l2, _ = _verify_output(
                    actual,
                    ref,
                    group,
                    rank,
                    world_size,
                    payload="fp32",
                    label=f"straggler_{mode}_iter{it}",
                )
                _assert_flags_zero(proj, f"straggler_{mode}_iter{it}")
                worst_rel_l2 = max(worst_rel_l2, rel_l2)

    if rank == 0:
        print("", flush=True)
        print("Test 3: Asymmetric Straggler Stress", flush=True)
        print(
            f"  modes=one_shot,two_shot | iters={iterations}x2 | injected_skew={skew_ms:.1f}ms | "
            f"worst_rel_l2={worst_rel_l2:.2e} | flags=0 | PASS",
            flush=True,
        )


def _test_cuda_graph_lifecycle(rank: int, world_size: int, device: torch.device, group: dist.ProcessGroup, gen: torch.Generator) -> None:
    m, n, k_shard = 64, 2048, 512
    verified_replays = 5
    burst_replays = 4
    worst_rel_l2 = 0.0
    for mode in ("one_shot", "two_shot"):
        cfg = ProjectionConfig(
            tile_shape_mn=(64, 128),
            cluster_shape_mn=(1, 1),
            reduction_payload="fp32",
            reduction_mode=mode,
        )
        a, b, scale_a, scale_b = _make_inputs(m, n, k_shard, device, gen)
        a_eager, b_eager, sa_eager, sb_eager = _make_inputs(m, n, k_shard, device, gen)
        aux_stream = torch.cuda.Stream(device=device)

        proj = FusedProjection(cfg, group=group)
        try:
            captured = CapturedProjection(proj, a, b, scale_a, scale_b)
            try:
                _assert_raises((RuntimeError,), proj.prepare, a, b, scale_a, scale_b, max_m=256)
                _assert_raises((RuntimeError,), proj.close)

                for replay_idx in range(verified_replays):
                    _refill_inputs(a, b, scale_a, scale_b, gen)
                    ref = _reference_outputs(a, b, scale_a, scale_b, group)
                    out = captured.replay()
                    torch.cuda.synchronize(device)
                    rel_l2, _ = _verify_output(
                        out,
                        ref,
                        group,
                        rank,
                        world_size,
                        payload="fp32",
                        label=f"graph_{mode}_replay{replay_idx}",
                    )
                    _assert_flags_zero(proj, f"graph_{mode}_replay{replay_idx}")
                    worst_rel_l2 = max(worst_rel_l2, rel_l2)

                _refill_inputs(a, b, scale_a, scale_b, gen)
                burst_ref = _reference_outputs(a, b, scale_a, scale_b, group)
                burst_out = None
                for _ in range(burst_replays):
                    burst_out = captured.replay()
                torch.cuda.synchronize(device)
                assert burst_out is not None
                rel_l2, _ = _verify_output(
                    burst_out,
                    burst_ref,
                    group,
                    rank,
                    world_size,
                    payload="fp32",
                    label=f"graph_{mode}_burst",
                )
                _assert_flags_zero(proj, f"graph_{mode}_burst")
                worst_rel_l2 = max(worst_rel_l2, rel_l2)

                _refill_inputs(a_eager, b_eager, sa_eager, sb_eager, gen)
                eager_ref = _reference_outputs(a_eager, b_eager, sa_eager, sb_eager, group)
                with torch.cuda.stream(aux_stream):
                    eager_out = proj(a_eager, b_eager, sa_eager, sb_eager)
                torch.cuda.synchronize(device)
                rel_l2, _ = _verify_output(
                    eager_out,
                    eager_ref,
                    group,
                    rank,
                    world_size,
                    payload="fp32",
                    label=f"graph_{mode}_cross_stream_eager",
                )
                _assert_flags_zero(proj, f"graph_{mode}_cross_stream_eager")
                worst_rel_l2 = max(worst_rel_l2, rel_l2)
            finally:
                captured.close()
        finally:
            proj.close()

    if rank == 0:
        print("", flush=True)
        print("Test 4: CUDA Graph Lifecycle & Cross-Stream Ordering", flush=True)
        print(
            f"  modes=one_shot,two_shot | replays={verified_replays} + unsynced_burst={burst_replays} + "
            f"cross_stream_eager + guards | worst_rel_l2={worst_rel_l2:.2e} | flags=0 | PASS",
            flush=True,
        )


def _test_runtime_error_contracts(rank: int, device: torch.device, group: dist.ProcessGroup, gen: torch.Generator) -> None:
    m, n, k_shard = 64, 2048, 512
    a, b, scale_a, scale_b = _make_inputs(m, n, k_shard, device, gen)

    cfg = ProjectionConfig(
        tile_shape_mn=(64, 128),
        cluster_shape_mn=(1, 1),
        reduction_payload="fp32",
        reduction_mode="two_shot",
    )
    with FusedProjection(cfg, group=group) as proj:
        proj.prepare(a, b, scale_a, scale_b)
        _assert_raises((TypeError,), proj, a.float(), b, scale_a, scale_b)
        non_contig_a = torch.empty((k_shard, m), dtype=torch.float8_e4m3fn, device=device).t()
        _assert_raises((ValueError,), proj, non_contig_a, b, scale_a, scale_b)
        bad_out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        _assert_raises((ValueError,), proj, a, b, scale_a, scale_b, out=bad_out)

        disagree_limit = 16 if rank == 0 else 32
        a_big, b_big, sa_big, sb_big = _make_inputs(64, n, k_shard, device, gen)
        _assert_raises(
            (RuntimeError,),
            proj.prepare,
            a_big,
            b_big,
            sa_big,
            sb_big,
            row_limit=disagree_limit,
            max_m=256,
        )

    if rank == 0:
        print("", flush=True)
        print("Test 5: Runtime Validation & Collective Disagreement", flush=True)
        print(
            "  checks=dtype_mismatch, non_contiguous_a, invalid_twoshot_out, cross_rank_disagreement | PASS",
            flush=True,
        )


def run_gpu_tests(rank: int, world_size: int, base_seed: int) -> None:
    """Execute multi-GPU correctness, stress, graph, and error-contract tests."""
    _import_gpu_stack()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    group = dist.group.WORLD
    gen = torch.Generator(device=device).manual_seed(base_seed + rank * 1009)
    started = time.monotonic()

    # Keep one unprepared projection open so NVSHMEM stays initialized across test cases.
    anchor = FusedProjection(ProjectionConfig(), group=group)
    try:
        if rank == 0:
            cap = anchor.runtime.compute_capability
            print("", flush=True)
            print(
                f"Test Suite: {anchor.runtime.device_name} (sm_{cap[0]}{cap[1]}) | "
                f"ranks={world_size} | seed={base_seed}",
                flush=True,
            )
        _test_execution_matrix(rank, world_size, device, group, gen)
        _test_dynamic_row_limit(rank, world_size, device, group, gen)
        _test_straggler_stress(rank, world_size, device, group, gen)
        _test_cuda_graph_lifecycle(rank, world_size, device, group, gen)
        _test_runtime_error_contracts(rank, device, group, gen)
        dist.barrier(group=group)
        if rank == 0:
            elapsed = time.monotonic() - started
            print("", flush=True)
            print(
                f"Result: ALL PASSED (CPU contracts + 5 multi-GPU test suites in {elapsed:.1f}s)",
                flush=True,
            )
    finally:
        anchor.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn_worker(local_rank: int, world_size: int, port: int, base_seed: int) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    run_gpu_tests(local_rank, world_size, base_seed)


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
            str(project_dir / "test_projection.py"),
            f"{_CONTAINER_PROJECT}/test_projection.py",
        )
        .add_local_file(
            str(project_dir / "pyproject.toml"),
            f"{_CONTAINER_PROJECT}/pyproject.toml",
        )
    )
    app = modal.App("nvls-reduce-fp8-gemm-test-projection")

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
    def run_test(cli_args: tuple[str, ...]) -> None:
        command = [sys.executable, "-u", "test_projection.py", *cli_args]
        subprocess.run(command, cwd=_CONTAINER_PROJECT, check=True)

    forwarded = tuple(arg for arg in sys.argv[1:] if arg != "--modal")
    with modal.enable_output(), app.run():
        run_test.remote(forwarded)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify fused NVLS FP8 projection correctness.")
    parser.add_argument("--cpu-only", action="store_true", help="Run only CPU contract checks.")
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

    if args.cpu_only:
        run_cpu_tests()
        return

    if "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if rank == 0:
            run_cpu_tests()
        run_gpu_tests(rank, world_size, args.seed)
        return

    run_cpu_tests()
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.world_size:
        raise RuntimeError(
            f"multi-GPU tests require {args.world_size} CUDA devices, "
            f"found {torch.cuda.device_count() if torch.cuda.is_available() else 0}; "
            "pass --cpu-only to run CPU contract checks without GPUs"
        )
    port = _find_free_port()
    mp.spawn(_spawn_worker, args=(args.world_size, port, args.seed), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
