from typing import Optional
import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass.cute.typing import Int32, Int64, Pointer

from multimem import (
    multimem_red_add1_release_gpu,
    multimem_red_add1_release_sys,
    nanosleep,
    read_timer_ns,
    trap_device,
)

_WAIT_TIMEOUT_NS = 120 * 10**9
_POLL_BACKOFF_NS = 200


@cute.jit
def tile_linear_index(tile_coord, num_tiles_m: Int32) -> Int32:
    return Int32(tile_coord[0] + tile_coord[1] * num_tiles_m)


@cute.jit
def block_linear_index(
    block_idx: tuple[Int32, Int32, Int32],
    grid_dim: tuple[Int32, Int32, Int32],
) -> Int32:
    return Int32(
        block_idx[0]
        + block_idx[1] * grid_dim[0]
        + block_idx[2] * grid_dim[0] * grid_dim[1]
    )


@cute.jit
def publish_tile(
    flags_mc_ptr: Pointer,
    tile_index: Int32,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    with cute.arch.elect_one(loc=loc, ip=ip):
        # Order unicast slab writes before multicast signaling/reduction aliases.
        cute.arch.fence_proxy("alias", loc=loc, ip=ip)
        multimem_red_add1_release_gpu(flags_mc_ptr + tile_index, loc=loc, ip=ip)


@cute.jit
def _wait_and_reset_flag(
    flag_ptr: Pointer,
    num_ranks: cutlass.Constexpr,
    *,
    scope: str,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    deadline = read_timer_ns(loc=loc, ip=ip) + Int64(_WAIT_TIMEOUT_NS)
    loaded = cute.arch.load(
        flag_ptr, Int32, sem="relaxed", scope=scope, loc=loc, ip=ip
    )
    while loaded < Int32(num_ranks):
        nanosleep(_POLL_BACKOFF_NS, loc=loc, ip=ip)
        if read_timer_ns(loc=loc, ip=ip) > deadline:
            trap_device(loc=loc, ip=ip)
        loaded = cute.arch.load(
            flag_ptr, Int32, sem="relaxed", scope=scope, loc=loc, ip=ip
        )
    # Subtract num_ranks rather than resetting to 0 so a faster peer's next-launch increment is preserved.
    cute.arch.atomic_add(
        flag_ptr,
        Int32(-num_ranks),
        sem="acquire",
        scope=scope,
        loc=loc,
        ip=ip,
    )


@cute.jit
def dequeue_completed_tile(
    flags_ptr: Pointer,
    tile_coord,
    num_tiles_m: Int32,
    num_ranks: cutlass.Constexpr,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    tile_index = tile_linear_index(tile_coord, num_tiles_m)
    with cute.arch.elect_one(loc=loc, ip=ip):
        _wait_and_reset_flag(
            flags_ptr + tile_index,
            num_ranks,
            scope="gpu",
            loc=loc,
            ip=ip,
        )
        cute.arch.fence_proxy("alias", loc=loc, ip=ip)


@cute.jit
def retire_kernel(
    flags_mc_ptr: Pointer,
    flags_ptr: Pointer,
    exit_index: Int32,
    num_ranks: cutlass.Constexpr,
    *,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """System-scope handshake ensuring all ranks finish before counters are reused."""
    with cute.arch.elect_one(loc=loc, ip=ip):
        cute.arch.fence_proxy("alias", loc=loc, ip=ip)
        multimem_red_add1_release_sys(flags_mc_ptr + exit_index, loc=loc, ip=ip)
        cute.arch.fence_proxy("alias", loc=loc, ip=ip)
        _wait_and_reset_flag(
            flags_ptr + exit_index,
            num_ranks,
            scope="sys",
            loc=loc,
            ip=ip,
        )
