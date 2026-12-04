from dataclasses import dataclass
import torch
import nvshmem.core
import cutlass.cute as cute
from cutlass.cute.runtime import make_ptr

from config import ProjectionConfig


_TILE_SLAB_ALIGNMENT = 16

@dataclass
class SymmetricBuffer:
    local: torch.Tensor
    multicast: torch.Tensor
    name: str

    @classmethod
    def allocate(cls, name: str, shape: tuple[int, ...], dtype: torch.dtype) -> "SymmetricBuffer":
        local = nvshmem.core.tensor(shape, dtype=dtype)
        multicast = None
        try:
            multicast = nvshmem.core.get_multicast_tensor(
                nvshmem.core.Teams.TEAM_NODE, local
            )
            local_addr = local.data_ptr()
            multicast_addr = multicast.data_ptr()
            if (
                local_addr % _TILE_SLAB_ALIGNMENT != 0
                or multicast_addr % _TILE_SLAB_ALIGNMENT != 0
            ):
                raise RuntimeError(
                    f"symmetric buffer {name!r} is not {_TILE_SLAB_ALIGNMENT}-byte "
                    f"aligned: local=0x{local_addr:x} multicast=0x{multicast_addr:x}"
                )
            if multicast_addr == local_addr:
                raise RuntimeError(
                    f"symmetric buffer {name!r} has no distinct multicast mapping: "
                    f"both addresses are 0x{local_addr:x}. NVLink SHARP is "
                    "unavailable, so multimem instructions would address only local memory."
                )
        except BaseException:
            if (
                multicast is not None
                and multicast is not local
                and multicast.data_ptr() != local.data_ptr()
            ):
                try:
                    nvshmem.core.free_tensor(multicast)
                except BaseException:
                    pass
            try:
                nvshmem.core.free_tensor(local)
            except BaseException:
                pass
            raise
        return cls(local=local, multicast=multicast, name=name)

    @property
    def nbytes(self) -> int:
        return self.local.numel() * self.local.element_size()

    def free(self) -> None:
        failure = None
        # Free multicast handle before the backing unicast allocation.
        for tensor in (self.multicast, self.local):
            try:
                nvshmem.core.free_tensor(tensor)
            except BaseException as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure


class ProjectionBuffers:
    def __init__(self, config: ProjectionConfig, max_m: int, n: int, max_exit_ctas: int) -> None:
        config.validate_kernel()
        if max_m < 1:
            raise ValueError(f"max_m={max_m} must be at least 1")
        if n <= 0 or n % config.tile_shape_mn[1] != 0:
            raise ValueError(
                f"n={n} must be a positive multiple of tile N ({config.tile_shape_mn[1]})"
            )
        if max_exit_ctas < 1:
            raise ValueError(
                f"max_exit_ctas={max_exit_ctas} must cover at least one CTA"
            )
        self._config = config
        self.max_m = max_m
        self.n = n
        self.max_tiles_m, self.tiles_n = config.tile_grid(max_m, n)
        self.max_padded_rows = self.max_tiles_m * config.tile_shape_mn[0]
        self.max_tiles = self.max_tiles_m * self.tiles_n
        self.max_exit_ctas = max_exit_ctas
        self.num_flags = self.max_tiles + max_exit_ctas

        slab_dtype = (
            torch.bfloat16 if config.reduction_payload == "bf16x2" else torch.float32
        )
        self.slab = SymmetricBuffer.allocate(
            "partial_tile_slab",
            (self.max_padded_rows, n),
            slab_dtype,
        )
        self.out: SymmetricBuffer | None = None
        try:
            if config.reduction_mode == "two_shot":
                self.out = SymmetricBuffer.allocate(
                    "reduced_output_slab",
                    (self.max_padded_rows, n),
                    torch.bfloat16,
                )
            self.flags = SymmetricBuffer.allocate(
                "tile_completion_flags",
                (self.num_flags,),
                torch.int32,
            )
        except BaseException:
            if self.out is not None:
                try:
                    self.out.free()
                except BaseException:
                    pass
            try:
                self.slab.free()
            except BaseException:
                pass
            raise
        self.flags.local.zero_()

    def can_serve(self, m: int, n: int) -> bool:
        """Whether this symmetric workspace has capacity for an `(m, n)` call"""
        return 1 <= m <= self.max_m and n == self.n

    def free(self) -> None:
        failure = None
        buffers = [self.flags, self.slab]
        if self.out is not None:
            buffers.insert(1, self.out)
        for buffer in buffers:
            try:
                buffer.free()
            except BaseException as error:
                if failure is None:
                    failure = error
        if failure is not None:
            raise failure


def make_cute_ptr(tensor: torch.Tensor, dtype, assumed_align: int = _TILE_SLAB_ALIGNMENT):
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=assumed_align,
    )
