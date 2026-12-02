from dataclasses import dataclass

REQUIRED_COMPUTE_CAPABILITY = (9, 0)
REQUIRED_DEVICE_NAME_TOKEN = "H100"

MMA_ATOM_M = 64
SUPPORTED_TILE_SHAPES = ((64, 64), (64, 128), (128, 64), (128, 128))
SUPPORTED_CLUSTER_SHAPES = ((1, 1), (1, 2), (2, 1), (2, 2))

MMA_INSTRUCTION_K = 32
MMA_INSTRUCTION_K_TILES = 4
TILE_K = MMA_INSTRUCTION_K * MMA_INSTRUCTION_K_TILES

SUPPORTED_REDUCTION_PAYLOADS = ("fp32", "bf16x2")
SUPPORTED_REDUCTION_MODES = ("one_shot", "two_shot")

OUTPUT_VALUES_PER_STORE = 8

SMEM_CAPACITY_BYTES = 227 * 1024
H100_L2_CACHE_BYTES = 50 * 1024 * 1024
H100_SM_COUNT = 132
REGISTER_FILE_PER_SM = 64 * 1024

DEFAULT_MMA_REGISTERS = 232
DEFAULT_AUX_REGISTERS = 40
REGISTER_GRANULARITY = 8
MIN_REGISTER_COUNT = 24
MAX_REGISTER_COUNT = 256

TWO_SHOT_THRESHOLD_BYTES = 64 * 1024


@dataclass(frozen=True)
class ProjectionConfig:
    """Tiling, cluster, and reduction configuration for one fused projection."""
    tile_shape_mn: tuple[int, int] = (64, 128)
    mma_promotion_interval: int = 4
    swizzle_size: int = 1
    raster_along_m: bool = True
    reduction_payload: str = "fp32"
    mma_register_requirement: int = DEFAULT_MMA_REGISTERS
    aux_register_requirement: int = DEFAULT_AUX_REGISTERS
    cluster_shape_mn: tuple[int, int] = (1, 1)
    reduction_mode: str = "one_shot"

    @property
    def num_mma_warp_groups(self) -> int:
        return 2 if self.tile_shape_mn[0] == 128 else 1

    @property
    def num_mma_threads(self) -> int:
        return self.num_mma_warp_groups * 128

    @property
    def num_aux_threads(self) -> int:
        return 128

    @property
    def threads_per_cta(self) -> int:
        return self.num_aux_threads + self.num_mma_threads

    @property
    def cluster_size(self) -> int:
        return self.cluster_shape_mn[0] * self.cluster_shape_mn[1]

    def validate_kernel(self) -> None:
        if self.tile_shape_mn not in SUPPORTED_TILE_SHAPES:
            raise ValueError(
                f"tile_shape_mn={self.tile_shape_mn} is not one of "
                f"{SUPPORTED_TILE_SHAPES}"
            )
        if self.cluster_shape_mn not in SUPPORTED_CLUSTER_SHAPES:
            raise ValueError(
                f"cluster_shape_mn={self.cluster_shape_mn} is not one of "
                f"{SUPPORTED_CLUSTER_SHAPES}"
            )
        if self.mma_promotion_interval <= 0:
            raise ValueError("mma_promotion_interval must be positive")
        if self.mma_promotion_interval % MMA_INSTRUCTION_K_TILES != 0:
            raise ValueError(
                f"mma_promotion_interval={self.mma_promotion_interval} must be a "
                f"multiple of {MMA_INSTRUCTION_K_TILES} so promotions land exactly"
            )
        if self.swizzle_size <= 0:
            raise ValueError("swizzle_size must be positive")
        if self.reduction_payload not in SUPPORTED_REDUCTION_PAYLOADS:
            raise ValueError(
                f"reduction_payload={self.reduction_payload!r} is not one of "
                f"{SUPPORTED_REDUCTION_PAYLOADS}"
            )
        if self.reduction_mode not in SUPPORTED_REDUCTION_MODES:
            raise ValueError(
                f"reduction_mode={self.reduction_mode!r} is not one of "
                f"{SUPPORTED_REDUCTION_MODES}"
            )
        for name, value in (
            ("mma_register_requirement", self.mma_register_requirement),
            ("aux_register_requirement", self.aux_register_requirement),
        ):
            if value is None:
                raise ValueError(f"{name} must be an int; 0 disables the request")
            if value == 0:
                continue
            if not MIN_REGISTER_COUNT <= value <= MAX_REGISTER_COUNT:
                raise ValueError(
                    f"{name}={value} is outside "
                    f"[{MIN_REGISTER_COUNT}, {MAX_REGISTER_COUNT}]; 0 disables the "
                    "request for that side"
                )
            if value % REGISTER_GRANULARITY != 0:
                raise ValueError(
                    f"{name}={value} is not a multiple of "
                    f"{REGISTER_GRANULARITY}, which the hardware requires"
                )
        requested_registers = (
            self.mma_register_requirement * self.num_mma_threads
            + self.aux_register_requirement * self.num_aux_threads
        )
        if requested_registers > REGISTER_FILE_PER_SM:
            raise ValueError(
                f"register split requests {requested_registers} registers per CTA "
                f"({self.mma_register_requirement} x {self.num_mma_threads} + "
                f"{self.aux_register_requirement} x {self.num_aux_threads}), "
                f"exceeding the {REGISTER_FILE_PER_SM}-register SM file"
            )

    def validate_problem(self, m: int, n: int, k_shard: int, num_ranks: int = 2) -> None:
        """Validate problem dimensions against tiling, cluster, and reduction rules."""
        self.validate_kernel()
        if m < 1:
            raise ValueError(f"m={m} must be at least 1")
        if k_shard <= 0 or k_shard % TILE_K != 0:
            raise ValueError(
                f"per-rank K shard ({k_shard}) must be a non-zero multiple of {TILE_K}"
            )
        if n <= 0 or n % self.tile_shape_mn[1] != 0:
            raise ValueError(
                f"n={n} must be a positive multiple of tile N ({self.tile_shape_mn[1]})"
            )
        cluster_m, cluster_n = self.cluster_shape_mn
        if cluster_m > 1 or cluster_n > 1:
            tiles_m, tiles_n = self.tile_grid(m, n)
            if tiles_m % cluster_m != 0 or tiles_n % cluster_n != 0:
                raise ValueError(
                    f"tile grid ({tiles_m}, {tiles_n}) must be divisible by "
                    f"cluster_shape_mn={self.cluster_shape_mn} for TMA multicast"
                )
        if self.reduction_mode == "two_shot":
            if num_ranks < 2:
                raise ValueError(f"two_shot reduction requires num_ranks >= 2, got {num_ranks}")
            min_tile_n = num_ranks * OUTPUT_VALUES_PER_STORE
            if self.tile_shape_mn[1] % min_tile_n != 0:
                raise ValueError(
                    f"two_shot mode requires tile N ({self.tile_shape_mn[1]}) to be a "
                    f"multiple of num_ranks * {OUTPUT_VALUES_PER_STORE} ({min_tile_n})"
                )

    def tiles_m(self, m: int) -> int:
        tile_m = self.tile_shape_mn[0]
        return (m + tile_m - 1) // tile_m

    def tile_grid(self, m: int, n: int) -> tuple[int, int]:
        return self.tiles_m(m), n // self.tile_shape_mn[1]

    @classmethod
    def for_problem(
        cls,
        m: int,
        n: int,
        k_shard: int,
        *,
        num_ranks: int = 2,
        reduction_payload: str = "fp32",
        reduction_mode: str | None = None,
        sm_count: int = H100_SM_COUNT,
    ) -> "ProjectionConfig":
        """Choose an H100-tuned configuration for a given problem geometry."""
        if m <= 64:
            tile_n = 128 if (n % 128 == 0 and (n // 128) >= sm_count // 2) else 64
            tile_shape_mn = (64, tile_n)
        else:
            tile_n = 128 if n % 128 == 0 else 64
            tile_shape_mn = (128, tile_n)

        tile_m, tile_n = tile_shape_mn
        tiles_m = (m + tile_m - 1) // tile_m
        tiles_n = n // tile_n

        if m >= 64 and tiles_n >= 2 and tiles_n % 2 == 0:
            cluster_shape_mn = (1, 2)
        else:
            cluster_shape_mn = (1, 1)

        if reduction_mode is None:
            elem_bytes = 2 if reduction_payload == "bf16x2" else 4
            if (
                m * n * elem_bytes <= TWO_SHOT_THRESHOLD_BYTES
                or tile_n % (num_ranks * OUTPUT_VALUES_PER_STORE) != 0
            ):
                reduction_mode = "one_shot"
            else:
                reduction_mode = "two_shot"

        clusters_m = tiles_m // cluster_shape_mn[0]
        clusters_n = tiles_n // cluster_shape_mn[1]
        max_clusters = sm_count // (cluster_shape_mn[0] * cluster_shape_mn[1])
        raster_along_m = tiles_m >= tiles_n
        swizzle_size = 1
        swizzle_axis = clusters_n if raster_along_m else clusters_m
        if (
            clusters_m >= 4
            and clusters_n >= 4
            and clusters_m * clusters_n > max_clusters
        ):
            l2_budget = H100_L2_CACHE_BYTES // 2
            for candidate in (8, 4, 2):
                if swizzle_axis % candidate != 0:
                    continue
                working_set = (sm_count // candidate + candidate) * tile_m * k_shard
                if working_set <= l2_budget:
                    swizzle_size = candidate
                    break

        cfg = cls(
            tile_shape_mn=tile_shape_mn,
            swizzle_size=swizzle_size,
            raster_along_m=raster_along_m,
            reduction_payload=reduction_payload,
            cluster_shape_mn=cluster_shape_mn,
            reduction_mode=reduction_mode,
        )
        cfg.validate_problem(m, n, k_shard, num_ranks=num_ranks)
        return cfg
