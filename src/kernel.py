from typing import Tuple
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory as memory
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass.cute.typing import Int32

from config import (
    MMA_ATOM_M,
    MMA_INSTRUCTION_K_TILES,
    OUTPUT_VALUES_PER_STORE,
    SMEM_CAPACITY_BYTES,
    TILE_K,
    ProjectionConfig,
)
from multimem import (
    multimem_ld_reduce_add_bf16x2x4,
    multimem_ld_reduce_add_f32x4,
    multimem_st_b32x2,
    multimem_st_b32x4,
    pack_bf16x2,
    st_global_b32x2,
    st_global_b32x4,
)
from tile_protocol import (
    block_linear_index,
    dequeue_completed_tile,
    publish_tile,
    retire_kernel,
    tile_linear_index,
)

_EPILOGUE_BARRIER_ID = 1
_REDUCTION_BARRIER_ID = 2
_SMEM_TILE_ALIGNMENT = 1024
_SMEM_SCALE_ALIGNMENT = 128
_EPI_TILE_N = 32
_EPI_STAGES = 2


class FusedProjectionKernel:
    """Row-parallel FP8 projection whose tiles are reduced in the NVLink switch."""

    def __init__(self, config: ProjectionConfig) -> None:
        config.validate_kernel()
        self.config = config
        self.tile_m, self.tile_n = config.tile_shape_mn
        self.tile_shape_mn = config.tile_shape_mn
        self.cluster_shape_mn = config.cluster_shape_mn
        self.mma_promotion_interval = config.mma_promotion_interval
        self.swizzle_size = config.swizzle_size
        self.raster_along_m = config.raster_along_m

        self.a_dtype = cutlass.Float8E4M3FN
        self.b_dtype = cutlass.Float8E4M3FN
        self.acc_dtype = cutlass.Float32
        self.packed_payload = config.reduction_payload == "bf16x2"
        self.two_shot = config.reduction_mode == "two_shot"
        self.partial_dtype = (
            cutlass.BFloat16 if self.packed_payload else cutlass.Float32
        )
        self.out_dtype = cutlass.BFloat16

        self.atom_layout_mnk = (2, 1, 1) if self.tile_m == 128 else (1, 1, 1)
        self.num_mma_warp_groups = config.num_mma_warp_groups
        self.num_warps_per_warp_group = 4
        self.num_mma_warps = self.num_mma_warp_groups * self.num_warps_per_warp_group
        self.num_mma_threads = config.num_mma_threads

        # Auxiliary warpgroup (warps 0..3): warp 0 drives TMA, warps 1..3 reduce.
        self.dma_warp_idx = 0
        self.first_reduction_warp_idx = 1
        self.num_reduction_warps = 3
        self.num_reduction_threads = self.num_reduction_warps * 32
        self.first_mma_warp_idx = 4
        self.threads_per_cta = config.threads_per_cta

        self.aux_register_requirement = config.aux_register_requirement
        self.mma_register_requirement = config.mma_register_requirement

        self.num_mcast_ctas_a = self.cluster_shape_mn[1]
        self.num_mcast_ctas_b = self.cluster_shape_mn[0]
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        self.epi_tile = (self.tile_m, _EPI_TILE_N)
        self.epi_stage = _EPI_STAGES
        self.smem_capacity = min(
            SMEM_CAPACITY_BYTES, memory.get_smem_capacity_in_bytes("sm_90")
        )
        self.pipeline_metadata_bytes = 1024
        self.allocator_slack_bytes = 4096
        self.num_stages_ab = self._compute_stages_ab()

        self.epilogue_barrier = pipeline.NamedBarrier(
            barrier_id=_EPILOGUE_BARRIER_ID, num_threads=self.num_mma_threads
        )
        self.reduction_barrier = pipeline.NamedBarrier(
            barrier_id=_REDUCTION_BARRIER_ID, num_threads=self.num_reduction_threads
        )

    def _compute_stages_ab(self) -> int:
        """Pick the deepest K pipeline that fits alongside the subtiled epilogue."""
        a_bytes = self.tile_m * TILE_K * self.a_dtype.width // 8
        b_bytes = self.tile_n * TILE_K * self.b_dtype.width // 8
        epi_bytes = (
            self.epi_tile[0]
            * self.epi_tile[1]
            * self.epi_stage
            * self.partial_dtype.width
            // 8
        )
        scale_bytes = (self.tile_m + self.tile_n) * self.acc_dtype.width // 8
        available = (
            self.smem_capacity
            - self.pipeline_metadata_bytes
            - self.allocator_slack_bytes
            - epi_bytes
            - scale_bytes
        )
        stages = available // (a_bytes + b_bytes)
        if stages < 2:
            raise ValueError(
                f"tile {self.tile_shape_mn} leaves room for only {stages} K stages in "
                f"{self.smem_capacity} bytes of shared memory"
            )
        return stages

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        scale_a_ptr: cute.Pointer,
        scale_b_ptr: cute.Pointer,
        partial_ptr: cute.Pointer,
        partial_mc_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        out_mc_ptr: cute.Pointer,
        flags_ptr: cute.Pointer,
        flags_mc_ptr: cute.Pointer,
        n: Int32,
        k_shard: Int32,
        row_limit: Int32,
        max_tiles: Int32,
        max_active_clusters: cutlass.Constexpr,
        rank: cutlass.Constexpr,
        num_ranks: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Construct dynamic tensors/TMA descriptors and launch one persistent wave."""
        k_shard = cute.assume(k_shard, divby=TILE_K)
        n = cute.assume(n, divby=self.tile_n)

        mA_mk = cute.make_tensor(a_ptr, cute.make_layout((row_limit, k_shard), stride=(k_shard, 1)))
        mB_nk = cute.make_tensor(b_ptr, cute.make_layout((n, k_shard), stride=(k_shard, 1)))
        mScaleA = cute.make_tensor(scale_a_ptr, cute.make_layout((row_limit,)))
        mScaleB = cute.make_tensor(scale_b_ptr, cute.make_layout((n,)))
        mPartial_mn = cute.make_tensor(partial_ptr, cute.make_layout((row_limit, n), stride=(n, 1)))

        tile_shape_mnk = (self.tile_m, self.tile_n, TILE_K)
        k_major = utils.LayoutEnum.ROW_MAJOR
        a_smem_layout_staged = sm90_utils.make_smem_layout_a(
            k_major, tile_shape_mnk, self.a_dtype, self.num_stages_ab
        )
        b_smem_layout_staged = sm90_utils.make_smem_layout_b(
            k_major, tile_shape_mnk, self.b_dtype, self.num_stages_ab
        )
        epi_smem_layout_staged = sm90_utils.make_smem_layout_epi(
            self.partial_dtype, k_major, self.epi_tile, self.epi_stage
        )

        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            k_major.sm90_mma_major_mode(),
            k_major.sm90_mma_major_mode(),
            self.acc_dtype,
            self.atom_layout_mnk,
            tiler_mn=(MMA_ATOM_M, self.tile_n),
        )
        mma_inst_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        if cutlass.const_expr(mma_inst_k * MMA_INSTRUCTION_K_TILES != TILE_K):
            raise ValueError(
                f"tensor-core instruction K is {mma_inst_k}, expected "
                f"{TILE_K // MMA_INSTRUCTION_K_TILES}"
            )

        cta_layout_mnk = cute.make_layout((*self.cluster_shape_mn, 1))
        tma_atom_a, tma_tensor_a = self._make_tma_load_atom(
            mA_mk,
            a_smem_layout_staged,
            (self.tile_m, TILE_K),
            self.num_mcast_ctas_a,
        )
        tma_atom_b, tma_tensor_b = self._make_tma_load_atom(
            mB_nk,
            b_smem_layout_staged,
            (self.tile_n, TILE_K),
            self.num_mcast_ctas_b,
        )
        tma_atom_partial, tma_tensor_partial = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
            mPartial_mn,
            cute.slice_(epi_smem_layout_staged, (None, None, 0)),
            self.epi_tile,
        )

        num_tiles_m = (row_limit + self.tile_m - 1) // self.tile_m
        num_tiles_n = n // self.tile_n
        tile_sched_params = utils.PersistentTileSchedulerParams(
            (num_tiles_m, num_tiles_n, Int32(1)),
            (*self.cluster_shape_mn, 1),
            self.swizzle_size,
            self.raster_along_m,
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )

        @cute.struct
        class SharedStorage:
            mainloop_pipeline_array_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_stages_ab * 2
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(a_smem_layout_staged)
                ],
                _SMEM_TILE_ALIGNMENT,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(b_smem_layout_staged)
                ],
                _SMEM_TILE_ALIGNMENT,
            ]
            sEpi: cute.struct.Align[
                cute.struct.MemRange[
                    self.partial_dtype, cute.cosize(epi_smem_layout_staged)
                ],
                _SMEM_TILE_ALIGNMENT,
            ]
            sScaleA: cute.struct.Align[
                cute.struct.MemRange[self.acc_dtype, self.tile_m],
                _SMEM_SCALE_ALIGNMENT,
            ]
            sScaleB: cute.struct.Align[
                cute.struct.MemRange[self.acc_dtype, self.tile_n],
                _SMEM_SCALE_ALIGNMENT,
            ]

        self.kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_partial,
            tma_tensor_partial,
            mScaleA,
            mScaleB,
            partial_mc_ptr,
            out_ptr,
            out_mc_ptr,
            flags_ptr,
            flags_mc_ptr,
            tiled_mma,
            cta_layout_mnk,
            a_smem_layout_staged,
            b_smem_layout_staged,
            epi_smem_layout_staged,
            SharedStorage,
            tile_sched_params,
            num_tiles_m,
            num_tiles_n,
            n,
            row_limit,
            max_tiles,
            rank,
            num_ranks,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tma_atom_a: cute.CopyAtom,
        mA_mk: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nk: cute.Tensor,
        tma_atom_partial: cute.CopyAtom,
        mPartial_tma_mn: cute.Tensor,
        mScaleA: cute.Tensor,
        mScaleB: cute.Tensor,
        partial_mc_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        out_mc_ptr: cute.Pointer,
        flags_ptr: cute.Pointer,
        flags_mc_ptr: cute.Pointer,
        tiled_mma: cute.TiledMma,
        cta_layout_mnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        epi_smem_layout_staged: cute.ComposedLayout,
        SharedStorage: cutlass.Constexpr,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        num_tiles_m: Int32,
        num_tiles_n: Int32,
        problem_n: Int32,
        row_limit: Int32,
        max_tiles: Int32,
        rank: cutlass.Constexpr,
        num_ranks: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        warp_group_idx = cute.arch.make_warp_uniform(tidx // 128)

        if warp_idx == self.dma_warp_idx:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_a)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_b)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_partial)

        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster)

        a_mcast_mask = (
            cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=1)
            if self.is_a_mcast
            else 0
        )
        b_mcast_mask = (
            cute.make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk, mode=0)
            if self.is_b_mcast
            else 0
        )

        smem = memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sEpi = storage.sEpi.get_tensor(
            epi_smem_layout_staged.outer, swizzle=epi_smem_layout_staged.inner
        )
        sScaleA = storage.sScaleA.get_tensor(cute.make_layout((self.tile_m,)))
        sScaleB = storage.sScaleB.get_tensor(cute.make_layout((self.tile_n,)))

        mcast_size = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        consumer_arrive_cnt = mcast_size * self.num_mma_warps
        mainloop_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mainloop_pipeline_array_ptr.data_ptr(),
            num_stages=self.num_stages_ab,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, consumer_arrive_cnt
            ),
            tx_count=cute.size_in_bytes(
                self.a_dtype, cute.slice_(a_smem_layout_staged, (None, None, 0))
            )
            + cute.size_in_bytes(
                self.b_dtype, cute.slice_(b_smem_layout_staged, (None, None, 0))
            ),
            cta_layout_vmnk=cute.make_layout((1, *cta_layout_mnk.shape)),
            defer_sync=True,
        )
        pipeline.pipeline_init_arrive(
            cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True
        )

        gA_mk = cute.local_tile(mA_mk, (self.tile_m, TILE_K), (None, None))
        gB_nk = cute.local_tile(mB_nk, (self.tile_n, TILE_K), (None, None))
        gPartial_mn = cute.local_tile(
            mPartial_tma_mn, (self.tile_m, self.tile_n), (None, None)
        )

        a_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (0, None, 0)).shape)
        tAsA, tAgA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_a,
            cluster_coord_mnk[1],
            a_cta_layout,
            cute.group_modes(sA, 0, 2),
            cute.group_modes(gA_mk, 0, 2),
        )
        b_cta_layout = cute.make_layout(cute.slice_(cta_layout_mnk, (None, 0, 0)).shape)
        tBsB, tBgB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_b,
            cluster_coord_mnk[0],
            b_cta_layout,
            cute.group_modes(sB, 0, 2),
            cute.group_modes(gB_nk, 0, 2),
        )

        pipeline.pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        num_k_tiles = cute.size(gA_mk, mode=[3])
        is_aux_wg = warp_group_idx == 0

        if is_aux_wg:
            if cutlass.const_expr(self.aux_register_requirement != 0):
                cute.arch.setmaxregister_decrease(self.aux_register_requirement)
            if warp_idx == self.dma_warp_idx:
                self._run_dma(
                    tma_atom_a,
                    tma_atom_b,
                    tAsA,
                    tAgA,
                    tBsB,
                    tBgB,
                    a_mcast_mask,
                    b_mcast_mask,
                    mainloop_pipeline,
                    tile_sched_params,
                    num_k_tiles,
                    num_tiles_m,
                    num_tiles_n,
                )
            else:
                self._drain_reduction_queue(
                    partial_mc_ptr,
                    out_ptr,
                    out_mc_ptr,
                    flags_ptr,
                    flags_mc_ptr,
                    tile_sched_params,
                    num_tiles_m,
                    num_tiles_n,
                    max_tiles,
                    problem_n,
                    row_limit,
                    rank,
                    num_ranks,
                    warp_idx,
                    tidx,
                )
        else:
            if cutlass.const_expr(self.mma_register_requirement != 0):
                cute.arch.setmaxregister_increase(self.mma_register_requirement)
            self._run_gemm_and_publish(
                tiled_mma,
                tma_atom_partial,
                sA,
                sB,
                sEpi,
                sScaleA,
                sScaleB,
                gPartial_mn,
                flags_mc_ptr,
                mScaleA,
                mScaleB,
                mainloop_pipeline,
                tile_sched_params,
                num_k_tiles,
                num_tiles_m,
                num_tiles_n,
                row_limit,
                warp_group_idx,
                warp_idx,
                tidx,
            )

    @cute.jit
    def _run_dma(
        self,
        tma_atom_a: cute.CopyAtom,
        tma_atom_b: cute.CopyAtom,
        tAsA: cute.Tensor,
        tAgA: cute.Tensor,
        tBsB: cute.Tensor,
        tBgB: cute.Tensor,
        a_mcast_mask,
        b_mcast_mask,
        mainloop_pipeline: pipeline.PipelineTmaAsync,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        num_k_tiles: Int32,
        num_tiles_m: Int32,
        num_tiles_n: Int32,
    ):
        """Single warp streaming A and B K-tiles for each valid output tile."""
        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_stages_ab
        )
        while work_tile.is_valid_tile:
            tile_coord_mnl = work_tile.tile_idx
            tile_m0 = tile_coord_mnl[0]
            tile_n0 = tile_coord_mnl[1]
            if tile_m0 < num_tiles_m and tile_n0 < num_tiles_n:
                tAgA_mk = tAgA[(None, tile_m0, None)]
                tBgB_nk = tBgB[(None, tile_n0, None)]
                producer_state.reset_count()
                for _ in range(num_k_tiles):
                    mainloop_pipeline.producer_acquire(producer_state)
                    cute.copy(
                        tma_atom_a,
                        tAgA_mk[(None, producer_state.count)],
                        tAsA[(None, producer_state.index)],
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                            producer_state
                        ),
                        mcast_mask=a_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_nk[(None, producer_state.count)],
                        tBsB[(None, producer_state.index)],
                        tma_bar_ptr=mainloop_pipeline.producer_get_barrier(
                            producer_state
                        ),
                        mcast_mask=b_mcast_mask,
                    )
                    mainloop_pipeline.producer_commit(producer_state)
                    producer_state.advance()
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        mainloop_pipeline.producer_tail(producer_state)

    @cute.jit
    def _run_gemm_and_publish(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_partial: cute.CopyAtom,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sEpi: cute.Tensor,
        sScaleA: cute.Tensor,
        sScaleB: cute.Tensor,
        gPartial_mn: cute.Tensor,
        flags_mc_ptr: cute.Pointer,
        mScaleA: cute.Tensor,
        mScaleB: cute.Tensor,
        mainloop_pipeline: pipeline.PipelineTmaAsync,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        num_k_tiles: Int32,
        num_tiles_m: Int32,
        num_tiles_n: Int32,
        row_limit: Int32,
        warp_group_idx: Int32,
        warp_idx: Int32,
        tidx: Int32,
    ):
        """MMA warp group(s): 2xAcc K-loop, register scaling, TMA store, flag publish."""
        epi_tidx = tidx - self.first_mma_warp_idx * 32
        mma_wg_offset = (warp_group_idx - 1) * 128
        thr_mma = tiled_mma.get_slice(mma_wg_offset)
        tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA))
        tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB))

        cTile = cute.make_identity_tensor((self.tile_m, self.tile_n))
        tCcAcc = tiled_mma.get_slice(epi_tidx).partition_C(cTile)
        acc_shape = thr_mma.partition_shape_C((self.tile_m, self.tile_n))
        accumulators = cute.make_rmem_tensor(acc_shape, self.acc_dtype)
        accum_temp = cute.make_rmem_tensor(acc_shape, self.acc_dtype)

        k_major = utils.LayoutEnum.ROW_MAJOR
        copy_atom_r2s = sm90_utils.get_smem_store_op(
            k_major, elem_ty_d=self.partial_dtype, elem_ty_acc=self.acc_dtype
        )
        copy_atom_C = cute.make_copy_atom(
            cute.nvgpu.warp.StMatrix8x8x16bOp(False, 4),
            self.partial_dtype,
        )
        tiled_copy_C_Atom = cute.make_tiled_copy_C_atom(copy_atom_C, tiled_mma)
        tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_Atom)
        thr_copy_r2s = tiled_copy_r2s.get_slice(epi_tidx)
        tRS_sEpi = thr_copy_r2s.partition_D(sEpi)
        tRS_rAcc = tiled_copy_r2s.retile(accumulators)

        rD_shape = cute.shape(thr_copy_r2s.partition_S(sEpi))
        tRS_rD_layout = cute.make_layout(rD_shape[:3])
        tRS_rD_out = cute.make_rmem_tensor(tRS_rD_layout.shape, self.partial_dtype)
        size_tRS_rD = cute.size(tRS_rD_layout.shape)

        tma_store_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=self.epi_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_mma_threads
            ),
        )

        num_k_blocks = cute.size(tCrA, mode=[2])
        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        consumer_read_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_stages_ab
        )
        consumer_release_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_stages_ab
        )

        while work_tile.is_valid_tile:
            tile_coord_mnl = work_tile.tile_idx
            tile_m0 = tile_coord_mnl[0]
            tile_n0 = tile_coord_mnl[1]
            if tile_m0 < num_tiles_m and tile_n0 < num_tiles_n:
                if epi_tidx < self.tile_m:
                    row = tile_m0 * self.tile_m + epi_tidx
                    selected = row if row < row_limit else Int32(0)
                    sScaleA[epi_tidx] = mScaleA[selected]
                if epi_tidx < self.tile_n:
                    sScaleB[epi_tidx] = mScaleB[tile_n0 * self.tile_n + epi_tidx]

                consumer_read_state.reset_count()
                consumer_release_state.reset_count()
                accumulators.fill(0.0)
                tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                cute.nvgpu.warpgroup.fence()

                if cutlass.const_expr(self.mma_promotion_interval == num_k_blocks):
                    for _ in range(num_k_tiles):
                        mainloop_pipeline.consumer_wait(consumer_read_state)
                        cute.nvgpu.warpgroup.fence()
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            k_block_coord = (
                                None,
                                None,
                                k_block_idx,
                                consumer_read_state.index,
                            )
                            cute.gemm(
                                tiled_mma,
                                accum_temp,
                                tCrA[k_block_coord],
                                tCrB[k_block_coord],
                                accum_temp,
                            )
                            tiled_mma.set(
                                cute.nvgpu.warpgroup.Field.ACCUMULATE, True
                            )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(0)
                        # Release the stage as soon as WGMMA finishes reading SMEM so
                        # TMA can refill it while we promote into FP32.
                        mainloop_pipeline.consumer_release(consumer_release_state)
                        consumer_release_state.advance()
                        consumer_read_state.advance()
                        for i in cutlass.range_constexpr(cute.size(accumulators)):
                            accumulators[i] = accumulators[i] + accum_temp[i]
                        tiled_mma.set(cute.nvgpu.warpgroup.Field.ACCUMULATE, False)
                else:
                    k_pipe_mmas = 1
                    prologue_mma_cnt = min(k_pipe_mmas, num_k_tiles)
                    mma_count = Int32(0)

                    for _ in range(prologue_mma_cnt):
                        mainloop_pipeline.consumer_wait(consumer_read_state)
                        cute.nvgpu.warpgroup.fence()
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            k_block_coord = (
                                None,
                                None,
                                k_block_idx,
                                consumer_read_state.index,
                            )
                            cute.gemm(
                                tiled_mma,
                                accum_temp,
                                tCrA[k_block_coord],
                                tCrB[k_block_coord],
                                accum_temp,
                            )
                            tiled_mma.set(
                                cute.nvgpu.warpgroup.Field.ACCUMULATE, True
                            )
                        cute.nvgpu.warpgroup.commit_group()
                        mma_count = mma_count + Int32(num_k_blocks)
                        if mma_count == self.mma_promotion_interval:
                            cute.nvgpu.warpgroup.wait_group(0)
                            for i in cutlass.range_constexpr(cute.size(accumulators)):
                                accumulators[i] = accumulators[i] + accum_temp[i]
                            mma_count = Int32(0)
                            tiled_mma.set(
                                cute.nvgpu.warpgroup.Field.ACCUMULATE, False
                            )
                        consumer_read_state.advance()

                    for _ in range(prologue_mma_cnt, num_k_tiles):
                        mainloop_pipeline.consumer_wait(consumer_read_state)
                        cute.nvgpu.warpgroup.fence()
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            k_block_coord = (
                                None,
                                None,
                                k_block_idx,
                                consumer_read_state.index,
                            )
                            cute.gemm(
                                tiled_mma,
                                accum_temp,
                                tCrA[k_block_coord],
                                tCrB[k_block_coord],
                                accum_temp,
                            )
                            tiled_mma.set(
                                cute.nvgpu.warpgroup.Field.ACCUMULATE, True
                            )
                        cute.nvgpu.warpgroup.commit_group()
                        cute.nvgpu.warpgroup.wait_group(k_pipe_mmas)
                        mma_count = mma_count + Int32(num_k_blocks)
                        if mma_count == self.mma_promotion_interval:
                            cute.nvgpu.warpgroup.wait_group(0)
                            for i in cutlass.range_constexpr(cute.size(accumulators)):
                                accumulators[i] = accumulators[i] + accum_temp[i]
                            mma_count = Int32(0)
                            tiled_mma.set(
                                cute.nvgpu.warpgroup.Field.ACCUMULATE, False
                            )
                        mainloop_pipeline.consumer_release(consumer_release_state)
                        consumer_release_state.advance()
                        consumer_read_state.advance()

                    cute.nvgpu.warpgroup.wait_group(0)
                    if mma_count > 0:
                        for i in cutlass.range_constexpr(cute.size(accumulators)):
                            accumulators[i] = accumulators[i] + accum_temp[i]
                    for _ in range(prologue_mma_cnt):
                        mainloop_pipeline.consumer_release(consumer_release_state)
                        consumer_release_state.advance()

                self.epilogue_barrier.arrive_and_wait()
                for i in cutlass.range_constexpr(cute.size(accumulators)):
                    coord = tCcAcc[i]
                    accumulators[i] = (
                        accumulators[i] * sScaleA[coord[0]] * sScaleB[coord[1]]
                    )

                gPartial_slice = gPartial_mn[(None, None, tile_m0, tile_n0)]
                tCgPartial_tma = cute.zipped_divide(gPartial_slice, self.epi_tile)
                bSG_sEpi, bSG_gPartial = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_partial,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sEpi, 0, 2),
                    tCgPartial_tma,
                )
                epi_tile_num = cute.size(tCgPartial_tma, mode=[1])
                epi_tile_shape = tCgPartial_tma.shape[1]
                epi_tile_layout = cute.make_layout(
                    epi_tile_shape, stride=(epi_tile_shape[1], 1)
                )
                num_prev_epi_tiles = tile_sched.num_tiles_executed * epi_tile_num

                for epi_idx in cutlass.range_constexpr(epi_tile_num):
                    tRS_rAcc_epi = cute.make_tensor(
                        tRS_rAcc.iterator + epi_idx * size_tRS_rD,
                        tRS_rD_layout,
                    )
                    acc_vec = tRS_rAcc_epi.load()
                    if cutlass.const_expr(self.packed_payload):
                        tRS_rD_out.store(acc_vec.to(self.partial_dtype))
                    else:
                        tRS_rD_out.store(acc_vec)

                    epi_buffer = (num_prev_epi_tiles + epi_idx) % self.epi_stage
                    cute.copy(
                        tiled_copy_r2s,
                        tRS_rD_out,
                        tRS_sEpi[(None, None, None, epi_buffer)],
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    self.epilogue_barrier.arrive_and_wait()

                    gmem_coord = epi_tile_layout.get_hier_coord(epi_idx)
                    if warp_idx == self.first_mma_warp_idx:
                        cute.copy(
                            tma_atom_partial,
                            bSG_sEpi[(None, epi_buffer)],
                            bSG_gPartial[(None, gmem_coord)],
                        )
                        tma_store_pipeline.producer_commit()
                        tma_store_pipeline.producer_acquire()
                    self.epilogue_barrier.arrive_and_wait()

                if warp_idx == self.first_mma_warp_idx:
                    # Wait for GMEM completion (read=False) and fence async proxy
                    # before releasing the tile completion counter.
                    cute.arch.cp_async_bulk_wait_group(0, read=False)
                    cute.arch.fence_proxy("async.global")
                    publish_tile(
                        flags_mc_ptr, tile_linear_index(tile_coord_mnl, num_tiles_m)
                    )
                self.epilogue_barrier.arrive_and_wait()

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        tma_store_pipeline.producer_tail()

    @cute.jit
    def _reduce_and_store_group(
        self,
        partial_mc_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        out_mc_ptr: cute.Pointer,
        group: Int32,
        tile_m0: Int32,
        tile_n0: Int32,
        problem_n: Int32,
        col_offset: cutlass.Constexpr,
        groups_per_row: cutlass.Constexpr,
    ):
        """Reduce one 16-byte partial vector via NVLS and write the packed BF16 output."""
        group_elems = OUTPUT_VALUES_PER_STORE if self.packed_payload else 4
        row = group // groups_per_row
        col_in_slice = (group % groups_per_row) * group_elems
        elem_offset = (
            (tile_m0 * self.tile_m + row) * problem_n
            + tile_n0 * self.tile_n
            + col_offset
            + col_in_slice
        )
        src_ptr = partial_mc_ptr + elem_offset
        dst_ptr = (out_mc_ptr if self.two_shot else out_ptr) + elem_offset
        if cutlass.const_expr(self.packed_payload):
            w0, w1, w2, w3 = multimem_ld_reduce_add_bf16x2x4(src_ptr)
            if cutlass.const_expr(self.two_shot):
                multimem_st_b32x4(dst_ptr, w0, w1, w2, w3)
            else:
                st_global_b32x4(dst_ptr, w0, w1, w2, w3)
        else:
            x0, y0, z0, w0_f = multimem_ld_reduce_add_f32x4(src_ptr)
            w0 = pack_bf16x2(x0, y0)
            w1 = pack_bf16x2(z0, w0_f)
            if cutlass.const_expr(self.two_shot):
                multimem_st_b32x2(dst_ptr, w0, w1)
            else:
                st_global_b32x2(dst_ptr, w0, w1)

    @cute.jit
    def _reduce_pair_groups(
        self,
        partial_mc_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        out_mc_ptr: cute.Pointer,
        group0: Int32,
        group1: Int32,
        tile_m0: Int32,
        tile_n0: Int32,
        problem_n: Int32,
        col_offset: cutlass.Constexpr,
        groups_per_row: cutlass.Constexpr,
    ):
        group_elems = OUTPUT_VALUES_PER_STORE if self.packed_payload else 4
        row0 = group0 // groups_per_row
        col0 = (group0 % groups_per_row) * group_elems
        off0 = (
            (tile_m0 * self.tile_m + row0) * problem_n
            + tile_n0 * self.tile_n
            + col_offset
            + col0
        )
        row1 = group1 // groups_per_row
        col1 = (group1 % groups_per_row) * group_elems
        off1 = (
            (tile_m0 * self.tile_m + row1) * problem_n
            + tile_n0 * self.tile_n
            + col_offset
            + col1
        )
        src0 = partial_mc_ptr + off0
        src1 = partial_mc_ptr + off1
        dst_base = out_mc_ptr if self.two_shot else out_ptr
        dst0 = dst_base + off0
        dst1 = dst_base + off1

        if cutlass.const_expr(self.packed_payload):
            a0, a1, a2, a3 = multimem_ld_reduce_add_bf16x2x4(src0)
            b0, b1, b2, b3 = multimem_ld_reduce_add_bf16x2x4(src1)
            if cutlass.const_expr(self.two_shot):
                multimem_st_b32x4(dst0, a0, a1, a2, a3)
                multimem_st_b32x4(dst1, b0, b1, b2, b3)
            else:
                st_global_b32x4(dst0, a0, a1, a2, a3)
                st_global_b32x4(dst1, b0, b1, b2, b3)
        else:
            x0, y0, z0, w0_f = multimem_ld_reduce_add_f32x4(src0)
            x1, y1, z1, w1_f = multimem_ld_reduce_add_f32x4(src1)
            a0 = pack_bf16x2(x0, y0)
            a1 = pack_bf16x2(z0, w0_f)
            b0 = pack_bf16x2(x1, y1)
            b1 = pack_bf16x2(z1, w1_f)
            if cutlass.const_expr(self.two_shot):
                multimem_st_b32x2(dst0, a0, a1)
                multimem_st_b32x2(dst1, b0, b1)
            else:
                st_global_b32x2(dst0, a0, a1)
                st_global_b32x2(dst1, b0, b1)

    @cute.jit
    def _drain_reduction_queue(
        self,
        partial_mc_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        out_mc_ptr: cute.Pointer,
        flags_ptr: cute.Pointer,
        flags_mc_ptr: cute.Pointer,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        num_tiles_m: Int32,
        num_tiles_n: Int32,
        max_tiles: Int32,
        problem_n: Int32,
        row_limit: Int32,
        rank: cutlass.Constexpr,
        num_ranks: cutlass.Constexpr,
        warp_idx: Int32,
        tidx: Int32,
    ):
        """Reduction warps: wait for tile completion, reduce via NVLS, retire exit."""
        red_tidx = tidx - self.first_reduction_warp_idx * 32
        active_n = self.tile_n // num_ranks if self.two_shot else self.tile_n
        col_offset = rank * active_n if self.two_shot else 0
        group_elems = OUTPUT_VALUES_PER_STORE if self.packed_payload else 4
        groups_per_row = active_n // group_elems
        tile_groups = self.tile_m * groups_per_row
        full_iters = tile_groups // self.num_reduction_threads
        pair_iters = full_iters // 2
        has_odd_full_iter = (full_iters % 2) == 1
        tail_groups = tile_groups % self.num_reduction_threads
        boundary_iters = (tile_groups + self.num_reduction_threads - 1) // self.num_reduction_threads

        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        while work_tile.is_valid_tile:
            tile_coord_mnl = work_tile.tile_idx
            tile_m0 = tile_coord_mnl[0]
            tile_n0 = tile_coord_mnl[1]
            if tile_m0 < num_tiles_m and tile_n0 < num_tiles_n:
                if warp_idx == self.first_reduction_warp_idx:
                    dequeue_completed_tile(
                        flags_ptr, tile_coord_mnl, num_tiles_m, num_ranks
                    )
                self.reduction_barrier.arrive_and_wait()

                if (tile_m0 + 1) * self.tile_m <= row_limit:
                    if cutlass.const_expr(pair_iters > 0):
                        for pair_idx in cutlass.range(pair_iters, unroll=1):
                            base = (
                                pair_idx * Int32(2 * self.num_reduction_threads)
                                + red_tidx
                            )
                            self._reduce_pair_groups(
                                partial_mc_ptr,
                                out_ptr,
                                out_mc_ptr,
                                base,
                                base + Int32(self.num_reduction_threads),
                                tile_m0,
                                tile_n0,
                                problem_n,
                                col_offset,
                                groups_per_row,
                            )
                    if cutlass.const_expr(has_odd_full_iter):
                        self._reduce_and_store_group(
                            partial_mc_ptr,
                            out_ptr,
                            out_mc_ptr,
                            pair_iters * 2 * self.num_reduction_threads + red_tidx,
                            tile_m0,
                            tile_n0,
                            problem_n,
                            col_offset,
                            groups_per_row,
                        )
                    if cutlass.const_expr(tail_groups > 0):
                        if red_tidx < tail_groups:
                            self._reduce_and_store_group(
                                partial_mc_ptr,
                                out_ptr,
                                out_mc_ptr,
                                full_iters * self.num_reduction_threads + red_tidx,
                                tile_m0,
                                tile_n0,
                                problem_n,
                                col_offset,
                                groups_per_row,
                            )
                else:
                    valid_rows = row_limit - tile_m0 * self.tile_m
                    valid_groups = valid_rows * groups_per_row
                    for it in cutlass.range(boundary_iters, unroll=1):
                        boundary_group = (
                            red_tidx + it * Int32(self.num_reduction_threads)
                        )
                        if boundary_group < valid_groups:
                            self._reduce_and_store_group(
                                partial_mc_ptr,
                                out_ptr,
                                out_mc_ptr,
                                boundary_group,
                                tile_m0,
                                tile_n0,
                                problem_n,
                                col_offset,
                                groups_per_row,
                            )

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

        self.reduction_barrier.arrive_and_wait()
        if warp_idx == self.first_reduction_warp_idx:
            retire_kernel(
                flags_mc_ptr,
                flags_ptr,
                max_tiles
                + block_linear_index(cute.arch.block_idx(), cute.arch.grid_dim()),
                num_ranks,
            )

    @staticmethod
    def _make_tma_load_atom(
        tensor: cute.Tensor,
        smem_layout_staged: cute.ComposedLayout,
        smem_tile: Tuple[int, int],
        mcast_dim: int,
    ) -> Tuple[cute.CopyAtom, cute.Tensor]:
        op = (
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()
            if mcast_dim == 1
            else cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp()
        )
        return cute.nvgpu.cpasync.make_tiled_tma_atom(
            op,
            tensor,
            cute.slice_(smem_layout_staged, (None, None, 0)),
            smem_tile,
            num_multicast=mcast_dim,
        )


def cta_count(config: ProjectionConfig, m: int, n: int, max_active_clusters: int) -> int:
    max_active_clusters = int(max_active_clusters)
    if max_active_clusters < 1:
        raise ValueError(
            f"max_active_clusters={max_active_clusters} leaves no CTA to launch"
        )
    tiles_m, tiles_n = config.tile_grid(m, n)
    cluster_m, cluster_n = config.cluster_shape_mn
    clusters_m = (tiles_m + cluster_m - 1) // cluster_m
    clusters_n = (tiles_n + cluster_n - 1) // cluster_n
    if config.swizzle_size > 1:
        if config.raster_along_m:
            clusters_n = (
                (clusters_n + config.swizzle_size - 1) // config.swizzle_size
            ) * config.swizzle_size
        else:
            clusters_m = (
                (clusters_m + config.swizzle_size - 1) // config.swizzle_size
            ) * config.swizzle_size
    cluster_size = cluster_m * cluster_n
    num_ctas_in_problem = clusters_m * clusters_n * cluster_size
    num_persistent_ctas = min(num_ctas_in_problem, max_active_clusters * cluster_size)
    return (num_persistent_ctas // cluster_size) * cluster_size
