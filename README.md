# Fused FP8 GEMM with In-Switch NVLink Reduction for H100

This project is a custom FP8 GEMM kernel for NVIDIA H100 GPUs that fuses matrix multiplication, dequantization, and cross-GPU all-reduce into a single kernel launch. It targets row-parallel linear layers in tensor-parallel models (like an attention output projection or an MLP down-projection), where the inner `K` dimension is split across GPUs. Normally, each GPU finishes its local GEMM and then runs a separate NCCL or NVLink collective to sum the outputs. Here, as soon as an output tile finishes computing, its partial result is staged into symmetric memory and summed directly inside the NVLink switch using NVLink SHARP (`multimem`) instructions, overlapping communication with the rest of the matrix multiply and avoiding a second kernel launch.

Each GPU holds an:
- `M × K_shard` FP8 (E4M3) activation shard `A`,
- `N × K_shard` FP8 weight shard `B`,
- per-row FP32 scales for `A`,
- and per-column FP32 scales for `B`.

Together, the GPUs compute: `out[m, n] = sum_over_ranks((sum_over_k A[m, k] * B[n, k]) * scale_a[m] * scale_b[n])`. 

At the end of the kernel, every GPU has the complete `M × N` BF16 output tensor.

Under the hood, the kernel uses a persistent, warp-specialized design written in CUTLASS CuTe DSL. Thread blocks stay resident on the SMs and loop through `64×64` to `128×128` output tiles, splitting their warps by role: one warp streams upcoming `A` and `B` tiles from global memory with TMA (using multi-block clusters and TMA multicast on larger shapes so neighboring blocks share memory reads), dedicated math warpgroups run the FP8 Tensor Core multiplies, and a separate group of reduction warps handles the cross-GPU sum. Because H100 FP8 Tensor Cores accumulate internally with reduced mantissa precision, the main loop periodically adds the Tensor Core accumulator into a separate full-precision FP32 accumulator on the CUDA cores so rounding error doesn't build up over long `K` dimensions.

Once a tile finishes its `K` loop, the math warpgroups apply the row and column scales, write the partial tile into NVSHMEM symmetric memory, and signal peers that the tile is ready. They then move straight on to the next tile while the reduction warps wait for every rank to finish that tile, read the hardware-summed result out of the NVLink switch, and write the final BF16 output.

Depending on the problem size and accuracy needs, the reduction path has two knobs:

- **One-shot vs. two-shot reduction:** For small outputs, every GPU reads the full summed tile from the switch and writes it to its own output buffer (one-shot), which keeps latency low. For larger outputs, the kernel switches to a two-shot pattern that splits each tile's columns across GPUs: each GPU only reduces its own slice once and multicast-writes that slice to all peers at the same time, cutting down redundant switch work.
- **FP32 vs. BF16x2 payloads:** Partials can go through the switch in full `FP32` (summing across GPUs before rounding to BF16 for better accuracy) or packed `BF16x2` (rounding partials to BF16 first to cut partial-buffer and switch traffic in half).

To keep back-to-back launches and CUDA Graph replays safe without host synchronization between calls, per-tile completion flags subtract the rank count instead of resetting to zero, so a faster GPU can't overwrite the next launch's signals. An exit barrier and bounded timeouts back this up so a stalled rank traps cleanly instead of hanging. Around the kernel itself, the repo includes heuristics that pick tile sizes, cluster shapes, and reduction modes from the matrix dimensions, along with a PyTorch wrapper that handles distributed setup, NVSHMEM workspaces, and CUDA Graph capture/replay. The runtime also supports changing the active batch size between calls without reallocating buffers, and comes with the test and benchmark suites below.

## Benchmarks & Results

All measurements below ran on two **NVIDIA H100 80GB HBM3** GPUs (`sm_90`) on Modal with seed 42, using 20 warmup iterations and 100 timed iterations per shape, reporting the median of the per-iteration maximum latency across both ranks. Each run evaluates the same 14 decode-to-prefill shapes (`M × N × K_shard`, effective `K = 2 × K_shard`), verifies all `14/14` shapes numerically and bitwise-identically across ranks, and compares the fused kernel against three PyTorch baselines:

- **Unfused NCCL:** `torch._scaled_mm` followed by a standard NCCL all-reduce.
- **Unfused NVLS:** `torch._scaled_mm` into symmetric memory followed by PyTorch's standalone NVLink SHARP all-reduce.
- **GEMM only / standalone AR:** Isolated compute and communication floors used to quantify how much reduction overhead is hidden.

### Configuration Comparison

Five benchmark configurations were evaluated to isolate the effects of launch mode (CUDA Graph replay vs. eager), L2 cache state (warm vs. flushed with 128 MiB of writes before each timed iteration), and enabling `use_fast_accum` in the `torch._scaled_mm` baselines. All speedups below are geometric means across the 14 shapes; values above `1.00x` mean the fused kernel is faster.

| Launch Path | L2 Cache | Baseline `fast_accum` | FP32 vs. NCCL | FP32 vs. NVLS | BF16x2 vs. NCCL | BF16x2 vs. NVLS | Peak Per-Rank TF/s (FP32 / BF16x2) |
|---|---|---|---|---|---|---|---|
| CUDA Graph | Warm (no flush) | `False` | 0.93x | 0.79x | 1.05x | 0.89x | 734.6 / 855.9 |
| CUDA Graph | Cold (128 MiB flush) | `False` | 0.77x | 0.60x | 0.84x | 0.65x | 650.9 / 752.7 |
| Eager | Cold (128 MiB flush) | `False` | 0.79x | 0.74x | 0.86x | 0.80x | 720.5 / 826.5 |
| Eager | Cold (128 MiB flush) | `True` | 0.74x | 0.68x | 0.84x | 0.78x | 727.7 / 836.2 |
| CUDA Graph* | Cold (128 MiB flush) | `True` | 0.56x | 0.45x | 0.59x | 0.47x | 523.1 / 585.5 |

*\*Outlier run: `--fast-accum` only affects the PyTorch baseline and never touches the fused kernel, yet fused throughput dropped sharply across every shape in this run (523.1 / 585.5 TF/s), pointing to transient lower clocks or host noise on that cloud instance rather than a code difference.*

### Per-Shape Results (Warm L2, CUDA Graph)

For all 14 shapes, the auto-router selects `64×64` tiles when `M ≤ 64`, `128×128` tiles when `M ≥ 128`, `1×2` CTA clusters starting at `M = 64` (and `1×1` below), `one_shot` for `M ∈ {1, 4}` at `4096×2048` and `M = 1` at `8192×14336`, and `two_shot` for all larger outputs. Latency values are in microseconds (`µs`); throughput is per-rank `2·M·N·K_shard / time`.

| Shape (`M×N×K_shard`) | Mode | FP32 (µs) | BF16x2 (µs) | Unfused NVLS (µs) | Unfused NCCL (µs) | GEMM Only (µs) | BF16x2 vs. NCCL | BF16x2 vs. NVLS | BF16x2 TF/s |
|---|---|---|---|---|---|---|---|---|---|
| `1×4096×2048` | one_shot | 25.73 | 25.97 | 21.22 | 24.16 | 14.58 | 0.93x | 0.82x | 0.6 |
| `4×4096×2048` | one_shot | 30.99 | 28.37 | 20.90 | 23.70 | 14.96 | 0.84x | 0.74x | 2.4 |
| `16×4096×2048` | two_shot | 28.10 | 24.64 | 21.60 | 24.43 | 14.27 | 0.99x | 0.88x | 10.9 |
| `32×4096×2048` | two_shot | 29.10 | 29.68 | 22.46 | 26.19 | 14.53 | 0.88x | 0.76x | 18.1 |
| `64×4096×2048` | two_shot | 32.18 | 29.63 | 23.58 | 28.00 | 15.07 | 0.94x | 0.80x | 36.2 |
| `128×4096×2048` | two_shot | 38.53 | 32.22 | 24.40 | 29.70 | 12.45 | 0.92x | 0.76x | 66.6 |
| `256×4096×2048` | two_shot | 44.06 | 36.27 | 29.31 | 43.65 | 12.35 | 1.20x | 0.81x | 118.4 |
| `512×4096×2048` | two_shot | 61.15 | 46.26 | 41.86 | 53.31 | 14.85 | 1.15x | 0.90x | 185.7 |
| `1024×4096×2048` | two_shot | 96.80 | 69.57 | 69.82 | 76.98 | 22.05 | 1.11x | 1.00x | 247.0 |
| `1×8192×14336` | one_shot | 64.35 | 62.86 | 62.46 | 70.32 | 55.47 | 1.12x | 0.99x | 3.7 |
| `16×8192×14336` | two_shot | 64.58 | 63.33 | 63.06 | 71.36 | 54.14 | 1.13x | 1.00x | 59.3 |
| `64×8192×14336` | two_shot | 67.68 | 64.86 | 65.47 | 76.11 | 53.44 | 1.17x | 1.01x | 231.8 |
| `256×8192×14336` | two_shot | 106.32 | 87.71 | 85.70 | 106.40 | 58.16 | 1.21x | 0.98x | 685.5 |
| `512×8192×14336` | two_shot | 163.70 | 140.51 | 156.08 | 164.61 | 99.95 | 1.17x | 1.11x | 855.9 |

### Impact of Cold L2, Launch Mode, and Baseline Fast-Accum

The table below compares the fused `BF16x2` kernel (`µs` / speedup vs. NCCL / speedup vs. NVLS) across six representative shapes spanning decode, medium batch, prefill, large output, and K-heavy projections:

| Shape (`M×N×K_shard`) | Warm Graph (`µs` / vs. NCCL / vs. NVLS) | Cold Graph (`µs` / vs. NCCL / vs. NVLS) | Cold Eager (`µs` / vs. NCCL / vs. NVLS) | Cold Eager + Fast-Accum (`µs` / vs. NCCL / vs. NVLS) |
|---|---|---|---|---|
| `1×4096×2048` (decode) | 25.97 / 0.93x / 0.82x | 63.97 / 0.77x / 0.41x | 40.70 / 0.60x / 0.58x | 35.36 / 0.68x / 0.63x |
| `128×4096×2048` (medium) | 32.22 / 0.92x / 0.76x | 48.10 / 0.77x / 0.57x | 45.79 / 0.65x / 0.63x | 39.41 / 0.72x / 0.69x |
| `512×4096×2048` (prefill) | 46.26 / 1.15x / 0.90x | 74.27 / 0.83x / 0.60x | 47.38 / 1.13x / 0.94x | 47.23 / 1.10x / 0.91x |
| `1024×4096×2048` (large out) | 69.57 / 1.11x / 1.00x | 96.50 / 0.92x / 0.74x | 70.40 / 1.07x / 1.02x | 70.14 / 1.00x / 0.97x |
| `16×8192×14336` (K-heavy decode) | 63.33 / 1.13x / 1.00x | 92.06 / 0.87x / 0.79x | 70.85 / 1.06x / 1.04x | 69.20 / 1.06x / 1.04x |
| `512×8192×14336` (K-heavy prefill) | 140.51 / 1.17x / 1.11x | 159.76 / 1.02x / 0.98x | 145.50 / 1.10x / 1.10x | 143.82 / 1.00x / 1.01x |

### Key Takeaways

- **Where fusion pays off:** With a warm L2 cache, fused `BF16x2` beats unfused NCCL by 1.11–1.21x on large-batch (`M ≥ 256`) and K-heavy (`8192×14336`) projections, and still reaches up to 1.13x in cold-L2 eager runs. On small `4096×2048` decode shapes, fixed kernel overhead and NCCL's fast small-message path leave fusion slightly behind.
- **Why overlap scales with batch size:** At small batch sizes like `M = 1`, all output tiles fit in a single wave across the H100's SMs, so each block computes one tile and then waits on the switch with no next tile to overlap against. As batch size grows and persistent blocks process multiple tiles back-to-back, later tiles' math overlaps with earlier tiles' reductions, hiding up to ~28% of communication in warm L2 (and up to ~32% in eager cold L2). Against unfused NVLS, fused `BF16x2` matches or beats it on the largest and K-heavy shapes (up to 1.11x), while smaller shapes feel the extra cost of writing and reading the intermediate partial buffer.
- **K-heavy projections:** The wide `8192×14336` shapes stream a 117 MB weight matrix per GPU for a relatively small output, sustaining 1.66–1.87 TB/s of effective HBM bandwidth. Since the GEMM already dominates runtime, absorbing the modest all-reduce into the same kernel beats NCCL cleanly even at `M = 1`.
- **BF16x2 vs. FP32 payloads:** Casting partials to `BF16x2` cuts partial-buffer and NVLink traffic in half, lowering latency by up to 28% on medium and large shapes and raising peak per-rank throughput from 734.6 TF/s (`FP32`) to 855.9 TF/s (`BF16x2`), with a small accuracy trade-off covered below.
- **Cache state, launch mode, and `fast_accum`:** Keeping L2 warm cuts fused latency by 20–63% on small and medium shapes and pushes the overall `BF16x2` geomean past NCCL (from 0.84x to 1.05x); on the largest shapes, the working set spills H100's 50 MB L2 either way, so the gap narrows. Under cold L2 with standard baselines, CUDA Graph and eager mode give nearly the same overall ratios against NCCL (within 0.02x), though small cold-cache shapes show noticeable run-to-run jitter. Enabling `--fast-accum` only speeds up PyTorch's `torch._scaled_mm` baseline on large compute-heavy shapes, trimming eager speedup ratios by 0.02–0.06x while leaving the fused kernel's throughput unchanged.

### Correctness & Validation

Every benchmark shape (`14/14`) and every test case is checked against an FP32 reference, and outputs are verified to be bitwise-identical across GPUs. Numerically, `FP32` payloads stay around `6.2e-4–8.3e-4` relative L2 error, while `BF16x2` payloads sit around `2.8e-3` (roughly 4× higher because partials are rounded to BF16 before the switch sums them). Both stay well within tolerance.

Beyond the benchmark checks, the dedicated test suite runs on two H100s in **25.7 s** (including about 1 s of JIT compilation per new kernel config) and verifies zero leaked synchronization flags after every run. It covers four main areas:

- **Kernel coverage:** A 10-case matrix testing 1- and 2-warpgroup tile sizes, all supported cluster shapes (`1×1`, `1×2`, `2×1`, `2×2`), one-shot and two-shot reductions, both payload types, multi-wave persistent grids, and edge cases like minimum `K = 128` and non-aligned batch sizes (`M = 17, 100, 250, 515`) that leave partial tiles.
- **Dynamic batch sizing:** Changing the active row count back-to-back (including unsynchronized bursts) without reallocating buffers, then growing the workspace while confirming the compiled kernel is reused.
- **Straggler stress & CUDA Graphs:** Injecting 2.0 ms of skew between ranks across 24 alternating iterations to make sure tile handshakes never deadlock or corrupt outputs, along with back-to-back unsynchronized CUDA Graph replays, concurrent eager launches on a second stream, and lifecycle guards while a graph is active.
- **Fail-fast validation:** Checking host-side rules (tile/cluster geometry, register limits, alignment, and auto-routing heuristics) as well as runtime rejection of bad dtypes, non-contiguous inputs, invalid two-shot output buffers, and mismatched launch arguments across ranks.

## Directory Structure

```text
nvls-reduce-fp8-gemm/
├── src/
│   ├── kernel.py           Fused CUTLASS FP8 GEMM and in-switch reduction kernel
│   ├── config.py           Tiling, cluster, alignment, and auto-routing configuration
│   ├── runtime.py          Distributed setup, workspace management, and graph runtime
│   ├── projection.py       PyTorch module interface and CUDA Graph wrapper
│   ├── symmetric.py        NVSHMEM symmetric memory and multicast buffer allocation
│   ├── multimem.py         Low-level device intrinsics for NVLink multicast and synchronization
│   └── tile_protocol.py    Cross-rank tile completion and exit barrier protocol
├── test_projection.py      Correctness, stress, and runtime contract test suite
├── bench_projection.py     Benchmark harness against unfused NCCL and NVLS baselines
├── profile_projection.py   Nsight Compute profiling harness and report generator
├── pyproject.toml          Package metadata and dependencies
└── .python-version         Python version pin (3.12)
```

## Running the Project

### Requirements

- Two NVIDIA H100 80GB GPUs on the same node, with NVLink between them and NVLink SHARP available. The kernel targets `sm_90`, and the runtime refuses to run if the multicast alias is missing or aliases the local address, so a machine without the switch fabric fails fast instead of silently computing the wrong thing.
- Linux, CUDA 12.8 or newer, and a driver new enough for it. The recorded runs used `nvidia/cuda:12.8.1-devel-ubuntu24.04`.
- Python 3.12.
- For Modal: a Modal account, the `modal` client installed, and `modal setup` completed once.

### Setup

```bash
cd nvls-reduce-fp8-gemm
# Choose one: local GPU execution or Modal dispatch
uv sync --extra gpu
# uv sync --extra modal
source .venv/bin/activate
```

Use `gpu` on a machine with a supported NVIDIA GPU; it installs the CUDA and kernel dependencies needed for local runs. Use `modal` to dispatch runs from a machine without a GPU; the GPU dependencies are installed in the remote Modal container. The scripts are plain modules, so either `python <file>` inside the activated environment or `uv run <file>` works.

### Local GPUs

The test and benchmark each spawn one process per rank with `torch.multiprocessing` and pick a free port automatically. You do not need to launch `torchrun` yourself.

**Run the correctness suite:**

```bash
# Default: full suite on two local H100s
python test_projection.py

# All available flags:
#   --cpu-only            Run only CPU contract checks (no GPU needed)
#   --world-size <int>    Number of GPUs / ranks (default: 2)
#   --seed <int>          Base random seed (default: 42)
#   --modal               Run on Modal H100s instead of local GPUs
```

The suite prints the CPU contract checks first, then the five GPU suites. It ends with `Result: ALL PASSED`. The recorded run took 25.7 s, including roughly 1 s of kernel compilation per new configuration.

**Run the benchmark:**

```bash
# Default: CUDA Graph replay, cold L2, 14-shape suite, standard baselines
python bench_projection.py

# All available flags (composable):
#   --eager               Measure eager launches instead of CUDA Graph replay
#   --warm-l2             Skip the 128 MiB L2 flush before each timed iteration
#   --fast-accum          Enable use_fast_accum in torch._scaled_mm baselines
#   --shapes <spec>       Comma-separated MxNxK_shard list (e.g. 16x4096x2048,256x4096x2048)
#   --warmup <int>        Warmup iterations per measurement (default: 20)
#   --iters <int>         Timed iterations per measurement (default: 100)
#   --world-size <int>    Number of GPUs / ranks (default: 2)
#   --seed <int>          Base random seed (default: 42)
#   --modal               Run on Modal H100s instead of local GPUs
```

### Modal

`--modal` runs the same command line inside a Modal container. The script builds an image from `nvidia/cuda:12.8.1-devel-ubuntu24.04`, installs the dependencies, uploads `src/`, the entry script, and `pyproject.toml`, requests `H100!:2`, and runs the entry script inside the container. Everything except `--modal` is forwarded to the container unchanged, so `--shapes`, `--warmup`, `--iters`, `--world-size`, `--cpu-only`, and `--seed` behave identically. Only the dispatching machine needs `modal` installed; the CUDA stack is imported inside the remote process.

```bash
# Correctness suite on two Modal H100s
python test_projection.py --modal

# Benchmarks, with the same flags as local runs
python bench_projection.py --modal
python bench_projection.py --modal --eager
python bench_projection.py --modal --fast-accum
python bench_projection.py --modal --fast-accum --eager
python bench_projection.py --modal --warm-l2
```
