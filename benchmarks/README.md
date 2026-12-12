# Benchmarks

## `matmul` progression (CPU)

Measured on Apple Silicon, compiled with:

```bash
clang++ -std=c++20 -O3 -Iinclude src/Matrix.cpp src/Ops.cpp benchmarks/bench_matmul.cpp -o build/bench_matmul && ./build/bench_matmul
```

| Matrix size | v0 naive (`i-k-j`, `operator()`) | v1 loop order (`i-j-k`, `operator()`) | v2 raw pointers (`i-j-k`, auto-SIMD) | v3 multithreaded (`std::thread`) | v4 tiled + threads (`BS=64`) | Best speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 256 × 256 | 85.56 ms (0.39 GFLOPS) | 36.42 ms (0.92 GFLOPS) | 1.20 ms (27.97 GFLOPS) | 0.41 ms (81.36 GFLOPS) | **0.37 ms (91.29 GFLOPS)** | **232.8x** |
| 512 × 512 | 481.02 ms (0.56 GFLOPS) | 281.95 ms (0.95 GFLOPS) | 9.62 ms (27.91 GFLOPS) | 3.78 ms (71.04 GFLOPS) | **3.10 ms (86.71 GFLOPS)** | **155.4x** |
| 1024 × 1024 | 4038.34 ms (0.53 GFLOPS) | 2271.60 ms (0.95 GFLOPS) | 76.45 ms (28.09 GFLOPS) | **19.96 ms (107.61 GFLOPS)** | 28.26 ms (76.00 GFLOPS) | **202.4x** |
| 2048 × 2048 | — | — | 668.05 ms (25.72 GFLOPS) | **188.97 ms (90.91 GFLOPS)** | 216.45 ms (79.37 GFLOPS) | **3.5x vs v2** |

### What changed at each step

- **v0 → v1 (~1.7x–2.3x) — Cache locality:** Reordering the loops from `i-k-j` to `i-j-k` makes both `B` and `C` accesses contiguous in row-major memory (`+1` stride instead of jumping by `N` floats per iteration), reducing L1 cache misses. Still capped around ~1 GFLOPS because `Matrix::operator()` is defined in `src/Matrix.cpp` with bounds checks.
- **v1 → v2 (~29x–30x) — Raw pointers & auto-vectorization (ARM NEON FMA):**
  - Moving to raw row pointers (`raw_data()`) removes function calls and `if (...) throw` bounds checks from the inner loop.
  - Because the inner loop now has contiguous memory accesses and no opaque calls or exceptions, Clang (`-O3`) auto-vectorizes `c[k] += a_ij * b[k]` using **SIMD** (*Single Instruction, Multiple Data*) **ARM NEON** instructions.
  - On ARM64, NEON registers are 128-bit wide (**4 `float`s** at once), and the **FMA** (*Fused Multiply-Add*, `fmla v*.4s`) instruction performs 4 multiplications + 4 additions (8 FLOPs) in a single instruction.
  - You can verify Clang emits `fmla` on `src/Ops.cpp` with:
    ```bash
    clang++ -std=c++20 -O3 -Iinclude -S src/Ops.cpp -o - | grep fmla
    ```
- **v2 → v3 (~2.5x–3.8x, peaking at ~108 GFLOPS) — Multithreading (`std::thread`):**
  - Output rows `[0, a_row)` are partitioned into contiguous row blocks across `std::thread::hardware_concurrency()` threads.
  - Each thread writes exclusively to its own slice of `result` and only reads `A` and `B`, requiring no mutexes and avoiding false sharing.
  - Scaling is sub-linear with core count due to Apple Silicon's heterogeneous P-cores / E-cores (uniform static row splits wait on the slowest cores) and shared memory bandwidth.
- **v3 → v4 (cache blocking, `BS=64`) — Mixed results (always measure!):**
  - Tiling beats `v3` on `256 × 256` (+12%, 91 GFLOPS) and `512 × 512` (+22%, 87 GFLOPS), but loses on `1024 × 1024` and `2048 × 2048` (76–79 GFLOPS vs 91–108 GFLOPS).
  - Why: on power-of-two widths (`1024` = 4 KB/row, `2048` = 8 KB/row), strided tile rows without **matrix packing** suffer L1 cache set associativity conflicts and shorter inner loops (`64`) disrupt the hardware prefetcher, while Apple Silicon's large L2 cache (12–16 MB) already absorbs most of `B` for `v3`'s linear streaming.
  - Takeaway: simple 6-loop tiling without packing/register blocking is not a guaranteed win on Apple Silicon; keeping `v3` as the fastest large-matrix path until matrix packing is implemented.

## `conv2d` progression (CPU, AlexNet layers)

Measured on Apple Silicon in Release mode (`-O3`) with `./build_release/bench_conv2d`:

| Layer | Shape (`C×H×W → F×oH×oW`) | v0 naive (6 loops, 1 thread) | v1 `im2col + matmul_thread` | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| Conv1 (`11×11, s=4, p=2`) | `3×224×224 → 64×55×55` | 72.08 ms (1.95 GFLOPS) | **3.16 ms (44.49 GFLOPS)** | **22.8x** |
| Conv2 (`5×5, s=1, p=2`) | `64×27×27 → 192×27×27` | 215.03 ms (2.08 GFLOPS) | **8.49 ms (52.77 GFLOPS)** | **25.3x** |
| Conv3 (`3×3, s=1, p=1`) | `192×13×13 → 384×13×13` | 200.62 ms (1.12 GFLOPS) | **4.78 ms (46.96 GFLOPS)** | **42.0x** |
| Conv4 (`3×3, s=1, p=1`) | `384×13×13 → 256×13×13` | 204.87 ms (1.46 GFLOPS) | **4.84 ms (61.72 GFLOPS)** | **42.3x** |
| Conv5 (`3×3, s=1, p=1`) | `256×13×13 → 256×13×13` | 125.14 ms (1.59 GFLOPS) | **3.15 ms (63.36 GFLOPS)** | **39.8x** |

## AlexNet end-to-end inference (CPU, 224×224, 61M params)

Measured on Apple Silicon in Release mode (`-O3`), single image (`3 × 224 × 224`), verified against pretrained `torchvision` AlexNet (`max abs error: 4.29e-6`):

```bash
python3 scripts/export_alexnet.py
cmake -B build_release -DCMAKE_BUILD_TYPE=Release
cmake --build build_release --target alexnet_infer
./build_release/alexnet_infer           # or --profile for per-layer timings
```

| Implementation | Inference time | vs PyTorch CPU | Notes |
| :--- | :---: | :---: | :--- |
| PyTorch CPU (`torch 2.15`, reference) | 17.85 ms | 1.0x | Multi-threaded BLAS / QNNPACK |
| AxonRT v0 (naive 6-loop `conv2d`, single-threaded) | 717.58 ms | 0.025x (40.2x slower) | Baseline before `im2col + matmul` |
| AxonRT v1 (`im2col + matmul_thread`) | **25.45 ms** | **0.70x (1.43x slower)** | **28.2x speedup over v0** (median of 3 runs) |

## Weight loading (AlexNet, 233 MB)

Measured on Apple Silicon in Release mode (`-O3`), warm OS page cache, loading `build/alexnet_weights.bin` (61M `float32` parameters, 233 MB):

| Implementation | Load time | Throughput | Speedup |
| :--- | :---: | :---: | :---: |
| v0 `std::ifstream` (element-by-element `load_matrix`) | 714.28 ms | 0.33 GB/s | 1.0x |
| v1 `MappedFile` (POSIX `mmap` + `BinaryReader` `memcpy`) | **38.95 ms** | **~6.0 GB/s** | **18.3x** |

- **Why:** v0 issued ~58.6M individual `istream::read(..., 4)` calls for the three fully-connected layers. `MappedFile` maps the file directly into virtual memory (RAII move-only wrapper around POSIX `mmap`/`munmap`) and copies each weight buffer in a single `std::memcpy`.
- **Next step for `< 1 ms` load:** non-owning `std::span<const float>` views backed directly by `MappedFile` (true zero-copy, no `std::vector` allocation).
