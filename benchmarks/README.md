# Benchmarks

## `matmul` progression (CPU)

Measured on Apple Silicon, compiled with:

```bash
clang++ -std=c++20 -O3 -Iinclude src/Matrix.cpp src/Ops.cpp benchmarks/bench_matmul.cpp -o build/bench_matmul && ./build/bench_matmul
```

| Matrix size | v0 naive (`i-k-j`, `operator()`) | v1 loop order (`i-j-k`, `operator()`) | v2 raw pointers (`i-j-k`, auto-SIMD) | v3 multithreaded (`std::thread`) | Speedup (v3 vs v0) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 256 × 256 | 75.90 ms (0.44 GFLOPS) | 35.70 ms (0.94 GFLOPS) | 1.20 ms (27.96 GFLOPS) | 0.51 ms (66.21 GFLOPS) | 149.8x |
| 512 × 512 | 483.50 ms (0.56 GFLOPS) | 292.92 ms (0.92 GFLOPS) | 10.53 ms (25.50 GFLOPS) | 3.65 ms (73.60 GFLOPS) | 132.6x |
| 1024 × 1024 | 4045.65 ms (0.53 GFLOPS) | 2311.68 ms (0.93 GFLOPS) | 77.08 ms (27.86 GFLOPS) | 20.50 ms (104.76 GFLOPS) | 197.4x |

### What changed at each step

- **v0 → v1 (~1.7x–2.1x) — Cache locality:** Reordering the loops from `i-k-j` to `i-j-k` makes both `B` and `C` accesses contiguous in row-major memory (`+1` stride instead of jumping by `N` floats per iteration), reducing L1 cache misses. Still capped around ~1 GFLOPS because `Matrix::operator()` is defined in `src/Matrix.cpp` with bounds checks.
- **v1 → v2 (~28x–30x) — Raw pointers & auto-vectorization (ARM NEON FMA):**
  - Moving to raw row pointers (`raw_data()`) removes function calls and `if (...) throw` bounds checks from the inner loop.
  - Because the inner loop now has contiguous memory accesses and no opaque calls or exceptions, Clang (`-O3`) auto-vectorizes `c[k] += a_ij * b[k]` using **SIMD** (*Single Instruction, Multiple Data*) **ARM NEON** instructions.
  - On ARM64, NEON registers are 128-bit wide (**4 `float`s** at once), and the **FMA** (*Fused Multiply-Add*, `fmla v*.4s`) instruction performs 4 multiplications + 4 additions (8 FLOPs) in a single instruction.
  - You can verify Clang emits `fmla` on `src/Ops.cpp` with:
    ```bash
    clang++ -std=c++20 -O3 -Iinclude -S src/Ops.cpp -o - | grep fmla
    ```
- **v2 → v3 (~2.4x–3.8x, crossing 100 GFLOPS) — Multithreading (`std::thread`):**
  - Output rows `[0, a_row)` are partitioned into contiguous row blocks across `std::thread::hardware_concurrency()` threads.
  - Each thread writes exclusively to its own slice of `result` and only reads `A` and `B`, requiring no mutexes and avoiding false sharing.
  - Scaling is ~3.8x on `1024 × 1024` rather than linear with core count due to Apple Silicon's heterogeneous P-cores / E-cores (uniform static row splits wait on the slowest cores) and shared memory bandwidth.
