# Benchmarks

## `matmul` progression (CPU)

Measured on Apple Silicon, single-threaded, compiled with:

```bash
clang++ -std=c++20 -O3 -Iinclude src/Matrix.cpp src/Ops.cpp benchmarks/bench_matmul.cpp -o build/bench_matmul && ./build/bench_matmul
```

| Matrix size | v0 naive (`i-k-j`, `operator()`) | v1 loop order (`i-j-k`, `operator()`) | v2 raw pointers (`i-j-k`, auto-SIMD) | Speedup (v2 vs v0) |
| :--- | :---: | :---: | :---: | :---: |
| 256 × 256 | 90.62 ms (0.37 GFLOPS) | 35.34 ms (0.95 GFLOPS) | 1.17 ms (28.65 GFLOPS) | 77.4x |
| 512 × 512 | 470.44 ms (0.57 GFLOPS) | 279.28 ms (0.96 GFLOPS) | 9.47 ms (28.35 GFLOPS) | 49.7x |
| 1024 × 1024 | 3935.14 ms (0.55 GFLOPS) | 2232.34 ms (0.96 GFLOPS) | 75.76 ms (28.34 GFLOPS) | 51.9x |

### What changed at each step

- **v0 → v1 (~1.7x–2.6x) — Cache locality:** Reordering the loops from `i-k-j` to `i-j-k` makes both `B` and `C` accesses contiguous in row-major memory (`+1` stride instead of jumping by `N` floats per iteration), reducing L1 cache misses. Still capped around ~1 GFLOPS because `Matrix::operator()` is defined in `src/Matrix.cpp` with bounds checks.
- **v1 → v2 (~29x–30x) — Raw pointers & auto-vectorization (ARM NEON FMA):**
  - Moving to raw row pointers (`raw_data()`) removes function calls and `if (...) throw` bounds checks from the inner loop.
  - Because the inner loop now has contiguous memory accesses and no opaque calls or exceptions, Clang (`-O3`) auto-vectorizes `c[k] += a_ij * b[k]` using **SIMD** (*Single Instruction, Multiple Data*) **ARM NEON** instructions.
  - On ARM64, NEON registers are 128-bit wide (**4 `float`s** at once), and the **FMA** (*Fused Multiply-Add*, `fmla v*.4s`) instruction performs 4 multiplications + 4 additions (8 FLOPs) in a single instruction.
  - You can verify Clang emits `fmla` on `src/Ops.cpp` with:
    ```bash
    clang++ -std=c++20 -O3 -Iinclude -S src/Ops.cpp -o - | grep fmla
    ```
