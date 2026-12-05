# Benchmarks

## `matmul` — loop order (`i-k-j` vs `i-j-k`)

Measured on Apple Silicon, single-threaded, compiled with:

```bash
clang++ -std=c++20 -O3 -Iinclude src/Matrix.cpp src/Ops.cpp benchmarks/bench_matmul.cpp -o build/bench_matmul && ./build/bench_matmul
```

| Matrix size | Naive (`i-k-j`) | Cache-friendly (`i-j-k`) | Speedup |
| :--- | :---: | :---: | :---: |
| 256 × 256 | 84.18 ms (0.40 GFLOPS) | 37.63 ms (0.89 GFLOPS) | 2.24x |
| 512 × 512 | 480.27 ms (0.56 GFLOPS) | 283.50 ms (0.95 GFLOPS) | 1.69x |
| 1024 × 1024 | 3945.48 ms (0.54 GFLOPS) | 2237.38 ms (0.96 GFLOPS) | 1.76x |

Note: both versions currently cap around ~1 GFLOPS because `Matrix::operator()` is defined in `src/Matrix.cpp` with bounds checks, which prevents inlining and SIMD auto-vectorization in the inner loop.
