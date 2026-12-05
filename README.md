# AxonRT

A small neural network inference engine written from scratch in C++20, with no ML dependencies.

## Why this project?

I wanted to understand what actually happens under the hood when running a neural network, instead of only calling PyTorch or NumPy. The goal is to build everything step by step, starting from a simple CPU implementation and progressively adding optimizations (cache-friendly loops, multithreading, SIMD, and later CUDA) as I learn them.

## Current plan

- **V0 (in progress):** Basic dynamic `Matrix` class, naive `matmul`, `add_bias`, `relu`, and `softmax`, then run a small 2-layer MLP trained in Python and check that the C++ outputs match Python.
- **V1:** Clean project structure with CMake, sanitizers (ASan/UBSan), and unit tests.
- **Later:** CPU optimization (loop reordering, cache blocking, multithreading, SIMD), binary weight loading, and GPU acceleration with CUDA.
