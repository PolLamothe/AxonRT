# AxonRT

A small neural network inference engine written from scratch in C++20, with no ML dependencies.

## Why this project?

I wanted to understand what actually happens under the hood when running a neural network, instead of only calling PyTorch or NumPy. The goal is to build everything step by step, starting from a simple CPU implementation and progressively adding optimizations (cache-friendly loops, multithreading, SIMD, and later CUDA) as I learn them.

## Current plan

- **V0 (done):** Basic dynamic `Matrix` class, `matmul`, `add_bias`, `relu`, `softmax`, `tanh`, and `sigmoid`, binary weight loading, and a 2-layer MNIST MLP exported from my [Neural-Network-Scratch](https://github.com/PolLamothe/Neural-Network-Scratch) repo verified against Python (`max error < 1e-5`).
- **V1 (next):** Clean project structure with CMake, sanitizers (ASan/UBSan), and layer/model abstractions.
- **Later:** CPU optimization (inlining/raw access, cache blocking, multithreading, SIMD), `mmap` loading, and GPU acceleration with CUDA.

## Quick start

Clone with the submodule (used to export weights from the trained MNIST model):

```bash
git clone --recurse-submodules https://github.com/PolLamothe/AxonRT.git
cd AxonRT
```

If you already cloned without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

Run the unit tests and MNIST parity check:

```bash
mkdir -p build
python3 scripts/export_mnist.py

clang++ -std=c++20 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -Iinclude src/Matrix.cpp src/Ops.cpp tests/test_ops.cpp -o build/test_ops && ./build/test_ops
clang++ -std=c++20 -Wall -Wextra -Wpedantic -fsanitize=address,undefined -Iinclude src/Matrix.cpp src/Ops.cpp tests/test_mnist_parity.cpp -o build/test_mnist_parity && ./build/test_mnist_parity
```
