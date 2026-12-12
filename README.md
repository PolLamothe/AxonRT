# AxonRT

A small neural network inference engine written from scratch in C++20, with no ML dependencies.

## Why this project?

I wanted to understand what actually happens under the hood when running a neural network, instead of only calling PyTorch or NumPy. The goal is to build everything step by step, starting from a simple CPU implementation and progressively adding optimizations (cache-friendly loops, multithreading, SIMD, and later CUDA) as I learn them.

## Current plan

- **V0 (done):** Basic dynamic `Matrix` class, `matmul`, `add_bias`, `relu`, `softmax`, `tanh`, and `sigmoid`, binary weight loading, and a 2-layer MNIST MLP exported from my [Neural-Network-Scratch](https://github.com/PolLamothe/Neural-Network-Scratch) repo verified against Python (`max error < 1e-5`).
- **V1 (done):** CMake build with sanitizers (ASan/UBSan) and CTest, plus `Linear` and `Model` abstractions.
- **V2 (done):** CNN support — `Tensor3D` (CHW layout + `flatten`), `conv2d`, `batch_norm2d`, `max_pool2d`, `relu`, polymorphic `Layer3D` / `CnnModel`, and full CNN parity against [Neural-Network-Scratch](https://github.com/PolLamothe/Neural-Network-Scratch) (`max error < 1e-6`, ~81x faster than Python).
- **V3 (done):** Pretrained **AlexNet** (ImageNet, 224×224, 61M params) running end-to-end with standard `padding` and `stride` (`max error < 1e-5` vs PyTorch), accelerated **28x** (717 ms → **25.5 ms**, within 1.43x of PyTorch CPU) via `im2col + matmul_thread`, plus per-layer profiling (`TimedLayer` decorator).
- **Later:** Further CPU optimization (matrix packing, register blocking), `mmap` loading, and GPU acceleration with CUDA.

## Quick start

Clone with the submodule (used to export weights from the reference Python models):

```bash
git clone --recurse-submodules https://github.com/PolLamothe/AxonRT.git
cd AxonRT
```

If you already cloned without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

Export the reference weights and run all tests with sanitizers:

```bash
python3 scripts/export_mnist.py
python3 scripts/export_cnn.py
cmake -B build -DCMAKE_BUILD_TYPE=Debug -DAXONRT_SANITIZERS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

Build and run the `matmul` benchmark in Release mode (see [benchmarks/README.md](benchmarks/README.md) for results):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DAXONRT_SANITIZERS=OFF
cmake --build build
./build/bench_matmul
```
