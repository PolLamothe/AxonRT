#pragma once
#include "Tensor3D.hpp"

Tensor3D relu(const Tensor3D& tensor);
  
Tensor3D max_pool2d(const Tensor3D& x, size_t pool_size, size_t stride = 0);

Tensor3D batch_norm2d(
    const Tensor3D& x,
    const std::vector<float>& gamma,
    const std::vector<float>& beta,
    const std::vector<float>& mean,
    const std::vector<float>& var,
    float eps = 1e-9f);

Tensor3D conv2d(
    const Tensor3D& x,
    const std::vector<Tensor3D>& kernels,
    const std::vector<float>& bias,
    size_t stride = 1,
    size_t padding = 0,
    size_t pad_after = 0);