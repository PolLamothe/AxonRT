#include "CnnOps.hpp"
#include "Tensor3D.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Saved v0 naive 6-loop single-threaded conv2d baseline from src/CnnOps.cpp
Tensor3D conv2d_v0_naive(
    const Tensor3D& x,
    const std::vector<Tensor3D>& kernels,
    const std::vector<float>& bias,
    size_t stride = 1,
    size_t padding = 0,
    size_t pad_after = 0) {
    const size_t C = x.channels();
    const size_t H = x.height();
    const size_t W = x.width();
    const size_t K_h = kernels[0].height();
    const size_t K_w = kernels[0].width();

    Tensor3D padded(0, 0, 0);
    const Tensor3D* src = &x;
    if (padding > 0) {
        const size_t pad_h = H + 2 * padding;
        const size_t pad_w = W + 2 * padding;
        padded = Tensor3D(C, pad_h, pad_w);
        const float* x_raw = x.raw_data();
        float* pad_raw = padded.raw_data();
        for (size_t c = 0; c < C; ++c) {
            const float* x_ch = x_raw + c * H * W;
            float* pad_ch = pad_raw + c * pad_h * pad_w;
            for (size_t h = 0; h < H; ++h) {
                std::copy(x_ch + h * W, x_ch + (h + 1) * W, pad_ch + (h + padding) * pad_w + padding);
            }
        }
        src = &padded;
    }

    const size_t F = kernels.size();
    const size_t src_h = src->height();
    const size_t src_w = src->width();
    const size_t valid_h = (src_h - K_h) / stride + 1;
    const size_t valid_w = (src_w - K_w) / stride + 1;

    Tensor3D result(F, valid_h + 2 * pad_after, valid_w + 2 * pad_after);

    const float* src_data = src->raw_data();
    float* result_data = result.raw_data();
    const size_t out_h = result.height();
    const size_t out_w = result.width();

    for (size_t f = 0; f < F; ++f) {
        const float* current_kernel_data = kernels[f].raw_data();
        float* result_channel = result_data + f * out_h * out_w;
        for (size_t oh = 0; oh < valid_h; ++oh) {
            for (size_t ow = 0; ow < valid_w; ++ow) {
                float sum = bias[f];
                for (size_t c = 0; c < C; ++c) {
                    const float* current_channel = src_data + c * src_h * src_w;
                    const float* k_channel = current_kernel_data + c * K_h * K_w;
                    for (size_t kh = 0; kh < K_h; ++kh) {
                        const float* current_row = current_channel + (oh * stride + kh) * src_w;
                        const float* k_row = k_channel + kh * K_w;
                        for (size_t kw = 0; kw < K_w; ++kw) {
                            sum += current_row[ow * stride + kw] * k_row[kw];
                        }
                    }
                }
                result_channel[(oh + pad_after) * out_w + ow + pad_after] = sum;
            }
        }
    }

    return result;
}

float max_abs_diff(const Tensor3D& a, const Tensor3D& b) {
    const size_t n = a.channels() * a.height() * a.width();
    const float* pa = a.raw_data();
    const float* pb = b.raw_data();
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(pa[i] - pb[i]));
    }
    return m;
}

void run_conv_bench(
    const std::string& name,
    size_t C, size_t H, size_t W,
    size_t F, size_t K_h, size_t K_w,
    size_t stride, size_t padding) {
    Tensor3D x(C, H, W);
    float* x_data = x.raw_data();
    for (size_t i = 0; i < C * H * W; ++i) {
        x_data[i] = static_cast<float>((i % 13) - 6) * 0.1f;
    }

    std::vector<Tensor3D> kernels;
    kernels.reserve(F);
    for (size_t f = 0; f < F; ++f) {
        Tensor3D k(C, K_h, K_w);
        float* k_data = k.raw_data();
        for (size_t i = 0; i < C * K_h * K_w; ++i) {
            k_data[i] = static_cast<float>(((f + i) % 11) - 5) * 0.05f;
        }
        kernels.push_back(std::move(k));
    }
    std::vector<float> bias(F, 0.01f);

    const size_t out_h = (H + 2 * padding - K_h) / stride + 1;
    const size_t out_w = (W + 2 * padding - K_w) / stride + 1;
    const double flops = 2.0 * static_cast<double>(F) * static_cast<double>(out_h) *
                         static_cast<double>(out_w) * static_cast<double>(C) *
                         static_cast<double>(K_h) * static_cast<double>(K_w);

    auto t0 = std::chrono::steady_clock::now();
    Tensor3D y_naive = conv2d_v0_naive(x, kernels, bias, stride, padding);
    auto t1 = std::chrono::steady_clock::now();
    const double sec_naive = std::chrono::duration<double>(t1 - t0).count();

    auto t2 = std::chrono::steady_clock::now();
    Tensor3D y_opt = conv2d(x, kernels, bias, stride, padding);
    auto t3 = std::chrono::steady_clock::now();
    const double sec_opt = std::chrono::duration<double>(t3 - t2).count();

    const float diff = max_abs_diff(y_naive, y_opt);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== " << name << "  (" << C << "x" << H << "x" << W
              << " -> " << F << "x" << out_h << "x" << out_w
              << ", k=" << K_h << "x" << K_w << ", s=" << stride << ", p=" << padding << ") ===\n";
    std::cout << "  v0 naive (6 loops, 1 thread) : " << sec_naive * 1000.0 << " ms  ("
              << (flops / sec_naive / 1e9) << " GFLOPS)  [1.00x]\n";
    std::cout << "  current conv2d               : " << sec_opt * 1000.0 << " ms  ("
              << (flops / sec_opt / 1e9) << " GFLOPS)  [" << (sec_naive / sec_opt) << "x]\n";
    std::cout << "  max abs diff                 : " << std::scientific << diff << std::fixed << "\n\n";
}

}  // namespace

int main() {
    run_conv_bench("AlexNet Conv1",   3, 224, 224,  64, 11, 11, 4, 2);
    run_conv_bench("AlexNet Conv2",  64,  27,  27, 192,  5,  5, 1, 2);
    run_conv_bench("AlexNet Conv3", 192,  13,  13, 384,  3,  3, 1, 1);
    run_conv_bench("AlexNet Conv4", 384,  13,  13, 256,  3,  3, 1, 1);
    run_conv_bench("AlexNet Conv5", 256,  13,  13, 256,  3,  3, 1, 1);
    return 0;
}
