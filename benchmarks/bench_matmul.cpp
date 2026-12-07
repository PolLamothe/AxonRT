#include "Matrix.hpp"
#include "Ops.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

namespace {

Matrix matmul_v0_naive(const Matrix& a, const Matrix& b) {
    Matrix result(a.row(), b.col());
    for (size_t i = 0; i < a.row(); ++i) {
        for (size_t k = 0; k < b.col(); ++k) {
            for (size_t j = 0; j < a.col(); ++j) {
                result(i, k) += a(i, j) * b(j, k);
            }
        }
    }
    return result;
}

Matrix matmul_v1_loop_order(const Matrix& a, const Matrix& b) {
    Matrix result(a.row(), b.col());
    for (size_t i = 0; i < a.row(); ++i) {
        for (size_t j = 0; j < a.col(); ++j) {
            const float a_ij = a(i, j);
            for (size_t k = 0; k < b.col(); ++k) {
                result(i, k) += a_ij * b(j, k);
            }
        }
    }
    return result;
}

template <typename Fn>
double measure_seconds(Fn&& fn, float& sink) {
    auto t0 = std::chrono::steady_clock::now();
    Matrix c = fn();
    auto t1 = std::chrono::steady_clock::now();
    sink = c(0, 0);
    return std::chrono::duration<double>(t1 - t0).count();
}

void run_bench(size_t n, bool include_slow = true) {
    Matrix a(n, n, 1.0f);
    Matrix b(n, n, 2.0f);

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== N = " << n << " x " << n << " ===\n";

    double ref_time = 0.0;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;

    if (include_slow) {
        const double t_v0 = measure_seconds([&] { return matmul_v0_naive(a, b); }, s0);
        const double t_v1 = measure_seconds([&] { return matmul_v1_loop_order(a, b); }, s1);
        ref_time = t_v0;
        std::cout << "  v0 naive (i-k-j, operator())     : " << t_v0 * 1000.0 << " ms  ("
                  << (flops / t_v0 / 1e9) << " GFLOPS)  [1.00x]\n";
        std::cout << "  v1 loop order (i-j-k, operator()): " << t_v1 * 1000.0 << " ms  ("
                  << (flops / t_v1 / 1e9) << " GFLOPS)  [" << (ref_time / t_v1) << "x]\n";
    }

    const double t_v2 = measure_seconds([&] { return matmul(a, b); }, s2);
    const double t_v3 = measure_seconds([&] { return matmul_thread(a, b); }, s3);
    const double t_v4 = measure_seconds([&] { return matmul_tiled_thread(a, b); }, s4);
    if (!include_slow) ref_time = t_v2;

    std::cout << "  v2 raw pointers (i-j-k, SIMD)    : " << t_v2 * 1000.0 << " ms  ("
              << (flops / t_v2 / 1e9) << " GFLOPS)  [" << (ref_time / t_v2) << "x]\n";
    std::cout << "  v3 multithreaded (std::thread)   : " << t_v3 * 1000.0 << " ms  ("
              << (flops / t_v3 / 1e9) << " GFLOPS)  [" << (ref_time / t_v3) << "x]\n";
    std::cout << "  v4 tiled + threads (BS=64)       : " << t_v4 * 1000.0 << " ms  ("
              << (flops / t_v4 / 1e9) << " GFLOPS)  [" << (ref_time / t_v4) << "x]\n";
    std::cout << "  Check c(0,0)                     : " << s2 << " / " << s3 << " / " << s4 << "\n\n";
}

}  // namespace

int main() {
    run_bench(256, true);
    run_bench(512, true);
    run_bench(1024, true);
    run_bench(2048, false);
    return 0;
}
