#include "Matrix.hpp"
#include "Ops.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

namespace {

Matrix matmul_naive(const Matrix& a, const Matrix& b) {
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

void run_bench(size_t n) {
    Matrix a(n, n, 1.0f);
    Matrix b(n, n, 2.0f);

    const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);

    auto t0 = std::chrono::steady_clock::now();
    Matrix c_naive = matmul_naive(a, b);
    auto t1 = std::chrono::steady_clock::now();

    auto t2 = std::chrono::steady_clock::now();
    Matrix c_opt = matmul(a, b);
    auto t3 = std::chrono::steady_clock::now();

    const double sec_naive = std::chrono::duration<double>(t1 - t0).count();
    const double sec_opt = std::chrono::duration<double>(t3 - t2).count();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== N = " << n << " x " << n << " ===\n";
    std::cout << "  Naive (i-k-j)          : " << sec_naive * 1000.0 << " ms  ("
              << (flops / sec_naive / 1e9) << " GFLOPS)\n";
    std::cout << "  Cache-friendly (i-j-k) : " << sec_opt * 1000.0 << " ms  ("
              << (flops / sec_opt / 1e9) << " GFLOPS)\n";
    std::cout << "  Speedup                : " << (sec_naive / sec_opt) << "x\n";
    // Prevent dead-code elimination and sanity-check both outputs match
    std::cout << "  Check c(0,0)           : " << c_naive(0, 0) << " vs " << c_opt(0, 0) << "\n\n";
}

}  // namespace

int main() {
    run_bench(256);
    run_bench(512);
    run_bench(1024);
    return 0;
}
