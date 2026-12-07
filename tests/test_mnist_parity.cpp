#include "Matrix.hpp"
#include "Model.hpp"

#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>

int main() {
    std::ifstream weights_file("build/mnist_weights.bin", std::ios::binary);
    if (!weights_file) {
        throw std::runtime_error("Cannot open build/mnist_weights.bin (run python3 scripts/export_mnist.py first)");
    }

    Matrix w1 = load_matrix(weights_file);
    Matrix b1 = load_matrix(weights_file);
    Matrix w2 = load_matrix(weights_file);
    Matrix b2 = load_matrix(weights_file);

    std::ifstream sample_file("build/mnist_sample.bin", std::ios::binary);
    if (!sample_file) {
        throw std::runtime_error("Cannot open build/mnist_sample.bin (run python3 scripts/export_mnist.py first)");
    }

    Matrix x = load_matrix(sample_file);
    Matrix expected = load_matrix(sample_file);

    // Forward pass via Model: 784 -> 100 (Tanh) -> 10 (Sigmoid)
    Model model;
    model.add_layer(Linear(std::move(w1), std::move(b1), Activation::Tanh));
    model.add_layer(Linear(std::move(w2), std::move(b2), Activation::Sigmoid));
    Matrix out = model.forward(x);

    assert(out.row() == expected.row() && out.col() == expected.col());

    float max_err = 0.0f;
    size_t pred_cpp = 0;
    size_t pred_py = 0;
    for (size_t j = 0; j < out.col(); ++j) {
        float err = std::fabs(out(0, j) - expected(0, j));
        if (err > max_err) max_err = err;
        if (out(0, j) > out(0, pred_cpp)) pred_cpp = j;
        if (expected(0, j) > expected(0, pred_py)) pred_py = j;
        assert(err < 1e-5f);
    }

    assert(pred_cpp == pred_py);

    std::cout << "C++ output    : " << out;
    std::cout << "Python output : " << expected;
    std::cout << "Predicted     : " << pred_cpp << " (Python: " << pred_py << ")\n";
    std::cout << "Max abs error : " << max_err << "\n";
    std::cout << "MNIST parity test passed!\n";
    return 0;
}
