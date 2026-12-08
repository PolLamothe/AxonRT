#include "CnnModel.hpp"
#include "Matrix.hpp"
#include "Model.hpp"
#include "Tensor3D.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

uint32_t read_u32(std::istream& in) {
    uint32_t val = 0;
    in.read(reinterpret_cast<char*>(&val), sizeof(val));
    if (!in) {
        throw std::runtime_error("Unexpected EOF while reading uint32");
    }
    return val;
}

std::vector<float> read_floats(std::istream& in, size_t count) {
    std::vector<float> buf(count);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(count * sizeof(float)));
    if (!in) {
        throw std::runtime_error("Unexpected EOF while reading floats");
    }
    return buf;
}

Tensor3D load_tensor3d(std::istream& in) {
    const uint32_t c = read_u32(in);
    const uint32_t h = read_u32(in);
    const uint32_t w = read_u32(in);
    Tensor3D t(c, h, w);
    const size_t total = static_cast<size_t>(c) * h * w;
    in.read(reinterpret_cast<char*>(t.raw_data()), static_cast<std::streamsize>(total * sizeof(float)));
    if (!in) {
        throw std::runtime_error("Unexpected EOF while reading Tensor3D");
    }
    return t;
}

std::unique_ptr<Conv2D> load_conv2d(std::istream& in, size_t pad_after) {
    const uint32_t out_c = read_u32(in);
    const uint32_t in_c = read_u32(in);
    const uint32_t kh = read_u32(in);
    const uint32_t kw = read_u32(in);

    std::vector<Tensor3D> kernels;
    kernels.reserve(out_c);
    const size_t k_elems = static_cast<size_t>(in_c) * kh * kw;
    for (uint32_t f = 0; f < out_c; ++f) {
        Tensor3D k(in_c, kh, kw);
        in.read(reinterpret_cast<char*>(k.raw_data()), static_cast<std::streamsize>(k_elems * sizeof(float)));
        if (!in) {
            throw std::runtime_error("Unexpected EOF while reading Conv2D kernels");
        }
        kernels.push_back(std::move(k));
    }

    const uint32_t bias_len = read_u32(in);
    std::vector<float> bias = read_floats(in, bias_len);
    return std::make_unique<Conv2D>(std::move(kernels), std::move(bias), 1, 0, pad_after);
}

std::unique_ptr<BatchNorm2D> load_batch_norm2d(std::istream& in) {
    const uint32_t c = read_u32(in);
    std::vector<float> gamma = read_floats(in, c);
    std::vector<float> beta = read_floats(in, c);
    std::vector<float> mean = read_floats(in, c);
    std::vector<float> var = read_floats(in, c);
    return std::make_unique<BatchNorm2D>(
        std::move(gamma), std::move(beta), std::move(mean), std::move(var), 1e-9f);
}

}  // namespace

int main() {
    std::ifstream weights_file("build/cnn_weights.bin", std::ios::binary);
    if (!weights_file) {
        throw std::runtime_error("Cannot open build/cnn_weights.bin (run python3 scripts/export_cnn.py first)");
    }

    std::ifstream sample_file("build/cnn_sample.bin", std::ios::binary);
    if (!sample_file) {
        throw std::runtime_error("Cannot open build/cnn_sample.bin (run python3 scripts/export_cnn.py first)");
    }

    CnnModel model;

    // Block 1: Conv(1->4, 3x3, pad_after=1) -> ReLU -> BN(4) -> MaxPool(2)
    model.add_conv_layer(load_conv2d(weights_file, 1));
    model.add_conv_layer(std::make_unique<ReLU3D>());
    model.add_conv_layer(load_batch_norm2d(weights_file));
    model.add_conv_layer(std::make_unique<MaxPool2D>(2));

    // Block 2: Conv(4->8, 3x3, pad_after=1) -> ReLU -> BN(8) -> MaxPool(2)
    model.add_conv_layer(load_conv2d(weights_file, 1));
    model.add_conv_layer(std::make_unique<ReLU3D>());
    model.add_conv_layer(load_batch_norm2d(weights_file));
    model.add_conv_layer(std::make_unique<MaxPool2D>(2));

    // Block 3: Conv(8->16, 3x3, pad_after=0) -> ReLU -> BN(16)
    model.add_conv_layer(load_conv2d(weights_file, 0));
    model.add_conv_layer(std::make_unique<ReLU3D>());
    model.add_conv_layer(load_batch_norm2d(weights_file));

    // Classifier: Flatten(400) -> Linear(400->128, Tanh) -> Linear(128->10, Sigmoid)
    Matrix w1 = load_matrix(weights_file);
    Matrix b1 = load_matrix(weights_file);
    Matrix w2 = load_matrix(weights_file);
    Matrix b2 = load_matrix(weights_file);
    model.add_linear_layer(Linear(std::move(w1), std::move(b1), Activation::Tanh));
    model.add_linear_layer(Linear(std::move(w2), std::move(b2), Activation::Sigmoid));

    Tensor3D x = load_tensor3d(sample_file);
    Matrix expected = load_matrix(sample_file);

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
    std::cout << "CNN parity test passed!\n";
    return 0;
}
