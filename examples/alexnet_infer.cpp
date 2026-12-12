#include "CnnModel.hpp"
#include "Matrix.hpp"
#include "Model.hpp"
#include "Ops.hpp"
#include "Tensor3D.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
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

std::unique_ptr<Conv2D> load_conv2d(std::istream& in, size_t stride, size_t padding) {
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
    return std::make_unique<Conv2D>(std::move(kernels), std::move(bias), stride, padding);
}

std::vector<std::string> load_labels(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open labels file: " + path);
    }
    std::vector<std::string> labels;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) {
            labels.push_back(line);
        }
    }
    return labels;
}

}  // namespace

int main(int argc, char* argv[]) {
    bool profile = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--profile") {
            profile = true;
        }
    }

    std::ifstream weights_file("build/alexnet_weights.bin", std::ios::binary);
    if (!weights_file) {
        throw std::runtime_error("Cannot open build/alexnet_weights.bin (run scripts/export_alexnet.py first)");
    }

    std::ifstream sample_file("build/alexnet_sample.bin", std::ios::binary);
    if (!sample_file) {
        throw std::runtime_error("Cannot open build/alexnet_sample.bin (run scripts/export_alexnet.py first)");
    }

    const std::vector<std::string> labels = load_labels("build/imagenet_labels.txt");

    const auto t_load_start = std::chrono::steady_clock::now();
    CnnModel model;

    auto add_layer = [&](std::unique_ptr<Layer3D> layer) {
        if (profile) {
            model.add_conv_layer(std::make_unique<TimedLayer>(std::move(layer)));
        } else {
            model.add_conv_layer(std::move(layer));
        }
    };

    // Feature extractor (5 Conv2D + 3 MaxPool2D)
    add_layer(load_conv2d(weights_file, 4, 2));
    add_layer(std::make_unique<ReLU3D>());
    add_layer(std::make_unique<MaxPool2D>(3, 2));

    add_layer(load_conv2d(weights_file, 1, 2));
    add_layer(std::make_unique<ReLU3D>());
    add_layer(std::make_unique<MaxPool2D>(3, 2));

    add_layer(load_conv2d(weights_file, 1, 1));
    add_layer(std::make_unique<ReLU3D>());

    add_layer(load_conv2d(weights_file, 1, 1));
    add_layer(std::make_unique<ReLU3D>());

    add_layer(load_conv2d(weights_file, 1, 1));
    add_layer(std::make_unique<ReLU3D>());
    add_layer(std::make_unique<MaxPool2D>(3, 2));

    // Classifier (3 Linear layers)
    for (int i = 0; i < 3; ++i) {
        Matrix w = load_matrix(weights_file);
        Matrix b = load_matrix(weights_file);
        const Activation act = (i < 2) ? Activation::ReLu : Activation::None;
        model.add_linear_layer(Linear(std::move(w), std::move(b), act));
    }

    const auto t_load_end = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();

    const Tensor3D input = load_tensor3d(sample_file);
    const Matrix expected = load_matrix(sample_file);

    const auto t_inf_start = std::chrono::steady_clock::now();
    const Matrix output = model.forward(input);
    const auto t_inf_end = std::chrono::steady_clock::now();
    const double inf_ms = std::chrono::duration<double, std::milli>(t_inf_end - t_inf_start).count();

    if (output.row() != expected.row() || output.col() != expected.col()) {
        throw std::runtime_error("Output shape mismatch with PyTorch reference");
    }

    float max_abs_err = 0.0f;
    for (size_t i = 0; i < output.col(); ++i) {
        max_abs_err = std::max(max_abs_err, std::fabs(output(0, i) - expected(0, i)));
    }

    const Matrix probs = softmax(output);
    std::vector<size_t> indices(output.col());
    std::iota(indices.begin(), indices.end(), 0);
    std::partial_sort(
        indices.begin(),
        indices.begin() + 5,
        indices.end(),
        [&](size_t a, size_t b) { return output(0, a) > output(0, b); });

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Weights loaded in : " << load_ms << " ms\n";
    std::cout << "Inference time    : " << inf_ms << " ms\n";
    std::cout << std::scientific << std::setprecision(4);
    std::cout << "Max abs error     : " << max_abs_err << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "AxonRT Top-5:\n";
    for (size_t rank = 0; rank < 5; ++rank) {
        const size_t idx = indices[rank];
        const std::string name = (idx < labels.size()) ? labels[idx] : "unknown";
        std::cout << "  " << (rank + 1) << ". [" << std::setw(3) << idx << "] "
                  << name << " (" << (probs(0, idx) * 100.0f) << "%)\n";
    }

    return 0;
}
