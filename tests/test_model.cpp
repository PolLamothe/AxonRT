#include "Matrix.hpp"
#include "Model.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

bool is_near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

void test_empty_model_throws() {
    Model model;
    bool threw = false;
    try {
        (void)model.forward(Matrix(1, 2, 1.0f));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
}

void test_linear_invalid_bias_throws() {
    bool threw_rows = false;
    try {
        Linear l(Matrix(2, 3), Matrix(2, 3), Activation::None);
        (void)l;
    } catch (const std::invalid_argument&) {
        threw_rows = true;
    }
    assert(threw_rows);

    bool threw_cols = false;
    try {
        Linear l(Matrix(2, 3), Matrix(1, 2), Activation::None);
        (void)l;
    } catch (const std::invalid_argument&) {
        threw_cols = true;
    }
    assert(threw_cols);
}

void test_two_layer_forward() {
    // Layer 1: (1x2) * (2x2) + (1x2), ReLU
    Matrix w1(2, 2);
    w1(0, 0) = 1.0f;  w1(0, 1) = -2.0f;
    w1(1, 0) = 3.0f;  w1(1, 1) = 1.0f;
    Matrix b1(1, 2);
    b1(0, 0) = 0.5f;  b1(0, 1) = -1.0f;

    // Layer 2: (1x2) * (2x1) + (1x1), None
    Matrix w2(2, 1);
    w2(0, 0) = 2.0f;
    w2(1, 0) = -1.0f;
    Matrix b2(1, 1, 1.0f);

    Model model;
    model.add_layer(Linear(std::move(w1), std::move(b1), Activation::ReLu));
    model.add_layer(Linear(std::move(w2), std::move(b2), Activation::None));

    // x = [1, 1] -> x*w1 + b1 = [4.5, -2.0] -> ReLU -> [4.5, 0.0] -> *w2 + b2 = [10.0]
    Matrix x(1, 2, 1.0f);
    Matrix out = model.forward(x);
    assert(out.row() == 1 && out.col() == 1);
    assert(is_near(out(0, 0), 10.0f));
}

}  // namespace

int main() {
    test_empty_model_throws();
    test_linear_invalid_bias_throws();
    test_two_layer_forward();
    std::cout << "All Model tests passed!\n";
    return 0;
}
