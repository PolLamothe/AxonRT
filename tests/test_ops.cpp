#include "Matrix.hpp"
#include "Ops.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

bool is_near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

void test_matrix() {
    Matrix m(2, 3, 1.5f);
    assert(m.row() == 2);
    assert(m.col() == 3);
    assert(is_near(m(0, 0), 1.5f));
    assert(is_near(m(1, 2), 1.5f));

    m(1, 2) = 4.0f;
    assert(is_near(m(1, 2), 4.0f));

    bool threw = false;
    try {
        (void)m(2, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void test_matmul() {
    // A (2x3) = [[1, 2, 3], [4, 5, 6]]
    Matrix a(2, 3);
    a(0, 0) = 1; a(0, 1) = 2; a(0, 2) = 3;
    a(1, 0) = 4; a(1, 1) = 5; a(1, 2) = 6;

    // B (3x2) = [[7, 8], [9, 10], [11, 12]]
    Matrix b(3, 2);
    b(0, 0) = 7;  b(0, 1) = 8;
    b(1, 0) = 9;  b(1, 1) = 10;
    b(2, 0) = 11; b(2, 1) = 12;

    // Expected: [[58, 64], [139, 154]]
    Matrix c = matmul(a, b);
    assert(c.row() == 2 && c.col() == 2);
    assert(is_near(c(0, 0), 58.0f));
    assert(is_near(c(0, 1), 64.0f));
    assert(is_near(c(1, 0), 139.0f));
    assert(is_near(c(1, 1), 154.0f));

    bool threw = false;
    try {
        (void)matmul(Matrix(2, 3), Matrix(2, 2));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);

    // Check multithreaded matmul matches single-threaded on small & non-multiple sizes
    Matrix c_mt = matmul_thread(a, b);
    assert(c_mt.row() == 2 && c_mt.col() == 2);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            assert(is_near(c_mt(i, j), c(i, j)));
        }
    }

    Matrix ra(137, 53);
    Matrix rb(53, 71);
    for (size_t i = 0; i < ra.row(); ++i)
        for (size_t j = 0; j < ra.col(); ++j)
            ra(i, j) = static_cast<float>((i * 7 + j * 3) % 11) * 0.1f;
    for (size_t i = 0; i < rb.row(); ++i)
        for (size_t j = 0; j < rb.col(); ++j)
            rb(i, j) = static_cast<float>((i * 5 + j * 13) % 9) * 0.1f;

    Matrix rc_ref = matmul(ra, rb);
    Matrix rc_mt = matmul_thread(ra, rb);
    Matrix rc_tiled = matmul_tiled_thread(ra, rb);
    for (size_t i = 0; i < rc_ref.row(); ++i) {
        for (size_t j = 0; j < rc_ref.col(); ++j) {
            assert(is_near(rc_mt(i, j), rc_ref(i, j), 1e-4f));
            assert(is_near(rc_tiled(i, j), rc_ref(i, j), 1e-4f));
        }
    }
}

void test_add_bias() {
    Matrix x(2, 3, 1.0f);
    Matrix bias(1, 3);
    bias(0, 0) = 10.0f;
    bias(0, 1) = 20.0f;
    bias(0, 2) = 30.0f;

    Matrix y = add_bias(x, bias);
    for (size_t i = 0; i < 2; ++i) {
        assert(is_near(y(i, 0), 11.0f));
        assert(is_near(y(i, 1), 21.0f));
        assert(is_near(y(i, 2), 31.0f));
    }
}

void test_relu() {
    Matrix x(1, 4);
    x(0, 0) = -3.0f;
    x(0, 1) = 0.0f;
    x(0, 2) = 2.5f;
    x(0, 3) = -0.1f;

    Matrix y = relu(x);
    assert(is_near(y(0, 0), 0.0f));
    assert(is_near(y(0, 1), 0.0f));
    assert(is_near(y(0, 2), 2.5f));
    assert(is_near(y(0, 3), 0.0f));
}

void test_softmax() {
    Matrix x(2, 3);
    x(0, 0) = 1.0f;    x(0, 1) = 2.0f;    x(0, 2) = 3.0f;
    // Large values to check numerical stability (no NaN/Inf)
    x(1, 0) = 1000.0f; x(1, 1) = 1001.0f; x(1, 2) = 1002.0f;

    Matrix y = softmax(x);
    for (size_t i = 0; i < 2; ++i) {
        float row_sum = y(i, 0) + y(i, 1) + y(i, 2);
        assert(is_near(row_sum, 1.0f));
        assert(is_near(y(i, 0), 0.09003057f));
        assert(is_near(y(i, 1), 0.24472847f));
        assert(is_near(y(i, 2), 0.66524096f));
    }
}

void test_tanh_and_sigmoid() {
    Matrix x(1, 3);
    x(0, 0) = -1.0f;
    x(0, 1) = 0.0f;
    x(0, 2) = 1.0f;

    Matrix t = tanh_op(x);
    assert(is_near(t(0, 0), -0.76159416f));
    assert(is_near(t(0, 1), 0.0f));
    assert(is_near(t(0, 2), 0.76159416f));

    Matrix s = sigmoid(x);
    assert(is_near(s(0, 0), 0.26894142f));
    assert(is_near(s(0, 1), 0.5f));
    assert(is_near(s(0, 2), 0.73105858f));
}

}  // namespace

int main() {
    test_matrix();
    test_matmul();
    test_add_bias();
    test_relu();
    test_softmax();
    test_tanh_and_sigmoid();
    std::cout << "All V0 ops tests passed!\n";
    return 0;
}
