#include "CnnOps.hpp"
#include "Tensor3D.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

bool is_near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

template <typename Fn>
void expect_invalid_arg(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void test_relu() {
    Tensor3D x(2, 2, 2);
    const std::vector<float> vals = {-3.0f, 0.0f, 2.5f, -0.1f, 4.0f, -7.0f, 0.5f, 1.0f};
    const std::vector<float> expected = {0.0f, 0.0f, 2.5f, 0.0f, 4.0f, 0.0f, 0.5f, 1.0f};

    for (size_t i = 0; i < vals.size(); ++i) {
        x.raw_data()[i] = vals[i];
    }

    Tensor3D y = relu(x);
    assert(y.channels() == 2 && y.height() == 2 && y.width() == 2);
    for (size_t i = 0; i < expected.size(); ++i) {
        assert(is_near(y.raw_data()[i], expected[i]));
    }
}

void test_max_pool2d() {
    Tensor3D x(2, 4, 4);

    // Channel 0: mixed values
    const float ch0[4][4] = {
        {1.0f, 3.0f, 2.0f, 0.0f},
        {4.0f, 2.0f, -1.0f, 1.0f},
        {0.0f, 7.0f, 5.0f, 3.0f},
        {6.0f, 1.0f, 2.0f, 9.0f},
    };
    // Channel 1: all negative values (verifies -inf initialization)
    const float ch1[4][4] = {
        {-5.0f, -2.0f, -8.0f, -4.0f},
        {-9.0f, -3.0f, -6.0f, -7.0f},
        {-1.0f, -4.0f, -10.0f, -12.0f},
        {-2.0f, -5.0f, -11.0f, -15.0f},
    };

    for (size_t h = 0; h < 4; ++h) {
        for (size_t w = 0; w < 4; ++w) {
            x(0, h, w) = ch0[h][w];
            x(1, h, w) = ch1[h][w];
        }
    }

    Tensor3D y = max_pool2d(x, 2);
    assert(y.channels() == 2 && y.height() == 2 && y.width() == 2);

    assert(is_near(y(0, 0, 0), 4.0f));
    assert(is_near(y(0, 0, 1), 2.0f));
    assert(is_near(y(0, 1, 0), 7.0f));
    assert(is_near(y(0, 1, 1), 9.0f));

    assert(is_near(y(1, 0, 0), -2.0f));
    assert(is_near(y(1, 0, 1), -4.0f));
    assert(is_near(y(1, 1, 0), -1.0f));
    assert(is_near(y(1, 1, 1), -10.0f));

    expect_invalid_arg([&]() { (void)max_pool2d(x, 0); });
    expect_invalid_arg([&]() { (void)max_pool2d(Tensor3D(1, 3, 4), 2); });
    expect_invalid_arg([&]() { (void)max_pool2d(Tensor3D(1, 4, 3), 2); });
}

void test_batch_norm2d() {
    Tensor3D x(2, 2, 2);
    // Channel 0: {1, 3, 5, 7}
    x(0, 0, 0) = 1.0f;
    x(0, 0, 1) = 3.0f;
    x(0, 1, 0) = 5.0f;
    x(0, 1, 1) = 7.0f;
    // Channel 1: {2, 2, 4, 4}
    x(1, 0, 0) = 2.0f;
    x(1, 0, 1) = 2.0f;
    x(1, 1, 0) = 4.0f;
    x(1, 1, 1) = 4.0f;

    const std::vector<float> gamma = {2.0f, 0.5f};
    const std::vector<float> beta = {1.0f, -1.0f};
    const std::vector<float> mean = {4.0f, 3.0f};
    const std::vector<float> var = {4.0f, 0.25f};

    Tensor3D y = batch_norm2d(x, gamma, beta, mean, var, 0.0f);
    assert(y.channels() == 2 && y.height() == 2 && y.width() == 2);

    // Ch0: 2 * (x - 4) / 2 + 1 = x - 3
    assert(is_near(y(0, 0, 0), -2.0f));
    assert(is_near(y(0, 0, 1), 0.0f));
    assert(is_near(y(0, 1, 0), 2.0f));
    assert(is_near(y(0, 1, 1), 4.0f));

    // Ch1: 0.5 * (x - 3) / 0.5 - 1 = x - 4
    assert(is_near(y(1, 0, 0), -2.0f));
    assert(is_near(y(1, 0, 1), -2.0f));
    assert(is_near(y(1, 1, 0), 0.0f));
    assert(is_near(y(1, 1, 1), 0.0f));

    // Default eps prevents division by zero when var == 0
    Tensor3D y_zero_var = batch_norm2d(Tensor3D(1, 1, 1, 5.0f), {1.0f}, {2.0f}, {5.0f}, {0.0f});
    assert(is_near(y_zero_var(0, 0, 0), 2.0f));

    expect_invalid_arg([&]() { (void)batch_norm2d(x, {1.0f}, beta, mean, var); });
    expect_invalid_arg([&]() { (void)batch_norm2d(x, gamma, {1.0f}, mean, var); });
    expect_invalid_arg([&]() { (void)batch_norm2d(x, gamma, beta, {1.0f}, var); });
    expect_invalid_arg([&]() { (void)batch_norm2d(x, gamma, beta, mean, {1.0f}); });
}

void test_conv2d_correlation_and_pad_after() {
    Tensor3D x(1, 3, 3);
    float v = 1.0f;
    for (size_t h = 0; h < 3; ++h) {
        for (size_t w = 0; w < 3; ++w) {
            x(0, h, w) = v++;
        }
    }

    // Asymmetric kernel verifies 2D correlation (not flipped convolution)
    Tensor3D k(1, 2, 2);
    k(0, 0, 0) = 1.0f;
    k(0, 0, 1) = 2.0f;
    k(0, 1, 0) = 3.0f;
    k(0, 1, 1) = 4.0f;

    const std::vector<Tensor3D> kernels = {k};
    const std::vector<float> bias = {10.0f};

    // Without pad_after
    Tensor3D y = conv2d(x, kernels, bias, 0);
    assert(y.channels() == 1 && y.height() == 2 && y.width() == 2);
    assert(is_near(y(0, 0, 0), 47.0f));
    assert(is_near(y(0, 0, 1), 57.0f));
    assert(is_near(y(0, 1, 0), 77.0f));
    assert(is_near(y(0, 1, 1), 87.0f));

    // With pad_after = 1 (matches Neural-Network-Scratch ConvolutionalLayer)
    Tensor3D y_pad = conv2d(x, kernels, bias, 1);
    assert(y_pad.channels() == 1 && y_pad.height() == 4 && y_pad.width() == 4);
    assert(is_near(y_pad(0, 1, 1), 47.0f));
    assert(is_near(y_pad(0, 1, 2), 57.0f));
    assert(is_near(y_pad(0, 2, 1), 77.0f));
    assert(is_near(y_pad(0, 2, 2), 87.0f));

    // Verify zero border
    for (size_t h = 0; h < 4; ++h) {
        for (size_t w = 0; w < 4; ++w) {
            if (h == 0 || h == 3 || w == 0 || w == 3) {
                assert(is_near(y_pad(0, h, w), 0.0f));
            }
        }
    }
}

void test_conv2d_multichannel_multifilter() {
    Tensor3D x(2, 3, 3);
    for (size_t h = 0; h < 3; ++h) {
        for (size_t w = 0; w < 3; ++w) {
            x(0, h, w) = 1.0f;
            x(1, h, w) = 2.0f;
        }
    }

    Tensor3D k0(2, 2, 2);
    Tensor3D k1(2, 2, 2);
    for (size_t kh = 0; kh < 2; ++kh) {
        for (size_t kw = 0; kw < 2; ++kw) {
            k0(0, kh, kw) = 1.0f;
            k0(1, kh, kw) = 0.5f;
            k1(0, kh, kw) = -1.0f;
            k1(1, kh, kw) = 1.0f;
        }
    }

    Tensor3D y = conv2d(x, {k0, k1}, {0.5f, -1.0f});
    assert(y.channels() == 2 && y.height() == 2 && y.width() == 2);
    for (size_t oh = 0; oh < 2; ++oh) {
        for (size_t ow = 0; ow < 2; ++ow) {
            assert(is_near(y(0, oh, ow), 8.5f));
            assert(is_near(y(1, oh, ow), 3.0f));
        }
    }
}

void test_conv2d_errors() {
    Tensor3D x(2, 3, 3, 1.0f);
    Tensor3D k_valid(2, 2, 2, 1.0f);

    expect_invalid_arg([&]() { (void)conv2d(x, {}, {}); });
    expect_invalid_arg([&]() { (void)conv2d(x, {k_valid}, {}); });
    expect_invalid_arg([&]() { (void)conv2d(x, {Tensor3D(1, 2, 2)}, {0.0f}); });
    expect_invalid_arg([&]() { (void)conv2d(x, {Tensor3D(2, 4, 2)}, {0.0f}); });
    expect_invalid_arg([&]() { (void)conv2d(x, {k_valid, Tensor3D(2, 3, 2)}, {0.0f, 0.0f}); });
}

}  // namespace

int main() {
    test_relu();
    test_max_pool2d();
    test_batch_norm2d();
    test_conv2d_correlation_and_pad_after();
    test_conv2d_multichannel_multifilter();
    test_conv2d_errors();
    std::cout << "All CnnOps tests passed!\n";
    return 0;
}
