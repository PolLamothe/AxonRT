#include "Matrix.hpp"
#include "Tensor3D.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

bool is_near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

void test_tensor3d_indexing_and_flatten() {
    Tensor3D t(2, 3, 4, 0.0f);
    assert(t.channels() == 2 && t.height() == 3 && t.width() == 4);

    // Fill with unique values 0..23 in CHW order
    float val = 0.0f;
    for (size_t c = 0; c < t.channels(); ++c) {
        for (size_t h = 0; h < t.height(); ++h) {
            for (size_t w = 0; w < t.width(); ++w) {
                t(c, h, w) = val++;
            }
        }
    }

    assert(is_near(t(0, 0, 0), 0.0f));
    assert(is_near(t(0, 2, 3), 11.0f));
    assert(is_near(t(1, 0, 0), 12.0f));
    assert(is_near(t(1, 2, 3), 23.0f));

    // Check flatten preserves exact CHW order
    Matrix flat = t.flatten();
    assert(flat.row() == 1 && flat.col() == 24);
    for (size_t i = 0; i < 24; ++i) {
        assert(is_near(flat(0, i), static_cast<float>(i)));
    }
}

void test_tensor3d_bounds() {
    Tensor3D t(2, 3, 4, 1.0f);

    auto check_oob = [&](size_t c, size_t h, size_t w) {
        bool threw = false;
        try {
            (void)t(c, h, w);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        assert(threw);
    };
    check_oob(2, 0, 0);
    check_oob(0, 3, 0);
    check_oob(0, 0, 4);
}

}  // namespace

int main() {
    test_tensor3d_indexing_and_flatten();
    test_tensor3d_bounds();
    std::cout << "All Tensor3D tests passed!\n";
    return 0;
}
