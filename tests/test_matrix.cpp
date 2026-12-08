#include "Matrix.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {

bool is_near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) < eps;
}

void test_matrix_basics() {
    Matrix m(2, 3, 1.5f);
    assert(m.row() == 2);
    assert(m.col() == 3);
    assert(is_near(m(0, 0), 1.5f));
    assert(is_near(m(1, 2), 1.5f));

    m(1, 2) = 4.0f;
    assert(is_near(m(1, 2), 4.0f));
}

void test_matrix_bounds() {
    Matrix m(2, 3, 0.0f);

    bool threw_row = false;
    try {
        (void)m(2, 0);
    } catch (const std::invalid_argument&) {
        threw_row = true;
    }
    assert(threw_row);

    bool threw_col = false;
    try {
        (void)m(0, 3);
    } catch (const std::invalid_argument&) {
        threw_col = true;
    }
    assert(threw_col);
}

void test_matrix_stream_output() {
    Matrix m(2, 2, 1.0f);
    std::ostringstream oss;
    oss << m;
    assert(oss.str() == "[1, 1]\n[1, 1]\n");
}

}  // namespace

int main() {
    test_matrix_basics();
    test_matrix_bounds();
    test_matrix_stream_output();
    std::cout << "All Matrix tests passed!\n";
    return 0;
}
