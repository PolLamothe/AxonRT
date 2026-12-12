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

void test_matrix_initializer_list() {
    Matrix m = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}};
    assert(m.row() == 2);
    assert(m.col() == 3);
    assert(is_near(m(0, 0), 1.0f));
    assert(is_near(m(0, 2), 3.0f));
    assert(is_near(m(1, 0), 4.0f));
    assert(is_near(m(1, 2), 6.0f));

    Matrix empty = {};
    assert(empty.row() == 0);
    assert(empty.col() == 0);

    bool threw_ragged = false;
    try {
        Matrix bad = {{1.0f, 2.0f}, {3.0f}};
        (void)bad;
    } catch (const std::invalid_argument&) {
        threw_ragged = true;
    }
    assert(threw_ragged);
}

void test_matrix_operators() {
    Matrix a = {{1.0f, 2.0f}, {3.0f, 4.0f}};
    Matrix b = {{5.0f, 6.0f}, {7.0f, 8.0f}};

    // Equality & inequality (C++20 synthesized !=)
    assert(a == Matrix({{1.0f, 2.0f}, {3.0f, 4.0f}}));
    assert(a != b);
    assert(a != Matrix(2, 3, 0.0f));

    // Binary +, -, * (both sides)
    assert((a + b) == Matrix({{6.0f, 8.0f}, {10.0f, 12.0f}}));
    assert((b - a) == Matrix({{4.0f, 4.0f}, {4.0f, 4.0f}}));
    assert((a * 2.0f) == Matrix({{2.0f, 4.0f}, {6.0f, 8.0f}}));
    assert((2.0f * a) == Matrix({{2.0f, 4.0f}, {6.0f, 8.0f}}));

    // Originals untouched
    assert(a == Matrix({{1.0f, 2.0f}, {3.0f, 4.0f}}));

    // Compound +=, -=, *=
    Matrix c = a;
    c += b;
    assert(c == Matrix({{6.0f, 8.0f}, {10.0f, 12.0f}}));
    c -= b;
    assert(c == a);
    c *= 3.0f;
    assert(c == Matrix({{3.0f, 6.0f}, {9.0f, 12.0f}}));

    // Shape mismatch throws
    Matrix wrong_shape(1, 2, 1.0f);
    bool threw_add = false;
    try {
        (void)(a + wrong_shape);
    } catch (const std::invalid_argument&) {
        threw_add = true;
    }
    assert(threw_add);

    bool threw_sub = false;
    try {
        (void)(a - wrong_shape);
    } catch (const std::invalid_argument&) {
        threw_sub = true;
    }
    assert(threw_sub);
}

}  // namespace

int main() {
    test_matrix_basics();
    test_matrix_bounds();
    test_matrix_stream_output();
    test_matrix_initializer_list();
    test_matrix_operators();
    std::cout << "All Matrix tests passed!\n";
    return 0;
}
