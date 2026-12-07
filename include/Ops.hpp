#pragma once
#include "Matrix.hpp"

Matrix matmul(const Matrix& a,const Matrix& b);

Matrix matmul_thread(const Matrix& a,const Matrix& b);

Matrix matmul_tiled_thread(const Matrix& a,const Matrix& b);

Matrix add_bias(const Matrix& x, const Matrix& bias);

Matrix relu(const Matrix& x);

Matrix softmax(const Matrix& x);

Matrix tanh_op(const Matrix& x);

Matrix sigmoid(const Matrix& x);

Matrix tanh_op(const Matrix& x);