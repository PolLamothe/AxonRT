#include "Ops.hpp"
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <thread>

Matrix matmul(const Matrix& a,const Matrix& b){
    if(a.col() != b.row()){
        throw std::invalid_argument("The number of columns of the matrix A must be equal to the number of row of the matrix B");
    }

    const size_t a_row = a.row(),a_col = a.col(),b_col = b.col();

    Matrix result = Matrix(a.row(),b.col());

    float *result_data = result.raw_data();

    const float *a_data = a.raw_data(),*b_data = b.raw_data();

    for(size_t i = 0;i<a_row;i++){
        const float *a_i_row = a_data + a_col * i;
        for(size_t j = 0;j<a_col;j++){
            const float a_i_j = a_i_row[j];
            const float *b_j_row = b_data + b_col * j; 
            for(size_t k=0;k<b_col;k++){
                result_data[i*b_col+k] += a_i_j * b_j_row[k];
            }
        }
    }

    return result;
}

void matmul_calculate_row(
    const float *a_data,size_t a_row_index,size_t a_col,
    const float *b_data, size_t b_col,
    float *result_data
){
    for(size_t i = 0;i<a_col;i++){
        const float a_val = a_data[a_row_index*a_col + i];
        for(size_t j = 0;j<b_col;j++){
            result_data[a_row_index*b_col + j] += 
            a_val * b_data[i*b_col + j];
        }
    }
}

Matrix matmul_thread(const Matrix& a,const Matrix& b){
    if(a.col() != b.row()){
        throw std::invalid_argument("The number of columns of the matrix A must be equal to the number of row of the matrix B");
    }

    const size_t a_row = a.row(),a_col = a.col(),b_col = b.col();

    Matrix result = Matrix(a.row(),b.col());

    float *result_data = result.raw_data();

    const float *a_data = a.raw_data(),*b_data = b.raw_data();

    const size_t threads_number = std::thread::hardware_concurrency();

    std::vector<std::thread> threads;

    for(size_t i = 0;i<threads_number;i++){
        size_t start = (a_row / threads_number) * i;
        size_t end   = (i == threads_number - 1) ? a_row : (a_row / threads_number) * (i + 1);

        threads.emplace_back([=]() {
            for (size_t r = start; r < end; ++r) {
                matmul_calculate_row(a_data, r, a_col, b_data, b_col, result_data);
            }
        });
    }

    for (auto& th : threads) {
        th.join();
    }

    return result;
}

Matrix add_bias(const Matrix& x, const Matrix& bias){
    if(bias.row() != 1){
        throw std::invalid_argument("The bias matrix must have only 1 row");
    }
    if(bias.col() != x.col()){
        throw std::invalid_argument("The bias matrix must have the same number of columns as the other matrix");
    }

    Matrix result = x; 

    for(size_t i = 0;i<x.row();i++){
        for(size_t j = 0;j<x.col();j++){
            result(i,j) += bias(0,j);
        }
    }

    return result;
}

Matrix relu(const Matrix& x){
    Matrix result = x;

    for(size_t i = 0;i<x.row();i++){
        for(size_t j = 0;j<x.col();j++){
            result(i,j) = std::max(x(i,j),0.0f);
        }
    }

    return result;
}

Matrix softmax(const Matrix& x){
    Matrix result = x;

    for(size_t i = 0;i<x.row();i++){
        float max = 0;
        for(size_t j = 0;j<x.col();j++){
            if(j == 0){
                max = x(i,j);
                continue;
            }
            max = std::max(x(i,j),max);
        }
        
        float sum = 0;

        for(size_t j = 0;j<x.col();j++){
            result(i,j) = std::exp(x(i,j)-max);
            sum += result(i,j);
        }

        for(size_t j = 0;j<x.col();j++){
            result(i,j) /= sum;
        }
    }

    return result;
}

Matrix tanh_op(const Matrix& x){
    Matrix result = x;

    for(size_t i = 0;i<x.row();i++){
        for(size_t j = 0;j<x.col();j++){
            result(i,j) = std::tanh(x(i,j));
        }
    }

    return result;
}

Matrix sigmoid(const Matrix& x){
    Matrix result = x;

    for(size_t i = 0;i<x.row();i++){
        for(size_t j = 0;j<x.col();j++){
            result(i,j) = 1.0f / (1.0f + std::exp(-x(i,j)));
        }
    }

    return result;
}
