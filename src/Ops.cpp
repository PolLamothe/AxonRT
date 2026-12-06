#include "Ops.hpp"
#include <stdexcept>
#include <algorithm>
#include <cmath>

Matrix matmul(const Matrix& a,const Matrix& b){
    if(a.col() != b.row()){
        throw std::invalid_argument("The number of columns of the matrix A must be equal to the number of row of the matrix B");
    }

    Matrix result = Matrix(a.row(),b.col());

    for(size_t i = 0;i<a.row();i++){
        for(size_t j = 0;j<a.col();j++){
            const float a_i_j = a(i,j);
            for(size_t k=0;k<b.col();k++){
                result(i,k) += a_i_j * b(j,k);
            }
        }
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
