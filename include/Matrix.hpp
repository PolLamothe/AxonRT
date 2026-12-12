#pragma once
#include <vector>
#include <cstddef>
#include <ostream>
#include <istream>
#include <initializer_list>

class Matrix{
    private:
        size_t rows;
        size_t cols;
        std::vector<float> data;
    public:
        Matrix(size_t rows, size_t cols, float init_val = 0.0f) : 
        rows(rows), cols(cols), data(rows*cols,init_val){};
        Matrix(std::initializer_list<std::initializer_list<float>> init);

        size_t row() const{return this->rows;};
        size_t col() const{return this->cols;};

        float operator()(size_t row,size_t col) const;
        float& operator()(size_t row,size_t col);

        float* raw_data() {return data.data();};
        const float* raw_data() const {return data.data();};

        Matrix& operator+=(const Matrix& other);
        Matrix& operator-=(const Matrix& other);
        Matrix& operator*=(float scalar);

        bool operator==(const Matrix& other) const;
};

std::ostream& operator<<(std::ostream& os,const Matrix& matrix);

Matrix load_matrix(std::istream& in);

Matrix operator+(Matrix lhs, const Matrix& rhs);
Matrix operator-(Matrix lhs, const Matrix& rhs);
Matrix operator*(Matrix rhs, float scalar);
Matrix operator*(float scalar, Matrix rhs);