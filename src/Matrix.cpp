#include "Matrix.hpp"
#include <stdexcept>
#include <cstdint>

float Matrix::operator()(size_t row,size_t col) const{
    if(col >= this->col()){
        throw std::invalid_argument("Invalid column index");
    }
    if(row >= this->row()){
        throw std::invalid_argument("Invalid row index");
    }

    size_t row_offset = row*this->col();
    return this->data[row_offset+col];
}

float& Matrix::operator()(size_t row,size_t col){
    if(col >= this->col()){
        throw std::invalid_argument("Invalid column index");
    }
    if(row >= this->row()){
        throw std::invalid_argument("Invalid row index");
    }

    size_t row_offset = row*this->col();
    return this->data[row_offset+col];
}

std::ostream& operator<<(std::ostream& os,const Matrix& matrix){
    for(size_t row = 0;row<matrix.row();row++){
        for(size_t col = 0;col<matrix.col();col++){
            if(col == 0){
                os << "[";
            }
            os << matrix(row,col);
            if(col == matrix.col()-1){
                os << "]\n";
            }else{
                os << ", ";
            }
        }
    }
    return os;
}

Matrix load_matrix(std::istream& in){
    if (!in) throw std::runtime_error("Failed to read matrix");

    uint32_t rows = 0,cols = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in.read(reinterpret_cast<char*>(&cols), sizeof(cols));

    Matrix result = Matrix(rows,cols);

    for(size_t i = 0;i<rows;i++){
        for(size_t j = 0;j<cols;j++){
            in.read(reinterpret_cast<char*>(&result(i,j)), sizeof(result(i,j)));
        }
    }

    return result;
}

Matrix& Matrix::operator+=(const Matrix& other){
    if(other.col() != this->col()){
        throw std::invalid_argument("Both matrix must have the same amount of columns");
    }
    if(other.row() != this->row()){
        throw std::invalid_argument("Both matrix must have the same amount of rows");
    }

    const float* other_data = other.raw_data();
    float* this_data = this->raw_data();

    for(size_t i = 0;i<other.col()*other.row();i++){
        this_data[i] += other_data[i];
    }
    return *this;
}

Matrix& Matrix::operator-=(const Matrix& other){
    if(other.col() != this->col()){
        throw std::invalid_argument("Both matrix must have the same amount of columns");
    }
    if(other.row() != this->row()){
        throw std::invalid_argument("Both matrix must have the same amount of rows");
    }

    const float* other_data = other.raw_data();
    float* this_data = this->raw_data();

    for(size_t i = 0;i<other.col()*other.row();i++){
        this_data[i] -= other_data[i];
    }
    return *this;
}

Matrix& Matrix::operator*=(float scalar){
    float* this_data = this->raw_data();

    for(size_t i = 0;i<this->col()*this->row();i++){
        this_data[i] *= scalar;
    }
    return *this;
}

bool Matrix::operator==(const Matrix& other) const{
    return rows == other.rows && cols == other.cols && data == other.data;
}

Matrix operator+(Matrix lhs, const Matrix& rhs){
    lhs += rhs;
    return lhs;
}

Matrix operator-(Matrix lhs, const Matrix& rhs){
    lhs -= rhs;
    return lhs;
}

Matrix operator*(Matrix lhs, float scalar){
    lhs *= scalar;
    return lhs;
}

Matrix operator*(float scalar, Matrix lhs){
    lhs *= scalar;
    return lhs;
}

Matrix::Matrix(std::initializer_list<std::initializer_list<float>> init){
    rows = init.size();
    if(rows == 0){
        cols = 0;
    }else{
        cols = init.begin()->size();
    }
    data.reserve(rows*cols);
    for(const auto& r : init){
        if(r.size() != cols){
            throw std::invalid_argument("All list within the initializer list must have the same amount of elements");
        }
        for(float value : r)data.push_back(value);
    }
}