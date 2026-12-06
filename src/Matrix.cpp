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