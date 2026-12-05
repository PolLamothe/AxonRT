#include "Matrix.hpp"
#include <stdexcept>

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