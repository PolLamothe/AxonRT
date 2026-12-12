#include "Tensor3D.hpp"
#include <stdexcept>
#include <algorithm>

float Tensor3D::operator()(size_t c,size_t h,size_t w) const{
    if(c >= this->channels()){
        throw std::invalid_argument("channel invalid");
    }
    if(h >= this->height()){
        throw std::invalid_argument("height invalid");
    }
    if(w >= this->width()){
        throw std::invalid_argument("width invalid");
    }
    return this->data[c*height()*width() + h*width() + w];
}

float& Tensor3D::operator()(size_t c,size_t h,size_t w){
    if(c >= this->channels()){
        throw std::invalid_argument("channel invalid");
    }
    if(h >= this->height()){
        throw std::invalid_argument("height invalid");
    }
    if(w >= this->width()){
        throw std::invalid_argument("width invalid");
    }
    return this->data[c*height()*width() + h*width() + w];
}

Matrix Tensor3D::flatten()const{
    Matrix result = Matrix(1,channels()*height()*width());

    std::copy(data.begin(), data.end(), result.raw_data());

    return result;
}

std::ostream& operator<<(std::ostream& os, const Tensor3D& tensor) {
    os << "Tensor3D(" << tensor.channels() << "x" << tensor.height() << "x" << tensor.width() << ")";
    return os;
}