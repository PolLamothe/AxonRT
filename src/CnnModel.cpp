#include "CnnModel.hpp"
#include "CnnOps.hpp"
#include <chrono>
#include <iostream>

Tensor3D Conv2D::forward(const Tensor3D& input) const{
    return conv2d(input, kernels_, bias_, stride_, padding_, pad_after_);
}

Tensor3D ReLU3D::forward(const Tensor3D& input) const{
    return relu(input);
}

Tensor3D BatchNorm2D::forward(const Tensor3D& input) const{
    return batch_norm2d(input,gamma_,beta_,mean_,var_,eps_);
}

Tensor3D MaxPool2D::forward(const Tensor3D& input) const{
    return max_pool2d(input,pool_size_,stride_);
}

void CnnModel::add_conv_layer(std::unique_ptr<Layer3D> layer){
    conv_layers_.push_back(std::move(layer));
}

void CnnModel::add_linear_layer(Linear layer){
    classifier_.add_layer(std::move(layer));
}

Matrix CnnModel::forward(const Tensor3D& input) const{

    Tensor3D current_3D_result = input;

    for(const std::unique_ptr<Layer3D>& conv_layer : conv_layers_){
        current_3D_result = conv_layer->forward(current_3D_result);
    }

    return classifier_.forward(current_3D_result.flatten());
}

Layer3D& CnnModel::operator[](size_t i){
    return *this->conv_layers_.at(i);
}

const Layer3D& CnnModel::operator[](size_t i)const{
    return *this->conv_layers_.at(i);
}

size_t CnnModel::num_conv_layers() const{
    return this->conv_layers_.size();
}

void Conv2D::print(std::ostream& os) const{
    if(this->kernels_.empty()){
        os << "Conv2D(empty)";
        return;
    }
    os << "Conv2D(in="<< this->kernels_[0].channels() << 
    ", out=" << this->kernels_.size() << 
    ", k=" << this->kernels_[0].height() << "x" << this->kernels_[0].width() <<
    ", stride=" << this->stride_ <<
    ", pad=" << this->padding_ <<")";
}

void ReLU3D::print(std::ostream& os) const{
    os << "ReLU3D()";
}

void BatchNorm2D::print(std::ostream& os) const{
    os << "BatchNorm2D(channels=" << this->beta_.size() << ", eps=" << this->eps_ << ")";
}

void MaxPool2D::print(std::ostream& os) const{
    os << "MaxPool2D(pool="<< this->pool_size_ << ", stride="<< (stride_ == 0 ? pool_size_ : stride_) << ")";
}

std::ostream& operator<<(std::ostream& os, const Layer3D& layer){
    layer.print(os);
    return os;
}

Tensor3D TimedLayer::forward(const Tensor3D& input) const {
    auto t0 = std::chrono::steady_clock::now();
    Tensor3D result = this->inner_->forward(input);
    auto t1 = std::chrono::steady_clock::now();
    std::cout << *inner_ << " : " << std::chrono::duration<double,std::milli>(t1 - t0).count() << " ms\n";
    return result;
}

void TimedLayer::print(std::ostream& os) const{
    os << "Timed(" << *inner_ << ")";
}

std::ostream& operator<<(std::ostream& os, const CnnModel& model) {
    os << "CnnModel(\n";
    for (size_t i = 0; i < model.num_conv_layers(); ++i) {
        os << "  [" << i << "] " << model[i] << '\n';
    }
    for (size_t i = 0; i < model.classifier_.num_layers(); ++i) {
        os << "  [" << (model.num_conv_layers() + i) << "] " << model.classifier_[i] << '\n';
    }
    os << ")";
    return os;
}