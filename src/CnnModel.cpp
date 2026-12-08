#include "CnnModel.hpp"
#include "CnnOps.hpp"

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