#include "Model.hpp"
#include "Ops.hpp"

Matrix Linear::forward(const Matrix& input) const{
    Matrix result = add_bias(matmul(input,weights),bias);
    switch (activation)
    {
    case Activation::ReLu:
        return relu(result);
    case Activation::Sigmoid:
        return sigmoid(result);
    case Activation::Softmax:
        return softmax(result);
    case Activation::Tanh:
        return tanh_op(result);
    case Activation::None:
        return result;
    default:
        throw std::runtime_error("Activation function not supported");
    }
};

Matrix Model::forward(const Matrix& input) const{
    if(layers.empty()){
        throw std::runtime_error("The layers vector is empty");
    }

    Matrix current_input = input;
    for(const Linear& layer : layers){
        current_input = layer.forward(current_input);
    }

    return current_input;
}