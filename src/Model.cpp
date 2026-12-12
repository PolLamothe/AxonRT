#include "Model.hpp"
#include "Ops.hpp"
#include <ostream>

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
    if(layers_.empty()){
        throw std::runtime_error("The layers vector is empty");
    }

    Matrix current_input = input;
    for(const Linear& layer : layers_){
        current_input = layer.forward(current_input);
    }

    return current_input;
}

Linear& Model::operator[](size_t i) {
    return layers_.at(i);
}

const Linear& Model::operator[](size_t i) const {
    return layers_.at(i);
}

size_t Model::num_layers() const {
    return layers_.size();
}

namespace{
    const char* activation_to_string(Activation activation){
        switch (activation) {
            case Activation::None:    return "None";
            case Activation::ReLu:    return "ReLU";
            case Activation::Sigmoid: return "Sigmoid";
            case Activation::Softmax: return "Softmax";
            case Activation::Tanh:    return "Tanh";
        }
        return "Unknown";
    }
}

std::ostream& operator<<(std::ostream& os, const Linear& layer){
    os << "Linear(" << layer.weights.row() << " -> " << layer.weights.col() << ", " << activation_to_string(layer.activation) <<")";
    return os;
}

std::ostream& operator<<(std::ostream& os, const Model& model){
    for(size_t i = 0;i<model.num_layers();i++){
        os << model[i] << "\n";
    }
    return os;
}