#pragma once
#include "Matrix.hpp"
#include <vector>
#include <stdexcept>
#include <utility>

enum class Activation{
    None,
    ReLu,
    Tanh,
    Sigmoid,
    Softmax
};

class Linear{
    private:
        Matrix weights;
        Matrix bias;
        Activation activation;
    public:
        Linear(Matrix weights, Matrix bias, Activation activation = Activation::None)
        : weights(std::move(weights)), bias(std::move(bias)), activation(activation) {
            if (this->bias.row() != 1) {
                throw std::invalid_argument("The bias matrix must have only 1 row");
            }
            if (this->bias.col() != this->weights.col()) {
                throw std::invalid_argument("The bias matrix must have as many columns as the weights matrix");
            }
        }

        Matrix forward(const Matrix& input) const;
};

class Model{
    private:
        std::vector<Linear> layers;
    public:
        void add_layer(Linear layer){
            layers.push_back(std::move(layer));
        };
        Matrix forward(const Matrix& input) const;
};