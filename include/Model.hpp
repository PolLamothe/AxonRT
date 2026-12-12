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
        friend std::ostream& operator<<(std::ostream& os, const Linear& layer);
};

class Model{
    private:
        std::vector<Linear> layers_;
    public:
        void add_layer(Linear layer){
            layers_.push_back(std::move(layer));
        };
        Matrix forward(const Matrix& input) const;
        explicit Model(std::vector<Linear> layers): layers_(std::move(layers)){};
        Model() = default;
        Model(const Model&) = delete;
        Model& operator=(const Model&) = delete;
        
        Model& operator=(Model&&) noexcept = default;
        Model(Model&&) noexcept = default;

        Linear& operator[](size_t i);
        const Linear& operator[](size_t i) const;
        size_t num_layers() const;
};

std::ostream& operator<<(std::ostream& os, const Model& model);