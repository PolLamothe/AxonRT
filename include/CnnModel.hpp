#pragma once
#include "Tensor3D.hpp"
#include <vector>
#include <memory>
#include "Model.hpp"
#include <ostream>

class Layer3D {
    public:
        virtual ~Layer3D() = default;
        virtual Tensor3D forward(const Tensor3D& input) const = 0;
        virtual void print(std::ostream& os) const = 0;
};

class Conv2D : public Layer3D{
    private:
        std::vector<Tensor3D> kernels_;
        std::vector<float> bias_;
        size_t stride_;
        size_t padding_;
        size_t pad_after_;
    public:
        Conv2D(std::vector<Tensor3D> kernels, std::vector<float> bias, size_t stride = 1, size_t padding = 0, size_t pad_after = 0):
            kernels_(std::move(kernels)),bias_(std::move(bias)),stride_(stride),padding_(padding),pad_after_(pad_after){};
        Tensor3D forward(const Tensor3D& input) const override;
        void print(std::ostream& os) const override;
};

class ReLU3D : public Layer3D{
    public:
        Tensor3D forward(const Tensor3D& input) const override;
        void print(std::ostream& os) const override;
};

class BatchNorm2D : public Layer3D{
    private:
        std::vector<float> gamma_;
        std::vector<float> beta_;
        std::vector<float> mean_;
        std::vector<float> var_;
        float eps_;
    public:
        BatchNorm2D(
            std::vector<float> gamma,
            std::vector<float> beta,
            std::vector<float> mean,
            std::vector<float> var,
            const float eps) : 
            gamma_(std::move(gamma)),beta_(std::move(beta)),mean_(std::move(mean)),var_(std::move(var)),eps_(eps){};
        Tensor3D forward(const Tensor3D& input) const override;
        void print(std::ostream& os) const override;
};

class MaxPool2D : public Layer3D{
    private:
        size_t pool_size_;
        size_t stride_;
    public:
        explicit MaxPool2D(size_t pool_size,size_t stride = 0) : pool_size_(pool_size),stride_(stride){};
        Tensor3D forward(const Tensor3D& input) const override;
        void print(std::ostream& os) const override;
};

class TimedLayer : public Layer3D{
    private:
        std::unique_ptr<Layer3D> inner_;
    public:
        explicit TimedLayer(std::unique_ptr<Layer3D> inner) : inner_(std::move(inner)){};
        Tensor3D forward(const Tensor3D& input) const override;
        void print(std::ostream& os) const override;
};

class CnnModel{
    private:
        std::vector<std::unique_ptr<Layer3D>> conv_layers_;
        Model classifier_;
    public:
        void add_conv_layer(std::unique_ptr<Layer3D> layer);
        void add_linear_layer(Linear layer);
        Matrix forward(const Tensor3D& input) const;
        CnnModel() = default;
        CnnModel(const CnnModel&) = delete; //copy forbidden
        CnnModel& operator=(const CnnModel&) = delete;//assignment by copy forbidden
        CnnModel(CnnModel&&) noexcept = default;
        CnnModel& operator=(CnnModel&&) noexcept = default;
        Layer3D& operator[](size_t i);
        const Layer3D& operator[](size_t i)const;
        size_t num_conv_layers() const;

        friend std::ostream& operator<<(std::ostream& os, const CnnModel& model);
};

std::ostream& operator<<(std::ostream& os, const Layer3D& layer);