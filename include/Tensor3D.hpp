#pragma once
#include "Matrix.hpp"

#include <vector>
#include <ostream>
#include <algorithm>

class Tensor3D{
    private:
        size_t channels_;
        size_t height_;
        size_t width_;
        std::vector<float> data;
    public:
        Tensor3D(size_t c, size_t h, size_t w, float init_val = 0.0f) : 
        channels_(c), height_(h), width_(w), data(channels_ * height_ * width_, init_val){};

        size_t channels() const {return channels_;};
        size_t height() const {return height_;};
        size_t width() const {return width_;};

        float operator()(size_t c,size_t h,size_t w) const;
        float& operator()(size_t c,size_t h,size_t w);

        const float* raw_data() const{return this->data.data();};
        float* raw_data(){return this->data.data();};

        Matrix flatten()const;

        template <typename Func> 
        void apply(Func f){ 
            for(float& element : data){
                element = f(element);
            }
        }

        template <typename Pred> 
        size_t count_if(Pred p) const{
            return static_cast<size_t>(std::count_if(data.begin(),data.end(),p));
        }
};

std::ostream& operator<<(std::ostream& os, const Tensor3D& tensor);