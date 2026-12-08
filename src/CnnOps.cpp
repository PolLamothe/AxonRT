#include "CnnOps.hpp"
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <cmath>

Tensor3D relu(const Tensor3D& tensor){
    Tensor3D result = tensor;

    float* raw_data = result.raw_data();

    for(size_t i = 0;i<result.channels()*result.height()*result.width();i++){
        raw_data[i] = std::max(0.0f,raw_data[i]);
    }

    return result;
}

Tensor3D max_pool2d(const Tensor3D& x, size_t pool_size){
    if(pool_size == 0){
        throw std::invalid_argument("The pool size must be greater than 0");
    }
    if(x.height()%pool_size != 0){
        throw std::invalid_argument("The pool size must divide the height");
    }
    if(x.width()%pool_size != 0){
        throw std::invalid_argument("The pool size must divide the width");
    }

    const size_t C = x.channels();
    const size_t H = x.height();
    const size_t W = x.width();
    const size_t out_h = H / pool_size;
    const size_t out_w = W / pool_size;

    const float* x_data = x.raw_data();

    Tensor3D result(C, out_h, out_w, -std::numeric_limits<float>::infinity());
    float* result_data = result.raw_data();

    for(size_t c = 0; c < C; c++){
        for(size_t h = 0; h < H; h++){
            const size_t corresponding_row = h / pool_size;
            const float* x_row = x_data + c * H * W + h * W;
            float* res_row = result_data + c * out_h * out_w + corresponding_row * out_w;
            for(size_t w = 0; w < W; w++){
                const size_t corresponding_col = w / pool_size;
                res_row[corresponding_col] = std::max(x_row[w], res_row[corresponding_col]);
            }
        }
    }

    return result;
}

Tensor3D batch_norm2d(
    const Tensor3D& x,
    const std::vector<float>& gamma,
    const std::vector<float>& beta,
    const std::vector<float>& mean,
    const std::vector<float>& var,
    float eps){
    if(gamma.size() != x.channels()){
        throw std::invalid_argument("The gamma vector size must be equal to the number of channel of x");
    }
    if(beta.size() != x.channels()){
        throw std::invalid_argument("The beta vector size must be equal to the number of channel of x");
    }
    if(mean.size() != x.channels()){
        throw std::invalid_argument("The mean vector size must be equal to the number of channel of x");
    }
    if(var.size() != x.channels()){
        throw std::invalid_argument("The var vector size must be equal to the number of channel of x");
    }
    
    Tensor3D result = x;

    float* result_data = result.raw_data();

    for(size_t c = 0;c<result.channels();c++){
        float* current_channel = &result_data[c*result.height()*result.width()];
        const float scale = gamma[c] / std::sqrt(var[c] + eps);
        for(size_t h = 0;h<result.height();h++){
            float* current_row = &current_channel[h*result.width()];
            for(size_t w = 0;w<result.width();w++){
                current_row[w] =  scale * (current_row[w] - mean[c]) + beta[c];
            }
        }
    }

    return result;
}

Tensor3D conv2d(
    const Tensor3D& x,
    const std::vector<Tensor3D>& kernels,
    const std::vector<float>& bias,
    size_t pad_after){
    if(kernels.empty()){
        throw std::invalid_argument("The kernels vector can't be empty");
    }
    if(bias.size() != kernels.size()){
        throw std::invalid_argument("There must be has much bias tensor as kernels tensor");
    }

    size_t K_h = kernels[0].height();
    size_t K_w = kernels[0].width();

    if(K_h == 0){
        throw std::invalid_argument("The kernels hight must be greater than 0");
    }
    if(K_w == 0){
        throw std::invalid_argument("The kernels width must be graeter than 0");
    }
    if(K_h > x.height()){
        throw std::invalid_argument("The kernels height must be inferior or equal to the input tensor height");
    }
    if(K_w > x.width()){
        throw std::invalid_argument("The kernels width must be inferior or equal to the input tensor height");
    }
    for(const Tensor3D& kernel : kernels){
        if(kernel.channels() != x.channels()){
            throw std::invalid_argument("All the kernels must have as much channels as the input tensor");
        }
        if(kernel.height() != K_h){
            throw std::invalid_argument("All the kernels must have the same height");
        }
        if(kernel.width() != K_w){
            throw std::invalid_argument("All the kernels must have the same width");
        }
    }
    const size_t F = kernels.size();

    const size_t valid_h = x.height() - K_h + 1;
    const size_t valid_w = x.width() - K_w + 1;

    Tensor3D result(F, valid_h + 2 * pad_after, valid_w + 2 * pad_after);

    const float* x_data = x.raw_data();

    float* result_data = result.raw_data();

    for(size_t f = 0; f < F; f++){//for each output channels
        const Tensor3D& current_kernel = kernels[f];
        const float* current_kernel_data = current_kernel.raw_data();
        float* result_channel = &result_data[f*result.width()*result.height()];
        for(size_t oh = 0; oh < valid_h; oh++){
            for(size_t ow = 0; ow < valid_w; ow++){
                
                float sum = bias[f];
                for(size_t c = 0; c < x.channels(); c++){
                    const float* current_channel = &x_data[c * x.width() * x.height()];
                    const float* k_channel = current_kernel_data + c * K_h * K_w;
                    for(size_t kh = 0; kh < K_h; kh++){
                        const float* current_row = &current_channel[(oh + kh) * x.width()];
                        const float* k_row = k_channel + kh * K_w;
                        for(size_t kw = 0; kw < K_w; kw++){
                            sum += current_row[ow + kw] * k_row[kw];
                        }
                    }
                }
                result_channel[(oh+pad_after)*result.width()+ow+pad_after] = sum;
            
            }
        }
    }

    return result;
}