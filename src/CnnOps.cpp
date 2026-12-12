#include "CnnOps.hpp"
#include <algorithm>
#include <stdexcept>
#include <limits>
#include <cmath>
#include "Ops.hpp"

constexpr size_t kThreadThreshold = 65536;

Tensor3D relu(const Tensor3D& tensor){
    Tensor3D result = tensor;

    float* raw_data = result.raw_data();

    for(size_t i = 0;i<result.channels()*result.height()*result.width();i++){
        raw_data[i] = std::max(0.0f,raw_data[i]);
    }

    return result;
}

Tensor3D max_pool2d(const Tensor3D& x, size_t pool_size,size_t stride){
    if(stride == 0){
        stride = pool_size;
    }
    if(pool_size == 0){
        throw std::invalid_argument("The pool size must be greater than 0");
    }
    if(pool_size > x.height()){
        throw std::invalid_argument("The pool size must be less than or equal to the height");
    }
    if(pool_size > x.width()){
        throw std::invalid_argument("The pool size must be less than or equal to the width");
    }

    const size_t C = x.channels();
    const size_t H = x.height();
    const size_t W = x.width();
    const size_t out_h = (H - pool_size)/stride + 1;
    const size_t out_w = (W - pool_size)/stride +1;

    const float* x_data = x.raw_data();

    Tensor3D result(C, out_h, out_w);
    float* result_data = result.raw_data();

    for(size_t c = 0; c < C; c++){
        const float* x_channel = x_data + c * H * W;
        float* res_channel = result_data + c * out_h * out_w;
        for(size_t oh = 0; oh < out_h; oh++){
            float* res_row = res_channel + oh * out_w;
            for(size_t ow = 0; ow < out_w; ow++){
                float max_val = -std::numeric_limits<float>::infinity();
                for(size_t ph = 0; ph < pool_size; ph++){
                    const float* x_row = x_channel + (oh * stride + ph) * W;
                    for(size_t pw = 0; pw < pool_size; pw++){
                        max_val = std::max(max_val, x_row[ow * stride + pw]);
                    }
                }
                res_row[ow] = max_val;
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

namespace {
    Matrix im2col(const Tensor3D& src, size_t K_h, size_t K_w, size_t stride){
        const size_t C = src.channels();
        const size_t H = src.height();
        const size_t W = src.width();

        const size_t valid_h = (H - K_h) / stride + 1;
        const size_t valid_w = (W - K_w) / stride + 1;
        const size_t K = C * K_h * K_w;
        const size_t N = valid_h * valid_w;

        Matrix col(K, N);
        float* col_data = col.raw_data();
        const float* src_data = src.raw_data();

        for(size_t c = 0;c<C;c++){
            const float* src_channel = src_data + c * H * W;
            for(size_t kh = 0;kh<K_h;kh++){
                for(size_t kw = 0;kw<K_w;kw++){
                    const size_t row = (c * K_h + kh) * K_w + kw;
                    float* col_row = &col_data[row * N];

                    for(size_t oh = 0;oh<valid_h;oh++){
                        const float* src_row = &src_channel[(oh*stride + kh) * W];
                        for(size_t ow = 0;ow<valid_w;ow++){
                            col_row[oh * valid_w + ow] = src_row[ow * stride + kw];
                        }
                    }
                }
            }
        }
        return col;
    }
}

Tensor3D conv2d(
    const Tensor3D& x,
    const std::vector<Tensor3D>& kernels,
    const std::vector<float>& bias,
    size_t stride,
    size_t padding,
    size_t pad_after){
    if(stride == 0){
        throw std::invalid_argument("The stride must be greater than 0");
    }
    if(kernels.empty()){
        throw std::invalid_argument("The kernels vector can't be empty");
    }
    if(bias.size() != kernels.size()){
        throw std::invalid_argument("There must be as many bias values as kernels");
    }

    const size_t C = x.channels();
    const size_t H = x.height();
    const size_t W = x.width();
    const size_t K_h = kernels[0].height();
    const size_t K_w = kernels[0].width();

    if(K_h == 0 || K_w == 0){
        throw std::invalid_argument("The kernel dimensions must be greater than 0");
    }
    if(K_h > H + 2 * padding){
        throw std::invalid_argument("The kernel height must be less than or equal to the padded input height");
    }
    if(K_w > W + 2 * padding){
        throw std::invalid_argument("The kernel width must be less than or equal to the padded input width");
    }
    for(const Tensor3D& kernel : kernels){
        if(kernel.channels() != C){
            throw std::invalid_argument("All the kernels must have as many channels as the input tensor");
        }
        if(kernel.height() != K_h || kernel.width() != K_w){
            throw std::invalid_argument("All the kernels must have the same spatial dimensions");
        }
    }

    Tensor3D padded(0, 0, 0);
    const Tensor3D* src = &x;
    if(padding > 0){
        const size_t pad_h = H + 2 * padding;
        const size_t pad_w = W + 2 * padding;
        padded = Tensor3D(C, pad_h, pad_w);
        const float* x_raw = x.raw_data();
        float* pad_raw = padded.raw_data();
        for(size_t c = 0; c < C; c++){
            const float* x_ch = x_raw + c * H * W;
            float* pad_ch = pad_raw + c * pad_h * pad_w;
            for(size_t h = 0; h < H; h++){
                std::copy(x_ch + h * W, x_ch + (h + 1) * W, pad_ch + (h + padding) * pad_w + padding);
            }
        }
        src = &padded;
    }

    const size_t F = kernels.size();
    const size_t K = K_w * K_h * C;
    const size_t src_h = src->height();
    const size_t src_w = src->width();
    const size_t valid_h = (src_h - K_h) / stride + 1;
    const size_t valid_w = (src_w - K_w) / stride + 1;
    const size_t N = valid_h * valid_w;

    Matrix W_k(F, K);
    float* W_k_data = W_k.raw_data();

    for(size_t f = 0;f<F;f++){
        std::copy(kernels[f].raw_data(),kernels[f].raw_data()+K,&W_k_data[f*K]);
    }

    Matrix col = im2col(*src, K_h, K_w, stride);

    Matrix out = (F * K * N >= kThreadThreshold) ? matmul_thread(W_k, col) : matmul(W_k, col);//threading not necessary if small matrix

    const float* out_data = out.raw_data();

    Tensor3D result(F, valid_h + 2 * pad_after, valid_w + 2 * pad_after);

    const size_t out_h = result.height();
    const size_t out_w = result.width();

    float* result_data = result.raw_data();

    for(size_t f = 0;f<F;f++){
        const float* out_row = &out_data[f*N];
        float* res_ch = &result_data[f*out_h*out_w];
        const float b = bias[f];
        if(pad_after == 0){
            for (size_t i = 0; i < N; ++i){
                res_ch[i] = out_row[i] + b;
            }
        }else if(pad_after > 0){
            for(size_t oh = 0;oh<valid_h;oh++){
                for(size_t ow = 0;ow<valid_w;ow++){
                    res_ch[(oh + pad_after) * out_w + (ow + pad_after)] = out_row[oh * valid_w + ow] + b;
                }
            }
        }
    }

    return result;
}