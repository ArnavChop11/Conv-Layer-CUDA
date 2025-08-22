#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"
#include "matmul.h"

#define BLOCK_SIZE 256
#define TILE_WIDTH 16

__global__ void unroll(const float *input, float *output, const int Batch, const int Channel, const int Height, const int Width, const int K) {
     
    /*
    Modify this function to implement the input matrix unrolling kernel.

    Function paramter definitions:
    input - input
    output - output
    Batch - batch_size (number of images in x)
    Channel - number of input feature maps
    Height - input height dimension
    Width - input width dimension
    K - kernel height and width (K x K)
    */

    const int H_out = Height - K + 1;
    const int W_out = Width  - K + 1;

    // We have some nice #defs for you below to simplify indexing. Feel free to use them, or create your own.
    // An example use of these macros:
    // float a = in_4d(0,0,0,0)

    size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x; // (b , out_h , out_w)
    int    row =  blockIdx.y * blockDim.y + threadIdx.y;        // (c , p , q)

    size_t W_unroll = (size_t)Batch * H_out * W_out;            // may exceed INT_MAX
    int    H_unroll = Channel * K * K;

    if (row >= H_unroll || col >= W_unroll) return;

    int c  = row / (K*K);
    int pq = row % (K*K);
    int p  = pq / K;
    int q  = pq % K;

    int b     = col / (H_out * W_out);
    int hw    = col % (H_out * W_out);
    int out_h = hw / W_out;
    int out_w = hw % W_out;

    #define in_4d(n, c, h, w) input[((n) * Channel + (c)) * Height * Width + (h) * Width + (w)]

    output[(size_t)row * W_unroll + col] = in_4d(b, c, out_h + p, out_w + q);

    #undef in_4d

}

__global__ void permutation(const float *input, float *output, int Map_out, int Batch, int image_size) {

    int b = blockIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < image_size) {
        for (int m = 0; m < Map_out; m++) {
            output[b * Map_out * image_size + m * image_size + x] = input[m * Batch * image_size + b * image_size + x];
        }
    }
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask,float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr,const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    int input  = Batch * Channel * Height * Width * sizeof(float);
    int output = Batch * Map_out * (Height - K + 1) * (Width - K + 1) * sizeof(float);
    int mask   = Map_out * Channel * K * K * sizeof(float);

    cudaMalloc(device_input_ptr,  input);
    cudaMalloc(device_output_ptr, output);
    cudaMalloc(device_mask_ptr,   mask);

    cudaMemcpy(*device_input_ptr, host_input, input, cudaMemcpyHostToDevice);
    cudaMemcpy(*device_mask_ptr,  host_mask,  mask, cudaMemcpyHostToDevice);
    cudaMemset(*device_output_ptr, 0, output);
}

__host__ void GPUInterface::conv_forward_gpu(float *device_output, const float *device_input, const float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    const int H_out = Height - K + 1;
    const int W_out = Width  - K + 1;
    const int Height_unrolled = Channel * K * K;
    const int Width_unrolled = Batch * H_out * W_out;

    float *unrolled_matrix;
    float *matmul_output;
    cudaMalloc((void**)&unrolled_matrix, (size_t) Height_unrolled * Width_unrolled * sizeof(float));
    cudaMalloc((void**)&matmul_output, Batch * Map_out * H_out * W_out * sizeof(float));

    dim3 blockDim(TILE_WIDTH, TILE_WIDTH);
    dim3 gridDim((unsigned int)((Width_unrolled  + TILE_WIDTH - 1) / TILE_WIDTH),(unsigned int)((Height_unrolled + TILE_WIDTH - 1) / TILE_WIDTH));

    unroll<<<gridDim, blockDim>>>(device_input, unrolled_matrix, Batch, Channel, Height, Width, K);

    dim3 matmul_grid_dim((unsigned int)((Width_unrolled - 1) / MATMUL_TILE_WIDTH + 1), (unsigned int)((Map_out - 1) / MATMUL_TILE_WIDTH + 1), 1);
    dim3 matmul_block_dim(MATMUL_TILE_WIDTH, MATMUL_TILE_WIDTH, 1);
    matrixMultiplyShared<<<matmul_grid_dim, matmul_block_dim>>>(device_mask, unrolled_matrix, matmul_output,Map_out, Height_unrolled,Height_unrolled, Width_unrolled,Map_out, Width_unrolled);

    const int out_image_size = H_out * W_out;
    dim3 permute_kernel_grid_dim((unsigned int)((out_image_size - 1) / BLOCK_SIZE + 1), Batch, 1);

    permutation<<<permute_kernel_grid_dim, BLOCK_SIZE>>>(matmul_output, device_output, Map_out, Batch, out_image_size);

    cudaFree(matmul_output);
    cudaFree(unrolled_matrix);
}

__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    int output = Batch * Map_out * (Height - K + 1) * (Width - K + 1) * sizeof(float);
    cudaMemcpy(host_output, device_output, output, cudaMemcpyDeviceToHost);

    cudaFree(device_input);
    cudaFree(device_output);
    cudaFree(device_mask);
}

__host__ void GPUInterface::get_device_properties()
{
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);

    for(int dev = 0; dev < deviceCount; dev++)
    {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, dev);

        std::cout<<"Device "<<dev<<" name: "<<deviceProp.name<<std::endl;
        std::cout<<"Computational capabilities: "<<deviceProp.major<<"."<<deviceProp.minor<<std::endl;
        std::cout<<"Max Global memory size: "<<deviceProp.totalGlobalMem<<std::endl;
        std::cout<<"Max Constant memory size: "<<deviceProp.totalConstMem<<std::endl;
        std::cout<<"Max Shared memory size per block: "<<deviceProp.sharedMemPerBlock<<std::endl;
        std::cout<<"Max threads per block: "<<deviceProp.maxThreadsPerBlock<<std::endl;
        std::cout<<"Max block dimensions: "<<deviceProp.maxThreadsDim[0]<<" x, "<<deviceProp.maxThreadsDim[1]<<" y, "<<deviceProp.maxThreadsDim[2]<<" z"<<std::endl;
        std::cout<<"Max grid dimensions: "<<deviceProp.maxGridSize[0]<<" x, "<<deviceProp.maxGridSize[1]<<" y, "<<deviceProp.maxGridSize[2]<<" z"<<std::endl;
        std::cout<<"Warp Size: "<<deviceProp.warpSize<<std::endl;
    }
}