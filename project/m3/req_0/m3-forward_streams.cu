#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"
#include "matmul.h"

#define BLOCK_SIZE 256
#define TILE_WIDTH 16
#define STREAMS 3

__global__ void unroll(const float *input, float *output, const int Batch, const int Channel, const int Height, const int Width, const int K)
{
    int H_out = Height - K + 1;
    int W_out = Width  - K + 1;

    size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    int    row =  blockIdx.y * blockDim.y + threadIdx.y;

    size_t W_unroll = (size_t)Batch * H_out * W_out;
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

    #define in_4d(n,c,h,w) input[((size_t)(n) * Channel + (c)) * Height * Width + (h) * Width + (w)]
    output[(size_t)row * W_unroll + col] = in_4d(b, c, out_h + p, out_w + q);
    #undef in_4d
}

__global__ void permutation(const float *input, float *output, int Map_out, int Batch, int image_size)
{
    int b = blockIdx.y;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < image_size) {
        for (int m = 0; m < Map_out; ++m)
            output[b * Map_out * image_size + m * image_size + x] =
                input[m * Batch * image_size + b * image_size + x];
    }
}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output, const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr, float **device_mask_ptr, const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    int nStreams = Batch;
    int streamSize = (Batch + nStreams - 1) / nStreams;

    int H_out = Height - K + 1;
    int W_out = Width  - K + 1;

    cudaMalloc(device_input_ptr,  (size_t)Batch * (size_t)Channel * Height * Width  * sizeof(float));
    cudaMalloc(device_output_ptr, (size_t)Batch * (size_t)Map_out * H_out * W_out * sizeof(float));
    cudaMalloc(device_mask_ptr,   (size_t)Map_out * Channel * K * K * sizeof(float));

    cudaMemcpy(*device_mask_ptr, host_mask, (size_t)Map_out * Channel * K * K * sizeof(float), cudaMemcpyHostToDevice);

    cudaStream_t stream[nStreams];
    for(int i = 0; i < nStreams; ++i) cudaStreamCreate(&stream[i]);

    for(int s = 0; s < nStreams; ++s){
        int b_start = s * streamSize;
        int b_end = b_start + streamSize;
        if (b_end > Batch) b_end = Batch;
        if(b_start >= b_end) break;

        size_t in_off  = (size_t)b_start * (size_t)Channel * Height * Width;
        size_t out_off = (size_t)b_start * (size_t)Map_out * H_out * W_out;

        cudaMemcpyAsync((*device_input_ptr) + in_off, host_input + in_off, (size_t)(b_end - b_start) * (size_t)Channel * Height * Width * sizeof(float), cudaMemcpyHostToDevice, stream[s]);

        int    H_unroll  = Channel * K * K;
        size_t W_unroll  = (size_t)(b_end - b_start) * H_out * W_out;
        float *d_unroll = nullptr;
        float *d_mm     = nullptr;
        cudaMallocAsync(&d_unroll, (size_t)H_unroll * W_unroll * sizeof(float), stream[s]);
        cudaMallocAsync(&d_mm,     (size_t)(b_end - b_start) * Map_out * H_out * W_out * sizeof(float), stream[s]);

        dim3 blk(TILE_WIDTH, TILE_WIDTH);
        dim3 grd((unsigned int)((W_unroll + TILE_WIDTH - 1)/TILE_WIDTH), (unsigned int)((H_unroll + TILE_WIDTH - 1)/TILE_WIDTH));
        unroll<<<grd, blk, 0, stream[s]>>>(*device_input_ptr + in_off, d_unroll, b_end - b_start, Channel, Height, Width, K);

        dim3 mm_grid((unsigned int)((W_unroll - 1)/MATMUL_TILE_WIDTH + 1), (unsigned int)((Map_out - 1)/MATMUL_TILE_WIDTH + 1));
        dim3 mm_blk(MATMUL_TILE_WIDTH, MATMUL_TILE_WIDTH);
        matrixMultiplyShared<<<mm_grid, mm_blk, 0, stream[s]>>>(*device_mask_ptr, d_unroll, d_mm, Map_out, H_unroll, H_unroll, W_unroll, Map_out, W_unroll);

        int img = H_out * W_out;
        dim3 perm_grid((unsigned int)((img + BLOCK_SIZE - 1)/BLOCK_SIZE), b_end - b_start);
        permutation<<<perm_grid, BLOCK_SIZE, 0, stream[s]>>>(d_mm, *device_output_ptr + out_off, Map_out, b_end - b_start, img);

        cudaMemcpyAsync((float*)host_output + out_off, *device_output_ptr + out_off, (size_t)(b_end - b_start) * (size_t)Map_out * H_out * W_out * sizeof(float), cudaMemcpyDeviceToHost, stream[s]);

        cudaFreeAsync(d_mm, stream[s]);
        cudaFreeAsync(d_unroll, stream[s]);
    }

    cudaDeviceSynchronize();
    for(int i = 0; i < nStreams; ++i) cudaStreamDestroy(stream[i]);

    cudaFree(*device_input_ptr);
    cudaFree(*device_output_ptr);
    cudaFree(*device_mask_ptr);

}

__host__ void GPUInterface::conv_forward_gpu(float *, const float *, const float *, const int, const int, const int, const int, const int, const int)
{}

__host__ void GPUInterface::conv_forward_gpu_epilog(float *, float *, float *, float *, const int, const int, const int, const int, const int, const int)
{}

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
