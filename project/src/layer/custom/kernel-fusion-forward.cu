#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"
#include "matmul.h"
#define TILE_WIDTH 16

__global__ void matmul_conv_fused(const float *mask, const float *input, float *output, int Batch, int Map_out, int Channel, int Height, int Width, int K)
{


int H_out = Height - K + 1;
int W_out = Width  - K + 1;

__shared__ float tileA[TILE_WIDTH][TILE_WIDTH];
__shared__ float tileB[TILE_WIDTH][TILE_WIDTH];

int Row = blockIdx.y * TILE_WIDTH + threadIdx.y; 
int Col = blockIdx.x * TILE_WIDTH + threadIdx.x;

float val = 0.0f;

int numTiles = (Channel*K*K + TILE_WIDTH - 1) / TILE_WIDTH;

for(int t = 0; t < numTiles; t++) {

int A_Col = t * TILE_WIDTH + threadIdx.x;

if(Row < Map_out && A_Col < (Channel*K*K)){

tileA[threadIdx.y][threadIdx.x] = mask[Row * (Channel*K*K) + A_Col];

}

else {

tileA[threadIdx.y][threadIdx.x] = 0.0f;

}

int B_Row = t * TILE_WIDTH + threadIdx.y;

if(Col < (Batch * H_out * W_out) && B_Row < (Channel*K*K)) {

int c_in  = B_Row / (K*K);
int p     = (B_Row % (K*K)) / K;
int q     = (B_Row % (K*K)) % K;
int b      =  Col / (H_out * W_out);
int hw     =  Col % (H_out * W_out);
int out_h  =  hw / W_out;
int out_w  =  hw % W_out;

tileB[threadIdx.y][threadIdx.x] = input[ ((b * Channel + c_in) * Height + (out_h + p)) * Width + (out_w + q) ];
}

else {
tileB[threadIdx.y][threadIdx.x] = 0.0f;
}

__syncthreads();

if(Row < Map_out && Col < (Batch*H_out*W_out)){

    for(int i = 0; i < TILE_WIDTH; i++){
    val += tileA[threadIdx.y][i] * tileB[i][threadIdx.x];
    }
}
__syncthreads();
}

if(Row < Map_out && Col < (Batch*H_out*W_out)){
int b      =  Col / (H_out * W_out);
int hw     =  Col % (H_out * W_out);
int out_h  =  hw / W_out;
int out_w  =  hw % W_out;

output[ ((b * Map_out + Row) * H_out + out_h) * W_out + out_w ] = val;
}

}

__host__ void GPUInterface::conv_forward_gpu_prolog(const float *host_output,const float *host_input, const float *host_mask, float **device_output_ptr, float **device_input_ptr,  float **device_mask_ptr,   const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{


    cudaMalloc(device_input_ptr,  Batch * Channel * Height * Width * sizeof(float));
    cudaMalloc(device_output_ptr, Batch * Map_out * (Height - K + 1) * (Width - K + 1) * sizeof(float));
    cudaMalloc(device_mask_ptr,   Map_out * Channel * K * K * sizeof(float));

    cudaMemcpy(*device_input_ptr,  host_input,  Batch * Channel * Height * Width * sizeof(float),  cudaMemcpyHostToDevice);
    cudaMemcpy(*device_mask_ptr,   host_mask,   Map_out * Channel * K * K * sizeof(float),   cudaMemcpyHostToDevice);
    cudaMemset(*device_output_ptr, 0, Batch * Map_out * (Height - K + 1) * (Width - K + 1) * sizeof(float));

    // Error-checking snippet (optional, but often helpful)
    // cudaError_t error = cudaGetLastError();
    // if(error != cudaSuccess)
    // {
    //     std::cerr << "CUDA error (prolog): " << cudaGetErrorString(error) << std::endl;
    //     exit(-1);
    // }
}

__host__ void GPUInterface::conv_forward_gpu(float *device_output,const float *device_input,const float *device_mask,const int Batch,const int Map_out,const int Channel,const int Height,const int Width,const int K)
{
    int H_out = Height - K + 1;
    int W_out = Width  - K + 1;

    dim3 blockDim(TILE_WIDTH, TILE_WIDTH);
    dim3 gridDim( (Batch * H_out * W_out + TILE_WIDTH - 1) / TILE_WIDTH, (Map_out + TILE_WIDTH - 1) / TILE_WIDTH );

    matmul_conv_fused<<<gridDim, blockDim>>>(device_mask, device_input, device_output, Batch, Map_out, Channel, Height, Width, K);
    // cudaError_t error = cudaGetLastError();
    // if(error != cudaSuccess)
    // {
    //     std::cerr << "CUDA error (kernel launch): " << cudaGetErrorString(error) << std::endl;
    //     exit(-1);
    // }
}

__host__ void GPUInterface::conv_forward_gpu_epilog(float *host_output, float *device_output, float *device_input, float *device_mask,const int Batch, const int Map_out, const int Channel, const int Height, const int Width, const int K)
{
    cudaMemcpy(host_output, device_output, Batch * Map_out * (Height - K + 1) * (Width - K + 1) * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(device_input);
    cudaFree(device_output);
    cudaFree(device_mask);

//     cudaError_t error = cudaGetLastError();
//     if(error != cudaSuccess)
//     {
//         std::cerr << "CUDA error (epilog): " << cudaGetErrorString(error) << std::endl;
//         exit(-1);
//     }
// }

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