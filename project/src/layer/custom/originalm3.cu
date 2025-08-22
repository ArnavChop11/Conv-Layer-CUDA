#include <cmath>
#include <iostream>
#include "gpu-new-forward.h"
#include "matmul.h"
#define TILE_WIDTH 16

/* ────────────────────────────────────────────────────────────── */
/*  add __restrict__ ⇒ tells NVCC the three pointers never alias */
/* ────────────────────────────────────────────────────────────── */
__global__ void matmul_conv_fused(const float *__restrict__ mask,
    const float *__restrict__ input,
    float       *__restrict__ output,
    int Batch,   int Map_out,
    int Channel, int Height,
    int Width,   int K)
{
/* ----------- hoist loop‑invariants into registers ------------- */
const int H_out = Height - K + 1;
const int W_out = Width  - K + 1;
const int CK2   = Channel * K * K;          // Channel·K² once, reuse
const int HxW   = H_out * W_out;            // also reused a lot

/* ----------- cache thread indices locally --------------------- */
const int tx = threadIdx.x;
const int ty = threadIdx.y;

__shared__ float tileA[TILE_WIDTH][TILE_WIDTH];
__shared__ float tileB[TILE_WIDTH][TILE_WIDTH];

int Row = blockIdx.y * TILE_WIDTH + ty;
int Col = blockIdx.x * TILE_WIDTH + tx;

/* final write‑back indices (used inside & after the loop) */
int b      = Col / HxW;
int hw     = Col - b * HxW;                 // faster than %
int out_h  = hw / W_out;
int out_w  = hw - out_h * W_out;

float val = 0.0f;
int numTiles = (CK2 + TILE_WIDTH - 1) / TILE_WIDTH;

/* ================================================================= */
for (int t = 0; t < numTiles; ++t) {

/* ------------------ load weights tile (mask) ------------------ */
int A_Col = t * TILE_WIDTH + tx;
if (Row < Map_out && A_Col < CK2)
tileA[ty][tx] = __ldg(&mask[Row * CK2 + A_Col]);   // read‑only cache
else
tileA[ty][tx] = 0.0f;

/* ------------------ load input tile (im2col patch) ------------ */
int B_Row = t * TILE_WIDTH + ty;
if (Col < Batch * HxW && B_Row < CK2) {

/* unpack B_Row into c_in, p, q without recomputing K*K       */
const int K2 = K * K;
int c_in = B_Row / K2;
int pq   = B_Row - c_in * K2;      // B_Row % K²
int p    = pq / K;
int q    = pq - p * K;             // pq % K

tileB[ty][tx] = __ldg(&input[
((b * Channel + c_in) * Height + (out_h + p)) * Width + (out_w + q)
]);
} else {
tileB[ty][tx] = 0.0f;
}

__syncthreads();

/* ------------------ accumulate partial dot‑product ------------ */
if (Row < Map_out && Col < Batch * HxW) {
#pragma unroll
for (int i = 0; i < TILE_WIDTH; ++i)
val += tileA[ty][i] * tileB[i][tx];
}
__syncthreads();
}
/* ================================================================= */

if (Row < Map_out && Col < Batch * HxW) {
output[((b * Map_out + Row) * H_out + out_h) * W_out + out_w] = val;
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