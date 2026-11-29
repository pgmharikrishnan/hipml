// SPDX-License-Identifier: Apache-2.0
// Looped-retrofit primitives: rank-16 adapter deltas and the two FP32 gates.
//
// Every matrix here is FP32 and in the checkpoint's own orientation:
//   lora_down:    a  is [rank][n_in]   t[r] = sum_i a[r][i] * x[i]
//   lora_up_add:  b  is [n_out][rank]  y[o] += sum_r b[o][r] * t[r]
// The launcher uploads the folded tensors already transposed, so neither kernel
// indexes a column.
//
// All arithmetic is FP32 in a fixed order, so a repeat run is bit-identical and
// the CPU twins in `hipml_core::ops` can be compared with the default
// reduction tolerance.

#include <hip/hip_runtime.h>
#include <math.h>

#define LORA_BLOCK 256

// t[r] = dot(a_row_r, x). One block; thread 0 writes each rank's dot.
extern "C" __global__ void lora_down_f32(
    const float* __restrict__ x,
    const float* __restrict__ a,
    float* __restrict__ t,
    int n_in,
    int rank)
{
    __shared__ float part[LORA_BLOCK];
    const int tid = threadIdx.x;

    for (int r = 0; r < rank; r++) {
        const float* row = a + (long)r * n_in;
        float acc = 0.0f;
        for (int i = tid; i < n_in; i += LORA_BLOCK) {
            acc += row[i] * x[i];
        }
        part[tid] = acc;
        __syncthreads();
        for (int s = LORA_BLOCK / 2; s > 0; s >>= 1) {
            if (tid < s) {
                part[tid] += part[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            t[r] = part[0];
        }
        __syncthreads();
    }
}

// y[o] += sum_r b[o][r] * t[r].
extern "C" __global__ void lora_up_add_f32(
    const float* __restrict__ t,
    const float* __restrict__ b,
    float* __restrict__ y,
    int n_out,
    int rank)
{
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const float* row = b + (long)o * rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; r++) {
        acc += row[r] * t[r];
    }
    y[o] += acc;
}

// out[0] = sqrt((mean(src^2) + eps) / (mean(ref^2) + eps)).
extern "C" __global__ void rms_ratio_f32(
    const float* __restrict__ src,
    const float* __restrict__ ref,
    float* __restrict__ out,
    int n,
    float eps)
{
    __shared__ float part[LORA_BLOCK];
    const int tid = threadIdx.x;
    float a = 0.0f;
    float b = 0.0f;
    for (int i = tid; i < n; i += LORA_BLOCK) {
        a += src[i] * src[i];
        b += ref[i] * ref[i];
    }
    part[tid] = a;
    __syncthreads();
    for (int s = LORA_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            part[tid] += part[tid + s];
        }
        __syncthreads();
    }
    a = part[0];
    __syncthreads();
    part[tid] = b;
    __syncthreads();
    for (int s = LORA_BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            part[tid] += part[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float inv = 1.0f / (float)n;
        out[0] = sqrtf((a * inv + eps) / (part[0] * inv + eps));
    }
}

// y[i] = x[i] * s[0].
extern "C" __global__ void scale_f32(
    const float* __restrict__ x,
    const float* __restrict__ s,
    float* __restrict__ y,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = x[i] * s[0];
}

// Cross-pass mixer: y = x + dk * x + g * delta.
extern "C" __global__ void mixer_out_f32(
    const float* __restrict__ x,
    const float* __restrict__ dk,
    const float* __restrict__ g,
    const float* __restrict__ delta,
    float* __restrict__ y,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = x[i] + dk[i] * x[i] + g[i] * delta[i];
}

// Workspace entry: y = anchor + gs * (s_hat - anchor) + gm * delta.
extern "C" __global__ void entry_out_f32(
    const float* __restrict__ anchor,
    const float* __restrict__ s_hat,
    const float* __restrict__ gs,
    const float* __restrict__ gm,
    const float* __restrict__ delta,
    float* __restrict__ y,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = anchor[i] + gs[i] * (s_hat[i] - anchor[i]) + gm[i] * delta[i];
}

// LoopCD-Hidden: y = x + w * (x - ref), with w a one-element buffer.
extern "C" __global__ void loopcd_f32(
    const float* __restrict__ x,
    const float* __restrict__ ref,
    const float* __restrict__ w,
    float* __restrict__ y,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = x[i] + w[0] * (x[i] - ref[i]);
}
