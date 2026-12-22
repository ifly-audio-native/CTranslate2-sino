#pragma once

#include <cfloat>
#include <cmath>

namespace ctranslate2::musa::whisper_softmax {

template<bool IsMax>
__device__ __forceinline__ float combine(float a, float b) {
    return IsMax ? fmaxf(a, b) : a + b;
}

template<bool IsMax>
__device__ __forceinline__ float warp_reduce(float value) {
    for (int distance = 16; distance > 0; distance >>= 1) {
        value = combine<IsMax>(value, __shfl_down_sync(0xffffffff, value, distance, 32));
    }
    return value;
}

template<int Threads, bool IsMax>
__device__ __forceinline__ float block_reduce(float value, float* scratch) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float neutral = IsMax ? -INFINITY : 0.0f;
    value = warp_reduce<IsMax>(value);
    if (lane == 0)
        scratch[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < Threads / 32 ? scratch[lane] : neutral;
        value = warp_reduce<IsMax>(value);
        if (lane == 0)
            scratch[0] = value;
    }
    __syncthreads();
    return scratch[0];
}

constexpr unsigned exact_width = 1500;
constexpr unsigned original_threads = 1024;
constexpr unsigned group_width = 32;
constexpr unsigned sum_groups = original_threads / group_width;

template<unsigned Threads, typename RowOffset = int>
__global__ void exact_encoder_softmax(const __half* input, __half* output) {
    constexpr int slots = original_threads / Threads;
    const RowOffset row = static_cast<RowOffset>(blockIdx.x) * exact_width;
    const int lane = threadIdx.x;
    float lower[slots], upper[slots];
    float maximum = -FLT_MAX;
    __shared__ float max_scratch[Threads / 32];
    __shared__ float logical_sums[original_threads + sum_groups];
    __shared__ float group_sums[sum_groups];
    __shared__ float denominator;

    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        const int col = lane + slot * Threads;
        lower[slot] = __half2float(input[row + col]);
        upper[slot] = col + original_threads < exact_width
            ? __half2float(input[row + col + original_threads]) : -INFINITY;
        maximum = fmaxf(maximum, fmaxf(lower[slot], upper[slot]));
    }
    maximum = block_reduce<Threads, true>(maximum, max_scratch);

    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        const int col = lane + slot * Threads;
        lower[slot] = std::exp(lower[slot] - maximum);
        upper[slot] = std::exp(upper[slot] - maximum);
        // Preserve the two inputs per logical lane of the CT2 1024-thread block.
        logical_sums[col + col / group_width] = lower[slot] + upper[slot];
    }
    __syncthreads();
    if (lane < sum_groups) {
        float sum = 0.f;
        const int start = lane * (group_width + 1);
        // Padding removes the stride-32 bank conflicts while keeping FP32 addition order.
        #pragma unroll
        for (int i = 0; i < group_width; ++i)
            sum += logical_sums[start + i];
        group_sums[lane] = sum;
    }
    __syncthreads();
    if (lane == 0) {
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < sum_groups; ++i)
            sum += group_sums[i];
        denominator = sum;
    }
    __syncthreads();
    #pragma unroll
    for (int slot = 0; slot < slots; ++slot) {
        const int col = lane + slot * Threads;
        output[row + col] = __float2half_rn(lower[slot] / denominator);
        if (col + original_threads < exact_width)
            output[row + col + original_threads] = __float2half_rn(upper[slot] / denominator);
    }
}

}  // namespace ctranslate2::musa::whisper_softmax
