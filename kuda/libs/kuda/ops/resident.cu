/* FP32 operators for the resident decoder. SIM and CUDA use the same
 * parameter layouts. No operator allocates or transfers device buffers. */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#if defined(KUDA_SIM) && defined(__ewokos__)
/* EwokOS exports fmaf from openlibm but omits it from its math header. */
float fmaf(float, float, float);
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define RESIDENT_THREADS 128
#define LINEAR_THREADS 256
#define LINEAR_M 16
#define LINEAR_N 64
#define LINEAR_K 32
#define RESIDENT_CONTEXT 2048

__global__ void resident_gather(const float *source, const int *ids, float *out,
                                int rows, int width)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < rows * width)
        out[i] = source[(size_t)ids[i / width] * width + i % width];
}

__global__ void resident_linear(const float *x, const float *w, const float *bias,
                                float *out, int rows, int outputs, int inputs)
{
    int tid = (int)threadIdx.x;
    if (rows <= 4) {
        int warp = tid / 32;
        int lane = tid % 32;
        int i = (int)blockIdx.x * (LINEAR_THREADS / 32) + warp;
        if (i >= rows * outputs)
            return;
        int row = i / outputs, col = i % outputs;
        const float *xr = x + (size_t)row * inputs;
        const float *wr = w + (size_t)col * inputs;
        float acc = 0.0f;
#ifdef KUDA_SIM
        if (lane)
            return;
        for (int k = 0; k < inputs; ++k)
            acc = fmaf(xr[k], wr[k], acc);
#else
        for (int k = lane; k < inputs; k += 32)
            acc = fmaf(xr[k], wr[k], acc);
        for (int delta = 16; delta; delta /= 2)
            acc += __shfl_down_sync(0xffffffffu, acc, delta);
#endif
        if (!lane)
            out[i] = acc + (bias ? bias[col] : 0.0f);
        return;
    }

    int columns = (outputs + LINEAR_N - 1) / LINEAR_N;
    int first_row = (int)blockIdx.x / columns * LINEAR_M;
    int first_col = (int)blockIdx.x % columns * LINEAR_N;
    int tm = tid / LINEAR_N, tn = tid % LINEAR_N;
    int output_col = first_col + tn;
#ifdef KUDA_SIM
    if (output_col >= outputs)
        return;
    for (int m = tm; m < LINEAR_M && first_row + m < rows; m += LINEAR_THREADS / LINEAR_N) {
        int row = first_row + m;
        float acc = 0.0f;
        for (int k = 0; k < inputs; ++k)
            acc = fmaf(x[(size_t)row * inputs + k], w[(size_t)output_col * inputs + k], acc);
        out[(size_t)row * outputs + output_col] = acc + (bias ? bias[output_col] : 0.0f);
    }
#else
    __shared__ float xt[LINEAR_M][LINEAR_K];
    __shared__ float wt[LINEAR_N][LINEAR_K + 1];
    float sums[LINEAR_M / (LINEAR_THREADS / LINEAR_N)] = {0};
    for (int start = 0; start < inputs; start += LINEAR_K) {
        for (int i = tid; i < LINEAR_M * LINEAR_K; i += LINEAR_THREADS) {
            int m = i / LINEAR_K, k = i % LINEAR_K;
            int row = first_row + m;
            xt[m][k] = row < rows && start + k < inputs ? x[(size_t)row * inputs + start + k] : 0.0f;
        }
        for (int i = tid; i < LINEAR_N * LINEAR_K; i += LINEAR_THREADS) {
            int n = i / LINEAR_K, k = i % LINEAR_K;
            int col = first_col + n;
            wt[n][k] = col < outputs && start + k < inputs ? w[(size_t)col * inputs + start + k] : 0.0f;
        }
        __syncthreads();
        for (int k = 0; k < LINEAR_K; ++k) {
            float weight = wt[tn][k];
#pragma unroll
            for (int r = 0; r < LINEAR_M / (LINEAR_THREADS / LINEAR_N); ++r)
                sums[r] = fmaf(xt[tm + r * (LINEAR_THREADS / LINEAR_N)][k], weight, sums[r]);
        }
        __syncthreads();
    }
    if (output_col < outputs) {
        for (int r = 0; r < LINEAR_M / (LINEAR_THREADS / LINEAR_N); ++r) {
            int row = first_row + tm + r * (LINEAR_THREADS / LINEAR_N);
            if (row < rows)
                out[(size_t)row * outputs + output_col] = sums[r] + (bias ? bias[output_col] : 0.0f);
        }
    }
#endif
}

#ifndef KUDA_SIM
static __device__ float resident_reduce(float value, float *scratch, int maximum)
{
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int delta = 16; delta; delta /= 2) {
        float v = __shfl_down_sync(0xffffffffu, value, delta);
        value = maximum ? fmaxf(value, v) : value + v;
    }
    if (!lane)
        scratch[warp] = value;
    __syncthreads();
    if (!warp) {
        value = lane < RESIDENT_THREADS / 32 ? scratch[lane] : (maximum ? -INFINITY : 0.0f);
        for (int delta = 16; delta; delta /= 2) {
            float v = __shfl_down_sync(0xffffffffu, value, delta);
            value = maximum ? fmaxf(value, v) : value + v;
        }
        if (!lane)
            scratch[0] = value;
    }
    __syncthreads();
    value = scratch[0];
    __syncthreads();
    return value;
}
#endif

__global__ void resident_rms(const float *x, const float *weight, float *out,
                             int width, float eps)
{
    int tid = (int)threadIdx.x;
    size_t start = (size_t)blockIdx.x * width;
    float sum = 0.0f;
#ifdef KUDA_SIM
    if (tid)
        return;
    for (int j = 0; j < width; ++j)
        sum = fmaf(x[start + j], x[start + j], sum);
    float factor = 1.0f / sqrtf(sum / width + eps);
    for (int j = 0; j < width; ++j)
        out[start + j] = (x[start + j] * factor) * weight[j];
#else
    __shared__ float scratch[RESIDENT_THREADS / 32];
    for (int j = tid; j < width; j += RESIDENT_THREADS)
        sum = fmaf(x[start + j], x[start + j], sum);
    float factor = 1.0f / sqrtf(resident_reduce(sum, scratch, 0) / width + eps);
    for (int j = tid; j < width; j += RESIDENT_THREADS)
        out[start + j] = (x[start + j] * factor) * weight[j];
#endif
}

__global__ void resident_rope(float *x, const float *cosine, const float *sine,
                              const int *position, int rows, int heads,
                              int width, int interleaved)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int half = width / 2;
    if (i >= rows * heads * half)
        return;
    int j = i % half, row_head = i / half, row = row_head / heads;
    size_t angle = (size_t)position[row] * half + j;
    size_t first = (size_t)row_head * width + (interleaved ? 2 * j : j);
    size_t second = first + (interleaved ? 1 : half);
    float a = x[first], b = x[second], c = cosine[angle], s = sine[angle];
    x[first] = a * c - b * s;
    x[second] = b * c + a * s;
}

__global__ void resident_append(float *keys, float *values, const float *new_keys,
                                const float *new_values, const int *slots,
                                int rows, int width)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows * width)
        return;
    size_t offset = (size_t)slots[i / width] * width + i % width;
    keys[offset] = new_keys[i];
    values[offset] = new_values[i];
}

static
#ifndef KUDA_SIM
__device__
#endif
size_t resident_kv_index(const int *table, int position, int page_size,
                          int heads, int width, int head)
{
    size_t slot = (size_t)table[position / page_size] * page_size + position % page_size;
    return (slot * heads + head) * width;
}

__global__ void resident_attention(const float *q, const float *keys, const float *values,
                                   const int *positions, const int *row_requests, const int *pages,
                                   float *out, int heads, int kv_heads, int width,
                                   int page_size, int max_pages, float scale)
{
    int row = (int)blockIdx.x / heads, head = (int)blockIdx.x % heads;
    int kv_head = head / (heads / kv_heads);
    int len = positions[row] + 1;
    const int *table = pages + (size_t)row_requests[row] * max_pages;
    const float *query = q + (size_t)blockIdx.x * width;
    float *dest = out + (size_t)blockIdx.x * width;
    int tid = (int)threadIdx.x;
    float max_score = -INFINITY;
#ifdef KUDA_SIM
    if (tid)
        return;
    float score[RESIDENT_CONTEXT];
    for (int p = 0; p < len; ++p) {
        const float *key = keys + resident_kv_index(table, p, page_size, kv_heads, width, kv_head);
        float dot = 0.0f;
        for (int j = 0; j < width; ++j)
            dot = fmaf(query[j], key[j], dot);
        score[p] = dot * scale;
        max_score = fmaxf(max_score, score[p]);
    }
    float sum = 0.0f;
    for (int p = 0; p < len; ++p) {
        score[p] = expf(score[p] - max_score);
        sum += score[p];
    }
    for (int j = 0; j < width; ++j) {
        float value = 0.0f;
        for (int p = 0; p < len; ++p) {
            size_t i = resident_kv_index(table, p, page_size, kv_heads, width, kv_head);
            value = fmaf(score[p], values[i + j], value);
        }
        dest[j] = value / sum;
    }
#else
    __shared__ float score[RESIDENT_CONTEXT];
    __shared__ float scratch[RESIDENT_THREADS / 32];
    int lane = tid % 32, warp = tid / 32;
    for (int p = warp; p < len; p += RESIDENT_THREADS / 32) {
        const float *key = keys + resident_kv_index(table, p, page_size, kv_heads, width, kv_head);
        float dot = 0.0f;
        for (int j = lane; j < width; j += 32)
            dot = fmaf(query[j], key[j], dot);
        for (int delta = 16; delta; delta /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, delta);
        if (!lane) {
            score[p] = dot * scale;
            max_score = fmaxf(max_score, score[p]);
        }
    }
    max_score = resident_reduce(max_score, scratch, 1);
    float sum = 0.0f;
    for (int p = tid; p < len; p += RESIDENT_THREADS) {
        score[p] = expf(score[p] - max_score);
        sum += score[p];
    }
    sum = resident_reduce(sum, scratch, 0);
    for (int j = tid; j < width; j += RESIDENT_THREADS) {
        float value = 0.0f;
        for (int p = 0; p < len; ++p) {
            size_t i = resident_kv_index(table, p, page_size, kv_heads, width, kv_head);
            value = fmaf(score[p], values[i + j], value);
        }
        dest[j] = value / sum;
    }
#endif
}

__global__ void resident_swiglu(float *gate, const float *up, int count)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count) {
        float value = gate[i];
        gate[i] = (value / (1.0f + expf(-value))) * up[i];
    }
}

__global__ void resident_greedy(const float *logits, int *tokens, int width)
{
    int tid = (int)threadIdx.x;
    const float *row = logits + (size_t)blockIdx.x * width;
#ifdef KUDA_SIM
    if (tid)
        return;
    float best = row[0];
    int id = 0;
    for (int i = 1; i < width; ++i) {
        if (row[i] > best) {
            best = row[i];
            id = i;
        }
    }
    tokens[blockIdx.x] = id;
#else
    __shared__ float best[RESIDENT_THREADS];
    __shared__ int ids[RESIDENT_THREADS];
    float value = -INFINITY;
    int id = width;
    for (int i = tid; i < width; i += RESIDENT_THREADS) {
        if (row[i] > value || (row[i] == value && i < id)) {
            value = row[i];
            id = i;
        }
    }
    best[tid] = value;
    ids[tid] = id;
    __syncthreads();
    for (int delta = RESIDENT_THREADS / 2; delta; delta /= 2) {
        if (tid < delta) {
            int other = tid + delta;
            if (best[other] > best[tid] || (best[other] == best[tid] && ids[other] < ids[tid])) {
                best[tid] = best[other];
                ids[tid] = ids[other];
            }
        }
        __syncthreads();
    }
    if (!tid)
        tokens[blockIdx.x] = ids[0];
#endif
}

#ifdef __cplusplus
}
#endif
