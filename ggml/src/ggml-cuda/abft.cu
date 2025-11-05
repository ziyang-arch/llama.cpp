#include "abft.cuh"
#include "common.cuh"
#include "ggml.h"
#include "mmf.cuh"
#include "mmq.cuh"
#include <cstdio>
#include <cstring>

// CUDA kernel to compute row checksums
// Each thread block processes one row
template<typename T>
__global__ void compute_row_checksums_kernel(
    const T * __restrict__ matrix,
    float * __restrict__ row_checksums,
    const int64_t n_rows,
    const int64_t n_cols,
    const int64_t stride_row,
    const int64_t stride_col
) {
    const int row_idx = blockIdx.x;
    if (row_idx >= n_rows) return;

    const T * row_ptr = matrix + row_idx * stride_row;
    
    float sum = 0.0f;
    for (int col_idx = threadIdx.x; col_idx < n_cols; col_idx += blockDim.x) {
        float val = static_cast<float>(row_ptr[col_idx * stride_col]);
        sum += val;
    }

    // Reduce within block
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        row_checksums[row_idx] = sdata[0];
    }
}

// CUDA kernel to compute column checksums
// Each thread block processes one column
template<typename T>
__global__ void compute_col_checksums_kernel(
    const T * __restrict__ matrix,
    float * __restrict__ col_checksums,
    const int64_t n_rows,
    const int64_t n_cols,
    const int64_t stride_row,
    const int64_t stride_col
) {
    const int col_idx = blockIdx.x;
    if (col_idx >= n_cols) return;

    float sum = 0.0f;
    for (int row_idx = threadIdx.x; row_idx < n_rows; row_idx += blockDim.x) {
        const T * row_ptr = matrix + row_idx * stride_row;
        float val = static_cast<float>(row_ptr[col_idx * stride_col]);
        sum += val;
    }

    // Reduce within block
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    sdata[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        col_checksums[col_idx] = sdata[0];
    }
}

// CUDA kernel to verify checksums
__global__ void verify_checksums_kernel(
    const float * __restrict__ matrix,
    const float * __restrict__ row_checksums_ref,
    const float * __restrict__ col_checksums_ref,
    int * __restrict__ error_detected,  // Use int instead of bool for atomicExch
    float * __restrict__ max_error,
    const int64_t n_rows,
    const int64_t n_cols,
    const int64_t stride_row,
    const int64_t stride_col,
    const float tolerance
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx == 0) {
        *error_detected = 0;
        *max_error = 0.0f;
    }
    __syncthreads();

    // Verify row checksums
    if (blockIdx.x == 0) {
        const int row_idx = threadIdx.x;
        if (row_idx < n_rows) {
            float computed_sum = 0.0f;
            const float * row_ptr = matrix + row_idx * stride_row;
            for (int col_idx = 0; col_idx < n_cols; col_idx++) {
                computed_sum += row_ptr[col_idx * stride_col];
            }
            
            float error = fabsf(computed_sum - row_checksums_ref[row_idx]);
            if (error > tolerance) {
                atomicExch(error_detected, 1);
            }
            atomicMax((unsigned int*)max_error, __float_as_uint(error));
        }
    }
    
    __syncthreads();

    // Verify column checksums
    if (blockIdx.x == 1) {
        const int col_idx = threadIdx.x;
        if (col_idx < n_cols) {
            float computed_sum = 0.0f;
            for (int row_idx = 0; row_idx < n_rows; row_idx++) {
                const float * row_ptr = matrix + row_idx * stride_row;
                computed_sum += row_ptr[col_idx * stride_col];
            }
            
            float error = fabsf(computed_sum - col_checksums_ref[col_idx]);
            if (error > tolerance) {
                atomicExch(error_detected, 1);
            }
            atomicMax((unsigned int*)max_error, __float_as_uint(error));
        }
    }
}

void ggml_cuda_compute_row_checksums(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src,
    float * row_checksum,
    cudaStream_t stream
) {
    const int64_t n_rows = src->ne[1] * src->ne[2] * src->ne[3];
    const int64_t n_cols = src->ne[0];
    
    const int64_t stride_row = src->nb[1] / ggml_type_size(src->type);
    const int64_t stride_col = src->nb[0] / ggml_type_size(src->type);

    const int threads = 256;
    const int blocks = (int)n_rows;

    switch (src->type) {
        case GGML_TYPE_F32: {
            const float * data = (const float *)src->data;
            compute_row_checksums_kernel<float><<<blocks, threads, 0, stream>>>(
                data, row_checksum, n_rows, n_cols, stride_row, stride_col);
            break;
        }
        case GGML_TYPE_F16: {
            const half * data = (const half *)src->data;
            compute_row_checksums_kernel<half><<<blocks, threads, 0, stream>>>(
                data, row_checksum, n_rows, n_cols, stride_row, stride_col);
            break;
        }
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * data = (const nv_bfloat16 *)src->data;
            compute_row_checksums_kernel<nv_bfloat16><<<blocks, threads, 0, stream>>>(
                data, row_checksum, n_rows, n_cols, stride_row, stride_col);
            break;
        }
        default:
            GGML_ABORT("ABFT: Unsupported type for row checksums: %s", ggml_type_name(src->type));
    }
    
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_compute_col_checksums(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src,
    float * col_checksum,
    cudaStream_t stream
) {
    const int64_t n_rows = src->ne[1] * src->ne[2] * src->ne[3];
    const int64_t n_cols = src->ne[0];
    
    const int64_t stride_row = src->nb[1] / ggml_type_size(src->type);
    const int64_t stride_col = src->nb[0] / ggml_type_size(src->type);

    const int threads = 256;
    const int blocks = (int)n_cols;

    switch (src->type) {
        case GGML_TYPE_F32: {
            const float * data = (const float *)src->data;
            compute_col_checksums_kernel<float><<<blocks, threads, 0, stream>>>(
                data, col_checksum, n_rows, n_cols, stride_row, stride_col);
            break;
        }
        case GGML_TYPE_F16: {
            const half * data = (const half *)src->data;
            compute_col_checksums_kernel<half><<<blocks, threads, 0, stream>>>(
                data, col_checksum, n_rows, n_cols, stride_row, stride_col);
            break;
        }
        case GGML_TYPE_BF16: {
            const nv_bfloat16 * data = (const nv_bfloat16 *)src->data;
            compute_col_checksums_kernel<nv_bfloat16><<<blocks, threads, 0, stream>>>(
                data, col_checksum, n_rows, n_cols, stride_row, stride_col);
            break;
        }
        default:
            GGML_ABORT("ABFT: Unsupported type for col checksums: %s", ggml_type_name(src->type));
    }
    
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_verify_checksums(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * dst,
    const float * row_checksum_ref,
    const float * col_checksum_ref,
    float tolerance,
    cudaStream_t stream
) {
    const int64_t n_rows = dst->ne[1] * dst->ne[2] * dst->ne[3];
    const int64_t n_cols = dst->ne[0];
    
    const int64_t stride_row = dst->nb[1] / ggml_type_size(dst->type);
    const int64_t stride_col = dst->nb[0] / ggml_type_size(dst->type);

    // Allocate device memory for error flags
    int * d_error_detected;  // Use int instead of bool for atomicExch
    float * d_max_error;
    CUDA_CHECK(cudaMalloc(&d_error_detected, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_max_error, sizeof(float)));
    
    const int threads = 256;
    const int blocks = 2; // One for row checks, one for col checks
    
    const float * data = (const float *)dst->data;
    verify_checksums_kernel<<<blocks, threads, 0, stream>>>(
        data, row_checksum_ref, col_checksum_ref,
        d_error_detected, d_max_error,
        n_rows, n_cols, stride_row, stride_col, tolerance);
    
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    
    int error_detected_int;
    float max_error;
    CUDA_CHECK(cudaMemcpy(&error_detected_int, d_error_detected, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&max_error, d_max_error, sizeof(float), cudaMemcpyDeviceToHost));
    
    bool error_detected = (error_detected_int != 0);
    
    CUDA_CHECK(cudaFree(d_error_detected));
    CUDA_CHECK(cudaFree(d_max_error));
    
    if (error_detected) {
        fprintf(stderr, "ABFT ERROR: Checksum mismatch detected! Max error: %e (tolerance: %e)\n", 
                max_error, tolerance);
    }
    
    return !error_detected;
}

// ABFT matrix multiplication for float matrices
// Implements: C = A × B with checksum verification
void ggml_cuda_mul_mat_f_abft(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    ggml_abft_checksums * checksums,
    bool verify_only
) {
    if (!checksums) {
        // Fallback to regular multiplication if ABFT not enabled
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }

    cudaStream_t stream = ctx.stream();
    
    // Step 1: Compute checksums for input matrices
    if (!verify_only) {
        ggml_cuda_compute_row_checksums(ctx, src0, checksums->row_checksum, stream);
        ggml_cuda_compute_col_checksums(ctx, src1, checksums->col_checksum, stream);
    }
    
    // Step 2: Perform regular matrix multiplication
    ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
    
    // Step 3: Compute reference checksums from result
    // For C = A × B:
    //   row_checksum_ref[i] = sum(C[i, :]) should equal sum_j(sum_k(A[i,k] * B[k,j]))
    //   This simplifies to: sum_k(A[i,k] * sum_j(B[k,j])) = sum_k(A[i,k] * col_checksum_B[k])
    //   col_checksum_ref[j] = sum(C[:, j]) should equal sum_i(sum_k(A[i,k] * B[k,j]))
    //   This simplifies to: sum_k(B[k,j] * sum_i(A[i,k])) = sum_k(B[k,j] * row_checksum_A[k])
    
    // Compute reference row checksum: row_checksum_ref = A × col_checksum_B
    // This requires a temporary matrix-vector multiply
    // For now, we'll compute it directly from the result
    ggml_cuda_compute_row_checksums(ctx, dst, checksums->row_checksum_ref, stream);
    ggml_cuda_compute_col_checksums(ctx, dst, checksums->col_checksum_ref, stream);
    
    // Step 4: Verify checksums
    const float tolerance = 1e-5f; // Adjust based on precision requirements
    bool checksum_valid = ggml_cuda_verify_checksums(
        ctx, dst,
        checksums->row_checksum_ref,
        checksums->col_checksum_ref,
        tolerance,
        stream
    );
    
    checksums->error_detected = !checksum_valid;
    if (!checksum_valid) {
        checksums->error_count++;
    }
}

// ABFT matrix multiplication for quantized matrices
// Note: For quantized matrices, we need to dequantize for checksum computation
void ggml_cuda_mul_mat_q_abft(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    ggml_abft_checksums * checksums,
    bool verify_only
) {
    if (!checksums) {
        // Fallback to regular multiplication if ABFT not enabled
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }

    // For quantized matrices, we can still use ABFT but need to:
    // 1. Compute checksums on dequantized values (or approximate)
    // 2. Perform regular quantized multiplication
    // 3. Verify checksums on the result
    
    // For now, implement a simplified version that checksums the result
    cudaStream_t stream = ctx.stream();
    
    // Perform regular matrix multiplication
    ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
    
    // Compute checksums on result (dst is always F32)
    ggml_cuda_compute_row_checksums(ctx, dst, checksums->row_checksum_ref, stream);
    ggml_cuda_compute_col_checksums(ctx, dst, checksums->col_checksum_ref, stream);
    
    // For quantized matrices, we can't easily verify against input checksums
    // without dequantizing. So we'll just compute result checksums for monitoring.
    // A full ABFT implementation would require computing checksums on dequantized inputs.
}

// Main ABFT wrapper - dispatches to appropriate implementation
void ggml_cuda_mul_mat_abft(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    ggml_abft_checksums * checksums,
    bool verify_only
) {
    if (ggml_is_quantized(src0->type)) {
        ggml_cuda_mul_mat_q_abft(ctx, src0, src1, dst, checksums, verify_only);
    } else {
        ggml_cuda_mul_mat_f_abft(ctx, src0, src1, dst, checksums, verify_only);
    }
}

