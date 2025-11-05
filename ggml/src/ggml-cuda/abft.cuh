#pragma once

#include "ggml.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "common.cuh"

// This header is C++ only
#ifdef __cplusplus

// ABFT (Algorithm-Based Fault Tolerance) for matrix multiplication
// Based on: Huang & Abraham, "Algorithm-Based Fault Tolerance for Matrix Operations"

// Structure to hold ABFT checksums
struct ggml_abft_checksums {
    float * row_checksum;     // Row checksums (sum of each row)
    float * col_checksum;     // Column checksums (sum of each column)
    float * row_checksum_ref; // Reference row checksum (from ABFT result)
    float * col_checksum_ref; // Reference column checksum (from ABFT result)
    size_t row_checksum_size;
    size_t col_checksum_size;
    bool error_detected;
    uint64_t error_count;
};

// Forward declarations for functions we'll use
void ggml_cuda_mul_mat_f(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);
void ggml_cuda_mul_mat_q(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst);

// ABFT-enabled matrix multiplication
// Computes C = A × B with error detection using checksums
void ggml_cuda_mul_mat_abft(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,  // Matrix A [m × k]
    const ggml_tensor * src1,  // Matrix B [k × n]
    ggml_tensor * dst,         // Matrix C [m × n]
    ggml_abft_checksums * checksums,  // Output checksums for verification
    bool verify_only           // If true, only verify existing checksums
);

// Compute row checksums for matrix A [m × k]
// row_checksum[i] = sum(A[i, :])
void ggml_cuda_compute_row_checksums(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src,
    float * row_checksum,
    cudaStream_t stream
);

// Compute column checksums for matrix B [k × n]
// col_checksum[j] = sum(B[:, j])
void ggml_cuda_compute_col_checksums(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src,
    float * col_checksum,
    cudaStream_t stream
);

// Verify checksums after matrix multiplication
// Returns true if checksums match, false if error detected
bool ggml_cuda_verify_checksums(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * dst,           // Result matrix C
    const float * row_checksum_ref,    // Expected row checksums
    const float * col_checksum_ref,    // Expected column checksums
    float tolerance,                    // Error tolerance
    cudaStream_t stream
);

// ABFT wrapper for quantized matrix multiplication
void ggml_cuda_mul_mat_q_abft(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    ggml_abft_checksums * checksums,
    bool verify_only
);

// ABFT wrapper for float matrix multiplication
void ggml_cuda_mul_mat_f_abft(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    ggml_abft_checksums * checksums,
    bool verify_only
);

#endif // __cplusplus

