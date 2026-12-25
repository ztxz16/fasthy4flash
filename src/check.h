#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdexcept>
#include <string>
namespace hy {
inline void check(cudaError_t status, const char *op) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + " failed " + cudaGetErrorString(status));
}
inline void check(cublasStatus_t status, const char *op) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(op) + " failed " + std::to_string(int(status)));
}
} // namespace hy
#define GPU(expr) ::hy::check((expr), #expr)
