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

// The caller has selected the source device. Optional links may be
// unavailable even on a P2P topology if the driver has no slots left.
inline bool tryPeerAccess(int source, int target) {
    int can = 0;
    check(cudaDeviceCanAccessPeer(&can, source, target), "cudaDeviceCanAccessPeer");
    if (!can)
        return false;
    auto rc = cudaDeviceEnablePeerAccess(target, 0);
    if (rc == cudaSuccess)
        return true;
    if (rc == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return true;
    }
    if (rc == cudaErrorTooManyPeers || rc == cudaErrorPeerAccessUnsupported ||
        rc == cudaErrorNotSupported || rc == cudaErrorNotPermitted || rc == cudaErrorInvalidDevice) {
        cudaGetLastError();
        return false;
    }
    check(rc, "cudaDeviceEnablePeerAccess");
    return false;
}
} // namespace hy
#define GPU(expr) ::hy::check((expr), #expr)
