#pragma once
#include "experts.cuh"
#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace hy {
// Small, serialized decode graphs only. CPU and GPU have one writer each.
// A release/acquire pair publishes the entire packet or response, including
// stores performed by the other CUDA lanes or the NUMA team.
struct DecodeSignals {
    alignas(128) int request;
    alignas(128) int reply;
};
using SystemSignal = cuda::atomic_ref<int, cuda::thread_scope_system>;

__global__ void postExperts(DecodeSignals *signals, int layer, const Task *tasks, Task *dst, int rows,
                            MatrixView gate, MatrixView up, const B *x, B *hidden) {
    // CTA zero publishes the complete packet as soon as routing is ready.
    // The remaining CTAs do independent shared-expert work while the CPU
    // starts on cold routes. The next kernel consumes the gated output.
    if (blockIdx.x) {
        int row = ((blockIdx.x - 1) * blockDim.x + threadIdx.x) / 32;
        int token = row / Width;
        sharedGateUp(gate, up, x + token * Hidden, hidden + token * Width, row % Width);
        return;
    }
    static_assert(sizeof(Task) % sizeof(Vec) == 0);
    for (int i = threadIdx.x; i < rows * (sizeof(Task) / sizeof(Vec)); i += blockDim.x)
        reinterpret_cast<Vec *>(dst)[i] = reinterpret_cast<const Vec *>(tasks)[i];
    __syncthreads();
    if (!threadIdx.x)
        SystemSignal(signals->request).store(layer, cuda::memory_order_release);
}

__global__ void waitExperts(DecodeSignals *signals, int layer) {
    SystemSignal reply(signals->reply);
    while (reply.load(cuda::memory_order_acquire) != layer)
        __nanosleep(100);
}

// The service thread never calls CUDA. In particular it can service requests
// even when a profiler or synchronous launch blocks the submitting thread.
// There is no host-side graph node, and the graph reads the result directly
// from the existing pinned output buffer. The caller joins the service on
// graph completion or CUDA failure before reusing any of the buffers.
class DecodeService {
    DecodeSignals *signals;
    Dispatch *dispatch;
    std::mutex mutex;
    std::condition_variable changed;
    bool active = false, stopping = false;
    std::atomic<bool> finished{false};
    std::exception_ptr error;
    std::thread worker;

    void serve() {
        SystemSignal request(signals->request), reply(signals->reply);
        std::unique_lock lock(mutex);
        for (;;) {
            changed.wait(lock, [&] { return active || stopping; });
            if (stopping)
                return;
            lock.unlock();
            int previous = 0;
            while (!finished.load(std::memory_order_acquire)) {
                int layer = request.load(cuda::memory_order_acquire);
                if (previous == layer) {
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                    continue;
                }
                previous = layer;
                if (!error) {
                    try {
                        Dispatch::run(dispatch + layer);
                    } catch (...) {
                        // Drain remaining requests so the stream can finish.
                        error = std::current_exception();
                    }
                }
                reply.store(layer, cuda::memory_order_release);
            }
            lock.lock();
            active = false;
            changed.notify_all();
        }
    }

  public:
    DecodeService(DecodeSignals *s, Dispatch *d) : signals(s), dispatch(d), worker([this] { serve(); }) {}
    ~DecodeService() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
            finished.store(true, std::memory_order_release);
        }
        changed.notify_all();
        worker.join();
    }
    void run(cudaGraphExec_t graph, cudaStream_t stream) {
        {
            std::lock_guard lock(mutex);
            SystemSignal(signals->request).store(0, cuda::memory_order_relaxed);
            SystemSignal(signals->reply).store(0, cuda::memory_order_relaxed);
            error = nullptr;
            active = true;
            finished.store(false, std::memory_order_release);
        }
        changed.notify_all();
        auto status = cudaGraphLaunch(graph, stream);
        if (status == cudaSuccess)
            status = cudaStreamSynchronize(stream);
        finished.store(true, std::memory_order_release);
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return !active; });
        GPU(status);
        if (error)
            std::rethrow_exception(error);
    }
};
} // namespace hy
