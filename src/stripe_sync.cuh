#pragma once
#include <cuda/atomic>

namespace hy {
// One writer per cache line. A graph replay clears the inboxes before
// the streams fork. Tickets increase strictly within that replay.
struct alignas(128) StripeFlags {
    unsigned value[4][32];
    __device__ void wait(int peer, unsigned ticket) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_system> flag(value[peer][0]);
        auto start = clock64();
        while (flag.load(cuda::memory_order_acquire) < ticket) {
            // Fail a stalled replay before consuming any partial row.
            if (clock64() - start > 10000000000ull)
                __trap();
        }
    }
};
struct StripeLink {
    StripeFlags *inbox[4]{};
    __device__ void arrive(int rank, int peer, unsigned ticket) const {
        cuda::atomic_ref<unsigned, cuda::thread_scope_system> flag(inbox[peer]->value[rank][0]);
        flag.store(ticket, cuda::memory_order_release);
    }
    // The root has no dependency on its peers in this phase. Any CTA
    // can publish the previous kernel's results, even if scheduled last.
    __device__ void release(unsigned ticket) const {
        int peer = threadIdx.x + 1;
        if (ticket && !blockIdx.x && !blockIdx.y && !blockIdx.z && peer < 4 && inbox[peer])
            arrive(0, peer, ticket);
    }
    // Small projections fit in a single wave. Acknowledge each peer
    // once but let all CTAs see the peer's release directly.
    template <bool All> __device__ void direct(int rank, unsigned ticket) const {
        if (!ticket)
            return;
        int peer = threadIdx.x;
        if (peer < (All ? 4 : 1) && peer != rank && inbox[peer]) {
            auto local = inbox[rank];
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> sent(local->value[rank][2 + peer]);
            if (sent.load(cuda::memory_order_relaxed) != ticket &&
                sent.exchange(ticket, cuda::memory_order_relaxed) != ticket)
                arrive(rank, peer, ticket);
            local->wait(peer, ticket);
        }
        __syncthreads();
    }
    // The first resident CTA exchanges peer tickets, then publishes
    // completion locally. Later CTAs need only a device-scope acquire.
    // Workers can also acknowledge and wait for the coordinator alone.
    template <bool All = false> __device__ void acquire(int rank, unsigned ticket) const {
        if (!ticket)
            return;
        if (threadIdx.x < 32) {
            auto local = inbox[rank];
            using Word = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;
            Word claimed(local->value[rank][0]), completed(local->value[rank][1]);
            int peer = threadIdx.x;
            bool first = !peer && claimed.load(cuda::memory_order_relaxed) != ticket &&
                         claimed.exchange(ticket, cuda::memory_order_relaxed) != ticket;
            if (__any_sync(0xffffffff, first)) {
                if (peer < (All ? 4 : 1) && peer != rank && inbox[peer]) {
                    arrive(rank, peer, ticket);
                    local->wait(peer, ticket);
                }
                __syncwarp();
                if (!peer)
                    completed.store(ticket, cuda::memory_order_release);
            } else if (!peer) {
                auto start = clock64();
                while (completed.load(cuda::memory_order_acquire) != ticket)
                    if (clock64() - start > 10000000000ull)
                        __trap();
            }
        }
        __syncthreads();
    }
};
struct StripeBarrier {
    StripeLink link{};
    int rank = 0;
    unsigned ticket = 0;
    int blocks = 0;
    __device__ void join() const { link.acquire<true>(rank, ticket); }
};
struct ProjectionReady {
    StripeFlags *inbox = nullptr;
    unsigned ticket = 0;
    unsigned workers = 0;
    __device__ void wait() const {
        if (inbox) {
            if (threadIdx.x < workers)
                inbox->wait(threadIdx.x + 1, ticket);
            __syncthreads();
        }
    }
};
} // namespace hy
