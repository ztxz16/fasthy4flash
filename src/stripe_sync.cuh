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
    // The first resident worker CTA acknowledges the previous projection.
    // The self row is local, the only remote operation is a release store.
    // The coordinator then publishes the input for all CTAs.
    __device__ void acquire(int rank, unsigned ticket) const {
        if (!ticket)
            return;
        if (!threadIdx.x) {
            auto local = inbox[rank];
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> sent(local->value[rank][0]);
            if (sent.load(cuda::memory_order_relaxed) != ticket &&
                sent.exchange(ticket, cuda::memory_order_relaxed) != ticket)
                arrive(rank, 0, ticket);
            local->wait(0, ticket);
        }
        __syncthreads();
    }
};
// Signal completion of the previous kernel from the first resident
// consumer CTA. A CTA cannot rely on block zero having been scheduled.
struct StripeBarrier {
    StripeLink link{};
    int rank = 0;
    unsigned ticket = 0;
    int blocks = 0;
    __device__ void arrive() const {
        if (!ticket)
            return;
        int peer = threadIdx.x;
        if (peer < 4 && peer != rank && link.inbox[peer]) {
            auto local = link.inbox[rank];
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> sent(local->value[rank][peer + 1]);
            if (sent.load(cuda::memory_order_relaxed) != ticket &&
                sent.exchange(ticket, cuda::memory_order_relaxed) != ticket)
                link.arrive(rank, peer, ticket);
        }
    }
    __device__ void wait() const {
        if (!ticket)
            return;
        int peer = threadIdx.x;
        if (peer < 4 && peer != rank && link.inbox[peer])
            link.inbox[rank]->wait(peer, ticket);
        __syncthreads();
    }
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
