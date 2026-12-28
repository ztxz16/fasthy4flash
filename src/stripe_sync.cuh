#pragma once
#include <cuda/atomic>

namespace hy {
// One counter per reduction. Publish the entire CTA's stores before
// electing the last producer, then recycle the counter on this stream.
__device__ inline bool lastTile(unsigned &counter, unsigned tiles) {
    __syncthreads();
    bool last = false;
    if (!threadIdx.x) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> count(counter);
        last = count.fetch_add(1, cuda::memory_order_acq_rel) == tiles - 1;
        if (last)
            count.store(0, cuda::memory_order_relaxed);
    }
    return __syncthreads_or(last);
}
// A late producer inherits any consumers that arrived before the last
// tile. Subsequent consumers claim one job each. No CTA spins waiting
// for another CTA to be scheduled. The low byte counts producers
// (32 per head), the remaining bits count consumer arrivals (at most 16).
struct TileRange {
    int first, end;
};
__device__ inline TileRange handoff(unsigned &counter, bool producer, int tiles, int jobs) {
    constexpr unsigned unit = 256;
    __shared__ unsigned state;
    __syncthreads();
    if (!threadIdx.x) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> step(counter);
        unsigned inc = producer ? 1 : unit;
        state = step.fetch_add(inc, cuda::memory_order_acq_rel) + inc;
        if (state == tiles + unit * jobs)
            step.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    int end = state % unit == tiles ? state / unit : 0;
    return {producer || !end ? 0 : end - 1, end};
}
// One writer per cache line. A graph replay clears the inboxes before
// the streams fork. Tickets increase strictly within that replay.
struct alignas(128) StripeFlags {
    static constexpr unsigned long long WaitCycles = 10000000000ull;
    unsigned value[4][32];
    unsigned absorb[16];
    __device__ void wait(int peer, unsigned ticket) {
        cuda::atomic_ref<unsigned, cuda::thread_scope_system> flag(value[peer][0]);
        auto start = clock64();
        while (flag.load(cuda::memory_order_acquire) < ticket) {
            // Fail a stalled replay before consuming any partial row.
            if (clock64() - start > WaitCycles)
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
                    if (clock64() - start > StripeFlags::WaitCycles)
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
