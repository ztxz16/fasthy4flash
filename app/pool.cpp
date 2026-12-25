// Application only. Embedders of libhy4_engine keep their own allocator.
// Based on fastdsv41's post-warmup C++ allocation policy.
#include "pool.h"
#include <fastllm_runtime/memory/arena.h>
#include <atomic>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <sys/mman.h>

namespace hy::pool {
namespace {
flrt::memory::HostArena<flrt::memory::Sizing::Slabs> arena;
std::atomic<bool> ready{false};
void *take(size_t bytes, size_t alignment) {
    if (ready.load(std::memory_order_acquire)) {
        if (auto *p = arena.acquire(bytes, alignment))
            return p;
    } else {
        void *p = nullptr;
        if (!bytes)
            bytes = 1;
        if (alignment <= alignof(std::max_align_t))
            p = std::malloc(bytes);
        else if (posix_memalign(&p, alignment, bytes))
            p = nullptr;
        if (p)
            return p;
    }
    throw std::bad_alloc();
}
void drop(void *p) noexcept {
    if (!p)
        return;
    if (owns(p))
        arena.release(p);
    else
        std::free(p);
}
} // namespace
bool owns(const void *p) {
    return ready.load(std::memory_order_acquire) && arena.owns(p);
}
void seal(int megabytes) {
    if (megabytes < 1 || megabytes > 2097152 || ready.load())
        throw std::invalid_argument("Invalid --host-mb or already sealed");
    const size_t bytes = size_t(megabytes) << 20;
    // Addresses can outlive main (including TLS and C++ global destructors).
    // The arena is retained until process exit. Pages fault in on demand.
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED)
        throw std::bad_alloc();
    if (!arena.bind(p, bytes)) {
        munmap(p, bytes);
        throw std::bad_alloc();
    }
    ready.store(true, std::memory_order_release);
}
size_t committed() {
    return arena.committed();
}
size_t peak() {
    return arena.high();
}
} // namespace hy::pool
void *operator new(size_t n) {
    return hy::pool::take(n, alignof(std::max_align_t));
}
void *operator new[](size_t n) {
    return ::operator new(n);
}
void *operator new(size_t n, std::align_val_t a) {
    return hy::pool::take(n, size_t(a));
}
void *operator new[](size_t n, std::align_val_t a) {
    return ::operator new(n, a);
}
void operator delete(void *p) noexcept {
    hy::pool::drop(p);
}
void operator delete[](void *p) noexcept {
    hy::pool::drop(p);
}
void operator delete(void *p, size_t) noexcept {
    hy::pool::drop(p);
}
void operator delete[](void *p, size_t) noexcept {
    hy::pool::drop(p);
}
void operator delete(void *p, std::align_val_t) noexcept {
    hy::pool::drop(p);
}
void operator delete[](void *p, std::align_val_t) noexcept {
    hy::pool::drop(p);
}
void operator delete(void *p, size_t, std::align_val_t) noexcept {
    hy::pool::drop(p);
}
void operator delete[](void *p, size_t, std::align_val_t) noexcept {
    hy::pool::drop(p);
}
