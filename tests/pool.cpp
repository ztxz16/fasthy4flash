#include "pool.h"
#include <new>
#include <thread>
#include <cstdint>
#include <vector>
int main() {
    void *early = ::operator new(8192);
    hy::pool::seal(8);
    if (hy::pool::owns(early))
        return 1;
    ::operator delete(early);
    auto p = ::operator new(128, std::align_val_t(256));
    if (!hy::pool::owns(p) || uintptr_t(p) % 256)
        return 2;
    std::thread t([&] { ::operator delete(p, std::align_val_t(256)); });
    t.join();
    for (int i = 0; i < 1000; ++i) {
        std::vector<int> v(1024, i);
        if (!hy::pool::owns(v.data()))
            return 3;
    }
    if (!hy::pool::peak() || hy::pool::committed() > (8u << 20))
        return 4;
    try {
        void *tooLarge = ::operator new(9u << 20);
        ::operator delete(tooLarge);
        return 5;
    } catch (const std::bad_alloc &) {
    }
    return 0;
}
