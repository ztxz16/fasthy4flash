#include "host_kernels.h"
#if defined(HY4_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace hy::host {
const Kernels &select(HostIsa ceiling) {
#ifdef HY4_HAS_AVX2
    // The compiler's runtime CPU detection accounts for OS-enabled vector state.
    // A lower ceiling is useful for testing. It never enables an unsupported ISA.
#ifdef _MSC_VER
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7)
        return generic;
    __cpuidex(regs, 1, 0);
    constexpr int need = (1 << 12) | (1 << 27) | (1 << 28);
    if ((regs[2] & need) != need)
        return generic;
    auto state = _xgetbv(0);
    __cpuidex(regs, 7, 0);
    if ((state & 6) != 6 || !(regs[1] & (1 << 5)))
        return generic;
#ifdef HY4_HAS_BW
    // MSVC /arch:AVX512 permits F, DQ, CD, BW and VL instructions.
    constexpr unsigned mask = 0xd0030000u;
    if ((state & 0xe6) == 0xe6 && (regs[1] & mask) == mask) {
#ifdef HY4_HAS_BF16
        if (ceiling >= HostIsa::AVX512BF16 && regs[0] >= 1) {
            __cpuidex(regs, 7, 1);
            if (regs[0] & (1 << 5))
                return avx512bf16;
        }
#endif
        if (ceiling >= HostIsa::AVX512BW)
            return avx512bw;
    }
#endif
#else
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))
        return generic;
#ifdef HY4_HAS_BW
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
#ifdef HY4_HAS_BF16
        if (ceiling >= HostIsa::AVX512BF16 && __builtin_cpu_supports("avx512bf16"))
            return avx512bf16;
#endif
        if (ceiling >= HostIsa::AVX512BW)
            return avx512bw;
    }
#endif
#endif
    if (ceiling >= HostIsa::AVX2)
        return avx2;
#endif
    return generic;
}
} // namespace hy::host
