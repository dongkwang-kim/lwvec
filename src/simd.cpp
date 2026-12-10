#include "simd.h"

#include <cstdlib>
#include <cstring>

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif

namespace reflexdb
{

const char *IsaName(Isa p_isa)
{
    switch (p_isa)
    {
    case Isa::kAuto: return "auto";
    case Isa::kScalar: return "scalar";
    case Isa::kAvx2: return "avx2";
    case Isa::kAvx512: return "avx512";
    case Isa::kNeon: return "neon";
    }
    return "?";
}

bool IsaSupported(Isa p_isa)
{
    switch (p_isa)
    {
    case Isa::kAuto:
    case Isa::kScalar: return true;
#if defined(__x86_64__) || defined(_M_X64)
    // __builtin_cpu_supports checks CPUID and, for AVX / AVX-512, that the OS saves the wider registers (XCR0)
    case Isa::kAvx2: return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    case Isa::kAvx512: return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
#endif
#if defined(__aarch64__)
    case Isa::kNeon:
#if defined(__linux__)
        return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#else
        return true;
#endif
#endif
    default: return false;
    }
}

Isa DetectIsa()
{
    if (IsaSupported(Isa::kAvx512)) return Isa::kAvx512;
    if (IsaSupported(Isa::kAvx2)) return Isa::kAvx2;
    if (IsaSupported(Isa::kNeon)) return Isa::kNeon;
    return Isa::kScalar;
}

namespace simd
{
namespace scalar
{
float L2(const float *a, const float *b, std::size_t n)
{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4)
    {
        const float d0 = a[i] - b[i], d1 = a[i + 1] - b[i + 1], d2 = a[i + 2] - b[i + 2], d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0; s1 += d1 * d1; s2 += d2 * d2; s3 += d3 * d3;
    }
    for (; i < n; i++) { const float d = a[i] - b[i]; s0 += d * d; }
    return (s0 + s1) + (s2 + s3);
}

float Dot(const float *a, const float *b, std::size_t n)
{
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) { s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3]; }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

void BlockSums(const std::uint8_t *block, const std::uint8_t *nib, const std::uint8_t *, int bytes, std::uint16_t *out)
{
    for (int s = 0; s < 32; s++) out[s] = 0;
    for (int i = 0; i < bytes; i++, block += 32, nib += 64)
        for (int s = 0; s < 32; s++) out[s] = (std::uint16_t)(out[s] + nib[block[s] & 15] + nib[32 + (block[s] >> 4)]);
}

int CollectLE(const float *v, int n, float limit, int *out)
{
    int c = 0;
    for (int i = 0; i < n; i++) if (v[i] <= limit) out[c++] = i;
    return c;
}
} // namespace scalar

static Kernels Make(Isa p_isa)
{
    Kernels k;
    k.isa = Isa::kScalar;
    k.l2 = scalar::L2; k.dot = scalar::Dot; k.block_sums = scalar::BlockSums; k.collect_le = scalar::CollectLE;
#if defined(__x86_64__) || defined(_M_X64)
    if (p_isa == Isa::kAvx2 || p_isa == Isa::kAvx512)
    {
        k.isa = Isa::kAvx2;
        k.l2 = x86::L2Avx2; k.dot = x86::DotAvx2; k.block_sums = x86::BlockSumsAvx2;
    }
    if (p_isa == Isa::kAvx512)
    {
        k.isa = Isa::kAvx512;
        k.l2 = x86::L2Avx512; k.dot = x86::DotAvx512; k.block_sums = x86::BlockSumsAvx512; k.collect_le = x86::CollectLEAvx512;
    }
#endif
#if defined(__aarch64__)
    if (p_isa == Isa::kNeon)
    {
        k.isa = Isa::kNeon;
        k.l2 = neon::L2; k.dot = neon::Dot; k.block_sums = neon::BlockSums;
    }
#endif
    return k;
}

const Kernels &GetKernels(Isa p_isa)
{
    // REFLEXDB_ISA=scalar|avx2|avx512|neon caps the automatic choice (for testing the fallbacks)
    if (p_isa == Isa::kAuto)
    {
        p_isa = DetectIsa();
        if (const char *e = std::getenv("REFLEXDB_ISA"))
        {
            for (Isa c : {Isa::kScalar, Isa::kAvx2, Isa::kAvx512, Isa::kNeon})
                if (std::strcmp(e, IsaName(c)) == 0 && IsaSupported(c)) p_isa = c;
        }
    }
    else if (!IsaSupported(p_isa))
        p_isa = DetectIsa();
    static const Kernels s_scalar = Make(Isa::kScalar), s_avx2 = Make(Isa::kAvx2), s_avx512 = Make(Isa::kAvx512), s_neon = Make(Isa::kNeon);
    switch (p_isa)
    {
    case Isa::kAvx2: return s_avx2;
    case Isa::kAvx512: return s_avx512;
    case Isa::kNeon: return s_neon;
    default: return s_scalar;
    }
}
} // namespace simd
} // namespace reflexdb
