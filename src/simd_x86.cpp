// x86-64 kernels. Each function carries its own target attribute, so this file is compiled without -mavx2 / -mavx512
// and the library runs on any x86-64; GetKernels only hands these out after a CPUID check.
#if defined(__x86_64__) || defined(_M_X64)

#include "simd.h"

#include <immintrin.h>

namespace reflexdb::simd::x86
{

#define RX_AVX2 __attribute__((target("avx2,fma")))
#define RX_AVX512 __attribute__((target("avx512f,avx512bw,avx2,fma")))

static RX_AVX2 inline float HSum256(__m256 v)
{
    const __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps(t, t, 1)));
}

RX_AVX2 float L2Avx2(const float *a, const float *b, std::size_t n)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0); s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    for (; i + 8 <= n; i += 8) { const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)); s0 = _mm256_fmadd_ps(d, d, s0); }
    float s = HSum256(_mm256_add_ps(s0, s1));
    for (; i < n; i++) { const float d = a[i] - b[i]; s += d * d; }
    return s;
}

RX_AVX2 float DotAvx2(const float *a, const float *b, std::size_t n)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float s = HSum256(_mm256_add_ps(s0, s1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

// One code byte of the 32 codes per step: two 16-entry shuffles (low, high nibble) give the table values of 32 codes.
RX_AVX2 void BlockSumsAvx2(const std::uint8_t *block, const std::uint8_t *nib, const std::uint8_t *, int bytes, std::uint16_t *out)
{
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    for (int i = 0; i < bytes; i++, block += 32, nib += 64)
    {
        const __m256i v = _mm256_loadu_si256((const __m256i *)block);
        const __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
        const __m256i r = _mm256_add_epi8(_mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)nib), lo),
                                          _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)(nib + 32)), hi));
        a0 = _mm256_add_epi16(a0, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(r)));      // codes 0..15
        a1 = _mm256_add_epi16(a1, _mm256_cvtepu8_epi16(_mm256_extracti128_si256(r, 1))); // codes 16..31
    }
    _mm256_storeu_si256((__m256i *)out, a0);
    _mm256_storeu_si256((__m256i *)(out + 16), a1);
}

RX_AVX512 float L2Avx512(const float *a, const float *b, std::size_t n)
{
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32)
    {
        const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16));
        s0 = _mm512_fmadd_ps(d0, d0, s0); s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    for (; i + 16 <= n; i += 16) { const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)); s0 = _mm512_fmadd_ps(d, d, s0); }
    if (i < n)
    {
        const __mmask16 m = (__mmask16)((1u << (n - i)) - 1);
        const __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
        s1 = _mm512_fmadd_ps(d, d, s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}

RX_AVX512 float DotAvx512(const float *a, const float *b, std::size_t n)
{
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + 32 <= n; i += 32)
    {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    for (; i + 16 <= n; i += 16) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    if (i < n)
    {
        const __mmask16 m = (__mmask16)((1u << (n - i)) - 1);
        s1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
}

// Two code bytes of the 32 codes per step (64 bytes per 512-bit load). The 8-bit table sums are added in 16-bit lanes
// without widening: a0 collects (even byte) + 256 (odd byte), a1 the odd bytes; the even sums are recovered at the end
// (exact modulo 2^16, and the true sums stay below 2^16 by the table scaling in rabitq.cpp).
RX_AVX512 void BlockSumsAvx512(const std::uint8_t *block, const std::uint8_t *nib, const std::uint8_t *nib512, int bytes, std::uint16_t *out)
{
    const __m512i m4 = _mm512_set1_epi8(0x0f);
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    const int pairs = bytes >> 1;
    const std::uint8_t *blk = block;
    for (int p = 0; p < pairs; p++, blk += 64, nib512 += 128)
    {
        const __m512i v = _mm512_loadu_si512((const void *)blk);
        const __m512i lo = _mm512_and_si512(v, m4), hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m4);
        const __m512i r = _mm512_add_epi8(_mm512_shuffle_epi8(_mm512_loadu_si512((const void *)nib512), lo),
                                          _mm512_shuffle_epi8(_mm512_loadu_si512((const void *)(nib512 + 64)), hi));
        a0 = _mm512_add_epi16(a0, r);
        a1 = _mm512_add_epi16(a1, _mm512_srli_epi16(r, 8));
    }
    a0 = _mm512_sub_epi16(a0, _mm512_slli_epi16(a1, 8));
    // lanes 0..15 hold the first byte of each pair, 16..31 the second; lane k of a0 = code 2k, of a1 = code 2k + 1
    const __m256i ev = _mm256_add_epi16(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
    const __m256i od = _mm256_add_epi16(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
    const __m256i l = _mm256_unpacklo_epi16(ev, od), h = _mm256_unpackhi_epi16(ev, od);
    _mm256_storeu_si256((__m256i *)out, _mm256_permute2x128_si256(l, h, 0x20));
    _mm256_storeu_si256((__m256i *)(out + 16), _mm256_permute2x128_si256(l, h, 0x31));
    if (bytes & 1)
    {
        const std::uint8_t *nb = nib + (std::size_t)(bytes - 1) * 64;
        for (int s = 0; s < 32; s++) out[s] = (std::uint16_t)(out[s] + nb[blk[s] & 15] + nb[32 + (blk[s] >> 4)]);
    }
}

RX_AVX512 int CollectLEAvx512(const float *v, int n, float limit, int *out)
{
    const __m512 lim = _mm512_set1_ps(limit);
    __m512i idx = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i step = _mm512_set1_epi32(16);
    int c = 0, i = 0;
    for (; i + 16 <= n; i += 16, idx = _mm512_add_epi32(idx, step))
    {
        const __mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(v + i), lim, _CMP_LE_OQ);
        if (m) { _mm512_mask_compressstoreu_epi32(out + c, m, idx); c += __builtin_popcount(m); }
    }
    for (; i < n; i++) if (v[i] <= limit) out[c++] = i;
    return c;
}

} // namespace reflexdb::simd::x86

#endif
