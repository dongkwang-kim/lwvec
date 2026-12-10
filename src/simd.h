// Kernels selected once per index by instruction set. Every kernel has a scalar version; the others are compiled only
// for their architecture (x86-64: AVX2, AVX-512 via function target attributes, so the library itself needs no -m
// flags and runs on any x86-64; AArch64: NEON, which the architecture guarantees).
#pragma once

#include "reflexdb/reflexdb.h"

#include <cstddef>
#include <cstdint>

namespace reflexdb::simd
{

// FastScan lookup tables of one query (see rabitq.h): for code byte b, 64 bytes at nib + 64 b:
//   [0, 16) low-nibble table, [16, 32) the same again, [32, 48) high-nibble table, [48, 64) the same again
// (each table twice: one copy per 128-bit lane of AVX2). nib512 holds byte pairs for AVX-512:
//   for pair p, 128 bytes: [low(2p) x2][low(2p+1) x2][high(2p) x2][high(2p+1) x2].
struct Kernels
{
    Isa isa = Isa::kScalar;
    // squared L2 distance and inner product of n floats
    float (*l2)(const float *a, const float *b, std::size_t n) = nullptr;
    float (*dot)(const float *a, const float *b, std::size_t n) = nullptr;
    // FastScan: integer table sums of the 32 codes of one block. block = bytes x 32 code bytes (byte i of all 32 codes
    // contiguous); out[s] = sum over bytes of low[nibble] + high[nibble] of code s.
    void (*block_sums)(const std::uint8_t *block, const std::uint8_t *nib, const std::uint8_t *nib512, int bytes,
                       std::uint16_t *out) = nullptr;
    // indices i < n with v[i] <= limit, in order; returns their number (out needs n + 16 slots)
    int (*collect_le)(const float *v, int n, float limit, int *out) = nullptr;
};

// The kernels for p_isa; kAuto or an unsupported request resolves to the best supported set.
const Kernels &GetKernels(Isa p_isa);

namespace scalar
{
float L2(const float *a, const float *b, std::size_t n);
float Dot(const float *a, const float *b, std::size_t n);
void BlockSums(const std::uint8_t *block, const std::uint8_t *nib, const std::uint8_t *nib512, int bytes, std::uint16_t *out);
int CollectLE(const float *v, int n, float limit, int *out);
} // namespace scalar

#if defined(__x86_64__) || defined(_M_X64)
namespace x86
{
float L2Avx2(const float *a, const float *b, std::size_t n);
float DotAvx2(const float *a, const float *b, std::size_t n);
void BlockSumsAvx2(const std::uint8_t *block, const std::uint8_t *nib, const std::uint8_t *nib512, int bytes, std::uint16_t *out);
float L2Avx512(const float *a, const float *b, std::size_t n);
float DotAvx512(const float *a, const float *b, std::size_t n);
void BlockSumsAvx512(const std::uint8_t *block, const std::uint8_t *nib, const std::uint8_t *nib512, int bytes, std::uint16_t *out);
int CollectLEAvx512(const float *v, int n, float limit, int *out);
} // namespace x86
#endif

#if defined(__aarch64__)
namespace neon
{
float L2(const float *a, const float *b, std::size_t n);
float Dot(const float *a, const float *b, std::size_t n);
void BlockSums(const std::uint8_t *block, const std::uint8_t *nib, const std::uint8_t *nib512, int bytes, std::uint16_t *out);
} // namespace neon
#endif

} // namespace reflexdb::simd
