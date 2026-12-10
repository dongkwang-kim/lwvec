// AArch64 NEON kernels (Advanced SIMD is mandatory on AArch64, so no target attribute is needed).
// Self-contained on purpose (only <arm_neon.h> and the C fixed-width headers, declarations as in simd.h), so the file
// also compiles freestanding for a cross check without an AArch64 sysroot:
//   clang++ --target=aarch64-linux-gnu -ffreestanding -fsyntax-only src/simd_neon.cpp
#if defined(__aarch64__)

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>


namespace reflexdb::simd::neon
{

float L2(const float *a, const float *b, size_t n)
{
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i));
        const float32x4_t d1 = vsubq_f32(vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        const float32x4_t d2 = vsubq_f32(vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        const float32x4_t d3 = vsubq_f32(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
        s0 = vfmaq_f32(s0, d0, d0); s1 = vfmaq_f32(s1, d1, d1); s2 = vfmaq_f32(s2, d2, d2); s3 = vfmaq_f32(s3, d3, d3);
    }
    for (; i + 4 <= n; i += 4) { const float32x4_t d = vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i)); s0 = vfmaq_f32(s0, d, d); }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) { const float d = a[i] - b[i]; s += d * d; }
    return s;
}

float Dot(const float *a, const float *b, size_t n)
{
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 16 <= n; i += 16)
    {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= n; i += 4) s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

// One code byte of the 32 codes per step: TBL looks up 16 codes per instruction; sums widen into four u16 x 8.
void BlockSums(const uint8_t *block, const uint8_t *nib, const uint8_t *, int bytes, uint16_t *out)
{
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    uint16x8_t a0 = vdupq_n_u16(0), a1 = vdupq_n_u16(0), a2 = vdupq_n_u16(0), a3 = vdupq_n_u16(0);
    for (int i = 0; i < bytes; i++, block += 32, nib += 64)
    {
        const uint8x16_t tlo = vld1q_u8(nib), thi = vld1q_u8(nib + 32);
        const uint8x16_t v0 = vld1q_u8(block), v1 = vld1q_u8(block + 16);
        const uint8x16_t r0 = vaddq_u8(vqtbl1q_u8(tlo, vandq_u8(v0, m4)), vqtbl1q_u8(thi, vshrq_n_u8(v0, 4)));
        const uint8x16_t r1 = vaddq_u8(vqtbl1q_u8(tlo, vandq_u8(v1, m4)), vqtbl1q_u8(thi, vshrq_n_u8(v1, 4)));
        a0 = vaddw_u8(a0, vget_low_u8(r0)); a1 = vaddw_high_u8(a1, r0);
        a2 = vaddw_u8(a2, vget_low_u8(r1)); a3 = vaddw_high_u8(a3, r1);
    }
    vst1q_u16(out, a0); vst1q_u16(out + 8, a1); vst1q_u16(out + 16, a2); vst1q_u16(out + 24, a3);
}

} // namespace reflexdb::simd::neon

#endif
