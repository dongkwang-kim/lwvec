// 1-bit RaBitQ (Gao & Long, SIGMOD 2024) with FastScan-style lookup tables.
//
// Rotation: a random orthogonal map R on the dimension padded to a multiple of 64 (P), built from sign flips, fast
// Walsh-Hadamard transforms and Kac mixing steps (as in the RaBitQ library's FHT rotator): O(P log P) per vector,
// O(P) memory, instead of a dense P x P matrix.
//
// Code of x against a centre c (the centroid of x's partition):
//   res = x - c, r = |res|, rot = R res, bit_i = [rot_i > 0], s_i = +-1
//   rho = <s / sqrt(P), rot / r> = sum|rot_i| / (sqrt(P) r)               (cosine between code and residual)
//   fc  = sum_i s_i (R c)_i                                              (lets one query table serve every centre)
// For a query q with Rq:  S_q = sum_i s_i (Rq)_i, and RaBitQ's estimator of <res/r, q - c> is (S_q - fc) / (sqrt(P) rho):
//   |q - x|^2 ~= r^2 + |q - c|^2 - g (S_q - fc),   g = 2 r / (sqrt(P) rho)
// Error bar (confidence set by a multiplier eps):  |est - d^2| <~ eps * 2 r |q - c| sqrt(1 - rho^2) / (rho sqrt(P - 1)).
// Stored per entry: r^2, g, fc (3 floats) + P/8 bytes of signs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace reflexdb
{

class Rotator
{
  public:
    void Init(std::uint32_t p_dim, std::uint64_t p_seed);
    std::uint32_t Dim() const { return m_dim; }
    std::uint32_t Padded() const { return m_padded; }
    // out[0, Padded()) = R (x padded with zeros); x has Dim() floats
    void Apply(const float *p_x, float *p_out) const;
    std::size_t MemoryBytes() const { return m_signs.size() * sizeof(float); }

  private:
    static constexpr int kRounds = 4;
    std::uint32_t m_dim = 0, m_padded = 0, m_trunc = 0;
    std::vector<float> m_signs; // kRounds x padded, +-1
};

class RaBitQ
{
  public:
    void Init(std::uint32_t p_dim, std::uint64_t p_seed);
    std::uint32_t Dim() const { return m_rot.Dim(); }
    std::uint32_t Padded() const { return m_rot.Padded(); }
    std::uint32_t Bytes() const { return m_rot.Padded() / 8; }
    const Rotator &Rot() const { return m_rot; }

    // Encode x against centre c (crot = R c). Sign byte i is written to p_sign[i * p_step] (p_step = 32 in the block
    // layout of a partition). p_work: 2 * Padded() floats.
    void Encode(const float *p_x, const float *p_c, const float *p_crot, float *p_r2, float *p_g, float *p_fc,
                std::uint8_t *p_sign, std::size_t p_step, float *p_work) const;

    struct Query
    {
        std::vector<float> rot;           // R q (Padded floats)
        std::vector<std::uint8_t> nib;    // Bytes x 64 (see simd.h)
        std::vector<std::uint8_t> nib512; // Bytes / 2 x 128
        float scale = 1, bias = 0;        // S_q ~= bias + scale * (integer table sum)
    };
    void Prepare(const float *p_q, Query *p_out) const;

    // error bar per unit of |q - c| for confidence 1, from the stored r^2 and g
    float BarCoef(float p_r2, float p_g) const;

  private:
    Rotator m_rot;
    float m_sqrtP = 1, m_invSqrtPm1 = 1;
};

} // namespace reflexdb
