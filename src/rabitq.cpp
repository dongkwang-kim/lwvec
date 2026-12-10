#include "rabitq.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace reflexdb
{

// in-place, normalized fast Walsh-Hadamard transform of n = 2^k floats (orthogonal)
static void Fwht(float *p_x, std::uint32_t p_n)
{
    for (std::uint32_t h = 1; h < p_n; h <<= 1)
        for (std::uint32_t i = 0; i < p_n; i += h << 1)
            for (std::uint32_t j = i; j < i + h; j++)
            {
                const float a = p_x[j], b = p_x[j + h];
                p_x[j] = a + b;
                p_x[j + h] = a - b;
            }
    const float s = 1.0f / std::sqrt((float)p_n);
    for (std::uint32_t i = 0; i < p_n; i++) p_x[i] *= s;
}

void Rotator::Init(std::uint32_t p_dim, std::uint64_t p_seed)
{
    m_dim = p_dim;
    m_padded = (p_dim + 63) / 64 * 64;
    m_trunc = 1;
    while (m_trunc * 2 <= m_padded) m_trunc *= 2;
    m_signs.resize((std::size_t)kRounds * m_padded);
    std::mt19937_64 gen(p_seed);
    for (float &s : m_signs) s = (gen() & 1) ? 1.0f : -1.0f;
}

// Each step is orthogonal: sign flip, FWHT on a power-of-two window (alternately the first and the last m_trunc
// coordinates, which together cover all of them), and when the window is shorter than the vector a Kac step that
// mixes the two halves pairwise by a 45-degree rotation.
void Rotator::Apply(const float *p_x, float *p_out) const
{
    std::memcpy(p_out, p_x, sizeof(float) * m_dim);
    std::memset(p_out + m_dim, 0, sizeof(float) * (m_padded - m_dim));
    const float h = std::sqrt(0.5f);
    const std::uint32_t half = m_padded / 2;
    for (int r = 0; r < kRounds; r++)
    {
        const float *s = m_signs.data() + (std::size_t)r * m_padded;
        for (std::uint32_t i = 0; i < m_padded; i++) p_out[i] *= s[i];
        Fwht(p_out + ((r & 1) ? m_padded - m_trunc : 0), m_trunc);
        if (m_trunc != m_padded)
            for (std::uint32_t i = 0; i < half; i++)
            {
                const float a = p_out[i], b = p_out[i + half];
                p_out[i] = (a + b) * h;
                p_out[i + half] = (a - b) * h;
            }
    }
}

void RaBitQ::Init(std::uint32_t p_dim, std::uint64_t p_seed)
{
    m_rot.Init(p_dim, p_seed);
    m_sqrtP = std::sqrt((float)m_rot.Padded());
    m_invSqrtPm1 = 1.0f / std::sqrt((float)std::max<std::uint32_t>(m_rot.Padded() - 1, 1));
}

void RaBitQ::Encode(const float *p_x, const float *p_c, const float *p_crot, float *p_r2, float *p_g, float *p_fc,
                    std::uint8_t *p_sign, std::size_t p_step, float *p_work) const
{
    const std::uint32_t d = m_rot.Dim(), P = m_rot.Padded();
    float *res = p_work, *rot = p_work + P;
    double r2 = 0;
    for (std::uint32_t j = 0; j < d; j++)
    {
        res[j] = p_x[j] - p_c[j];
        r2 += (double)res[j] * res[j];
    }
    m_rot.Apply(res, rot);
    double l1 = 0, fc = 0;
    for (std::uint32_t b = 0; b < P / 8; b++)
    {
        std::uint8_t byte = 0;
        for (std::uint32_t k = 0; k < 8; k++)
        {
            const std::uint32_t j = b * 8 + k;
            if (rot[j] > 0) { byte |= (std::uint8_t)(1u << k); l1 += rot[j]; fc += p_crot[j]; }
            else { l1 -= rot[j]; fc -= p_crot[j]; }
        }
        p_sign[(std::size_t)b * p_step] = byte;
    }
    const float r = (float)std::sqrt(r2);
    *p_r2 = (float)r2;
    *p_fc = (float)fc;
    if (r < 1e-6f) { *p_g = 0.0f; return; } // x == c: the estimate is |q - c|^2
    float rho = (float)(l1 / ((double)m_sqrtP * r));
    rho = std::max(rho, 0.1f);
    *p_g = 2.0f * r / (m_sqrtP * rho);
}

void RaBitQ::Prepare(const float *p_q, Query *p_out) const
{
    const std::uint32_t P = m_rot.Padded(), bytes = P / 8;
    p_out->rot.resize(P);
    m_rot.Apply(p_q, p_out->rot.data());
    const float *qr = p_out->rot.data();
    // table of each nibble: value(v) = sum over its 4 coordinates of +-(Rq)_j; shifted to >= 0 and scaled to integers
    // small enough that the 16-bit sums of a whole code cannot overflow (at most 127 per table entry)
    float tab[2][16];
    std::vector<float> lo((std::size_t)bytes * 2);
    float range = 1e-20f;
    for (std::uint32_t b = 0; b < bytes; b++)
        for (int h = 0; h < 2; h++)
        {
            float mn = 0;
            for (int v = 0; v < 16; v++)
            {
                float s = 0;
                for (int k = 0; k < 4; k++) { const float x = qr[b * 8 + h * 4 + k]; s += ((v >> k) & 1) ? x : -x; }
                mn = (v == 0) ? s : std::min(mn, s);
                tab[h][v] = s;
            }
            lo[(std::size_t)b * 2 + h] = mn;
            for (int v = 0; v < 16; v++) range = std::max(range, tab[h][v] - mn);
        }
    const int maxq = (int)std::min<std::uint32_t>(127, 65535u / (2 * bytes));
    p_out->scale = range / (float)maxq;
    p_out->bias = 0;
    p_out->nib.assign((std::size_t)bytes * 64, 0);
    for (std::uint32_t b = 0; b < bytes; b++)
        for (int h = 0; h < 2; h++)
        {
            const float mn = lo[(std::size_t)b * 2 + h];
            p_out->bias += mn;
            std::uint8_t *o = p_out->nib.data() + (std::size_t)b * 64 + h * 32;
            for (int v = 0; v < 16; v++)
            {
                float s = 0;
                for (int k = 0; k < 4; k++) { const float x = qr[b * 8 + h * 4 + k]; s += ((v >> k) & 1) ? x : -x; }
                int q = (int)std::lround((s - mn) / p_out->scale);
                q = std::min(std::max(q, 0), maxq);
                o[v] = o[16 + v] = (std::uint8_t)q;
            }
        }
    const std::uint32_t pairs = bytes / 2;
    p_out->nib512.resize((std::size_t)pairs * 128);
    for (std::uint32_t p = 0; p < pairs; p++)
    {
        const std::uint8_t *a = p_out->nib.data() + (std::size_t)(2 * p) * 64, *b = a + 64;
        std::uint8_t *o = p_out->nib512.data() + (std::size_t)p * 128;
        std::memcpy(o, a, 32); std::memcpy(o + 32, b, 32); std::memcpy(o + 64, a + 32, 32); std::memcpy(o + 96, b + 32, 32);
    }
}

float RaBitQ::BarCoef(float p_r2, float p_g) const
{
    if (p_g <= 0.0f) return 0.0f;
    const float r = std::sqrt(p_r2);
    float rho = 2.0f * r / (m_sqrtP * p_g);
    rho = std::min(1.0f, std::max(0.1f, rho));
    return 2.0f * r * std::sqrt(1.0f - rho * rho) / rho * m_invSqrtPm1;
}

} // namespace reflexdb
