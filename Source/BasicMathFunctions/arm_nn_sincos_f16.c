/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 */
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

#if ARM_NN_ENABLE_F16
    #include <math.h>

    /* All finite half inputs fit this two-term FP32 reduction (|quadrant| <= 41701). */
    #define INV_PIO2 0x1.45f306p-1f
    #define NEG_PIO2_HI (-0x1.921fb4p+0f)
    #define NEG_PIO2_LO (-0x1.4442d2p-24f)

static inline uint16_t half_bits(float16_t value)
{
    uint16_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static void sincos_scalar(const float16_t *input, float16_t *sine, float16_t *cosine, int32_t count)
{
    for (int32_t i = 0; i < count; ++i)
    {
        const uint16_t bits = half_bits(input[i]);
        const uint16_t magnitude = bits & 0x7fffu;
        uint16_t s, c;
        if (magnitude < 0x2400u) /* |x| < 2^-6 rounds to (x, 1), including signed subnormals. */
        {
            s = bits;
            c = 0x3c00u;
        }
        else if (magnitude >= 0x7c00u)
        {
            s = c = 0x7e00u;
        }
        else
        {
            const float x = fabsf((float)input[i]);
            const int32_t q = (int32_t)(x * INV_PIO2 + 0.5f);
            float r = fmaf((float)q, NEG_PIO2_HI, x);
            r = fmaf((float)q, NEG_PIO2_LO, r);
            const float z = r * r;
            const float sin_r = fmaf(r * z, fmaf(z, fmaf(z, -1.f / 5040, 1.f / 120), -1.f / 6), r);
            const float cos_r = fmaf(z, fmaf(z, fmaf(z, -1.f / 720, 1.f / 24), -0.5f), 1.f);
            /* For a subnormal remainder, sin(r) rounds to r. Encode in units of 2^-24
             * without a narrowing instruction, which may flush the result under FZ16. */
            uint16_t a = half_bits((float16_t)sin_r);
            if (fabsf(r) < 0x1p-14f)
            {
                a = (uint16_t)(fabsf(r) * 0x1p24f + 0.5f);
                if (r < 0.0f)
                    a |= 0x8000u;
            }
            const uint16_t b = half_bits((float16_t)cos_r);
            s = (q & 1) ? b : a;
            c = (q & 1) ? a : b;
            s ^= (((uint32_t)q & 2u) << 14) ^ (bits & 0x8000u);
            c ^= (((uint32_t)q + 1u) & 2u) << 14;
        }
        memcpy(sine + i, &s, sizeof(s));
        memcpy(cosine + i, &c, sizeof(c));
    }
}

    #if defined(ARM_MATH_MVE_FLOAT16) && !defined(ARM_MATH_AUTOVECTORIZE)
static inline float32x4_t reduce_angle(float32x4_t x, uint32x4_t *quadrant)
{
    const int32x4_t n = vcvtnq_s32_f32(vmulq_n_f32(x, INV_PIO2));
    *quadrant = vreinterpretq_u32_s32(n);
    const float32x4_t q = vcvtq_f32_s32(n);
    return vfmaq_n_f32(vfmaq_n_f32(x, q, NEG_PIO2_HI), q, NEG_PIO2_LO);
}

static inline void sincos_vector(const float16_t *input, float16_t *sine, float16_t *cosine, int32_t count)
{
    const mve_pred16_t active = vctp16q(count);
    const float16x8_t x = vld1q_z_f16(input, active);
    const uint16x8_t bits = vreinterpretq_u16_f16(x);
    const uint16x8_t magnitude = vandq_u16(bits, vdupq_n_u16(0x7fffu));
    if (vcmpgeq_n_s16(vreinterpretq_s16_u16(magnitude), 0x7c00u))
    {
        sincos_scalar(input, sine, cosine, count);
        return;
    }
    const float16x8_t absolute = vreinterpretq_f16_u16(magnitude);
    uint32x4_t even_q, odd_q;
    const float32x4_t even_r = reduce_angle(arm_nn_vcvtbq_f32_f16(absolute), &even_q);
    const float32x4_t odd_r = reduce_angle(arm_nn_vcvttq_f32_f16(absolute), &odd_q);
    const float16x8_t r = arm_nn_vcvttq_f16_f32(arm_nn_vcvtbq_f16_f32(vdupq_n_f16(0), even_r), odd_r);
    const uint16x8_t abs_r = vandq_u16(vreinterpretq_u16_f16(r), vdupq_n_u16(0x7fffu));
    if (vcmpltq_n_s16(vreinterpretq_s16_u16(abs_r), 0x0400u) & vcmpgeq_n_s16(vreinterpretq_s16_u16(magnitude), 0x0400u))
    {
        sincos_scalar(input, sine, cosine, count);
        return;
    }
    const uint16x8_t q = vmovntq_u32(vmovnbq_u32(vdupq_n_u16(0), even_q), odd_q);
    const float16x8_t z = vmulq_f16(r, r);
    float16x8_t s = vfmaq_n_f16(vdupq_n_f16(1.f / 120), z, -1.f / 5040);
    s = vfmaq_f16(vdupq_n_f16(-1.f / 6), z, s);
    s = vfmaq_f16(r, vmulq_f16(r, z), s);
    float16x8_t c = vfmaq_n_f16(vdupq_n_f16(1.f / 24), z, -1.f / 720);
    c = vfmaq_f16(vdupq_n_f16(-0.5f), z, c);
    c = vfmaq_f16(vdupq_n_f16(1), z, c);

    const mve_pred16_t even = vcmpeqq_n_u16(vandq_u16(q, vdupq_n_u16(1)), 0);
    const uint16x8_t sin_sign = veorq_u16(vandq_u16(bits, vdupq_n_u16(0x8000u)), vshlq_n_u16(q, 14));
    const uint16x8_t cos_sign = vshlq_n_u16(vaddq_n_u16(q, 1), 14);
    uint16x8_t a = veorq_u16(vreinterpretq_u16_f16(vpselq_f16(s, c, even)), vandq_u16(sin_sign, vdupq_n_u16(0x8000u)));
    uint16x8_t b = veorq_u16(vreinterpretq_u16_f16(vpselq_f16(c, s, even)), vandq_u16(cos_sign, vdupq_n_u16(0x8000u)));
    const mve_pred16_t tiny = vcmpltq_n_s16(vreinterpretq_s16_u16(magnitude), 0x2400u);
    vstrhq_p_f16(sine, vreinterpretq_f16_u16(vpselq_u16(bits, a, tiny)), active);
    vstrhq_p_f16(cosine, vreinterpretq_f16_u16(vpselq_u16(vdupq_n_u16(0x3c00u), b, tiny)), active);
}
    #endif

arm_cmsis_nn_status arm_nn_sincos_f16(const float16_t *input, float16_t *sine, float16_t *cosine, int32_t block_size)
{
    if (!input || !sine || !cosine || sine == cosine || block_size < 1 ||
        block_size > INT32_MAX / (int32_t)sizeof(float16_t))
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }
    #if defined(ARM_MATH_MVE_FLOAT16) && !defined(ARM_MATH_AUTOVECTORIZE)
    for (int32_t i = 0; i < block_size; i += 8)
    {
        const int32_t remaining = block_size - i;
        sincos_vector(input + i, sine + i, cosine + i, remaining < 8 ? remaining : 8);
    }
    #else
    sincos_scalar(input, sine, cosine, block_size);
    #endif
    return ARM_CMSIS_NN_SUCCESS;
}
#endif
