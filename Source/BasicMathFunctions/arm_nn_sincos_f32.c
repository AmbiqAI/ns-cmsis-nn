/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 */
/* Request the paired extension from newlib/glibc where their math header provides it. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

#if ARM_NN_ENABLE_F32
#include <math.h>

/* Split pi/2 for Cody-Waite reduction up to 256 radians. */
#define NEG_PIO2_HI (-0x1.921fb4p+0f)
#define NEG_PIO2_MID (-0x1.4442d2p-24f)
#define NEG_PIO2_LO 0x1.ee59dap-50f
#define INV_PIO2 0x1.45f306p-1f
#define LIMIT_BITS 0x43800000u /* 256 */
#define TINY_BITS 0x39800000u  /* 2^-12 */

/* FP32 coefficients interpolated at Chebyshev nodes in z = r*r on [0,(pi/4)^2].
 * sin(r) = r + r*z*S(z), cos(r) = 1 + z*C(z). */
#define S0 (-0x1.555556p-3f)
#define S1 0x1.11110ep-7f
#define S2 (-0x1.a013a8p-13f)
#define S3 0x1.6dbe08p-19f
#define C0 (-0x1p-1f)
#define C1 0x1.555556p-5f
#define C2 (-0x1.6c16bap-10f)
#define C3 0x1.a01298p-16f
#define C4 (-0x1.2474e2p-22f)

static inline void sincos_one(float x, float *sine, float *cosine)
{
    uint32_t bits;
    arm_nn_copy_word(&bits, &x);
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > LIMIT_BITS)
    {
        if (magnitude >= 0x7f800000u)
        {
            const uint32_t nan = 0x7fc00000u;
            arm_nn_copy_word(sine, &nan);
            arm_nn_copy_word(cosine, &nan);
            return;
        }
#if (defined(__NEWLIB__) && !defined(__PICOLIBC__) && defined(__GNU_VISIBLE) && __GNU_VISIBLE) ||                      \
    (defined(__GLIBC__) && defined(__USE_GNU))
        sincosf(x, sine, cosine);
#else
        /* ISO C fallback on other libms. */
        *sine = sinf(x);
        *cosine = cosf(x);
#endif
        return;
    }
    if (magnitude < TINY_BITS)
    {
        arm_nn_copy_word(sine, &bits);
        *cosine = 1.0f;
        return;
    }
    const float scaled = x * INV_PIO2;
    const int32_t quadrant = (int32_t)(scaled + copysignf(0.5f, scaled));
    const float q = (float)quadrant;
    float r = fmaf(q, NEG_PIO2_HI, x);
    r = fmaf(q, NEG_PIO2_MID, r);
    r = fmaf(q, NEG_PIO2_LO, r);
    const float z = r * r;
    const float sin_r = fmaf(r * z, fmaf(z, fmaf(z, fmaf(z, S3, S2), S1), S0), r);
    const float cos_r = fmaf(z, fmaf(z, fmaf(z, fmaf(z, fmaf(z, C4, C3), C2), C1), C0), 1.0f);
    const uint32_t n = (uint32_t)quadrant;
    const float sin_value = (n & 1u) ? cos_r : sin_r;
    const float cos_value = (n & 1u) ? sin_r : cos_r;
    uint32_t sin_bits, cos_bits;
    arm_nn_copy_word(&sin_bits, &sin_value);
    arm_nn_copy_word(&cos_bits, &cos_value);
    sin_bits ^= (n & 2u) << 30;
    cos_bits ^= ((n + 1u) & 2u) << 30;
    arm_nn_copy_word(sine, &sin_bits);
    arm_nn_copy_word(cosine, &cos_bits);
}

#if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
static inline float32x4_t polynomial_step(float32x4_t coefficient, float32x4_t z, float next)
{
    return vfmaq_f32(vdupq_n_f32(next), coefficient, z);
}

static __attribute__((noinline)) void sincos_mixed(const float *input, float *sine, float *cosine, int32_t count)
{
    for (int32_t i = 0; i < count; ++i)
        sincos_one(input[i], sine + i, cosine + i);
}

static inline void sincos_vector(const float *input, float *sine, float *cosine, int32_t count)
{
    const mve_pred16_t active = vctp32q(count);
    const float32x4_t x = vld1q_z_f32(input, active);
    const uint32x4_t magnitude = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7fffffffu));
    if (vmaxvq_u32(0, magnitude) > LIMIT_BITS)
    {
        sincos_mixed(input, sine, cosine, count);
        return;
    }
    const int32x4_t quadrant = vcvtnq_s32_f32(vmulq_n_f32(x, INV_PIO2));
    const float32x4_t q = vcvtq_f32_s32(quadrant);
    float32x4_t r = vfmaq_n_f32(x, q, NEG_PIO2_HI);
    r = vfmaq_n_f32(r, q, NEG_PIO2_MID);
    r = vfmaq_n_f32(r, q, NEG_PIO2_LO);
    const float32x4_t z = vmulq_f32(r, r);
    float32x4_t s = polynomial_step(vdupq_n_f32(S3), z, S2);
    s = polynomial_step(polynomial_step(s, z, S1), z, S0);
    s = vfmaq_f32(r, vmulq_f32(r, z), s);
    float32x4_t c = polynomial_step(vdupq_n_f32(C4), z, C3);
    c = polynomial_step(polynomial_step(c, z, C2), z, C1);
    c = polynomial_step(polynomial_step(c, z, C0), z, 1.0f);

    /* Odd quadrants swap the polynomials. Bit 1 of n and n+1 gives each sign. */
    const uint32x4_t n = vreinterpretq_u32_s32(quadrant);
    const mve_pred16_t even = vcmpeqq_n_u32(vandq_u32(n, vdupq_n_u32(1)), 0);
    const uint32x4_t sin_sign = vshlq_n_u32(vandq_u32(n, vdupq_n_u32(2)), 30);
    const uint32x4_t cos_sign = vshlq_n_u32(vandq_u32(vaddq_n_u32(n, 1), vdupq_n_u32(2)), 30);
    const float32x4_t sin_value =
        vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vpselq_f32(s, c, even)), sin_sign));
    const float32x4_t cos_value =
        vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vpselq_f32(c, s, even)), cos_sign));
    const mve_pred16_t tiny = vcmpgtq_s32(vdupq_n_s32(TINY_BITS), vreinterpretq_s32_u32(magnitude));
    vstrwq_p_f32(sine, vpselq_f32(x, sin_value, tiny), active);
    vstrwq_p_f32(cosine, vpselq_f32(vdupq_n_f32(1.0f), cos_value, tiny), active);
}
#endif

arm_cmsis_nn_status arm_nn_sincos_f32(const float32_t *input, float32_t *sine, float32_t *cosine, int32_t block_size)
{
    if (!input || !sine || !cosine || sine == cosine || block_size <= 0 ||
        block_size > INT32_MAX / (int32_t)sizeof(float32_t))
        return ARM_CMSIS_NN_ARG_ERROR;

#if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
    for (int32_t i = 0; i < block_size; i += 4)
    {
        const int32_t remaining = block_size - i;
        sincos_vector(input + i, sine + i, cosine + i, remaining < 4 ? remaining : 4);
    }
#else
    for (int32_t i = 0; i < block_size; ++i)
        sincos_one(input[i], sine + i, cosine + i);
#endif
    return ARM_CMSIS_NN_SUCCESS;
}
#endif
