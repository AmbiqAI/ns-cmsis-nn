/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 *
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 *
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        arm_nn_exp_flt.h
 * Description:  Scalar and Helium bodies of the float exponential kernels
 *
 * $Date:        26 October 2026
 * $Revision:    V.1.0.0
 *
 * Target :  Arm(R) M-Profile Architecture
 * -------------------------------------------------------------------- */

#ifndef ARM_NN_EXP_FLT_H
#define ARM_NN_EXP_FLT_H

#include "arm_nnsupportfunctions.h"

#include <math.h>
#include <string.h>

#if ARM_NN_ENABLE_F32

/*
 * exp(x) in float32 for arm_nn_exp_f32 and the RBF kernel.
 *
 * Results, by input:
 *
 *   x NaN             x with the quiet bit set, sign and payload kept
 *   x < -103.97f      +0 (-inf included)
 *   x > 88.7228317f   +inf (0x42B17217 is the largest input with a finite result)
 *   otherwise         2^n * p(r)
 *
 * n = x log2(e) rounded half away from zero: fmaf adds +-0.5 in one rounding and the
 * cast truncates, whatever the rounding mode. r = x - n ln2 by Cody-Waite against a
 * two-part ln2 whose high part has nine trailing zero bits, so n * kLn2Hi is exact;
 * |r| <= 0.35. p is a degree-6 minimax polynomial in Horner form, fmaf at every step,
 * with its constant and linear terms 1, so exp(0) is exactly 1.
 *
 * Every classification is on the integer bit pattern, so -ffinite-math-only cannot
 * fold it and FPSCR.DN cannot change a NaN's payload. The rounding term +-0.5 is the
 * input's sign bit on the bits of 0.5, with no float compare; -0 takes -0.5, and n is
 * 0 as for +0.
 *
 * The scaling by 2^n holds its bits by construction, whatever the optimisation level
 * or the contraction setting: n is in [-150, 128], so 2^n is not always a float32 and
 * the scaling takes two factors, 2^(n/2) and 2^(n - n/2). Written as two float
 * products, (p * 2^(n/2)) * 2^(n - n/2), a compiler allowed to reassociate (-ffast-math)
 * may evaluate p * (2^(n/2) * 2^(n - n/2)), whose inner product overflows at n = 128
 * and underflows at n = -150. Here the first, exact step is an integer add of n/2 to p's
 * exponent field -- p * 2^(n/2) is a normal float for every n reached, since p is in
 * [0.70, 1.42] and n/2 in [-75, 64] -- and the only float operation left is one
 * multiply by the normal 2^(n - n/2). Nothing remains for an optimiser to reorder, and
 * the result, subnormal or not, is rounded once. The shift is of the uint32_t cast,
 * so a negative n/2 wraps to the same bits without the undefined left shift of a
 * negative int.
 *
 * Accuracy, measured on the host over all 4 278 190 082 non-NaN float32 inputs against
 * libm's exp of the input widened to double, the worst inputs confirmed in the 60-digit
 * decimal arithmetic of Tests/UnitTest/TestCases/generate_exp_flt_data.py: a normal
 * result is at most 1.088026 ulp from exp(x) (x = 0x40A66AB3, 5.20052481), a subnormal
 * one at most 0.928864 of a step of 2^-149 (x = 0xC2AF5C3C, -87.6801453), every
 * finite result is within 2^-149 + 2.5e-7 * exp(x), and every +inf is at an x whose
 * exp(x) is at or above 2^128 - 2^103, where float32 rounding overflows. The body
 * was built with Apple clang 21 for arm64 at -O2 and at -O3 -ffast-math; the two
 * builds return the same bits on all 2^32 inputs. arm_nn_exp_f32's header states the
 * figures in full.
 *
 * FPSCR: the rounding mode is neither set nor read; a subnormal result follows FZ
 * (with FZ set it is +0); a subnormal input reads as zero under FZ, and its result is
 * 1.0f either way. The cumulative exception flags are not part of the contract: an
 * exponential raises inexact, overflow and underflow by nature.
 */
__STATIC_FORCEINLINE uint32_t arm_nn_exp_bits_f32(float32_t value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

__STATIC_FORCEINLINE float32_t arm_nn_exp_from_bits_f32(uint32_t bits)
{
    float32_t value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

    /** Bits of -103.97f: a negative input whose bits exceed this is below the zero threshold. */
    #define ARM_NN_EXP_F32_ZERO_BITS UINT32_C(0xC2CFF0A4)
    /** Bits of 88.7228317f: a positive input whose bits exceed this overflows. */
    #define ARM_NN_EXP_F32_INF_BITS UINT32_C(0x42B17217)

__STATIC_FORCEINLINE float32_t arm_nn_exp_scalar_f32(float32_t x)
{
    const float32_t log2e = 1.44269502f;
    const float32_t ln2_hi = 0.693145752f;
    const float32_t ln2_lo = 1.42860677e-06f;
    const float32_t c2 = 0.49999994f;
    const float32_t c3 = 0.166664213f;
    const float32_t c4 = 0.0416680574f;
    const float32_t c5 = 0.00837495551f;
    const float32_t c6 = 0.00138427224f;
    const uint32_t bits = arm_nn_exp_bits_f32(x);

    if ((bits & UINT32_C(0x7FFFFFFF)) > UINT32_C(0x7F800000))
    {
        return arm_nn_exp_from_bits_f32(bits | UINT32_C(0x00400000));
    }
    if (bits > ARM_NN_EXP_F32_ZERO_BITS)
    {
        return 0.0f;
    }
    if ((int32_t)bits > (int32_t)ARM_NN_EXP_F32_INF_BITS)
    {
        return arm_nn_exp_from_bits_f32(UINT32_C(0x7F800000));
    }

    const float32_t round_half = arm_nn_exp_from_bits_f32(UINT32_C(0x3F000000) | (bits & UINT32_C(0x80000000)));
    const int32_t n = (int32_t)fmaf(x, log2e, round_half);
    const float32_t nf = (float32_t)n;
    float32_t r = fmaf(nf, -ln2_hi, x);
    r = fmaf(nf, -ln2_lo, r);
    float32_t p = fmaf(c6, r, c5);
    p = fmaf(p, r, c4);
    p = fmaf(p, r, c3);
    p = fmaf(p, r, c2);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);

    const int32_t half = n / 2;
    const float32_t scaled = arm_nn_exp_from_bits_f32(arm_nn_exp_bits_f32(p) + ((uint32_t)half << 23));
    const float32_t second = arm_nn_exp_from_bits_f32((uint32_t)(n - half + 127) << 23);
    return scaled * second;
}

    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
        /** The Helium body below is compiled; arm_nn_exp_f32 and the RBF kernel use it. */
        #define ARM_NN_EXP_MVE_F32 1

/*
 * Four lanes of arm_nn_exp_scalar_f32, the same operation sequence per lane:
 *
 *   fmaf              VFMA, or VFMAS for p * r + c, one rounding per lane.
 *   (int32_t) cast    VCVT.S32.F32, which truncates as the cast does.
 *   (float32_t)n      VCVT.F32.S32, exact for every n reached.
 *   n / 2             C division truncates and an arithmetic shift floors, so the shift
 *                     is of n plus its sign bit: (n + ((uint32_t)n >> 31)) >> 1.
 *   2^k, p * 2^(n/2)  integer shifts and adds on the bit patterns, as the scalar body.
 *   the guards        integer compares on the input's bits, applied after the
 *                     arithmetic in the scalar body's precedence: under the zero
 *                     threshold +0, over the overflow threshold +inf, and NaN last, the
 *                     input with its quiet bit set. No float compare, so no compare can
 *                     read a NaN or a subnormal operand.
 *
 * A lane the guards replace (an infinity, x < -103.97f) computes saturated or wrapped
 * integers on the way and is discarded. The result is bit-identical to the scalar body
 * whenever that result is not subnormal. Helium flushes a subnormal result to +0
 * whatever FPSCR.FZ holds (measured on the Apollo510B), so the lanes whose
 * scalar result is below 2^-126, x in [-103.97f, -87.3366f), return +0 here.
 */
__STATIC_FORCEINLINE float32x4_t arm_nn_exp_mve_f32(float32x4_t x)
{
    const float32_t log2e = 1.44269502f;
    const float32_t ln2_hi = 0.693145752f;
    const float32_t ln2_lo = 1.42860677e-06f;
    const float32_t c2 = 0.49999994f;
    const float32_t c3 = 0.166664213f;
    const float32_t c4 = 0.0416680574f;
    const float32_t c5 = 0.00837495551f;
    const float32_t c6 = 0.00138427224f;
    const uint32x4_t bits = vreinterpretq_u32_f32(x);

    const uint32x4_t sign_bit = vandq_u32(bits, vdupq_n_u32(UINT32_C(0x80000000)));
    const float32x4_t round_half = vreinterpretq_f32_u32(vorrq_u32(sign_bit, vdupq_n_u32(UINT32_C(0x3F000000))));
    const int32x4_t n = vcvtq_s32_f32(vfmaq_n_f32(round_half, x, log2e));
    const float32x4_t nf = vcvtq_f32_s32(n);
    float32x4_t r = vfmaq_n_f32(x, nf, -ln2_hi);
    r = vfmaq_n_f32(r, nf, -ln2_lo);
    float32x4_t p = vfmasq_n_f32(r, vdupq_n_f32(c6), c5);
    p = vfmasq_n_f32(p, r, c4);
    p = vfmasq_n_f32(p, r, c3);
    p = vfmasq_n_f32(p, r, c2);
    p = vfmasq_n_f32(p, r, 1.0f);
    p = vfmasq_n_f32(p, r, 1.0f);

    const int32x4_t sign = vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(n), 31));
    const int32x4_t half = vshrq_n_s32(vaddq_s32(n, sign), 1);
    const float32x4_t scaled =
        vreinterpretq_f32_u32(vaddq_u32(vreinterpretq_u32_f32(p), vreinterpretq_u32_s32(vshlq_n_s32(half, 23))));
    const float32x4_t second = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_n_s32(vsubq_s32(n, half), 127), 23));
    uint32x4_t result = vreinterpretq_u32_f32(vmulq_f32(scaled, second));

    const mve_pred16_t under = vcmphiq_n_u32(bits, ARM_NN_EXP_F32_ZERO_BITS);
    const mve_pred16_t over = vcmpgtq_n_s32(vreinterpretq_s32_u32(bits), (int32_t)ARM_NN_EXP_F32_INF_BITS);
    const mve_pred16_t nan = vcmphiq_n_u32(vandq_u32(bits, vdupq_n_u32(UINT32_C(0x7FFFFFFF))), UINT32_C(0x7F800000));
    // Select the exceptional encodings as integers. LLVM with finite-math enabled
    // can discard a floating-point select whose selected value is infinity.
    result = vpselq_u32(vdupq_n_u32(0), result, under);
    result = vpselq_u32(vdupq_n_u32(UINT32_C(0x7F800000)), result, over);
    return vreinterpretq_f32_u32(vpselq_u32(vorrq_u32(bits, vdupq_n_u32(UINT32_C(0x00400000))), result, nan));
}
    #endif

#endif /* ARM_NN_ENABLE_F32 */

#endif /* ARM_NN_EXP_FLT_H */
