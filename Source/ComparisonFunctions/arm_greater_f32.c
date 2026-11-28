/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 */

#include "Internal/arm_nn_broadcast_walk.h"
#include "Internal/arm_nn_fp_control.h"
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

#if ARM_NN_ENABLE_F32
static inline uint32_t load_bits(const float32_t *input)
{
    uint32_t bits;
    arm_nn_copy_word(&bits, input);
    return bits;
}

/* Map signed zeros to the same key and preserve binary32 order for non-NaNs. */
static inline uint32_t order_key(uint32_t bits) { return bits >= 0x80000000u ? 0u - bits : bits ^ 0x80000000u; }

static __attribute__((noinline)) void
compare_storage(const float32_t *a, const float32_t *b, bool *out, int32_t count, int32_t step_a, int32_t step_b)
{
    for (int32_t i = 0; i < count; ++i)
    {
        const uint32_t x = load_bits(a + i * step_a);
        const uint32_t y = load_bits(b + i * step_b);
        out[i] = (x & 0x7fffffffu) <= 0x7f800000u && (y & 0x7fffffffu) <= 0x7f800000u && order_key(x) > order_key(y);
    }
}

    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
/* Return one for encodings in the unsigned interval [first, first + width]. */
__STATIC_FORCEINLINE uint32x4_t interval_mask(uint32x4_t bits, uint32_t first, uint32_t width)
{
    const mve_pred16_t outside = vcmphiq_n_u32(vsubq_n_u32(bits, first), width);
    return vpselq(vdupq_n_u32(0), vdupq_n_u32(1), outside);
}

/* Flushing a subnormal lane cannot change its order against a normal or infinite
 * scalar. An ordered hardware comparison suffices for that entire span. */
__STATIC_FORCEINLINE void
compare_threshold(const float32_t *input, const float32_t *threshold, bool *out, int32_t count, bool less)
{
    const uint32_t bits = load_bits(threshold);
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude >= 0x00800000u && magnitude <= 0x7f800000u)
    {
        const float32x4_t scalar = vdupq_n_f32(*threshold);
        for (int32_t i = 0; i < count; i += 4)
        {
            const mve_pred16_t p = vctp32q(count - i);
            const float32x4_t x = vld1q_z_f32(input + i, p);
            const mve_pred16_t match = less ? vcmpgtq_f32(scalar, x) : vcmpgtq_f32(x, scalar);
            vstrbq_p_u32((uint8_t *)out + i, vpselq(vdupq_n_u32(1), vdupq_n_u32(0), match), p);
        }
        return;
    }
    if (magnitude == 0)
    {
        /* Each sign's nonzero values, including infinity, occupy one raw interval. */
        const uint32_t first = less ? 0x80000001u : 1u;
        int32_t i = 0;
        /* Interleave independent vector comparisons on M55. */
        #if defined(__clang__)
            #pragma clang loop unroll_count(4)
        #endif
        for (; i <= count - 4; i += 4)
        {
            const uint32x4_t x = vreinterpretq_u32_f32(vld1q_f32(input + i));
            vstrbq_u32((uint8_t *)out + i, interval_mask(x, first, 0x7f7fffffu));
        }
        if (i < count)
        {
            const mve_pred16_t p = vctp32q(count - i);
            const uint32x4_t x = arm_nn_mve_load_word_bits(input + i, p);
            vstrbq_p_u32((uint8_t *)out + i, interval_mask(x, first, 0x7f7fffffu), p);
        }
        return;
    }
    if (magnitude > 0x7f800000u)
    {
        memset(out, 0, (size_t)count * sizeof(*out));
        return;
    }
    /* A nonzero subnormal splits the ordered encodings at one point. Bound
     * the opposite end at infinity to exclude NaNs on either side. */
    const uint32_t key = bits ^ ((0u - (bits >> 31)) | 0x80000000u);
    const uint32_t first = less ? 0x007fffffu : key + 1;
    const uint32_t width = (less ? key - 1 : 0xff800000u) - first;
    for (int32_t i = 0; i < count; i += 4)
    {
        const mve_pred16_t p = vctp32q(count - i);
        const uint32x4_t x = arm_nn_mve_load_word_bits(input + i, p);
        const uint32x4_t sign = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(x), 31));
        const uint32x4_t keys = veorq(x, vorrq_n_u32(sign, 0x80000000u));
        vstrbq_p_u32((uint8_t *)out + i, interval_mask(keys, first, width), p);
    }
}

__STATIC_FORCEINLINE uint32x4_t compare_four(const uint32x4_t x, const uint32x4_t y, bool *out, mve_pred16_t p)
{
    const mve_pred16_t gt = vcmpgtq_f32(vreinterpretq_f32_u32(x), vreinterpretq_f32_u32(y));
    const uint32x4_t mask = vpselq(vdupq_n_u32(1), vdupq_n_u32(0), gt);
    if (p == UINT16_MAX)
    {
        vstrbq_u32((uint8_t *)out, mask);
    }
    else
    {
        vstrbq_p_u32((uint8_t *)out, mask, p);
    }
    return vsubq_n_u32(vshlq_n_u32(vorrq(x, y), 1), 1);
}
    #elif defined(__ARM_FP) && (__ARM_FP & 4) && defined(__ARM_ARCH_7EM__) && (defined(__GNUC__) || defined(__clang__))
        #define ARM_NN_COMPARE_SCALAR_FPU 1
/* An equal VCMP result can hide differing subnormals when FPSCR.FZ is set.
 * Replay only that case using the original storage bits. A comparison with
 * either NaN reports unordered (N and Z both clear). */
static __attribute__((noinline)) bool compare_tie(float32_t a, float32_t b)
{
    return order_key(load_bits(&a)) > order_key(load_bits(&b));
}

static inline bool scalar_greater(float32_t a, float32_t b, bool repair_ties)
{
    /* Comparing b to a puts ordered b < a in N and equality in Z.
     * Read those bits directly to keep the same ordered test under fast-math. */
    uint32_t flags;
    __asm("vcmp.f32 %2, %1\n\tvmrs %0, fpscr" : "=r"(flags) : "t"(a), "t"(b));
    if (repair_ties && __builtin_expect((flags & (1u << 30)) != 0, false))
    {
        return load_bits(&a) != load_bits(&b) && compare_tie(a, b);
    }
    return (flags >> 31) != 0;
}

/* For a tiny nonzero threshold, sortable encodings form one inclusive
 * interval ending at the appropriate infinity. NaNs fall outside it. */
static inline uint32_t sortable_bits(uint32_t bits) { return bits ^ ((0u - (bits >> 31)) | 0x80000000u); }

static __attribute__((noinline)) void
compare_tiny_scalar(const float32_t *values, uint32_t threshold, bool *restrict out, int32_t count, bool less)
{
    if ((threshold << 1) == 0)
    {
        const uint32_t first = less ? 0x80000001u : 1u;
        for (int32_t i = 0; i < count; ++i)
        {
            out[i] = load_bits(values + i) - first < 0x7f800000u;
        }
        return;
    }

    const uint32_t low = less ? sortable_bits(0xff800000u) : sortable_bits(threshold) + 1;
    const uint32_t high = less ? sortable_bits(threshold) - 1 : sortable_bits(0x7f800000u);
    for (int32_t i = 0; i < count; ++i)
    {
        out[i] = sortable_bits(load_bits(values + i)) - low <= high - low;
    }
}

__STATIC_FORCEINLINE void compare_scalar_span(const float32_t *a,
                                              const float32_t *b,
                                              bool *restrict out,
                                              int32_t count,
                                              bool scalar_a,
                                              bool scalar_b,
                                              bool repair_ties)
{
    int32_t i = 0;
        #if defined(__ARM_FEATURE_UNALIGNED)
    /* Store four consecutive one-byte results together, including when the
     * public mask starts at a byte-aligned offset. */
    for (; i <= count - 4; i += 4)
    {
        bool group[4];
        for (int lane = 0; lane < 4; ++lane)
        {
            const float32_t x = a[scalar_a ? 0 : i + lane], y = b[scalar_b ? 0 : i + lane];
            group[lane] = scalar_greater(x, y, repair_ties);
        }
        __builtin_memcpy(out + i, group, sizeof(group));
    }
        #endif
    for (; i < count; ++i)
    {
        const float32_t x = a[scalar_a ? 0 : i], y = b[scalar_b ? 0 : i];
        out[i] = scalar_greater(x, y, repair_ties);
    }
}
    #endif
__STATIC_FORCEINLINE void
compare_span(const float32_t *a, const float32_t *b, bool *restrict out, int32_t count, bool scalar_a, bool scalar_b)
{
    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
    if (scalar_a || scalar_b)
    {
        compare_threshold(scalar_a ? b : a, scalar_a ? a : b, out, count, scalar_a);
        return;
    }
    uint32x4_t smallest = vdupq_n_u32(UINT32_MAX);
    int32_t i = 0;
        #if defined(__clang__)
            #pragma clang loop unroll_count(4)
        #endif
    for (; i <= count - 4; i += 4)
    {
        const uint32x4_t x = vreinterpretq_u32_f32(vld1q_f32(a + i));
        const uint32x4_t y = vreinterpretq_u32_f32(vld1q_f32(b + i));
        smallest = vminq(smallest, compare_four(x, y, out + i, 0xffff));
    }
    if (i < count)
    {
        const mve_pred16_t p = vctp32q(count - i);
        const uint32x4_t x = arm_nn_mve_load_word_bits(a + i, p);
        const uint32x4_t y = arm_nn_mve_load_word_bits(b + i, p);
        smallest = vminq_m(smallest, smallest, compare_four(x, y, out + i, p), p);
    }
    /* VCMP.GT is ordered. Flushing can change its result only when both
     * exponents are zero and at least one fraction is nonzero. OR keeps
     * those exponent bits together; shift drops the sign and subtracting
     * one excludes pairs of exact zeros from the replay. */
    if (vminvq(UINT32_MAX, smallest) >= 0x00ffffffu)
    {
        return;
    }
    #elif defined(ARM_NN_COMPARE_SCALAR_FPU)
    /* With a normal scalar threshold, flushing a subnormal on the other side
     * cannot change the order. The same is true for infinity and NaN. */
    const uint32_t fpscr = arm_nn_get_fp_control();
    if (!(fpscr & (1u << 24)) || (scalar_a && (load_bits(a) << 1) >= 0x01000000u) ||
        (scalar_b && (load_bits(b) << 1) >= 0x01000000u))
    {
        compare_scalar_span(a, b, out, count, scalar_a, scalar_b, false);
    }
    else if (scalar_a || scalar_b)
    {
        compare_tiny_scalar(scalar_a ? b : a, load_bits(scalar_a ? a : b), out, count, scalar_a);
    }
    else
    {
        #if defined(__ARM_FEATURE_UNALIGNED)
        /* Identical encodings are never greater. Clear equal trailing groups
         * before the FZ-aware loop, particularly useful for padded activations. */
        while (count >= 4)
        {
            const int32_t last = count - 1;
            if (load_bits(a + last) != load_bits(b + last) || load_bits(a + last - 1) != load_bits(b + last - 1) ||
                load_bits(a + last - 2) != load_bits(b + last - 2) ||
                load_bits(a + last - 3) != load_bits(b + last - 3))
            {
                break;
            }
            count -= 4;
            __builtin_memset(out + count, 0, 4 * sizeof(bool));
        }
        #endif
        compare_scalar_span(a, b, out, count, false, false, true);
    }
    return;
    #endif

    compare_storage(a, b, out, count, scalar_a ? 0 : 1, scalar_b ? 0 : 1);
}

/* The broadcast walker can visit a span from several geometry branches. Keep one
 * vector loop per operand layout, with the scalar choice constant in each. */
static __attribute__((noinline)) void compare_full(const float32_t *a, const float32_t *b, bool *out, int32_t count)
{
    compare_span(a, b, out, count, false, false);
}

static __attribute__((noinline)) void compare_scalar_a(const float32_t *a, const float32_t *b, bool *out, int32_t count)
{
    compare_span(a, b, out, count, true, false);
}

static __attribute__((noinline)) void compare_scalar_b(const float32_t *b, const float32_t *a, bool *out, int32_t count)
{
    compare_span(a, b, out, count, false, true);
}

arm_cmsis_nn_status arm_greater_f32(const float32_t *input_1,
                                    const cmsis_nn_dims *input_1_dims,
                                    const float32_t *input_2,
                                    const cmsis_nn_dims *input_2_dims,
                                    bool *output,
                                    const cmsis_nn_dims *output_dims)
{
    if (!input_1 || !input_2 || !output || !input_1_dims || !input_2_dims || !output_dims ||
        !arm_nn_broadcast_dims_valid(input_1_dims, input_2_dims, output_dims) ||
        !arm_nn_broadcast_bytes_fit(output_dims, sizeof(float32_t)))
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }
    ARM_NN_BROADCAST_WALK_NHWC(float32_t,
                               bool,
                               input_1,
                               input_1_dims,
                               input_2,
                               input_2_dims,
                               output,
                               output_dims,
                               compare_full,
                               compare_scalar_a,
                               compare_scalar_b);
    return ARM_CMSIS_NN_SUCCESS;
}
#endif
