/*
 * SPDX-FileCopyrightText: Copyright 2010-2024, 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-FileCopyrightText: Copyright 2024-2026 Ambiq <opensource@ambiq.com>
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        arm_nnsupportfunctions.h
 * Description:  Public header file of support functions for CMSIS NN Library
 *
 * $Date:        8 October 2026
 * $Revision:    V.22.12.0
 *
 * Target :  Arm(R) M-Profile Architecture
 * -------------------------------------------------------------------- */

#ifndef ARM_NNSUPPORTFUNCTIONS_H
#define ARM_NNSUPPORTFUNCTIONS_H

#include "Internal/arm_nn_compiler.h"
#include "arm_nn_math_types.h"
#include "arm_nn_types.h"

#include <math.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define USE_FAST_DW_CONV_S16_FUNCTION(dw_conv_params, filter_dims, input_dims, output_dims)                            \
    (dw_conv_params->ch_mult == 1 &&                                                                                   \
     arm_nn_dw_conv_opt_dilation_supported(dw_conv_params, input_dims, filter_dims, output_dims) &&                    \
     (int64_t)filter_dims->w * filter_dims->h < 512)

#define LEFT_SHIFT(_shift) (_shift > 0 ? _shift : 0)
#define RIGHT_SHIFT(_shift) (_shift > 0 ? 0 : -_shift)
#define MASK_IF_ZERO(x) (x) == 0 ? ~0 : 0
#define MASK_IF_NON_ZERO(x) (x) != 0 ? ~0 : 0
#define SELECT_USING_MASK(mask, a, b) ((mask) & (a)) ^ (~(mask) & (b))

/* Namespaced: bare MAX/MIN/CLAMP collided with consumer macros, e.g. Zephyr's (helia-aot#305). */
#define ARM_NN_MAX(A, B) ((A) > (B) ? (A) : (B))
#define ARM_NN_MIN(A, B) ((A) < (B) ? (A) : (B))
#define ARM_NN_CLAMP(x, h, l) ARM_NN_MAX(ARM_NN_MIN((x), (h)), (l))

/*
 * Work around GCC PR target/118460: arm-none-eabi-gcc 14.x (and FSF 15.x
 * releases predating the Nov 2025 backport, r15-10491/2) ICEs with
 *   error: unrecognizable insn: (set (reg:HF ...) (if_then_else:HF ...))
 *   during RTL pass: vregs
 * for any scalar _Float16 conditional select (ternary / MIN / MAX / CLAMP)
 * when scalar FP16 arithmetic is available (e.g. Cortex-M55 hard-float) at
 * -O1 or higher: the broken movhfcc expander emits a vsel-form if_then_else
 * that the backend's own recognizer rejects. Route scalar f16 min/max/clamp
 * through VMINNM.F16/VMAXNM.F16 inline assembly instead, which bypasses the
 * expander entirely and is the optimal codegen anyway.
 *
 * Version gate: 12.2/13.2/13.3 are clean, 14.2/14.3 ICE, and Arm GNU
 * Toolchain 15.2.Rel1 (build 20251203) is clean because it carries the
 * backport (r15-10491/2). FSF 15.1 and pre-backport 15.x builds still ICE,
 * so the gate deliberately stays at __GNUC__ < 16 rather than < 15: it is
 * conservative for fixed 15.x builds, where the asm path is still equal or
 * better codegen than the compiler's native vminnm/vmaxnm sequence.
 */
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14) && (__GNUC__ < 16) &&                                 \
    defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    #define ARM_NN_F16_CMOV_WORKAROUND 1
#endif

#if ARM_NN_ENABLE_F16
/**
 * @brief Minimum of two scalar f16 values.
 *
 * With ARM_NN_F16_CMOV_WORKAROUND this is IEEE 754 minNum via VMINNM.F16: a NaN operand is suppressed and the
 * non-NaN operand wins. The scalar fallback is ARM_NN_MIN, an ordered compare, so its NaN handling depends on
 * operand order: a NaN <code>b</code> is returned, a NaN <code>a</code> is not. Do not rely on NaN suppression
 * on non-MVE builds.
 *
 * @param[in]      a               First operand
 * @param[in]      b               Second operand
 * @return         The smaller of <code>a</code> and <code>b</code>
 */
__STATIC_FORCEINLINE _Float16 arm_nn_min_f16h(_Float16 a, _Float16 b)
{
    #if defined(ARM_NN_F16_CMOV_WORKAROUND)
    _Float16 r;
    __asm__("vminnm.f16 %0, %1, %2" : "=t"(r) : "t"(a), "t"(b));
    return r;
    #else
    return ARM_NN_MIN(a, b);
    #endif
}

/**
 * @brief Maximum of two scalar f16 values.
 *
 * With ARM_NN_F16_CMOV_WORKAROUND this is IEEE 754 maxNum via VMAXNM.F16: a NaN operand is suppressed and the
 * non-NaN operand wins. The scalar fallback is ARM_NN_MAX, an ordered compare, so its NaN handling depends on
 * operand order: a NaN <code>b</code> is returned, a NaN <code>a</code> is not. Do not rely on NaN suppression
 * on non-MVE builds.
 *
 * @param[in]      a               First operand
 * @param[in]      b               Second operand
 * @return         The larger of <code>a</code> and <code>b</code>
 */
__STATIC_FORCEINLINE _Float16 arm_nn_max_f16h(_Float16 a, _Float16 b)
{
    #if defined(ARM_NN_F16_CMOV_WORKAROUND)
    _Float16 r;
    __asm__("vmaxnm.f16 %0, %1, %2" : "=t"(r) : "t"(a), "t"(b));
    return r;
    #else
    return ARM_NN_MAX(a, b);
    #endif
}

/**
 * @brief Returns <code>x</code> when <code>x</code> is NaN, otherwise <code>y</code>.
 *
 * Both the NaN test and the select are
 * performed on the bit patterns: the test is (bits & 0x7FFF) > 0x7C00 (all-ones
 * exponent, non-zero mantissa), which is integer arithmetic that
 * -ffinite-math-only (implied by the shipped -Ofast) has no license to fold,
 * unlike the former floating-point self-compare `x != x` (#333 / #334); the
 * bit-pattern select neither expands to an HFmode conditional move (PR
 * target/118460) nor quiets/retags the NaN payload. This helper backs the f16
 * elementwise clamp and, via arm_nn_clamp_scalar_f16 /
 * arm_nn_clamp_propagate_nan_f16h, the other f16 scalar clamp users --
 * arm_svdf_f16, arm_max_pool_f16 / arm_avg_pool_f16, the packed f16 matmul
 * (arm_nn_mat_mult_nt_n_packed_f16), the scalar f16 RELU/RELU6/LEAKY_RELU
 * activation legs, and arm_nn_vector_clamp_f16's scalar leg
 * (conv/depthwise/transpose-conv f16, the 3x3 depthwise, and
 * arm_nn_maxpool1d_f16) -- so wherever that scalar clamp runs, a NaN passes
 * through it at every optimization level on the gated toolchains. That is a
 * guarantee about the clamp, not the whole kernel: which builds run the
 * scalar clamp, and whether a NaN survives the rest of the kernel to reach
 * it, is per kernel -- several of these callers clamp with vmaxnmq/vminnmq
 * on MVE builds (a NaN resolves to a bound there), and arm_max_pool_f16's
 * max reduction drops a NaN before the clamp. The kernels with a NaN @note
 * (svdf, max/avg pool, packed matmul, activation) state their exact scope
 * there; the arm_nn_vector_clamp_f16 family is covered by a test assertion
 * in the transpose-conv f16 suite rather than per-kernel notes. The cortex-m55 MVE RELU/RELU6 f16 legs
 * reach the same guarantee by the vector form of this idiom rather than by calling this helper: they
 * restore NaN lanes with arm_nn_max_propagate_nan_mve_f16 /
 * arm_nn_clamp_propagate_nan_mve_f16 (#382). The same idiom (bit-classified
 * select) appears in arm_prelu_f16, which does not call this helper.
 *
 * @param[in]      x               Value whose NaN-ness selects the result. Returned unchanged when it is NaN.
 * @param[in]      y               Value returned when <code>x</code> is not NaN
 * @return         <code>x</code> if <code>x</code> is NaN, otherwise <code>y</code>
 */
__STATIC_FORCEINLINE _Float16 arm_nn_propagate_nan_f16h(_Float16 x, _Float16 y)
{
    uint16_t x_bits, y_bits, r_bits;
    memcpy(&x_bits, &x, sizeof(x_bits));
    memcpy(&y_bits, &y, sizeof(y_bits));

    const uint16_t nan_mask = (uint16_t)(0U - (uint32_t)((x_bits & 0x7FFFu) > 0x7C00u));
    r_bits = (uint16_t)((x_bits & nan_mask) | (y_bits & (uint16_t)~nan_mask));

    _Float16 r;
    memcpy(&r, &r_bits, sizeof(r));
    return r;
}

/**
 * @brief Drop-in equivalent of ARM_NN_CLAMP(x, h, l) for scalar _Float16 operands.
 *
 * Includes the macro's NaN behaviour: ARM_NN_MIN(NaN, h) is h, so a NaN input resolves to
 * the high bound, exactly as the macro does. Use
 * arm_nn_clamp_propagate_nan_f16h() where TFLite NaN propagation is required.
 *
 * @param[in]      x               Value to clamp
 * @param[in]      h               Upper bound
 * @param[in]      l               Lower bound
 * @return         <code>x</code> clamped to [<code>l</code>, <code>h</code>]
 */
__STATIC_FORCEINLINE _Float16 arm_nn_clamp_f16h(_Float16 x, _Float16 h, _Float16 l)
{
    return arm_nn_max_f16h(arm_nn_min_f16h(x, h), l);
}

/**
 * @brief Scalar f16 clamp with TFLite NaN semantics: NaN passes through unchanged.
 *
 * Mirrors the MVE idiom in arm_nn_clamp_propagate_nan_mve_f16() (lower bound first, then
 * upper bound, then restore NaN lanes). The NaN restore in
 * arm_nn_propagate_nan_f16h() tests the integer bit pattern, so it holds at every
 * optimization level including the shipped -Ofast; see #333 / #334. Bounds are
 * assumed ordered (l <= h); inverted bounds are unspecified.
 *
 * @param[in]      x               Value to clamp
 * @param[in]      l               Lower bound
 * @param[in]      h               Upper bound
 * @return         <code>x</code> clamped to [<code>l</code>, <code>h</code>], or <code>x</code> itself when it is NaN
 */
__STATIC_FORCEINLINE _Float16 arm_nn_clamp_propagate_nan_f16h(_Float16 x, _Float16 l, _Float16 h)
{
    const _Float16 y = arm_nn_min_f16h(arm_nn_max_f16h(x, l), h);
    return arm_nn_propagate_nan_f16h(x, y);
}

/**
 * @brief Absolute value of a scalar f16 value.
 *
 * @param[in]      x               Input value
 * @return         |<code>x</code>|
 */
__STATIC_FORCEINLINE _Float16 arm_nn_abs_f16h(_Float16 x)
{
    #if defined(ARM_NN_F16_CMOV_WORKAROUND)
    _Float16 r;
    __asm__("vabs.f16 %0, %1" : "=t"(r) : "t"(x));
    return r;
    #else
    return (x < (_Float16)0.0f) ? -x : x;
    #endif
}
#endif /* ARM_NN_ENABLE_F16 */

#define ARM_NN_ROUND_UP(x, multiple) ((((x) + (multiple) - 1) / (multiple)) * (multiple))
#define REDUCE_MULTIPLIER(_mult) ((_mult < 0x7FFF0000) ? ((_mult + (1 << 15)) >> 16) : 0x7FFF)

// Number of channels processed in a block for DW Conv with Int8 weights(MVE)
// Requirement: Greater than 0 & less than 128
// This can be fine tuned to match number of input channels for best performance.
// A layer with lower number of channels than CH_IN_BLOCK_MVE will result in higher
// scratch buffer usage and a layer with higher number of channels than CH_IN_BLOCK_MVE
// will result in lower scratch buffer usage.
#define CH_IN_BLOCK_MVE (124)

// Widest s8 DW conv layer that arm_nn_depthwise_conv_s8_direct() takes. Past it the im2col copies are cheap per MAC
// and the channel path wins.
#define DW_DIRECT_MAX_CH (16)

// Number of channels processed in a block for DW Conv with Int4 weights(MVE)
// Requirement: See CH_IN_BLOCK_MVE.
// An additional requirement for this signed 4 variant is that it must be an even number.
#define S4_CH_IN_BLOCK_MVE (124)

// For input of int16 when number of columns are above this limit int64 accumulation is needed
// to not loose precision.
#define MAX_COL_COUNT (512)

// CMSIS-NN has two implementations of the transpose conv operator, selected depending on the number of input
// channels. This is based on heuristics and may be finetuned depending on other parameters of the operator
#define REVERSE_TCOL_EFFICIENT_THRESHOLD (16)

// Threshold for number of output channels that decide whether to convert a depthwise conv to a
// regular conv operation when number of input channels is one.
// Only applicable for processors with MVE extension.
#if ARM_NN_TOOLCHAIN_ARMCLANG
    #define CONVERT_DW_CONV_WITH_ONE_INPUT_CH_AND_OUTPUT_CH_ABOVE_THRESHOLD (8)
#else
    #define CONVERT_DW_CONV_WITH_ONE_INPUT_CH_AND_OUTPUT_CH_ABOVE_THRESHOLD (1)
#endif

// By default this will have no effect. During compilation this may be set to __restrict,
// which may be beneficial for performance. See README.md for more intformation.
#ifndef OPTIONAL_RESTRICT_KEYWORD
    #define OPTIONAL_RESTRICT_KEYWORD
#endif

/**
 * @brief Fold one dimension into a running buffer-size product, reporting overflow as -1.
 *
 * Buffer-size queries return an int32_t byte count, so the product of the dimensions they multiply
 * has to be rejected as soon as it cannot fit. Folding one factor at a time keeps the accumulator
 * bounded: an accumulator already known to be <= INT32_MAX times a factor <= INT32_MAX cannot
 * exceed about 2^62, so the int64_t accumulator itself never wraps. Chaining raw (int64_t) casts
 * across three or more int32_t dims does not have that property - 65536 * 65536 * 65536 * 65536 is
 * exactly 2^64 and folds back to 0, which would sail through a trailing "> INT32_MAX" test.
 *
 * @note  This is the -1 sentinel family, used by the s8/s16 integer buffer-size queries, by the eight SVDF
 *        staging queries (arm_svdf_{s8,state_s16_s8,f32,f16}_{input,output}_ctx_get_buffer_size) and by the
 *        s8/s16 LSTM temp-buffer queries and the GRU temp queries
 *        (arm_lstm_unidirectional_{s8,s16}_temp{1,2}_get_buffer_size,
 *        arm_gru_unidirectional_{f32,f16}_temp1_get_buffer_size). The four f32/f16 LSTM temp queries have no
 *        dimensions to fold (the buffers are unused) and answer -1 only for NULL params, 0 otherwise. It is not
 *        interchangeable with the arm_nn_checked_size_mul() / arm_nn_size_to_i32_or_zero() helpers in
 *        Source/NNSupportFunctions (shared header for the float sizers), which most f32 and f16 buffer-size
 *        queries use and which report an out-of-range size as 0. Mixing the two silently flips a sizer's
 *        out-of-range contract from "must never be used to size a buffer" to "you may pass { NULL, 0 }", so
 *        pick the one the surrounding family already uses.
 * @note  The split is per sizer, not per datatype. The four SVDF f32/f16 staging queries deliberately use this
 *        -1 family rather than the 0 one their neighbours use, because their kernels read ctx->size and a
 *        size of 0 opts out of the scratch-size check - so a 0-on-overflow answer fed back as
 *        { alloc(0), 0 } would disable the very check meant to catch it. Do not infer a sizer's sentinel from
 *        its datatype suffix.
 *
 * @param[in] acc     Running product, or -1 if an earlier fold already overflowed.
 * @param[in] factor  Next factor to fold in.
 * @return    acc * factor, or -1 if acc is already -1, factor is negative or out of int32_t range,
 *            or the product exceeds INT32_MAX.
 */
__STATIC_FORCEINLINE int64_t arm_nn_size_mul(const int64_t acc, const int64_t factor)
{
    if ((acc < 0) || (factor < 0) || (acc > INT32_MAX) || (factor > INT32_MAX))
    {
        return -1;
    }

    const int64_t product = acc * factor;

    return (product > INT32_MAX) ? -1 : product;
}

/**
 * @brief Add to a running buffer-size product, reporting overflow as -1.
 *
 * Companion to arm_nn_size_mul() for the sizers that append a fixed slack term.
 *
 * @note  Same sentinel caveat as arm_nn_size_mul() - see its note for the full split, including why the four SVDF
 *        f32/f16 staging queries use this -1 family rather than the 0-returning
 *        arm_nn_checked_size_mul() / arm_nn_size_to_i32_or_zero() family that most other float sizers use.
 *
 * @param[in] acc      Running product, or -1 if an earlier step already overflowed.
 * @param[in] addend   Value to add. Must be non-negative.
 * @return    acc + addend, or -1 if acc is already -1 or the sum exceeds INT32_MAX.
 */
__STATIC_FORCEINLINE int64_t arm_nn_size_add(const int64_t acc, const int64_t addend)
{
    if ((acc < 0) || (addend < 0))
    {
        return -1;
    }

    const int64_t sum = acc + addend;

    return (sum > INT32_MAX) ? -1 : sum;
}

/**
 * @brief Rolling scratch bytes shared by the s8 transpose entry and its buffer-size queries.
 * @param[in] params       Transpose convolution parameters.
 * @param[in] input_dims   Input dimensions.
 * @param[in] filter_dims  Filter dimensions.
 * @param[in] output_dims  Output dimensions.
 * @return Required bytes, or -1 if the rolling geometry or size is out of range.
 */
__STATIC_FORCEINLINE int32_t arm_nn_transpose_conv_s8_rolling_buffer_size(const cmsis_nn_transpose_conv_params *params,
                                                                          const cmsis_nn_dims *input_dims,
                                                                          const cmsis_nn_dims *filter_dims,
                                                                          const cmsis_nn_dims *output_dims)
{
    if (input_dims->w < 0 || output_dims->c < 0 || filter_dims->w < 0 || filter_dims->h < 0 || params->stride.w <= 0 ||
        params->stride.h <= 0)
    {
        return -1;
    }

    const int64_t row_span =
        ((int64_t)input_dims->w - 1) * params->stride.w + ARM_NN_MAX(filter_dims->w, params->stride.w);
    const int64_t row_elements = arm_nn_size_mul(row_span, output_dims->c);
    const int64_t buffer_elements = arm_nn_size_mul(row_elements, ARM_NN_MAX(filter_dims->h, params->stride.h));
    return (int32_t)arm_nn_size_mul(buffer_elements, sizeof(int32_t));
}

#if ARM_NN_FLOAT_API_ENABLED
    #include "arm_nnsupportfunctions_flt.h"
#endif

/**
 * @brief definition to pack four 8 bit values.
 *
 * Byte lanes are masked and shifted in uint32_t so a negative value never
 * feeds a signed left shift (UB); masking before the shift keeps the same
 * bits the old shift-then-mask form kept. Bit-identical for every input.
 * Deliberate divergence from upstream ARM-software/CMSIS-NN, which still
 * carries the signed-shift form -- do not paste the upstream text back on a
 * sync (issue #357).
 */
#define PACK_S8x4_32x1(v0, v1, v2, v3)                                                                                 \
    ((int32_t)((((uint32_t)(v0)) & 0xFFu) | ((((uint32_t)(v1)) & 0xFFu) << 8) | ((((uint32_t)(v2)) & 0xFFu) << 16) |   \
               ((((uint32_t)(v3)) & 0xFFu) << 24)))

/**
 * @brief definition to pack two 16 bit values.
 *
 * Same treatment: the high half is shifted in uint32_t, not int32_t, so a
 * negative v1 is defined; the low half keeps its mask. Bit-identical for
 * every input. Same deliberate upstream divergence as PACK_S8x4_32x1 above.
 */
#define PACK_Q15x2_32x1(v0, v1) ((int32_t)((((uint32_t)(v0)) & 0xFFFFu) | (((uint32_t)(v1)) << 16)))

/**
 * @defgroup groupSupport Private
 *
 * Internal Support functions. Not intended to be called direclty by a CMSIS-NN user.
 *
 */

/**
 * @brief Map an output index to the nearest input index for resize.
 * @param[in]  input_value         Output index (x or y).
 * @param[in]  input_size          Input size along the same axis.
 * @param[in]  scale               Precomputed scaling factor for the axis.
 * @param[in]  offset              Precomputed offset for the axis.
 * @param[in]  align_corners       If true, use align-corners scaling.
 * @param[in]  half_pixel_centers  If true, use half-pixel center offset.
 * @return     Nearest input index for the given output index.
 *
 * @details
 * This helper follows the TensorFlow Lite nearest-neighbor resize mapping rules.
 */
__STATIC_FORCEINLINE int32_t GetNearestNeighbor(const int input_value,
                                                const int32_t input_size,
                                                const float scale,
                                                const float offset,
                                                const bool align_corners,
                                                const bool half_pixel_centers)
{
#if defined(__clang__)
    /* Index selection needs the rounded float32 scale before multiplication.
     * Reassociating the division into this product can select a different pixel. */
    #pragma clang fp contract(off) reassociate(off)
#endif
    const float scaled = ((float)input_value + offset) * scale;
    int32_t output_value = align_corners ? (int32_t)roundf(scaled) : (int32_t)floorf(scaled);

    output_value = ARM_NN_MIN(output_value, input_size - 1);
    if (half_pixel_centers)
    {
        output_value = ARM_NN_MAX(0, output_value);
    }
    return output_value;
}

/**
 * @brief Whether every channel requantizes with a right shift only: each has a shift below 0, or a multiplier of 0.
 *        Plain C; it evaluates the same on every build. arm_nn_requantize_rshift_only() adds the build condition.
 *
 * @param[in]   multiplier   Per-channel multipliers
 * @param[in]   shift        Per-channel shifts
 * @param[in]   num_ch       Number of channels
 *
 * @return      1 when every channel qualifies, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_requantize_channels_rshift_only(const int32_t *multiplier,
                                                                    const int32_t *shift,
                                                                    const int32_t num_ch)
{
    /* No early exit, so that the loop can be vectorized (ATfE does; GCC 14.3 keeps a scalar hardware loop) */
    int32_t needs_left_shift = 0;
    for (int32_t i = 0; i < num_ch; i++)
    {
        needs_left_shift |= (shift[i] >= 0) & (multiplier[i] != 0);
    }
    return needs_left_shift == 0;
}

/**
 * @brief Bytes of the stream arm_fully_connected_per_channel_packed_s8() reads for an accumulation depth k and an
 *        output depth n: ceil(n / 4) blocks of four rows of k rounded up to 16, plus 48 bytes of parameters.
 *
 * @param[in]   k   Accumulation depth, positive
 * @param[in]   n   Output depth, positive
 *
 * @return      The size, in 64 bits so that the caller can bound it.
 */
__STATIC_FORCEINLINE int64_t arm_nn_fc_packed_s8_size(const int32_t k, const int32_t n)
{
    return (((int64_t)n + 3) / 4) * (4 * (((int64_t)k + 15) / 16 * 16) + 48);
}

/**
 * @brief The gate of arm_fully_connected_per_channel_packed_s8(), which a caller selecting the kernel per layer ahead
 *        of time evaluates: filter offset 0, a positive accumulation and output depth, a stream of at most INT32_MAX
 *        bytes, and every output channel right-shift-only. Plain C; it evaluates the same on every build. The
 *        entry also needs MVE (ARM_MATH_MVEI without ARM_MATH_AUTOVECTORIZE) and the default rounding.
 *
 * @param[in]   fc_params      Fully connected parameters
 * @param[in]   quant_params   Per-channel multipliers and shifts
 * @param[in]   filter_dims    Filter dimensions. Format: [N, C]; N is the accumulation depth, C the output depth
 *
 * @return      1 when the layer is in the gate, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_fc_packed_s8_supported(const cmsis_nn_fc_params *fc_params,
                                                           const cmsis_nn_per_channel_quant_params *quant_params,
                                                           const cmsis_nn_dims *filter_dims)
{
    return fc_params->filter_offset == 0 && filter_dims->n > 0 && filter_dims->c > 0 &&
        arm_nn_fc_packed_s8_size(filter_dims->n, filter_dims->c) <= INT32_MAX &&
        arm_nn_requantize_channels_rshift_only(quant_params->multiplier, quant_params->shift, filter_dims->c);
}

/**
 * @brief The row-broadcast route of arm_mul_s8() and arm_add_s8(): both inputs have the same depth C > 1, exactly one
 *        has W = 1, and the output W is above 1, as in [N, H, W, C] x [N | 1, H | 1, 1, C] (a squeeze-and-excite
 *        scale). Plain C; it evaluates the same on every build.
 *
 * @param[in]   input1_dims   First input dimensions [N, H, W, C]
 * @param[in]   input2_dims   Second input dimensions [N, H, W, C]
 * @param[in]   output_dims   Output dimensions [N, H, W, C]
 *
 * @return      1 for the row-broadcast shape, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_is_row_broadcast(const cmsis_nn_dims *input1_dims,
                                                     const cmsis_nn_dims *input2_dims,
                                                     const cmsis_nn_dims *output_dims)
{
    return input1_dims->c == input2_dims->c && input1_dims->c > 1 && (input1_dims->w == 1) != (input2_dims->w == 1) &&
        output_dims->w > 1;
}

/**
 * @brief Check if convolution parameters correspond to a 1x1 convolution.
 * @param[in]   conv_params   Convolution parameters
 * @param[in]   input_dims    Input dimensions
 * @param[in]   filter_dims   Filter dimensions
 * @return      true if parameters describe a 1x1 convolution, false otherwise.
 */
__STATIC_INLINE bool arm_nn_is_convolve_1x1(const cmsis_nn_conv_params *conv_params,
                                            const cmsis_nn_dims *input_dims,
                                            const cmsis_nn_dims *filter_dims)
{
    return (conv_params->padding.w == 0) && (conv_params->padding.h == 0) && (filter_dims->w == 1) &&
        (filter_dims->h == 1) && (conv_params->dilation.w == 1) && (conv_params->dilation.h == 1) &&
        (input_dims->c == filter_dims->c);
}

/**
 * @brief Check if a 1x1 convolution qualifies for the fast (unit stride) path.
 * @param[in]   conv_params   Convolution parameters
 * @return      true if stride is 1x1, false otherwise.
 *
 * @note Does not validate that the kernel is 1x1. Call arm_nn_is_convolve_1x1() first.
 */
__STATIC_INLINE bool arm_nn_is_convolve_1x1_fast(const cmsis_nn_conv_params *conv_params)
{
    return (conv_params->stride.w == 1) && (conv_params->stride.h == 1);
}

/**
 * @brief Check if convolution parameters correspond to a 1xN convolution.
 * @param[in]   conv_params   Convolution parameters
 * @param[in]   input_dims    Input dimensions
 * @param[in]   filter_dims   Filter dimensions
 * @return      true if parameters describe a 1xN convolution, false otherwise.
 */
__STATIC_INLINE bool arm_nn_is_convolve_1_x_n(const cmsis_nn_conv_params *conv_params,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *filter_dims)
{
    // stride.w and c are each in range on their own, so their product can exceed INT32_MAX; the multiply is
    // folded to 64 bits because a wrapped int32 product is signed-overflow UB, reachable from the public conv
    // sizers (issue #367). The remainder test is unchanged for any product that fits in an int32_t.
    return (input_dims->h == 1) && (conv_params->dilation.w == 1) && (filter_dims->h == 1) &&
        (((int64_t)conv_params->stride.w * (int64_t)input_dims->c) % 4 == 0) && (input_dims->c == filter_dims->c);
}

/**
 * @brief Check that arm_convolve_1_x_n_s4() handles the horizontal padding of a 1xN convolution.
 *
 * The kernel places pad.w columns on the left and pad.w + (total_pad % 2) on the right, where total_pad =
 * (output W - 1) * stride.w + filter W - input W, and needs the output columns that read padding to fit in output W.
 * Its padded-column code also assumes that each such column reads at least one input column and that the filter is
 * no wider than the input; otherwise it forms input and filter addresses outside the tensors.
 * On MVE builds another pad placement, or too many padded columns, returns ARM_CMSIS_NN_FAILURE. A VALID layer whose
 * stride leaves trailing input unused (negative total_pad) is therefore rejected, and the wrapper routes it to another
 * convolution. The kernel also computes a single output row, so vertical padding or an output height other than 1 is
 * rejected. A non-positive stride.w is left to the kernel's argument checks.
 *
 * @param[in]   conv_params   Convolution parameters
 * @param[in]   input_dims    Input dimensions
 * @param[in]   filter_dims   Filter dimensions
 * @param[in]   output_dims   Output dimensions
 * @return      true when arm_convolve_1_x_n_s4() handles the padding, false otherwise.
 */
__STATIC_INLINE bool arm_nn_convolve_1_x_n_padding_supported(const cmsis_nn_conv_params *conv_params,
                                                             const cmsis_nn_dims *input_dims,
                                                             const cmsis_nn_dims *filter_dims,
                                                             const cmsis_nn_dims *output_dims)
{
    if ((output_dims->h != 1) || (conv_params->padding.h != 0))
    {
        return false;
    }
    const int64_t stride_x = conv_params->stride.w;
    if (stride_x <= 0)
    {
        return true;
    }
    const int64_t pad_x = conv_params->padding.w;
    const int64_t total_pad =
        ((int64_t)output_dims->w - 1) * stride_x + (int64_t)filter_dims->w - (int64_t)input_dims->w;
    if ((total_pad < 0) || (pad_x * 2 + (total_pad % 2) != total_pad))
    {
        return false;
    }
    // The pad-region column counts the kernels derive must fit in the output, and each padded window must overlap
    // the input on one side only.
    const int64_t asym_pad = total_pad % 2;
    const int64_t right_pad_num =
        pad_x + asym_pad != 0 ? ARM_NN_MAX(1, (pad_x + asym_pad + stride_x - 1) / stride_x) : 0;
    const int64_t left_pad_num = pad_x != 0 ? ARM_NN_MAX(1, (pad_x + stride_x - 1) / stride_x) : 0;
    return (left_pad_num + right_pad_num <= (int64_t)output_dims->w) && (pad_x + asym_pad < filter_dims->w) &&
        (filter_dims->w <= input_dims->w);
}

/**
 * @brief Check that arm_convolve_1_x_n_s8() accepts the padding and output shape of a 1xN convolution.
 *
 * The kernel computes a single output row for any pad.w >= 0 and any output width, including an odd total padding, a
 * filter wider than the input and a VALID layer whose stride leaves trailing input unused. It rejects vertical
 * padding, an output height other than 1, a negative pad.w and an empty filter; the wrapper routes those layers to
 * another convolution. A non-positive stride.w is left to the kernel's argument checks.
 *
 * @param[in]   conv_params   Convolution parameters
 * @param[in]   filter_dims   Filter dimensions
 * @param[in]   output_dims   Output dimensions
 * @return      true when arm_convolve_1_x_n_s8() computes the layer, false otherwise.
 */
__STATIC_INLINE bool arm_nn_convolve_1_x_n_s8_padding_supported(const cmsis_nn_conv_params *conv_params,
                                                                const cmsis_nn_dims *filter_dims,
                                                                const cmsis_nn_dims *output_dims)
{
    return (output_dims->h == 1) && (conv_params->padding.h == 0) && (conv_params->padding.w >= 0) &&
        (filter_dims->w >= 1);
}

/**
 * @brief Count the output columns of a 1xN convolution whose window reads padding.
 *
 * Output column j reads input columns j * stride.w - pad.w to j * stride.w - pad.w + filter W - 1. The leading
 * columns whose window starts before the input are left-padded; of the others, the trailing columns whose window ends
 * past the input are right-padded. A window can do both only when it is left-padded.
 *
 * @param[in]   conv_params   Convolution parameters. stride.w >= 1 and pad.w >= 0.
 * @param[in]   input_dims    Input dimensions. w >= 0.
 * @param[in]   filter_dims   Filter dimensions. w >= 1.
 * @param[in]   output_dims   Output dimensions. w >= 0.
 * @param[out]  left_num      Number of left-padded output columns, output W at most.
 * @param[out]  right_num     Number of right-padded output columns, output W - left_num at most.
 */
__STATIC_INLINE void arm_nn_convolve_1_x_n_padded_columns(const cmsis_nn_conv_params *conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const cmsis_nn_dims *output_dims,
                                                          int64_t *left_num,
                                                          int64_t *right_num)
{
    const int64_t stride_x = conv_params->stride.w;
    const int64_t pad_x = conv_params->padding.w;
    const int64_t output_x = output_dims->w;
    const int64_t left = ARM_NN_MIN(output_x, (pad_x + stride_x - 1) / stride_x);
    // Column j's window ends past the input when j * stride_x >= input W + pad_x - filter W + 1.
    const int64_t reach = (int64_t)input_dims->w + pad_x - (int64_t)filter_dims->w + 1;
    const int64_t first_right = reach <= 0 ? 0 : ARM_NN_MIN(output_x, (reach + stride_x - 1) / stride_x);
    *left_num = left;
    *right_num = output_x - ARM_NN_MAX(left, first_right);
}

/**
 * @brief Check if the dilation, stride and padding of a depthwise layer allow the arm_depthwise_conv_s8_opt() or
 *        arm_depthwise_conv_fast_s16() route.
 * @param[in]   dw_conv_params  Depthwise convolution parameters
 * @param[in]   input_dims      Input dimensions
 * @param[in]   filter_dims     Filter dimensions
 * @param[in]   output_dims     Output dimensions
 * @return      true for an undilated layer (dilation 1 in both dimensions), or for a 1D layer dilated along
 *              the width only: filter, input and output height 1, stride 1 in both dimensions, no vertical
 *              padding, dilation.h == 1 and dilation.w >= 1. false otherwise.
 *
 * @note Does not check ch_mult, the batch count or the kernel size: arm_depthwise_conv_wrapper_s8(),
 *       arm_depthwise_conv_wrapper_s16() and their buffer-size functions apply their own conditions on those, and all
 *       of them take this predicate so that routing and sizing agree.
 */
__STATIC_INLINE bool arm_nn_dw_conv_opt_dilation_supported(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const cmsis_nn_dims *output_dims)
{
    if (dw_conv_params->dilation.w == 1 && dw_conv_params->dilation.h == 1)
    {
        return true;
    }
    return (dw_conv_params->dilation.h == 1) && (dw_conv_params->dilation.w >= 1) && (filter_dims->h == 1) &&
        (input_dims->h == 1) && (output_dims->h == 1) && (dw_conv_params->stride.w == 1) &&
        (dw_conv_params->stride.h == 1) && (dw_conv_params->padding.h == 0);
}

/**
 * @defgroup genPrivTypes Structure Types
 * @ingroup groupSupport
 * @brief Data structure types used by private functions.
 * @{
 */

/**
 * @brief Union for SIMD access of q31/s16/s8 types
 */
union arm_nnword
{
    int32_t word;
    /**< q31 type */
    int16_t half_words[2];
    /**< s16 type */
    int8_t bytes[4];
    /**< s8 type */
};

/**
 * @brief Union for data type long long
 */
struct arm_nn_double
{
    uint32_t low;
    int32_t high;
};

union arm_nn_long_long
{
    int64_t long_long;
    struct arm_nn_double word;
};

/**
 * @} // end group groupPrivTypes
 */

/**
 * @defgroup supportConversion Data Conversion
 *
 * Perform data type conversion in-between neural network operations
 *
 */

/**
 * @brief Converts the elements from a s8 vector to a s16 vector with an added offset
 * @param[in]    src        pointer to the s8 input vector
 * @param[out]   dst        pointer to the s16 output vector
 * @param[in]    block_size length of the input vector
 * @param[in]    offset     s16 offset to be added to each input vector element.
 *
 * \par Description:
 *
 * Output elements are ordered.
 * The equation used for the conversion process is:
 *
 * <pre>
 *  dst[n] = (int16_t) src[n] + offset;   0 <= n < block_size.
 * </pre>
 *
 */
void arm_q7_to_q15_with_offset(const int8_t *src, int16_t *dst, int32_t block_size, int16_t offset);

#if defined(ARM_MATH_DSP)
/**
 * @brief Converts the elements from a s8 vector to a s16 vector with an added offset
 * @param[in]    src        pointer to the s8 input vector
 * @param[out]   dst        pointer to the s16 output vector
 * @param[in]    block_size length of the input vector
 * @param[in]    offset     s16 offset to be added to each input vector element.
 *
 * \par Description:
 *
 * No additonal ordering is done with the result that output elements are not in order.
 * Instead of ABCD order will be ACBD.
 * Note this is for processors with DSP extension only.
 * The equation used for the conversion process is:
 *
 * <pre>
 *  dst[n - 0] = (int16_t) src[n - 0] + offset;   0 <= n < block_size.
 *  dst[n - 1] = (int16_t) src[n - 2] + offset;   0 <= n < block_size.
 *  dst[n - 2] = (int16_t) src[n - 1] + offset;   0 <= n < block_size.
 *  dst[n - 3] = (int16_t) src[n - 3] + offset;   0 <= n < block_size.
 * </pre>
 *
 */
void arm_s8_to_s16_unordered_with_offset(const int8_t *src, int16_t *dst, int32_t block_size, int16_t offset);

#endif

/**
 * @brief Get the required buffer size for optimized s8 depthwise convolution
 *        function with constraint that in_channel equals out_channel.
 *        This is for processors with MVE extension.
 *
 * @copydetails arm_depthwise_conv_s8_opt_get_buffer_size
 *
 * @note  Intended for compilation on Host. If compiling for an Arm target, use
 *        arm_depthwise_conv_s8_opt_get_buffer_size(). Note also this is a support function,
 *        so not recommended to call directly even on Host.
 * @note  This leg sizes its buffer from a fixed channel block rather than from input_dims->c, but it applies the
 *        same dimension check as arm_depthwise_conv_s8_opt_get_buffer_size() anyway, returning -1 for a negative
 *        input_dims->c or filter dimension, or for a byte count that would not fit in an int32_t. Without that
 *        check this entry point - and every s4 depthwise sizer, which route here - answered a negative channel
 *        count with a plausible positive size (issue #318).
 *
 */
int32_t arm_depthwise_conv_s8_opt_get_buffer_size_mve(const cmsis_nn_dims *input_dims,
                                                      const cmsis_nn_dims *filter_dims);

/**
 * @brief Get the required buffer size for optimized s8 depthwise convolution
 *        function with constraint that in_channel equals out_channel.
 *        This is for processors with DSP extension.
 *
 * @copydetails arm_depthwise_conv_s8_opt_get_buffer_size
 *
 * @note  Intended for compilation on Host. If compiling for an Arm target, use
 *        arm_depthwise_conv_s8_opt_get_buffer_size(). Note also this is a support function,
 *        so not recommended to call directly even on Host.
 *
 */
int32_t arm_depthwise_conv_s8_opt_get_buffer_size_dsp(const cmsis_nn_dims *input_dims,
                                                      const cmsis_nn_dims *filter_dims);

/**
 * @brief Depthwise conv on an im2col buffer where the input channel equals output channel.
 * @param[in]    row     pointer to row
 * @param[in]    col     pointer to im2col buffer, always consists of 2 columns.
 * @param[in]    num_ch   number of channels
 * @param[in]    out_shift  pointer to per output channel requantization shift parameter.
 * @param[in]    out_mult   pointer to per output channel requantization multiplier parameter.
 * @param[in]    out_offset      output tensor offset.
 * @param[in]    activation_min   minimum value to clamp the output to. Range : int8
 * @param[in]    activation_max   maximum value to clamp the output to. Range : int8
 * @param[in]    kernel_size   number of elements in one column.
 * @param[in]    output_bias per output channel bias. Range : int32
 * @param[out]   out         pointer to output
 * @return     The function returns one of the two
 *              1. The incremented output pointer for a successful operation or
 *              2. NULL if implementation is not available.
 *
 * @details     Supported framework: TensorFlow Lite micro.
 */
int8_t *arm_nn_depthwise_conv_s8_core(const int8_t *row,
                                      const int16_t *col,
                                      const uint16_t num_ch,
                                      const int32_t *out_shift,
                                      const int32_t *out_mult,
                                      const int32_t out_offset,
                                      const int32_t activation_min,
                                      const int32_t activation_max,
                                      const uint16_t kernel_size,
                                      const int32_t *const output_bias,
                                      int8_t *out);

/**
 * @brief General Matrix-multiplication function with per-channel requantization.
 * @param[in]       input_row    pointer to row operand
 * @param[in]       input_col    pointer to col operand
 * @param[in]       output_ch    number of rows of input_row
 * @param[in]       col_batches  number of column batches. Range: 1 to 4
 * @param[in]       output_shift  pointer to per output channel requantization shift parameter.
 * @param[in]       output_mult   pointer to per output channel requantization multiplier parameter.
 * @param[in]       out_offset    output tensor offset.
 * @param[in]       col_offset    input tensor(col) offset.
 * @param[in]       row_offset    kernel offset(row). Not used.
 * @param[in]       out_activation_min   minimum value to clamp the output to. Range : int8
 * @param[in]       out_activation_max   maximum value to clamp the output to. Range : int8
 * @param[in]       row_len       number of elements in each row
 * @param[in]       bias          per output channel bias. Range : int32
 * @param[in,out]   out           pointer to output
 * @return     The function returns one of the two
 *              1. The incremented output pointer for a successful operation or
 *              2. NULL if implementation is not available.
 *
 * @details   Supported framework: TensorFlow Lite
 */
int8_t *arm_nn_mat_mult_s8(const int8_t *input_row,
                           const int8_t *input_col,
                           const uint16_t output_ch,
                           const uint16_t col_batches,
                           const int32_t *output_shift,
                           const int32_t *output_mult,
                           const int32_t out_offset,
                           const int32_t col_offset,
                           const int32_t row_offset,
                           const int16_t out_activation_min,
                           const int16_t out_activation_max,
                           const uint16_t row_len,
                           const int32_t *const bias,
                           int8_t *out);
/**
 * @brief Matrix-multiplication function for convolution with per-channel requantization for 16 bits convolution.
 * @param[in]       input_a     pointer to operand A
 * @param[in]       input_b     pointer to operand B, always consists of 2 vectors.
 * @param[in]       output_ch   number of rows of A
 * @param[in]       out_shift   pointer to per output channel requantization shift parameter.
 * @param[in]       out_mult    pointer to per output channel requantization multiplier parameter.
 * @param[in]       activation_min   minimum value to clamp the output to. Range : int16
 * @param[in]       activation_max   maximum value to clamp the output to. Range : int16
 * @param[in]       num_col_a   number of columns of A
 * @param[in]       bias_data   pointer to struct with bias vector. The length of this vector is equal to the number
 *                              of output columns (or RHS input rows). The vector can be int32 or int64 indicated by a
 *                              flag in the struct.
 * @param[in,out]   out_0       pointer to output
 * @param[in]       row_address_offset    Address offset between rows in output.
 * @return     The function returns one of the two
 *              1. The incremented output pointer for a successful operation or
 *              2. NULL if implementation is not available.
 *
 * @details   This function does the matrix multiplication of weight matrix for all output channels
 *            with 2 columns from im2col and produces two elements/output_channel. The outputs are
 *            clamped in the range provided by activation min and max.
 *            Supported framework: TensorFlow Lite micro.
 */
int16_t *arm_nn_mat_mult_kernel_s16(const int8_t *input_a,
                                    const int16_t *input_b,
                                    const int32_t output_ch,
                                    const int32_t *out_shift,
                                    const int32_t *out_mult,
                                    const int32_t activation_min,
                                    const int32_t activation_max,
                                    const int32_t num_col_a,
                                    const cmsis_nn_bias_data *const bias_data,
                                    int16_t *out_0,
                                    const int32_t row_address_offset);

/**
 * @brief General Vector by Matrix multiplication with requantization and storage of result.
 * @param[in]       row_elements          number of row elements
 * @param[in]       skipped_row_elements  number of row elements skipped due to padding.
 *                                        row_elements + skipped_row_elements = (kernel_x * kernel_y) * input_ch
 * @param[in]       row_base_ref          pointer to row operand
 * @param[in]       col_base_ref          pointer to col operand
 * @param[in]       out_ch                Number of output channels
 * @param[in]       conv_params           Pointer to convolution parameters like offsets and activation values
 * @param[in]       quant_params          Pointer to per-channel quantization parameters
 * @param[in]       bias                  Pointer to optional per-channel bias
 * @param[out]      output                Pointer to output where int8 results are stored.
 * @return     The function performs matrix(row_base_ref) multiplication with vector(col_base_ref) and
 *             scaled result is stored in memory.
 *
 * @details Pseudo-code
 *      *output = 0
 *      sum_col = 0
 *      for (j = 0; j < out_ch; j++)
 *      for (i = 0; i < row_elements; i++)
 *          *output += row_base_ref[i] * col_base_ref[i]
 *          sum_col += col_base_ref[i]
 *      scale sum_col using quant_params and bias
 *      store result in 'output'
 *
 *
 */
arm_cmsis_nn_status arm_nn_mat_mul_core_1x_s8(int32_t row_elements,
                                              const int32_t skipped_row_elements,
                                              const int8_t *row_base_ref,
                                              const int8_t *col_base_ref,
                                              const int32_t out_ch,
                                              const cmsis_nn_conv_params *conv_params,
                                              const cmsis_nn_per_channel_quant_params *quant_params,
                                              const int32_t *bias,
                                              int8_t *output);

/**
 * @brief General Vector by Matrix multiplication with requantization, storage of result and int4 weights packed into an
 * int8 buffer.
 * @param[in]       row_elements          number of row elements
 * @param[in]       skipped_row_elements  number of row elements skipped due to padding.
 *                                        row_elements + skipped_row_elements = (kernel_x * kernel_y) * input_ch
 * @param[in]       row_base_ref          pointer to row operand
 * @param[in]       col_base_ref          pointer to col operand as packed int4
 * @param[in]       out_ch                Number of output channels
 * @param[in]       conv_params           Pointer to convolution parameters like offsets and activation values
 * @param[in]       quant_params          Pointer to per-channel quantization parameters
 * @param[in]       bias                  Pointer to optional per-channel bias
 * @param[out]      output                Pointer to output where int8 results are stored.
 * @return     The function performs matrix(row_base_ref) multiplication with vector(col_base_ref) and
 *             scaled result is stored in memory.
 *
 * @details Pseudo-code as int8 example. Int4 filter data will be unpacked.
 *      *output = 0
 *      sum_col = 0
 *      for (j = 0; j < out_ch; j++)
 *      for (i = 0; i < row_elements; i++)
 *          *output += row_base_ref[i] * col_base_ref[i]
 *          sum_col += col_base_ref[i]
 *      scale sum_col using quant_params and bias
 *      store result in 'output'
 *
 *
 */
arm_cmsis_nn_status arm_nn_mat_mul_core_1x_s4(int32_t row_elements,
                                              const int32_t skipped_row_elements,
                                              const int8_t *row_base_ref,
                                              const int8_t *col_base_ref,
                                              const int32_t out_ch,
                                              const cmsis_nn_conv_params *conv_params,
                                              const cmsis_nn_per_channel_quant_params *quant_params,
                                              const int32_t *bias,
                                              int8_t *output);

/**
 * @brief Matrix-multiplication with requantization & activation function for four rows and one column
 * @param[in]       row_elements  number of row elements
 * @param[in]       offset        offset between rows. Can be the same as row_elements.
 *                                For e.g, in a 1x1 conv scenario with stride as 1.
 * @param[in]       row_base      pointer to row operand
 * @param[in]       col_base      pointer to col operand
 * @param[in]       out_ch        Number of output channels
 * @param[in]       conv_params   Pointer to convolution parameters like offsets and activation values
 * @param[in]       quant_params  Pointer to per-channel quantization parameters
 * @param[in]       bias          Pointer to per-channel bias
 * @param[out]      output        Pointer to output where int8 results are stored.
 *
 * @return     The function returns the updated output pointer or NULL if implementation is not available.
 *
 * @details Compliant to TFLM int8 specification. MVE implementation only
 */
int8_t *arm_nn_mat_mul_core_4x_s8(const int32_t row_elements,
                                  const int32_t offset,
                                  const int8_t *row_base,
                                  const int8_t *col_base,
                                  const int32_t out_ch,
                                  const cmsis_nn_conv_params *conv_params,
                                  const cmsis_nn_per_channel_quant_params *quant_params,
                                  const int32_t *bias,
                                  int8_t *output);

/**
 * @brief General Matrix-multiplication function with per-channel requantization.
 *        This function assumes:
 *        - LHS input matrix NOT transposed (nt)
 *        - RHS input matrix transposed (t)
 *        - RHS is int8 packed with 2x int4
 *        - LHS is int8
 *
 *  @note This operation also performs the broadcast bias addition before the requantization
 *
 * @param[in]  lhs                Pointer to the LHS input matrix
 * @param[in]  rhs                Pointer to the RHS input matrix
 * @param[in]  bias               Pointer to the bias vector. The length of this vector is equal to the number of
 *                                output columns (or RHS input rows)
 * @param[out] dst                Pointer to the output matrix with "m" rows and "n" columns
 * @param[in]  dst_multipliers    Pointer to the multipliers vector needed for the per-channel requantization.
 *                                The length of this vector is equal to the number of output columns (or RHS input
 *                                rows)
 * @param[in]  dst_shifts         Pointer to the shifts vector needed for the per-channel requantization. The length
 *                                of this vector is equal to the number of output columns (or RHS input rows)
 * @param[in]  lhs_rows           Number of LHS input rows
 * @param[in]  rhs_rows           Number of RHS input rows
 * @param[in]  rhs_cols           Number of LHS/RHS input columns
 * @param[in]  lhs_offset         Offset to be applied to the LHS input value
 * @param[in]  dst_offset         Offset to be applied the output result
 * @param[in]  activation_min     Minimum value to clamp down the output. Range : int8
 * @param[in]  activation_max     Maximum value to clamp up the output. Range : int8
 * @param[in]  lhs_cols_offset    Column offset between subsequent lhs_rows
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_mat_mult_nt_t_s4(const int8_t *lhs,
                                            const int8_t *rhs,
                                            const int32_t *bias,
                                            int8_t *dst,
                                            const int32_t *dst_multipliers,
                                            const int32_t *dst_shifts,
                                            const int32_t lhs_rows,
                                            const int32_t rhs_rows,
                                            const int32_t rhs_cols,
                                            const int32_t lhs_offset,
                                            const int32_t dst_offset,
                                            const int32_t activation_min,
                                            const int32_t activation_max,
                                            const int32_t lhs_cols_offset);

/**
 * @brief General Matrix-multiplication function with per-channel requantization.
 *        This function assumes:
 *        - LHS input matrix NOT transposed (nt)
 *        - RHS input matrix transposed (t)
 *        - RHS is int8 packed with 2x int4
 *        - LHS is int8
 *        - LHS/RHS input columns must be even numbered
 *        - LHS must be interleaved. Compare to arm_nn_mat_mult_nt_t_s4 where LHS is not interleaved.
 *
 *  @note This operation also performs the broadcast bias addition before the requantization
 *
 * @param[in]  lhs                Pointer to the LHS input matrix
 * @param[in]  rhs                Pointer to the RHS input matrix
 * @param[in]  bias               Pointer to the bias vector. The length of this vector is equal to the number of
 *                                output columns (or RHS input rows)
 * @param[out] dst                Pointer to the output matrix with "m" rows and "n" columns
 * @param[in]  dst_multipliers    Pointer to the multipliers vector needed for the per-channel requantization.
 *                                The length of this vector is equal to the number of output columns (or RHS input
 *                                rows)
 * @param[in]  dst_shifts         Pointer to the shifts vector needed for the per-channel requantization. The length
 *                                of this vector is equal to the number of output columns (or RHS input rows)
 * @param[in]  lhs_rows           Number of LHS input rows
 * @param[in]  rhs_rows           Number of RHS input rows
 * @param[in]  rhs_cols           Number of LHS/RHS input columns. Note this must be even.
 * @param[in]  lhs_offset         Offset to be applied to the LHS input value
 * @param[in]  dst_offset         Offset to be applied the output result
 * @param[in]  activation_min     Minimum value to clamp down the output. Range : int8
 * @param[in]  activation_max     Maximum value to clamp up the output. Range : int8
 * @param[in]  lhs_cols_offset    Column offset between subsequent lhs_rows
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_mat_mult_nt_interleaved_t_even_s4(const int8_t *lhs,
                                                             const int8_t *rhs,
                                                             const int32_t *bias,
                                                             int8_t *dst,
                                                             const int32_t *dst_multipliers,
                                                             const int32_t *dst_shifts,
                                                             const int32_t lhs_rows,
                                                             const int32_t rhs_rows,
                                                             const int32_t rhs_cols,
                                                             const int32_t lhs_offset,
                                                             const int32_t dst_offset,
                                                             const int32_t activation_min,
                                                             const int32_t activation_max,
                                                             const int32_t lhs_cols_offset);

/**
 * @brief General Matrix-multiplication function with per-channel requantization.
 *        This function assumes:
 *        - LHS input matrix NOT transposed (nt)
 *        - RHS input matrix transposed (t)
 *
 *  @note This operation also performs the broadcast bias addition before the requantization
 *
 * @param[in]  weight_sum_buf     Pointer to the weight sum multiplied by lhs_offset and summed bias buffer
 * @param[in]  lhs                Pointer to the LHS input matrix
 * @param[in]  rhs                Pointer to the RHS input matrix
 * @param[in]  bias               Pointer to the bias vector. The length of this vector is equal to the number of
 *                                output columns (or RHS input rows)
 * @param[out] dst                Pointer to the output matrix with "m" rows and "n" columns
 * @param[in]  dst_multipliers    Pointer to the multipliers vector needed for the per-channel requantization.
 *                                The length of this vector is equal to the number of output columns (or RHS input
 *                                rows)
 * @param[in]  dst_shifts         Pointer to the shifts vector needed for the per-channel requantization. The length
 *                                of this vector is equal to the number of output columns (or RHS input rows)
 * @param[in]  lhs_rows           Number of LHS input rows
 * @param[in]  rhs_rows           Number of RHS input rows
 * @param[in]  rhs_cols           Number of LHS/RHS input columns
 * @param[in]  lhs_offset         Offset to be applied to the LHS input value
 * @param[in]  dst_offset         Offset to be applied the output result
 * @param[in]  activation_min     Minimum value to clamp down the output. Range : int8
 * @param[in]  activation_max     Maximum value to clamp up the output. Range : int8
 * @param[in]  row_address_offset Address offset between rows in output. NOTE: Only used for MVEI extension.
 * @param[in]  lhs_cols_offset    Column offset between subsequent lhs_rows
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_mat_mult_nt_t_s8(const int32_t *weight_sum_buf,
                                            const int8_t *lhs,
                                            const int8_t *rhs,
                                            const int32_t *bias,
                                            int8_t *dst,
                                            const int32_t *dst_multipliers,
                                            const int32_t *dst_shifts,
                                            const int32_t lhs_rows,
                                            const int32_t rhs_rows,
                                            const int32_t rhs_cols,
                                            const int32_t lhs_offset,
                                            const int32_t dst_offset,
                                            const int32_t activation_min,
                                            const int32_t activation_max,
                                            const int32_t row_address_offset,
                                            const int32_t lhs_cols_offset);

/**
 * @brief General Matrix-multiplication function with per-channel requantization.
 *        Output is calculated with multiple channels in parallel, rather than multiple output indices in a single
 * channel This function assumes:
 *        - LHS input matrix NOT transposed (nt)
 *        - RHS input matrix transposed (t)
 *
 *  @note This operation also performs the broadcast bias addition before the requantization
 *
 * @param[in]  weight_sum_buf     Pointer to the weight sum multiplied by lhs_offset and summed bias buffer
 * @param[in]  lhs                Pointer to the LHS input matrix
 * @param[in]  rhs                Pointer to the RHS input matrix
 * @param[in]  bias               Pointer to the bias vector. The length of this vector is equal to the number of
 *                                output columns (or RHS input rows)
 * @param[out] dst                Pointer to the output matrix with "m" rows and "n" columns
 * @param[in]  dst_multipliers    Pointer to the multipliers vector needed for the per-channel requantization.
 *                                The length of this vector is equal to the number of output columns (or RHS input
 *                                rows)
 * @param[in]  dst_shifts         Pointer to the shifts vector needed for the per-channel requantization. The length
 *                                of this vector is equal to the number of output columns (or RHS input rows)
 * @param[in]  lhs_rows           Number of LHS input rows
 * @param[in]  rhs_rows           Number of RHS input rows
 * @param[in]  rhs_cols           Number of LHS/RHS input columns
 * @param[in]  lhs_offset         Offset to be applied to the LHS input value
 * @param[in]  dst_offset         Offset to be applied the output result
 * @param[in]  activation_min     Minimum value to clamp down the output. Range : int8
 * @param[in]  activation_max     Maximum value to clamp up the output. Range : int8
 * @param[in]  row_address_offset Address offset between rows in output. NOTE: Only used for MVEI extension.
 * @param[in]  lhs_cols_offset    Column offset between subsequent lhs_rows
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */

arm_cmsis_nn_status arm_nn_mat_mult_nt_t_1x1_out_s8(const int32_t *weight_sum_buf,
                                                    const int8_t *lhs,
                                                    const int8_t *rhs,
                                                    const int32_t *bias,
                                                    int8_t *dst,
                                                    const int32_t *dst_multipliers,
                                                    const int32_t *dst_shifts,
                                                    const int32_t lhs_rows,
                                                    const int32_t rhs_rows,
                                                    const int32_t rhs_cols,
                                                    const int32_t lhs_offset,
                                                    const int32_t dst_offset,
                                                    const int32_t activation_min,
                                                    const int32_t activation_max,
                                                    const int32_t row_address_offset,
                                                    const int32_t lhs_cols_offset);

/**
 * @brief General Matrix-multiplication function with per-channel requantization and int16 input (LHS) and output.
 *        This function assumes:
 *        - LHS input matrix NOT transposed (nt)
 *        - RHS input matrix transposed (t)
 *
 *  @note This operation also performs the broadcast bias addition before the requantization
 *
 * @param[in]  lhs                Pointer to the LHS input matrix
 * @param[in]  rhs                Pointer to the RHS input matrix
 * @param[in]  bias_data          Pointer to struct with bias vector. The length of this vector is equal to the number
 *                                of output columns (or RHS input rows). The vector can be int32 or int64 indicated by a
 *                                flag in the struct.
 * @param[out] dst                Pointer to the output matrix with "m" rows and "n" columns
 * @param[in]  dst_multipliers    Pointer to the multipliers vector needed for the per-channel requantization.
 *                                The length of this vector is equal to the number of output columns (or RHS input
 *                                rows)
 * @param[in]  dst_shifts         Pointer to the shifts vector needed for the per-channel requantization. The length
 *                                of this vector is equal to the number of output columns (or RHS input rows)
 * @param[in]  lhs_rows           Number of LHS input rows
 * @param[in]  rhs_rows           Number of RHS input rows
 * @param[in]  rhs_cols           Number of LHS/RHS input columns
 * @param[in]  activation_min     Minimum value to clamp down the output. Range : int16
 * @param[in]  activation_max     Maximum value to clamp up the output. Range : int16
 * @param[in]  row_address_offset Address offset between rows in output. NOTE: Only used for MVEI extension.
 *
 * @details MVE implementation only.
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> or
 *                                  <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> if not for MVE
 *      |------row_address_offset------|
 *      |____rhs_rows__________________|
 *      |               |              |
 *      |               |              |
 *      |               |              |
 *      |               |              |
 *      |               |              | lhs_rows
 *      |               |              |
 *      |               |              |
 *      |_______________|______________|
 */
arm_cmsis_nn_status arm_nn_mat_mult_nt_t_s16(const int16_t *lhs,
                                             const int8_t *rhs,
                                             const cmsis_nn_bias_data *bias_data,
                                             int16_t *dst,
                                             const int32_t *dst_multipliers,
                                             const int32_t *dst_shifts,
                                             const int32_t lhs_rows,
                                             const int32_t rhs_rows,
                                             const int32_t rhs_cols,
                                             const int32_t activation_min,
                                             const int32_t activation_max,
                                             const int32_t row_address_offset);

/**
 * @brief General Matrix-multiplication function with int8 input and int32 output.
 *        This function assumes:
 *        - LHS input matrix NOT transposed (nt)
 *        - RHS input matrix transposed (t)
 *
 * @note  Dst/output buffer must be zeroed out before calling this function.
 *
 * @param[in]  lhs                Pointer to the LHS input matrix
 * @param[in]  rhs                Pointer to the RHS input matrix
 * @param[in, out] dst            Pointer to the output matrix with "m" rows and "n" columns. Accumulated into,
 *                                so it must be zeroed by the caller before the call
 * @param[in]  lhs_rows           Number of LHS input rows
 * @param[in]  rhs_rows           Number of LHS input columns/RHS input rows
 * @param[in]  rhs_cols           Number of RHS input columns
 * @param[in]  lhs_offset         Offset to be applied to the LHS input value
 * @param[in]  dst_idx_offset     Offset between subsequent output results
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_mat_mult_nt_t_s8_s32(const int8_t *lhs,
                                                const int8_t *rhs,
                                                int32_t *dst,
                                                const int32_t lhs_rows,
                                                const int32_t rhs_rows,
                                                const int32_t rhs_cols,
                                                const int32_t lhs_offset,
                                                const int32_t dst_idx_offset);

/**
 * @brief s4 Vector by Matrix (transposed) multiplication
 *
 * @param[in]      lhs             Input left-hand side vector
 * @param[in]      packed_rhs      Input right-hand side matrix (transposed)
 * @param[in]      bias            Input bias
 * @param[out]     dst             Output vector
 * @param[in]      lhs_offset      Offset to be added to the input values of the left-hand side vector.
 *                                 Range: -127 to 128
 * @param[in]      dst_offset      Offset to be added to the output values. Range: -127 to 128
 * @param[in]      dst_multiplier  Output multiplier
 * @param[in]      dst_shift       Output shift
 * @param[in]      rhs_cols        Number of columns in the right-hand side input matrix
 * @param[in]      rhs_rows        Number of rows in the right-hand side input matrix
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int8
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int8
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_vec_mat_mult_t_s4(const int8_t *lhs,
                                             const int8_t *packed_rhs,
                                             const int32_t *bias,
                                             int8_t *dst,
                                             const int32_t lhs_offset,
                                             const int32_t dst_offset,
                                             const int32_t dst_multiplier,
                                             const int32_t dst_shift,
                                             const int32_t rhs_cols,
                                             const int32_t rhs_rows,
                                             const int32_t activation_min,
                                             const int32_t activation_max);

/**
 * @brief s8 Vector by Matrix (transposed) multiplication
 *
 * @param[in]      lhs             Input left-hand side vector
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[in]      kernel_sum      Kernel sums of the kernels (rhs). See arm_vector_sum_s8 for more info.
 * @param[in]      bias            Input bias
 * @param[out]     dst             Output vector
 * @param[in]      lhs_offset      Offset to be added to the input values of the left-hand side vector.
 *                                 Range: -127 to 128
 * @param[in]      dst_offset      Offset to be added to the output values. Range: -127 to 128
 * @param[in]      dst_multiplier  Output multiplier
 * @param[in]      dst_shift       Output shift
 * @param[in]      rhs_cols        Number of columns in the right-hand side input matrix
 * @param[in]      rhs_rows        Number of rows in the right-hand side input matrix
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int8
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int8
 * @param[in]      address_offset  Memory position offset for dst. First output is stored at 'dst', the
 *                                 second at 'dst + address_offset' and so on. Default value is typically 1.
 * @param[in]      rhs_offset      Offset to be added to the input values of the right-hand side vector.
 *                                 Range: -127 to 128
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_vec_mat_mult_t_s8(const int8_t *lhs,
                                             const int8_t *rhs,
                                             const int32_t *kernel_sum,
                                             const int32_t *bias,
                                             int8_t *dst,
                                             const int32_t lhs_offset,
                                             const int32_t dst_offset,
                                             const int32_t dst_multiplier,
                                             const int32_t dst_shift,
                                             const int32_t rhs_cols,
                                             const int32_t rhs_rows,
                                             const int32_t activation_min,
                                             const int32_t activation_max,
                                             const int32_t address_offset,
                                             const int32_t rhs_offset);

/**
 * @brief s8 Vector by Matrix (transposed) multiplication using per channel quantization for output
 *
 * @param[in]      lhs             Input left-hand side vector
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[in]      kernel_sum      Kernel sums of the kernels (rhs). See arm_vector_sum_s8 for more info.
 * @param[in]      bias            Input bias
 * @param[out]     dst             Output vector
 * @param[in]      lhs_offset      Offset to be added to the input values of the left-hand side vector.
 *                                 Range: -127 to 128
 * @param[in]      dst_offset      Offset to be added to the output values. Range: -127 to 128
 * @param[in]      dst_multiplier  Output multipliers
 * @param[in]      dst_shift       Output shifts
 * @param[in]      rhs_cols        Number of columns in the right-hand side input matrix
 * @param[in]      rhs_rows        Number of rows in the right-hand side input matrix
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int8
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int8
 * @param[in]      address_offset  Memory position offset for dst. First output is stored at 'dst', the
 *                                 second at 'dst + address_offset' and so on. Default value is typically 1.
 * @param[in]      rhs_offset      Offset to be added to the input values of the right-hand side vector.
 *                                 Range: -127 to 128
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_vec_mat_mult_t_per_ch_s8(const int8_t *lhs,
                                                    const int8_t *rhs,
                                                    const int32_t *kernel_sum,
                                                    const int32_t *bias,
                                                    int8_t *dst,
                                                    const int32_t lhs_offset,
                                                    const int32_t dst_offset,
                                                    const int32_t *dst_multiplier,
                                                    const int32_t *dst_shift,
                                                    const int32_t rhs_cols,
                                                    const int32_t rhs_rows,
                                                    const int32_t activation_min,
                                                    const int32_t activation_max,
                                                    const int32_t address_offset,
                                                    const int32_t rhs_offset);

/**
 * @brief s16 Vector by s8 Matrix (transposed) multiplication
 *
 * @param[in]      lhs             Input left-hand side vector
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[in]      bias            Input bias
 * @param[out]     dst             Output vector
 * @param[in]      dst_multiplier  Output multiplier
 * @param[in]      dst_shift       Output shift
 * @param[in]      rhs_cols        Number of columns in the right-hand side input matrix
 * @param[in]      rhs_rows        Number of rows in the right-hand side input matrix
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int16
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int16
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_vec_mat_mult_t_s16(const int16_t *lhs,
                                              const int8_t *rhs,
                                              const int64_t *bias,
                                              int16_t *dst,
                                              const int32_t dst_multiplier,
                                              const int32_t dst_shift,
                                              const int32_t rhs_cols,
                                              const int32_t rhs_rows,
                                              const int32_t activation_min,
                                              const int32_t activation_max);

/**
 * @brief s16 vector(lhs) by s8 matrix (transposed) multiplication and per channel quant output
 *
 * @param[in]      lhs             Input left-hand side vector
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[in]      bias            Input bias
 * @param[out]     dst             Output vector
 * @param[in]      dst_multiplier  Per channel output multiplier. Length of vector is equal to rhs_rows
 * @param[in]      dst_shift       Per channel output shift. Length of vector is equal to rhs_rows
 * @param[in]      rhs_cols        Number of columns in the right-hand side input matrix
 * @param[in]      rhs_rows        Number of rows in the right-hand side input matrix
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int16
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int16
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_vec_mat_mult_t_per_ch_s16(const int16_t *lhs,
                                                     const int8_t *rhs,
                                                     const int64_t *bias,
                                                     int16_t *dst,
                                                     const int32_t *dst_multiplier,
                                                     const int32_t *dst_shift,
                                                     const int32_t rhs_cols,
                                                     const int32_t rhs_rows,
                                                     const int32_t activation_min,
                                                     const int32_t activation_max);

/**
 * @brief s16 Vector by s16 Matrix (transposed) multiplication
 *
 * @param[in]      lhs             Input left-hand side vector
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[in]      bias            Input bias
 * @param[out]     dst             Output vector
 * @param[in]      dst_multiplier  Output multiplier
 * @param[in]      dst_shift       Output shift
 * @param[in]      rhs_cols        Number of columns in the right-hand side input matrix
 * @param[in]      rhs_rows        Number of rows in the right-hand side input matrix
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int16
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int16
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_vec_mat_mult_t_s16_s16(const int16_t *lhs,
                                                  const int16_t *rhs,
                                                  const int64_t *bias,
                                                  int16_t *dst,
                                                  const int32_t dst_multiplier,
                                                  const int32_t dst_shift,
                                                  const int32_t rhs_cols,
                                                  const int32_t rhs_rows,
                                                  const int32_t activation_min,
                                                  const int32_t activation_max);

/**
 * @brief s8 Vector by Matrix (transposed) multiplication with s16 output
 *
 * @param[in]      lhs             Input left-hand side vector
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[out]     dst             Output vector
 * @param[in]      lhs_offset      Offset to be added to the input values of the left-hand side
 *                                 vector. Range: -127 to 128
 * @param[in]      scatter_offset  Address offset for dst. First output is stored at 'dst', the
 *                                 second at 'dst + scatter_offset' and so on.
 * @param[in]      dst_multiplier  Output multiplier
 * @param[in]      dst_shift       Output shift
 * @param[in]      rhs_cols        Number of columns in the right-hand side input matrix
 * @param[in]      rhs_rows        Number of rows in the right-hand side input matrix
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int16
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int16
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_nn_vec_mat_mult_t_svdf_s8(const int8_t *lhs,
                                                  const int8_t *rhs,
                                                  int16_t *dst,
                                                  const int32_t lhs_offset,
                                                  const int32_t scatter_offset,
                                                  const int32_t dst_multiplier,
                                                  const int32_t dst_shift,
                                                  const int32_t rhs_cols,
                                                  const int32_t rhs_rows,
                                                  const int32_t activation_min,
                                                  const int32_t activation_max);

/**
 * @brief Depthwise convolution of transposed rhs matrix with 4 lhs matrices. To be used in padded cases where
 *        the padding is -lhs_offset(Range: int8). Dimensions are the same for lhs and rhs.
 *
 * @param[in]      lhs             Input left-hand side matrix
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[in]      lhs_offset      LHS matrix offset(input offset). Range: -127 to 128
 * @param[in]      active_ch       Subset of total_ch processed
 * @param[in]      total_ch        Number of channels in LHS/RHS
 * @param[in]      out_shift       Per channel output shift. Length of vector is equal to number of channels
 * @param[in]      out_mult        Per channel output multiplier. Length of vector is equal to number of channels
 * @param[in]      out_offset      Offset to be added to the output values. Range: -127 to 128
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int8
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int8
 * @param[in]       row_x_col       (row_dimension * col_dimension) of LHS/RHS matrix
 * @param[in]      output_bias     Per channel output bias. Length of vector is equal to number of channels
 * @param[out]     out             Output pointer
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code> if an implementation is available or
 *                 <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> otherwise
 *
 * @note           Tail channel loads and stores are predicated, so channel-indexed arrays are not accessed beyond
 *                @p active_ch.
 */
arm_cmsis_nn_status arm_nn_depthwise_conv_nt_t_padded_s8(const int8_t *lhs,
                                                         const int8_t *rhs,
                                                         const int32_t lhs_offset,
                                                         const int32_t active_ch,
                                                         const int32_t total_ch,
                                                         const int32_t *out_shift,
                                                         const int32_t *out_mult,
                                                         const int32_t out_offset,
                                                         const int32_t activation_min,
                                                         const int32_t activation_max,
                                                         const uint16_t row_x_col,
                                                         const int32_t *const output_bias,
                                                         int8_t *out);

/**
 * @brief Depthwise convolution of transposed rhs matrix with 4 lhs matrices. To be used in non-padded cases.
 *        Dimensions are the same for lhs and rhs.
 *
 * @param[in]  weight_sum_buf      Pointer to the weight sum multiplied by lhs_offset and summed bias buffer
 * @param[in]      lhs             Input left-hand side matrix
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[in]      lhs_offset      LHS matrix offset(input offset). Range: -127 to 128
 * @param[in]      active_ch       Subset of total_ch processed
 * @param[in]      total_ch        Number of channels in LHS/RHS
 * @param[in]      out_shift       Per channel output shift. Length of vector is equal to number of channels.
 * @param[in]      out_mult        Per channel output multiplier. Length of vector is equal to number of channels.
 * @param[in]      out_offset      Offset to be added to the output values. Range: -127 to 128
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int8
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int8
 * @param[in]       row_x_col       (row_dimension * col_dimension) of LHS/RHS matrix
 * @param[in]      output_bias     Per channel output bias. Length of vector is equal to number of channels.
 * @param[out]     out             Output pointer
 *
 * @return         The function returns <code>ARM_CMSIS_NN_SUCCESS</code> if an implementation is available or
 *                 <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> otherwise
 *
 * @note           Tail channel loads and stores are predicated, so channel-indexed arrays are not accessed beyond
 *                @p active_ch.
 */
arm_cmsis_nn_status arm_nn_depthwise_conv_nt_t_s8(const int32_t *weight_sum_buf,
                                                  const int8_t *lhs,
                                                  const int8_t *rhs,
                                                  const int32_t lhs_offset,
                                                  const int32_t active_ch,
                                                  const int32_t total_ch,
                                                  const int32_t *out_shift,
                                                  const int32_t *out_mult,
                                                  const int32_t out_offset,
                                                  const int32_t activation_min,
                                                  const int32_t activation_max,
                                                  const uint16_t row_x_col,
                                                  const int32_t *const output_bias,
                                                  int8_t *out);

/**
 * @brief Necessary conditions of the planar rule that are cheap to test inline: at most 32 channels and stride 1.
 *        A caller can skip arm_nn_depthwise_conv_s8_planar() for layers that fail them without changing which layers
 *        it takes.
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      input_dims      Input tensor dimensions. Format: [1, H, W, C_IN]
 *
 * @return         1 when the layer may take the planar path, 0 when it cannot.
 */
__STATIC_FORCEINLINE int32_t arm_nn_depthwise_conv_s8_planar_candidate(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                                       const cmsis_nn_dims *input_dims)
{
    return input_dims->c <= 32 && dw_conv_params->stride.w == 1 && dw_conv_params->stride.h == 1;
}

/**
 * @brief The gate of arm_convolve_1x1_s8_short_k(): a 1x1 kernel with no padding, unit stride and dilation, filter
 *        depth equal to the input depth, an input depth of 1 to 16, and N, H and W positive. Plain C; it evaluates the
 *        same on every build. The entry also declines C_OUT not positive or unlike the filter's output depth, and
 *        N x H x W x C_OUT, C_OUT x C_IN or C_OUT x 4 (the weight sums' bytes) above INT32_MAX.
 *
 * @param[in]   conv_params   Convolution parameters
 * @param[in]   input_dims    Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]   filter_dims   Filter tensor dimensions. Format: [C_OUT, 1, 1, C_IN]
 *
 * @return      1 when the layer is in the gate, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_is_convolve_s8_1x1_short_k(const cmsis_nn_conv_params *conv_params,
                                                               const cmsis_nn_dims *input_dims,
                                                               const cmsis_nn_dims *filter_dims)
{
    return arm_nn_is_convolve_1x1(conv_params, input_dims, filter_dims) && arm_nn_is_convolve_1x1_fast(conv_params) &&
        (input_dims->c >= 1) && (input_dims->c <= 16) && (input_dims->n > 0) && (input_dims->h > 0) &&
        (input_dims->w > 0);
}

/**
 * @brief The gate of arm_convolve_s8_small_cin(): upscale_dims NULL, input depth 1 to 3 with filter depth equal to it,
 *        dilation 1, a kernel of at least 1x1 with kernel width x depth at most 16 and at most 48 values, and a
 *        positive multiple of 4 output channels. Plain C; it evaluates the same on every build.
 *
 * @param[in]   conv_params   Convolution parameters
 * @param[in]   input_dims    Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]   filter_dims   Filter tensor dimensions. Format: [C_OUT, HK, WK, CK]
 * @param[in]   output_dims   Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[in]   upscale_dims  Upscale tensor dimensions, or NULL
 *
 * @return      1 when the layer is in the gate, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_is_convolve_s8_small_cin(const cmsis_nn_conv_params *conv_params,
                                                             const cmsis_nn_dims *input_dims,
                                                             const cmsis_nn_dims *filter_dims,
                                                             const cmsis_nn_dims *output_dims,
                                                             const cmsis_nn_dims *upscale_dims)
{
    const int64_t kernel_x = filter_dims->w;
    const int64_t kernel_y = filter_dims->h;
    const int64_t input_ch = input_dims->c;
    return (upscale_dims == NULL) && (filter_dims->c == input_ch) && (input_ch >= 1) && (input_ch <= 3) &&
        (conv_params->dilation.w == 1) && (conv_params->dilation.h == 1) && (kernel_x >= 1) && (kernel_y >= 1) &&
        (kernel_x * input_ch <= 16) && (kernel_x * kernel_y * input_ch <= 48) && (output_dims->c > 0) &&
        ((output_dims->c & 3) == 0);
}

/**
 * @brief The gate of arm_convolve_s8_3x3_c16_s1(): upscale_dims NULL, input and filter depth 16, a 3x3 kernel, and
 *        stride and dilation 1. Plain C; it evaluates the same on every build.
 *
 * @param[in]   conv_params   Convolution parameters
 * @param[in]   input_dims    Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]   filter_dims   Filter tensor dimensions. Format: [C_OUT, HK, WK, CK]
 * @param[in]   upscale_dims  Upscale tensor dimensions, or NULL
 *
 * @return      1 when the layer is in the gate, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_is_convolve_s8_3x3_c16_s1(const cmsis_nn_conv_params *conv_params,
                                                              const cmsis_nn_dims *input_dims,
                                                              const cmsis_nn_dims *filter_dims,
                                                              const cmsis_nn_dims *upscale_dims)
{
    return (upscale_dims == NULL) && (input_dims->c == 16) && (filter_dims->c == 16) && (filter_dims->w == 3) &&
        (filter_dims->h == 3) && (conv_params->stride.w == 1) && (conv_params->stride.h == 1) &&
        (conv_params->dilation.w == 1) && (conv_params->dilation.h == 1);
}

/**
 * @brief The group check of the grouped convolutions: C_IN and the filter C are positive, C_OUT is not negative,
 *        C_IN is a whole number of filter depths, and C_OUT a whole number of groups (groups = C_IN / filter C).
 *        Nothing is divided before the depths are known to be positive.
 *
 * @param[in]      input_dims      Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [C_OUT, HK, WK, CK]
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         1 when the dims do not describe whole groups, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_convolve_groups_invalid(const cmsis_nn_dims *input_dims,
                                                            const cmsis_nn_dims *filter_dims,
                                                            const cmsis_nn_dims *output_dims)
{
    return input_dims->c <= 0 || filter_dims->c <= 0 || output_dims->c < 0 || input_dims->c % filter_dims->c != 0 ||
        output_dims->c % (input_dims->c / filter_dims->c) != 0;
}

/**
 * @brief The argument check of arm_convolve_s8() and its direct entries. arm_nn_convolve_groups_invalid() must return
 *        0, and every value the kernels keep or form in a narrower type must fit it (AmbiqAI/ns-cmsis-nn#707):
 *        - C_IN, C_OUT, the input, filter and output W and H, padding and stride are kept as uint16_t. A value is in
 *          [0, UINT16_MAX] exactly when no bit above bit 15 is set, so they are checked with one OR; the filter C, a
 *          divisor of C_IN, then fits too.
 *        - The patch KW * KH * C is at most INT32_MAX / 4, since scratch offsets are formed from it in int32_t, and
 *          the filter, C_OUT patches, and the input and output, H * W and H * W * C each, at most INT32_MAX.
 *        - A tap index, stride * output index - padding + dilation * kernel index, is formed in int32_t: output W
 *          times stride W is at most INT32_MAX / 2 and (KW - 1) times dilation W lies within +-INT32_MAX / 2, and the
 *          same for H. Dilation is kept as int32_t, so on a 1x1 kernel any value is accepted.
 *
 * @param[in]      conv_params     Convolution parameters
 * @param[in]      input_dims      Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [C_OUT, HK, WK, CK]
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         1 when arm_convolve_s8() reports the arguments as an error, 0 otherwise.
 */
int32_t arm_nn_convolve_s8_args_invalid(const cmsis_nn_conv_params *conv_params,
                                        const cmsis_nn_dims *input_dims,
                                        const cmsis_nn_dims *filter_dims,
                                        const cmsis_nn_dims *output_dims);

/**
 * @brief Whether the generic kernels of arm_depthwise_conv_s16(), arm_depthwise_conv_s8() and
 *        arm_depthwise_conv_s4() and the DSP path of arm_depthwise_conv_fast_s16() could wrap the first tap index of
 *        an output, stride * output index - padding, which they keep as int16_t (the s16 MVE kernel keeps it as
 *        int32_t): it stays in [-INT16_MAX, INT16_MAX] when padding and stride are in [0, INT16_MAX] and
 *        (output size - 1) * stride - padding is at most INT16_MAX, in W and in H. See AmbiqAI/ns-cmsis-nn#727 and
 *        #786.
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         1 when the index could wrap, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_depthwise_s16_tap_index_invalid(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                                    const cmsis_nn_dims *output_dims)
{
    return (uint32_t)(dw_conv_params->padding.w | dw_conv_params->padding.h | dw_conv_params->stride.w |
                      dw_conv_params->stride.h) > INT16_MAX ||
        ((int64_t)output_dims->w - 1) * dw_conv_params->stride.w - dw_conv_params->padding.w > INT16_MAX ||
        ((int64_t)output_dims->h - 1) * dw_conv_params->stride.h - dw_conv_params->padding.h > INT16_MAX;
}

/**
 * @brief Whether the MVE kernel of arm_depthwise_conv_s8_opt_channelwise() would wrap its tap count: each block of
 *        four output pixels passes the filter's W * H to a helper as uint16_t.
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @return         1 when the count could wrap, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_dw_opt_s8_mve_taps_invalid(const cmsis_nn_dims *filter_dims,
                                                               const cmsis_nn_dims *output_dims)
{
    return (int64_t)output_dims->w * output_dims->h >= 4 && (int64_t)filter_dims->w * filter_dims->h > UINT16_MAX;
}

/**
 * @brief Whether the int32_t index arithmetic of the s16 depthwise kernels could overflow for a layer: the MVE kernel
 *        shared by arm_depthwise_conv_s16() and arm_depthwise_conv_fast_s16(), and the DSP kernel of the latter.
 *        Every dimension, ch_mult, padding, stride and dilation must be in [0, INT32_MAX / 4], so a sum of four of
 *        them fits int32_t; stride and dilation at least 1; the input and output planes H * W and the input,
 *        filter and output (C * ch_mult channels) at most INT32_MAX elements; a kernel size times its dilation and
 *        an output size times its stride at most INT32_MAX / 2; C * ch_mult at most INT32_MAX / 2; and the MVE
 *        kernel's other steps at most INT32_MAX: filter W * H, filter W * C * ch_mult, stride W * C, and
 *        max(KW, 1) * dilation W * C and max(KH, 1) * dilation H * W * max(C, 1) for its tap rows. The kernels
 *        form these in int32_t and divide by the stride and dilation. See AmbiqAI/ns-cmsis-nn#707 and #787.
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      input_dims      Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         1 when an index could overflow, 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_depthwise_conv_s16_index_invalid(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                                     const cmsis_nn_dims *input_dims,
                                                                     const cmsis_nn_dims *filter_dims,
                                                                     const cmsis_nn_dims *output_dims)
{
    /* INT32_MAX / 4 is 2^29 - 1, so a value is in range exactly when no bit above bit 28 is set (a negative value
       sets bit 31): one OR checks them all. Each product below is formed in 64 bits from values under 2^29, and a
       product of three is formed only once its first two factors are known to be at most INT32_MAX. */
    const uint32_t all =
        (uint32_t)(input_dims->n | input_dims->w | input_dims->h | input_dims->c | dw_conv_params->ch_mult |
                   filter_dims->w | filter_dims->h | dw_conv_params->padding.w | dw_conv_params->padding.h |
                   dw_conv_params->stride.w | dw_conv_params->stride.h | output_dims->w | output_dims->h |
                   dw_conv_params->dilation.w | dw_conv_params->dilation.h);
    if (all > INT32_MAX / 4)
    {
        return 1;
    }
    const uint64_t in_plane = (uint64_t)input_dims->w * (uint64_t)input_dims->h;
    const uint64_t out_plane = (uint64_t)output_dims->w * (uint64_t)output_dims->h;
    const uint64_t out_ch = (uint64_t)input_dims->c * (uint64_t)dw_conv_params->ch_mult;
    const uint64_t taps = (uint64_t)filter_dims->w * (uint64_t)filter_dims->h;
    const uint64_t reach_w = (uint64_t)ARM_NN_MAX(filter_dims->w, 1) * (uint64_t)dw_conv_params->dilation.w;
    const uint64_t reach_h = (uint64_t)ARM_NN_MAX(filter_dims->h, 1) * (uint64_t)dw_conv_params->dilation.h;
    const uint64_t in_row = (uint64_t)input_dims->w * (uint64_t)ARM_NN_MAX(input_dims->c, 1);
    return dw_conv_params->stride.w < 1 || dw_conv_params->stride.h < 1 || dw_conv_params->dilation.w < 1 ||
        dw_conv_params->dilation.h < 1 || in_plane > INT32_MAX || in_plane * (uint64_t)input_dims->c > INT32_MAX ||
        out_plane > INT32_MAX || out_ch > INT32_MAX / 2 || out_plane * out_ch > INT32_MAX || taps > INT32_MAX ||
        taps * out_ch > INT32_MAX || (uint64_t)filter_dims->w * (uint64_t)dw_conv_params->dilation.w > INT32_MAX / 2 ||
        (uint64_t)filter_dims->h * (uint64_t)dw_conv_params->dilation.h > INT32_MAX / 2 ||
        (uint64_t)output_dims->w * (uint64_t)dw_conv_params->stride.w > INT32_MAX / 2 ||
        (uint64_t)output_dims->h * (uint64_t)dw_conv_params->stride.h > INT32_MAX / 2 ||
        (uint64_t)filter_dims->w * out_ch > INT32_MAX ||
        (uint64_t)dw_conv_params->stride.w * (uint64_t)input_dims->c > INT32_MAX ||
        reach_w * (uint64_t)input_dims->c > INT32_MAX || in_row > INT32_MAX || reach_h * in_row > INT32_MAX;
}

/**
 * @brief Whether the generic kernel of arm_depthwise_conv_s16() cannot take a layer that
 *        arm_nn_depthwise_conv_s16_index_invalid() accepts, or the generic kernel of arm_depthwise_conv_s8() cannot
 *        take a layer: they take every dimension, ch_mult, padding, stride and dilation as uint16_t, so each must be
 *        in [0, UINT16_MAX]. See AmbiqAI/ns-cmsis-nn#707 and #786.
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      input_dims      Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         1 when a value is outside [0, UINT16_MAX], 0 otherwise.
 */
__STATIC_FORCEINLINE int32_t arm_nn_depthwise_conv_s16_args_invalid(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                                    const cmsis_nn_dims *input_dims,
                                                                    const cmsis_nn_dims *filter_dims,
                                                                    const cmsis_nn_dims *output_dims)
{
    /* A value is in range exactly when no bit above bit 15 is set, so they are checked with one OR */
    return (uint32_t)(input_dims->n | input_dims->w | input_dims->h | input_dims->c | dw_conv_params->ch_mult |
                      filter_dims->w | filter_dims->h | dw_conv_params->padding.w | dw_conv_params->padding.h |
                      dw_conv_params->stride.w | dw_conv_params->stride.h | output_dims->w | output_dims->h |
                      dw_conv_params->dilation.w | dw_conv_params->dilation.h) > UINT16_MAX;
}

/**
 * @brief Plane size in bytes that arm_nn_depthwise_conv_s8_planar() needs for a layer, or -1 when the layer is not
 *        one it takes. The rule is plain C and evaluates the same on every build.
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      input_dims      Input tensor dimensions. Format: [1, H, W, C_IN]
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [1, H, W, C_OUT]
 *
 * @return         The plane size in bytes, or -1.
 */
int32_t arm_nn_depthwise_conv_s8_planar_bytes(const cmsis_nn_dw_conv_params *dw_conv_params,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *filter_dims,
                                              const cmsis_nn_dims *output_dims);

/**
 * @brief s8 depthwise convolution with channel multiplier 1 and stride 1, vectorized across the output pixels of
 *        one channel plane instead of across channels. It serves the few-channel and 1xk layers of
 *        arm_depthwise_conv_s8_opt(), with the same scratch buffer and weight sums.
 *
 * @param[in, out] ctx             Scratch buffer of arm_depthwise_conv_s8_opt_get_buffer_size() bytes
 * @param[in]      weight_sum_ctx  Per-channel weight sums from arm_depthwise_convolve_weight_sum(), bias included
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      quant_params    Per-channel quantization parameters
 * @param[in]      input_dims      Input tensor dimensions. Format: [1, H, W, C_IN]
 * @param[in]      input           Input data pointer
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      kernel          Filter data pointer
 * @param[in]      output_dims     Output tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[out]     output          Output data pointer
 *
 * @return         <code>ARM_CMSIS_NN_SUCCESS</code> when the layer was computed, or
 *                 <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> when it is not one this path takes or its plane does not
 *                 fit in ctx->size (then nothing is written), or MVE is not available.
 */
arm_cmsis_nn_status arm_nn_depthwise_conv_s8_planar(const cmsis_nn_context *ctx,
                                                    const cmsis_nn_context *weight_sum_ctx,
                                                    const cmsis_nn_dw_conv_params *dw_conv_params,
                                                    const cmsis_nn_per_channel_quant_params *quant_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const int8_t *input,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const int8_t *kernel,
                                                    const cmsis_nn_dims *output_dims,
                                                    int8_t *output);

/**
 * @brief s8 depthwise convolution with channel multiplier 1 for few channels. It reads the input in place, four
 *        output pixels at a time, instead of building im2col columns. It serves arm_depthwise_conv_s8_opt().
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      quant_params    Per-channel quantization parameters
 * @param[in]      input_dims      Input tensor dimensions. Format: [1, H, W, C_IN]
 * @param[in]      input           Input data pointer
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      kernel          Filter data pointer
 * @param[in]      weight_sum      Per-channel weight sums from arm_depthwise_convolve_weight_sum(), bias included
 * @param[in]      output_dims     Output tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[out]     output          Output data pointer
 *
 * @return         <code>ARM_CMSIS_NN_SUCCESS</code> when the layer was computed, or
 *                 <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> when it is not one this path takes (then nothing is
 *                 written), or MVE is not available.
 */
arm_cmsis_nn_status arm_nn_depthwise_conv_s8_direct(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                    const cmsis_nn_per_channel_quant_params *quant_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const int8_t *input,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const int8_t *kernel,
                                                    const int32_t *weight_sum,
                                                    const cmsis_nn_dims *output_dims,
                                                    int8_t *output);

/**
 * @brief s8 depthwise convolution vectorized across output channels with MVE. It takes any channel multiplier,
 *        batch count, stride, padding and dilation, and gives the same result as arm_depthwise_conv_s8().
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      quant_params    Per-channel quantization parameters
 * @param[in]      input_dims      Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input           Input data pointer
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      kernel          Filter data pointer
 * @param[in]      bias            Bias data pointer, or NULL
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output          Output data pointer
 *
 * @return         <code>ARM_CMSIS_NN_SUCCESS</code>, or <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> without MVE, in
 *                 which case nothing is written.
 */
arm_cmsis_nn_status arm_nn_depthwise_conv_s8_mve(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                 const cmsis_nn_per_channel_quant_params *quant_params,
                                                 const cmsis_nn_dims *input_dims,
                                                 const int8_t *input,
                                                 const cmsis_nn_dims *filter_dims,
                                                 const int8_t *kernel,
                                                 const int32_t *bias,
                                                 const cmsis_nn_dims *output_dims,
                                                 int8_t *output);

/**
 * @brief Depthwise convolution of transposed rhs matrix with 4 lhs matrices. To be used in non-padded cases. rhs
 * consists of packed int4 data. Dimensions are the same for lhs and rhs.
 *
 * @param[in]      lhs             Input left-hand side matrix
 * @param[in]      rhs             Input right-hand side matrix (transposed). Consists of int4 data packed in an int8
 * buffer.
 * @param[in]      lhs_offset      LHS matrix offset(input offset). Range: -127 to 128
 * @param[in]      active_ch       Subset of total_ch processed
 * @param[in]      total_ch        Number of channels in LHS/RHS
 * @param[in]      out_shift       Per channel output shift. Length of vector is equal to number of channels.
 * @param[in]      out_mult        Per channel output multiplier. Length of vector is equal to number of channels.
 * @param[in]      out_offset      Offset to be added to the output values. Range: -127 to 128
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int8
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int8
 * @param[in]       row_x_col       (row_dimension * col_dimension) of LHS/RHS matrix
 * @param[in]      output_bias     Per channel output bias. Length of vector is equal to number of channels.
 * @param[out]     out             Output pointer
 *
 * @return         The function returns one of the two
 *                  - Updated output pointer if an implementation is available
 *                  - NULL if no implementation is available.
 *
 * @note           Tail channel loads and stores are predicated, so channel-indexed arrays are not accessed beyond
 *                @p active_ch.
 */
arm_cmsis_nn_status arm_nn_depthwise_conv_nt_t_s4(const int8_t *lhs,
                                                  const int8_t *rhs,
                                                  const int32_t lhs_offset,
                                                  const int32_t active_ch,
                                                  const int32_t total_ch,
                                                  const int32_t *out_shift,
                                                  const int32_t *out_mult,
                                                  const int32_t out_offset,
                                                  const int32_t activation_min,
                                                  const int32_t activation_max,
                                                  const uint16_t row_x_col,
                                                  const int32_t *const output_bias,
                                                  int8_t *out);

/**
 * @brief Depthwise convolution of transposed rhs matrix with 4 lhs matrices. To be used in non-padded cases.
 *        Dimensions are the same for lhs and rhs.
 *
 * @param[in]      lhs             Input left-hand side matrix
 * @param[in]      rhs             Input right-hand side matrix (transposed)
 * @param[in]      num_ch          Number of channels in LHS/RHS
 * @param[in]      out_shift       Per channel output shift. Length of vector is equal to number of channels.
 * @param[in]      out_mult        Per channel output multiplier. Length of vector is equal to number of channels.
 * @param[in]      activation_min  Minimum value to clamp the output to. Range: int8
 * @param[in]      activation_max  Maximum value to clamp the output to. Range: int8
 * @param[in]       row_x_col       (row_dimension * col_dimension) of LHS/RHS matrix
 * @param[in]      output_bias     Per channel output bias. Length of vector is equal to number of channels.
 * @param[out]     out             Output pointer
 *
 * @return         The function returns one of the two
 *                  - Updated output pointer if an implementation is available
 *                  - NULL if no implementation is available.
 *
 * @note           Tail channel loads and stores are predicated, so channel-indexed arrays are not accessed beyond
 *                @p num_ch.
 */
int16_t *arm_nn_depthwise_conv_nt_t_s16(const int16_t *lhs,
                                        const int8_t *rhs,
                                        const uint16_t num_ch,
                                        const int32_t *out_shift,
                                        const int32_t *out_mult,
                                        const int32_t activation_min,
                                        const int32_t activation_max,
                                        const uint16_t row_x_col,
                                        const int64_t *const output_bias,
                                        int16_t *out);

/**
 * @brief Row of s8 scalars multiplicated with a s8 matrix ad accumulated into a s32 rolling scratch buffer.
 * Helpfunction for transposed convolution.
 *
 * @param[in]      lhs             Input left-hand side scalars
 * @param[in]      rhs             Input right-hand side matrix
 * @param[out]     output_start    Output buffer start
 * @param[in]      output_index    Output buffer current index
 * @param[in]      output_max      Output buffer size
 * @param[in]      rhs_rows        Number of rows in rhs matrix
 * @param[in]      rhs_cols        Number of columns in rhs matrix
 * @param[in]      input_channels  Number of input channels
 * @param[in]      output_channels Number of output channels
 * @param[in]      lhs_offset      Offset added to lhs before multiplication
 * @param[in]      row_offset      Address offset between each row of data output
 * @param[in]      input_x         Length of lhs scalar row.
 * @param[in]      stride_x        Address offset between each scalar-matrix multiplication result.
 * @param[in]      skip_row_top    Skip rows on top of the filter, used for padding.
 * @param[in]      skip_row_bottom Skip rows in the bottom of the filter, used for padding.
 *
 * @return         The function returns ARM_CMSIS_NN_SUCCESS
 *
 * @note           Rolling buffer refers to how the function wraps around the scratch buffer, e.g. it starts writing at
 * [output_start + output_index], writes to [output_start + output_max] and then continues at [output_start] again.
 */
arm_cmsis_nn_status arm_nn_transpose_conv_row_s8_s32(const int8_t *lhs,
                                                     const int8_t *rhs,
                                                     int32_t *output_start,
                                                     const int32_t output_index,
                                                     const int32_t output_max,
                                                     const int32_t rhs_rows,
                                                     const int32_t rhs_cols,
                                                     const int32_t input_channels,
                                                     const int32_t output_channels,
                                                     const int32_t lhs_offset,
                                                     const int32_t row_offset,
                                                     const int32_t input_x,
                                                     const int32_t stride_x,
                                                     const int32_t skip_row_top,
                                                     const int32_t skip_row_bottom);

/**
  @brief         Read 2 s16 elements and post increment pointer.
  @param[in, out] in_q15  Pointer to pointer that holds address of input. Advanced past the elements read.
  @return        q31 value
 */
__STATIC_FORCEINLINE int32_t arm_nn_read_q15x2_ia(const int16_t **in_q15)
{
    int32_t val;

    memcpy(&val, *in_q15, 4);
    *in_q15 += 2;

    return (val);
}

/**
  @brief         Read 4 s8 from s8 pointer and post increment pointer.
  @param[in, out] in_s8      Pointer to pointer that holds address of input. Advanced past the elements read.
  @return        q31 value
 */
__STATIC_FORCEINLINE int32_t arm_nn_read_s8x4_ia(const int8_t **in_s8)
{
    int32_t val;
    memcpy(&val, *in_s8, 4);
    *in_s8 += 4;

    return (val);
}

/**
  @brief         Read 2 s8 from s8 pointer and post increment pointer.
  @param[in, out] in_s8   Pointer to pointer that holds address of input. Advanced past the elements read.
  @return        q31      value
 */
__STATIC_FORCEINLINE int32_t arm_nn_read_s8x2_ia(const int8_t **in_s8)
{
    int32_t val;
    memcpy(&val, *in_s8, 2);
    *in_s8 += 2;

    return (val);
}

/**
  @brief         Read 2 int16 values from int16 pointer.
  @param[in]     in     pointer to address of input.
  @return        s32    value
 */
__STATIC_FORCEINLINE int32_t arm_nn_read_s16x2(const int16_t *in)
{
    int32_t val;
    memcpy(&val, in, 4);

    return (val);
}

/**
  @brief         Read 4 s8 values.
  @param[in]     in_s8       pointer to address of input.
  @return        s32 value
 */
__STATIC_FORCEINLINE int32_t arm_nn_read_s8x4(const int8_t *in_s8)
{
    int32_t val;
    memcpy(&val, in_s8, 4);

    return (val);
}
/**
  @brief         Read 2 s8 values.
  @param[in]     in_s8    pointer to address of input.
  @return        s32      value
 */
__STATIC_FORCEINLINE int32_t arm_nn_read_s8x2(const int8_t *in_s8)
{
    int32_t val;
    memcpy(&val, in_s8, 2);

    return (val);
}

/**
  @brief         Write four s8 to s8 pointer and increment pointer afterwards.
  @param[in, out] in      Double pointer to destination. Advanced past the bytes written.
  @param[in]     value    Four bytes to copy
 */
__STATIC_FORCEINLINE void arm_nn_write_s8x4_ia(int8_t **in, int32_t value)
{
    memcpy(*in, &value, 4);
    *in += 4;
}

#if !defined(ARM_NN_WORD_COPY) && defined(__clang__) && !defined(__ARMCC_VERSION) &&                                   \
    defined(__ARM_FEATURE_UNALIGNED) &&                                                                                \
    (defined(__ARM_ARCH_7M__) || defined(__ARM_ARCH_7EM__) || defined(__ARM_ARCH_8M_MAIN__))
    /* ATfE 22.1 ships only size-optimised C libraries for these architectures, whose memcpy and memset move one byte
     * at a time, so the copy and fill helpers below use arm_nn_copy_words_s8() and arm_nn_fill_words_s8() instead.
     * Other toolchains and architectures keep their C library. A build or test may also define the macro itself. */
    #define ARM_NN_WORD_COPY
#endif

/* Where ARM_NN_WORD_COPY makes the copy and fill helpers calls (it does not on MVE, whose helpers stay inline loops),
 * arm_convolve_s8 fills each output pixel's im2col taps for a filter depth of 1 and 4 or more taps with
 * arm_nn_im2col_depth1_s8, one call per pixel instead of one per tap. Other layers run the original code. */
#if defined(ARM_NN_WORD_COPY) && !defined(ARM_MATH_MVEI)
    #define ARM_NN_DEPTH1_STORE (1)
#else
    #define ARM_NN_DEPTH1_STORE (0)
#endif

#if ARM_NN_DEPTH1_STORE
/**
 * @brief           The im2col taps of one output pixel for an input depth of 1: an in-bounds tap copies its element
 *                  and a padded tap stores the pad value. Out of line, so that the convolution keeps its own loop
 *                  for deeper inputs exactly as it is.
 *
 * @param[out]      dst         First tap to write; kernel_x * kernel_y taps are written
 * @param[in]       src         Element (0, 0) of the channel to gather
 * @param[in]       stride      Elements between horizontally adjacent input pixels
 * @param[in]       input_x     Input width
 * @param[in]       input_y     Input height
 * @param[in]       base_x      Input x of the first tap (may be negative)
 * @param[in]       base_y      Input y of the first tap (may be negative)
 * @param[in]       kernel_x    Taps per row
 * @param[in]       kernel_y    Rows of taps
 * @param[in]       dilation_x  Input step between taps in a row
 * @param[in]       dilation_y  Input step between rows of taps
 * @param[in]       pad         Value of a padded tap
 *
 * @return          The tap after the last one written.
 */
__attribute__((noinline, unused)) static int8_t *arm_nn_im2col_depth1_s8(int8_t *dst,
                                                                         const int8_t *src,
                                                                         const int32_t stride,
                                                                         const int32_t input_x,
                                                                         const int32_t input_y,
                                                                         const int32_t base_x,
                                                                         const int32_t base_y,
                                                                         const int32_t kernel_x,
                                                                         const int32_t kernel_y,
                                                                         const int32_t dilation_x,
                                                                         const int32_t dilation_y,
                                                                         const int8_t pad)
{
    for (int32_t i_ker_y = 0; i_ker_y < kernel_y; i_ker_y++)
    {
        const int32_t k_y = base_y + dilation_y * i_ker_y;
        for (int32_t i_ker_x = 0; i_ker_x < kernel_x; i_ker_x++)
        {
            const int32_t k_x = base_x + dilation_x * i_ker_x;
            *dst++ =
                (k_y < 0 || k_y >= input_y || k_x < 0 || k_x >= input_x) ? pad : src[(k_y * input_x + k_x) * stride];
        }
    }
    return dst;
}
#endif

#if defined(ARM_NN_WORD_COPY)

/**
 * @brief           Copy bytes a word at a time.
 * @param[out]      dst         Destination pointer. Any alignment.
 * @param[in]       src         Source pointer. Any alignment; must not overlap dst.
 * @param[in]       block_size  Number of bytes to copy.
 *
 * @details         Kept out of line, so that clang does not unroll and version it into every caller's loops, and
 *                  unrolled to four words with a loop-free tail, so that clang does not turn it back into a memcpy
 *                  call.
 */
__attribute__((noinline, unused)) static void arm_nn_copy_words_s8(int8_t *dst, const int8_t *src, uint32_t block_size)
{
    /* Copies of a few bytes (im2col with an input depth of 1 to 3) skip the word loop */
    if (block_size < 4)
    {
        if (block_size & 2)
        {
            dst[0] = src[0];
            dst[1] = src[1];
            dst += 2;
            src += 2;
        }
        if (block_size & 1)
        {
            dst[0] = src[0];
        }
        return;
    }
    while (block_size >= 16)
    {
        const int32_t a = arm_nn_read_s8x4_ia(&src);
        const int32_t b = arm_nn_read_s8x4_ia(&src);
        const int32_t c = arm_nn_read_s8x4_ia(&src);
        const int32_t d = arm_nn_read_s8x4_ia(&src);
        arm_nn_write_s8x4_ia(&dst, a);
        arm_nn_write_s8x4_ia(&dst, b);
        arm_nn_write_s8x4_ia(&dst, c);
        arm_nn_write_s8x4_ia(&dst, d);
        block_size -= 16;
    }
    if (block_size & 8)
    {
        const int32_t a = arm_nn_read_s8x4_ia(&src);
        const int32_t b = arm_nn_read_s8x4_ia(&src);
        arm_nn_write_s8x4_ia(&dst, a);
        arm_nn_write_s8x4_ia(&dst, b);
    }
    if (block_size & 4)
    {
        arm_nn_write_s8x4_ia(&dst, arm_nn_read_s8x4_ia(&src));
    }
    if (block_size & 2)
    {
        dst[0] = src[0];
        dst[1] = src[1];
        dst += 2;
        src += 2;
    }
    if (block_size & 1)
    {
        dst[0] = src[0];
    }
}

/**
 * @brief           Fill bytes with a repeating four-byte pattern, a word at a time.
 * @param[out]      dst         Destination pointer. Any alignment.
 * @param[in]       pattern     Four bytes, stored in memory order and repeated from dst onwards.
 * @param[in]       block_size  Number of bytes to fill.
 *
 * @details         Out of line and unrolled for the same reasons as arm_nn_copy_words_s8().
 */
__attribute__((noinline, unused)) static void
arm_nn_fill_words_s8(int8_t *dst, const int32_t pattern, uint32_t block_size)
{
    /* Hide the pattern's value: with a constant fill (zero padding, say) clang would turn the stores below back
       into a memset call */
    int32_t word = pattern;
    __asm("" : "+r"(word));
    int8_t bytes[4];
    memcpy(bytes, &word, 4);
    /* Fills of a few bytes skip the word loop */
    if (block_size < 4)
    {
        if (block_size & 2)
        {
            dst[0] = bytes[0];
            dst[1] = bytes[1];
            dst += 2;
        }
        if (block_size & 1)
        {
            dst[0] = bytes[block_size & 2];
        }
        return;
    }
    while (block_size >= 16)
    {
        arm_nn_write_s8x4_ia(&dst, word);
        arm_nn_write_s8x4_ia(&dst, word);
        arm_nn_write_s8x4_ia(&dst, word);
        arm_nn_write_s8x4_ia(&dst, word);
        block_size -= 16;
    }
    if (block_size & 8)
    {
        arm_nn_write_s8x4_ia(&dst, word);
        arm_nn_write_s8x4_ia(&dst, word);
    }
    if (block_size & 4)
    {
        arm_nn_write_s8x4_ia(&dst, word);
    }
    if (block_size & 2)
    {
        dst[0] = bytes[0];
        dst[1] = bytes[1];
        dst += 2;
    }
    if (block_size & 1)
    {
        dst[0] = bytes[block_size & 2];
    }
}
#endif

/**
 * @brief           memset, a vector loop on MVE and a word loop where ARM_NN_WORD_COPY is defined
 * @param[in, out]  dst         Destination pointer
 * @param[in]       val         Value to set
 * @param[in]       block_size  Number of bytes to copy.
 *
 */
__STATIC_FORCEINLINE void arm_memset_s8(int8_t *dst, const int8_t val, uint32_t block_size)
{
#if defined(ARM_MATH_MVEI)
    __asm volatile("   vdup.8                  q0, %[set_val]             \n"
                   "   wlstp.8                 lr, %[cnt], 1f             \n"
                   "2:                                                    \n"
                   "   vstrb.8                 q0, [%[in]], #16            \n"
                   "   letp                    lr, 2b                     \n"
                   "1:                                                    \n"
                   : [in] "+r"(dst)
                   : [cnt] "r"(block_size), [set_val] "r"(val)
                   : "q0", "memory", "r14");
#elif defined(ARM_NN_WORD_COPY)
    arm_nn_fill_words_s8(dst, (int32_t)((uint8_t)val * 0x01010101U), block_size);
#else
    memset(dst, val, block_size);
#endif
}

/**
 * @brief           memset for 16-bit data, a vector loop on MVE and a word loop where ARM_NN_WORD_COPY is defined
 * @param[in, out]  dst         Destination pointer.
 * @param[in]       val         16-bit value to set.
 * @param[in]       block_size  Number of int16_t values to set.
 */
__STATIC_FORCEINLINE void arm_memset_s16(int16_t *dst, const int16_t val, uint32_t block_size)
{
#if defined(ARM_MATH_MVEI)
    __asm volatile(
        "   vdup.16                 q0, %[set_val]             \n" /* Duplicate 'val' into all 8 lanes of q0 */
        "   wlstp.16                lr, %[cnt], 1f             \n" /* Initialize loop predicate using the number of
                                                                      halfwords */
        "2:                                                    \n"
        "   vstrh.16                q0, [%[in]], #16           \n" /* Store eight int16_t (16 bytes) from q0;
                                                                      post-increment pointer by 16 bytes */
        "   letp                    lr, 2b                     \n" /* Loop: decrement predicate counter and branch if
                                                                      not done */
        "1:                                                    \n"
        : [in] "+r"(dst)
        : [cnt] "r"(block_size), [set_val] "r"(val)
        : "q0", "memory", "r14");
#elif defined(ARM_NN_WORD_COPY)
    arm_nn_fill_words_s8((int8_t *)dst, (int32_t)((uint16_t)val * 0x00010001U), block_size * sizeof(int16_t));
#else
    for (uint32_t i = 0; i < block_size; i++)
    {
        dst[i] = val;
    }
#endif
}

#if defined(ARM_MATH_DSP)

/**
 * @brief read and expand one s4 word into two s8 words.
 * @param[in]      source          Pointer to two bytes holding four packed s4 values
 * @param[out]     out1            First pair of expanded values, packed as two int16 lanes
 * @param[out]     out2            Second pair of expanded values, packed as two int16 lanes
 */
__STATIC_FORCEINLINE void read_and_pad_s4(const int8_t *source, int32_t *out1, int32_t *out2)
{
    int16_t in = arm_nn_read_s8x2(source);
    int32_t inA = (in & 0x00FF) | ((in & 0xFF00) << 8);

    *out1 = SXTB16_RORn(__sxtb16(inA << 4), 4);
    *out2 = SXTB16_RORn(__sxtb16(inA), 4);
}

/**
 * @brief read and expand one s4 word into two s8 words.
 * @details   The s4 elements are not evenly aligned on the byte boundary, so 3 bytes need to be read instead of 2.
 *            In other words first nibble to read start at the middle of a byte.
 *            byte index, s4 element
 *            0,          s4_x
 *            0,          s4_0
 *            1,          s4_1
 *            1,          s4_2
 *            2,          s4_3
 *            2,          s4_x
 * @param[in]      source          Pointer to three bytes holding the four unaligned packed s4 values
 * @param[out]     out1            First pair of expanded values, packed as two int16 lanes
 * @param[out]     out2            Second pair of expanded values, packed as two int16 lanes
 */
__STATIC_FORCEINLINE void read_and_pad_s4_uneven(const int8_t *source, int32_t *out1, int32_t *out2)
{
    int32_t inA1 = (source[0] & 0xFF) | ((source[1] & 0xFF) << 16);
    int32_t inA2 = (source[1] & 0xFF) | ((source[2] & 0xFF) << 16);

    *out1 = SXTB16_RORn(__sxtb16(inA2 << 4), 4);
    *out2 = SXTB16_RORn(__sxtb16(inA1), 4);
}

/**
 * @brief read and expand one s4 word into two s16 words with ordering.
 * @param[in]      source          Pointer to two bytes holding four packed s4 values
 * @param[out]     out1            First pair of expanded values, packed as two int16 lanes
 * @param[out]     out2            Second pair of expanded values, packed as two int16 lanes
 */
__STATIC_FORCEINLINE void read_and_pad_s4_ordered(const int8_t *source, int32_t *out1, int32_t *out2)
{
    int16_t in = arm_nn_read_s8x2(source);
    int32_t inA = (in & 0x00FF) | ((in & 0xFF00) << 8);
    int32_t inAbuf1 = SXTB16_RORn(__sxtb16(inA), 4);
    int32_t inAbuf2 = SXTB16_RORn(__sxtb16(inA << 4), 4);
    #ifndef ARM_MATH_BIG_ENDIAN
    *out2 = (int32_t)(PKHTB(inAbuf1, inAbuf2, 16));
    *out1 = (int32_t)(PKHBT(inAbuf2, inAbuf1, 16));
    #else
    *out1 = (int32_t)(PKHTB(inAbuf1, inAbuf2, 16));
    *out2 = (int32_t)(PKHBT(inAbuf2, inAbuf1, 16));
    #endif
}

/**
 * @brief read and expand one s8 word into two s16 words with ordering.
 * @param[in]      source          Pointer to four s8 values
 * @param[out]     out1            First pair of expanded values, packed as two int16 lanes
 * @param[out]     out2            Second pair of expanded values, packed as two int16 lanes
 * @return         <code>source</code> advanced by four bytes
 */
__STATIC_FORCEINLINE const int8_t *read_and_pad(const int8_t *source, int32_t *out1, int32_t *out2)
{
    int32_t inA = arm_nn_read_s8x4_ia(&source);
    int32_t inAbuf1 = SXTB16_RORn((uint32_t)inA, 8);
    int32_t inAbuf2 = SXTB16(inA);

    #ifndef ARM_MATH_BIG_ENDIAN
    *out2 = (int32_t)(PKHTB(inAbuf1, inAbuf2, 16));
    *out1 = (int32_t)(PKHBT(inAbuf2, inAbuf1, 16));
    #else
    *out1 = (int32_t)(PKHTB(inAbuf1, inAbuf2, 16));
    *out2 = (int32_t)(PKHBT(inAbuf2, inAbuf1, 16));
    #endif

    return source;
}

/**
 * @brief read and expand one s8 word into two s16 words with ordering and addition.
 * @param[in]      source          Pointer to four s8 values
 * @param[out]     out1            First pair of expanded values plus <code>add</code>, packed as two int16 lanes
 * @param[out]     out2            Second pair of expanded values plus <code>add</code>, packed as two int16 lanes
 * @param[in]      add             Two packed int16 lanes added to each expanded pair
 */
__STATIC_FORCEINLINE void read_pad_and_add_s8(const int8_t *source, int32_t *out1, int32_t *out2, const uint32_t add)
{
    int32_t inA = arm_nn_read_s8x4(source);
    int32_t inAbuf1 = SXTAB16_RORn(add, (uint32_t)inA, 8);
    int32_t inAbuf2 = SXTAB16(add, inA);

    #ifndef ARM_MATH_BIG_ENDIAN
    *out2 = (int32_t)(PKHTB(inAbuf1, inAbuf2, 16));
    *out1 = (int32_t)(PKHBT(inAbuf2, inAbuf1, 16));
    #else
    *out1 = (int32_t)(PKHTB(inAbuf1, inAbuf2, 16));
    *out2 = (int32_t)(PKHBT(inAbuf2, inAbuf1, 16));
    #endif
}

/**
 * @brief read and expand two bytes into one word with ordering.
 * @param[in]      source          Pointer to two s8 values
 * @param[out]     out             Expanded values, packed as two int16 lanes
 */
__STATIC_FORCEINLINE void read_and_pad_s8x2(const int8_t *source, int32_t *out)
{
    int16_t in = arm_nn_read_s8x2(source);
    int32_t inA = (in & 0x00FF) | ((in & 0xFF00) << 8);
    *out = SXTB16(inA);
}

/**
 * @brief read and expand two bytes into one word with ordering and addition.
 * @param[in]      source          Pointer to two s8 values
 * @param[out]     out             Expanded values plus <code>add</code>, packed as two int16 lanes
 * @param[in]      add             Two packed int16 lanes added to the expanded pair
 */
__STATIC_FORCEINLINE void read_pad_and_add_s8x2(const int8_t *source, int32_t *out, const uint32_t add)
{
    int16_t in = arm_nn_read_s8x2(source);
    int32_t inA = (in & 0x00FF) | ((in & 0xFF00) << 8);
    *out = SXTAB16(add, inA);
}

/**
 * @brief read and expand one s8 word into two s16 words with no additional ordering.
 * @param[in]      source          s8 value broadcast to all four lanes before expansion
 * @param[out]     out1            First pair of expanded values, packed as two int16 lanes
 * @param[out]     out2            Second pair of expanded values, packed as two int16 lanes
 */
__STATIC_FORCEINLINE void read_and_pad_reordered_scalar(const int8_t source, int32_t *out1, int32_t *out2)
{
    int32_t inA;
    arm_memset_s8((int8_t *)&inA, source, sizeof(int32_t));
    #ifndef ARM_MATH_BIG_ENDIAN
    *out2 = SXTB16(ROR((uint32_t)inA, 8));
    *out1 = SXTB16(inA);
    #else
    *out1 = SXTB16(ROR((uint32_t)inA, 8));
    *out2 = SXTB16(inA);
    #endif
}

/**
 * @brief read and expand one s8 word into two s16 words with no additional ordering.
 * @param[in]      source          Pointer to four s8 values
 * @param[out]     out1            First pair of expanded values, packed as two int16 lanes
 * @param[out]     out2            Second pair of expanded values, packed as two int16 lanes
 * @return         <code>source</code> advanced by four bytes
 */
__STATIC_FORCEINLINE const int8_t *read_and_pad_reordered(const int8_t *source, int32_t *out1, int32_t *out2)
{
    int32_t inA = arm_nn_read_s8x4_ia(&source);
    #ifndef ARM_MATH_BIG_ENDIAN
    *out2 = SXTB16(ROR((uint32_t)inA, 8));
    *out1 = SXTB16(inA);
    #else
    *out1 = SXTB16(ROR((uint32_t)inA, 8));
    *out2 = SXTB16(inA);
    #endif

    return source;
}

#endif

/**
 * @brief Matrix-multiplication function for convolution with per-channel requantization and 4 bit weights.
 * @param[in]       input_a            pointer to operand A, int8 packed with 2x int4.
 * @param[in]       input_b            pointer to operand B, always consists of 2 vectors.
 * @param[in]       output_ch          number of rows of A
 * @param[in]       out_shift          pointer to per output channel requantization shift parameter.
 * @param[in]       out_mult           pointer to per output channel requantization multiplier parameter.
 * @param[in]       out_offset         output tensor offset.
 * @param[in]       activation_min     minimum value to clamp the output to. Range : int8
 * @param[in]       activation_max     maximum value to clamp the output to. Range : int8
 * @param[in]       num_col_a          number of columns of A
 * @param[in]       output_bias        per output channel bias. Range : int32
 * @param[in,out]   out_0              pointer to output
 * @return     The function returns one of the two
 *              1. The incremented output pointer for a successful operation or
 *              2. NULL if implementation is not available.
 *
 * @details   This function does the matrix multiplication of weight matrix for all output channels
 *            with 2 columns from im2col and produces two elements/output_channel. The outputs are
 *            clamped in the range provided by activation min and max.
 *            Supported framework: TensorFlow Lite micro.
 */
int8_t *arm_nn_mat_mult_kernel_s4_s16(const int8_t *input_a,
                                      const int16_t *input_b,
                                      const uint16_t output_ch,
                                      const int32_t *out_shift,
                                      const int32_t *out_mult,
                                      const int32_t out_offset,
                                      const int32_t activation_min,
                                      const int32_t activation_max,
                                      const int32_t num_col_a,
                                      const int32_t *const output_bias,
                                      int8_t *out_0);
/**
 * @brief Matrix-multiplication function for convolution with per-channel requantization.
 * @param[in]       input_a            pointer to operand A
 * @param[in]       input_b            pointer to operand B, always consists of 2 vectors.
 * @param[in]       output_ch          number of rows of A
 * @param[in]       out_shift          pointer to per output channel requantization shift parameter.
 * @param[in]       out_mult           pointer to per output channel requantization multiplier parameter.
 * @param[in]       out_offset         output tensor offset.
 * @param[in]       activation_min     minimum value to clamp the output to. Range : int8
 * @param[in]       activation_max     maximum value to clamp the output to. Range : int8
 * @param[in]       num_col_a          number of columns of A
 * @param[in]       aligned_num_col_a  number of columns of A aligned by 4
 * @param[in]       output_bias        per output channel bias. Range : int32
 * @param[in,out]   out_0              pointer to output
 * @return     The function returns one of the two
 *              1. The incremented output pointer for a successful operation or
 *              2. NULL if implementation is not available.
 *
 * @details   This function does the matrix multiplication of weight matrix for all output channels
 *            with 2 columns from im2col and produces two elements/output_channel. The outputs are
 *            clamped in the range provided by activation min and max.
 *            Supported framework: TensorFlow Lite micro.
 */
int8_t *arm_nn_mat_mult_kernel_s8_s16(const int8_t *input_a,
                                      const int16_t *input_b,
                                      const uint16_t output_ch,
                                      const int32_t *out_shift,
                                      const int32_t *out_mult,
                                      const int32_t out_offset,
                                      const int16_t activation_min,
                                      const int16_t activation_max,
                                      const int32_t num_col_a,
                                      const int32_t aligned_num_col_a,
                                      const int32_t *const output_bias,
                                      int8_t *out_0);

/**
 * @brief Matrix-multiplication function for convolution with per-channel requantization, supporting an address offset
 * between rows.
 * @param[in]       input_a            pointer to operand A
 * @param[in]       input_b            pointer to operand B, always consists of 2 vectors.
 * @param[in]       output_ch          number of rows of A
 * @param[in]       out_shift          pointer to per output channel requantization shift parameter.
 * @param[in]       out_mult           pointer to per output channel requantization multiplier parameter.
 * @param[in]       out_offset         output tensor offset.
 * @param[in]       activation_min     minimum value to clamp the output to. Range : int8
 * @param[in]       activation_max     maximum value to clamp the output to. Range : int8
 * @param[in]       num_col_a          number of columns of A
 * @param[in]       aligned_num_col_a  number of columns of A aligned by 4
 * @param[in]       output_bias        per output channel bias. Range : int32
 * @param[in]       row_address_offset address offset between rows in the output
 * @param[in,out]   out_0              pointer to output
 * @return     The function returns one of the two
 *              1. The incremented output pointer for a successful operation or
 *              2. NULL if implementation is not available.
 *
 * @details   This function does the matrix multiplication of weight matrix for all output channels
 *            with 2 columns from im2col and produces two elements/output_channel. The outputs are
 *            clamped in the range provided by activation min and max.
 *
 *            This function is slighly less performant than arm_nn_mat_mult_kernel_s8_s16, but allows support for
 * grouped convolution. Supported framework: TensorFlow Lite micro.
 */
int8_t *arm_nn_mat_mult_kernel_row_offset_s8_s16(const int8_t *input_a,
                                                 const int16_t *input_b,
                                                 const uint16_t output_ch,
                                                 const int32_t *out_shift,
                                                 const int32_t *out_mult,
                                                 const int32_t out_offset,
                                                 const int16_t activation_min,
                                                 const int16_t activation_max,
                                                 const int32_t num_col_a,
                                                 const int32_t aligned_num_col_a,
                                                 const int32_t *const output_bias,
                                                 const int32_t row_address_offset,
                                                 int8_t *out_0);

/**
 * @brief Common softmax function for s8 input and s8 or s16 output
 * @param[in]  input          Pointer to the input tensor
 * @param[in]  num_rows       Number of rows in the input tensor
 * @param[in]  row_size       Number of elements in each input row
 * @param[in]  mult           Input quantization multiplier
 * @param[in]  shift          Input quantization shift within the range [0, 31]
 * @param[in]  diff_min       Minimum difference with max in row. Used to check if
 *                            the quantized exponential operation can be performed
 * @param[in]  int16_output   Indicating s8 output if 0 else s16 output
 * @param[out] output         Pointer to the output tensor
 *
 * @note Supported framework: TensorFlow Lite micro (bit-accurate)
 *
 */
void arm_nn_softmax_common_s8(const int8_t *input,
                              const int32_t num_rows,
                              const int32_t row_size,
                              const int32_t mult,
                              const int32_t shift,
                              const int32_t diff_min,
                              const bool int16_output,
                              void *output);

/**
 * @brief macro for adding rounding offset
 */
#ifndef ARM_NN_TRUNCATE
    #define NN_ROUND(out_shift) ((0x1 << out_shift) >> 1)
#else
    #define NN_ROUND(out_shift) 0
#endif

// Macros for shortening quantization functions' names and avoid long lines
#define MUL_SAT(a, b) arm_nn_doubling_high_mult((a), (b))
#define MUL_SAT_MVE(a, b) arm_doubling_high_mult_mve_32x4((a), (b))
#define MUL_POW2(a, b) arm_nn_mult_by_power_of_two((a), (b))

#define DIV_POW2(a, b) arm_nn_divide_by_power_of_two((a), (b))
#define DIV_POW2_MVE(a, b) arm_divide_by_power_of_two_mve((a), (b))

#define EXP_ON_NEG(x) arm_nn_exp_on_negative_values((x))
#define ONE_OVER1(x) arm_nn_one_over_one_plus_x_for_x_in_0_1((x))

/**
 * @brief           Saturating doubling high multiply. Result matches
 *                  NEON instruction VQRDMULH.
 * @param[in]       m1        Multiplicand. Range: {NN_Q31_MIN, NN_Q31_MAX}
 * @param[in]       m2        Multiplier. Range: {NN_Q31_MIN, NN_Q31_MAX}
 * @return          Result of multiplication.
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_doubling_high_mult(const int32_t m1, const int32_t m2)
{
    int32_t result = 0;
    // Rounding offset to add for a right shift of 31
    int64_t mult = 1 << 30;

    if ((m1 < 0) ^ (m2 < 0))
    {
        mult = 1 - mult;
    }
    // Gets resolved as a SMLAL instruction
    mult = mult + (int64_t)m1 * m2;

    // Utilize all of the upper 32 bits. This is the doubling step
    // as well.
    result = (int32_t)(mult / (1ll << 31));

    if ((m1 == m2) && (m1 == (int32_t)NN_Q31_MIN))
    {
        result = NN_Q31_MAX;
    }
    return result;
}

/**
 * @brief           Doubling high multiply without saturation. This is intended
 *                  for requantization where the scale is a positive integer
 *
 * @param[in]       m1        Multiplicand. Range: {NN_Q31_MIN, NN_Q31_MAX}
 * @param[in]       m2        Multiplier Range: {NN_Q31_MIN, NN_Q31_MAX}
 * @return          Result of multiplication.
 * @note            The result of this matches that of neon instruction
 *                  VQRDMULH for m1 in range {NN_Q31_MIN, NN_Q31_MAX} and m2 in
 *                  range {NN_Q31_MIN + 1, NN_Q31_MAX}. Saturation occurs when
 *                  m1 equals m2 equals NN_Q31_MIN and that is not handled by
 *                  this function.
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_doubling_high_mult_no_sat(int32_t m1, int32_t m2)
{
#ifdef CMSIS_NN_USE_REQUANTIZE_INLINE_ASSEMBLY
    // upper32bit_rounded(2*m1*m2)
    //  == (2*m1*m2 + 0x80000000) >> 32
    //  == (m1 * m2 + 0x40000000) >> 31
    //  == (m1*m2) >> 31 + rounding,         where "rounding" is the 30-th bit of m1*m2
    //
    // Let the upper 32 bits of (m1 * m2) be "u" and the lower 32-bits "l".
    // Then,
    // (m1*m2) >> 31 + rounding
    //  == ((u << 1) | (l >> 31)) + rounding
    //  ==  (u << 1) + (l >> 31) + rounding          (bits are non-overlapping)
    //  ==  (u << 1) + (l >> 31) + ((l >> 30) & 1)
    //                             --------------- = Carry bit of l>>31
    //
    // These instructions require Thumb-2
    __asm volatile("smull\t%1, %0, %0, %1\n\t"
                   "lsrs\t%1, %1, #31\n\t"
                   "adc\t%0, %1, %0, lsl #1\n\t"
                   : "+r"(m1), "+r"(m2) /* We also garble m2 */
                   :
                   : "cc");
    return m1;
#else
    int32_t result = 0;
    union arm_nn_long_long mult;

    // Rounding offset to add for a right shift of 31
    mult.word.low = 1 << 30;
    mult.word.high = 0;

    // Gets resolved as a SMLAL instruction
    mult.long_long = mult.long_long + (int64_t)m1 * m2;

    // Utilize all of the upper 32 bits. This is the doubling step
    // as well.
    result = (int32_t)(mult.long_long >> 31);

    return result;
#endif
}

/**
 * @brief           Rounding divide by power of two.
 * @param[in]       dividend - Dividend
 * @param[in]       exponent - Divisor = power(2, exponent)
 *                             Range: [0, 31]
 * @return          Rounded result of division. Midpoint is rounded away from zero.
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_divide_by_power_of_two(const int32_t dividend, const int32_t exponent)
{
#ifdef CMSIS_NN_USE_REQUANTIZE_INLINE_ASSEMBLY
    // We use arithmetic right shift (ASR) as signed division. ASR rounds midpoints towards negative infinity.
    // To correct this, we subtract 1 from negative numbers and unconditionally add the carry bit to both
    // positive and negative numbers in the same way.

    // GCC and Clang assemble this into a conditional "add r0, r0, r0 asr #31".
    // INT32_MIN can be encoded into the immediate of a CMP instruction.
    // I.e. this gives 3 instructions, no branch.
    int32_t temp = dividend;
    if (temp < 0 && temp != INT32_MIN)
    {
        temp--;
    }
    // INT32_MIN is even, so we do not depend on the decrement.

    int32_t result;
    __asm volatile("asrs\t%0, %1, %2\n\t"
                   "adc\t%0, %0, 0\n\t" // rounding
                   : "=r"(result)
                   : "r"(temp), "r"(exponent)
                   : "cc");
    // A register shift of 0 leaves the carry flag unchanged, so the rounding above adds a stale carry
    return exponent == 0 ? dividend : result;
#else
    int32_t result = 0;
    /* Unsigned, so that exponent 31 gives INT32_MAX rather than overflowing */
    const int32_t remainder_mask = (int32_t)((1U << exponent) - 1U);
    int32_t remainder = remainder_mask & dividend;

    // Basic division
    result = dividend >> exponent;

    // Adjust 'result' for rounding (mid point away from zero)
    int32_t threshold = remainder_mask >> 1;
    if (result < 0)
    {
        threshold++;
    }
    if (remainder > threshold)
    {
        result++;
    }

    return result;
#endif
}

/**
 * @brief           Rounding divide by power of two for non-negative values.
 * @param[in]       dividend - Dividend (assumed to be non-negative)
 * @param[in]       exponent - Divisor = power(2, exponent)
 *                             Range: [0, 31]
 * @return          Rounded result of division. Midpoint is rounded away from zero.
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_nonneg_divide_by_pot_s32(int32_t dividend, int32_t exponent)
{
    if (exponent == 0)
        return dividend; // exact, and avoids special carry handling

#ifdef CMSIS_NN_USE_REQUANTIZE_INLINE_ASSEMBLY
    int32_t out;
    __asm volatile("lsrs   %0, %1, %2   \n" // out = x >> k;  C = bit(k-1) of x
                   "adc    %0, %0, #0   \n" // out += C  (round-to-nearest, ties up)
                   : "=&r"(out)
                   : "r"(dividend), "r"(exponent)
                   : "cc");
    return out;
#else
    uint32_t t = (uint32_t)dividend + (uint32_t)(1u << (exponent - 1));
    return (int32_t)(t >> exponent);
#endif
}

/**
 * @brief           Multiply-accumulate in int32_t that wraps as the hardware does instead of overflowing.
 * @param[in]       acc     Accumulator
 * @param[in]       a       Multiplicand. Product bits are accumulated modulo 2^32
 * @param[in]       b       Multiplier
 * @return          acc + a * b, wrapped to int32_t
 *
 * @details         A start value near INT32_MIN or INT32_MAX, such as a bias, can take a partial sum out of the int32_t
 *                  range before the full sum returns to it. Adding in uint32_t keeps that defined and gives the same
 *                  bits.
 */
__STATIC_FORCEINLINE int32_t arm_nn_mac_wrap_s32_bits(const int32_t acc, const int32_t a, const int32_t b)
{
    const uint32_t bits = (uint32_t)acc + (uint32_t)a * (uint32_t)b;
    int32_t result;
#if defined(__GNUC__) || defined(__clang__)
    /* Keep this register bit-cast inline in freestanding kernel loops. */
    __builtin_memcpy(&result, &bits, sizeof(result));
#else
    memcpy(&result, &bits, sizeof(result));
#endif
    return result;
}

/**
 * @brief           Requantize a given value.
 * @details         Essentially returns (val * multiplier)/(2 ^ shift) with different rounding depending if
 *                  CMSIS_NN_USE_SINGLE_ROUNDING is defined or not.
 * @param[in]       val         Value to be requantized
 * @param[in]       multiplier  Multiplier. Range {NN_Q31_MIN + 1, Q32_MAX}
 * @param[in]       shift       Shift. Range: {-31, 30}
 *                              Default branch:
 *                                  If shift is positive left shift 'val * multiplier' with shift
 *                                  If shift is negative right shift 'val * multiplier' with abs(shift)
 *                              Single round branch:
 *                                  Input for total_shift in divide by '2 ^ total_shift'
 *
 * @return          Default branch:
 *                      Returns (val * multiplier) with rounding divided by (2 ^ shift) with rounding
 *                  Single round branch:
 *                      Returns (val * multiplier)/(2 ^ (31 - shift)) with rounding
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_requantize(const int32_t val, const int32_t multiplier, const int32_t shift)
{
#if defined(CMSIS_NN_USE_SINGLE_ROUNDING)
    const int64_t total_shift = 31 - shift;
    const int64_t new_val = val * (int64_t)multiplier;

    int64_t result = new_val >> (total_shift - 1);
    result = (result + 1) >> 1;

    return (int32_t)result;
#elif defined(CMSIS_NN_USE_REQUANTIZE_INLINE_ASSEMBLY)
    if (shift >= 0)
    {
        // left shift
        return arm_nn_doubling_high_mult_no_sat(val * (1 << shift), multiplier);
    }
    else
    {
        // right shift
        return arm_nn_divide_by_power_of_two(arm_nn_doubling_high_mult_no_sat(val, multiplier), -shift);
    }
#else
    return arm_nn_divide_by_power_of_two(arm_nn_doubling_high_mult_no_sat(val * (1 << LEFT_SHIFT(shift)), multiplier),
                                         RIGHT_SHIFT(shift));
#endif
}

/**
 * @brief           Requantize with a positive scale exponent without narrowing the result.
 * @param[in]       val         Centered input value.
 * @param[in]       multiplier  Nonnegative Q31 multiplier in [0, INT32_MAX].
 * @param[in]       shift       Positive scale exponent in [1, 30].
 * @return          Rounded result before output zero point and saturation. Both rounding modes agree for this range.
 */
__STATIC_FORCEINLINE int64_t arm_nn_requantize_positive_shift_s64(const int32_t val,
                                                                  const int32_t multiplier,
                                                                  const int32_t shift)
{
    const int32_t right_shift = 31 - shift;
    return ((int64_t)val * multiplier + ((int64_t)1 << (right_shift - 1))) >> right_shift;
}

/**
 * @brief           Requantize a given 64 bit value.
 * @param[in]       val                 Value to be requantized in the range {-(1<<47)} to {(1<<47) - 1}
 * @param[in]       reduced_multiplier  Reduced multiplier in the range {NN_Q31_MIN + 1, Q32_MAX} to {Q16_MIN + 1,
 * Q16_MAX}
 * @param[in]       shift               Left or right shift for 'val * multiplier' in the range {-31} to {7}
 *
 * @return          Returns (val * multiplier)/(2 ^ shift)
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_requantize_s64(const int64_t val,
                                                   const int32_t reduced_multiplier,
                                                   const int32_t shift)
{
    const int64_t new_val = val * reduced_multiplier;

    int32_t result = new_val >> (14 - shift); // 64->32 bit reduction
    result = (result + 1) >> 1;               // Last shift position and insert round

    return result;
}

/**
 * @brief       Saturating left shift for int16_t
 * @param[in]   x       value to be shifted
 * @param[in]   shift   Nonpositive values return x; positive values multiply by 2^shift with s16 saturation.
 * @return      shifted value
 */
__STATIC_FORCEINLINE int16_t arm_nn_sat_lshift_s16(int16_t x, int shift)
{
    if (shift <= 0)
        return x;
    if (shift >= 15)
        return x == 0 ? 0 : (x > 0 ? INT16_MAX : INT16_MIN);
    // shift is 1..14, so the product fits int32_t even for INT16_MIN.
    int32_t v = (int32_t)x * (1 << shift);
    v = ARM_NN_CLAMP(v, INT16_MAX, INT16_MIN);
    return (int16_t)v;
}

/**
 * @brief       Saturating *Rounding* Doubling High Mul (s16)
 * @details     Matches NEON SQRDMULH s16
 * @param[in]   a       Multiplicand
 * @param[in]   b       Multiplier
 * @return      Result of multiplication.
 */
__STATIC_FORCEINLINE int16_t arm_nn_sqrdmulh_s16(int16_t a, int16_t b)
{
    // overflow case
    if ((a == INT16_MIN) && (b == INT16_MIN))
        return INT16_MAX;
    int32_t ab = (int32_t)a * (int32_t)b; /* Q0.15 * Q0.15 -> Q0.30 */
    // Excluding INT16_MIN * INT16_MIN, doubling and rounding both fit int32_t.
    int32_t r = ab * 2 + (1 << 15); /* doubling + rounding */
    r >>= 16;                       /* back to Q0.15 */
    r = ARM_NN_CLAMP(r, INT16_MAX, INT16_MIN);
    return (int16_t)r;
}

/**
 * @brief       Saturating **Non-rounded** Doubling High Mul (s16)
 * @details     Matches NEON SQDMULH s16
 * @param[in]   a       Multiplicand
 * @param[in]   b       Multiplier
 * @return      Result of multiplication.
 */
__STATIC_FORCEINLINE int16_t arm_nn_sqdmulh_s16(int16_t a, int16_t b)
{
    const bool overflow = (a == INT16_MIN) && (b == INT16_MIN);
    int32_t ab = (int32_t)a * (int32_t)b; // Q30
    int32_t q15 = (ab / (1 << 15));       // trunc toward zero (not >>)
    if (overflow)
        q15 = INT16_MAX;
    q15 = ARM_NN_CLAMP(q15, INT16_MAX, INT16_MIN);
    return (int16_t)q15;
}

/**
 * @brief           Rounding divide by power of two (s16), midpoint away from zero.
 * @details         Mirrors arm_nn_divide_by_power_of_two() semantics for s16.
 * @param[in]       x         Dividend
 * @param[in]       exponent  Divisor = power(2, exponent)
 *                            Range: [0, 15]
 * @return          Rounded result of division. Midpoint is rounded away from zero.
 *
 */
__STATIC_FORCEINLINE int16_t arm_nn_divide_by_power_of_two_s16(int16_t x, int exponent)
{
    int32_t v = x;
    int32_t r32 = arm_nn_divide_by_power_of_two(v, exponent);
    r32 = ARM_NN_CLAMP(r32, INT16_MAX, INT16_MIN);
    return (int16_t)r32;
}

/**
 * @brief           memcpy, a vector loop on MVE and a word loop where ARM_NN_WORD_COPY is defined
 * @param[in, out]  dst         Destination pointer
 * @param[in]       src         Source pointer.
 * @param[in]       block_size  Number of bytes to copy.
 *
 */
__STATIC_FORCEINLINE void arm_memcpy_s8(int8_t *__RESTRICT dst, const int8_t *__RESTRICT src, uint32_t block_size)
{
#if defined(ARM_MATH_MVEI)
    __asm volatile("   wlstp.8                 lr, %[cnt], 1f             \n"
                   "2:                                                    \n"
                   "   vldrb.8                 q0, [%[in]], #16            \n"
                   "   vstrb.8                 q0, [%[out]], #16           \n"
                   "   letp                    lr, 2b                     \n"
                   "1:                                                    \n"
                   : [in] "+r"(src), [out] "+r"(dst)
                   : [cnt] "r"(block_size)
                   : "q0", "memory", "r14");
#elif defined(ARM_NN_WORD_COPY)
    arm_nn_copy_words_s8(dst, src, block_size);
#else
    memcpy(dst, src, block_size);
#endif
}

/**
 * @brief           memcpy of int16_t values through arm_memcpy_s8()
 * @param[in, out]  dst         Destination pointer
 * @param[in]       src         Source pointer.
 * @param[in]       block_size  Number of values to copy.
 *
 */
__STATIC_FORCEINLINE void arm_memcpy_s16(int16_t *__RESTRICT dst, const int16_t *__RESTRICT src, uint32_t block_size)
{
    arm_memcpy_s8((int8_t *)dst, (const int8_t *)src, block_size * sizeof(int16_t));
}

/**
 * @brief           memcpy of int32_t values through arm_memcpy_s8()
 * @param[in, out]  dst         Destination pointer
 * @param[in]       src         Source pointer.
 * @param[in]       block_size  Number of values to copy.
 *
 */
__STATIC_FORCEINLINE void arm_memcpy_s32(int32_t *__RESTRICT dst, const int32_t *__RESTRICT src, uint32_t block_size)
{
    arm_memcpy_s8((int8_t *)dst, (const int8_t *)src, block_size * sizeof(int32_t));
}

/**
 * @brief           memcpy wrapper for int16, a word loop where ARM_NN_WORD_COPY is defined
 * @param[in, out]  dst         Destination pointer
 * @param[in]       src         Source pointer.
 * @param[in]       block_size  Number of bytes to copy.
 *
 */
__STATIC_FORCEINLINE void arm_memcpy_q15(int16_t *__RESTRICT dst, const int16_t *__RESTRICT src, uint32_t block_size)
{
#if defined(ARM_NN_WORD_COPY)
    arm_nn_copy_words_s8((int8_t *)dst, (const int8_t *)src, block_size);
#else
    memcpy(dst, src, block_size);
#endif
}

#if defined(ARM_MATH_MVEI)
/**
 * @brief           Vector saturating doubling high multiply returning high half.
 * @param[in]       m1        Multiplicand
 * @param[in]       m2        Multiplier
 * @return          Result of multiplication.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_doubling_high_mult_mve(const int32x4_t m1, const int32_t m2)
{
    return vqrdmulhq_n_s32(m1, m2);
}

/**
 * @brief           Vector rounding divide by power of two for int32x4_t.
 * @param[in]       dividend - Dividend vector
 * @param[in]       exponent - Divisor = power(2, exponent)
 *                             Range: [0, 31]
 * @return          Rounded result of division. Midpoint is rounded away from zero.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_divide_by_power_of_two_mve(const int32x4_t dividend, const int32_t exponent)
{
    /* Scalar-operand VRSHL keeps the shift out of a Q register; only the fixup mask needs one. */
    const int32x4_t fixup = vshrq_n_s32(vandq_s32(dividend, vdupq_n_s32(-exponent)), 31);
    const int32x4_t fixed_up_dividend = vqaddq_s32(dividend, fixup);
    return vrshlq_n_s32(fixed_up_dividend, -exponent);
}

/**
 * @brief           Vector rounding divide by a non-zero power of two for int32x4_t.
 * @param[in]       dividend - Dividend vector
 * @param[in]       neg_exp  - Negated exponent in every lane: divisor = power(2, -neg_exp)
 *                             Range: [-31, -1]
 * @return          Rounded result of division. Midpoint is rounded away from zero. Equal to
 *                  arm_divide_by_power_of_two_mve() for the same exponent, whose fixup reduces to the sign of the
 *                  dividend when the exponent is non-zero.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_divide_by_nonzero_power_of_two_mve(const int32x4_t dividend, const int32x4_t neg_exp)
{
    return vrshlq_s32(vqaddq_s32(dividend, vshrq_n_s32(dividend, 31)), neg_exp);
}

/**
 * @brief           Vector rounding divide by power of two for int16x8_t.
 * @param[in]       dividend - Dividend vector
 * @param[in]       exponent - Divisor = power(2, exponent)
 *                             Range: [0, 31]
 * @return          Rounded result of division. Midpoint is rounded away from zero.
 *
 */
__STATIC_FORCEINLINE int16x8_t arm_divide_by_power_of_two_mve_s16(const int16x8_t dividend, const int16_t exponent)
{
    const int16x8_t shift = vdupq_n_s16(-exponent);
    const int16x8_t fixup = vshrq_n_s16(vandq_s16(dividend, shift), 15);
    const int16x8_t fixed_up_dividend = vqaddq_s16(dividend, fixup);
    return vrshlq_s16(fixed_up_dividend, shift);
}

/**
 * @brief           Requantize a given vector.
 * @param[in]       val         Vector to be requantized
 * @param[in]       multiplier  multiplier
 * @param[in]       shift       shift
 *
 * @return          Returns (val * multiplier)/(2 ^ shift) with different rounding. See arm_nn_requantize for detatails.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_requantize_mve(const int32x4_t val, const int32_t multiplier, const int32_t shift)
{
    #ifdef CMSIS_NN_USE_SINGLE_ROUNDING
    const int right_shift = ARM_NN_MIN(-1, shift);
    const int left_shift = shift - right_shift;

    const int32x4_t left_shift_dup = vdupq_n_s32(left_shift);
    const int32x4_t right_shift_dup = vdupq_n_s32(right_shift);

    int32x4_t result = vqdmulhq_n_s32(vshlq_s32(val, left_shift_dup), multiplier);
    result = vrshlq_s32(result, right_shift_dup);

    return result;
    #else
    return arm_divide_by_power_of_two_mve(arm_doubling_high_mult_mve(vshlq_r_s32(val, LEFT_SHIFT(shift)), multiplier),
                                          RIGHT_SHIFT(shift));
    #endif
}

/**
 * @brief           Requantize a given vector that still needs a left shift applied first.
 * @param[in]       val             Vector to be requantized
 * @param[in]       pre_left_shift  Extra left shift to apply to val, folded into the internal one
 * @param[in]       multiplier      multiplier
 * @param[in]       shift           shift
 *
 * @return          Same result as applying vshlq_r_s32(val, pre_left_shift) before arm_requantize_mve,
 *                  but with one VSHL instead of two. Both shift counts must be >= 0 and sum to <= 31.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_requantize_shifted_mve(const int32x4_t val,
                                                          const int32_t pre_left_shift,
                                                          const int32_t multiplier,
                                                          const int32_t shift)
{
    #ifdef CMSIS_NN_USE_SINGLE_ROUNDING
    const int right_shift = ARM_NN_MIN(-1, shift);
    const int left_shift = shift - right_shift;

    int32x4_t result = vqdmulhq_n_s32(vshlq_r_s32(val, left_shift + pre_left_shift), multiplier);
    result = vrshlq_n_s32(result, right_shift);

    return result;
    #else
    return arm_divide_by_power_of_two_mve(
        arm_doubling_high_mult_mve(vshlq_r_s32(val, LEFT_SHIFT(shift) + pre_left_shift), multiplier),
        RIGHT_SHIFT(shift));
    #endif
}

/**
 * @brief           Whether every channel requantizes with a right shift only: each has a shift below 0, or a
 *                  multiplier of 0. arm_requantize_mve_rshift() and arm_requantize_mve_32x4_rshift() then give the
 *                  same results as arm_requantize_mve() and arm_requantize_mve_32x4().
 * @param[in]       multiplier  Per-channel multipliers
 * @param[in]       shift       Per-channel shifts
 * @param[in]       num_ch      Number of channels
 *
 * @return          true when every channel qualifies. Always false with CMSIS_NN_USE_SINGLE_ROUNDING, whose
 *                  requantization the right-shift variants do not reproduce.
 *
 */
__STATIC_FORCEINLINE bool
arm_nn_requantize_rshift_only(const int32_t *multiplier, const int32_t *shift, const int32_t num_ch)
{
    #ifdef CMSIS_NN_USE_SINGLE_ROUNDING
    (void)multiplier;
    (void)shift;
    (void)num_ch;
    return false;
    #else
    return arm_nn_requantize_channels_rshift_only(multiplier, shift, num_ch) != 0;
    #endif
}

/**
 * @brief           Requantize a vector whose shift is below 0, or whose multiplier is 0.
 * @param[in]       val         Vector to be requantized
 * @param[in]       multiplier  multiplier
 * @param[in]       shift       shift, below 0 unless multiplier is 0
 *
 * @return          The result of arm_requantize_mve() for such a requantization, which needs no left shift and whose
 *                  rounding fixup reduces to the sign of the product. Use only where arm_nn_requantize_rshift_only()
 *                  holds.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_requantize_mve_rshift(const int32x4_t val,
                                                         const int32_t multiplier,
                                                         const int32_t shift)
{
    return arm_divide_by_nonzero_power_of_two_mve(vqrdmulhq_n_s32(val, multiplier), vdupq_n_s32(shift));
}

/**
 * @brief           Requantize a vector with per-lane multipliers and shifts, each shift below 0 unless its multiplier
 *                  is 0.
 * @param[in]       val         Vector to be requantized
 * @param[in]       multiplier  Vector of multipliers
 * @param[in]       shift       Vector of shifts
 *
 * @return          The result of arm_requantize_mve_32x4() for such lanes. Use only where
 *                  arm_nn_requantize_rshift_only() holds.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_requantize_mve_32x4_rshift(const int32x4_t val,
                                                              const int32x4_t multiplier,
                                                              const int32x4_t shift)
{
    return arm_divide_by_nonzero_power_of_two_mve(vqrdmulhq_s32(val, multiplier), shift);
}

/**
 * @brief           Vector saturating doubling high multiply with predication returning high half.
 * @param[in]       m1        Multiplicand
 * @param[in]       m2        Multiplier
 * @param[in]       p         Vector predication mask
 * @param[in]       v_zero    Vector of zeroes for merging predication intrinsic
 * @return          Result of multiplication.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_doubling_high_mult_mve_pred(const int32x4_t m1,
                                                               const int32_t m2,
                                                               const mve_pred16_t p,
                                                               const int32x4_t v_zero)
{
    return vqrdmulhq_m_n_s32(v_zero, m1, m2, p);
}

/**
 * @brief           Vector rounding divide by power of two with predication.
 * @param[in]       dividend - Dividend vector
 * @param[in]       exponent - Divisor = power(2, exponent)
 *                             Range: [0, 31]
 * @param[in]       p        - Vector predication mask
 * @param[in]       v_zero   - Vector of zeroes for merging predication intrinsic
 * @return          Rounded result of division. Midpoint is rounded away from zero.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_divide_by_power_of_two_mve_pred(const int32x4_t dividend,
                                                                   const int32_t exponent,
                                                                   const mve_pred16_t p,
                                                                   const int32x4_t v_zero)
{
    const int32x4_t shift = vdupq_x_n_s32(-exponent, p);
    const int32x4_t fixup = vshrq_x_n_s32(vandq_x_s32(dividend, shift, p), 31, p);
    const int32x4_t fixed_up_dividend = vqaddq_m_s32(v_zero, dividend, fixup, p);
    return vrshlq_m_s32(v_zero, fixed_up_dividend, shift, p);
}

/**
 * @brief           Requantize a given vector with predication.
 * @param[in]       val         Vector to be requantized
 * @param[in]       multiplier  multiplier
 * @param[in]       shift       shift
 * @param[in]       p           Vector predication mask
 *
 * @return          Returns (val * multiplier)/(2 ^ shift)
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_requantize_mve_pred(const int32x4_t val,
                                                       const int32_t multiplier,
                                                       const int32_t shift,
                                                       const mve_pred16_t p)
{
    #ifdef CMSIS_NN_USE_SINGLE_ROUNDING
    const int right_shift = ARM_NN_MIN(-1, shift);
    const int left_shift = shift - right_shift;
    const int32x4_t v_zero = vcreateq_s32(0, 0);

    const int32x4_t left_shift_dup = vdupq_x_n_s32(left_shift, p);
    const int32x4_t right_shift_dup = vdupq_x_n_s32(right_shift, p);

    /* Truncate here: vrshl below performs the single rounding step. */
    int32x4_t result = vqdmulhq_m_n_s32(v_zero, vshlq_m_s32(v_zero, val, left_shift_dup, p), multiplier, p);
    result = vrshlq_m_s32(v_zero, result, right_shift_dup, p);

    return result;
    #else
    const int32x4_t v_zero = vcreateq_s32(0, 0);
    return arm_divide_by_power_of_two_mve_pred(
        arm_doubling_high_mult_mve_pred(
            vshlq_m_s32(v_zero, val, vdupq_x_n_s32(LEFT_SHIFT(shift), p), p), multiplier, p, v_zero),
        RIGHT_SHIFT(shift),
        p,
        v_zero);
    #endif
}

/**
 * @brief           Vector saturating doubling high multiply returning high half, with a per-lane multiplier.
 * @param[in]       m1        Multiplicand
 * @param[in]       m2        Multiplier vector
 * @return          Result of multiplication.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_doubling_high_mult_mve_32x4(const int32x4_t m1, const int32x4_t m2)
{
    return vqrdmulhq_s32(m1, m2);
}

/**
 * @brief           Vector rounding divide by power of two, with a per-lane exponent.
 * @param[in]       dividend - Dividend vector
 * @param[in]       exponent - Vector of exponents. Divisor per lane = power(2, exponent)
 *                             Range: [0, 31]
 * @return          Rounded result of division. Midpoint is rounded away from zero.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_divide_by_power_of_two_mve_32x4(const int32x4_t dividend, const int32x4_t exponent)
{
    const int32x4_t shift = -exponent;
    const int32x4_t fixup = vshrq_n_s32(vandq_s32(dividend, shift), 31);
    const int32x4_t fixed_up_dividend = vqaddq_s32(dividend, fixup);
    return vrshlq_s32(fixed_up_dividend, shift);
}

/**
 * @brief           Requantize a given vector with per-lane multiplier and shift.
 * @param[in]       val         Vector to be requantized
 * @param[in]       multiplier  Vector of multipliers
 * @param[in]       shift       Vector of shifts
 *
 * @return          Returns (val * multiplier)/(2 ^ shift) per lane. See arm_nn_requantize for details.
 *
 */
__STATIC_FORCEINLINE int32x4_t arm_requantize_mve_32x4(const int32x4_t val,
                                                       const int32x4_t multiplier,
                                                       const int32x4_t shift)
{
    #ifdef CMSIS_NN_USE_SINGLE_ROUNDING
    const int32x4_t right_shift = vminq_s32(vdupq_n_s32(-1), shift);
    const int32x4_t left_shift = vqsubq_s32(shift, right_shift);

    int32x4_t result = vqdmulhq_s32(vshlq_s32(val, left_shift), multiplier);
    result = vrshlq_s32(result, right_shift);

    return result;
    #else
    const int32x4_t zz = vdupq_n_s32(0);
    const mve_pred16_t p = vcmpgtq_n_s32(shift, 0);

    const int32x4_t left_shift = vpselq_s32(shift, zz, p);
    const int32x4_t right_shift = -vpselq_s32(zz, shift, p);

    return arm_divide_by_power_of_two_mve_32x4(arm_doubling_high_mult_mve_32x4(vshlq_s32(val, left_shift), multiplier),
                                               right_shift);
    #endif
}

/**
 * @brief Narrow four int32x4_t vectors to one int8x16_t with saturation.
 *        Uses MVE intrinsics: vqmovnbq/ntq.
 *
 * @param[in]  acc0     First 4 lanes (int32)
 * @param[in]  acc1     Next 4 lanes (int32)
 * @param[in]  acc2     Next 4 lanes (int32)
 * @param[in]  acc3     Final 4 lanes (int32)
 *
 * @return     int8x16_t packed and saturated output vector
 */
__STATIC_FORCEINLINE int8x16_t arm_narrow_mve_from_int32x4x4_to_int8x16(int32x4_t acc0,
                                                                        int32x4_t acc1,
                                                                        int32x4_t acc2,
                                                                        int32x4_t acc3)
{
    int16x8_t acc16_lo = vdupq_n_s16(0);
    int16x8_t acc16_hi = vdupq_n_s16(0);
    int8x16_t out = vdupq_n_s8(0);

    acc16_lo = vqmovnbq_s32(acc16_lo, acc0); // lanes [0..3]
    acc16_lo = vqmovntq_s32(acc16_lo, acc1); // lanes [4..7]

    acc16_hi = vqmovnbq_s32(acc16_hi, acc2); // lanes [8..11]
    acc16_hi = vqmovntq_s32(acc16_hi, acc3); // lanes [12..15]

    out = vqmovnbq_s16(out, acc16_lo); // lanes [0..7]
    out = vqmovntq_s16(out, acc16_hi); // lanes [8..15]

    return out;
}

    #if !defined(ARM_MATH_AUTOVECTORIZE)
/**
 * @brief           MVE s16 depthwise convolution for any channel multiplier, used by
 *                  arm_depthwise_conv_s16() and arm_depthwise_conv_fast_s16(). The caller first rejects the
 *                  layers that arm_nn_depthwise_conv_s16_index_invalid() reports; the kernel forms its indices in
 *                  int32_t on that bound.
 *
 * @param[in]       dw_conv_params  Depthwise convolution parameters
 * @param[in]       quant_params    Per-channel quantization parameters
 * @param[in]       input_dims      Input tensor dimensions, NHWC
 * @param[in]       input           Input data pointer
 * @param[in]       filter_dims     Filter tensor dimensions, 1HWC
 * @param[in]       kernel          Filter data pointer
 * @param[in]       bias            Per-channel s64 bias, or NULL
 * @param[in]       output_dims     Output tensor dimensions, NHWC
 * @param[out]      output          Output data pointer
 *
 * @return          false, with no output written, when the filter has zero or MAX_COL_COUNT or more taps, or
 *                  the input width or height is zero. The caller then runs its own path.
 */
bool arm_nn_depthwise_conv_s16_mve(const cmsis_nn_dw_conv_params *dw_conv_params,
                                   const cmsis_nn_per_channel_quant_params *quant_params,
                                   const cmsis_nn_dims *input_dims,
                                   const int16_t *input,
                                   const cmsis_nn_dims *filter_dims,
                                   const int8_t *kernel,
                                   const int64_t *bias,
                                   const cmsis_nn_dims *output_dims,
                                   int16_t *output);
    #endif

#endif

// @note The following functions are used only for softmax layer, scaled bits = 5 assumed

/**
 * @brief           Fixed-point exp() of a non-positive value.
 * @param[in]       val         Input in Q5.26 fixed point. Must be less than or equal to 0
 * @return          exp(val) in Q0.31 fixed point. Returns NN_Q31_MAX when <code>val</code> is 0.
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_exp_on_negative_values(int32_t val)
{
    int32_t mask = 0;
    int32_t shift = 24;

    const int32_t val_mod_minus_quarter = (val & ((1 << shift) - 1)) - (1 << shift);
    const int32_t remainder = val_mod_minus_quarter - val;
    /* Shifted as uint32_t: val_mod_minus_quarter is negative, and a left shift of a negative int32_t is undefined */
    const int32_t x = (int32_t)((uint32_t)val_mod_minus_quarter << 5) + (1 << 28);
    const int32_t x2 = MUL_SAT(x, x);

    int32_t result = 1895147668 +
        MUL_SAT(1895147668, x + DIV_POW2(MUL_SAT(DIV_POW2(MUL_SAT(x2, x2), 2) + MUL_SAT(x2, x), 715827883) + x2, 1));

#define SELECT_IF_NON_ZERO(x)                                                                                          \
    {                                                                                                                  \
        mask = MASK_IF_NON_ZERO(remainder & (1 << shift++));                                                           \
        result = SELECT_USING_MASK(mask, MUL_SAT(result, x), result);                                                  \
    }

    SELECT_IF_NON_ZERO(1672461947)
    SELECT_IF_NON_ZERO(1302514674)
    SELECT_IF_NON_ZERO(790015084)
    SELECT_IF_NON_ZERO(290630308)
    SELECT_IF_NON_ZERO(39332535)
    SELECT_IF_NON_ZERO(720401)
    SELECT_IF_NON_ZERO(242)

#undef SELECT_IF_NON_ZERO

    mask = MASK_IF_ZERO(val);
    return SELECT_USING_MASK(mask, NN_Q31_MAX, result);
}

/**
 * @brief           Saturating multiply by a power of two.
 * @param[in]       val         Value to be multiplied
 * @param[in]       exp         Exponent. Multiplier = power(2, exp)
 * @return          val * 2^exp saturated to the int32 range
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_mult_by_power_of_two(const int32_t val, const int32_t exp)
{
    /* Shifted as uint32_t: val may be negative, or too large (the saturation below then replaces the result) */
    const int32_t thresh = (int32_t)((1U << (31 - exp)) - 1U);
    int32_t result = (int32_t)((uint32_t)val << exp);
    result = SELECT_USING_MASK(MASK_IF_NON_ZERO(val > thresh), NN_Q31_MAX, result);
    result = SELECT_USING_MASK(MASK_IF_NON_ZERO(val < -thresh), NN_Q31_MIN, result);
    return result;
}

/**
 * @brief           Fixed-point 1 / (1 + x) for x in [0, 1), computed with Newton-Raphson iterations.
 * @param[in]       val         x in Q0.31 fixed point. Range: [0, NN_Q31_MAX]
 * @return          1 / (1 + x) in Q0.31 fixed point
 *
 */
__STATIC_FORCEINLINE int32_t arm_nn_one_over_one_plus_x_for_x_in_0_1(int32_t val)
{
    const int64_t sum = (int64_t)val + (int64_t)NN_Q31_MAX;
    const int32_t half_denominator = (int32_t)((sum + (sum >= 0 ? 1 : -1)) / 2L);
    /* These sums wrap by design (gemmlowp fixed-point Newton-Raphson semantics); they are done in
     * unsigned arithmetic so the wrap is defined behaviour rather than signed overflow. */
    int32_t x = (int32_t)((uint32_t)1515870810 + (uint32_t)MUL_SAT(half_denominator, -1010580540));

    const int32_t shift = (1 << 29);
    x = (int32_t)((uint32_t)x + (uint32_t)MUL_POW2(MUL_SAT(x, shift - MUL_SAT(half_denominator, x)), 2));
    x = (int32_t)((uint32_t)x + (uint32_t)MUL_POW2(MUL_SAT(x, shift - MUL_SAT(half_denominator, x)), 2));
    x = (int32_t)((uint32_t)x + (uint32_t)MUL_POW2(MUL_SAT(x, shift - MUL_SAT(half_denominator, x)), 2));

    return MUL_POW2(x, 1);
}

/**
 * @brief           Reciprocal scale of a softmax row, from the sum of its exponentials.
 * @param[in]       sum             Sum of the row's exponentials, each with the softmax kernels' 12 accumulation
 *                                  integer bits. Range: >= 0
 * @param[in]       unit_bits       The accumulation integer bits plus 31 less the output width: 12 + 23 for an
 *                                  8-bit output, 12 + 15 for a 16-bit output
 * @param[out]      bits_over_unit  Exponent for the final DIV_POW2 of MUL_SAT(scale, exponential). At most 31
 * @return          The scale, 1 / sum in Q0.31 normalised by bits_over_unit
 *
 * @details         A sum past 32 bits normalises from its top 32 bits. An exponent past 31 would round every
 *                  non-negative quotient to 0, so it returns scale 0 with exponent 31 instead, as it does for an
 *                  empty row (sum 0).
 */
__STATIC_FORCEINLINE int32_t arm_nn_softmax_row_scale(const int64_t sum,
                                                      const int32_t unit_bits,
                                                      int32_t *bits_over_unit)
{
    const uint64_t u = (uint64_t)sum;
    const uint32_t high = (uint32_t)(u >> 32);
    /* Leading zeros of sum as a 32-bit value; negative once sum needs more than 32 bits */
    const int32_t headroom = high ? (int32_t)CLZ(high) - 32 : (int32_t)CLZ((uint32_t)u);

    *bits_over_unit = unit_bits - headroom;
    if (sum <= 0 || *bits_over_unit > 31)
    {
        *bits_over_unit = 31;
        return 0;
    }
    const uint32_t top = headroom >= 0 ? (uint32_t)u << headroom : (uint32_t)(u >> -headroom);
    return ONE_OVER1((int32_t)top - INT32_MIN);
}

/**
  @brief         Write 2 s16 elements and post increment pointer.
  @param[in, out] dest_q15 Pointer to pointer that holds address of destination. Advanced past the elements
                          written.
  @param[in]     src_q31   Input value to be written.
 */
__STATIC_FORCEINLINE void arm_nn_write_q15x2_ia(int16_t **dest_q15, int32_t src_q31)
{
    int32_t val = src_q31;

    memcpy(*dest_q15, &val, 4);
    *dest_q15 += 2;
}

/**
  @brief         Write 2 s8 elements and post increment pointer.
  @param[in, out] dst Pointer to pointer that holds address of destination. Advanced past the elements written.
  @param[in]     src  Input value to be written.
 */
__STATIC_FORCEINLINE void arm_nn_write_s8x2_ia(int8_t **dst, int16_t src)
{
    memcpy(*dst, &src, 2);
    *dst += 2;
}

/**
 * @brief Get dimension value at specific index
 *
 * @param[in] dims  Pointer to cmsis_nn_dims structure
 * @param[in] index Index of dimension to get
 *
 * @return Dimension value at specified index
 */
__STATIC_FORCEINLINE int32_t arm_cmsis_nn_dim_at(const cmsis_nn_dims *dims, int32_t index)
{
    switch (index)
    {
    case 0:
        return dims->n;
    case 1:
        return dims->h;
    case 2:
        return dims->w;
    case 3:
        return dims->c;
    default:
        return 1;
    }
}

/**
 * @brief Calculate the product of all dimensions in a shape array
 *
 * @param[in] shape  Pointer to array containing shape dimensions
 * @param[in] length Number of dimensions in the shape array
 *
 * @return Product of all dimensions
 */
__STATIC_FORCEINLINE size_t arm_cmsis_nn_shape_product(const int32_t *shape, int32_t length)
{
    size_t product = 1;
    for (int32_t i = 0; i < length; ++i)
    {
        product *= (size_t)shape[i];
    }
    return product;
}

// Support functions for LSTM
/**
 * @brief Update LSTM function for an iteration step using s8 input and output, and s16 internally.
 *
 * @param[in]   data_in                         Data input pointer
 * @param[in]   hidden_in                       Hidden state/ recurrent input pointer
 * @param[out]  hidden_out                      Hidden state/ recurrent output pointer
 * @param[in]   params                          Struct containg all information about the lstm operator, see
 * arm_nn_types.
 * @param[in, out] buffers                      Struct containg pointers to all temporary scratch buffers needed for the
 * lstm operator, see arm_nn_types.
 * @param[in]   batch_offset                    Number of timesteps between consecutive batches.
 * E.g for params->timing_major = true, all batches for t=0 are stored sequentially, so batch offset = 1.
 * For params->time major = false, all time steps are stored continously before the next batch, so
 * batch offset = params->time_steps.
 * @return                                      The function returns ARM_CMSIS_NN_SUCCESS

 */
arm_cmsis_nn_status arm_nn_lstm_step_s8(const int8_t *data_in,
                                        const int8_t *hidden_in,
                                        int8_t *hidden_out,
                                        const cmsis_nn_lstm_params *params,
                                        cmsis_nn_lstm_context *buffers,
                                        const int32_t batch_offset);

/**
 * @brief Update LSTM function for an iteration step using s16 input and output, and s16 internally.
 *
 * @param[in]   data_in                         Data input pointer
 * @param[in]   hidden_in                       Hidden state/ recurrent input pointer
 * @param[out]  hidden_out                      Hidden state/ recurrent output pointer
 * @param[in]   params                          Struct containg all information about the lstm operator, see
 * arm_nn_types.
 * @param[in, out] buffers                      Struct containg pointers to all temporary scratch buffers needed for the
 * lstm operator, see arm_nn_types.
 * @param[in]   batch_offset                    Number of timesteps between consecutive batches.
 * E.g for params->timing_major = true, all batches for t=0 are stored sequentially, so batch offset = 1.
 * For params->time major = false, all time steps are stored continously before the next batch, so
 * batch offset = params->time_steps.
 * @return                                      The function returns ARM_CMSIS_NN_SUCCESS

 */
arm_cmsis_nn_status arm_nn_lstm_step_s16(const int16_t *data_in,
                                         const int16_t *hidden_in,
                                         int16_t *hidden_out,
                                         const cmsis_nn_lstm_params *params,
                                         cmsis_nn_lstm_context *buffers,
                                         const int32_t batch_offset);

/**
 * @brief Updates a LSTM gate for an iteration step of LSTM function, int8x8_16 version.
 *
 * @param[in]   data_in                         Data input pointer
 * @param[in]   hidden_in                       Hidden state/ recurrent input pointer
 * @param[in]   gate_data                       Struct containing all information about the gate caluclation, see
 * arm_nn_types.
 * @param[in]   params                          Struct containing all information about the lstm_operation, see
 * arm_nn_types
 * @param[out]  output                          Hidden state/ recurrent output pointer
 * @param[in]   batch_offset                    Number of timesteps between consecutive batches, see
 * arm_nn_lstm_step_s8.
 * @return                                      The function returns ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_nn_lstm_calculate_gate_s8_s16(const int8_t *data_in,
                                                      const int8_t *hidden_in,
                                                      const cmsis_nn_lstm_gate *gate_data,
                                                      const cmsis_nn_lstm_params *params,
                                                      int16_t *output,
                                                      const int32_t batch_offset);

/**
 * @brief Updates a LSTM gate for an iteration step of LSTM function, int16x8_16 version.
 *
 * @param[in]   data_in                         Data input pointer
 * @param[in]   hidden_in                       Hidden state/ recurrent input pointer
 * @param[in]   gate_data                       Struct containing all information about the gate caluclation, see
 * arm_nn_types.
 * @param[in]   params                          Struct containing all information about the lstm_operation, see
 * arm_nn_types
 * @param[out]  output                          Hidden state/ recurrent output pointer
 * @param[in]   batch_offset                    Number of timesteps between consecutive batches, see
 * arm_nn_lstm_step_s16.
 * @return                                      The function returns ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_nn_lstm_calculate_gate_s16(const int16_t *data_in,
                                                   const int16_t *hidden_in,
                                                   const cmsis_nn_lstm_gate *gate_data,
                                                   const cmsis_nn_lstm_params *params,
                                                   int16_t *output,
                                                   const int32_t batch_offset);

/**
 * @brief The result of the multiplication is accumulated to the passed result buffer.
 * Multiplies a matrix by a "batched" vector (i.e. a matrix with a batch dimension composed by input vectors independent
 * from each other).
 *
 * @param[in]   lhs              Batched vector
 * @param[in]   rhs              Weights - input matrix (H(Rows)xW(Columns))
 * @param[in]   effective_bias   Bias + lhs_offset * kernel_sum term precalculated into a constant vector.
 * @param[out]  dst              Output
 * @param[in]   dst_multiplier   Multiplier for quantization
 * @param[in]   dst_shift        Shift for quantization
 * @param[in]   rhs_cols         Vector/matarix column length
 * @param[in]   rhs_rows         Row count of matrix
 * @param[in]   batches          Batch size
 * @param[in]   batch_offset     Number of timesteps between consecutive batches in input, see arm_nn_lstm_step_s8. Note
 that the output is always stored with sequential batches.
 * @return                       The function returns <code>ARM_CMSIS_NN_SUCCESS</code>

 */
arm_cmsis_nn_status arm_nn_vec_mat_mul_result_acc_s8_s16(const int8_t *lhs,
                                                         const int8_t *rhs,
                                                         const int32_t *effective_bias,
                                                         int16_t *dst,
                                                         const int32_t dst_multiplier,
                                                         const int32_t dst_shift,
                                                         const int32_t rhs_cols,
                                                         const int32_t rhs_rows,
                                                         const int32_t batches,
                                                         const int32_t batch_offset);

/**
 * @brief The result of the multiplication is accumulated to the passed result buffer.
 * Multiplies a matrix by a "batched" vector (i.e. a matrix with a batch dimension composed by input vectors independent
 * from each other).
 *
 * @param[in]   lhs              Batched vector
 * @param[in]   rhs              Weights - input matrix (H(Rows)xW(Columns))
 * @param[in]   effective_bias   Bias + lhs_offset * kernel_sum term precalculated into a constant vector.
 * @param[out]  dst              Output
 * @param[in]   dst_multiplier   Multiplier for quantization
 * @param[in]   dst_shift        Shift for quantization
 * @param[in]   rhs_cols         Vector/matarix column length
 * @param[in]   rhs_rows         Row count of matrix
 * @param[in]   batches          Batch size
 * @param[in]   batch_offset     Number of timesteps between consecutive batches in input, see arm_nn_lstm_step_s16.
 Note that the output is always stored with sequential batches.
 * @return                       The function returns <code>ARM_CMSIS_NN_SUCCESS</code>

 */
arm_cmsis_nn_status arm_nn_vec_mat_mul_result_acc_s16(const int16_t *lhs,
                                                      const int8_t *rhs,
                                                      const int64_t *effective_bias,
                                                      int16_t *dst,
                                                      const int32_t dst_multiplier,
                                                      const int32_t dst_shift,
                                                      const int32_t rhs_cols,
                                                      const int32_t rhs_rows,
                                                      const int32_t batches,
                                                      const int32_t batch_offset);

/**
 * @brief s16 elementwise multiplication with s8 output
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in,out]   output              pointer to output vector
 * @param[in]       out_offset          output offset
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       block_size          number of samples per batch
 * @param[in]       batch_size          number of samples per batch
 * @param[in]       batch_offset        Number of timesteps between consecutive batches in output, see
 * arm_nn_lstm_step_s8. Note that it is assumed that the input is stored with sequential batches.
 * @return          The function returns ARM_CMSIS_NN_SUCCESS
 *
 * @details   Supported framework: TensorFlow Lite micro
 */
arm_cmsis_nn_status arm_elementwise_mul_s16_s8(const int16_t *input_1_vect,
                                               const int16_t *input_2_vect,
                                               int8_t *output,
                                               const int32_t out_offset,
                                               const int32_t out_mult,
                                               const int32_t out_shift,
                                               const int32_t block_size,
                                               const int32_t batch_size,
                                               const int32_t batch_offset);

/**
 * @brief s16 elementwise multiplication with s16 output
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in,out]   output              pointer to output vector
 * @param[in]       out_offset          output offset
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       block_size          number of samples per batch
 * @param[in]       batch_size          number of samples per batch
 * @param[in]       batch_offset        Number of timesteps between consecutive batches in output, see
 * arm_nn_lstm_step_s16. Note that it is assumed that the input is stored with sequential batches.
 * @return          The function returns ARM_CMSIS_NN_SUCCESS
 *
 * @details   Supported framework: TensorFlow Lite micro
 */
arm_cmsis_nn_status arm_elementwise_mul_s16_batch_offset(const int16_t *input_1_vect,
                                                         const int16_t *input_2_vect,
                                                         int16_t *output,
                                                         const int32_t out_offset,
                                                         const int32_t out_mult,
                                                         const int32_t out_shift,
                                                         const int32_t block_size,
                                                         const int32_t batch_size,
                                                         const int32_t batch_offset);

/**
 * @brief s16 elementwise multiplication. The result of the multiplication is accumulated to the passed result buffer.
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in]       input_1_offset      offset for input 1. Not used.
 * @param[in]       input_2_offset      offset for input 2. Not used.
 * @param[in,out]   output              pointer to output vector
 * @param[in]       out_offset          output offset. Not used.
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 * @return          The function returns ARM_CMSIS_NN_SUCCESS
 *
 * @details   Supported framework: TensorFlow Lite micro
 */
arm_cmsis_nn_status arm_elementwise_mul_acc_s16(const int16_t *input_1_vect,
                                                const int16_t *input_2_vect,
                                                const int32_t input_1_offset,
                                                const int32_t input_2_offset,
                                                int16_t *output,
                                                const int32_t out_offset,
                                                const int32_t out_mult,
                                                const int32_t out_shift,
                                                const int32_t out_activation_min,
                                                const int32_t out_activation_max,
                                                const int32_t block_size);

/**
 * @brief Check if a broadcast is required between 2 cmsis_nn_dims.
 * @param[in]       shape_1             pointer to input tensor 1
 * @param[in]       shape_2             pointer to input tensor 2
 * @return          The function returns 1 if a broadcast is required, or 0 if not.
 *
 * @details   Compares each dimension and returns 1 if any dimension does not match.
 *            This function does not check that broadcast rules are met.
 */
__STATIC_FORCEINLINE int32_t arm_check_broadcast_required(const cmsis_nn_dims *shape_1, const cmsis_nn_dims *shape_2)
{
    if ((shape_1->n != shape_2->n) || (shape_1->h != shape_2->h) || (shape_1->w != shape_2->w) ||
        (shape_1->c != shape_2->c))
    {
        return 1;
    }

    return 0;
}

/**
 * @brief  Given a 4-D tensor with dimensions in_dims[0..3] = {N,H,W,C}
 *         and a boolean mask axis_arr[0..3] indicating which dims the user
 *         asked to reduce, returns the smallest suffix start index s∈[0..3]
 *         such that:
 *           • no axis_arr[d]==1 for d < s, and
 *           • for every d ≥ s, either axis_arr[d]==1 or in_dims[d]==1.
 *         If no such suffix exists, returns -1.
 *
 * @param[in] in_dims   4-element array {N, H, W, C}
 * @param[in] axis_arr  4-element mask {axis_n, axis_h, axis_w, axis_c}
 * @return  suffix start index (0..3), or –1 if generic path
 */
__STATIC_FORCEINLINE int32_t arm_reduce_get_flatten_suffix_start_from_arrays(const int32_t in_dims[4],
                                                                             const int32_t axis_arr[4])
{
    uint8_t axis_mask = (uint8_t)(axis_arr[0] & 1) << 3 | (uint8_t)(axis_arr[1] & 1) << 2 |
        (uint8_t)(axis_arr[2] & 1) << 1 | (uint8_t)(axis_arr[3] & 1) << 0;

    uint8_t input_mask = (uint8_t)(in_dims[0] == 1) << 3 | (uint8_t)(in_dims[1] == 1) << 2 |
        (uint8_t)(in_dims[2] == 1) << 1 | (uint8_t)(in_dims[3] == 1) << 0;

    uint8_t union_mask = axis_mask | input_mask;

    if (axis_mask & 0x8)
    {
        return (union_mask & 0xF) == 0xF ? 0 : -1;
    }
    if (axis_mask & 0x4)
    {
        return (union_mask & 0x7) == 0x7 ? 1 : -1;
    }
    if (axis_mask & 0x2)
    {
        return (union_mask & 0x3) == 0x3 ? 2 : -1;
    }
    if (axis_mask & 0x1)
    {
        return (union_mask & 0x1) == 0x1 ? 3 : -1;
    }
    return -1;
}

/**
 * @brief Reports whether the reduced axes of a 4-D tensor form one contiguous block followed by kept axes, as in a
 *        NHWC mean over H and W, and gives the flattened sizes. Axes of size 1 are ignored.
 *
 * @param[in]  in_dims   4-element array {n, h, w, c}
 * @param[in]  axis_arr  4-element mask {axis_n, axis_h, axis_w, axis_c}
 * @param[out] outer     Product of the dims before the reduced block
 * @param[out] reduce    Product of the reduced dims
 * @param[out] inner     Product of the dims after the reduced block
 * @return  1 if the input is [outer, reduce, inner] with the middle dim reduced and inner > 1, otherwise 0
 */
__STATIC_FORCEINLINE int32_t arm_reduce_get_middle_block_from_arrays(const int32_t in_dims[4],
                                                                     const int32_t axis_arr[4],
                                                                     int32_t *outer,
                                                                     int32_t *reduce,
                                                                     int32_t *inner)
{
    int32_t first = -1;
    int32_t last = -1;
    for (int32_t d = 0; d < 4; ++d)
    {
        if (axis_arr[d] && in_dims[d] > 1)
        {
            first = first < 0 ? d : first;
            last = d;
        }
    }
    if (first < 0)
    {
        return 0;
    }
    *outer = 1;
    *reduce = 1;
    *inner = 1;
    for (int32_t d = 0; d < 4; ++d)
    {
        if (d < first)
        {
            *outer *= in_dims[d];
        }
        else if (d > last)
        {
            *inner *= in_dims[d];
        }
        else if (axis_arr[d])
        {
            *reduce *= in_dims[d];
        }
        else if (in_dims[d] > 1)
        {
            return 0;
        }
    }
    return *inner > 1;
}

/*
 * Constants of arm_sqrt_s16_tablefree(). The magic constant seeds a float32
 * reciprocal square root from the bit pattern of the input, K0 and K1 are the
 * additive constants of the two Newton steps that follow. The chain returns
 * 2^7 * sqrt(z), and the input conversion pre-scales by 2^-14 (the SHIFT
 * immediate of the int-to-float conversion) to cancel that exactly. The three
 * constants were tuned jointly over the whole float32 mantissa range;
 * changing any one of them requires retuning the others.
 */
#define ARM_NN_SQRT_S16_TABLEFREE_SHIFT 14
#define ARM_NN_SQRT_S16_TABLEFREE_MAGIC UINT32_C(0x5F5FB6C4)
#define ARM_NN_SQRT_S16_TABLEFREE_K0 (-4.76426697f)
#define ARM_NN_SQRT_S16_TABLEFREE_K1 (-48.0000114f)

/**
 * @brief One element of arm_sqrt_s16_tablefree(): the float32 chain the MVE
 *        path evaluates per lane, so the two agree bit for bit on any IEEE-754
 *        float32 implementation with round-to-nearest-even and a fused
 *        multiply-add (fmaf). Every product after the pre-scale either has two
 *        uses or feeds an fmaf or a conversion, never another lone multiply, so a compiler
 *        allowed to reassociate (-ffast-math) still has no chain to reorder,
 *        and no product feeds a bare add, so there is nothing to contract.
 * @param[in]  value  input code; values <= 0 give 0
 * @param[in]  scale  input_scale / (output_scale * output_scale) as float32
 * @return     trunc(sqrt(value * scale)) saturated to 32767
 */
__STATIC_FORCEINLINE int16_t arm_nn_sqrt_s16_tablefree_element(const int32_t value, const float scale)
{
    const int32_t x = value > 0 ? value : 0;
    /* The first product is exact (x < 2^15 times a power of two), so the
     * pre-scale and the layer scale round once in total whichever way a
     * compiler groups them; the MVE path applies the pre-scale inside VCVT. */
    const float z = ((float)x * (1.0f / (float)(1 << ARM_NN_SQRT_S16_TABLEFREE_SHIFT))) * scale;
    uint32_t bits;
    float r0;

    memcpy(&bits, &z, sizeof(bits));
    bits = ARM_NN_SQRT_S16_TABLEFREE_MAGIC - (bits >> 1);
    memcpy(&r0, &bits, sizeof(r0));

    const float u0 = z * r0;
    const float t0 = fmaf(u0, r0, ARM_NN_SQRT_S16_TABLEFREE_K0);
    const float r1 = r0 * t0;
    const float u1 = z * r1;
    const float t1 = fmaf(r1, u1, ARM_NN_SQRT_S16_TABLEFREE_K1);
    const float y = u1 * t1;

    if (y >= 32767.0f)
    {
        return 32767;
    }
    return (int16_t)y;
}

/* The path arm_nn_dequantize_f16_bits_f32() takes */
#if ARM_NN_ENABLE_F16 && defined(ARM_MATH_MVE_FLOAT16) && !defined(ARM_MATH_AUTOVECTORIZE)
    #define ARM_NN_DEQUANTIZE_F16_MVE
#elif defined(__ARM_FP) && (__ARM_FP & 4) && defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M') &&             \
    !defined(__ARM_BIG_ENDIAN)
    /* Every M-profile FPU converts half to single (VCVTB), whatever __ARM_FP says about half precision */
    #define ARM_NN_DEQUANTIZE_F16_FPU
#endif

#if !defined(ARM_NN_DEQUANTIZE_F16_MVE) && !defined(ARM_NN_DEQUANTIZE_F16_FPU)
/**
 * @brief Integer widening of one float16 bit pattern, with the result of the FPU's VCVTB at reset FPSCR: exact for
 *        every finite half and Inf, and a NaN keeps its sign and payload and comes back quiet. Raises no FP flag.
 *        Half subnormals are normal singles: renormalize.
 *
 * @param[in]  h  The binary16 bits in the low 16 bits.
 *
 * @return     The binary32 bits.
 */
__STATIC_FORCEINLINE uint32_t arm_nn_f16_bits_to_f32_bits(const uint32_t h)
{
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    if (exp == 0x1Fu)
    {
        return sign | 0x7F800000u | (mant << 13) | (mant != 0u ? 0x00400000u : 0u);
    }
    if (exp != 0u)
    {
        return sign | ((exp + 112u) << 23) | (mant << 13);
    }
    if (mant == 0u)
    {
        return sign;
    }
    uint32_t shift = 0u;
    while ((mant & 0x400u) == 0u)
    {
        mant <<= 1;
        shift++;
    }
    return sign | ((113u - shift) << 23) | ((mant & 0x3FFu) << 13);
}
#endif

#if defined(ARM_NN_DEQUANTIZE_F16_MVE)
/**
 * @brief Widen four binary16 bit patterns, one in the low half of each lane, to binary32 bits. The vector VCVTB
 *        gives the default NaN for every NaN, so NaN lanes are rebuilt from the input as the scalar paths give
 *        them: sign and payload kept, quiet bit set, whatever FPSCR.DN holds.
 *
 * @param[in]  h  The binary16 bits, zero-extended to 32 bits per lane.
 *
 * @return     The binary32 bits.
 */
__STATIC_FORCEINLINE uint32x4_t arm_nn_vcvtbq_f32_f16_bits(const uint32x4_t h)
{
    const uint32x4_t converted = vreinterpretq_u32_f32(arm_nn_vcvtbq_f32_f16(vreinterpretq_f16_u32(h)));
    /* h << 13 puts the payload in bits 22..0; the constant covers the exponent and the quiet bit */
    const uint32x4_t nan =
        vorrq(vorrq(vshlq_n_u32(h, 13), vdupq_n_u32(0x7FC00000u)), vandq(vshlq_n_u32(h, 16), vdupq_n_u32(0x80000000u)));
    return vpselq(nan, converted, vcmphiq_n_u32(vandq(h, vdupq_n_u32(0x7FFFu)), 0x7C00u));
}
#endif

/**
 * @brief The body of arm_dequantize_f16_bits_f32() without its argument checks, inline so that a caller with a
 *        small or constant size pays no call. Each element gives what the path's hardware half-to-single conversion
 *        gives; arm_dequantize_f16_bits_f32() documents the paths.
 *
 * @param[in]   input       Pointer to the binary16 bit patterns, not NULL unless block_size is 0.
 * @param[out]  output      Pointer to the float32 output array, 4-byte aligned and not overlapping input.
 * @param[in]   block_size  Number of elements, not negative (unchecked: the vector path would store
 *                          block_size & 3 elements for a negative size).
 */
__STATIC_FORCEINLINE void arm_nn_dequantize_f16_bits_f32(const uint16_t *input, float *output, const int32_t block_size)
{
#if defined(ARM_NN_DEQUANTIZE_F16_MVE)
    /*
     * A widening load puts half j of a 4-block in the low half of lane j, which is what the bottom-half VCVT
     * converts, so the output keeps element order.
     */
    const uint16_t *in = input;
    float *out = output;
    for (int32_t n = block_size >> 2; n > 0; n--)
    {
        vst1q(out, vreinterpretq_f32_u32(arm_nn_vcvtbq_f32_f16_bits(vldrhq_u32(in))));
        in += 4;
        out += 4;
    }
    if ((block_size & 3) != 0)
    {
        const mve_pred16_t p = vctp32q((uint32_t)(block_size & 3));
        vst1q_p(out, vreinterpretq_f32_u32(arm_nn_vcvtbq_f32_f16_bits(vldrhq_z_u32(in, p))), p);
    }
#elif defined(ARM_NN_DEQUANTIZE_F16_FPU)
    int32_t i = 0;
    for (; i + 2 <= block_size; i += 2)
    {
        /* Two halves per word, read through memcpy: arm_dequantize_f16_f32() passes float16_t storage */
        float in;
        memcpy(&in, &input[i], sizeof(in));
        __asm("vcvtb.f32.f16 %0, %2\n\t"
              "vcvtt.f32.f16 %1, %2"
              : "=&t"(output[i]), "=&t"(output[i + 1])
              : "t"(in));
    }
    if (i < block_size)
    {
        uint32_t h = 0u;
        float in;
        memcpy(&h, &input[i], sizeof(uint16_t));
        memcpy(&in, &h, sizeof(in));
        __asm("vcvtb.f32.f16 %0, %1" : "=t"(output[i]) : "t"(in));
    }
#else
    for (int32_t i = 0; i < block_size; i++)
    {
        /* Read through memcpy: arm_dequantize_f16_f32() passes float16_t storage */
        uint16_t h;
        uint32_t f;
        memcpy(&h, &input[i], sizeof(h));
        f = arm_nn_f16_bits_to_f32_bits(h);
        memcpy(&output[i], &f, sizeof(f));
    }
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* ARM_NNSUPPORTFUNCTIONS_H */
