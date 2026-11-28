/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 */
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

#if ARM_NN_ENABLE_F32

static inline float32_t squared_norm(const float32_t *input, int32_t width)
{
    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
    float32x4_t sum = vdupq_n_f32(0);
    for (int32_t n = width / 4; n > 0; --n, input += 4)
    {
        const float32x4_t v = vld1q_f32(input);
        sum = vfmaq(sum, v, v);
    }
    if (width % 4)
    {
        const float32x4_t v = vld1q_z_f32(input, vctp32q(width % 4));
        sum = vfmaq(sum, v, v);
    }
    return arm_nn_vec_reduce_add_f32(sum);
    #else
    float32_t sum = 0.0f;
    for (int32_t n = width / 4; n > 0; --n, input += 4)
    {
        const float32_t a = input[0], b = input[1], c = input[2], d = input[3];
        sum += a * a;
        sum += b * b;
        sum += c * c;
        sum += d * d;
    }
    for (int32_t i = 0; i < width % 4; ++i)
    {
        sum += input[i] * input[i];
    }
    return sum;
    #endif
}

static inline void scale_row(const float32_t *input, float32_t *output, int32_t width, float32_t scale)
{
    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
    for (int32_t n = width / 4; n > 0; --n, input += 4, output += 4)
    {
        vst1q(output, vmulq_n_f32(vld1q_f32(input), scale));
    }
    if (width % 4)
    {
        const mve_pred16_t p = vctp32q(width % 4);
        vstrwq_p_f32(output, vmulq_n_f32(vld1q_z_f32(input, p), scale), p);
    }
    #else
    for (int32_t n = width / 4; n > 0; --n, input += 4, output += 4)
    {
        const float32_t a = input[0], b = input[1], c = input[2], d = input[3];
        output[0] = a * scale;
        output[1] = b * scale;
        output[2] = c * scale;
        output[3] = d * scale;
    }
    for (int32_t i = 0; i < width % 4; ++i)
    {
        output[i] = input[i] * scale;
    }
    #endif
}

/* A positive result is the ordered squared norm. Zero means the entire exceptional row
 * has already been written. Keep its ordered replay off the normal row path. */
static __attribute__((noinline, cold)) float32_t normalize_large_row(const float32_t *input,
                                                                     float32_t *output,
                                                                     int32_t width)
{
    /* Match the unfused reference overflow boundary across targets. */
    volatile float32_t ordered = 0;
    for (int32_t i = 0; i < width; ++i)
    {
        volatile float32_t square = input[i] * input[i];
        ordered = ordered + square;
    }
    const float32_t sum = ordered;
    uint32_t bits;
    arm_nn_copy_word(&bits, &sum);
    if (bits < 0x7f800000u)
    {
        return sum;
    }
    for (int32_t i = 0; i < width; ++i)
    {
        uint32_t value;
        arm_nn_copy_word(&value, input + i);
        const uint32_t result =
            bits > 0x7f800000u || (value & 0x7fffffffu) >= 0x7f800000u ? 0x7fc00000u : value & 0x80000000u;
        arm_nn_copy_word(output + i, &result);
    }
    return 0.0f;
}

static inline void normalize_single(const float32_t *input, float32_t *output)
{
    uint32_t word;
    arm_nn_copy_word(&word, input);
    const uint32_t magnitude = word & 0x7fffffffu;
    if (magnitude < 0x358637bdu) /* binary32 representation of 1e-6f */
    {
        *output = *input * 1e6f;
        return;
    }
    if (magnitude < 0x5f800000u) /* Magnitude below 2^64 guarantees a finite square. */
    {
        const uint32_t result = (word & 0x80000000u) | 0x3f800000u;
        arm_nn_copy_word(output, &result);
        return;
    }
    /* A positive square can saturate to FLT_MAX in a directed rounding mode. */
    const float32_t sum = normalize_large_row(input, output, 1);
    if (sum != 0.0f)
    {
        *output = *input * (1.0f / __builtin_sqrtf(sum));
    }
}

arm_cmsis_nn_status
arm_nn_l2_normalization_f32(const float32_t *input, int32_t num_rows, int32_t row_size, float32_t *output)
{
    if (!input || !output || num_rows <= 0 || row_size <= 0 ||
        (uint64_t)(uint32_t)num_rows * (uint32_t)row_size > INT32_MAX / sizeof(float32_t))
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }
    if (row_size == 1)
    {
        for (int32_t i = 0; i < num_rows; ++i)
        {
            normalize_single(input + i, output + i);
        }
        return ARM_CMSIS_NN_SUCCESS;
    }
    for (int32_t row = 0; row < num_rows; ++row, input += row_size, output += row_size)
    {
        float32_t sum = squared_norm(input, row_size);
        uint32_t bits;
        arm_nn_copy_word(&bits, &sum);
        if (bits >= 0x7f000000u)
        {
            sum = normalize_large_row(input, output, row_size);
            if (sum == 0.0f)
            {
                continue;
            }
        }
        const float32_t norm = __builtin_sqrtf(sum);
        scale_row(input, output, row_size, 1.0f / (norm < 1e-6f ? 1e-6f : norm));
    }
    return ARM_CMSIS_NN_SUCCESS;
}
#endif
