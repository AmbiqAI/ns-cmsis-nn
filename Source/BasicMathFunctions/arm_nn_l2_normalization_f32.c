/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 */
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

#if ARM_NN_ENABLE_F32
static inline float32_t squared_norm(const float32_t *input, int32_t width)
{
    int32_t i = 0;
    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
    float32x4_t a = vdupq_n_f32(0), b = a;
    for (; i <= width - 8; i += 8)
    {
        const float32x4_t x = vld1q_f32(input + i), y = vld1q_f32(input + i + 4);
        a = vfmaq(a, x, x);
        b = vfmaq(b, y, y);
    }
    for (; i < width; i += 4)
    {
        const float32x4_t x = vld1q_z_f32(input + i, vctp32q(width - i));
        a = vfmaq(a, x, x);
    }
    return arm_nn_vec_reduce_add_f32(vaddq(a, b));
    #else
    float32_t a = 0, b = 0, c = 0, d = 0;
    for (; i <= width - 4; i += 4)
    {
        a += input[i] * input[i];
        b += input[i + 1] * input[i + 1];
        c += input[i + 2] * input[i + 2];
        d += input[i + 3] * input[i + 3];
    }
    for (; i < width; ++i)
    {
        a += input[i] * input[i];
    }
    return (a + b) + (c + d);
    #endif
}

arm_cmsis_nn_status
arm_nn_l2_normalization_f32(const float32_t *input, int32_t num_rows, int32_t row_size, float32_t *output)
{
    if (!input || !output || num_rows <= 0 || row_size <= 0 ||
        num_rows > (INT32_MAX / (int32_t)sizeof(float32_t)) / row_size)
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }
    for (int32_t row = 0; row < num_rows; ++row)
    {
        float32_t sum = squared_norm(input, row_size);
        uint32_t bits;
        arm_nn_copy_word(&bits, &sum);
        /* Near overflow, a reassociated sum can change finite versus infinite.
         * Use the unfused LiteRT reference convention for a stable boundary across targets. */
        if (bits >= 0x7f000000u)
        {
            volatile float32_t ordered = 0;
            for (int32_t i = 0; i < row_size; ++i)
            {
                volatile float32_t square = input[i] * input[i];
                ordered = ordered + square;
            }
            sum = ordered;
            arm_nn_copy_word(&bits, &sum);
        }
        if (bits >= 0x7f800000u)
        {
            for (int32_t i = 0; i < row_size; ++i)
            {
                uint32_t value;
                arm_nn_copy_word(&value, input + i);
                const uint32_t result =
                    bits > 0x7f800000u || (value & 0x7fffffffu) >= 0x7f800000u ? 0x7fc00000u : value & 0x80000000u;
                arm_nn_copy_word(output + i, &result);
            }
        }
        else
        {
            const float32_t norm = __builtin_sqrtf(sum);
            const float32_t scale = 1.0f / (norm < 1e-6f ? 1e-6f : norm);
    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
            for (int32_t i = 0; i < row_size; i += 4)
            {
                const mve_pred16_t p = vctp32q(row_size - i);
                vstrwq_p_f32(output + i, vmulq_n_f32(vld1q_z_f32(input + i, p), scale), p);
            }
    #else
            for (int32_t i = 0; i < row_size; ++i)
            {
                output[i] = input[i] * scale;
            }
    #endif
        }
        input += row_size;
        output += row_size;
    }
    return ARM_CMSIS_NN_SUCCESS;
}
#endif
