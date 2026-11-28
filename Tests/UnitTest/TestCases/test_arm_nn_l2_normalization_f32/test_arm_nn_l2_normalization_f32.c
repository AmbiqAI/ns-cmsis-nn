/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 */
#include "arm_nnfunctions.h"
#include "unity.h"
#include "l2_data.h"
#include <math.h>
#include <string.h>

static void l2_embeddings(void)
{
    float out[202];
    out[0] = out[201] = 777;
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_l2_normalization_f32(embedding, 2, 100, out + 1));
    for (int i = 0; i < 200; ++i)
    {
        TEST_ASSERT_FLOAT_WITHIN(1e-7f, expected_embedding[i], out[i + 1]);
    }
    TEST_ASSERT_EQUAL_FLOAT(777, out[0]);
    TEST_ASSERT_EQUAL_FLOAT(777, out[201]);
}

static void l2_tails(void)
{
    for (int width = 1; width <= 17; ++width)
    {
        float out[20];
        out[0] = out[width + 1] = 555;
        for (int i = 0; i < width; ++i)
        {
            out[i + 1] = i % 2 ? -3.0f : 3.0f;
        }
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_l2_normalization_f32(out + 1, 1, width, out + 1));
        for (int i = 0; i < width; ++i)
        {
            const float expected = (i % 2 ? -1.0f : 1.0f) / sqrtf((float)width);
            TEST_ASSERT_FLOAT_WITHIN(2e-7f, expected, out[i + 1]);
        }
        TEST_ASSERT_EQUAL_FLOAT(555, out[0]);
        TEST_ASSERT_EQUAL_FLOAT(555, out[width + 1]);
    }
}

static uint32_t l2_bits(float x)
{
    uint32_t word;
    memcpy(&word, &x, sizeof(word));
    return word;
}

static void l2_epsilon(void)
{
    float v[] = {0.0f, -0.0f, -2.5e-7f, 1e-6f, -2e-6f};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_l2_normalization_f32(v, 5, 1, v));
    TEST_ASSERT_EQUAL_HEX32(0, l2_bits(v[0]));
    TEST_ASSERT_EQUAL_HEX32(0x80000000, l2_bits(v[1]));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, -0.25f, v[2]);
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 1.0f, v[3]);
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, -1.0f, v[4]);
}

static void l2_nonfinite(void)
{
    float v[] = {NAN, 1, -INFINITY, -2, 1e30f, -1e30f, 3, -4};
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_l2_normalization_f32(v, 4, 2, v));
    for (int i = 0; i < 3; ++i)
    {
        TEST_ASSERT_TRUE((l2_bits(v[i]) & 0x7fffffffu) > 0x7f800000u);
    }
    TEST_ASSERT_EQUAL_HEX32(0x80000000, l2_bits(v[3]));
    TEST_ASSERT_EQUAL_HEX32(0, l2_bits(v[4]));
    TEST_ASSERT_EQUAL_HEX32(0x80000000, l2_bits(v[5]));
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, 0.6f, v[6]);
    TEST_ASSERT_FLOAT_WITHIN(1e-7f, -0.8f, v[7]);
}

/* Two adjacent floats straddle overflow under separate binary32 products and additions. */
static void l2_overflow_boundary(void)
{
    const uint32_t words[] = {0x5f000802, 0x5f5daf36, 0x5f000802, 0x5f5daf37};
    float v[4];
    memcpy(v, words, sizeof(v));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_l2_normalization_f32(v, 2, 2, v));
    TEST_ASSERT_FLOAT_WITHIN(2e-7f, 0.50012225f, v[0]);
    TEST_ASSERT_FLOAT_WITHIN(2e-7f, 0.8659548f, v[1]);
    TEST_ASSERT_EQUAL_HEX32(0, l2_bits(v[2]));
    TEST_ASSERT_EQUAL_HEX32(0, l2_bits(v[3]));

    const uint32_t single_words[] = {0xdf7fffff, 0xdf800000, 0x7f800000, 0xffc12000};
    memcpy(v, single_words, sizeof(v));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_l2_normalization_f32(v, 4, 1, v));
    TEST_ASSERT_EQUAL_HEX32(0xbf800000, l2_bits(v[0]));
    TEST_ASSERT_EQUAL_HEX32(0x80000000, l2_bits(v[1]));
    TEST_ASSERT_TRUE((l2_bits(v[2]) & 0x7fffffffu) > 0x7f800000u);
    TEST_ASSERT_TRUE((l2_bits(v[3]) & 0x7fffffffu) > 0x7f800000u);
}

static void l2_invalid(void)
{
    float value = 42;
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_l2_normalization_f32(NULL, 1, 1, &value));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_l2_normalization_f32(&value, 1, 1, NULL));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_l2_normalization_f32(&value, -1, 1, &value));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_l2_normalization_f32(&value, 1, 0, &value));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_l2_normalization_f32(&value, INT32_MAX, 2, &value));
    TEST_ASSERT_EQUAL_FLOAT(42, value);
}
