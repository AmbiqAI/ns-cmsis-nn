/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 */
#include "arm_nnfunctions.h"
#include "unity.h"
#include <string.h>
#include "sincos_data.h"

enum { angle_count = sizeof(angles) / sizeof(angles[0]) };

static uint16_t as_bits(float16_t value)
{
    uint16_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static void check_pair(const float16_t *sine, const float16_t *cosine, int count)
{
    for (int i = 0; i < count; ++i)
    {
        TEST_ASSERT_UINT16_WITHIN(1, expected_sine[i], as_bits(sine[i]));
        TEST_ASSERT_UINT16_WITHIN(1, expected_cosine[i], as_bits(cosine[i]));
    }
}

static void sincos_angles(void)
{
    float16_t input[angle_count], sine[angle_count + 2], cosine[angle_count + 2];
    memcpy(input, angles, sizeof(input));
    for (int count = 1; count <= angle_count; ++count)
    {
        sine[0] = cosine[0] = sine[count + 1] = cosine[count + 1] = 19.0f;
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_sincos_f16(input, sine + 1, cosine + 1, count));
        check_pair(sine + 1, cosine + 1, count);
        TEST_ASSERT_EQUAL_FLOAT(19, sine[0]);
        TEST_ASSERT_EQUAL_FLOAT(19, cosine[0]);
        TEST_ASSERT_EQUAL_FLOAT(19, sine[count + 1]);
        TEST_ASSERT_EQUAL_FLOAT(19, cosine[count + 1]);
    }
}

static void sincos_inplace(void)
{
    float16_t sine[angle_count], cosine[angle_count];
    memcpy(sine, angles, sizeof(sine));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_sincos_f16(sine, sine, cosine, angle_count));
    check_pair(sine, cosine, angle_count);
    memcpy(cosine, angles, sizeof(cosine));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_sincos_f16(cosine, sine, cosine, angle_count));
    check_pair(sine, cosine, angle_count);
}

static void sincos_special(void)
{
    const uint16_t values[] = {0x8000u, 0, 0x7c00u, 0xfc00u, 0x7e34u, 0xfd23u};
    float16_t input[6], sine[6], cosine[6];
    memcpy(input, values, sizeof(input));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, arm_nn_sincos_f16(input, sine, cosine, 6));
    for (int i = 0; i < 2; ++i)
    {
        TEST_ASSERT_EQUAL_HEX16(values[i], as_bits(sine[i]));
        TEST_ASSERT_EQUAL_FLOAT(1, cosine[i]);
    }
    for (int i = 2; i < 6; ++i)
    {
        TEST_ASSERT_EQUAL_HEX16(0x7e00u, as_bits(sine[i]) & 0x7e00u);
        TEST_ASSERT_EQUAL_HEX16(0x7e00u, as_bits(cosine[i]) & 0x7e00u);
    }
}

static void sincos_arguments(void)
{
    float16_t x = 2, s = 19, c = 19;
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_sincos_f16(NULL, &s, &c, 1));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_sincos_f16(&x, NULL, &c, 1));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_sincos_f16(&x, &s, NULL, 1));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_sincos_f16(&x, &s, &s, 1));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_sincos_f16(&x, &s, &c, 0));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_sincos_f16(&x, &s, &c, -1));
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, arm_nn_sincos_f16(&x, &s, &c, INT32_MAX));
    TEST_ASSERT_EQUAL_FLOAT(19, s);
    TEST_ASSERT_EQUAL_FLOAT(19, c);
}
