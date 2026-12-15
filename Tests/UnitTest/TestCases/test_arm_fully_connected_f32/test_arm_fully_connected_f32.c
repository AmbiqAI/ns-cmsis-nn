/*
 * SPDX-FileCopyrightText: Copyright 2026 Ambiq
 *
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 *
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

#include <arm_nnfunctions.h>
#include <arm_nnsupportfunctions.h>
#include <math.h>
#include <string.h>
#include <unity.h>

// arm_fully_connected_f32 on top of arm_nn_mat_mult_nt_t_f32: K >= 32 takes the contiguous-K MVE kernel in
// groups of four rhs rows plus a single-row remainder, K < 32 the gather kernel (#417). Values are small
// multiples of 1/8 and 1/4 so every product is a multiple of 1/32 and the f32 reference is exact.
// The f32 kernel result is exact, so the tolerance only absorbs the reference's own rounding.

#define FC_MAX_BATCH 2
#define FC_MAX_K 1024
#define FC_MAX_N 13

static float32_t fc_x[FC_MAX_BATCH * FC_MAX_K];
static float32_t fc_w[FC_MAX_N * FC_MAX_K];
static float32_t fc_bias[FC_MAX_N];
static float32_t fc_y[FC_MAX_BATCH * FC_MAX_N];
static float32_t fc_ref[FC_MAX_BATCH * FC_MAX_N];

// Deterministic hash so rows with K a multiple of the period do not repeat each other.
static uint32_t fc_hash(int32_t i, int32_t seed)
{
    uint32_t h = (uint32_t)i * 2654435761u + (uint32_t)seed * 40503u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return h;
}

static float32_t fc_input_value(int32_t i, int32_t seed)
{
    return (float32_t)((float32_t)((int32_t)(fc_hash(i, seed) & 15u) - 8) / 8.0f);
}

static float32_t fc_weight_value(int32_t i, int32_t seed)
{
    return (float32_t)((float32_t)((int32_t)(fc_hash(i, seed) & 7u) - 4) / 4.0f);
}

static void fc_f32_case(int32_t batch, int32_t k, int32_t n, int32_t use_bias, float32_t act_min, float32_t act_max)
{
    const cmsis_nn_context ctx = {NULL, 0};
    const cmsis_nn_dims input_dims = {batch, 1, 1, k};
    const cmsis_nn_dims filter_dims = {k, 1, 1, n};
    const cmsis_nn_dims bias_dims = {1, 1, 1, n};
    const cmsis_nn_dims output_dims = {batch, 1, 1, n};
    const int32_t seed = k * 7 + n;
    cmsis_nn_fc_params_f32 fc_params;

    TEST_ASSERT_TRUE(batch <= FC_MAX_BATCH && k <= FC_MAX_K && n <= FC_MAX_N);
    memset(&fc_params, 0, sizeof(fc_params));
    fc_params.activation.min = (float32_t)act_min;
    fc_params.activation.max = (float32_t)act_max;
    fc_params.weight_format = ARM_NN_WEIGHT_FORMAT_STANDARD;

    for (int32_t i = 0; i < batch * k; ++i)
    {
        fc_x[i] = fc_input_value(i, seed);
    }
    for (int32_t i = 0; i < n * k; ++i)
    {
        fc_w[i] = fc_weight_value(i, seed + 1);
    }
    for (int32_t i = 0; i < n; ++i)
    {
        fc_bias[i] = fc_input_value(i, seed + 2);
    }
    for (int32_t i = 0; i < batch * n; ++i)
    {
        fc_y[i] = (float32_t)0.0f;
    }

    for (int32_t b = 0; b < batch; ++b)
    {
        for (int32_t col = 0; col < n; ++col)
        {
            float32_t acc = use_bias ? (float32_t)fc_bias[col] : 0.0f;
            for (int32_t i = 0; i < k; ++i)
            {
                acc += (float32_t)fc_x[b * k + i] * (float32_t)fc_w[col * k + i];
            }
            fc_ref[b * n + col] = fminf(fmaxf(acc, act_min), act_max);
        }
    }

    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                      arm_fully_connected_f32(&ctx,
                                              &fc_params,
                                              &input_dims,
                                              fc_x,
                                              &filter_dims,
                                              fc_w,
                                              &bias_dims,
                                              use_bias ? fc_bias : NULL,
                                              &output_dims,
                                              fc_y,
                                              ARM_NN_LAYOUT_NHWC));

    for (int32_t i = 0; i < batch * n; ++i)
    {
        TEST_ASSERT_FLOAT_WITHIN(1.0e-4f, fc_ref[i], (float32_t)fc_y[i]);
    }
}

// The KWS classifier layer: three groups of four rhs rows, no remainder.
void fully_connected_1024_to_12_f32(void) { fc_f32_case(1, 1024, 12, 1, -1.0e4f, 1.0e4f); }

// One remainder row after the groups of four; batch 2 with and without bias.
void fully_connected_1024_to_13_batch2_f32(void)
{
    fc_f32_case(2, 1024, 13, 1, -1.0e4f, 1.0e4f);
    fc_f32_case(2, 1024, 13, 0, -1.0e4f, 1.0e4f);
}

// K just at and past the contiguous threshold with a one-element and a seven-element vector tail.
void fully_connected_k33_k39_n5_f32(void)
{
    fc_f32_case(1, 33, 5, 1, -1.0e4f, 1.0e4f);
    fc_f32_case(1, 39, 5, 1, -1.0e4f, 1.0e4f);
}

// Tight clamp on a contiguous-K shape: both bounds must bite.
void fully_connected_k39_n5_clamped_f32(void) { fc_f32_case(1, 39, 5, 1, -1.5f, 1.5f); }

// K just below the threshold: the gather kernel, one full 8-row block plus a single-row remainder.
void fully_connected_k31_n9_f32(void)
{
    fc_f32_case(1, 31, 9, 1, -1.0e4f, 1.0e4f);
    fc_f32_case(2, 31, 9, 0, -1.0e4f, 1.0e4f);
}

// arm_nn_mat_mult_nt_t_f32 called directly, as the convolution kernels call it: several lhs rows per call. Builds
// without the MVE kernel compute 4 lhs rows by 4 rhs rows per register block, then one 2 by 4 block for two or three
// leftover lhs rows, and the remaining rows and columns one element at a time.

#define MM_MAX_LHS_ROWS 9
#define MM_MAX_RHS_ROWS 9
#define MM_MAX_ROW_GAP 3
#define MM_UNWRITTEN 12345.0f

static float32_t mm_y[MM_MAX_LHS_ROWS * (MM_MAX_RHS_ROWS + MM_MAX_ROW_GAP)];

// Output rows are row_gap elements further apart than they are long; the kernel must leave the gaps alone.
static void mat_mult_f32_case(int32_t lhs_rows,
                              int32_t rhs_rows,
                              int32_t k,
                              int32_t row_gap,
                              int32_t use_bias,
                              float32_t act_min,
                              float32_t act_max)
{
    const int32_t row_stride = rhs_rows + row_gap;
    const int32_t seed = (lhs_rows * 11 + rhs_rows) * 13 + k;

    TEST_ASSERT_TRUE(lhs_rows <= MM_MAX_LHS_ROWS && rhs_rows <= MM_MAX_RHS_ROWS && row_gap <= MM_MAX_ROW_GAP);
    TEST_ASSERT_TRUE(lhs_rows * k <= FC_MAX_BATCH * FC_MAX_K && k <= FC_MAX_K && rhs_rows <= FC_MAX_N);

    for (int32_t i = 0; i < lhs_rows * k; ++i)
    {
        fc_x[i] = fc_input_value(i, seed);
    }
    for (int32_t i = 0; i < rhs_rows * k; ++i)
    {
        fc_w[i] = fc_weight_value(i, seed + 1);
    }
    for (int32_t i = 0; i < rhs_rows; ++i)
    {
        fc_bias[i] = fc_input_value(i, seed + 2);
    }
    for (int32_t i = 0; i < lhs_rows * row_stride; ++i)
    {
        mm_y[i] = MM_UNWRITTEN;
    }

    TEST_ASSERT_EQUAL(
        ARM_CMSIS_NN_SUCCESS,
        arm_nn_mat_mult_nt_t_f32(
            fc_x, fc_w, use_bias ? fc_bias : NULL, mm_y, lhs_rows, rhs_rows, k, row_stride, act_min, act_max));

    for (int32_t r = 0; r < lhs_rows; ++r)
    {
        for (int32_t c = 0; c < rhs_rows; ++c)
        {
            float32_t acc = use_bias ? fc_bias[c] : 0.0f;
            for (int32_t i = 0; i < k; ++i)
            {
                acc += fc_x[r * k + i] * fc_w[c * k + i];
            }
            TEST_ASSERT_FLOAT_WITHIN(1.0e-4f, fminf(fmaxf(acc, act_min), act_max), mm_y[r * row_stride + c]);
        }
        for (int32_t c = rhs_rows; c < row_stride; ++c)
        {
            TEST_ASSERT_EQUAL_FLOAT(MM_UNWRITTEN, mm_y[r * row_stride + c]);
        }
    }
}

// Every count of lhs rows and rhs rows from 1 to 9: none, one and two 4x4 blocks, the 2x4 block, single rows and
// single columns in every combination. The 2x4 block takes k in pairs: K of 1 has no pair, 7 ends on an odd k, and
// 2 and 16 do not. Each shape runs with a bias and adjacent output rows, and without a bias and with spaced rows.
void mat_mult_nt_t_row_col_sweep_f32(void)
{
    const int32_t ks[] = {1, 2, 7, 16};
    for (int32_t lhs_rows = 1; lhs_rows <= MM_MAX_LHS_ROWS; ++lhs_rows)
    {
        for (int32_t rhs_rows = 1; rhs_rows <= MM_MAX_RHS_ROWS; ++rhs_rows)
        {
            for (size_t i = 0; i < sizeof(ks) / sizeof(ks[0]); ++i)
            {
                mat_mult_f32_case(lhs_rows, rhs_rows, ks[i], 0, 1, -1.0e4f, 1.0e4f);
                mat_mult_f32_case(lhs_rows, rhs_rows, ks[i], MM_MAX_ROW_GAP, 0, -1.0e4f, 1.0e4f);
            }
        }
    }
}

// A clamp that bites on both sides, on shapes that reach a 4x4 block, the 2x4 block, a single row and a single column.
void mat_mult_nt_t_clamped_f32(void)
{
    mat_mult_f32_case(7, 9, 16, 0, 1, -0.5f, 0.5f);
    mat_mult_f32_case(6, 5, 7, 2, 0, -0.25f, 0.25f);
}

// K of 200 and 201 with seven lhs rows: long sums in every block kind, with a full and a partial last pair of k.
void mat_mult_nt_t_long_k_f32(void)
{
    mat_mult_f32_case(7, 6, 200, 0, 1, -1.0e4f, 1.0e4f);
    mat_mult_f32_case(7, 6, 201, 1, 1, -1.0e4f, 1.0e4f);
}

// Seven lhs rows by five rhs rows of one repeated dot product that cancels to 1: outputs from a 4x4 block, the 2x4
// block, the single row and the single column must be identical, whatever the build does about fused multiply-add.
// A Helium build is skipped: its vector loop and its scalar tail round this product differently.
void mat_mult_nt_t_same_value_everywhere_f32(void)
{
#if defined(ARM_MATH_MVEF) || (defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 2))
    TEST_IGNORE_MESSAGE("Helium build: no scalar blocks");
#else
    const int32_t lhs_rows = 7;
    const int32_t rhs_rows = 5;
    for (int32_t r = 0; r < lhs_rows; ++r)
    {
        fc_x[2 * r] = -4098.0f;
        fc_x[2 * r + 1] = 4097.0f;
    }
    for (int32_t c = 0; c < rhs_rows; ++c)
    {
        fc_w[2 * c] = 4096.0f;
        fc_w[2 * c + 1] = 4097.0f;
    }

    TEST_ASSERT_EQUAL(
        ARM_CMSIS_NN_SUCCESS,
        arm_nn_mat_mult_nt_t_f32(fc_x, fc_w, NULL, mm_y, lhs_rows, rhs_rows, 2, rhs_rows, -1.0e9f, 1.0e9f));
    for (int32_t i = 1; i < lhs_rows * rhs_rows; ++i)
    {
        TEST_ASSERT_TRUE(mm_y[i] == mm_y[0]);
    }
#endif
}
