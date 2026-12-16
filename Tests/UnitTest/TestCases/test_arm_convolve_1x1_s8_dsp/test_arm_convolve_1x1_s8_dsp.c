/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

/*
 * arm_convolve_1x1_s8_dsp(): its output against arm_convolve_1x1_s8_fast() (bit-exact, double rounding), its
 * argument checks, its gate and its scratch query. Builds without the implementation (no DSP extension or unaligned
 * access, MVE, RWPI or single rounding) check that it declines.
 */

#include <arm_nnfunctions.h>
#include <arm_nnsupportfunctions.h>
#include <stdlib.h>
#include <string.h>
#include <unity.h>

#include "../TestData/kernel1x1/test_data.h"
#include "../Utils/validate.h"

#if defined(ARM_MATH_DSP) && !defined(ARM_MATH_MVEI) && !defined(CMSIS_NN_USE_SINGLE_ROUNDING) &&                      \
    defined(__ARM_FEATURE_UNALIGNED) && !defined(__ARM_BIG_ENDIAN) && !defined(__APCS_RWPI) && !defined(__ARM_RWPI) && \
    !defined(__ARM_FEATURE_BTI_DEFAULT)
    #define CONV1X1_DSP_BUILT 1
#else
    #define CONV1X1_DSP_BUILT 0
#endif

#define MAX_X 2400
#define MAX_W 9700
#define MAX_OUT 340
#define MAX_COUT 80
#define MAX_SCRATCH 2900
#define FENCE 16
#define FILL 0x5A

static int8_t x[MAX_X];
static int8_t w[MAX_W];
static int8_t out[MAX_OUT + FENCE];
static int32_t bias[MAX_COUT], mult[MAX_COUT], shift[MAX_COUT];
static uint8_t scratch[MAX_SCRATCH + FENCE];
#if CONV1X1_DSP_BUILT
static int8_t out_ref[MAX_OUT];
static int16_t ref_scratch[2 * 1040];
#endif

static uint32_t rng_state;
static uint32_t rng(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
static int32_t rng_range(int32_t lo, int32_t hi) { return lo + (int32_t)(rng() % (uint32_t)(hi - lo + 1)); }

/* The kernel with its scratch at scratch + misalign (0 to 3 bytes; the kernel aligns it up within the size) */
static arm_cmsis_nn_status run_dsp_at(int32_t misalign,
                                      const cmsis_nn_conv_params *conv_params,
                                      const cmsis_nn_dims *input_dims,
                                      const cmsis_nn_dims *filter_dims,
                                      const int32_t *bias_data,
                                      const cmsis_nn_dims *output_dims)
{
    const cmsis_nn_per_channel_quant_params quant = {mult, shift};
    const cmsis_nn_dims bias_dims = {1, 1, 1, output_dims->c};
    const cmsis_nn_context ctx = {scratch + misalign, MAX_SCRATCH - misalign};
    return arm_convolve_1x1_s8_dsp(
        &ctx, conv_params, &quant, input_dims, x, filter_dims, w, &bias_dims, bias_data, output_dims, out);
}

static arm_cmsis_nn_status run_dsp(const cmsis_nn_conv_params *conv_params,
                                   const cmsis_nn_dims *input_dims,
                                   const cmsis_nn_dims *filter_dims,
                                   const int32_t *bias_data,
                                   const cmsis_nn_dims *output_dims)
{
    return run_dsp_at(0, conv_params, input_dims, filter_dims, bias_data, output_dims);
}

static void assert_untouched(int32_t from, int32_t to)
{
    for (int32_t i = from; i < to; i++)
    {
        TEST_ASSERT_EQUAL_HEX8(FILL, (uint8_t)out[i]);
    }
}

/* The kernel1x1 TFLite reference, with the buffer the query asks for */
void kernel1x1_arm_convolve_1x1_s8_dsp(void)
{
    cmsis_nn_conv_params conv_params = {0};
    const cmsis_nn_per_channel_quant_params quant = {(int32_t *)kernel1x1_output_mult,
                                                     (int32_t *)kernel1x1_output_shift};
    const cmsis_nn_dims input_dims = {KERNEL1X1_INPUT_BATCHES, KERNEL1X1_INPUT_H, KERNEL1X1_INPUT_W, KERNEL1X1_IN_CH};
    const cmsis_nn_dims filter_dims = {KERNEL1X1_OUT_CH, KERNEL1X1_FILTER_Y, KERNEL1X1_FILTER_X, KERNEL1X1_IN_CH};
    const cmsis_nn_dims output_dims = {
        KERNEL1X1_INPUT_BATCHES, KERNEL1X1_OUTPUT_H, KERNEL1X1_OUTPUT_W, KERNEL1X1_OUT_CH};
    const cmsis_nn_dims bias_dims = {1, 1, 1, KERNEL1X1_OUT_CH};
    int8_t output[KERNEL1X1_DST_SIZE];
    conv_params.padding.h = KERNEL1X1_PAD_Y;
    conv_params.padding.w = KERNEL1X1_PAD_X;
    conv_params.stride.h = KERNEL1X1_STRIDE_Y;
    conv_params.stride.w = KERNEL1X1_STRIDE_X;
    conv_params.dilation.h = KERNEL1X1_DILATION_Y;
    conv_params.dilation.w = KERNEL1X1_DILATION_X;
    conv_params.input_offset = KERNEL1X1_INPUT_OFFSET;
    conv_params.output_offset = KERNEL1X1_OUTPUT_OFFSET;
    conv_params.activation.min = KERNEL1X1_OUT_ACTIVATION_MIN;
    conv_params.activation.max = KERNEL1X1_OUT_ACTIVATION_MAX;

    const int32_t size = arm_convolve_1x1_s8_dsp_get_buffer_size(&input_dims);
    TEST_ASSERT_EQUAL(16 * ((KERNEL1X1_IN_CH + 3) / 4) + 24 * 32 + 4, size);
    const cmsis_nn_context ctx = {malloc(size), size};
    TEST_ASSERT_NOT_NULL(ctx.buf);
    memset(output, FILL, sizeof(output));
    arm_cmsis_nn_status status = arm_convolve_1x1_s8_dsp(&ctx,
                                                         &conv_params,
                                                         &quant,
                                                         &input_dims,
                                                         kernel1x1_input,
                                                         &filter_dims,
                                                         kernel1x1_weights,
                                                         &bias_dims,
                                                         kernel1x1_biases,
                                                         &output_dims,
                                                         output);
    free(ctx.buf);
#if CONV1X1_DSP_BUILT
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, status);
    TEST_ASSERT_TRUE(validate(output, kernel1x1_output_ref, KERNEL1X1_DST_SIZE));
#else
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_NO_IMPL_ERROR, status);
#endif
}

/*
 * Layers against arm_convolve_1x1_s8_fast(): input depths around the groups of four (every remainder) and past one
 * tile of channel pairs, several tiles with an odd last one (also at the 32-pair cap), odd and even pixel and channel
 * counts, scratch at every byte alignment, dead channels, saturated biases, no bias, a clamp, an inverted clamp,
 * the widest input offsets, and channels whose multiplier or shift is outside the normalized form (run in C).
 */
void differential_arm_convolve_1x1_s8_dsp(void)
{
    static const int32_t shapes[][3] = {/* C_IN, C_OUT, pixels */
                                        {4, 1, 1},
                                        {5, 2, 3},
                                        {6, 5, 3},
                                        {7, 3, 2},
                                        {8, 8, 9},
                                        {13, 5, 7},
                                        {16, 64, 4},
                                        {18, 4, 4},
                                        {19, 7, 5},
                                        {64, 33, 3},
                                        {64, 64, 5},
                                        {128, 67, 3},
                                        {260, 30, 3},
                                        {260, 37, 9},
                                        {515, 9, 3}};
    rng_state = 0x9E3779B9u;
    for (uint32_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++)
    {
        for (int32_t variant = 0; variant < 6; variant++)
        {
            const int32_t cin = shapes[s][0], cout = shapes[s][1], pixels = shapes[s][2];
            cmsis_nn_conv_params conv_params = {0};
            conv_params.stride.w = conv_params.stride.h = 1;
            conv_params.dilation.w = conv_params.dilation.h = 1;
            conv_params.input_offset = variant == 4 ? (s & 1 ? 32640 : -32640) : rng_range(-127, 128);
            conv_params.output_offset = rng_range(-128, 127);
            conv_params.activation.min = variant == 2 ? -50 : (variant == 3 ? 20 : -128);
            conv_params.activation.max = variant == 2 ? 60 : (variant == 3 ? -20 : 127);
            for (int32_t i = 0; i < pixels * cin; i++)
            {
                x[i] = (int8_t)rng();
            }
            for (int32_t i = 0; i < cout * cin; i++)
            {
                w[i] = (int8_t)rng();
            }
            for (int32_t c = 0; c < cout; c++)
            {
                const uint32_t q = rng() % 12;
                mult[c] = (int32_t)(0x40000000u | (rng() >> 2));
                shift[c] = rng_range(-14, -1);
                bias[c] = rng_range(-300000, 300000);
                if (q == 0)
                {
                    mult[c] = 0; /* dead, with a saturated bias that must be ignored */
                    bias[c] = (rng() & 1) ? INT32_MAX : INT32_MIN;
                }
                else if (q == 1)
                {
                    mult[c] = INT32_MAX;
                    shift[c] = -31;
                    bias[c] = INT32_MAX - rng_range(0, 1000);
                }
                else if (q == 2)
                {
                    mult[c] = 1 << 30;
                    shift[c] = -1;
                    bias[c] = INT32_MIN + rng_range(0, 1000);
                }
                else if (variant == 5 || q == 3)
                {
                    /* outside the normalized form, with a bias small enough that a left shift cannot overflow */
                    const uint32_t u = rng() % 4;
                    bias[c] = rng_range(-3000, 3000);
                    mult[c] = u == 0
                        ? (int32_t)((rng() % 0x40000000u) | 1u)
                        : (u == 1 ? -(int32_t)(0x40000000u | (rng() >> 2))
                                  : (u == 2 ? (int32_t)(0x40000000u | (rng() >> 2)) : (int32_t)((rng() >> 12) | 1u)));
                    shift[c] = u == 2 ? 0 : (u == 3 ? rng_range(1, 3) : rng_range(-20, -1));
                    if (rng() % 5 == 0)
                    {
                        mult[c] = 0; /* dead with a positive shift: the C path, as the reference computes it */
                        shift[c] = rng_range(1, 3);
                    }
                }
            }
            const int32_t *bias_data = variant == 1 ? NULL : bias;
            const cmsis_nn_dims input_dims = {1, 1, pixels, cin};
            const cmsis_nn_dims filter_dims = {cout, 1, 1, cin};
            const cmsis_nn_dims output_dims = {1, 1, pixels, cout};
            const int32_t size = arm_convolve_1x1_s8_dsp_get_buffer_size(&input_dims);
            TEST_ASSERT_TRUE(size > 0 && size <= MAX_SCRATCH);
            memset(out, FILL, sizeof(out));
            memset(scratch, FILL, sizeof(scratch));
            const int32_t misalign = (int32_t)((s + variant) & 3);
            TEST_ASSERT_TRUE(size + misalign <= MAX_SCRATCH);
            const arm_cmsis_nn_status status =
                run_dsp_at(misalign, &conv_params, &input_dims, &filter_dims, bias_data, &output_dims);
#if CONV1X1_DSP_BUILT
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, status);
            const cmsis_nn_per_channel_quant_params quant = {mult, shift};
            const cmsis_nn_dims bias_dims = {1, 1, 1, cout};
            const cmsis_nn_context ref_ctx = {ref_scratch, (int32_t)sizeof(ref_scratch)};
            const cmsis_nn_context no_sums = {NULL, 0};
            TEST_ASSERT_TRUE(arm_convolve_1x1_s8_fast_get_buffer_size(&input_dims) <= (int32_t)sizeof(ref_scratch));
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS,
                              arm_convolve_1x1_s8_fast(&ref_ctx,
                                                       &no_sums,
                                                       &conv_params,
                                                       &quant,
                                                       &input_dims,
                                                       x,
                                                       &filter_dims,
                                                       w,
                                                       &bias_dims,
                                                       bias_data,
                                                       &output_dims,
                                                       out_ref));
            TEST_ASSERT_EQUAL_INT8_ARRAY(out_ref, out, pixels * cout);
            assert_untouched(pixels * cout, pixels * cout + FENCE);
            for (int32_t i = 0; i < misalign; i++)
            {
                TEST_ASSERT_EQUAL_HEX8(FILL, scratch[i]);
            }
            for (int32_t i = misalign + size; i < MAX_SCRATCH + FENCE; i++)
            {
                TEST_ASSERT_EQUAL_HEX8(FILL, scratch[i]);
            }
#else
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_NO_IMPL_ERROR, status);
            assert_untouched(0, MAX_OUT + FENCE);
#endif
        }
    }
}

/* Argument errors, the gate and empty outputs; nothing is written in any of them */
void arguments_arm_convolve_1x1_s8_dsp(void)
{
    cmsis_nn_conv_params conv_params = {0};
    conv_params.stride.w = conv_params.stride.h = 1;
    conv_params.dilation.w = conv_params.dilation.h = 1;
    conv_params.activation.min = -128;
    conv_params.activation.max = 127;
    const cmsis_nn_dims input_dims = {1, 1, 3, 8};
    const cmsis_nn_dims filter_dims = {2, 1, 1, 8};
    const cmsis_nn_dims output_dims = {1, 1, 3, 2};
    for (int32_t c = 0; c < 2; c++)
    {
        mult[c] = 1 << 30;
        shift[c] = -1;
    }
    memset(x, 1, 3 * 8);
    memset(w, 1, 2 * 8);
    memset(out, FILL, sizeof(out));

    /* A NULL buffer */
    {
        const cmsis_nn_per_channel_quant_params quant = {mult, shift};
        const cmsis_nn_dims bias_dims = {1, 1, 1, 2};
        const cmsis_nn_context no_buf = {NULL, 0};
        TEST_ASSERT_EQUAL(
            ARM_CMSIS_NN_ARG_ERROR,
            arm_convolve_1x1_s8_dsp(
                &no_buf, &conv_params, &quant, &input_dims, x, &filter_dims, w, &bias_dims, NULL, &output_dims, out));
    }

    /* Values the kernel keeps in a narrower type */
    const int32_t offsets[] = {32641, -32641};
    for (int32_t i = 0; i < 2; i++)
    {
        cmsis_nn_conv_params p = conv_params;
        p.input_offset = offsets[i];
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, run_dsp(&p, &input_dims, &filter_dims, NULL, &output_dims));
    }
    {
        cmsis_nn_conv_params p = conv_params;
        p.activation.min = -129;
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, run_dsp(&p, &input_dims, &filter_dims, NULL, &output_dims));
        p = conv_params;
        p.activation.max = 128;
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, run_dsp(&p, &input_dims, &filter_dims, NULL, &output_dims));
        p = conv_params;
        p.activation.min = 128;
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, run_dsp(&p, &input_dims, &filter_dims, NULL, &output_dims));
        p = conv_params;
        p.activation.max = -129;
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, run_dsp(&p, &input_dims, &filter_dims, NULL, &output_dims));
    }

    /* The extents arm_convolve_1x1_s8_fast() rejects */
    const cmsis_nn_dims bad_in[] = {{-1, 1, 3, 8}, {1, -1, 3, 8}, {1, 1, -3, 8}, {1, 1, 3, 0}, {1, 1, 3, 8}};
    const cmsis_nn_dims bad_out[] = {{1, -1, 3, 2}, {1, -1, 3, 2}, {1, 1, -3, 2}, {1, 1, 3, 2}, {1, 1, 2, 2}};
    for (uint32_t i = 0; i < sizeof(bad_in) / sizeof(bad_in[0]); i++)
    {
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, run_dsp(&conv_params, &bad_in[i], &filter_dims, NULL, &bad_out[i]));
    }
    {
        const cmsis_nn_dims negative_cout = {1, 1, 3, -1};
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                          run_dsp(&conv_params, &input_dims, &filter_dims, NULL, &negative_cout));
    }
    /* A pixel count past INT32_MAX, from H * W and from N * H * W: an argument error in every build, inside the gate
       or not (nothing is read) */
    {
        const cmsis_nn_dims big_hw[] = {{1, 46341, 46341, 8}, {2, 32768, 32768, 8}};
        const cmsis_nn_dims big_hw_out[] = {{1, 46341, 46341, 2}, {2, 32768, 32768, 2}};
        cmsis_nn_conv_params p = conv_params;
        p.stride.w = 2;
        for (uint32_t i = 0; i < 2; i++)
        {
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR,
                              run_dsp(&conv_params, &big_hw[i], &filter_dims, NULL, &big_hw_out[i]));
            TEST_ASSERT_EQUAL(ARM_CMSIS_NN_ARG_ERROR, run_dsp(&p, &big_hw[i], &filter_dims, NULL, &big_hw_out[i]));
        }
    }

    /* Outside the gate: C_IN below 4, a stride of 2, padding */
    {
        const cmsis_nn_dims in3 = {1, 1, 3, 3}, f3 = {2, 1, 1, 3};
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_NO_IMPL_ERROR, run_dsp(&conv_params, &in3, &f3, NULL, &output_dims));
        TEST_ASSERT_FALSE(arm_nn_is_convolve_s8_1x1_dsp(&conv_params, &in3, &f3));
        /* a stride of 2 (with extents the argument checks accept, so the gate decides) */
        cmsis_nn_conv_params p = conv_params;
        p.stride.w = 2;
        TEST_ASSERT_EQUAL(ARM_CMSIS_NN_NO_IMPL_ERROR, run_dsp(&p, &input_dims, &filter_dims, NULL, &output_dims));
        TEST_ASSERT_FALSE(arm_nn_is_convolve_s8_1x1_dsp(&p, &input_dims, &filter_dims));
        p = conv_params;
        p.padding.w = 1;
        TEST_ASSERT_FALSE(arm_nn_is_convolve_s8_1x1_dsp(&p, &input_dims, &filter_dims));
        TEST_ASSERT_TRUE(arm_nn_is_convolve_s8_1x1_dsp(&conv_params, &input_dims, &filter_dims));
    }

    /* Empty outputs */
    {
        const cmsis_nn_dims empty_in = {1, 1, 0, 8}, empty_out = {1, 1, 0, 2}, no_cout = {1, 1, 3, 0};
        const arm_cmsis_nn_status expected = CONV1X1_DSP_BUILT ? ARM_CMSIS_NN_SUCCESS : ARM_CMSIS_NN_NO_IMPL_ERROR;
        TEST_ASSERT_EQUAL(expected, run_dsp(&conv_params, &empty_in, &filter_dims, NULL, &empty_out));
        TEST_ASSERT_EQUAL(expected, run_dsp(&conv_params, &input_dims, &filter_dims, NULL, &no_cout));
    }
    assert_untouched(0, MAX_OUT + FENCE);
}

/* The scratch query: its formula and -1 */
void buffer_size_arm_convolve_1x1_s8_dsp(void)
{
    cmsis_nn_dims input_dims = {1, 2, 3, 4};

    const int32_t depths[] = {0, 1, 4, 5, 8, 19, 1024};
    for (uint32_t i = 0; i < sizeof(depths) / sizeof(depths[0]); i++)
    {
        input_dims.c = depths[i];
        TEST_ASSERT_EQUAL(16 * ((depths[i] + 3) / 4) + 772, arm_convolve_1x1_s8_dsp_get_buffer_size(&input_dims));
    }

    input_dims.c = -1;
    TEST_ASSERT_EQUAL(-1, arm_convolve_1x1_s8_dsp_get_buffer_size(&input_dims));
    input_dims.c = INT32_MAX - 2;
    TEST_ASSERT_EQUAL(-1, arm_convolve_1x1_s8_dsp_get_buffer_size(&input_dims));
    input_dims.c = 536870716; /* the largest depth whose size fits */
    TEST_ASSERT_EQUAL(16 * 134217679 + 772, arm_convolve_1x1_s8_dsp_get_buffer_size(&input_dims));
    input_dims.c = 536870717;
    TEST_ASSERT_EQUAL(-1, arm_convolve_1x1_s8_dsp_get_buffer_size(&input_dims));
}
