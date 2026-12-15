/*
 * SPDX-FileCopyrightText: Copyright 2010-2023 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

#include <arm_nnfunctions.h>
#include <arm_nnsupportfunctions.h>
#include <stdlib.h>
#include <unity.h>

#include "../TestData/depthwise_kernel_3x3/test_data.h"
#include "../TestData/depthwise_kernel_3x3_null_bias/test_data.h"
#include "../TestData/stride2pad1/test_data.h"
#include "../Utils/utils.h"
#include "../Utils/validate.h"

void depthwise_kernel_3x3_arm_depthwise_conv_3x3_s8(void)
{
    const arm_cmsis_nn_status expected = ARM_CMSIS_NN_SUCCESS;
    int8_t output[DEPTHWISE_KERNEL_3X3_DST_SIZE] = {0};

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t output_ref_size = DEPTHWISE_KERNEL_3X3_DST_SIZE;
    const int32_t *bias_data = depthwise_kernel_3x3_biases;
    const int8_t *kernel_data = depthwise_kernel_3x3_weights;
    const int8_t *input_data = depthwise_kernel_3x3_input;

    input_dims.n = DEPTHWISE_KERNEL_3X3_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_KERNEL_3X3_INPUT_W;
    input_dims.h = DEPTHWISE_KERNEL_3X3_INPUT_H;
    input_dims.c = DEPTHWISE_KERNEL_3X3_IN_CH;
    filter_dims.n = 1;
    filter_dims.w = DEPTHWISE_KERNEL_3X3_FILTER_X;
    filter_dims.h = DEPTHWISE_KERNEL_3X3_FILTER_Y;
    filter_dims.c = DEPTHWISE_KERNEL_3X3_OUT_CH;
    output_dims.w = DEPTHWISE_KERNEL_3X3_OUTPUT_W;
    output_dims.h = DEPTHWISE_KERNEL_3X3_OUTPUT_H;
    output_dims.c = DEPTHWISE_KERNEL_3X3_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_KERNEL_3X3_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_KERNEL_3X3_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_KERNEL_3X3_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_KERNEL_3X3_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_KERNEL_3X3_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_KERNEL_3X3_DILATION_Y;

    dw_conv_params.ch_mult = DEPTHWISE_KERNEL_3X3_CH_MULT;

    dw_conv_params.input_offset = DEPTHWISE_KERNEL_3X3_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_KERNEL_3X3_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_KERNEL_3X3_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_KERNEL_3X3_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_kernel_3x3_output_mult;
    quant_params.shift = (int32_t *)depthwise_kernel_3x3_output_shift;

    ctx.buf = NULL;
    ctx.size = 0;

    arm_cmsis_nn_status result = arm_depthwise_conv_3x3_s8(&ctx,
                                                           &dw_conv_params,
                                                           &quant_params,
                                                           &input_dims,
                                                           input_data,
                                                           &filter_dims,
                                                           kernel_data,
                                                           &bias_dims,
                                                           bias_data,
                                                           &output_dims,
                                                           output);

    if (ctx.buf)
    {
        // The caller is responsible to clear the scratch buffers for security reasons if applicable.
        memset(ctx.buf, 0, ctx.size);
        free(ctx.buf);
    }
    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate(output, depthwise_kernel_3x3_output_ref, output_ref_size));
    memset(output, 0, sizeof(output));

    const int32_t buf_size =
        arm_depthwise_conv_wrapper_s8_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);

#if defined(ARM_MATH_MVEI)
    TEST_ASSERT_TRUE(buf_size > 0);
#else
    TEST_ASSERT_EQUAL(buf_size, 0);
#endif

    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    cmsis_nn_context weights_sum_ctx;
    int32_t weights_sum_buf_size = arm_convolve_s8_get_weights_sum_size(&output_dims);
    weights_sum_ctx.buf = malloc(weights_sum_buf_size);
    weights_sum_ctx.size = weights_sum_buf_size;
    uint32_t lhs_offset = dw_conv_params.input_offset;
    arm_depthwise_convolve_weight_sum((int32_t*)weights_sum_ctx.buf,
                            ctx.buf,
                            kernel_data,
                            &dw_conv_params,
                            &input_dims,
                            &filter_dims,
                            &output_dims,
                            lhs_offset,
                            bias_data);
    result = arm_depthwise_conv_wrapper_s8(&ctx,
                                           &weights_sum_ctx,
                                           &dw_conv_params,
                                           &quant_params,
                                           &input_dims,
                                           input_data,
                                           &filter_dims,
                                           kernel_data,
                                           &bias_dims,
                                           bias_data,
                                           &output_dims,
                                           output);
    if (weights_sum_ctx.buf)
    {
        memset(weights_sum_ctx.buf, 0, weights_sum_ctx.size);
        free(weights_sum_ctx.buf);
    }

    if (ctx.buf)
    {
        memset(ctx.buf, 0, buf_size);
        free(ctx.buf);
    }
    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate(output, depthwise_kernel_3x3_output_ref, output_ref_size));
}

// Negative check to see non 3x3 dimensions return an error
void depthwise_kernel_3x3_arm_depthwise_conv_3x3_1_s8(void)
{
    const arm_cmsis_nn_status expected = ARM_CMSIS_NN_ARG_ERROR;
    int8_t output[DEPTHWISE_KERNEL_3X3_DST_SIZE] = {0};

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t *bias_data = depthwise_kernel_3x3_biases;
    const int8_t *kernel_data = depthwise_kernel_3x3_weights;
    const int8_t *input_data = depthwise_kernel_3x3_input;

    input_dims.n = DEPTHWISE_KERNEL_3X3_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_KERNEL_3X3_INPUT_W;
    input_dims.h = DEPTHWISE_KERNEL_3X3_INPUT_H;
    input_dims.c = DEPTHWISE_KERNEL_3X3_IN_CH;
    filter_dims.n = 1;
    filter_dims.w = DEPTHWISE_KERNEL_3X3_FILTER_X + 1;
    filter_dims.h = DEPTHWISE_KERNEL_3X3_FILTER_Y;
    filter_dims.c = DEPTHWISE_KERNEL_3X3_OUT_CH;
    output_dims.w = DEPTHWISE_KERNEL_3X3_OUTPUT_W;
    output_dims.h = DEPTHWISE_KERNEL_3X3_OUTPUT_H;
    output_dims.c = DEPTHWISE_KERNEL_3X3_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_KERNEL_3X3_PAD_X + 2;
    dw_conv_params.padding.h = DEPTHWISE_KERNEL_3X3_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_KERNEL_3X3_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_KERNEL_3X3_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_KERNEL_3X3_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_KERNEL_3X3_DILATION_Y;

    dw_conv_params.ch_mult = DEPTHWISE_KERNEL_3X3_CH_MULT;

    dw_conv_params.input_offset = DEPTHWISE_KERNEL_3X3_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_KERNEL_3X3_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_KERNEL_3X3_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_KERNEL_3X3_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_kernel_3x3_output_mult;
    quant_params.shift = (int32_t *)depthwise_kernel_3x3_output_shift;

    ctx.buf = NULL;
    ctx.size = 0;

    arm_cmsis_nn_status result = arm_depthwise_conv_3x3_s8(&ctx,
                                                           &dw_conv_params,
                                                           &quant_params,
                                                           &input_dims,
                                                           input_data,
                                                           &filter_dims,
                                                           kernel_data,
                                                           &bias_dims,
                                                           bias_data,
                                                           &output_dims,
                                                           output);

    if (ctx.buf)
    {
        memset(ctx.buf, 0, ctx.size);
        free(ctx.buf);
    }
    TEST_ASSERT_EQUAL(expected, result);

    // The wrapper must not select the 3x3 kernel either; padding 2 keeps it off that route. The
    // filter width goes back to 3 so the wrapper reads only the 3x3 weight data it is given.
    filter_dims.w = DEPTHWISE_KERNEL_3X3_FILTER_X;

    const arm_cmsis_nn_status expected_wrapper = ARM_CMSIS_NN_SUCCESS;
    const int32_t buf_size =
        arm_depthwise_conv_wrapper_s8_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);

    // Not 3x3 variant since negative test.
#if defined(ARM_MATH_DSP)
    TEST_ASSERT_TRUE(buf_size > 0);
#else
    TEST_ASSERT_EQUAL(buf_size, 0);
#endif

    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    cmsis_nn_context weights_sum_ctx;
    int32_t weights_sum_buf_size = arm_convolve_s8_get_weights_sum_size(&output_dims);
    weights_sum_ctx.buf = malloc(weights_sum_buf_size);
    weights_sum_ctx.size = weights_sum_buf_size;
    uint32_t lhs_offset = dw_conv_params.input_offset;
    arm_depthwise_convolve_weight_sum((int32_t*)weights_sum_ctx.buf,
                            ctx.buf,
                            kernel_data,
                            &dw_conv_params,
                            &input_dims,
                            &filter_dims,
                            &output_dims,
                            lhs_offset,
                            bias_data);
    result = arm_depthwise_conv_wrapper_s8(&ctx,
                                           &weights_sum_ctx,
                                           &dw_conv_params,
                                           &quant_params,
                                           &input_dims,
                                           input_data,
                                           &filter_dims,
                                           kernel_data,
                                           &bias_dims,
                                           bias_data,
                                           &output_dims,
                                           output);

    if (weights_sum_ctx.buf)
    {
        memset(weights_sum_ctx.buf, 0, weights_sum_ctx.size);
        free(weights_sum_ctx.buf);
    }
    if (ctx.buf)
    {
        memset(ctx.buf, 0, buf_size);
        free(ctx.buf);
    }
    TEST_ASSERT_EQUAL(expected_wrapper, result);
}

void depthwise_kernel_3x3_null_bias_arm_depthwise_conv_3x3_null_bias_s8(void)
{
    const arm_cmsis_nn_status expected = ARM_CMSIS_NN_SUCCESS;
    int8_t output[DEPTHWISE_KERNEL_3X3_NULL_BIAS_DST_SIZE] = {0};

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t output_ref_size = DEPTHWISE_KERNEL_3X3_NULL_BIAS_DST_SIZE;
    const int32_t *bias_data = depthwise_kernel_3x3_null_bias_biases;
    // get_bias_address(depthwise_kernel_3x3_null_bias_biases, DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_CH);
    const int8_t *kernel_data = depthwise_kernel_3x3_null_bias_weights;
    const int8_t *input_data = depthwise_kernel_3x3_null_bias_input;

    input_dims.n = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_W;
    input_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_H;
    input_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_IN_CH;
    filter_dims.n = 1;
    filter_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_FILTER_X;
    filter_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_FILTER_Y;
    filter_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_CH;
    output_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_W;
    output_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_H;
    output_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_CH;

    dw_conv_params.padding.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_PAD_X;
    dw_conv_params.padding.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_PAD_Y;
    dw_conv_params.stride.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_STRIDE_X;
    dw_conv_params.stride.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_STRIDE_Y;
    dw_conv_params.dilation.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_DILATION_X;
    dw_conv_params.dilation.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_DILATION_Y;

    dw_conv_params.ch_mult = DEPTHWISE_KERNEL_3X3_NULL_BIAS_CH_MULT;

    dw_conv_params.input_offset = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_OFFSET;
    dw_conv_params.output_offset = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_OFFSET;
    dw_conv_params.activation.min = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)depthwise_kernel_3x3_null_bias_output_mult;
    quant_params.shift = (int32_t *)depthwise_kernel_3x3_null_bias_output_shift;

    ctx.buf = NULL;
    ctx.size = 0;

    arm_cmsis_nn_status result = arm_depthwise_conv_3x3_s8(&ctx,
                                                           &dw_conv_params,
                                                           &quant_params,
                                                           &input_dims,
                                                           input_data,
                                                           &filter_dims,
                                                           kernel_data,
                                                           &bias_dims,
                                                           bias_data,
                                                           &output_dims,
                                                           output);

    if (ctx.buf)
    {
        memset(ctx.buf, 0, ctx.size);
        free(ctx.buf);
    }
    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate(output, depthwise_kernel_3x3_null_bias_output_ref, output_ref_size));
    memset(output, 0, sizeof(output));

    const arm_cmsis_nn_status expected_wrapper = ARM_CMSIS_NN_SUCCESS;
    const int32_t buf_size =
        arm_depthwise_conv_wrapper_s8_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);

#if defined(ARM_MATH_MVEI)
    TEST_ASSERT_TRUE(buf_size > 0);
#else
    TEST_ASSERT_EQUAL(buf_size, 0);
#endif

    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    cmsis_nn_context weights_sum_ctx;
    int32_t weights_sum_buf_size = arm_convolve_s8_get_weights_sum_size(&output_dims);
    weights_sum_ctx.buf = malloc(weights_sum_buf_size);
    weights_sum_ctx.size = weights_sum_buf_size;
    uint32_t lhs_offset = dw_conv_params.input_offset;
    arm_depthwise_convolve_weight_sum((int32_t*)weights_sum_ctx.buf,
                            ctx.buf,
                            kernel_data,
                            &dw_conv_params,
                            &input_dims,
                            &filter_dims,
                            &output_dims,
                            lhs_offset,
                            bias_data);
    result = arm_depthwise_conv_wrapper_s8(&ctx,
                                           &weights_sum_ctx,
                                           &dw_conv_params,
                                           &quant_params,
                                           &input_dims,
                                           input_data,
                                           &filter_dims,
                                           kernel_data,
                                           &bias_dims,
                                           bias_data,
                                           &output_dims,
                                           output);


    if (weights_sum_ctx.buf)
    {
        memset(weights_sum_ctx.buf, 0, weights_sum_ctx.size);
        free(weights_sum_ctx.buf);
    }
    if (ctx.buf)
    {
        memset(ctx.buf, 0, buf_size);
        free(ctx.buf);
    }
    TEST_ASSERT_EQUAL(expected_wrapper, result);
    TEST_ASSERT_TRUE(validate(output, depthwise_kernel_3x3_null_bias_output_ref, output_ref_size));
}

void stride2pad1_arm_depthwise_conv_3x3_s8(void)
{
    const arm_cmsis_nn_status expected = ARM_CMSIS_NN_SUCCESS;
    int8_t output[STRIDE2PAD1_DST_SIZE] = {0};

    cmsis_nn_context ctx;
    cmsis_nn_dw_conv_params dw_conv_params;
    cmsis_nn_per_channel_quant_params quant_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims bias_dims = {};
    cmsis_nn_dims output_dims;

    const int32_t output_ref_size = STRIDE2PAD1_DST_SIZE;
    const int32_t *bias_data = get_bias_address(stride2pad1_biases, STRIDE2PAD1_OUT_CH);
    const int8_t *kernel_data = stride2pad1_weights;
    const int8_t *input_data = stride2pad1_input;

    input_dims.n = STRIDE2PAD1_INPUT_BATCHES;
    input_dims.w = STRIDE2PAD1_INPUT_W;
    input_dims.h = STRIDE2PAD1_INPUT_H;
    input_dims.c = STRIDE2PAD1_IN_CH;
    filter_dims.n = 1;
    filter_dims.w = STRIDE2PAD1_FILTER_X;
    filter_dims.h = STRIDE2PAD1_FILTER_Y;
    filter_dims.c = STRIDE2PAD1_OUT_CH;
    output_dims.w = STRIDE2PAD1_OUTPUT_W;
    output_dims.h = STRIDE2PAD1_OUTPUT_H;
    output_dims.c = STRIDE2PAD1_OUT_CH;

    dw_conv_params.padding.w = STRIDE2PAD1_PAD_X;
    dw_conv_params.padding.h = STRIDE2PAD1_PAD_Y;
    dw_conv_params.stride.w = STRIDE2PAD1_STRIDE_X;
    dw_conv_params.stride.h = STRIDE2PAD1_STRIDE_Y;
    dw_conv_params.dilation.w = STRIDE2PAD1_DILATION_X;
    dw_conv_params.dilation.h = STRIDE2PAD1_DILATION_Y;

    dw_conv_params.ch_mult = 1;

    dw_conv_params.input_offset = STRIDE2PAD1_INPUT_OFFSET;
    dw_conv_params.output_offset = STRIDE2PAD1_OUTPUT_OFFSET;
    dw_conv_params.activation.min = STRIDE2PAD1_OUT_ACTIVATION_MIN;
    dw_conv_params.activation.max = STRIDE2PAD1_OUT_ACTIVATION_MAX;
    quant_params.multiplier = (int32_t *)stride2pad1_output_mult;
    quant_params.shift = (int32_t *)stride2pad1_output_shift;

    ctx.buf = NULL;
    ctx.size = 0;

    arm_cmsis_nn_status result = arm_depthwise_conv_3x3_s8(&ctx,
                                                           &dw_conv_params,
                                                           &quant_params,
                                                           &input_dims,
                                                           input_data,
                                                           &filter_dims,
                                                           kernel_data,
                                                           &bias_dims,
                                                           bias_data,
                                                           &output_dims,
                                                           output);

    if (ctx.buf)
    {
        memset(ctx.buf, 0, ctx.size);
        free(ctx.buf);
    }
    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate(output, stride2pad1_output_ref, output_ref_size));

    memset(output, 0, sizeof(output));

    int32_t buf_size =
        arm_depthwise_conv_wrapper_s8_get_buffer_size(&dw_conv_params, &input_dims, &filter_dims, &output_dims);

#if defined(ARM_MATH_MVEI)
    TEST_ASSERT_TRUE(buf_size > 0);
#else
    TEST_ASSERT_EQUAL(buf_size, 0);
#endif
    buf_size +=1000;
    ctx.buf = malloc(buf_size);
    ctx.size = buf_size;

    cmsis_nn_context weights_sum_ctx;
    int32_t weights_sum_buf_size = arm_convolve_s8_get_weights_sum_size(&output_dims);
    weights_sum_ctx.buf = malloc(weights_sum_buf_size);
    weights_sum_ctx.size = weights_sum_buf_size;
    uint32_t lhs_offset = dw_conv_params.input_offset;
    arm_depthwise_convolve_weight_sum((int32_t*)weights_sum_ctx.buf,
                            ctx.buf,
                            kernel_data,
                            &dw_conv_params,
                            &input_dims,
                            &filter_dims,
                            &output_dims,
                            lhs_offset,
                            bias_data);
    result = arm_depthwise_conv_wrapper_s8(&ctx,
                                           &weights_sum_ctx,
                                           &dw_conv_params,
                                           &quant_params,
                                           &input_dims,
                                           input_data,
                                           &filter_dims,
                                           kernel_data,
                                           &bias_dims,
                                           bias_data,
                                           &output_dims,
                                           output);

    if (weights_sum_ctx.buf)
    {
        memset(weights_sum_ctx.buf, 0, weights_sum_ctx.size);
        free(weights_sum_ctx.buf);
    }

    if (ctx.buf)
    {
        memset(ctx.buf, 0, buf_size);
        free(ctx.buf);
    }
    TEST_ASSERT_EQUAL(expected, result);
    TEST_ASSERT_TRUE(validate(output, stride2pad1_output_ref, output_ref_size));
}

void buffer_size_mve_arm_depthwise_conv_3x3_s8(void)
{
#if defined(ARM_MATH_MVEI)
    cmsis_nn_dw_conv_params conv_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    input_dims.n = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_W;
    input_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_H;
    input_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_IN_CH;
    filter_dims.n = 1;
    filter_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_FILTER_X;
    filter_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_FILTER_Y;
    filter_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_CH;
    output_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_W;
    output_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_H;
    output_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_CH;

    conv_params.padding.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_PAD_X;
    conv_params.padding.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_PAD_Y;
    conv_params.stride.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_STRIDE_X;
    conv_params.stride.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_STRIDE_Y;
    conv_params.dilation.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_DILATION_X;
    conv_params.dilation.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_DILATION_Y;
    conv_params.ch_mult = DEPTHWISE_KERNEL_3X3_NULL_BIAS_CH_MULT;
    conv_params.input_offset = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_OFFSET;
    conv_params.output_offset = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_OFFSET;
    conv_params.activation.min = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_ACTIVATION_MIN;
    conv_params.activation.max = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_ACTIVATION_MAX;

    const int32_t wrapper_buf_size =
        arm_depthwise_conv_wrapper_s8_get_buffer_size(&conv_params, &input_dims, &filter_dims, &output_dims);
    const int32_t mve_wrapper_buf_size =
        arm_depthwise_conv_wrapper_s8_get_buffer_size_mve(&conv_params, &input_dims, &filter_dims, &output_dims);

    TEST_ASSERT_EQUAL(wrapper_buf_size, mve_wrapper_buf_size);
#endif
}

void buffer_size_dsp_arm_depthwise_conv_3x3_s8(void)
{
#if defined(ARM_MATH_DSP) && !defined(ARM_MATH_MVEI)
    cmsis_nn_dw_conv_params conv_params;
    cmsis_nn_dims input_dims;
    cmsis_nn_dims filter_dims;
    cmsis_nn_dims output_dims;

    input_dims.n = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_BATCHES;
    input_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_W;
    input_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_H;
    input_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_IN_CH;
    filter_dims.n = 1;
    filter_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_FILTER_X;
    filter_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_FILTER_Y;
    filter_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_CH;
    output_dims.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_W;
    output_dims.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_H;
    output_dims.c = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_CH;

    conv_params.padding.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_PAD_X;
    conv_params.padding.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_PAD_Y;
    conv_params.stride.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_STRIDE_X;
    conv_params.stride.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_STRIDE_Y;
    conv_params.dilation.w = DEPTHWISE_KERNEL_3X3_NULL_BIAS_DILATION_X;
    conv_params.dilation.h = DEPTHWISE_KERNEL_3X3_NULL_BIAS_DILATION_Y;

    conv_params.ch_mult = DEPTHWISE_KERNEL_3X3_NULL_BIAS_CH_MULT;

    conv_params.input_offset = DEPTHWISE_KERNEL_3X3_NULL_BIAS_INPUT_OFFSET;
    conv_params.output_offset = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUTPUT_OFFSET;
    conv_params.activation.min = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_ACTIVATION_MIN;
    conv_params.activation.max = DEPTHWISE_KERNEL_3X3_NULL_BIAS_OUT_ACTIVATION_MAX;

    const int32_t wrapper_buf_size =
        arm_depthwise_conv_wrapper_s8_get_buffer_size(&conv_params, &input_dims, &filter_dims, &output_dims);
    const int32_t dsp_wrapper_buf_size =
        arm_depthwise_conv_wrapper_s8_get_buffer_size_dsp(&conv_params, &input_dims, &filter_dims, &output_dims);

    TEST_ASSERT_EQUAL(wrapper_buf_size, dsp_wrapper_buf_size);
#endif
}

/* Output geometry: the kernel against a reference that counts a tap outside the input as padding, as TFLite does. Both
   requantize with arm_nn_requantize(), so only the taps each output reads can differ. */
#define DW3X3_GEOM_MAX_IN (12 * 12 * 8)
#define DW3X3_GEOM_MAX_OUT (14 * 14 * 8)

static void dw3x3_geom_reference(const cmsis_nn_dw_conv_params *p,
                                 const cmsis_nn_per_channel_quant_params *q,
                                 const cmsis_nn_dims *in_dims,
                                 const int8_t *in,
                                 const int8_t *k,
                                 const int32_t *bias,
                                 const cmsis_nn_dims *out_dims,
                                 int8_t *out)
{
    const int32_t c_n = in_dims->c;
    for (int32_t oy = 0; oy < out_dims->h; oy++)
    {
        for (int32_t ox = 0; ox < out_dims->w; ox++)
        {
            for (int32_t c = 0; c < c_n; c++)
            {
                int32_t acc = bias ? bias[c] : 0;
                for (int32_t ky = 0; ky < 3; ky++)
                {
                    for (int32_t kx = 0; kx < 3; kx++)
                    {
                        const int32_t y = oy * p->stride.h - p->padding.h + ky;
                        const int32_t x = ox * p->stride.w - p->padding.w + kx;
                        if (y >= 0 && y < in_dims->h && x >= 0 && x < in_dims->w)
                        {
                            acc += (in[(y * in_dims->w + x) * c_n + c] + p->input_offset) * k[(ky * 3 + kx) * c_n + c];
                        }
                    }
                }
                acc = arm_nn_requantize(acc, q->multiplier[c], q->shift[c]) + p->output_offset;
                out[(oy * out_dims->w + ox) * c_n + c] = (int8_t)ARM_NN_MIN(ARM_NN_MAX(acc, p->activation.min),
                                                                            p->activation.max);
            }
        }
    }
}

/* Runs one layer with deterministic data; zero_centre_column zeroes the filter's middle column. */
static void dw3x3_geom_check(const int32_t in_h,
                             const int32_t in_w,
                             const int32_t ch,
                             const int32_t stride_h,
                             const int32_t stride_w,
                             const int32_t pad_h,
                             const int32_t pad_w,
                             const int32_t out_h,
                             const int32_t out_w,
                             const int32_t zero_centre_column)
{
    static int8_t input[DW3X3_GEOM_MAX_IN];
    static int8_t output[DW3X3_GEOM_MAX_OUT];
    static int8_t expected[DW3X3_GEOM_MAX_OUT];
    int8_t kernel[9 * 8];
    int32_t bias[8];
    int32_t mult[8];
    int32_t shift[8];

    TEST_ASSERT_TRUE(in_h * in_w * ch <= DW3X3_GEOM_MAX_IN && out_h * out_w * ch <= DW3X3_GEOM_MAX_OUT && ch <= 8);
    for (int32_t i = 0; i < in_h * in_w * ch; i++)
    {
        input[i] = (int8_t)((i * 37 + in_w * 11) % 255 - 127);
    }
    for (int32_t i = 0; i < 9 * ch; i++)
    {
        const int32_t kx = (i / ch) % 3;
        kernel[i] = (zero_centre_column && kx == 1) ? 0 : (int8_t)((i * 53 + 7) % 255 - 127);
    }
    for (int32_t c = 0; c < ch; c++)
    {
        bias[c] = c * 997 - 3000;
        mult[c] = 1288490189 + c * 1000003;
        shift[c] = -6 + (c % 3);
    }

    cmsis_nn_context ctx = {NULL, 0};
    cmsis_nn_dw_conv_params params;
    params.input_offset = 7;
    params.output_offset = -3;
    params.ch_mult = 1;
    params.stride.h = stride_h;
    params.stride.w = stride_w;
    params.padding.h = pad_h;
    params.padding.w = pad_w;
    params.dilation.h = 1;
    params.dilation.w = 1;
    params.activation.min = -128;
    params.activation.max = 127;
    cmsis_nn_per_channel_quant_params quant = {mult, shift};
    cmsis_nn_dims input_dims = {1, in_h, in_w, ch};
    cmsis_nn_dims filter_dims = {1, 3, 3, ch};
    cmsis_nn_dims bias_dims = {1, 1, 1, ch};
    cmsis_nn_dims output_dims = {1, out_h, out_w, ch};

    memset(output, 0x55, sizeof(output));
    dw3x3_geom_reference(&params, &quant, &input_dims, input, kernel, bias, &output_dims, expected);
    const arm_cmsis_nn_status result = arm_depthwise_conv_3x3_s8(
        &ctx, &params, &quant, &input_dims, input, &filter_dims, kernel, &bias_dims, bias, &output_dims, output);
    TEST_ASSERT_EQUAL(ARM_CMSIS_NN_SUCCESS, result);
    TEST_ASSERT_TRUE(validate(output, expected, out_h * out_w * ch));
}

/* Output columns past the input row, whose centre tap the kernel once read unchecked. */
void output_past_input_arm_depthwise_conv_3x3_s8(void)
{
    dw3x3_geom_check(5, 4, 5, 1, 2, 1, 0, 3, 3, 0); // input W 4, stride 2: SAME gives 2 columns
    dw3x3_geom_check(6, 3, 8, 1, 1, 1, 0, 6, 3, 0);
    dw3x3_geom_check(6, 3, 8, 1, 1, 1, 1, 6, 4, 0);
    dw3x3_geom_check(6, 6, 8, 1, 2, 1, 0, 6, 4, 0);
    dw3x3_geom_check(4, 5, 7, 1, 1, 0, 1, 2, 9, 0); // columns wholly past the input
}

/* No output row overlaps the input: every output is the requantized bias. */
void fully_vertically_padded_arm_depthwise_conv_3x3_s8(void)
{
    dw3x3_geom_check(2, 3, 5, 1, 1, 4, 1, 1, 3, 0);
    dw3x3_geom_check(2, 3, 5, 1, 1, 4, 1, 1, 5, 0);
    dw3x3_geom_check(1, 4, 4, 3, 1, 0, 0, 3, 2, 0); // rows 1 and 2 start below the input
}

/* Input [1, 3, 2, 1], output [1, 1, 2, 1], padding w 0 and h 1: correct before with a zero centre column, now with
   any filter. */
void two_column_example_arm_depthwise_conv_3x3_s8(void)
{
    dw3x3_geom_check(3, 2, 1, 1, 1, 1, 0, 1, 2, 1);
    dw3x3_geom_check(3, 2, 1, 1, 1, 1, 0, 1, 2, 0);
}

/* Every TFLite SAME and VALID layer the kernel takes, and outputs up to two columns and rows wider than SAME. */
void same_valid_sweep_arm_depthwise_conv_3x3_s8(void)
{
    static const int32_t channels[] = {1, 4, 5, 8};
    for (int32_t size = 1; size <= 12; size++)
    {
        for (int32_t stride = 1; stride <= 3; stride++)
        {
            for (int32_t i_c = 0; i_c < 4; i_c++)
            {
                const int32_t ch = channels[i_c];
                const int32_t same_out = (size + stride - 1) / stride;
                const int32_t total_pad = ARM_NN_MAX(0, (same_out - 1) * stride + 3 - size);
                for (int32_t extra = 0; extra <= 2 && (same_out + extra) <= 14; extra++)
                {
                    dw3x3_geom_check(
                        size, size, ch, stride, stride, total_pad / 2, total_pad / 2, same_out, same_out + extra, 0);
                    dw3x3_geom_check(size,
                                     size,
                                     ch,
                                     stride,
                                     stride,
                                     total_pad / 2,
                                     total_pad / 2,
                                     same_out + extra,
                                     same_out,
                                     0);
                }
                if (size >= 3)
                {
                    const int32_t valid_out = (size - 3) / stride + 1;
                    dw3x3_geom_check(size, size, ch, stride, stride, 0, 0, valid_out, valid_out, 0);
                }
            }
        }
    }
}
