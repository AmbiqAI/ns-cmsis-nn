/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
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
 * Title:        arm_nnfunctions_flt.h
 * Description:  Public floating-point API extensions for CMSIS-NN
 *
 * $Date:        31 March 2026
 * $Revision:    V.1.0.0
 *
 * Target :  Arm(R) M-Profile Architecture
 * -------------------------------------------------------------------- */

#ifndef ARM_NNFUNCTIONS_FLT_H
#define ARM_NNFUNCTIONS_FLT_H

#include "arm_nn_types_flt.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Floating-point public APIs.
 * Float operators currently use NHWC layout.
 */

#if ARM_NN_ENABLE_F32

/**
 * @ingroup groupElementwise
 * @brief Compute both sine and cosine of each FP32 angle in radians.
 * @param[in] input Contiguous FP32 angles. May exactly alias either output.
 * @param[out] sine Sine values, one per input angle.
 * @param[out] cosine Cosine values, one per input angle. Output ranges must be disjoint.
 * @param[in] block_size Positive element count. Each array's byte size must fit INT32_MAX.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR for null pointers, identical outputs or invalid count.
 * @note Partial overlaps are unsupported. No caller scratch is required. Signed zero is preserved for sine,
 * and its cosine is one. Nonfinite angles produce two quiet NaNs. Large finite angles use platform libm.
 */
arm_cmsis_nn_status arm_nn_sincos_f32(const float32_t *input, float32_t *sine, float32_t *cosine, int32_t block_size);

/**
 * @ingroup Reduction
 * @brief Normalize each contiguous FP32 row across its final dimension (LiteRT L2_NORMALIZATION).
 * @param[in] input Row-major input values.
 * @param[in] num_rows Positive number of rows.
 * @param[in] row_size Positive number of elements per row. Total tensor bytes must fit INT32_MAX.
 * @param[out] output Result of the same size. Exact in-place operation or disjoint buffers are supported.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR for invalid pointers or geometry.
 * @note The denominator is max(sqrt(sum(x*x)), 1e-6f). Accumulation and scaling use FP32;
 * reduction order and reciprocal multiplication can affect rounding. For a one-element row whose
 * magnitude is in [1e-6f, 2^64), the normalized result is exactly +1 or -1.
 * A NaN makes the entire row
 * NaN. An infinite norm produces signed zeros for finite inputs and NaNs for infinite inputs.
 * Near overflow, products and additions are rounded separately in input order, as in the
 * unfused LiteRT reference. A fused reference can classify a boundary row differently.
 * Subnormal arithmetic depends on the target floating-point mode. No scratch is required.
 */
arm_cmsis_nn_status
arm_nn_l2_normalization_f32(const float32_t *input, int32_t num_rows, int32_t row_size, float32_t *output);

/**
 * @ingroup Comparison
 * @brief Convert a contiguous Boolean mask to binary32 +0.0 or +1.0.
 * @param[in] input Contiguous valid C bool objects (one-byte 0/1 on Arm).
 * @param[out] output Contiguous result with count elements, disjoint from the input.
 * @param[in] count Positive number of elements, at most INT32_MAX / 4.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR for null pointers or invalid count.
 * @note No caller scratch is required.
 */
arm_cmsis_nn_status arm_nn_cast_bool_f32(const bool *input, float32_t *output, int32_t count);

/**
 * @ingroup Comparison
 * @brief Ordered IEEE binary32 greater-than comparison with NHWC singleton broadcasting.
 * @param[in] input_1 First operand.
 * @param[in] input_1_dims Positive NHWC shape of the first operand.
 * @param[in] input_2 Second operand.
 * @param[in] input_2_dims Positive NHWC shape of the second operand.
 * @param[out] output Contiguous Boolean mask, disjoint from both input tensors and all three dimension structures.
 * @param[in] output_dims Exact broadcast shape. Its element count must fit INT32_MAX / 4.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 * @note NaNs compare false, both zero signs compare equal, and subnormal inputs retain their order. No scratch.
 */
arm_cmsis_nn_status arm_greater_f32(const float32_t *input_1,
                                    const cmsis_nn_dims *input_1_dims,
                                    const float32_t *input_2,
                                    const cmsis_nn_dims *input_2_dims,
                                    bool *output,
                                    const cmsis_nn_dims *output_dims);

/**
 * @ingroup Select
 * @brief Copy selected FP32 storage bits, preserving signed zero, subnormals and NaN payloads.
 * @param[in] condition Boolean mask.
 * @param[in] x Payload selected when the mask is true.
 * @param[in] y Payload selected when the mask is false.
 * @param[in] params Rank 1..8, positive output extents and nonnegative element strides. Zero strides broadcast.
 * @param[out] output Contiguous result disjoint from the condition, payloads, params, shape and stride arrays.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 * @note Output and addressed input byte counts must fit INT32_MAX. Caller provides the addressed storage. No scratch.
 */
arm_cmsis_nn_status arm_select_v2_f32(const bool *condition,
                                      const float32_t *x,
                                      const float32_t *y,
                                      const cmsis_nn_select_v2_params *params,
                                      float32_t *output);

/**
 * @addtogroup NNConv
 * @{
 */

/**
 * @brief Depthwise convolution, NHWC layout.
 *
 * @param[in,out] ctx            Function context that may hold a temporary scratch buffer.
 * @param[in]     dw_conv_params Depthwise convolution parameters (stride, padding, dilation, channel multiplier and
 *                               activation clamp).
 * @param[in]     input_dims     Input tensor dimensions in NHWC format.
 * @param[in]     input          Pointer to the input tensor data.
 * @param[in]     filter_dims    Filter tensor dimensions in NHWC-compatible depthwise format.
 * @param[in]     kernel         Pointer to the filter tensor data.
 * @param[in]     bias_dims      Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias           Optional bias tensor data.
 * @param[in]     output_dims    Output tensor dimensions in NHWC format.
 * @param[out]    output         Pointer to the output tensor data.
 *
 * @note When @p ctx->buf is used for internal kernel repacking, it must be aligned to the element type stored in
 * scratch: at least 4-byte aligned for float32_t and at least 2-byte aligned for float16_t.
 *
 * @note Accumulation and NaN, per leg (AmbiqAI/ns-cmsis-nn#448). Every route accumulates the bias and every tap in
 *       float32 on every leg. On the direct and generic kernels a NaN input tap or weight does not propagate: the
 *       `ch_mult == 1` direct kernel's MVE leg clamps it to the activation minimum (`vmaxnm` / `vminnm`); its
 *       scalar leg and the `ch_mult > 1` generic kernel clamp it to the activation maximum (`ARM_NN_CLAMP`). That
 *       is the pre-#448 behavior of these routes; unifying it with the float16 scalar leg under the #334 promise is
 *       a separate issue. The MVE to-convolution route (input channels 1, output channels 8 or more, ctx supplied)
 *       runs a float matmul product, whose clamp passes a NaN accumulator through to that output
 *       (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION).
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_depthwise_nhwc_conv_f32(const cmsis_nn_context *ctx,
                                                const cmsis_nn_dw_conv_params_f32 *dw_conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const float32_t *input,
                                                const cmsis_nn_dims *filter_dims,
                                                const float32_t *kernel,
                                                const cmsis_nn_dims *bias_dims,
                                                const float32_t *bias,
                                                const cmsis_nn_dims *output_dims,
                                                float32_t *output);

/**
 * @brief Depthwise convolution, dispatch by layout.
 *
 * @param[in,out] ctx            Function context that may hold a temporary scratch buffer.
 * @param[in]     dw_conv_params Depthwise convolution parameters (stride, padding, dilation, channel multiplier and
 *                               activation clamp).
 * @param[in]     input_dims     Input tensor dimensions. Format depends on @p layout.
 * @param[in]     input          Pointer to the input tensor data.
 * @param[in]     filter_dims    Filter tensor dimensions. Format depends on @p layout.
 * @param[in]     kernel         Pointer to the filter tensor data.
 * @param[in]     bias_dims      Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias           Optional bias tensor data.
 * @param[in]     output_dims    Output tensor dimensions. Format depends on @p layout.
 * @param[out]    output         Pointer to the output tensor data.
 * @param[in]     layout         Tensor layout selector. Current float APIs require `ARM_NN_LAYOUT_NHWC`.
 *
 * @note When @p ctx->buf is used for internal kernel repacking, it must be aligned to the element type stored in
 * scratch: at least 4-byte aligned for float32_t and at least 2-byte aligned for float16_t.
 *
 * @note Accumulation and NaN, per leg (AmbiqAI/ns-cmsis-nn#448). Every route accumulates the bias and every tap in
 *       float32 on every leg. On the direct and generic kernels a NaN input tap or weight does not propagate: the
 *       `ch_mult == 1` direct kernel's MVE leg clamps it to the activation minimum (`vmaxnm` / `vminnm`); its
 *       scalar leg and the `ch_mult > 1` generic kernel clamp it to the activation maximum (`ARM_NN_CLAMP`). That
 *       is the pre-#448 behavior of these routes; unifying it with the float16 scalar leg under the #334 promise is
 *       a separate issue. The MVE to-convolution route (input channels 1, output channels 8 or more, ctx supplied)
 *       runs a float matmul product, whose clamp passes a NaN accumulator through to that output
 *       (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION).
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_depthwise_conv_f32(const cmsis_nn_context *ctx,
                                           const cmsis_nn_dw_conv_params_f32 *dw_conv_params,
                                           const cmsis_nn_dims *input_dims,
                                           const float32_t *input,
                                           const cmsis_nn_dims *filter_dims,
                                           const float32_t *kernel,
                                           const cmsis_nn_dims *bias_dims,
                                           const float32_t *bias,
                                           const cmsis_nn_dims *output_dims,
                                           float32_t *output,
                                           arm_nn_tensor_layout layout);

/**
 * @brief Depthwise convolution wrapper using the CMSIS-NN baseline path.
 *
 * @param[in,out] ctx            Function context that may hold a temporary scratch buffer.
 * @param[in]     dw_conv_params Depthwise convolution parameters.
 * @param[in]     input_dims     Input tensor dimensions.
 * @param[in]     input          Pointer to the input tensor data.
 * @param[in]     filter_dims    Filter tensor dimensions.
 * @param[in]     kernel         Pointer to the filter tensor data.
 * @param[in]     bias_dims      Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias           Optional bias tensor data.
 * @param[in]     output_dims    Output tensor dimensions.
 * @param[out]    output         Pointer to the output tensor data.
 *
 * @note When @p ctx->buf is used for internal kernel repacking, it must be aligned to the element type stored in
 * scratch: at least 4-byte aligned for float32_t and at least 2-byte aligned for float16_t.
 *
 * @note Accumulation and NaN, per leg (AmbiqAI/ns-cmsis-nn#448). Every route accumulates the bias and every tap in
 *       float32 on every leg. On the direct and generic kernels a NaN input tap or weight does not propagate: the
 *       `ch_mult == 1` direct kernel's MVE leg clamps it to the activation minimum (`vmaxnm` / `vminnm`); its
 *       scalar leg and the `ch_mult > 1` generic kernel clamp it to the activation maximum (`ARM_NN_CLAMP`). That
 *       is the pre-#448 behavior of these routes; unifying it with the float16 scalar leg under the #334 promise is
 *       a separate issue. The MVE to-convolution route (input channels 1, output channels 8 or more, ctx supplied)
 *       runs a float matmul product, whose clamp passes a NaN accumulator through to that output
 *       (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION).
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_depthwise_conv_wrapper_f32(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_dw_conv_params_f32 *dw_conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const float32_t *input,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const float32_t *kernel,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const float32_t *bias,
                                                   const cmsis_nn_dims *output_dims,
                                                   float32_t *output);

/**
 * @brief Get the temporary buffer size required by depthwise convolution.
 *
 * @param[in] dw_conv_params Depthwise convolution parameters.
 * @param[in] input_dims     Input tensor dimensions.
 * @param[in] filter_dims    Filter tensor dimensions.
 * @param[in] output_dims    Output tensor dimensions.
 * @param[in] layout         Tensor layout selector.
 *
 * @note Only one route reads scratch: on MVE builds, an NHWC depthwise with ch_mult != 1, a single input channel and
 *       at least CONVERT_DW_CONV_WITH_ONE_INPUT_CH_AND_OUTPUT_CH_ABOVE_THRESHOLD output channels can run as a regular
 *       convolution, which needs the repacked filter, `ROUND_UP(output_dims->c, 4) * filter_dims->h *
 *       filter_dims->w * sizeof(float32_t)` bytes (`ROUND_UP(output_dims->c, 8)` and `sizeof(float16_t)` for
 *       `_f16`), plus `arm_convolve_wrapper_f32_get_buffer_size` for that convolution. For `_f16`, the added
 *       workspace is the larger of `arm_convolve_wrapper_f16_get_buffer_size` and one patch row of
 *       `filter_dims->h * filter_dims->w * sizeof(float16_t)` bytes. The query reserves that for every such layer;
 *       one an exact-shape specialization takes first runs without it, so the size is an
 *       upper bound there. Every other layer -- the `ch_mult == 1` direct kernel and the generic kernel -- runs
 *       without scratch and the query returns 0 (AmbiqAI/ns-cmsis-nn#448, #625). For `_f16` the convolution route
 *       serves the `_acc16` entries; the default entries' one-input-channel kernel reads none of this ctx but takes
 *       the route only when ctx holds it, and otherwise runs the generic kernel (#830).
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_depthwise_conv_f32_get_buffer_size(const cmsis_nn_dw_conv_params_f32 *dw_conv_params,
                                               const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *filter_dims,
                                               const cmsis_nn_dims *output_dims,
                                               arm_nn_tensor_layout layout);

/**
 * @brief Get the buffer size required by the depthwise convolution wrapper.
 *
 * @param[in] dw_conv_params Depthwise convolution parameters.
 * @param[in] input_dims     Input tensor dimensions.
 * @param[in] filter_dims    Filter tensor dimensions.
 * @param[in] output_dims    Output tensor dimensions.
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_depthwise_conv_wrapper_f32_get_buffer_size(const cmsis_nn_dw_conv_params_f32 *dw_conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const cmsis_nn_dims *output_dims);

/**
 * @brief Convolution, NHWC layout.
 *
 * @note Dimensions must be nonnegative and batch/channel/filter metadata must agree. Stride and dilation
 *       are positive; padding is nonnegative. Nonempty work requires positive input spatial/filter/channel
 *       extents and representable accessed products and coordinates. Invalid arguments return ARG_ERROR
 *       without output writes. Valid zero batch or output spatial extent returns SUCCESS without tensor access.
 *       Generic output windows are explicit and out-of-input taps are clipped; an unsafe specialization is
 *       declined rather than imposing a derived output shape. Pointer validity, aliasing and allocation lengths
 *       remain the caller's responsibility. Bias may be NULL.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format: [N, H, W, C_IN].
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions.
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format: [N, H, W, C_OUT].
 * @param[out]    output_data Pointer to the output tensor data.
 *
 * Standard filters use `[C_OUT, H_K, W_K, C_IN / groups]` layout. The group count is inferred as
 * `input_dims->c / filter_dims->c`; both input and output channels must be divisible by it. Grouped convolution
 * supports arbitrary stride, dilation and padding and uses no scratch buffer. When `groups > 1`, `filter_dims->n`
 * must equal `C_OUT`, spatial dimensions must be non-negative, kernel extents must be positive, and input and output
 * batches must match. Matching zero batches or zero output spatial extents select a successful no-op.
 *
 * @note When `conv_params->weight_format` is set to
 *       `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`, every single-group convolution path, including
 *       the 1xN kernels and the generic fallback that runs without scratch,
 *       interprets @p filter_data as an already prepacked `NTxN` RHS buffer
 *       instead of the standard public filter layout. Packed weights are supported only when `groups == 1`.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (arm_nn_mat_mult_nt_t_f32 or arm_nn_mat_mult_nt_n_packed_f32, or for float16 their `_f16` and `_f16_acc16`
 *       twins), the product's clamp passes a NaN
 *       accumulator through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot
 *       product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic
 *       returns the default NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on
 *       their own keep their documented behaviour.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, `ARM_CMSIS_NN_ARG_ERROR` for invalid grouped-channel parameters, or
 *         `ARM_CMSIS_NN_NO_IMPL_ERROR` when grouped convolution is requested with packed weights.
 */
arm_cmsis_nn_status arm_convolve_nhwc_f32(const cmsis_nn_context *ctx,
                                          const cmsis_nn_conv_params_f32 *conv_params,
                                          const cmsis_nn_dims *input_dims,
                                          const float32_t *input_data,
                                          const cmsis_nn_dims *filter_dims,
                                          const float32_t *filter_data,
                                          const cmsis_nn_dims *bias_dims,
                                          const float32_t *bias_data,
                                          const cmsis_nn_dims *output_dims,
                                          float32_t *output_data);

/**
 * @brief Convolution, dispatch by layout.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format depends on @p layout.
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions. Format depends on @p layout.
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format depends on @p layout.
 * @param[out]    output_data Pointer to the output tensor data.
 * @param[in]     layout      Tensor layout selector. Current float APIs require `ARM_NN_LAYOUT_NHWC`.
 *
 * Standard filters use `[C_OUT, H_K, W_K, C_IN / groups]` layout. The group count is inferred as
 * `input_dims->c / filter_dims->c`; both input and output channels must be divisible by it. Grouped convolution
 * uses no scratch buffer.
 *
 * @note When `conv_params->weight_format` is set to
 *       `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`, every single-group convolution path, including
 *       the 1xN kernels and the generic fallback that runs without scratch,
 *       interprets @p filter_data as an already prepacked `NTxN` RHS buffer
 *       instead of the standard public filter layout. Packed weights are supported only when `groups == 1`.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (arm_nn_mat_mult_nt_t_f32 or arm_nn_mat_mult_nt_n_packed_f32, or for float16 their `_f16` and `_f16_acc16`
 *       twins), the product's clamp passes a NaN
 *       accumulator through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot
 *       product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic
 *       returns the default NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on
 *       their own keep their documented behaviour.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments, or
 *         `ARM_CMSIS_NN_NO_IMPL_ERROR` when grouped convolution is requested with packed weights.
 */
arm_cmsis_nn_status arm_convolve_f32(const cmsis_nn_context *ctx,
                                     const cmsis_nn_conv_params_f32 *conv_params,
                                     const cmsis_nn_dims *input_dims,
                                     const float32_t *input_data,
                                     const cmsis_nn_dims *filter_dims,
                                     const float32_t *filter_data,
                                     const cmsis_nn_dims *bias_dims,
                                     const float32_t *bias_data,
                                     const cmsis_nn_dims *output_dims,
                                     float32_t *output_data,
                                     arm_nn_tensor_layout layout);

/**
 * @brief Convolution wrapper using the CMSIS-NN baseline path.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format: [N, H, W, C_IN].
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions.
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format: [N, H, W, C_OUT].
 * @param[out]    output_data Pointer to the output tensor data.
 *
 * Standard filters use `[C_OUT, H_K, W_K, C_IN / groups]` layout. The group count is inferred as
 * `input_dims->c / filter_dims->c`; both input and output channels must be divisible by it. Grouped convolution
 * supports arbitrary stride, dilation and padding and uses no scratch buffer.
 *
 * @note Packed weights are supported only when `groups == 1`.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (arm_nn_mat_mult_nt_t_f32 or arm_nn_mat_mult_nt_n_packed_f32, or for float16 their `_f16` and `_f16_acc16`
 *       twins), the product's clamp passes a NaN
 *       accumulator through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot
 *       product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic
 *       returns the default NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on
 *       their own keep their documented behaviour.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments, or
 *         `ARM_CMSIS_NN_NO_IMPL_ERROR` when grouped convolution is requested with packed weights.
 */
arm_cmsis_nn_status arm_convolve_wrapper_f32(const cmsis_nn_context *ctx,
                                             const cmsis_nn_conv_params_f32 *conv_params,
                                             const cmsis_nn_dims *input_dims,
                                             const float32_t *input_data,
                                             const cmsis_nn_dims *filter_dims,
                                             const float32_t *filter_data,
                                             const cmsis_nn_dims *bias_dims,
                                             const float32_t *bias_data,
                                             const cmsis_nn_dims *output_dims,
                                             float32_t *output_data);

/**
 * @brief 1x1 convolution, NHWC layout.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format: [N, H, W, C_IN].
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN].
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format: [N, H, W, C_OUT].
 * @param[out]    output_data Pointer to the output tensor data.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (arm_nn_mat_mult_nt_t_f32 or arm_nn_mat_mult_nt_n_packed_f32, or for float16 their `_f16` and `_f16_acc16`
 *       twins), the product's clamp passes a NaN
 *       accumulator through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot
 *       product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic
 *       returns the default NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on
 *       their own keep their documented behaviour.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_f32(const cmsis_nn_context *ctx,
                                              const cmsis_nn_conv_params_f32 *conv_params,
                                              const cmsis_nn_dims *input_dims,
                                              const float32_t *input_data,
                                              const cmsis_nn_dims *filter_dims,
                                              const float32_t *filter_data,
                                              const cmsis_nn_dims *bias_dims,
                                              const float32_t *bias_data,
                                              const cmsis_nn_dims *output_dims,
                                              float32_t *output_data);

/**
 * @copydoc arm_convolve_1x1_nhwc_f32
 *
 * @note For ARM_NN_WEIGHT_FORMAT_STANDARD filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters.
 *       A filter other than 1x1, or any padding, returns <code>ARM_CMSIS_NN_ARG_ERROR</code>, as the format-agnostic
 *       function does; the filter format is checked first.
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_ohwi_f32(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_conv_params_f32 *conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const float32_t *input_data,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const float32_t *filter_data,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const float32_t *bias_data,
                                                   const cmsis_nn_dims *output_dims,
                                                   float32_t *output_data);

/**
 * @copydoc arm_convolve_1x1_nhwc_f32
 *
 * @note For ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_STANDARD filters.
 *       A filter other than 1x1, or any padding, returns <code>ARM_CMSIS_NN_ARG_ERROR</code>, as the format-agnostic
 *       function does; the filter format is checked first.
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_packed_f32(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f32 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float32_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float32_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float32_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float32_t *output_data);

/**
 * @brief 1x1 convolution, dispatch by layout.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format depends on @p layout.
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions. Format depends on @p layout.
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format depends on @p layout.
 * @param[out]    output_data Pointer to the output tensor data.
 * @param[in]     layout      Tensor layout selector. Current float APIs require `ARM_NN_LAYOUT_NHWC`.
 *
 * @note When `conv_params->weight_format` is set to
 *       `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`, the matmul-backed 1x1
 *       convolution paths interpret @p filter_data as an already prepacked
 *       `NTxN` RHS buffer instead of the standard public filter layout.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (arm_nn_mat_mult_nt_t_f32 or arm_nn_mat_mult_nt_n_packed_f32, or for float16 their `_f16` and `_f16_acc16`
 *       twins), the product's clamp passes a NaN
 *       accumulator through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot
 *       product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic
 *       returns the default NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on
 *       their own keep their documented behaviour.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_convolve_1x1_f32(const cmsis_nn_context *ctx,
                                         const cmsis_nn_conv_params_f32 *conv_params,
                                         const cmsis_nn_dims *input_dims,
                                         const float32_t *input_data,
                                         const cmsis_nn_dims *filter_dims,
                                         const float32_t *filter_data,
                                         const cmsis_nn_dims *bias_dims,
                                         const float32_t *bias_data,
                                         const cmsis_nn_dims *output_dims,
                                         float32_t *output_data,
                                         arm_nn_tensor_layout layout);

/**
 * @brief 1xN convolution, NHWC layout.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format: [N, H, W, C_IN].
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN].
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format: [N, H, W, C_OUT].
 * @param[out]    output_data Pointer to the output tensor data.
 *
 * @note When `conv_params->weight_format` is set to
 *       `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`, @p filter_data is interpreted as
 *       an already prepacked `NTxN` RHS buffer instead of the standard public
 *       filter layout. Every output position, including the no-pad middle
 *       region that OHWI filters take straight from the input, is then
 *       packed into scratch and multiplied by the format-aware matmul, so a
 *       packed 1xN layer with little or no padding runs slower than its OHWI
 *       equivalent.
 *
 * @note On MVE builds, with OHWI filters, the no-padding positions run row by
 *       row, read in place, through the contiguous-K matmul when the layer has
 *       at least 4 output channels and 224 taps (filter width times input
 *       channels), and through a strided kernel otherwise. The float16 entries
 *       also do so from 80 taps when 4 to 7 output channels remain in the last
 *       8-channel block.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (arm_nn_mat_mult_nt_t_f32 or arm_nn_mat_mult_nt_n_packed_f32, or for float16 their `_f16` and `_f16_acc16`
 *       twins), the product's clamp passes a NaN
 *       accumulator through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot
 *       product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic
 *       returns the default NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on
 *       their own keep their documented behaviour.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_f32(const cmsis_nn_context *ctx,
                                                const cmsis_nn_conv_params_f32 *conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const float32_t *input_data,
                                                const cmsis_nn_dims *filter_dims,
                                                const float32_t *filter_data,
                                                const cmsis_nn_dims *bias_dims,
                                                const float32_t *bias_data,
                                                const cmsis_nn_dims *output_dims,
                                                float32_t *output_data);

/**
 * @copydoc arm_convolve_1_x_n_nhwc_f32
 *
 * @note For ARM_NN_WEIGHT_FORMAT_STANDARD filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters.
 *       A missing ctx, a layer that is not 1xN or an input depth that differs from the filter's returns
 *       <code>ARM_CMSIS_NN_ARG_ERROR</code> before the filter format is checked, and a ctx smaller than the size query
 *       returns it after; as the format-agnostic function does.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_ohwi_f32(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f32 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float32_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float32_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float32_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float32_t *output_data);

/**
 * @copydoc arm_convolve_1_x_n_nhwc_f32
 *
 * @note For ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_STANDARD filters.
 *       A missing ctx, a layer that is not 1xN or an input depth that differs from the filter's returns
 *       <code>ARM_CMSIS_NN_ARG_ERROR</code> before the filter format is checked, and a ctx smaller than the size query
 *       returns it after; as the format-agnostic function does.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_packed_f32(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_conv_params_f32 *conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float32_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float32_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float32_t *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       float32_t *output_data);

/**
 * @brief 1xN convolution, dispatch by layout.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format depends on @p layout.
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions. Format depends on @p layout.
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format depends on @p layout.
 * @param[out]    output_data Pointer to the output tensor data.
 * @param[in]     layout      Tensor layout selector. Current float APIs require `ARM_NN_LAYOUT_NHWC`.
 *
 * @note When `conv_params->weight_format` is set to
 *       `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`, @p filter_data is interpreted as
 *       an already prepacked `NTxN` RHS buffer instead of the standard public
 *       filter layout. Every output position, including the no-pad middle
 *       region that OHWI filters take straight from the input, is then
 *       packed into scratch and multiplied by the format-aware matmul, so a
 *       packed 1xN layer with little or no padding runs slower than its OHWI
 *       equivalent.
 *
 * @note On MVE builds, with OHWI filters, the no-padding positions run row by
 *       row, read in place, through the contiguous-K matmul when the layer has
 *       at least 4 output channels and 224 taps (filter width times input
 *       channels), and through a strided kernel otherwise. The float16 entries
 *       also do so from 80 taps when 4 to 7 output channels remain in the last
 *       8-channel block.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (arm_nn_mat_mult_nt_t_f32 or arm_nn_mat_mult_nt_n_packed_f32, or for float16 their `_f16` and `_f16_acc16`
 *       twins), the product's clamp passes a NaN
 *       accumulator through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot
 *       product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic
 *       returns the default NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on
 *       their own keep their documented behaviour.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_f32(const cmsis_nn_context *ctx,
                                           const cmsis_nn_conv_params_f32 *conv_params,
                                           const cmsis_nn_dims *input_dims,
                                           const float32_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const float32_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const float32_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           float32_t *output_data,
                                           arm_nn_tensor_layout layout);

/**
 * @brief Get the temporary buffer size required by convolution.
 *
 * @param[in] conv_params  Convolution parameters.
 * @param[in] input_dims   Input tensor dimensions.
 * @param[in] filter_dims  Filter tensor dimensions.
 * @param[in] output_dims  Output tensor dimensions.
 * @param[in] layout       Tensor layout selector.
 *
 * @note When `conv_params->weight_format` is
 *       `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`, this still reports only the
 *       temporary input/im2col scratch requirement. Any offline-packed
 *       filter storage is expected to be provided by the caller.
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_convolve_f32_get_buffer_size(const cmsis_nn_conv_params_f32 *conv_params,
                                         const cmsis_nn_dims *input_dims,
                                         const cmsis_nn_dims *filter_dims,
                                         const cmsis_nn_dims *output_dims,
                                         arm_nn_tensor_layout layout);

/**
 * @brief Get the buffer size required by the convolution wrapper.
 *
 * @param[in] conv_params  Convolution parameters.
 * @param[in] input_dims   Input tensor dimensions.
 * @param[in] filter_dims  Filter tensor dimensions.
 * @param[in] output_dims  Output tensor dimensions.
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_convolve_wrapper_f32_get_buffer_size(const cmsis_nn_conv_params_f32 *conv_params,
                                                 const cmsis_nn_dims *input_dims,
                                                 const cmsis_nn_dims *filter_dims,
                                                 const cmsis_nn_dims *output_dims);

/**
 * @brief Get the buffer size required by 1x1 convolution.
 *
 * @param[in] conv_params  Convolution parameters.
 * @param[in] input_dims   Input tensor dimensions.
 * @param[in] filter_dims  Filter tensor dimensions.
 * @param[in] output_dims  Output tensor dimensions.
 * @param[in] layout       Tensor layout selector.
 *
 * @note Returns `0` for the unity-stride no-pack path. For non-unity-stride NHWC
 *       1x1 convolution, the returned scratch size enables the packed-tile + GEMM path.
 *       When `conv_params->weight_format` is `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`,
 *       this still excludes the offline-packed filter storage itself.
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_convolve_1x1_f32_get_buffer_size(const cmsis_nn_conv_params_f32 *conv_params,
                                             const cmsis_nn_dims *input_dims,
                                             const cmsis_nn_dims *filter_dims,
                                             const cmsis_nn_dims *output_dims,
                                             arm_nn_tensor_layout layout);

/**
 * @brief Get the buffer size required by 1xN convolution.
 *
 * @param[in] conv_params  Convolution parameters.
 * @param[in] input_dims   Input tensor dimensions.
 * @param[in] filter_dims  Filter tensor dimensions.
 * @param[in] output_dims  Output tensor dimensions.
 * @param[in] layout       Tensor layout selector.
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_convolve_1_x_n_f32_get_buffer_size(const cmsis_nn_conv_params_f32 *conv_params,
                                               const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *filter_dims,
                                               const cmsis_nn_dims *output_dims,
                                               arm_nn_tensor_layout layout);

/**
 * @brief Basic float32 conv1d with a 1x5 filter.
 *
 * The conv1d k5 route of arm_convolve_f32() and arm_convolve_f16(), as a direct entry.
 *
 * @param[in]      ctx            Unused
 * @param[in]      conv_params    Convolution parameters: stride, padding, dilation, activation and weight_format
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: float32
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN]
 * @param[in]      filter_data    Filter data pointer, in the format the entry names. Data type: float32
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]. Unused
 * @param[in]      bias_data      Bias data pointer, or NULL for no bias. Data type: float32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: float32
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - conv_params, a dimension or a data pointer other than
 *                                                      bias_data is NULL
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the layer is not the shape arm_nn_conv_flt_is_1d_k accepts
 * with k = 5, or the filter format is not the entry's; nothing is written <code>ARM_CMSIS_NN_SUCCESS</code> -
 * Successful operation
 *
 * @details
 *    - Gate: arm_nn_conv_flt_is_1d_k with k = 5: batch 1, input and output height 1, a 1x5 filter, unit
 *      stride and dilation, no padding. No scratch.
 *    - The _ohwi_ entry takes ARM_NN_WEIGHT_FORMAT_STANDARD filters and the _packed_ entry
 *      ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters; each returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> for the other
 *      format, so that an image links only the kernel for its format.
 *    - The float16 entries of the same name take the same arguments and return codes;
 *      the _f16 entry accumulates as arm_convolve_f16() does and the _f16_acc16 entry as
 *      arm_convolve_f16_acc16() does.
 */
arm_cmsis_nn_status arm_convolve_1d_k5_nhwc_ohwi_f32(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f32 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float32_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float32_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float32_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float32_t *output_data);

/**
 * @copydoc arm_convolve_1d_k5_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k5_nhwc_packed_f32(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_conv_params_f32 *conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float32_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float32_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float32_t *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       float32_t *output_data);

/**
 * @brief Basic float32 conv1d with a 1x3 filter.
 *
 * The conv1d k3 route of arm_convolve_f32() and arm_convolve_f16(), as a direct entry.
 *
 * @param[in]      ctx            Unused
 * @param[in]      conv_params    Convolution parameters: stride, padding, dilation, activation and weight_format
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: float32
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN]
 * @param[in]      filter_data    Filter data pointer, in the format the entry names. Data type: float32
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]. Unused
 * @param[in]      bias_data      Bias data pointer, or NULL for no bias. Data type: float32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: float32
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - conv_params, a dimension or a data pointer other than
 *                                                      bias_data is NULL
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the layer is not the shape arm_nn_conv_flt_is_1d_k accepts
 * with k = 3, or the filter format is not the entry's; nothing is written <code>ARM_CMSIS_NN_SUCCESS</code> -
 * Successful operation
 *
 * @details
 *    - Gate: arm_nn_conv_flt_is_1d_k with k = 3. No scratch.
 *    - The _ohwi_ entry takes ARM_NN_WEIGHT_FORMAT_STANDARD filters and the _packed_ entry
 *      ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters; each returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> for the other
 *      format, so that an image links only the kernel for its format.
 *    - The float16 entries of the same name take the same arguments and return codes;
 *      the _f16 entry accumulates as arm_convolve_f16() does and the _f16_acc16 entry as
 *      arm_convolve_f16_acc16() does.
 */
arm_cmsis_nn_status arm_convolve_1d_k3_nhwc_ohwi_f32(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f32 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float32_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float32_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float32_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float32_t *output_data);

/**
 * @copydoc arm_convolve_1d_k3_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k3_nhwc_packed_f32(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_conv_params_f32 *conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float32_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float32_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float32_t *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       float32_t *output_data);

/**
 * @brief Basic float32 direct convolution for small input-channel counts.
 *
 * The small-C route of arm_convolve_f32() and arm_convolve_f16(), as a direct entry. Lanes are output x positions and
 * weights are scalars.
 *
 * @param[in]      ctx            Unused
 * @param[in]      conv_params    Convolution parameters: stride, padding, dilation, activation and weight_format
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: float32
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN]
 * @param[in]      filter_data    Filter data pointer, in the format the entry names. Data type: float32
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]. Unused
 * @param[in]      bias_data      Bias data pointer, or NULL for no bias. Data type: float32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: float32
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - conv_params, a dimension or a data pointer other than
 *                                                      bias_data is NULL
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the layer is outside the gate, or the build lacks MVE float
 * (ARM_MATH_MVEF for float32, ARM_MATH_MVE_FLOAT16 for float16) or defines ARM_MATH_AUTOVECTORIZE; nothing is written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - Gate: arm_nn_conv_f32_is_small_c or arm_nn_conv_f32_is_small_c_3x3 for float32, subject to
 *      arm_nn_conv_f32_small_c_coords_ok; arm_nn_conv_f16_is_small_c for float16. Either filter format;
 *      the format changes only the weight stride inside one kernel. No scratch. The additional float32
 *      region uses 3x3 filters, four input channels, at most eight output channels and at least four output columns.
 *    - arm_convolve_small_c_nhwc_f16() takes the same arguments and return codes. It accumulates in float32, the
 *      kernel both arm_convolve_f16() and arm_convolve_f16_acc16() run on this route. For 3x3 filters,
 *      2..3 input channels and output height/width >= 32, it caches two channels of weights in a fixed
 *      216-byte stack buffer. Other admitted shapes use the uncached kernel. Neither path needs caller scratch.
 */
arm_cmsis_nn_status arm_convolve_small_c_nhwc_f32(const cmsis_nn_context *ctx,
                                                  const cmsis_nn_conv_params_f32 *conv_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const float32_t *input_data,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const float32_t *filter_data,
                                                  const cmsis_nn_dims *bias_dims,
                                                  const float32_t *bias_data,
                                                  const cmsis_nn_dims *output_dims,
                                                  float32_t *output_data);

/**
 * @brief Basic float32 packed-patch GEMM convolution.
 *
 * The packed-patch GEMM route of arm_convolve_f32() and arm_convolve_f16(), as a direct entry: up to
 * ARM_NN_CONV_NHWC_PATCH_GEMM_F32_MAX_TILE_ROWS output positions at a time are packed into ctx as patch rows and
 * multiplied with the filter.
 *
 * @param[in]      ctx            Scratch buffer of at least one patch row (HK x WK x C_IN elements);
 * arm_convolve_patch_gemm_f32_get_buffer_size() gives the size for full tiles
 * @param[in]      conv_params    Convolution parameters: stride, padding, dilation, activation and weight_format
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: float32
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN]
 * @param[in]      filter_data    Filter data pointer, in the format the entry names. Data type: float32
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]. Unused
 * @param[in]      bias_data      Bias data pointer, or NULL for no bias. Data type: float32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: float32
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (arm_nn_mat_mult_nt_t_f32 or arm_nn_mat_mult_nt_n_packed_f32, or for float16 their `_f16` and `_f16_acc16`
 *       twins), the product's clamp passes a NaN
 *       accumulator through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot
 *       product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic
 *       returns the default NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on
 *       their own keep their documented behaviour.
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - invalid arguments, unequal input and filter depth,
 *                                                      or insufficient scratch for a patch row
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the filter format is not the entry's; nothing is written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - Requires one group. The router selects this entry when arm_nn_conv_flt_is_patch_gemm holds
 *      and ctx holds one patch row. This entry requires scratch for every nonempty layer.
 *    - The _ohwi_ entry takes ARM_NN_WEIGHT_FORMAT_STANDARD filters and the _packed_ entry
 *      ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters; each returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> for the other
 *      format, so that an image links only the kernel for its format.
 *    - The float16 entries of the same name take the same arguments and return codes;
 *      the _f16 entry accumulates as arm_convolve_f16() does and the _f16_acc16 entry as
 *      arm_convolve_f16_acc16() does.
 */
arm_cmsis_nn_status arm_convolve_patch_gemm_nhwc_ohwi_f32(const cmsis_nn_context *ctx,
                                                          const cmsis_nn_conv_params_f32 *conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const float32_t *input_data,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const float32_t *filter_data,
                                                          const cmsis_nn_dims *bias_dims,
                                                          const float32_t *bias_data,
                                                          const cmsis_nn_dims *output_dims,
                                                          float32_t *output_data);

/**
 * @copydoc arm_convolve_patch_gemm_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_patch_gemm_nhwc_packed_f32(const cmsis_nn_context *ctx,
                                                            const cmsis_nn_conv_params_f32 *conv_params,
                                                            const cmsis_nn_dims *input_dims,
                                                            const float32_t *input_data,
                                                            const cmsis_nn_dims *filter_dims,
                                                            const float32_t *filter_data,
                                                            const cmsis_nn_dims *bias_dims,
                                                            const float32_t *bias_data,
                                                            const cmsis_nn_dims *output_dims,
                                                            float32_t *output_data);

/**
 * @brief Basic float32 direct convolution.
 *
 * The direct route of arm_convolve_f32() and arm_convolve_f16(), as a direct entry: the route the routers take when no
 * other route claims the layer.
 *
 * @param[in]      ctx            Unused
 * @param[in]      conv_params    Convolution parameters: stride, padding, dilation, activation and weight_format
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: float32
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, filter depth]
 * @param[in]      filter_data    Filter data pointer, in the format the entry names. Data type: float32
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]. Unused
 * @param[in]      bias_data      Bias data pointer, or NULL for no bias. Data type: float32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: float32
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - conv_params, a dimension or a data pointer other than
 *                                                      bias_data is NULL
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the filter format is not the entry's; nothing is written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - No scratch. Filter depth equals C_IN unless the entry supports grouped OHWI filters.
 *      arm_convolve_direct_nhwc_ohwi_f32() accepts filter depth C_IN / groups when groups divides C_OUT.
 *      All packed entries require one group.
 *    - The _ohwi_ entry takes ARM_NN_WEIGHT_FORMAT_STANDARD filters and the _packed_ entry
 *      ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters; each returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> for the other
 *      format, so that an image links only the kernel for its format.
 *    - Float16 entries use the full input depth unless their individual contract specifies grouped support.
 *      The _f16 entry accumulates as arm_convolve_f16() does and the _f16_acc16 entry as
 *      arm_convolve_f16_acc16() does.
 */
arm_cmsis_nn_status arm_convolve_direct_nhwc_ohwi_f32(const cmsis_nn_context *ctx,
                                                      const cmsis_nn_conv_params_f32 *conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const float32_t *input_data,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const float32_t *filter_data,
                                                      const cmsis_nn_dims *bias_dims,
                                                      const float32_t *bias_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float32_t *output_data);

/**
 * @copydoc arm_convolve_direct_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_direct_nhwc_packed_f32(const cmsis_nn_context *ctx,
                                                        const cmsis_nn_conv_params_f32 *conv_params,
                                                        const cmsis_nn_dims *input_dims,
                                                        const float32_t *input_data,
                                                        const cmsis_nn_dims *filter_dims,
                                                        const float32_t *filter_data,
                                                        const cmsis_nn_dims *bias_dims,
                                                        const float32_t *bias_data,
                                                        const cmsis_nn_dims *output_dims,
                                                        float32_t *output_data);

/**
 * @brief Scratch size in bytes for arm_convolve_patch_gemm_nhwc_ohwi_f32() and _packed_f32():
 *        ARM_NN_CONV_NHWC_PATCH_GEMM_F32_MAX_TILE_ROWS patch rows of HK x WK x C_IN elements.
 *
 * @param[in]      conv_params    Convolution parameters
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN]
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         The size in bytes, or 0 for a NULL argument, a non-positive C_IN, HK, WK or C_OUT, or
 *                 a size above INT32_MAX
 */
int32_t arm_convolve_patch_gemm_f32_get_buffer_size(const cmsis_nn_conv_params_f32 *conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const cmsis_nn_dims *output_dims);

/** @} */

/**
 * @addtogroup Pooling
 * @{
 */

/**
 * @brief Max pooling.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     pool_params Pooling parameters (stride, padding and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions.
 * @param[in]     src         Pointer to the input tensor data.
 * @param[in]     filter_dims Pooling kernel dimensions.
 * @param[in]     output_dims Output tensor dimensions.
 * @param[out]    dst         Pointer to the output tensor data.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, including an output with no rows or no columns (an extent of 0 or less),
 *         which writes nothing; `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments: a NULL pointer argument other than ctx,
 *         a batch count below 1, a pooling window that does not overlap the input, or window positions (output index *
 *         stride - padding, including one stride past the last window, plus the filter extent, and input size minus
 *         position) that do not fit in an int32_t. Nothing is written to dst then.
 */
arm_cmsis_nn_status arm_max_pool_f32(const cmsis_nn_context *ctx,
                                     const cmsis_nn_pool_params_f32 *pool_params,
                                     const cmsis_nn_dims *input_dims,
                                     const float32_t *src,
                                     const cmsis_nn_dims *filter_dims,
                                     const cmsis_nn_dims *output_dims,
                                     float32_t *dst);

/**
 * @brief Average pooling.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     pool_params Pooling parameters (stride, padding and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions.
 * @param[in]     src         Pointer to the input tensor data.
 * @param[in]     filter_dims Pooling kernel dimensions.
 * @param[in]     output_dims Output tensor dimensions.
 * @param[out]    dst         Pointer to the output tensor data.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, including an output with no rows or no columns (an extent of 0 or less),
 *         which writes nothing; `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments: a NULL pointer argument other than ctx,
 *         a batch count below 1, a pooling window that does not overlap the input, or window positions (output index *
 *         stride - padding, including one stride past the last window, plus the filter extent, and input size minus
 *         position) that do not fit in an int32_t. Nothing is written to dst then.
 */
arm_cmsis_nn_status arm_avg_pool_f32(const cmsis_nn_context *ctx,
                                     const cmsis_nn_pool_params_f32 *pool_params,
                                     const cmsis_nn_dims *input_dims,
                                     const float32_t *src,
                                     const cmsis_nn_dims *filter_dims,
                                     const cmsis_nn_dims *output_dims,
                                     float32_t *dst);

/** @} */

/**
 * @addtogroup Acti
 * @{
 */

/**
 * @brief Elementwise exact (default) GELU, x * Phi(x), for float32 data.
 *
 * Evaluates 0.5f * x * erfcf(x * -float(1/sqrt(2))); this is the exact-mode
 * expression of TensorFlow Lite v2.16.1, not its tanh approximation. Results
 * depend on the compiler, libm and floating-point environment. Subnormals
 * follow the caller's flush-to-zero setting. The expression propagates NaN,
 * maps +Inf to +Inf and -Inf to NaN; NaN payloads and exception flags are not
 * specified. No scratch or vector alignment is required.
 *
 * @param[in]  input   Input vector of size naturally aligned float32 elements.
 * @param[out] output  Output vector; exact alias with input is supported.
 *                     Partial overlap is not supported.
 * @param[in]  size    Element count. Zero succeeds without accessing either pointer,
 *                    which may then be NULL. Negative counts are invalid.
 *
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for a negative count
 *         or a NULL pointer with a positive count. Invalid arguments write nothing.
 */
arm_cmsis_nn_status arm_nn_gelu_f32(const float32_t *input, float32_t *output, int32_t size);

/**
 * @brief Elementwise activation.
 *
 * @param[in]  input     Pointer to the input samples.
 * @param[out] output    Pointer to the output samples.
 * @param[in]  size      Number of elements to process.
 * @param[in]  type      Activation selector.
 * @param[in]  act_param Extra activation parameter. Used for parameterized activations such as leaky ReLU.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 *
 * @note The RELU, RELU6 and LEAKY_RELU legs classify NaN on the integer bit pattern (#380 / #382), so a
 *       NaN input comes back as NaN at every optimization level on the gated toolchains, including the
 *       shipped -Ofast. This holds on both the scalar and the MVE (cortex-m55) build paths; the MVE
 *       RELU/RELU6 legs restore the NaN lanes that vmaxnmq/vminnmq suppress. The MVE TANH leg returns a
 *       NaN input unchanged and keeps the sign of zero, also decided on the bit pattern (#635). The scalar
 *       TANH leg returns NaN where there is no hardware floating point (__ARM_FP undefined, e.g. Cortex-M0),
 *       where it too classifies NaN on the bit pattern (quieting a signalling NaN), and elsewhere only in builds
 *       without -ffinite-math-only. SIGMOID and HARDSWISH are outside this contract; see the per-helper notes
 *       in Include/Internal/arm_nn_activation_flt.h.
 *
 * @note The HARDSWISH leg's scalar helper (arm_nn_hardswish_scalar_f32, serving every build that does
 *       not take the MVE float path -- no MVE float support, or MVE present but not used, e.g. under
 *       ARM_MATH_AUTOVECTORIZE) keeps the legacy separately rounded multiply-and-add gate and can
 *       differ by an ulp in the curved region from the standalone @ref arm_hard_swish_f32, whose gate
 *       is a correctly rounded fma; the mux's MVE helper (arm_nn_vhardswish_mve_f32) uses vfmaq and
 *       agrees with that kernel. Callers that need bit-exact, leg-agreeing hard swish -- or the
 *       documented NaN/Inf contract -- should call @ref arm_hard_swish_f32 directly.
 */
arm_cmsis_nn_status arm_nn_activation_f32(const float32_t *input,
                                          float32_t *output,
                                          int32_t size,
                                          arm_nn_activation_type_flt type,
                                          float32_t act_param);

/**
 * @brief Parametric ReLU for float32 data.
 *
 * Computes output = input >= 0 ? input : input * alpha, with alpha broadcast
 * onto the input (TensorFlow Lite semantics): each alpha dimension must equal
 * the matching input dimension or 1.
 *
 * With FPSCR.FZ clear, subnormal inputs, alphas and products are exact: the MVE path, whose arithmetic flushes them
 * whatever FPSCR.FZ holds, redoes such lanes on the scalar FPU (#873), so it matches the scalar path bit for bit,
 * NaN payloads aside, under either FPSCR.FZ with round-to-nearest (MVE always rounds to nearest; the scalar path
 * follows FPSCR.RMode). An ARM_MATH_AUTOVECTORIZE build runs the C loop instead, which the
 * compiler may vectorize into the flushing MVE instructions.
 *
 * @param[in]  input_dims   Input tensor dimensions. Must equal output_dims.
 * @param[in]  input        Pointer to the input tensor.
 * @param[in]  alpha_dims   Alpha tensor dimensions.
 * @param[in]  alpha        Pointer to the alpha (slope) tensor.
 * @param[in]  output_dims  Output tensor dimensions.
 * @param[out] output       Pointer to the output tensor.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_prelu_f32(const cmsis_nn_dims *input_dims,
                                  const float32_t *input,
                                  const cmsis_nn_dims *alpha_dims,
                                  const float32_t *alpha,
                                  const cmsis_nn_dims *output_dims,
                                  float32_t *output);

/**
 * @brief Hard swish activation for float32 data.
 *
 * Computes output[i] = input[i] * min(max(input[i] + 3, 0), 6) / 6 elementwise, evaluated as
 * x * clamp(fma(x, 1/6, 0.5), 0, 1) so the saturated regions are exact: x >= 3 returns x
 * bit-exactly and x <= -3 returns zero exactly (a negative zero, as IEEE negative * +0.0).
 * In the curved region -3 < x < 3 the gate is a correctly rounded fused multiply-add on both
 * build paths, so the scalar and MVE (cortex-m55) legs agree bit-exactly on every numeric normal
 * input. Two carve-outs, both rooted in Armv8.1-M MVE floating-point arithmetic using the
 * architecture's Standard FPSCR value -- DN=1 and FZ=1 hard-wired, FZ16 passed through (Arm v8-M
 * ARM, DDI 0553B.l, StandardFPSCRValue(), selected by the MVE FP pseudocode's
 * fpscr_controlled=FALSE): NaN lanes agree in NaN-ness but not necessarily in payload (forced DN
 * makes the MVE leg canonicalize payloads the scalar leg preserves), and the MVE leg flushes f32
 * subnormal operands and results to a signed zero regardless of FPSCR.FZ, where the scalar leg
 * with FZ clear keeps them. Both reference models (FVP Corstone-300 and QEMU mps3-an547) exhibit
 * the flush identically; it has not been executed on silicon, where the same architectural
 * behavior is required. Near the lower knot the absolute contract is the meaningful one: for x
 * just above -3 the output error is dominated by the gate constant's representation error,
 * bounded by |x^2 * (1/6f - 1/6)| ~ 4.5e-08 near x = -3 (e.g. nextafterf(-3, 0) returns
 * -7.45e-08 against a float64 -1.19e-07 -- millions of ulps of the tiny result, well inside the
 * 1e-6 absolute contract), and where the gate underflows to exactly zero the kernel returns -0.0
 * with unbounded relative error. In-place operation (output == input) is supported on both
 * legs; each element is read before it is written.
 *
 * @param[in]  input   Pointer to the input samples.
 * @param[out] output  Pointer to the output samples.
 * @param[in]  size    Number of elements to process. Must be at least 1.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 *
 * @note NaN propagates (TensorFlow Lite semantics): a NaN input element yields NaN at that output
 *       element at every optimization level, on the toolchains this project gates (see the Testing &
 *       Verification guide, docs/guides/verification.md), including the shipped -Ofast: propagation
 *       rides the final multiply x * gate -- a NaN x makes the product NaN whatever the gate resolved
 *       to -- rather than a compare-and-select that -ffinite-math-only could fold. Only the NaN-ness
 *       of the element is guaranteed, not a particular NaN payload. +Inf returns +Inf (the gate is 1).
 *       -Inf returns NaN, not the mathematical limit 0: the gate is 0 there and (-Inf) * 0 is NaN by
 *       IEEE 754, the same result TFLite's float hard-swish reference produces; special-casing -Inf
 *       would put a per-element select in the hot loop for an input no finite model produces. The
 *       scalar and MVE legs agree on the NaN-ness and on +/-Inf; NaN payload bits may differ
 *       between legs.
 */
arm_cmsis_nn_status arm_hard_swish_f32(const float32_t *input, float32_t *output, int32_t size);

/** @} */

/**
 * @addtogroup groupElementwise
 * @{
 */

/**
 * @brief Elementwise add with optional output clamp.
 *
 * NaN propagates through the clamp (TensorFlow Lite semantics): a quiet NaN in either input operand, or a
 * NaN produced by the arithmetic itself (such as Inf + (-Inf) for add), yields a NaN at that output
 * element. This holds at every optimization level, on the toolchains this project gates (see the Testing &
 * Verification guide, docs/guides/verification.md), including the shipped -Ofast
 * (CMSIS_OPTIMIZATION_LEVEL in the top-level CMakeLists.txt): the clamp classifies NaN on the integer bit
 * pattern of the value rather than with a floating-point compare, and the -ffinite-math-only that -Ofast
 * implies grants no license to fold integer arithmetic. Verified by host execution and by disassembly on
 * gated Arm GNU Toolchain 14.3.Rel1 (where the unguarded form demonstrably folds) and 13.x/15.x and armclang 6.23;
 * ATfE unexamined -- cross-toolchain on-target execution is #340's scope. See issues #333 and #334. Only
 * the NaN-ness of the element is guaranteed, not a particular NaN payload. Infinities that are not NaN
 * still clamp to the activation bounds (and pass through unchanged under the +/-INFINITY "no clamp"
 * idiom).
 *
 * @param[in]  input_1_vect        Pointer to the first input vector.
 * @param[in]  input_2_vect        Pointer to the second input vector.
 * @param[out] output              Pointer to the output vector.
 * @param[in]  out_activation_min  Minimum output clamp value.
 * @param[in]  out_activation_max  Maximum output clamp value.
 * @param[in]  block_size          Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_elementwise_add_f32(const float32_t *input_1_vect,
                                            const float32_t *input_2_vect,
                                            float32_t *output,
                                            float32_t out_activation_min,
                                            float32_t out_activation_max,
                                            int32_t block_size);

/**
 * @brief Elementwise subtract with optional output clamp.
 *
 * NaN propagates through the clamp (TensorFlow Lite semantics): a quiet NaN in either input operand, or a
 * NaN produced by the arithmetic itself (such as Inf - Inf for subtract), yields a NaN at that output
 * element. This holds at every optimization level, on the toolchains this project gates (see the Testing &
 * Verification guide, docs/guides/verification.md), including the shipped -Ofast
 * (CMSIS_OPTIMIZATION_LEVEL in the top-level CMakeLists.txt): the clamp classifies NaN on the integer bit
 * pattern of the value rather than with a floating-point compare, and the -ffinite-math-only that -Ofast
 * implies grants no license to fold integer arithmetic. Verified by host execution and by disassembly on
 * gated Arm GNU Toolchain 14.3.Rel1 (where the unguarded form demonstrably folds) and 13.x/15.x and armclang 6.23;
 * ATfE unexamined -- cross-toolchain on-target execution is #340's scope. See issues #333 and #334. Only
 * the NaN-ness of the element is guaranteed, not a particular NaN payload. Infinities that are not NaN
 * still clamp to the activation bounds (and pass through unchanged under the +/-INFINITY "no clamp"
 * idiom).
 *
 * @param[in]  input_1_vect        Pointer to the first input vector (minuend).
 * @param[in]  input_2_vect        Pointer to the second input vector (subtrahend).
 * @param[out] output              Pointer to the output vector.
 * @param[in]  out_activation_min  Minimum output clamp value.
 * @param[in]  out_activation_max  Maximum output clamp value.
 * @param[in]  block_size          Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_elementwise_sub_f32(const float32_t *input_1_vect,
                                            const float32_t *input_2_vect,
                                            float32_t *output,
                                            float32_t out_activation_min,
                                            float32_t out_activation_max,
                                            int32_t block_size);

/**
 * @brief Elementwise squared difference of contiguous FP32 vectors.
 *
 * Computes (input_1 - input_2) squared, rounding the subtraction to FP32 before
 * multiplication. No activation clamp, broadcasting or scratch is used. NaNs
 * propagate (payload unspecified); infinite differences yield positive infinity.
 * Overflow yields positive infinity under round-to-nearest. Scalar arithmetic
 * follows the active floating-point controls. MVE arithmetic uses
 * round-to-nearest and flushes FP32 subnormal operands and results regardless
 * of FPSCR (StandardFPSCRValue); with FPSCR.FZ clear, the MVE path redoes the
 * lanes whose square it flushed on the scalar FPU. At round-to-nearest the MVE
 * path therefore gives the scalar path's result with FZ set or clear,
 * subnormal squares included; under another rounding mode only redone lanes
 * follow it. With FZ clear, an in-place call checks every block, and a call
 * with a separate output that meets a nonzero difference below 2^-63 makes a
 * second, block-by-block pass. Automatic vectorization
 * (ARM_MATH_AUTOVECTORIZE) has no redo and may mix flushed vector lanes with
 * scalar tails; set scalar round-to-nearest and FZ=1 when consistent results
 * are required there. Equal finite operands produce positive zero.
 *
 * Buffers must be naturally aligned and hold block_size elements. Output may
 * exactly equal either input; other partial overlaps are unsupported. Null
 * pointers, nonpositive counts and byte counts above INT32_MAX are rejected
 * before writing output.
 *
 * @param[in] input_1_vect First input vector.
 * @param[in] input_2_vect Second input vector.
 * @param[out] output Output vector.
 * @param[in] block_size Number of elements (1..INT32_MAX / sizeof(float32_t)).
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_elementwise_squared_difference_f32(const float32_t *input_1_vect,
                                                           const float32_t *input_2_vect,
                                                           float32_t *output,
                                                           int32_t block_size);

/**
 * @brief Elementwise squared difference with NHWC broadcasting, without scratch or an activation clamp.
 *
 * Each axis must match or have extent 1 in one operand. At round-to-nearest, arithmetic follows
 * arm_elementwise_squared_difference_f32 on expanded inputs, including its floating-point mode requirements.
 * NaN payloads are unspecified. The output must be disjoint from both inputs.
 *
 * @param[in] input_1_data First contiguous NHWC input.
 * @param[in] input_1_dims First input shape.
 * @param[in] input_2_data Second contiguous NHWC input.
 * @param[in] input_2_dims Second input shape.
 * @param[out] output_data Contiguous NHWC output.
 * @param[in] output_dims Per-axis maximum of the input shapes.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for null pointers, nonpositive or
 * incompatible dimensions, an incorrect output shape, or an output larger than INT32_MAX bytes.
 * Nothing is written on error.
 */
arm_cmsis_nn_status arm_elementwise_squared_difference_broadcast_f32(const float32_t *input_1_data,
                                                                     const cmsis_nn_dims *input_1_dims,
                                                                     const float32_t *input_2_data,
                                                                     const cmsis_nn_dims *input_2_dims,
                                                                     float32_t *output_data,
                                                                     const cmsis_nn_dims *output_dims);

/**
 * @brief Elementwise absolute value.
 *
 * @param[in]  input       Pointer to the input vector.
 * @param[out] output      Pointer to the output vector.
 * @param[in]  block_size  Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_nn_abs_f32(const float32_t *input, float32_t *output, int32_t block_size);

/**
 * @brief Elementwise IEEE sign-bit negation.
 *
 * Toggles only the sign bit, preserving every other bit, including signaling/quiet
 * NaN payloads, subnormals and infinities. Positive and negative zero exchange.
 * No floating arithmetic or conversion is performed; FP flush/default-NaN modes
 * do not affect the result. Exact in-place use is supported; partial overlap is not.
 * Buffers must have natural element alignment and room for count elements.
 * A zero count writes nothing and accepts NULL data pointers. Negative counts,
 * byte counts above INT32_MAX, and NULL pointers for nonempty calls are rejected
 * before any output write. No scratch is needed.
 *
 * @param[in] input Input buffer.
 * @param[out] output Output buffer (may equal input).
 * @param[in] count Number of elements.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_nn_neg_f32(const float32_t *input, float32_t *output, int32_t count);

/**
 * @brief Fill a float32 vector with one value.
 *
 * Bit copy of @p value into every element (vector splat / plain stores), so a
 * NaN fill value lands bit-exact, sign and payload included. Not named
 * arm_fill_f32: CMSIS-DSP exports that symbol.
 *
 * @param[in]  value       Fill value.
 * @param[out] output      Pointer to the output vector.
 * @param[in]  block_size  Number of elements to write (0 is a no-op).
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` when @p block_size is negative or
 *         @p output is NULL with a non-zero @p block_size.
 */
arm_cmsis_nn_status arm_nn_fill_f32(float32_t value, float32_t *output, int32_t block_size);

/**
 * @brief Elementwise float32_t division: output = clamp(input_1 / input_2).
 * @param[in] input_1_vect Numerator, block_size elements.
 * @param[in] input_2_vect Denominator, block_size elements.
 * @param[out] output Result, block_size elements; exact in-place alias with either input is allowed.
 * @param[in] out_activation_min Lower activation bound (not NaN).
 * @param[in] out_activation_max Upper activation bound (not NaN, at least the lower bound).
 * @param[in] block_size Positive element count, at most INT32_MAX / sizeof(float32_t).
 * @return ARM_CMSIS_NN_ARG_ERROR for null data or invalid count; no output writes on error.
 * @return ARM_CMSIS_NN_SUCCESS otherwise. No scratch buffer is required.
 * @note Uses division, never a rounded reciprocal multiplication. FP32 arithmetic is used.
 *       Round-to-nearest and gradual underflow are required for reference parity. The caller owns the
 *       floating-point environment, valid storage and ordered activation bounds. NaNs propagate
 *       (payload unspecified); signed zeros and infinities follow IEEE division before clamping.
 *       Other partial overlaps are unsupported. MVE and DSP builds use scalar division.
 *       Clang/Armclang must compile the DIV source files with -fno-fast-math; both CMake
 *       manifests apply this automatically (Clang requires CMake >= 3.18). Pack/manual builds
 *       must supply that per-file option.
 */
arm_cmsis_nn_status arm_elementwise_div_f32(const float32_t *input_1_vect,
                                            const float32_t *input_2_vect,
                                            float32_t *output,
                                            float32_t out_activation_min,
                                            float32_t out_activation_max,
                                            int32_t block_size);

/**
 * @brief float32_t division with positive, contiguous NHWC broadcasting.
 * @param[in] input_1_data Numerator tensor.
 * @param[in] input_1_dims Numerator NHWC dimensions.
 * @param[in] input_2_data Denominator tensor.
 * @param[in] input_2_dims Denominator NHWC dimensions.
 * @param[out] output_data Output tensor, disjoint from both inputs and dimension structures.
 * @param[in] output_dims Output NHWC dimensions: the maximum input extent on each axis.
 * @param[in] out_activation_min Lower activation bound (not NaN).
 * @param[in] out_activation_max Upper activation bound (not NaN, at least the lower bound).
 * @return ARM_CMSIS_NN_ARG_ERROR for null pointers, nonpositive extents, incompatible shapes,
 *         or output element count exceeding INT32_MAX / sizeof(float32_t); no output writes on error.
 * @return ARM_CMSIS_NN_SUCCESS otherwise. Each pair of input extents must be equal or one must be 1.
 * @note No scratch or materialized broadcast is needed. Smaller ranks are left-padded with ones.
 *       Arithmetic and activation semantics match arm_elementwise_div_f32; the caller owns
 *       valid storage and ordered activation bounds. Dimension structures must remain unchanged.
 */
arm_cmsis_nn_status arm_elementwise_div_broadcast_f32(const float32_t *input_1_data,
                                                      const cmsis_nn_dims *input_1_dims,
                                                      const float32_t *input_2_data,
                                                      const cmsis_nn_dims *input_2_dims,
                                                      float32_t *output_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float32_t out_activation_min,
                                                      float32_t out_activation_max);

/**
 * @brief Elementwise multiply with optional output clamp.
 *
 * NaN propagates through the clamp (TensorFlow Lite semantics): a quiet NaN in either input operand, or a
 * NaN produced by the arithmetic itself (such as 0 * Inf for multiply), yields a NaN at that output
 * element. This holds at every optimization level, on the toolchains this project gates (see the Testing &
 * Verification guide, docs/guides/verification.md), including the shipped -Ofast
 * (CMSIS_OPTIMIZATION_LEVEL in the top-level CMakeLists.txt): the clamp classifies NaN on the integer bit
 * pattern of the value rather than with a floating-point compare, and the -ffinite-math-only that -Ofast
 * implies grants no license to fold integer arithmetic. Verified by host execution and by disassembly on
 * gated Arm GNU Toolchain 14.3.Rel1 (where the unguarded form demonstrably folds) and 13.x/15.x and armclang 6.23;
 * ATfE unexamined -- cross-toolchain on-target execution is #340's scope. See issues #333 and #334. Only
 * the NaN-ness of the element is guaranteed, not a particular NaN payload. Infinities that are not NaN
 * still clamp to the activation bounds (and pass through unchanged under the +/-INFINITY "no clamp"
 * idiom).
 *
 * @param[in]  input_1_vect        Pointer to the first input vector.
 * @param[in]  input_2_vect        Pointer to the second input vector.
 * @param[out] output              Pointer to the output vector.
 * @param[in]  out_activation_min  Minimum output clamp value.
 * @param[in]  out_activation_max  Maximum output clamp value.
 * @param[in]  block_size          Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_elementwise_mul_f32(const float32_t *input_1_vect,
                                            const float32_t *input_2_vect,
                                            float32_t *output,
                                            float32_t out_activation_min,
                                            float32_t out_activation_max,
                                            int32_t block_size);

/**
 * @ingroup StridedSlice
 * @brief Strided slice for float32 data (pure copy, TensorFlow Lite compatible).
 *
 * Reads element i of input axis a at begin_dims[a] + i * stride_dims[a], for i from 0 to output_dims[a] - 1, and
 * writes the elements contiguously in N, H, W, C order: output_dims->n * h * w * c elements in all. Every argument
 * is per input axis, in input axis order [N, H, W, C], after the caller pads a lower-rank slice to 4-D.
 *
 * output_dims holds the number of elements to read on each input axis. That is the output tensor's shape only when
 * no axis is removed: for an axis that TFLite's shrink_axis_mask removes, or any slice whose output rank is below
 * the input rank, pass 1 at that axis's position, not the output tensor's shape padded to 4-D. TFLM's
 * strided_slice::StridedSliceStartForAxis() and StridedSliceEndForAxis() give the per-axis begin and end the counts
 * follow from. Example: input [2, 3, 4] sliced x[:, 1, :] (shrink axis 1) is input_dims {1, 2, 3, 4}, begin_dims
 * {0, 0, 1, 0}, stride_dims {1, 1, 1, 1} and output_dims {1, 2, 1, 4}; the output tensor's padded shape
 * {1, 1, 2, 4} would read rows 1 and 2 of batch 0 instead, and still return ARM_CMSIS_NN_SUCCESS.
 *
 * Every visited index must lie inside input_dims, and the output buffer must hold the elements read; neither is
 * checked. An empty slice (a count of 0 on some axis) is rejected, so the caller skips it before the call.
 *
 * @param[in]  input_data   Pointer to input tensor.
 * @param[out] output_data  Pointer to output tensor.
 * @param[in]  input_dims   Input tensor dimensions, each at least 1.
 * @param[in]  begin_dims   Index of the first element read on each input axis.
 * @param[in]  stride_dims  Step between elements read on each input axis, nonzero; negative walks backwards.
 * @param[in]  output_dims  Number of elements to read on each input axis, each at least 1 (see above).
 * @return     ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, an input_dims or output_dims
 *             value is less than 1, or a stride_dims value is 0.
 */
arm_cmsis_nn_status arm_strided_slice_f32(const float32_t *input_data,
                                          float32_t *output_data,
                                          const cmsis_nn_dims *const input_dims,
                                          const cmsis_nn_dims *const begin_dims,
                                          const cmsis_nn_dims *const stride_dims,
                                          const cmsis_nn_dims *const output_dims);

/**
 * @brief Elementwise minimum with TensorFlow Lite NHWC broadcasting: each dimension of the two inputs must be
 *        equal or 1, and @p output_dims must be their broadcast shape.
 *
 * The result for a tie between zeros of opposite sign, and for any non-finite input, is unspecified. The Helium
 * leg is VMAXNM / VMINNM, which implement IEEE maxNum / minNum: they break a zero tie by sign - maximum returns
 * +0.0, minimum returns -0.0 - and they suppress NaN, returning the non-NaN operand and a default quiet NaN when
 * both operands are NaN. The scalar leg breaks the tie by operand position instead, and which position wins is
 * not fixed either: the shipped -Ofast (CMSIS_OPTIMIZATION_LEVEL in the top-level CMakeLists.txt) implies
 * -fno-signed-zeros and -ffinite-math-only, which license the compiler to answer a zero tie or a NaN either way,
 * and the answer measurably differs between build targets, between optimization levels, and between the
 * contiguous and the broadcast-scalar loop of the same build. Both zero answers compare equal to zero, so the
 * difference is invisible to anything that is not bit-exact; a caller that cares about the sign of a zero, or
 * about NaN, must screen its inputs rather than rely on either leg. See issue #316, and #333 for the same
 * -ffinite-math-only caveat on the elementwise family.
 *
 * @param[in]     ctx          Function context. Unused; may be NULL.
 * @param[in]     input_1_data Input 1, NHWC, sized by @p input_1_dims.
 * @param[in]     input_1_dims Dimensions of input 1.
 * @param[in]     input_2_data Input 2, NHWC, sized by @p input_2_dims.
 * @param[in]     input_2_dims Dimensions of input 2.
 * @param[out]    output_data  Output, NHWC, sized by @p output_dims.
 * @param[in]     output_dims  Broadcast output dimensions.
 *
 * @return ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is not
 *         positive, the shapes are not broadcast-compatible, or the output shape is not their broadcast shape.
 *         @p ctx is unused and may be NULL.
 */
arm_cmsis_nn_status arm_minimum_f32(const cmsis_nn_context *ctx,
                                    const float32_t *input_1_data,
                                    const cmsis_nn_dims *input_1_dims,
                                    const float32_t *input_2_data,
                                    const cmsis_nn_dims *input_2_dims,
                                    float32_t *output_data,
                                    const cmsis_nn_dims *output_dims);

/**
 * @brief Elementwise maximum with TensorFlow Lite NHWC broadcasting: each dimension of the two inputs must be
 *        equal or 1, and @p output_dims must be their broadcast shape.
 *
 * The result for a tie between zeros of opposite sign, and for any non-finite input, is unspecified. The Helium
 * leg is VMAXNM / VMINNM, which implement IEEE maxNum / minNum: they break a zero tie by sign - maximum returns
 * +0.0, minimum returns -0.0 - and they suppress NaN, returning the non-NaN operand and a default quiet NaN when
 * both operands are NaN. The scalar leg breaks the tie by operand position instead, and which position wins is
 * not fixed either: the shipped -Ofast (CMSIS_OPTIMIZATION_LEVEL in the top-level CMakeLists.txt) implies
 * -fno-signed-zeros and -ffinite-math-only, which license the compiler to answer a zero tie or a NaN either way,
 * and the answer measurably differs between build targets, between optimization levels, and between the
 * contiguous and the broadcast-scalar loop of the same build. Both zero answers compare equal to zero, so the
 * difference is invisible to anything that is not bit-exact; a caller that cares about the sign of a zero, or
 * about NaN, must screen its inputs rather than rely on either leg. See issue #316, and #333 for the same
 * -ffinite-math-only caveat on the elementwise family.
 *
 * @param[in]     ctx          Function context. Unused; may be NULL.
 * @param[in]     input_1_data Input 1, NHWC, sized by @p input_1_dims.
 * @param[in]     input_1_dims Dimensions of input 1.
 * @param[in]     input_2_data Input 2, NHWC, sized by @p input_2_dims.
 * @param[in]     input_2_dims Dimensions of input 2.
 * @param[out]    output_data  Output, NHWC, sized by @p output_dims.
 * @param[in]     output_dims  Broadcast output dimensions.
 *
 * @return ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is not
 *         positive, the shapes are not broadcast-compatible, or the output shape is not their broadcast shape.
 *         @p ctx is unused and may be NULL.
 */
arm_cmsis_nn_status arm_maximum_f32(const cmsis_nn_context *ctx,
                                    const float32_t *input_1_data,
                                    const cmsis_nn_dims *input_1_dims,
                                    const float32_t *input_2_data,
                                    const cmsis_nn_dims *input_2_dims,
                                    float32_t *output_data,
                                    const cmsis_nn_dims *output_dims);

/**
 * @brief Elementwise subtract with TensorFlow Lite NHWC broadcasting and an output clamp.
 *
 * Broadcasting follows the NumPy / TensorFlow Lite rule per dimension: each of n, h, w and c of the two inputs
 * must be equal or 1, a dimension of 1 is repeated along that axis, and @p output_dims must be the elementwise
 * maximum of the two input shapes. A dimension of 0 or less is rejected.
 *
 * Numerics are those of arm_elementwise_sub_f32 applied to the materialised broadcast operands: identical
 * arithmetic and clamp on every path, so on the shipped Cortex-M legs (M4, M55) the output is bit-identical to
 * that kernel, NaN payload aside, and its NaN contract holds here unchanged -- a NaN in either operand, or one
 * produced by the arithmetic, propagates through the clamp at every optimization level, while non-NaN
 * infinities clamp to the bounds. On other hosts built with -fno-signed-zeros the sign of a zero that ties
 * with a zero clamp bound is compiler-licensed and may differ between this walk and the flat loop. The bounds
 * must be ordered and non-NaN. When input 1 is the broadcast scalar the result is computed as
 * `scalar - element`, not as the negation of `element - scalar`, which differs at a zero result; whether the
 * sign of a zero survives is then subject to the same -fno-signed-zeros license the shipped -Ofast grants the
 * compiler on the flat kernels.
 *
 * @param[in]  input_1_data        Minuend, NHWC, sized by @p input_1_dims.
 * @param[in]  input_1_dims        Dimensions of input 1.
 * @param[in]  input_2_data        Subtrahend, NHWC, sized by @p input_2_dims.
 * @param[in]  input_2_dims        Dimensions of input 2.
 * @param[out] output_data         Output, NHWC, sized by @p output_dims.
 * @param[in]  output_dims         Broadcast output dimensions.
 * @param[in]  out_activation_min  Minimum output clamp value.
 * @param[in]  out_activation_max  Maximum output clamp value.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, or `ARM_CMSIS_NN_ARG_ERROR` when a pointer is NULL, a dimension
 *         is not positive, the shapes are not broadcast-compatible, or the output shape is not their broadcast
 *         shape. Nothing is written on error.
 */
arm_cmsis_nn_status arm_elementwise_sub_broadcast_f32(const float32_t *input_1_data,
                                                      const cmsis_nn_dims *input_1_dims,
                                                      const float32_t *input_2_data,
                                                      const cmsis_nn_dims *input_2_dims,
                                                      float32_t *output_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float32_t out_activation_min,
                                                      float32_t out_activation_max);

/**
 * @brief Elementwise add with TensorFlow Lite NHWC broadcasting and an output clamp.
 *
 * Broadcast rules, argument checking and return values as for arm_elementwise_sub_broadcast_f32; numerics
 * are those of arm_elementwise_add_f32 on the materialised broadcast operands, including its NaN contract.
 *
 * @param[in]  input_1_data        First input, NHWC, sized by @p input_1_dims.
 * @param[in]  input_1_dims        Dimensions of input 1.
 * @param[in]  input_2_data        Second input, NHWC, sized by @p input_2_dims.
 * @param[in]  input_2_dims        Dimensions of input 2.
 * @param[out] output_data         Output, NHWC, sized by @p output_dims.
 * @param[in]  output_dims         Broadcast output dimensions.
 * @param[in]  out_activation_min  Minimum output clamp value.
 * @param[in]  out_activation_max  Maximum output clamp value.
 */
arm_cmsis_nn_status arm_elementwise_add_broadcast_f32(const float32_t *input_1_data,
                                                      const cmsis_nn_dims *input_1_dims,
                                                      const float32_t *input_2_data,
                                                      const cmsis_nn_dims *input_2_dims,
                                                      float32_t *output_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float32_t out_activation_min,
                                                      float32_t out_activation_max);

/**
 * @brief Elementwise multiply with TensorFlow Lite NHWC broadcasting and an output clamp.
 *
 * Broadcast rules, argument checking and return values as for arm_elementwise_sub_broadcast_f32; numerics
 * are those of arm_elementwise_mul_f32 on the materialised broadcast operands, including its NaN contract.
 *
 * @param[in]  input_1_data        First input, NHWC, sized by @p input_1_dims.
 * @param[in]  input_1_dims        Dimensions of input 1.
 * @param[in]  input_2_data        Second input, NHWC, sized by @p input_2_dims.
 * @param[in]  input_2_dims        Dimensions of input 2.
 * @param[out] output_data         Output, NHWC, sized by @p output_dims.
 * @param[in]  output_dims         Broadcast output dimensions.
 * @param[in]  out_activation_min  Minimum output clamp value.
 * @param[in]  out_activation_max  Maximum output clamp value.
 */
arm_cmsis_nn_status arm_elementwise_mul_broadcast_f32(const float32_t *input_1_data,
                                                      const cmsis_nn_dims *input_1_dims,
                                                      const float32_t *input_2_data,
                                                      const cmsis_nn_dims *input_2_dims,
                                                      float32_t *output_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float32_t out_activation_min,
                                                      float32_t out_activation_max);

/**
 * @brief Elementwise square root.
 *
 * The value path is scalar on every toolchain, because Helium has no vector square
 * root. armclang and ATfE do vectorize the surrounding special-value classification;
 * the results are bit-identical to the GCC scalar build, verified by executing both
 * toolchains' objects (#295). Normal positive inputs evaluate `sqrtf(x)`, which IEEE
 * 754 makes correctly rounded, so results are bit-exact to a float64 reference.
 * Subnormal inputs follow FPSCR.FZ: where flush-to-zero is set - the Corstone-300 FVP
 * default, and any host binary linked at -Ofast, where crtfastmath sets DAZ and FTZ -
 * a subnormal input reads as zero and the result is +0. The float16 pair is immune,
 * because it widens to a normal float32 first. Special values are decided on the bit
 * pattern and returned as literals, independent of -ffinite-math-only and FPSCR.DN:
 * +0 -> +0, -0 -> -0, +Inf -> +Inf, negative (including -Inf) -> quiet NaN
 * 0x7FC00000, NaN -> the same NaN with the quiet bit set (sign and payload kept).
 *
 * @param[in]  input       Pointer to the input vector.
 * @param[out] output      Pointer to the output vector; may alias @p input.
 * @param[in]  block_size  Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_nn_sqrt_f32(const float32_t *input, float32_t *output, int32_t block_size);

/**
 * @brief Elementwise exponential, `exp(x)`: the LiteRT `EXP` builtin on a float32 tensor.
 *
 * The scalar body, `arm_nn_exp_scalar_f32` in `Internal/arm_nn_exp_flt.h`, is a Cody-Waite
 * reduction `x = n ln2 + r` and a degree-6 minimax polynomial in `r` evaluated in `fmaf`,
 * scaled by `2^n` through the exponent bits. Its bits do not depend on the optimisation
 * level or on contraction: every classification is an integer compare on the input's bit
 * pattern, every step of the reduction and the polynomial is one explicit `fmaf`, and the
 * scaling is an integer add to the exponent field followed by one float multiply, which
 * leaves no float operation to reassociate. Built with Apple clang 21 for arm64 at `-O2`
 * and at `-O3 -ffast-math`, the body returns the same bits on all 2^32 inputs. On every
 * build that runs it, test_arm_nn_exp_f32 holds the body on 2 183 inputs to the bits
 * `generate_exp_flt_data.py` computes from the body's operations in exact arithmetic.
 *
 * Value path per leg: under `ARM_MATH_MVEF && !ARM_MATH_AUTOVECTORIZE` a Helium body,
 * `arm_nn_exp_mve_f32`, runs the same operations four lanes at a time, tail-predicated,
 * and is bit-identical to the scalar body on every input whose scalar result is not
 * subnormal; every other build runs the scalar body. test_arm_nn_exp_f32 compares the two
 * bit for bit on 3 373 772 bit patterns: every 4 099th of the 2^32, and every one of
 * `[-104, -87]` and `[88, 88.75]`.
 *
 * Accuracy: `|y - exp(x)| <= 2^-149 + 2.5e-7 * exp(x)` against a float64 exponential, the
 * bound test_arm_nn_exp_f32 holds. Measured for the scalar body on the host over all
 * 4 278 190 082 non-NaN float32 inputs, against libm's `exp` of the input widened to
 * double, with the worst inputs confirmed in the 60-digit decimal arithmetic of
 * `generate_exp_flt_data.py`:
 * - a normal result is at most 1.088026 ulp from `exp(x)`, at `x = 0x40A66AB3` (5.20052481);
 * - a subnormal result is at most 0.928864 of a step of `2^-149` from `exp(x)`, at
 *   `x = 0xC2AF5C3C` (-87.6801453);
 * - every finite result, `+0` included, is within the bound, using at most 0.501035 of it
 *   (at `x = 0xC2CFF0A5`, -103.970009, the first input that returns `+0`);
 * - every `+Inf` is at an input whose `exp(x)` is at or above `2^128 - 2^103`, so `+Inf` is
 *   the float32 rounding of it.
 * The figures hold for both builds above, whose results are identical, and on the Helium leg
 * wherever its result equals the scalar body's.
 *
 * Results by input:
 * - NaN: the same NaN with the quiet bit set, sign and payload kept.
 * - `x < -103.97f`, `-Inf` included: `+0`.
 * - `x > 88.7228317f`, `+Inf` included: `+Inf`. `0x42B17217` is the largest input with a
 *   finite result.
 * - `+0` and `-0`: exactly `1.0f`. A subnormal input gives `1.0f` too, on every leg.
 * - `-103.97f <= x < -87.3366f` (bits `0xC2CFF0A4` down to `0xC2AEAC50`, 2 180 181
 *   inputs): on the scalar leg a subnormal result, below `2^-126`, rounded once, which
 *   follows FPSCR.FZ: with FZ set (as the Apollo510 Lite and Apollo330M Plus images
 *   start) it is `+0`. On the Helium leg it is `+0` whatever FZ holds, because Helium
 *   flushes subnormal results.
 *
 * FPSCR: the rounding mode is neither set nor read, and the results above are at
 * round-to-nearest; on the scalar leg FZ flushes subnormal results as stated, and a
 * subnormal input reads as zero, whose result is the same `1.0f`; the Helium leg
 * flushes regardless of FZ; DN changes nothing on either leg, because NaN results are
 * built from the input's bits. The cumulative exception flags are not part of the
 * contract: an exponential raises inexact, overflow and underflow by nature.
 *
 * No scratch, no state: the call reads @p input and writes @p output only.
 *
 * @param[in]  input       Pointer to the input vector.
 * @param[out] output      Pointer to the output vector; may alias @p input.
 * @param[in]  block_size  Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, or `ARM_CMSIS_NN_ARG_ERROR` without writing
 *         @p output when @p input or @p output is NULL or @p block_size is below 1.
 */
arm_cmsis_nn_status arm_nn_exp_f32(const float32_t *input, float32_t *output, int32_t block_size);

/**
 * @brief Elementwise reciprocal square root, `1 / sqrt(x)`.
 *
 * Same value path as arm_nn_sqrt_f32, including its FPSCR.FZ behaviour on subnormal
 * inputs, where the result is +Inf. Normal positive inputs evaluate `1.0f / sqrtf(x)`
 * in float32: two IEEE roundings, so the result is within 1 ulp of the correctly
 * rounded value (measured against a float64 reference; `x = 4^k` is exact). Special
 * values are decided on the bit pattern and returned as literals: +0 -> +Inf,
 * -0 -> -Inf, +Inf -> +0, negative (including -Inf) -> quiet NaN 0x7FC00000,
 * NaN -> the same NaN with the quiet bit set (sign and payload kept).
 *
 * @param[in]  input       Pointer to the input vector.
 * @param[out] output      Pointer to the output vector; may alias @p input.
 * @param[in]  block_size  Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_rsqrt_f32(const float32_t *input, float32_t *output, int32_t block_size);

/** @} */

/**
 * @addtogroup FC
 * @{
 */

/**
 * @brief Fully connected layer, NHWC layout.
 *
 * @param[in]     ctx         Function context. Unused; may be NULL.
 * @param[in]     fc_params   Fully connected parameters and activation clamp.
 * @param[in]     input_dims  Input tensor dimensions.
 * @param[in]     input       Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions.
 * @param[in]     kernel      Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions.
 * @param[in]     bias        Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions.
 * @param[out]    output      Pointer to the output tensor data.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): the layer runs arm_nn_mat_mult_nt_t_f32, or
 *       arm_nn_mat_mult_nt_n_packed_f32 for `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED` weights (for float16, their `_f16`
 *       and `_f16_acc16` twins), whose clamp passes a NaN accumulator through on every leg: a NaN input, weight
 *       or bias, or an inf * 0 or inf - inf in the dot product, yields NaN at that output. Only the NaN-ness is
 *       guaranteed, not the payload (Helium arithmetic returns the default NaN). An infinite accumulator saturates
 *       to the activation bounds.
 *
 * @note Contraction (float32, `ARM_NN_WEIGHT_FORMAT_STANDARD` weights): whether an output is bit for bit the
 *       product of its one weight row depends on the leg and on the compiler's contraction of `a * b + c`; under
 *       GCC on the scalar leg it is, and the contraction note of arm_nn_mat_mult_nt_t_f32 states the rest.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_fully_connected_nhwc_f32(const cmsis_nn_context *ctx,
                                                 const cmsis_nn_fc_params_f32 *fc_params,
                                                 const cmsis_nn_dims *input_dims,
                                                 const float32_t *input,
                                                 const cmsis_nn_dims *filter_dims,
                                                 const float32_t *kernel,
                                                 const cmsis_nn_dims *bias_dims,
                                                 const float32_t *bias,
                                                 const cmsis_nn_dims *output_dims,
                                                 float32_t *output);

/**
 * @brief Fully connected layer, dispatch by layout.
 *
 * @param[in]     ctx         Function context. Unused; may be NULL.
 * @param[in]     fc_params   Fully connected parameters and activation clamp.
 * @param[in]     input_dims  Input tensor dimensions.
 * @param[in]     input       Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions.
 * @param[in]     kernel      Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions.
 * @param[in]     bias        Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions.
 * @param[out]    output      Pointer to the output tensor data.
 * @param[in]     layout      Tensor layout selector. Current float APIs require `ARM_NN_LAYOUT_NHWC`.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): the layer runs arm_nn_mat_mult_nt_t_f32, or
 *       arm_nn_mat_mult_nt_n_packed_f32 for `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED` weights (for float16, their `_f16`
 *       and `_f16_acc16` twins), whose clamp passes a NaN accumulator through on every leg: a NaN input, weight
 *       or bias, or an inf * 0 or inf - inf in the dot product, yields NaN at that output. Only the NaN-ness is
 *       guaranteed, not the payload (Helium arithmetic returns the default NaN). An infinite accumulator saturates
 *       to the activation bounds.
 *
 * @note Contraction (float32, `ARM_NN_WEIGHT_FORMAT_STANDARD` weights): whether an output is bit for bit the
 *       product of its one weight row depends on the leg and on the compiler's contraction of `a * b + c`; under
 *       GCC on the scalar leg it is, and the contraction note of arm_nn_mat_mult_nt_t_f32 states the rest.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_fully_connected_f32(const cmsis_nn_context *ctx,
                                            const cmsis_nn_fc_params_f32 *fc_params,
                                            const cmsis_nn_dims *input_dims,
                                            const float32_t *input,
                                            const cmsis_nn_dims *filter_dims,
                                            const float32_t *kernel,
                                            const cmsis_nn_dims *bias_dims,
                                            const float32_t *bias,
                                            const cmsis_nn_dims *output_dims,
                                            float32_t *output,
                                            arm_nn_tensor_layout layout);

/**
 * @brief Get the temporary buffer size required by the fully connected layer.
 *
 * @param[in] fc_params   Fully connected parameters.
 * @param[in] input_dims  Input tensor dimensions.
 * @param[in] filter_dims Filter tensor dimensions.
 * @param[in] output_dims Output tensor dimensions.
 * @param[in] layout      Tensor layout selector.
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_fully_connected_f32_get_buffer_size(const cmsis_nn_fc_params_f32 *fc_params,
                                                const cmsis_nn_dims *input_dims,
                                                const cmsis_nn_dims *filter_dims,
                                                const cmsis_nn_dims *output_dims,
                                                arm_nn_tensor_layout layout);

/** @} */

/**
 * @addtogroup NNSupport
 * @{
 */

/**
 * @brief Transpose a floating-point tensor.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     params      Transpose parameters, including permutation and layout information. num_dims must be in
 *                            [1, 4] and perm must be a bijection over [0, num_dims - 1].
 * @param[in]     input_dims  Input tensor dimensions.
 * @param[in]     input       Pointer to the input tensor data.
 * @param[in]     output_dims Output tensor dimensions. The first params->num_dims fields, taken in the order
 *                            [N, H, W, C], must satisfy output[i] == input[perm[i]]; the function returns
 *                            `ARM_CMSIS_NN_ARG_ERROR` and writes nothing if they do not.
 * @param[out]    output      Pointer to the output tensor data.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_transpose_f32(const cmsis_nn_context *ctx,
                                      const cmsis_nn_transpose_params_f32 *params,
                                      const cmsis_nn_dims *input_dims,
                                      const float32_t *input,
                                      const cmsis_nn_dims *output_dims,
                                      float32_t *output);

/**
 * @brief Concatenate tensors along the X axis.
 *
 * Call once per input tensor: @p offset_x selects where the input is stored along the X axis of the
 * output tensor and must be advanced by @p input_x after each call. The output tensor must have the
 * same height, channels and batch size as every input tensor.
 *
 * @param[in]  input    Pointer to the input tensor. Must not overlap the output tensor.
 * @param[in]  input_x  Width of the input tensor.
 * @param[in]  input_y  Height of the input tensor.
 * @param[in]  input_z  Channels in the input tensor.
 * @param[in]  input_w  Batch size in the input tensor.
 * @param[out] output   Pointer to the output tensor.
 * @param[in]  output_x Width of the output tensor.
 * @param[in]  offset_x Offset on the X axis at which the input tensor is stored. Must be less than @p output_x.
 */
void arm_concatenation_f32_x(const float32_t *input,
                             int32_t input_x,
                             int32_t input_y,
                             int32_t input_z,
                             int32_t input_w,
                             float32_t *output,
                             int32_t output_x,
                             uint32_t offset_x);

/**
 * @brief Concatenate tensors along the Y axis.
 *
 * Call once per input tensor: @p offset_y selects where the input is stored along the Y axis of the
 * output tensor and must be advanced by @p input_y after each call. The output tensor must have the
 * same width, channels and batch size as every input tensor.
 *
 * @param[in]  input    Pointer to the input tensor. Must not overlap the output tensor.
 * @param[in]  input_x  Width of the input tensor.
 * @param[in]  input_y  Height of the input tensor.
 * @param[in]  input_z  Channels in the input tensor.
 * @param[in]  input_w  Batch size in the input tensor.
 * @param[out] output   Pointer to the output tensor.
 * @param[in]  output_y Height of the output tensor.
 * @param[in]  offset_y Offset on the Y axis at which the input tensor is stored. Must be less than @p output_y.
 */
void arm_concatenation_f32_y(const float32_t *input,
                             int32_t input_x,
                             int32_t input_y,
                             int32_t input_z,
                             int32_t input_w,
                             float32_t *output,
                             int32_t output_y,
                             uint32_t offset_y);

/**
 * @brief Concatenate tensors along the Z axis.
 *
 * Call once per input tensor: @p offset_z selects where the input is stored along the Z axis of the
 * output tensor and must be advanced by @p input_z after each call. The output tensor must have the
 * same width, height and batch size as every input tensor.
 *
 * @param[in]  input    Pointer to the input tensor. Must not overlap the output tensor.
 * @param[in]  input_x  Width of the input tensor.
 * @param[in]  input_y  Height of the input tensor.
 * @param[in]  input_z  Channels in the input tensor.
 * @param[in]  input_w  Batch size in the input tensor.
 * @param[out] output   Pointer to the output tensor.
 * @param[in]  output_z Channels in the output tensor.
 * @param[in]  offset_z Offset on the Z axis at which the input tensor is stored. Must be less than @p output_z.
 */
void arm_concatenation_f32_z(const float32_t *input,
                             int32_t input_x,
                             int32_t input_y,
                             int32_t input_z,
                             int32_t input_w,
                             float32_t *output,
                             int32_t output_z,
                             uint32_t offset_z);

/**
 * @brief Concatenate tensors along the W axis.
 *
 * Call once per input tensor: @p offset_w selects where the input is stored along the W axis of the
 * output tensor and must be advanced by @p input_w after each call. The output tensor must have the
 * same width, height and channels as every input tensor.
 *
 * @param[in]  input    Pointer to the input tensor. Must not overlap the output tensor.
 * @param[in]  input_x  Width of the input tensor.
 * @param[in]  input_y  Height of the input tensor.
 * @param[in]  input_z  Channels in the input tensor.
 * @param[in]  input_w  Batch size in the input tensor.
 * @param[out] output   Pointer to the output tensor.
 * @param[in]  offset_w Offset on the W axis at which the input tensor is stored.
 */
void arm_concatenation_f32_w(const float32_t *input,
                             int32_t input_x,
                             int32_t input_y,
                             int32_t input_z,
                             int32_t input_w,
                             float32_t *output,
                             uint32_t offset_w);

/**
 * @brief Concatenate float32 tensors of any rank along one axis.
 *
 * Rank-agnostic sibling of the 4-D per-axis arm_concatenation_f32_{x,y,z,w} entry points: all inputs at
 * once, any rank, any axis. Bit copy, NaN/Inf/-0/subnormal payloads preserved. Input @p s has the output
 * shape with @p output_shape[axis] replaced by @p axis_sizes[s]; the inputs are laid down in order along
 * the axis. Inputs must not overlap the output. A dimension of 0 is accepted and copies nothing.
 *
 * @param[in]  input_data   Array of @p num_inputs pointers to the flattened (row-major) inputs.
 * @param[in]  num_inputs   Number of inputs (>= 1).
 * @param[in]  axis_sizes   Array of length @p num_inputs: each input's extent along @p axis.
 * @param[in]  output_dims  Number of dimensions in @p output_shape (>= 1).
 * @param[in]  output_shape Output shape; @p output_shape[axis] must equal the sum of @p axis_sizes.
 * @param[in]  axis         Axis to concatenate along (0 <= axis < output_dims).
 * @param[out] output_data  Pointer to the flattened output.
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` (output untouched) on an invalid rank,
 *         axis, shape entry, size entry, size sum, NULL pointer or an element count above INT32_MAX.
 */
arm_cmsis_nn_status arm_concatenation_f32(const float32_t *const *input_data,
                                          int32_t num_inputs,
                                          const int32_t *axis_sizes,
                                          int32_t output_dims,
                                          const int32_t *output_shape,
                                          int32_t axis,
                                          float32_t *output_data);

/**
 * @brief Split a float32 tensor of any rank into several tensors along one axis.
 *
 * Inverse of arm_concatenation_f32; per-split lengths also cover SPLIT_V. Output @p s has the input
 * shape with @p input_shape[axis] replaced by @p split_dims[s]. Bit copy, NaN/Inf/-0/subnormal payloads
 * preserved. Outputs must not overlap the input. A dimension of 0 is accepted and copies nothing.
 *
 * @param[in]  input_data   Pointer to the flattened (row-major) input.
 * @param[in]  input_dims   Number of dimensions in @p input_shape (>= 1).
 * @param[in]  input_shape  Input shape; @p input_shape[axis] must equal the sum of @p split_dims.
 * @param[in]  axis         Axis to split along (0 <= axis < input_dims).
 * @param[in]  num_splits   Number of outputs (>= 1).
 * @param[in]  split_dims   Array of length @p num_splits: each output's extent along @p axis.
 * @param[out] output_data  Array of @p num_splits pointers to the flattened outputs.
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` (outputs untouched) on an invalid rank,
 *         axis, shape entry, split entry, split sum, NULL pointer or an element count above INT32_MAX.
 */
arm_cmsis_nn_status arm_split_f32(const float32_t *input_data,
                                  int32_t input_dims,
                                  const int32_t *input_shape,
                                  int32_t axis,
                                  int32_t num_splits,
                                  const int32_t *split_dims,
                                  float32_t *const *output_data);

/**
 * @brief Stack float32 tensors of equal shape along a new axis (TFLite PACK).
 *
 * The output shape is @p input_shape with @p num_inputs inserted at @p axis; input @p s lands at index
 * @p s of that axis. Bit copy, NaN/Inf/-0/subnormal payloads preserved. Inputs must not overlap the
 * output. Rank-0 inputs (@p input_dims == 0, @p axis == 0) stack into a vector.
 *
 * @param[in]  input_data   Array of @p num_inputs pointers to the flattened (row-major) inputs.
 * @param[in]  num_inputs   Number of inputs (>= 1).
 * @param[in]  input_dims   Number of dimensions of each input (>= 0).
 * @param[in]  input_shape  Shape shared by every input (may be NULL when @p input_dims is 0).
 * @param[in]  axis         Position of the new axis in the output (0 <= axis <= input_dims).
 * @param[out] output_data  Pointer to the flattened output.
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` (output untouched) on an invalid rank,
 *         axis, shape entry, NULL pointer or an element count above INT32_MAX.
 */
arm_cmsis_nn_status arm_pack_f32(const float32_t *const *input_data,
                                 int32_t num_inputs,
                                 int32_t input_dims,
                                 const int32_t *input_shape,
                                 int32_t axis,
                                 float32_t *output_data);

/**
 * @brief Unstack a float32 tensor along one axis into @p input_shape[axis] tensors (TFLite UNPACK).
 *
 * Inverse of arm_pack_f32: output @p s is the input with the axis fixed at index @p s and removed
 * from the shape. Bit copy, NaN/Inf/-0/subnormal payloads preserved. Outputs must not overlap the
 * input.
 *
 * @param[in]  input_data   Pointer to the flattened (row-major) input.
 * @param[in]  input_dims   Number of dimensions in @p input_shape (>= 1).
 * @param[in]  input_shape  Input shape; @p input_shape[axis] (>= 1) is the number of outputs.
 * @param[in]  axis         Axis to unstack (0 <= axis < input_dims).
 * @param[out] output_data  Array of @p input_shape[axis] pointers to the flattened outputs.
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` (outputs untouched) on an invalid rank,
 *         axis, shape entry, a zero-extent unstack axis (no outputs to produce), NULL pointer or an
 *         element count above INT32_MAX.
 */
arm_cmsis_nn_status arm_unpack_f32(const float32_t *input_data,
                                   int32_t input_dims,
                                   const int32_t *input_shape,
                                   int32_t axis,
                                   float32_t *const *output_data);

/** @} */

/**
 * @addtogroup Pad
 * @{
 */

/**
 * @brief Pad a tensor with a constant value.
 *
 * @param[in]  input      Pointer to the input tensor data.
 * @param[out] output     Pointer to the output tensor data, sized by @p input_size plus @p pre_pad and @p post_pad
 *                        in every dimension.
 * @param[in]  pad_value  Value to pad with.
 * @param[in]  input_size Input tensor dimensions.
 * @param[in]  pre_pad    Padding to apply before the data in each dimension.
 * @param[in]  post_pad   Padding to apply after the data in each dimension.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, or `ARM_CMSIS_NN_ARG_ERROR` when a pointer is NULL or a padded
 *         output dimension is not positive.
 */
arm_cmsis_nn_status arm_pad_f32(const float32_t *input,
                                float32_t *output,
                                float32_t pad_value,
                                const cmsis_nn_dims *input_size,
                                const cmsis_nn_dims *pre_pad,
                                const cmsis_nn_dims *post_pad);

/** @} */

/**
 * @addtogroup NNSupport
 * @{
 */

/**
 * @brief Apply batch normalization.
 *
 * Computes `output = input * scale[c] + bias[c]` for every element of channel `c`, with @p scale and @p bias
 * holding the pre-folded per-channel factors.
 *
 * @param[in]  input      Pointer to the input tensor data. Format: [N, H, W, C].
 * @param[out] output     Pointer to the output tensor data, same shape as @p input.
 * @param[in]  scale      Per-channel scale, `input_dims->c` values.
 * @param[in]  bias       Per-channel bias, `input_dims->c` values.
 * @param[in]  input_dims Input tensor dimensions. Every dimension must be positive.
 * @param[in]  layout     Tensor layout selector. Must be `ARM_NN_LAYOUT_NHWC`.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_batch_norm_f32(const float32_t *input,
                                       float32_t *output,
                                       const float32_t *scale,
                                       const float32_t *bias,
                                       const cmsis_nn_dims *input_dims,
                                       arm_nn_tensor_layout layout);

/**
 * @brief Reshape by copying data without changing element order.
 *
 * @param[in]  input      Pointer to the input tensor data.
 * @param[out] output     Pointer to the output tensor data. Nothing is copied when it aliases @p input.
 * @param[in]  total_size Number of elements to copy.
 */
void arm_reshape_f32(const float32_t *input, float32_t *output, uint32_t total_size);

/** @} */

/**
 * @addtogroup Reshape
 * @{
 */

/**
 * @ingroup Reshape
 * @brief Bilinear resize of a float32 NHWC tensor with FP32 interpolation.
 * @param[in] resize_params Default, aligned-corners or half-pixel coordinates. The two flags are mutually exclusive.
 * @param[in] input_dims Positive input N,H,W,C. Total byte count must fit INT32_MAX.
 * @param[in] input_data Input tensor, disjoint from output_data.
 * @param[in] output_dims Positive output N,H,W,C with matching N and C. Total byte count must fit INT32_MAX.
 * @param[out] output_data Contiguous output tensor. Caller provides the declared capacity.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR for invalid pointers, shapes or options.
 * @note Samples are clamped at the image boundary. Exact sample locations and identity resizes copy storage bits.
 *       Finite inputs use FP32 weights and accumulation. Outputs saturate at the finite FP32 limits.
 *       Rounding, contraction and subnormal handling depend on the build and target.
 *       Exceptional values in interpolated samples have no bitwise guarantee. No scratch buffer or heap allocation.
 */
arm_cmsis_nn_status arm_resize_bilinear_f32(const cmsis_nn_resize_params *resize_params,
                                            const cmsis_nn_dims *input_dims,
                                            const float32_t *input_data,
                                            const cmsis_nn_dims *output_dims,
                                            float32_t *output_data);

/**
 * @brief Scratch size in bytes for arm_resize_nearest_neighbor_f32() / arm_resize_nearest_neighbor_f16().
 *
 * The kernels precompute one int32_t input index per output row and per output column, so the requirement is
 * (output_dims->h + output_dims->w) * sizeof(int32_t). Returns -1 (never 0) when @p output_dims is NULL, when h
 * or w is less than 1, or when the size does not fit in int32_t; a negative result must not be used to size a
 * buffer, and the kernels reject a { NULL, 0 } context outright (the -1 family of the integer sizers, not the
 * 0-returning family most float sizers use; see the sentinel note on arm_nn_size_mul).
 *
 * @param[in] output_dims  Output tensor dimensions (only h and w are read).
 * @return    Required ctx->size in bytes, or -1.
 */
int32_t arm_resize_nearest_neighbor_f32_get_buffer_size(const cmsis_nn_dims *output_dims);

/**
 * @brief Nearest-neighbor resize of a float32 NHWC tensor.
 *
 * Pure data movement: every output element is a bit copy of one input element, so NaN (sign and payload),
 * +/-Inf, -0.0 and subnormals are preserved bit-for-bit on the scalar and MVE legs alike (the MVE copy is a
 * tail-predicated vldr/vstr pair, not an FP operation, so FPSCR flush-to-zero and default-NaN do not apply).
 * No arithmetic is performed on the data; the only float math is the float32 index scale below.
 *
 * Index semantics are TFLite's RESIZE_NEAREST_NEIGHBOR reference, evaluated in float32 per axis:
 *   scale = (align_corners && out > 1) ? (in - 1) / (out - 1) : in / out
 *   idx   = align_corners ? roundf((o + offset) * scale) : floorf((o + offset) * scale)
 *   idx   = min(idx, in - 1); if (half_pixel_centers) idx = max(idx, 0)
 * with offset = half_pixel_centers ? 0.5f : 0.0f; roundf rounds ties away from zero, matching TfLiteRound.
 * All four align_corners/half_pixel_centers combinations were verified bit-for-bit against TFLite 2.20 over a
 * shape sweep (1..16 square, 80 random NHWC shapes up to 40x40, 224->7 and 7->224), including the out == 1
 * align_corners case, which maps to input index 0.
 *
 * @param[in]   ctx                Scratch context. ctx->buf must be non-NULL and 4-byte aligned, and ctx->size
 *                                 at least arm_resize_nearest_neighbor_f32_get_buffer_size(output_shape); the
 *                                 kernel writes the x/y index maps here and does not read them after returning.
 * @param[in]   resize_params      align_corners / half_pixel_centers.
 * @param[in]   input_shape        Input tensor dimensions in NHWC format; every dimension must be >= 1.
 * @param[in]   input_data         Input tensor data. Must not overlap @p output_data.
 * @param[in]   output_size_shape  Dimensions of the output-size tensor; must hold exactly 2 elements.
 * @param[in]   output_size_data   Output size as [output_height, output_width], both >= 1.
 * @param[in]   output_shape       Output tensor dimensions in NHWC format; n and c must equal the input's and
 *                                 h/w must equal @p output_size_data.
 * @param[out]  output_data        Output tensor data.
 * @return      ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR when any constraint above fails (including a
 *              NULL pointer argument); nothing is written on ARG_ERROR.
 */
arm_cmsis_nn_status arm_resize_nearest_neighbor_f32(const cmsis_nn_context *ctx,
                                                    const cmsis_nn_resize_params *resize_params,
                                                    const cmsis_nn_dims *input_shape,
                                                    const float32_t *input_data,
                                                    const cmsis_nn_dims *output_size_shape,
                                                    const int32_t *output_size_data,
                                                    const cmsis_nn_dims *output_shape,
                                                    float32_t *output_data);

/** @} */

/**
 * @addtogroup FC
 * @{
 */

/**
 * @brief Batched matrix multiplication.
 *
 * @param[in,out] ctx            Function context that may hold a temporary scratch buffer.
 * @param[in]     bmm_params     Batch matmul parameters and activation clamp.
 * @param[in]     input_lhs_dims Left-hand-side input tensor dimensions.
 * @param[in]     input_lhs      Pointer to the left-hand-side input tensor.
 * @param[in]     input_rhs_dims Right-hand-side input tensor dimensions.
 * @param[in]     input_rhs      Pointer to the right-hand-side input tensor. With
 *                               `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED` each `[K, N]` matrix occupies
 *                               `K * ceil(N / block) * block` elements (block is 4 for float32, 8 for float16)
 *                               and consecutive batch matrices are stored back to back at that stride.
 * @param[in]     output_dims    Output tensor dimensions.
 * @param[out]    output         Pointer to the output tensor.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): without adjoint flags the product runs
 *       arm_nn_mat_mult_nt_t_f32, or arm_nn_mat_mult_nt_n_packed_f32 for a packed rhs (for float16, their `_f16`
 *       twins), whose clamp passes a NaN accumulator through on every leg: a NaN operand, or an inf * 0 or
 *       inf - inf in the dot product, yields NaN at that output. Only the NaN-ness is guaranteed, not the payload
 *       (Helium arithmetic returns the default NaN). An infinite accumulator saturates to the activation bounds. The
 *       adjoint routes clamp on their own with `ARM_NN_CLAMP` (float16: `arm_nn_clamp_f16h`), which resolves a NaN
 *       to the activation maximum.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_batch_matmul_f32(const cmsis_nn_context *ctx,
                                         const cmsis_nn_bmm_params_f32 *bmm_params,
                                         const cmsis_nn_dims *input_lhs_dims,
                                         const float32_t *input_lhs,
                                         const cmsis_nn_dims *input_rhs_dims,
                                         const float32_t *input_rhs,
                                         const cmsis_nn_dims *output_dims,
                                         float32_t *output);

/**
 * @brief Get the temporary buffer size required by batched matrix multiplication.
 *
 * @param[in] bmm_params     Batch matmul parameters.
 * @param[in] input_lhs_dims Left-hand-side input tensor dimensions.
 * @param[in] input_rhs_dims Right-hand-side input tensor dimensions.
 * @param[in] output_dims    Output tensor dimensions.
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_batch_matmul_f32_get_buffer_size(const cmsis_nn_bmm_params_f32 *bmm_params,
                                             const cmsis_nn_dims *input_lhs_dims,
                                             const cmsis_nn_dims *input_rhs_dims,
                                             const cmsis_nn_dims *output_dims);

/** @} */

/**
 * @addtogroup NNConv
 * @{
 */

/**
 * @brief Transpose convolution wrapper using the CMSIS-NN baseline path.
 *
 * @param[in]     ctx                   Function context. Unused; may be NULL.
 * @param[in]     output_ctx            Output context. Unused; may be NULL.
 * @param[in]     transpose_conv_params Transpose convolution parameters.
 * @param[in]     input_dims            Input tensor dimensions.
 * @param[in]     input_data            Pointer to the input tensor data.
 * @param[in]     filter_dims           Filter tensor dimensions.
 * @param[in]     filter_data           Pointer to the filter tensor data.
 * @param[in]     bias_dims             Bias tensor dimensions.
 * @param[in]     bias_data             Optional bias tensor data.
 * @param[in]     output_dims           Output tensor dimensions.
 * @param[out]    output_data           Pointer to the output tensor data.
 * @param[in]     layout                Tensor layout selector. Current float APIs require `ARM_NN_LAYOUT_NHWC`.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_transpose_conv_wrapper_f32(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_context *output_ctx,
                                                   const cmsis_nn_transpose_conv_params_f32 *transpose_conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const float32_t *input_data,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const float32_t *filter_data,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const float32_t *bias_data,
                                                   const cmsis_nn_dims *output_dims,
                                                   float32_t *output_data,
                                                   arm_nn_tensor_layout layout);

/**
 * @brief Transpose convolution, NHWC layout.
 *
 * @param[in]     ctx                   Function context. Unused; may be NULL.
 * @param[in]     output_ctx            Output context. Unused; may be NULL.
 * @param[in]     transpose_conv_params Transpose convolution parameters.
 * @param[in]     input_dims            Input tensor dimensions.
 * @param[in]     input_data            Pointer to the input tensor data.
 * @param[in]     filter_dims           Filter tensor dimensions.
 * @param[in]     filter_data           Pointer to the filter tensor data.
 * @param[in]     bias_dims             Bias tensor dimensions.
 * @param[in]     bias_data             Optional bias tensor data.
 * @param[in]     output_dims           Output tensor dimensions.
 * @param[out]    output_data           Pointer to the output tensor data.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_transpose_conv_nhwc_f32(const cmsis_nn_context *ctx,
                                                const cmsis_nn_context *output_ctx,
                                                const cmsis_nn_transpose_conv_params_f32 *transpose_conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const float32_t *input_data,
                                                const cmsis_nn_dims *filter_dims,
                                                const float32_t *filter_data,
                                                const cmsis_nn_dims *bias_dims,
                                                const float32_t *bias_data,
                                                const cmsis_nn_dims *output_dims,
                                                float32_t *output_data);

/**
 * @brief Transpose convolution, dispatch by layout.
 *
 * @param[in]     ctx                   Function context. Unused; may be NULL.
 * @param[in]     output_ctx            Output context. Unused; may be NULL.
 * @param[in]     transpose_conv_params Transpose convolution parameters.
 * @param[in]     input_dims            Input tensor dimensions.
 * @param[in]     input_data            Pointer to the input tensor data.
 * @param[in]     filter_dims           Filter tensor dimensions.
 * @param[in]     filter_data           Pointer to the filter tensor data.
 * @param[in]     bias_dims             Bias tensor dimensions.
 * @param[in]     bias_data             Optional bias tensor data.
 * @param[in]     output_dims           Output tensor dimensions.
 * @param[out]    output_data           Pointer to the output tensor data.
 * @param[in]     layout                Tensor layout selector. Current float APIs require `ARM_NN_LAYOUT_NHWC`.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_transpose_conv_f32(const cmsis_nn_context *ctx,
                                           const cmsis_nn_context *output_ctx,
                                           const cmsis_nn_transpose_conv_params_f32 *transpose_conv_params,
                                           const cmsis_nn_dims *input_dims,
                                           const float32_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const float32_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const float32_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           float32_t *output_data,
                                           arm_nn_tensor_layout layout);

/**
 * @brief Get the temporary buffer size required by transpose convolution.
 *
 * @param[in] transpose_conv_params Transpose convolution parameters.
 * @param[in] input_dims            Input tensor dimensions.
 * @param[in] filter_dims           Filter tensor dimensions.
 * @param[in] out_dims              Output tensor dimensions.
 *
 * @return Required buffer size in bytes, or 0 when no scratch buffer is needed.
 */
int32_t arm_transpose_conv_f32_get_buffer_size(const cmsis_nn_transpose_conv_params_f32 *transpose_conv_params,
                                               const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *filter_dims,
                                               const cmsis_nn_dims *out_dims);

/**
 * @brief Get the reverse-convolution workspace size used by transpose convolution helpers.
 *
 * @param[in] transpose_conv_params Transpose convolution parameters.
 * @param[in] input_dims            Input tensor dimensions.
 * @param[in] filter_dims           Filter tensor dimensions.
 *
 * @return Required buffer size in bytes, or 0 when no reverse-convolution buffer is needed.
 */
int32_t
arm_transpose_conv_f32_get_reverse_conv_buffer_size(const cmsis_nn_transpose_conv_params_f32 *transpose_conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const cmsis_nn_dims *filter_dims);

/** @} */

/**
 * @addtogroup SVDF
 * @{
 */

/**
 * @brief Stateful singular value decomposition filter.
 *
 * @param[in]     ctx                  Unused by this function. Reserved for future use; may be NULL.
 * @param[in,out] input_ctx            Mandatory, not optional: a NULL input_ctx, or a NULL input_ctx->buf, is
 *                                     diagnosed with ARM_CMSIS_NN_ARG_ERROR on every build. Staging buffer written
 *                                     by this function, holding one element per (input batch, feature batch).
 *                                     Written before it is read, so its contents on entry do not matter, but it is
 *                                     written on EVERY build, not only under MVE.
 *                                     Sized by arm_svdf_f32_input_ctx_get_buffer_size(input_dims,
 *                                     weights_feature_dims):
 *                                     input_dims->n * weights_feature_dims->n * sizeof(float32_t) bytes.
 *                                     Setting input_ctx->size lets this function reject an undersized buffer with
 *                                     ARM_CMSIS_NN_ARG_ERROR; leaving it at zero opts out of that check.
 *                                     The caller is expected to clear the buffer, if applicable, for security
 *                                     reasons.
 * @param[in,out] output_ctx           Mandatory, not optional: a NULL output_ctx, or a NULL output_ctx->buf, is
 *                                     diagnosed with ARM_CMSIS_NN_ARG_ERROR on every build. Staging buffer written
 *                                     by this function, holding one element per (input batch, output unit).
 *                                     Written before it is read, so its contents on entry do not matter, but it is
 *                                     written on EVERY build, not only under MVE.
 *                                     Sized by arm_svdf_f32_output_ctx_get_buffer_size(svdf_params, input_dims,
 *                                     weights_feature_dims):
 *                                     input_dims->n * (weights_feature_dims->n / svdf_params->rank) *
 *                                     sizeof(float32_t) bytes, truncating division.
 *                                     Setting output_ctx->size lets this function reject an undersized buffer with
 *                                     ARM_CMSIS_NN_ARG_ERROR; leaving it at zero opts out of that check.
 *                                     The caller is expected to clear the buffer, if applicable, for security
 *                                     reasons.
 * @param[in]     svdf_params          SVDF operator parameters.
 * @param[in]     input_dims           Input tensor dimensions.
 * @param[in]     input_data           Pointer to the input tensor data.
 * @param[in]     state_dims           State tensor dimensions.
 * @param[in,out] state_data           Pointer to the mutable state tensor.
 * @param[in]     weights_feature_dims Feature-weight tensor dimensions.
 * @param[in]     weights_feature_data Pointer to the feature-weight tensor.
 * @param[in]     weights_time_dims    Time-weight tensor dimensions.
 * @param[in]     weights_time_data    Pointer to the time-weight tensor.
 * @param[in]     bias_dims            Bias tensor dimensions.
 * @param[in]     bias_data            Optional bias tensor data.
 * @param[in]     output_dims          Output tensor dimensions.
 * @param[out]    output_data          Pointer to the output tensor data.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_svdf_f32(const cmsis_nn_context *ctx,
                                 const cmsis_nn_context *input_ctx,
                                 const cmsis_nn_context *output_ctx,
                                 const cmsis_nn_svdf_params_f32 *svdf_params,
                                 const cmsis_nn_dims *input_dims,
                                 const float32_t *input_data,
                                 const cmsis_nn_dims *state_dims,
                                 float32_t *state_data,
                                 const cmsis_nn_dims *weights_feature_dims,
                                 const float32_t *weights_feature_data,
                                 const cmsis_nn_dims *weights_time_dims,
                                 const float32_t *weights_time_data,
                                 const cmsis_nn_dims *bias_dims,
                                 const float32_t *bias_data,
                                 const cmsis_nn_dims *output_dims,
                                 float32_t *output_data);

/**
 * @brief Get size of the input_ctx staging buffer required by arm_svdf_f32().
 *
 * @param[in] input_dims           Input tensor dimensions, i.e. the same cmsis_nn_dims passed to arm_svdf_f32().
 * @param[in] weights_feature_dims Feature-weight tensor dimensions, i.e. the same cmsis_nn_dims passed to
 *                                 arm_svdf_f32().
 *
 * @return Required buffer size in bytes: input_dims->n * weights_feature_dims->n * sizeof(float32_t). Returns -1
 *         if either pointer is NULL, if input_dims->n or weights_feature_dims->n is negative, or if the product
 *         would not fit in an int32_t. The figure and the validation are the same on every build target, since
 *         arm_svdf_f32() stages this buffer on every build rather than only under MVE.
 *
 * @note   This query reports an out-of-range shape as -1, following the SVDF family
 *         (arm_svdf_s8_get_buffer_size()). That differs from the float convolution and fully-connected queries in
 *         this header, which report an out-of-range size as 0. The reason is that arm_svdf_f32() reads ctx->size,
 *         and size == 0 is the opt-out signal for its scratch-size check: a 0-on-overflow answer fed straight
 *         back as `buf = alloc(0), size = 0` would silently disable the check over a zero-byte allocation,
 *         whereas alloc((size_t)-1) fails and the NULL check catches it.
 * @note   0 is still a valid *return* for a degenerate shape (input_dims->n == 0). Unlike the general rule in
 *         README.md, a 0 here does NOT mean you may pass { NULL, 0 }: arm_svdf_f32() rejects a NULL
 *         input_ctx->buf with ARM_CMSIS_NN_ARG_ERROR regardless of the size. Allocate a non-NULL pointer, or do
 *         not call the kernel for a shape that produces no output.
 */
int32_t arm_svdf_f32_input_ctx_get_buffer_size(const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *weights_feature_dims);

/**
 * @brief Get size of the output_ctx staging buffer required by arm_svdf_f32().
 *
 * @param[in] svdf_params          SVDF operator parameters; only svdf_params->rank is read.
 * @param[in] input_dims           Input tensor dimensions, i.e. the same cmsis_nn_dims passed to arm_svdf_f32().
 * @param[in] weights_feature_dims Feature-weight tensor dimensions, i.e. the same cmsis_nn_dims passed to
 *                                 arm_svdf_f32().
 *
 * @return Required buffer size in bytes:
 *         input_dims->n * (weights_feature_dims->n / svdf_params->rank) * sizeof(float32_t), truncating division
 *         to match the kernel's own unit count. Returns -1 if any pointer is NULL, if svdf_params->rank is zero or
 *         negative, if input_dims->n or weights_feature_dims->n is negative, or if the product would not fit in an
 *         int32_t.
 *
 * @note   Same -1 and degenerate-0 contract as arm_svdf_f32_input_ctx_get_buffer_size(), including that a 0 does
 *         not license passing { NULL, 0 }.
 */
int32_t arm_svdf_f32_output_ctx_get_buffer_size(const cmsis_nn_svdf_params_f32 *svdf_params,
                                                const cmsis_nn_dims *input_dims,
                                                const cmsis_nn_dims *weights_feature_dims);

/** @} */

/**
 * @addtogroup LSTM
 * @{
 */

/**
 * @brief Unidirectional LSTM inference.
 *
 * @param[in]     input   Pointer to the input sequence tensor.
 * @param[out]    output  Pointer to the output sequence tensor.
 * @param[in]     params  LSTM parameters and weights.
 * @param[in,out] buffers Mutable LSTM scratch and state buffers. temp1 and temp2 are sized by
 *                        arm_lstm_unidirectional_f32_temp1_get_buffer_size() /
 *                        arm_lstm_unidirectional_f32_temp2_get_buffer_size(), which report 0: the float
 *                        implementation never dereferences them and both may be NULL.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 *
 * @note   On the MVE float path a NaN cell state yields a NaN hidden state, as tanh returns NaN unchanged
 *         there (#635). With cell clipping enabled the clip removes a NaN cell state first.
 */
arm_cmsis_nn_status arm_lstm_unidirectional_f32(const float32_t *input,
                                                float32_t *output,
                                                const cmsis_nn_lstm_params_f32 *params,
                                                cmsis_nn_lstm_context_f32 *buffers);

/**
 * @brief Unidirectional GRU layer for float32 input, output and state.
 *
 * Implements the reset-after GRU (Keras / TFLite default) when
 * ``params->reset_after`` is non-zero, and the pre-reset variant otherwise.
 * The hidden state is zero-initialised for the first time step, unless
 * ``buffers->hidden_state`` is supplied for streaming state carry
 * (``batch_size == 1``), in which case it seeds the initial state and receives
 * the final hidden state on return.
 *
 * @param[in]   input    Input sequence tensor. Must not overlap ``output``:
 *                       earlier outputs are re-read as the recurrent state
 *                       for later time steps, so aliasing corrupts silently.
 * @param[out]  output   Output (hidden-state) sequence tensor.
 * @param[in]   params   Struct describing the GRU operator.
 * @param[in,out] buffers  Scratch buffers. May be NULL when ``reset_after`` != 0. temp1 is sized by
 *                       arm_gru_unidirectional_f32_temp1_get_buffer_size().
 * @note NaN contract: a NaN in ``input``, the previous hidden state, or the candidate gate's weight or bias
 *       reaches every output unit it feeds, on the scalar and MVE legs alike and at the shipped -Ofast:
 *       the MVE block re-establishes NaN after the table tanh with an integer-domain test that fast-math
 *       cannot elide (#251). A NaN confined to the update or reset gate's weight or bias does not reach the
 *       output: the scalar sigmoid maps NaN to 1.0 (see the note on arm_nn_sigmoid_scalar_f32 in
 *       arm_nnsupportfunctions_flt.h). NaN payloads and signs are not preserved on the MVE leg (default
 *       NaN, architectural). Inf follows the arithmetic.
 * @return               ARM_CMSIS_NN_SUCCESS on success, ARM_CMSIS_NN_ARG_ERROR otherwise.
 */
arm_cmsis_nn_status arm_gru_unidirectional_f32(const float32_t *input,
                                               float32_t *output,
                                               const cmsis_nn_gru_params_f32 *params,
                                               cmsis_nn_gru_context_f32 *buffers);

/**
 * @brief Get size of the temp1 scratch buffer required by arm_lstm_unidirectional_f32().
 *
 * @param[in] lstm_params LSTM operator parameters, i.e. the same cmsis_nn_lstm_params_f32 passed to
 *                        arm_lstm_unidirectional_f32(). No field is read.
 *
 * @return 0 for any non-NULL lstm_params, on every build target: the float32 implementation computes its gate
 *         values per hidden unit in automatics and never dereferences temp1 or temp2, so both context pointers
 *         may be NULL. Returns -1 only for a NULL lstm_params. The query exists so arena-sizing code can treat
 *         every LSTM variant alike; a future implementation that starts staging gate vectors would change this
 *         figure, so size from the query rather than hard-coding 0.
 *
 * @note   This query reports its invalid input as -1, following the integer LSTM temp sizers
 *         (arm_lstm_unidirectional_s8_temp1_get_buffer_size()), not the 0 used by the float convolution and
 *         fully-connected queries in this header.
 */
int32_t arm_lstm_unidirectional_f32_temp1_get_buffer_size(const cmsis_nn_lstm_params_f32 *lstm_params);

/**
 * @brief Get size of the temp2 scratch buffer required by arm_lstm_unidirectional_f32(). The contract is
 *        identical to arm_lstm_unidirectional_f32_temp1_get_buffer_size(), and the answer is the same 0
 *        (temp2 is likewise never dereferenced).
 *
 * @copydetails arm_lstm_unidirectional_f32_temp1_get_buffer_size
 */
int32_t arm_lstm_unidirectional_f32_temp2_get_buffer_size(const cmsis_nn_lstm_params_f32 *lstm_params);

/**
 * @brief Get size of the temp1 scratch buffer required by arm_gru_unidirectional_f32().
 *
 * @param[in] gru_params GRU operator parameters, i.e. the same cmsis_nn_gru_params_f32 passed to
 *                       arm_gru_unidirectional_f32(). Only reset_after and hidden_size are read.
 *
 * @return Required buffer size in bytes: hidden_size * sizeof(float32_t) when reset_after == 0 (the pre-reset
 *         formulation stages the r . h_prev vector in temp1; the vector is reused across batches and time
 *         steps, so neither batch_size nor time_steps enters), and 0 when reset_after != 0 (temp1 is never
 *         dereferenced and may be NULL). Returns -1 if gru_params is NULL, if hidden_size is negative, or if
 *         the byte count would not fit in an int32_t. The figure and the range checks are the same on every
 *         build target.
 *
 * @note   On the pre-reset path a 0 is only returned for the degenerate hidden_size == 0, which
 *         arm_gru_unidirectional_f32() rejects with ARM_CMSIS_NN_ARG_ERROR before any buffer access - so a 0
 *         there never corresponds to a runnable call.
 * @note   This query reports an out-of-range shape as -1, following the integer LSTM temp sizers, not the 0
 *         used by the float convolution and fully-connected queries in this header.
 */
int32_t arm_gru_unidirectional_f32_temp1_get_buffer_size(const cmsis_nn_gru_params_f32 *gru_params);

/** @} */

/**
 * @addtogroup Softmax
 * @{
 */

/**
 * @brief Softmax using the float-native API signature.
 *
 * Each row is normalized independently, and input values never affect the return status at any
 * optimization or floating-point mode. In a row that also holds a finite entry, a -Inf entry gets a
 * small probability that is not guaranteed to be exactly 0 (the scalar exponential clamps its
 * argument). A row holding NaN or +Inf, or only -Inf entries, yields unspecified output values for
 * that row; every other row is still computed.
 *
 * @param[in]  input    Pointer to the input matrix stored as @p num_rows rows of @p row_size values.
 * @param[in]  num_rows Number of rows in the input matrix.
 * @param[in]  row_size Number of columns per row.
 * @param[out] output   Pointer to the output matrix.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments
 *         (NULL pointer, @p num_rows < 1 or @p row_size < 1); on error nothing is written.
 */
arm_cmsis_nn_status arm_softmax_f32(const float32_t *input, int32_t num_rows, int32_t row_size, float32_t *output);

/**
 * @ingroup Reduction
 * @brief Computes the sum of the input tensor along the specified axes.
 *
 * Sums are accumulated in float32 (also for the float16 variant, which
 * rounds once to float16 at the end), so results do not overflow at
 * float16 range and precision does not degrade with the reduction count.
 * NaN and Inf propagate. Vector and scalar builds may differ in final
 * ulps because float accumulation order differs.
 *
 * @param[in]   input_data   Pointer to input tensor
 * @param[in]   input_dims   Input tensor dimensions (4D NHWC)
 * @param[in]   axis_dims    4D binary axis mask (non-zero = reduce that axis)
 * @param[out]  output_data  Pointer to output tensor
 * @param[in]   output_dims  Output tensor dimensions (reduced axes have size 1)
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_reduce_sum_f32(const float32_t *input_data,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *axis_dims,
                                       float32_t *output_data,
                                       const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Radial basis function kernel values of a reference matrix against one row, in one stage.
 *
 * For each row s ascending, output[s] = exp(neg_gamma * sum_k (references[s][k] - input[k])^2). The sum runs in
 * increasing feature order from +0, with each difference rounded once and each term accumulated by one fused
 * multiply-add, fma(d, d, acc), rounded once (vfma on the Helium leg, fmaf on the scalar leg), so neither leg's sum
 * depends on the compiler's contraction. A library built with ARM_NN_RBF_KERNEL_MUL_ADD defined accumulates
 * acc + d * d instead, whose rounding the compiler's contraction setting decides. The sum is multiplied once by
 * neg_gamma and passed to arm_nn_exp_f32's body for the leg, unchanged; the stage has no clamp, so an infinite or
 * overflowing sum reaches the multiply, and a neg_gamma of zero times an infinite sum is a NaN.
 *
 * Subnormal values (nonzero, magnitude below 2^-126): Helium arithmetic reads a subnormal operand as zero and returns a
 * subnormal result as zero whatever FPSCR.FZ holds; the scalar arithmetic does so only under FPSCR.FZ. On the Helium
 * leg a subnormal input or reference element, difference, term (the ARM_NN_RBF_KERNEL_MUL_ADD form's d * d), partial
 * sum or neg_gamma is therefore zero before it is used, where the scalar leg with FZ clear keeps it. That changes the
 * result where the value would have counted. A sum below 2^-126 is +0 on the Helium leg, so for a finite neg_gamma the
 * argument is a zero and the result 1, while the scalar leg scales the subnormal sum: with one feature, input 0,
 * reference 0x1p-65f and neg_gamma -0x1p127f the sum is 2^-130, and the scalar leg returns exp(-0.125), 0x3f61eb51,
 * the Helium leg 1, 0x3f800000. A subnormal partial sum that later terms do not absorb changes a normal sum: with
 * references 0x1p-65f and 0x1p-63f the partial sum after the first feature is 2^-130, the sum 2^-126 + 2^-130 on the
 * scalar leg and 2^-126 on the Helium leg, and the results exp(-2.125), 0x3df49946, and exp(-2), 0x3e0a9555. A
 * subnormal neg_gamma is zero on the Helium leg, so a finite sum's argument is a zero and its result 1, where the
 * scalar leg scales the sum: a sum of 2^120 with neg_gamma -2^-130 gives exp(-2^-10), 0x3f7fc008, on the scalar leg.
 * An infinite sum, as from a square that overflows, times a subnormal neg_gamma is zero times infinity on the Helium
 * leg, a NaN, where the scalar leg with FZ clear gives -inf and so +0: with one feature, input 0, reference 0x1p100f
 * and neg_gamma -0x1p-130f the Helium leg returns 0x7fc00000 and the scalar leg 0x00000000.
 *
 * Results follow the exponential: a NaN anywhere in a row, in the input or in neg_gamma gives a NaN (its payload is
 * unspecified; on the Helium leg the default NaN of the arithmetic, quieted); an argument below -103.97f gives +0; a
 * result below 2^-126 is subnormal on the scalar leg (+0 under FPSCR.FZ) and +0 on the Helium leg. The two legs
 * return the same bits for a row whose result is neither a NaN nor below 2^-126 when no subnormal value occurs among
 * the input, the row, neg_gamma, the differences, the terms and the partial sums as the scalar leg computes them with
 * FZ clear: each step then has the same operands on both legs and a result that is not subnormal, so neither leg
 * flushes, and a subnormal argument gives 1 on both (the exponential's own rule). Rows are computed a block of four at
 * a time, the last block holding the remainder,
 * with no buffer of one value per row and no write past output[rows - 1]. No scratch or state. The body is the static
 * inline arm_nn_rbf_kernel_body_f32 of Internal/arm_nn_rbf_kernel_flt.h.
 *
 * Input has features elements; references is contiguous [rows, features]; output has rows elements. Buffers have
 * natural float alignment. Output must not overlap either input (the two read-only inputs may overlap each other).
 * Null pointers, nonpositive sizes, sizes above INT32_MAX bytes or overlapping output are rejected before any write.
 * The caller supplies allocated buffers of the declared lengths. No allocation, recursion or I/O is performed.
 *
 * @param[in] input One feature vector.
 * @param[in] references Row-major reference matrix.
 * @param[in] rows Number of reference rows.
 * @param[in] features Number of features per row.
 * @param[in] neg_gamma The scale of the squared distance, the negated gamma of the kernel.
 * @param[out] output Kernel values, one per reference row.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_nn_rbf_kernel_f32(const float32_t *input,
                                          const float32_t *references,
                                          int32_t rows,
                                          int32_t features,
                                          float32_t neg_gamma,
                                          float32_t *output);

/**
 * @ingroup Reduction
 * @brief Returns the first minimum's axis-relative INT32 index for a f32 tensor.
 *
 * The input is contiguous NHWC with four extents; axis is a canonical index 0..3.
 * Output contains the product of the other three extents, in row-major order
 * with the reduced axis removed. Logical ranks, negative-axis normalization and
 * squeezed output metadata are the caller's responsibility. No scratch is needed.
 *
 * A NaN never wins, regardless of payload, sign or signaling bit, as in LiteRT's
 * reference ARG_MAX/ARG_MIN: the first non-NaN extremum is selected and an
 * all-NaN line returns index 0. Equal numeric extrema retain the first index, including +0/-0 ties.
 * Infinities and subnormals follow numeric order. Selection uses raw bits, with
 * no floating-point arithmetic or conversion; numerical FP controls and
 * cumulative exception flags are preserved. Native LiteRT FP16 evaluation is not
 * implied.
 *
 * Metadata is required; extents must be nonnegative and the reduced extent must
 * be positive, even when another extent is zero. Declared input and INT32 output
 * byte counts must each fit INT32_MAX; any zero extent makes its tensor count zero.
 * Data pointers may be NULL only for zero-element tensors. Valid empty outputs
 * perform no data accesses. Buffers must be normally aligned, contiguous,
 * adequately allocated and non-overlapping with each other and metadata; capacity
 * and overlap are caller preconditions. All detected errors precede output writes.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis Canonical reduction axis, in [0,3].
 * @param[out] output_data INT32 indices, each in [0,input_dims[axis]).
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status
arm_argmin_f32(const float32_t *input_data, const cmsis_nn_dims *input_dims, int32_t axis, int32_t *output_data);

/**
 * @ingroup Reduction
 * @brief Returns the first maximum's axis-relative INT32 index for a f32 tensor.
 *
 * The input is contiguous NHWC with four extents; axis is a canonical index 0..3.
 * Output contains the product of the other three extents, in row-major order
 * with the reduced axis removed. Logical ranks, negative-axis normalization and
 * squeezed output metadata are the caller's responsibility. No scratch is needed.
 *
 * A NaN never wins, regardless of payload, sign or signaling bit, as in LiteRT's
 * reference ARG_MAX/ARG_MIN: the first non-NaN extremum is selected and an
 * all-NaN line returns index 0. Equal numeric extrema retain the first index, including +0/-0 ties.
 * Infinities and subnormals follow numeric order. Selection uses raw bits, with
 * no floating-point arithmetic or conversion; numerical FP controls and
 * cumulative exception flags are preserved. Native LiteRT FP16 evaluation is not
 * implied.
 *
 * Metadata is required; extents must be nonnegative and the reduced extent must
 * be positive, even when another extent is zero. Declared input and INT32 output
 * byte counts must each fit INT32_MAX; any zero extent makes its tensor count zero.
 * Data pointers may be NULL only for zero-element tensors. Valid empty outputs
 * perform no data accesses. Buffers must be normally aligned, contiguous,
 * adequately allocated and non-overlapping with each other and metadata; capacity
 * and overlap are caller preconditions. All detected errors precede output writes.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis Canonical reduction axis, in [0,3].
 * @param[out] output_data INT32 indices, each in [0,input_dims[axis]).
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status
arm_argmax_f32(const float32_t *input_data, const cmsis_nn_dims *input_dims, int32_t axis, int32_t *output_data);

/**
 * @ingroup Reduction
 * @brief Selects the k largest elements of each innermost line of a f32 tensor (LiteRT TOPK_V2).
 *
 * The LiteRT TOPK_V2 builtin over the innermost axis. The input is contiguous NHWC; each of
 * the n * h * w lines of c elements yields its first k elements in the order below, and line
 * r writes elements [r * k, (r + 1) * k) of both outputs. Logical ranks and output metadata
 * are the caller's responsibility.
 *
 * Order: descending by value; equal values by ascending index, so +0 and -0 are equal and
 * keep their index order; every NaN, whatever its sign, payload or signalling bit, after
 * every number, -inf included; NaNs among themselves by ascending index. With k = 1 the index
 * is arm_argmax_f32's over axis 3 on every input, an all-NaN line included (index 0).
 *
 * This order is the one ai_edge_litert 2.2.0's TOPK_V2 was observed to keep on eight-wide
 * float32 rows at k = 1, 3 and 8 (all equal, ties at and across the k-th place, both zeros,
 * NaNs first, in the middle and in the majority, -inf rows), indices and value bits alike;
 * that observation is the compatibility this entry keeps.
 *
 * Each value written is the input's bits at the selected index, copied, never computed:
 * -0 stays -0 and a NaN keeps its sign and payload, signalling ones unquieted. Selection uses
 * integer keys on the raw bits (the arg reductions' arm_nn_arg_key); no floating-point
 * instruction touches the data, so the result is independent of FPSCR (rounding, FZ, FZ16,
 * DN), raises no cumulative exception flag, and does not depend on the optimiser.
 *
 * Arguments: NULL input_dims, any negative extent, k < 0, k > c, or an input, value or index
 * byte count above INT32_MAX return ARM_CMSIS_NN_ARG_ERROR. When n * h * w * k is 0 (k = 0
 * or a zero extent) the call returns ARM_CMSIS_NN_SUCCESS, writes nothing and accepts NULL
 * data pointers; otherwise a NULL input_data, output_values or output_indices is
 * ARM_CMSIS_NN_ARG_ERROR. Every detected error precedes the first write. The outputs must
 * not overlap the input, each other or the metadata; if they do, the result is unspecified.
 *
 * No scratch and no state: each line is an insertion into the caller's outputs in index
 * order, which hold the line's best so far, O(c * k) work per line. After the first k
 * elements of a line, the scan ranks up to four candidates at once, in Helium integer lanes
 * where ARM_MATH_MVEF is defined without ARM_MATH_AUTOVECTORIZE and as four scalar ranks
 * otherwise, and skips a block when none of its candidates ranks above the worst kept, so
 * none can enter the result; any other block goes through the insertion element by element,
 * and the outputs are those of the one-element scan on every backend.
 *
 * @param[in] input_data Input tensor, NHWC.
 * @param[in] input_dims Four NHWC extents; the innermost, c, is reduced.
 * @param[in] k Number of elements selected per line, in [0,c].
 * @param[out] output_values The selected elements' bits, k per line.
 * @param[out] output_indices The selected elements' indices in [0,c), k per line.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_topk_v2_f32(const float32_t *input_data,
                                    const cmsis_nn_dims *input_dims,
                                    int32_t k,
                                    float32_t *output_values,
                                    int32_t *output_indices);

/**
 * @ingroup Reduction
 * @brief Walks a packed table of trees for one float32 row and writes the leaf each tree reaches.
 *
 * For each tree t, in order, the walk starts at split roots[t]. At a split it reads
 * v = input[feature & 0x7FFF]. A NaN goes left when bit 15 of feature is set and right when it is
 * clear; any other v goes left iff v <= threshold, one rule, a float32 compare. A negative child ends
 * the walk with leaf_ids[t] = -child - 1; a child >= 0 is the next split.
 *
 * The NaN test is on the float's bits, (bits & 0x7FFFFFFF) > 0x7F800000, so a NaN's route is independent
 * of FPSCR and of -ffinite-math-only, and every NaN, quiet or signalling, of either sign, routes alike.
 * Infinities are not special: they are compared as floats, so +inf goes right of every finite threshold
 * and -inf goes left of it. The two zeros compare equal. The compare is a scalar float compare, so a
 * subnormal v or threshold follows FPSCR.FZ: with FZ set it compares as a zero (v = 2^-130 against a
 * threshold of +0 goes right with FZ clear and left with FZ set). Thresholds are expected finite; a
 * writer's validator holds that, and the walk does not check it.
 *
 * Limits, and why each: node_count 1..32767 (a child field is int16_t); leaf_count 1..32768 (the leaf
 * code -(leaf + 1) of an int16_t reaches -32768); tree_count 1..65535 (UINT16_MAX, so a table's tree count
 * fits a uint16_t); feature_count 1..32767 (bit 15 of the feature field is the NaN route).
 * Trees need not be disjoint: two roots may name one split.
 *
 * Step budget: a tree of node_count splits cannot need more than node_count steps, so a walk that
 * takes node_count + 1 has met a split twice. It returns ARM_CMSIS_NN_FAILURE rather than loop.
 *
 * ARM_CMSIS_NN_ARG_ERROR, before the first write: a NULL input, table, table->nodes, table->roots or
 * leaf_ids; a count outside its range; a root >= node_count. ARM_CMSIS_NN_ARG_ERROR during a walk, on
 * the path that row takes: a feature >= feature_count, a split child >= node_count or a leaf >=
 * leaf_count. The walk checks the path it takes and no other, so a table's other defects are a
 * validator's to find. An error or a FAILURE in tree t leaves the leaves of trees 0..t-1 written and
 * leaf_ids[t] onward untouched; in the first tree, nothing is written. leaf_ids must not overlap input
 * or the table; if it does, the behaviour is undefined.
 *
 * No scratch, no state, no Helium path: the walk is compares and dependent loads, one scalar loop on
 * every backend.
 *
 * One compare rule, the <= above, with no strict form: a table for splits that compare strictly carries
 * thresholds its writer has chosen so that <= takes the same routes. The step budget has a status of its own,
 * ARM_CMSIS_NN_FAILURE, so a cyclic table is told apart from an argument error.
 *
 * cmsis_nn_tree_node_f32 is an ABI from this version on: a table writer packs into this
 * record, 12 bytes with threshold at 0, feature at 4, left at 6, right at 8 and two bytes of padding, which a writer
 * stores as zero and the walk never reads.
 *
 * @param[in] input The row, table->feature_count values.
 * @param[in] table The packed table.
 * @param[out] leaf_ids The leaf of each tree in tree order, table->tree_count values.
 * @return ARM_CMSIS_NN_SUCCESS, ARM_CMSIS_NN_ARG_ERROR or ARM_CMSIS_NN_FAILURE.
 */
arm_cmsis_nn_status
arm_nn_tree_walk_f32(const float32_t *input, const cmsis_nn_tree_table_f32 *table, int32_t *leaf_ids);

/**
 * @ingroup Reduction
 * @brief Walks a packed table of trees for one float32 row, takes the mean of the leaf rows the trees reach and
 * writes the first maximum's class.
 *
 * Each tree is walked by arm_nn_tree_walk_f32's rules, with its limits and its step budget. leaf_rows holds
 * table->leaf_count rows of class_count values, row-major: row l is leaf l's class scores.
 *
 * Order: for each tree t ascending, walk tree t to its leaf l; for t = 0, scores[c] = leaf_rows[l * class_count + c],
 * and for t > 0, scores[c] = scores[c] + leaf_rows[l * class_count + c], one float32 add each. Each class's sum is
 * therefore the leaf rows' values added in tree order. Then scores[c] = scores[c] * (1.0f / (float32_t)tree_count),
 * one float32 multiply each by one float32 reciprocal: a multiply, not a divide. For a tree_count that is a power of
 * two this is the divide; otherwise the mean carries two roundings (the reciprocal and the product), for a normal
 * result a relative error of at most 2^-23 + 2^-48 from the sum's exact quotient where the divide has 2^-24. The form
 * holds under -ffast-math (the library's -Ofast), whose reciprocal-math may turn a divide into this multiply but has
 * no reason to turn this multiply into anything else. Both forms are monotone in the sum, so
 * neither reorders two distinct sums; either can round two distinct sums to one mean, and the tie rule then decides.
 *
 * Class: *class_index is the first maximum of scores as written, the rule of arm_argmax_f32 over the class axis:
 * equal values keep the first index, +0.0f and -0.0f are one value, a NaN never wins whatever its sign or payload,
 * infinities and subnormals are ordered as numbers, and scores that are all NaN answer 0. The rule is on the
 * float's bits, independent of FPSCR and of -ffinite-math-only.
 *
 * NaN: a NaN leaf value makes its class's score a NaN, which never wins; the sign and payload of a NaN score are
 * unspecified. A walk routes a NaN feature by bit 15 of the split's feature field, as arm_nn_tree_walk_f32 does.
 *
 * Status, in precedence:
 * - ARM_CMSIS_NN_ARG_ERROR, before any read of the table's arrays, of leaf_rows and of input, and before any write:
 *   a NULL input, table, table->nodes, table->roots, leaf_rows, scores or class_index; a count of the table outside
 *   arm_nn_tree_walk_f32's range; class_count < 1 or class_count > INT32_MAX / (4 * table->leaf_count) (the leaf rows
 *   at most INT32_MAX bytes).
 * - Otherwise the trees in ascending order, each checked as it is walked and none read after the first that fails:
 *   ARM_CMSIS_NN_ARG_ERROR for a root >= node_count or, on the path the row takes, a feature >= feature_count, a split
 *   child >= node_count or a leaf >= leaf_count; ARM_CMSIS_NN_FAILURE for a walk past the step budget (a cycle).
 *   A defect off the row's path, and any defect in a tree after the first that fails, is not seen.
 * On any status but ARM_CMSIS_NN_SUCCESS the contents of scores are unspecified (untouched, or the sums of the trees
 * before the one that failed) and *class_index is untouched. No refusal reads or writes outside the arrays the
 * arguments describe.
 *
 * Builds: the order above is fixed on every build, since each class's sum is formed tree by tree and a compiler that
 * vectorises the class loops puts different classes in different lanes. The scores are bit for bit those of scalar
 * IEEE float32 arithmetic in that order, any NaN for any NaN, wherever the arithmetic is IEEE: with Arm GNU 14.2.1
 * every -O2 build, whose class loops stay scalar, and +nomve or +nomve.fp at -Ofast; on the host, Apple clang at -O2
 * and at -O3 -ffast-math. Where -Ofast vectorises the class loops on the MVE ISA (four classes at a time, the last
 * class_count mod 4 scalar), Helium float arithmetic flushes subnormal operands and results to zero and answers the
 * default NaN (observed on QEMU mps3-an547): a finite score is within tree_count x 2^-123 of the scalar one, a NaN
 * score's payload may differ, and the class may differ only where two scalar scores are within twice that bound.
 * Measured on QEMU over the suite's 275,184 sweep cases: 8,485 cases with a score within the bound and not equal,
 * 12,152 with the class at such a tie, 13,288 with a NaN payload changed, all in leaf rows holding subnormals, the
 * smallest normals or NaNs; none in leaf rows of zeros, normals and infinities.
 *
 * Overlap: scores and class_index must not overlap each other, input, the table or leaf_rows; if they do, the
 * behaviour is undefined. Scratch: none; scores, class_count values the caller owns, holds the sums while the trees
 * are walked and the means on success. No state, no allocation, no Helium path written by hand.
 *
 * @param[in] input The row, table->feature_count values.
 * @param[in] table The packed table.
 * @param[in] leaf_rows The class scores of each leaf, table->leaf_count x class_count values, row-major.
 * @param[in] class_count Classes per leaf row, at least 1.
 * @param[out] scores The mean over the trees of each class's score, class_count values.
 * @param[out] class_index The first maximum's class, one value, written only on success.
 * @return ARM_CMSIS_NN_SUCCESS, ARM_CMSIS_NN_ARG_ERROR or ARM_CMSIS_NN_FAILURE.
 */
arm_cmsis_nn_status arm_nn_tree_walk_mean_argmax_f32(const float32_t *input,
                                                     const cmsis_nn_tree_table_f32 *table,
                                                     const float32_t *leaf_rows,
                                                     int32_t class_count,
                                                     float32_t *scores,
                                                     int32_t *class_index);

/**
 * @ingroup Reduction
 * @brief Walks a packed table of trees for one float32 row and writes the value of the leaf each tree reaches.
 *
 * Each tree is walked by arm_nn_tree_walk_f32's rules, with its limits and its step budget. For each tree t
 * ascending, walk tree t to its leaf l, then values[t] = leaf_values[l], copied as a 32-bit word. No float operation
 * touches a leaf value, so every bit pattern passes through unchanged on every build and under any FPSCR: a NaN keeps
 * its sign, payload and quiet bit (a signalling NaN stays signalling), and both zeros, the infinities and the
 * subnormals are copied as they are. This is the walk followed by a gather of leaf_values at the leaves, in one call
 * and without the leaf buffer; it does no arithmetic, so a sum over the values is the caller's.
 *
 * Status, in precedence:
 * - ARM_CMSIS_NN_ARG_ERROR, before any read of the table's arrays, of leaf_values and of input, and before any write:
 *   a NULL input, table, table->nodes, table->roots, leaf_values or values; a count of the table outside
 *   arm_nn_tree_walk_f32's range; leaf_value_count < table->leaf_count. A leaf_value_count above leaf_count is
 *   accepted, and values past leaf_values[leaf_count - 1] are never read.
 * - Otherwise the trees in ascending order, each checked as it is walked and none read after the first that fails:
 *   ARM_CMSIS_NN_ARG_ERROR for a root >= node_count or, on the path the row takes, a feature >= feature_count, a split
 *   child >= node_count or a leaf >= leaf_count (so no leaf at or past leaf_value_count is read); ARM_CMSIS_NN_FAILURE
 *   for a walk past the step budget (a cycle). A defect off the row's path, and any defect in a tree after the first
 *   that fails, is not seen. Roots are checked as each tree is reached, not in a pass before the first walk, so a
 *   cycle in tree 0 answers ARM_CMSIS_NN_FAILURE where arm_nn_tree_walk_f32 answers a later tree's bad root with
 *   ARM_CMSIS_NN_ARG_ERROR.
 * On any status but ARM_CMSIS_NN_SUCCESS, values may hold a prefix: an argument error writes nothing; a status from
 * tree t leaves values[0 .. t) holding the values of trees 0 .. t - 1 and values[t .. tree_count) untouched. No
 * status reads or writes outside the arrays the arguments describe, and nothing outside values[0 .. tree_count) is
 * written.
 *
 * Overlap: values must not overlap input, the table or leaf_values; if it does, the behaviour is undefined. Scratch:
 * none. No state, no allocation, no Helium path: the work is compares, dependent loads and one word copy per tree.
 *
 * @param[in] input The row, table->feature_count values.
 * @param[in] table The packed table.
 * @param[in] leaf_values The value of each leaf, leaf_value_count values; leaf l's is leaf_values[l].
 * @param[in] leaf_value_count The values in leaf_values, at least table->leaf_count.
 * @param[out] values The value of the leaf each tree reaches, in tree order, table->tree_count values.
 * @return ARM_CMSIS_NN_SUCCESS, ARM_CMSIS_NN_ARG_ERROR or ARM_CMSIS_NN_FAILURE.
 */
arm_cmsis_nn_status arm_nn_tree_walk_values_f32(const float32_t *input,
                                                const cmsis_nn_tree_table_f32 *table,
                                                const float32_t *leaf_values,
                                                int32_t leaf_value_count,
                                                float32_t *values);

/**
 * @ingroup Reduction
 * @brief Reduces a f32 NHWC tensor to its maximum along a binary axis mask.
 *
 * Values are selected without floating-point arithmetic, accumulation or conversion.
 * Any NaN in a reduction yields canonical quiet NaN (0x7fc00000); infinities and subnormals
 * retain their bits. Equal numeric values retain the first input in row-major order,
 * including zero signs. Scalar and MVE paths share this bit contract independently of
 * FP controls. LiteRT nonfinite/zero-sign behavior may differ by shape/resolver. Refs #498.
 *
 * A zero mask copies bits unchanged, including NaN payloads. Reducing a singleton axis
 * instead canonicalizes NaNs. An empty reduced domain produces -Inf; an empty output
 * performs no accesses to data buffers.
 *
 * All metadata pointers are required. Extents must be nonnegative, mask entries exactly
 * 0 or 1, and output extents equal input extents with reduced axes retained as 1.
 * Declared input/output byte counts must each fit INT32_MAX; any zero extent makes its
 * tensor count zero. Data pointers may be NULL only for zero-element tensors. Buffers
 * must be contiguous, normally aligned, adequately allocated and non-overlapping;
 * allocation capacity and overlap are caller preconditions, not runtime checks.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis_dims Four binary reduction flags.
 * @param[out] output_data Output tensor.
 * @param[in] output_dims NHWC output shape with reduced axes retained as 1.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR before any output write.
 */
arm_cmsis_nn_status arm_reduce_max_f32(const float32_t *input_data,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *axis_dims,
                                       float32_t *output_data,
                                       const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Reduces a f32 NHWC tensor to its minimum along a binary axis mask.
 *
 * Values are selected without floating-point arithmetic, accumulation or conversion.
 * Any NaN in a reduction yields canonical quiet NaN (0x7fc00000); infinities and subnormals
 * retain their bits. Equal numeric values retain the first input in row-major order,
 * including zero signs. Scalar and MVE paths share this bit contract independently of
 * FP controls. LiteRT nonfinite/zero-sign behavior may differ by shape/resolver. Refs #498.
 *
 * A zero mask copies bits unchanged, including NaN payloads. Reducing a singleton axis
 * instead canonicalizes NaNs. An empty reduced domain produces +Inf; an empty output
 * performs no accesses to data buffers.
 *
 * All metadata pointers are required. Extents must be nonnegative, mask entries exactly
 * 0 or 1, and output extents equal input extents with reduced axes retained as 1.
 * Declared input/output byte counts must each fit INT32_MAX; any zero extent makes its
 * tensor count zero. Data pointers may be NULL only for zero-element tensors. Buffers
 * must be contiguous, normally aligned, adequately allocated and non-overlapping;
 * allocation capacity and overlap are caller preconditions, not runtime checks.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis_dims Four binary reduction flags.
 * @param[out] output_data Output tensor.
 * @param[in] output_dims NHWC output shape with reduced axes retained as 1.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR before any output write.
 */
arm_cmsis_nn_status arm_reduce_min_f32(const float32_t *input_data,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *axis_dims,
                                       float32_t *output_data,
                                       const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Reduces a f32 NHWC tensor to its maximum along a binary axis mask, with TFLite REDUCE_MAX results.
 *
 * Bit-exact with TFLM's reference_ops::ReduceGeneric with init = numeric_limits<float>::lowest() and the reducer
 * `in > current ? in : current`, for every input: the reduction starts from -FLT_MAX (0xff7fffff), a NaN never
 * replaces the running value (so a window of NaNs, or of -Inf only, gives the start value), an empty
 * reduced domain gives the start value, and a zero mask folds each element into the start value rather than
 * copying it. Otherwise as @ref arm_reduce_max_f32, values are selected without floating-point arithmetic,
 * equal numeric values retain the first input in row-major order including zero signs, and scalar and MVE
 * paths agree independently of FP controls. The arguments and their checks are those of
 * @ref arm_reduce_max_f32. Refs #870.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis_dims Four binary reduction flags.
 * @param[out] output_data Output tensor.
 * @param[in] output_dims NHWC output shape with reduced axes retained as 1.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR before any output write.
 */
arm_cmsis_nn_status arm_reduce_max_tflite_f32(const float32_t *input_data,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *axis_dims,
                                              float32_t *output_data,
                                              const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Reduces a f32 NHWC tensor to its minimum along a binary axis mask, with TFLite REDUCE_MIN results.
 *
 * Bit-exact with TFLM's reference_ops::ReduceGeneric with init = numeric_limits<float>::max() and the reducer
 * `in < current ? in : current`, for every input: the reduction starts from +FLT_MAX (0x7f7fffff), a NaN never
 * replaces the running value (so a window of NaNs, or of +Inf only, gives the start value), an empty
 * reduced domain gives the start value, and a zero mask folds each element into the start value rather than
 * copying it. Otherwise as @ref arm_reduce_min_f32, values are selected without floating-point arithmetic,
 * equal numeric values retain the first input in row-major order including zero signs, and scalar and MVE
 * paths agree independently of FP controls. The arguments and their checks are those of
 * @ref arm_reduce_min_f32. Refs #870.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis_dims Four binary reduction flags.
 * @param[out] output_data Output tensor.
 * @param[in] output_dims NHWC output shape with reduced axes retained as 1.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR before any output write.
 */
arm_cmsis_nn_status arm_reduce_min_tflite_f32(const float32_t *input_data,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *axis_dims,
                                              float32_t *output_data,
                                              const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Computes the mean of a float32 tensor along the specified axes.
 *
 * Values are accumulated and divided once in float32; unlike the float16
 * variant there is no wider accumulator, so rounding error can grow with
 * the reduction length, matching arm_reduce_sum_f32. Because the
 * intermediate accumulation is itself float32, it can saturate to +/-Inf
 * even when the mean itself is representable, but whether it does depends
 * on accumulation order: a strictly sequential build keeps one running
 * sum, while vector builds -- MVE intrinsics, or compiler
 * auto-vectorization of the scalar path at -Ofast -- fold per-lane
 * partial sums, so on inputs whose partial sums exceed FLT_MAX in
 * magnitude either build may return
 * +/-Inf and the two may disagree (one finite, one Inf); when partial
 * sums of opposite sign both saturate, the vector fold can even yield
 * NaN (Inf + -Inf) from all-finite inputs. Only when every accumulation
 * order overflows -- e.g. same-signed values summing past FLT_MAX -- is
 * +/-Inf guaranteed on all builds. This is the accumulation-order
 * divergence described below taken to the extreme. NaN and Inf
 * propagate. A mean over all -0.0f inputs returns +0.0f on every build:
 * the accumulator starts at +0.0f and (+0.0f) + (-0.0f) is +0.0f under
 * round-to-nearest. Vector and scalar builds may differ in final ulps
 * because float accumulation order differs.
 *
 * Unlike arm_reduce_sum_f32 (identical signature, null checks only), this
 * kernel validates shapes and returns `ARM_CMSIS_NN_ARG_ERROR` when any
 * input dimension is less than 1, when any @p output_dims entry differs
 * from the input shape with the reduced axes collapsed to 1, or when the
 * input element count or the reduction count does not fit in int32_t.
 * @p output_data must not overlap @p input_data: each output element is
 * written after reading its whole reduction set, so an aliased write can
 * corrupt inputs still to be read.
 *
 * @param[in]   input_data   Pointer to input tensor
 * @param[in]   input_dims   Input tensor dimensions (4D NHWC)
 * @param[in]   axis_dims    4D binary axis mask (non-zero = reduce that axis)
 * @param[out]  output_data  Pointer to output tensor
 * @param[in]   output_dims  Output tensor dimensions (reduced axes have size 1)
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_nn_mean_f32(const float32_t *input_data,
                                    const cmsis_nn_dims *input_dims,
                                    const cmsis_nn_dims *axis_dims,
                                    float32_t *output_data,
                                    const cmsis_nn_dims *output_dims);

/** @} */

/**
 * @addtogroup Gather
 * @{
 */

/**
 * @brief Gather contiguous slices along an axis.
 *
 * Data rank is 1..4 and indices rank is 0..4; rank-0 indices contain one index.
 * Negative axis normalizes by input_rank; negative batch_dims normalizes by
 * coords_rank. After normalization, 0 <= batch_dims <= coords_rank and
 * batch_dims <= axis < input_rank. Leading batch dimensions must match.
 * The inferred output shape is input_shape[:axis] +
 * indices_shape[batch_dims:] + input_shape[axis + 1:].
 *
 * Shapes use the first rank fields of cmsis_nn_dims in n, h, w, c order;
 * unused fields are ignored. The inferred output rank must be 0..4, and
 * output_dims must match its leading dimensions. A rank-0 output is one element.
 * All dimension extents must be nonnegative. Input, index and output buffer
 * byte counts must each fit INT32_MAX; this is a CORE capacity limit.
 *
 * All metadata pointers are required. A NULL data, indices or output pointer is
 * accepted only when that respective buffer has zero elements. Valid empty
 * calls copy nothing. All supplied indices are checked, even for empty output.
 * Coordinates must be nonnegative and below their corresponding axis extent.
 * Invalid metadata or indices return ARG_ERROR without changing output.
 *
 * This operation preserves all bits, including NaN payloads, signed zero and
 * subnormals, independently of floating-point controls. Buffers must not overlap.
 * No scratch buffer is required. Portable copies use existing MVE copy paths
 * when enabled.
 *
 * @param[in] input_data Input data buffer.
 * @param[in] input_dims Input shape in leading-dimension order.
 * @param[in] indices_data Signed 32-bit indices.
 * @param[in] indices_dims Indices shape in leading-dimension order.
 * @param[in] params Ranks and gathering parameters.
 * @param[out] output_data Output data buffer.
 * @param[in] output_dims Inferred output shape in leading-dimension order.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_gather_f32(const float32_t *input_data,
                                   const cmsis_nn_dims *input_dims,
                                   const int32_t *indices_data,
                                   const cmsis_nn_dims *indices_dims,
                                   const cmsis_nn_gather_params *params,
                                   float32_t *output_data,
                                   const cmsis_nn_dims *output_dims);

/**
 * @brief Gather contiguous slices using coordinate tuples.
 *
 * Data rank is 1..4 and indices rank is 1..4. The final indices dimension
 * is the tuple width, which must be at least one. batch_dims is a TensorFlow-style
 * extension (not a LiteRT builtin option): 0 <= batch_dims < indices_rank,
 * batch_dims < params_rank, and batch_dims + tuple_width <= params_rank.
 * Leading batch dimensions must match. The inferred output shape is
 * indices_shape[:-1] + params_shape[batch_dims + tuple_width:].
 * Empty data with a nonempty index buffer is rejected.
 *
 * Shapes use the first rank fields of cmsis_nn_dims in n, h, w, c order;
 * unused fields are ignored. The inferred output rank must be 0..4, and
 * output_dims must match its leading dimensions. A rank-0 output is one element.
 * All dimension extents must be nonnegative. Input, index and output buffer
 * byte counts must each fit INT32_MAX; this is a CORE capacity limit.
 *
 * All metadata pointers are required. A NULL data, indices or output pointer is
 * accepted only when that respective buffer has zero elements. Valid empty
 * calls copy nothing. All supplied indices are checked, even for empty output.
 * Coordinates must be nonnegative and below their corresponding axis extent.
 * Invalid metadata or indices return ARG_ERROR without changing output.
 *
 * This operation preserves all bits, including NaN payloads, signed zero and
 * subnormals, independently of floating-point controls. Buffers must not overlap.
 * No scratch buffer is required. Portable copies use existing MVE copy paths
 * when enabled.
 *
 * @param[in] params_data Input data buffer.
 * @param[in] params_dims Input shape in leading-dimension order.
 * @param[in] indices_data Signed 32-bit indices.
 * @param[in] indices_dims Indices shape in leading-dimension order.
 * @param[in] params Ranks and gathering parameters.
 * @param[out] output_data Output data buffer.
 * @param[in] output_dims Inferred output shape in leading-dimension order.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_gather_nd_f32(const float32_t *params_data,
                                      const cmsis_nn_dims *params_dims,
                                      const int32_t *indices_data,
                                      const cmsis_nn_dims *indices_dims,
                                      const cmsis_nn_gather_nd_params *params,
                                      float32_t *output_data,
                                      const cmsis_nn_dims *output_dims);

    /** @} */

#endif /* ARM_NN_ENABLE_F32 */

#if ARM_NN_ENABLE_F16

/*
 * float16_t is IEEE 754 binary16. The Arm alternative half-precision format is
 * rejected at compile time (arm_nn_math_types_flt.h); GCC builds for cores
 * without FP16 arithmetic need -mfp16-format=ieee.
 */

/**
 * @ingroup groupElementwise
 * @brief Compute both sine and cosine of each FP16 angle in radians.
 * @param[in] input Contiguous FP16 angles. May exactly alias either output.
 * @param[out] sine Sine values, one per input angle.
 * @param[out] cosine Cosine values, one per input angle. Output ranges must be disjoint.
 * @param[in] block_size Positive element count. Each array's byte size must fit INT32_MAX.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR for null pointers, identical outputs or invalid count.
 * @note Partial overlaps are unsupported. No caller scratch is required. Signed zero is preserved for sine,
 * and its cosine is one. Nonfinite angles produce two quiet NaNs. For finite inputs under round-to-nearest,
 * each output is within one binary16 ULP of the corresponding exact function rounded to binary16.
 */
arm_cmsis_nn_status arm_nn_sincos_f16(const float16_t *input, float16_t *sine, float16_t *cosine, int32_t block_size);

/**
 * @addtogroup NNConv
 * @{
 */

/**
 * @copydoc arm_depthwise_nhwc_conv_f32
 *
 * @note Accumulation and NaN, per leg (AmbiqAI/ns-cmsis-nn#448, #830). Every leg accumulates every in-range tap in
 *       float32, starting from the bias, in tap order (ky, then kx), and rounds the sum to float16 once, before the
 *       clamp. A product of two halves is exact in float32, so an output differs from the exactly rounded sum only by
 *       the float32 rounding of its partial sums; where those are exact it is that sum rounded to float16. The routes
 *       are the `ch_mult == 1` direct kernel, on MVE float builds (ARM_MATH_MVE_FLOAT16 without
 *       ARM_MATH_AUTOVECTORIZE) the one-input-channel kernel when ctx holds what that route requires, and the generic
 *       kernel; none reads scratch. The exact-shape kernels (1D-k3, 2x5) and the to-convolution route serve only the
 *       `_acc16` entry. On MVE float builds these routes widen halves to float32 exactly whatever FPSCR.FZ16 holds, so
 *       with FZ16 set a float16 subnormal input still counts where the `_acc16` entry's float16 arithmetic flushes it;
 *       the float16 clamp still flushes a subnormal result under FZ16. No float32 partial of halves is subnormal.
 *       Under -ffast-math (the library's -Ofast) a compiler may reorder a scalar float32 sum, which can change a
 *       result only where a partial sum is inexact. NaN: on MVE builds the direct and one-input-channel kernels clamp
 *       it to the activation minimum (`vmaxnm` / `vminnm`) and the generic kernel to the maximum
 *       (`arm_nn_clamp_f16h`), so a 2x5 layer with ch_mult > 1, which took the 2x5 kernel before #830, now clamps it
 *       to the maximum; on the scalar legs the direct kernel propagates it (`arm_nn_clamp_scalar_f16`) and the
 *       generic kernel clamps it to the maximum. Unifying these under the #334 promise is a separate issue.
 */
arm_cmsis_nn_status arm_depthwise_nhwc_conv_f16(const cmsis_nn_context *ctx,
                                                const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const float16_t *input,
                                                const cmsis_nn_dims *filter_dims,
                                                const float16_t *kernel,
                                                const cmsis_nn_dims *bias_dims,
                                                const float16_t *bias,
                                                const cmsis_nn_dims *output_dims,
                                                float16_t *output);

/**
 * @copydoc arm_depthwise_nhwc_conv_f16
 *
 * @note Float16-lane entry, the fast path (AmbiqAI/ns-cmsis-nn#586, #830): on MVE float builds every route
 *       accumulates in float16 lanes from the bias with no fold, as arm_depthwise_nhwc_conv_f16 did before #586,
 *       for callers that trade accuracy for speed. On windows of at most 32 taps that is also what the default entry
 *       gave before #830. Under -ffast-math (the library's -Ofast) a compiler may vectorize a kernel row of the
 *       generic kernel and reorder its float16 sum at any window size (AmbiqAI/ns-cmsis-nn#693). Its scalar legs
 *       accumulate in float32 as the default entry's do, but take the exact-shape kernels too, whose 2x5 loop orders
 *       taps column by column and clamps before rounding. Same arguments, scratch buffer (and sizer) and return codes
 *       as arm_depthwise_nhwc_conv_f16.
 */
arm_cmsis_nn_status arm_depthwise_nhwc_conv_f16_acc16(const cmsis_nn_context *ctx,
                                                      const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const float16_t *input,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const float16_t *kernel,
                                                      const cmsis_nn_dims *bias_dims,
                                                      const float16_t *bias,
                                                      const cmsis_nn_dims *output_dims,
                                                      float16_t *output);

/**
 * @brief Basic float16 depthwise convolution, NHWC, on the generic route of arm_depthwise_conv_f16(), as a direct
 *        entry: any layer, no scratch.
 *
 * @param[in]      ctx            Unused
 * @param[in]      dw_conv_params Depthwise parameters: stride, padding, dilation, channel multiplier and activation
 * @param[in]      input_dims     Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input          Input data pointer. Data type: float16
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [1, HK, WK, C_OUT]
 * @param[in]      kernel         Filter data pointer, KC layout. Data type: float16
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]. Unused
 * @param[in]      bias           Bias data pointer, or NULL for no bias. Data type: float16
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output         Output data pointer. Data type: float16
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - dw_conv_params, a dimension or a data pointer other than bias
 *                                                      is NULL
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_depthwise_conv_f16() for a layer on this route. The _acc16 entries accumulate as
 *      arm_depthwise_conv_f16_acc16() does.
 *    - The other direct entries take the same arguments and return <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>, writing
 *      nothing, for a layer outside their gate (named in each entry's note).
 */
arm_cmsis_nn_status arm_depthwise_conv_generic_nhwc_f16(const cmsis_nn_context *ctx,
                                                        const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                        const cmsis_nn_dims *input_dims,
                                                        const float16_t *input,
                                                        const cmsis_nn_dims *filter_dims,
                                                        const float16_t *kernel,
                                                        const cmsis_nn_dims *bias_dims,
                                                        const float16_t *bias,
                                                        const cmsis_nn_dims *output_dims,
                                                        float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note Accumulates as arm_depthwise_conv_f16_acc16() does.
 */
arm_cmsis_nn_status arm_depthwise_conv_generic_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                              const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                              const cmsis_nn_dims *input_dims,
                                                              const float16_t *input,
                                                              const cmsis_nn_dims *filter_dims,
                                                              const float16_t *kernel,
                                                              const cmsis_nn_dims *bias_dims,
                                                              const float16_t *bias,
                                                              const cmsis_nn_dims *output_dims,
                                                              float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note The conv1d k3 route. Gate: arm_nn_dw_f16_is_1d_k3. On MVE float builds this entry gives the router's
 *       float32 result for the layer; the float16-lane k3 kernel is arm_depthwise_conv_1d_k3_nhwc_f16_acc16 (#830).
 */
arm_cmsis_nn_status arm_depthwise_conv_1d_k3_nhwc_f16(const cmsis_nn_context *ctx,
                                                      const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const float16_t *input,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const float16_t *kernel,
                                                      const cmsis_nn_dims *bias_dims,
                                                      const float16_t *bias,
                                                      const cmsis_nn_dims *output_dims,
                                                      float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note The conv1d k3 route, accumulating as arm_depthwise_conv_f16_acc16() does. Gate: arm_nn_dw_f16_is_1d_k3.
 */
arm_cmsis_nn_status arm_depthwise_conv_1d_k3_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                            const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                            const cmsis_nn_dims *input_dims,
                                                            const float16_t *input,
                                                            const cmsis_nn_dims *filter_dims,
                                                            const float16_t *kernel,
                                                            const cmsis_nn_dims *bias_dims,
                                                            const float16_t *bias,
                                                            const cmsis_nn_dims *output_dims,
                                                            float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note The 2x5 route. Gate: arm_nn_dw_f16_is_2x5. On MVE float builds this entry gives the router's float32 result
 *       for the layer; the float16-lane 2x5 kernel is arm_depthwise_conv_2x5_nhwc_f16_acc16 (#830).
 */
arm_cmsis_nn_status arm_depthwise_conv_2x5_nhwc_f16(const cmsis_nn_context *ctx,
                                                    const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const float16_t *input,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const float16_t *kernel,
                                                    const cmsis_nn_dims *bias_dims,
                                                    const float16_t *bias,
                                                    const cmsis_nn_dims *output_dims,
                                                    float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note The 2x5 route, accumulating as arm_depthwise_conv_f16_acc16() does. Gate: arm_nn_dw_f16_is_2x5.
 */
arm_cmsis_nn_status arm_depthwise_conv_2x5_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                          const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const float16_t *input,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const float16_t *kernel,
                                                          const cmsis_nn_dims *bias_dims,
                                                          const float16_t *bias,
                                                          const cmsis_nn_dims *output_dims,
                                                          float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note The channel-multiplier-1 route. Gate: channel multiplier 1; any stride, dilation, padding and batch.
 */
arm_cmsis_nn_status arm_depthwise_conv_direct_nhwc_f16(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float16_t *input,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float16_t *kernel,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float16_t *bias,
                                                       const cmsis_nn_dims *output_dims,
                                                       float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note The channel-multiplier-1 route, accumulating as arm_depthwise_conv_f16_acc16() does.
 */
arm_cmsis_nn_status arm_depthwise_conv_direct_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                             const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                             const cmsis_nn_dims *input_dims,
                                                             const float16_t *input,
                                                             const cmsis_nn_dims *filter_dims,
                                                             const float16_t *kernel,
                                                             const cmsis_nn_dims *bias_dims,
                                                             const float16_t *bias,
                                                             const cmsis_nn_dims *output_dims,
                                                             float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note The one-input-channel route, on MVE float builds (ARM_MATH_MVE_FLOAT16 without ARM_MATH_AUTOVECTORIZE;
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> elsewhere). Gate: arm_nn_dw_f16_is_cin1. ctx must hold at least
 *       arm_nn_dw_f16_cin1_min_ctx_size bytes (the packed filter and one patch row), 2-byte aligned;
 * <code>ARM_CMSIS_NN_ARG_ERROR</code> otherwise (the router falls back to the generic route instead). This
 *       entry's float32 kernel reads none of that ctx; the `_acc16` entry packs the filter into it (#830).
 */
arm_cmsis_nn_status arm_depthwise_conv_cin1_nhwc_f16(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float16_t *input,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float16_t *kernel,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float16_t *bias,
                                                     const cmsis_nn_dims *output_dims,
                                                     float16_t *output);

/**
 * @copydoc arm_depthwise_conv_generic_nhwc_f16
 *
 * @note The one-input-channel route, accumulating as arm_depthwise_conv_f16_acc16() does; same build, gate and
 *       ctx conditions as arm_depthwise_conv_cin1_nhwc_f16.
 *
 * @note NaN (ARM_NN_HAS_MAT_MULT_FLT_NAN_PROPAGATION): where this entry's route runs a float matmul product
 *       (on MVE builds, arm_nn_mat_mult_nt_n_packed_f16_acc16), the product's clamp passes a NaN accumulator
 *       through on every leg: a NaN input, weight or bias, or an inf * 0 or inf - inf in the dot product, yields
 *       NaN at that output. Only the NaN-ness is guaranteed, not the payload (Helium arithmetic returns the default
 *       NaN). An infinite accumulator saturates to the activation bounds. Routes that clamp on their own keep their
 *       documented behaviour.
 */
arm_cmsis_nn_status arm_depthwise_conv_cin1_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                           const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const float16_t *input,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const float16_t *kernel,
                                                           const cmsis_nn_dims *bias_dims,
                                                           const float16_t *bias,
                                                           const cmsis_nn_dims *output_dims,
                                                           float16_t *output);

/**
 * @copydoc arm_depthwise_conv_f32
 *
 * @note Accumulation and NaN, per leg (AmbiqAI/ns-cmsis-nn#448, #830). Every leg accumulates every in-range tap in
 *       float32, starting from the bias, in tap order (ky, then kx), and rounds the sum to float16 once, before the
 *       clamp. A product of two halves is exact in float32, so an output differs from the exactly rounded sum only by
 *       the float32 rounding of its partial sums; where those are exact it is that sum rounded to float16. The routes
 *       are the `ch_mult == 1` direct kernel, on MVE float builds (ARM_MATH_MVE_FLOAT16 without
 *       ARM_MATH_AUTOVECTORIZE) the one-input-channel kernel when ctx holds what that route requires, and the generic
 *       kernel; none reads scratch. The exact-shape kernels (1D-k3, 2x5) and the to-convolution route serve only the
 *       `_acc16` entry. On MVE float builds these routes widen halves to float32 exactly whatever FPSCR.FZ16 holds, so
 *       with FZ16 set a float16 subnormal input still counts where the `_acc16` entry's float16 arithmetic flushes it;
 *       the float16 clamp still flushes a subnormal result under FZ16. No float32 partial of halves is subnormal.
 *       Under -ffast-math (the library's -Ofast) a compiler may reorder a scalar float32 sum, which can change a
 *       result only where a partial sum is inexact. NaN: on MVE builds the direct and one-input-channel kernels clamp
 *       it to the activation minimum (`vmaxnm` / `vminnm`) and the generic kernel to the maximum
 *       (`arm_nn_clamp_f16h`), so a 2x5 layer with ch_mult > 1, which took the 2x5 kernel before #830, now clamps it
 *       to the maximum; on the scalar legs the direct kernel propagates it (`arm_nn_clamp_scalar_f16`) and the
 *       generic kernel clamps it to the maximum. Unifying these under the #334 promise is a separate issue.
 */
arm_cmsis_nn_status arm_depthwise_conv_f16(const cmsis_nn_context *ctx,
                                           const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                           const cmsis_nn_dims *input_dims,
                                           const float16_t *input,
                                           const cmsis_nn_dims *filter_dims,
                                           const float16_t *kernel,
                                           const cmsis_nn_dims *bias_dims,
                                           const float16_t *bias,
                                           const cmsis_nn_dims *output_dims,
                                           float16_t *output,
                                           arm_nn_tensor_layout layout);

/**
 * @copydoc arm_depthwise_conv_f16
 *
 * @note Float16-lane entry, the fast path (AmbiqAI/ns-cmsis-nn#586, #830): on MVE float builds every route
 *       accumulates in float16 lanes from the bias with no fold, as arm_depthwise_conv_f16 did before #586,
 *       for callers that trade accuracy for speed. On windows of at most 32 taps that is also what the default entry
 *       gave before #830. Under -ffast-math (the library's -Ofast) a compiler may vectorize a kernel row of the
 *       generic kernel and reorder its float16 sum at any window size (AmbiqAI/ns-cmsis-nn#693). Its scalar legs
 *       accumulate in float32 as the default entry's do, but take the exact-shape kernels too, whose 2x5 loop orders
 *       taps column by column and clamps before rounding. Same arguments, scratch buffer (and sizer) and return codes
 *       as arm_depthwise_conv_f16.
 */
arm_cmsis_nn_status arm_depthwise_conv_f16_acc16(const cmsis_nn_context *ctx,
                                                 const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                 const cmsis_nn_dims *input_dims,
                                                 const float16_t *input,
                                                 const cmsis_nn_dims *filter_dims,
                                                 const float16_t *kernel,
                                                 const cmsis_nn_dims *bias_dims,
                                                 const float16_t *bias,
                                                 const cmsis_nn_dims *output_dims,
                                                 float16_t *output,
                                                 arm_nn_tensor_layout layout);

/**
 * @copydoc arm_depthwise_conv_wrapper_f32
 *
 * @note Accumulation and NaN, per leg (AmbiqAI/ns-cmsis-nn#448, #830). Every leg accumulates every in-range tap in
 *       float32, starting from the bias, in tap order (ky, then kx), and rounds the sum to float16 once, before the
 *       clamp. A product of two halves is exact in float32, so an output differs from the exactly rounded sum only by
 *       the float32 rounding of its partial sums; where those are exact it is that sum rounded to float16. The routes
 *       are the `ch_mult == 1` direct kernel, on MVE float builds (ARM_MATH_MVE_FLOAT16 without
 *       ARM_MATH_AUTOVECTORIZE) the one-input-channel kernel when ctx holds what that route requires, and the generic
 *       kernel; none reads scratch. The exact-shape kernels (1D-k3, 2x5) and the to-convolution route serve only the
 *       `_acc16` entry. On MVE float builds these routes widen halves to float32 exactly whatever FPSCR.FZ16 holds, so
 *       with FZ16 set a float16 subnormal input still counts where the `_acc16` entry's float16 arithmetic flushes it;
 *       the float16 clamp still flushes a subnormal result under FZ16. No float32 partial of halves is subnormal.
 *       Under -ffast-math (the library's -Ofast) a compiler may reorder a scalar float32 sum, which can change a
 *       result only where a partial sum is inexact. NaN: on MVE builds the direct and one-input-channel kernels clamp
 *       it to the activation minimum (`vmaxnm` / `vminnm`) and the generic kernel to the maximum
 *       (`arm_nn_clamp_f16h`), so a 2x5 layer with ch_mult > 1, which took the 2x5 kernel before #830, now clamps it
 *       to the maximum; on the scalar legs the direct kernel propagates it (`arm_nn_clamp_scalar_f16`) and the
 *       generic kernel clamps it to the maximum. Unifying these under the #334 promise is a separate issue.
 */
arm_cmsis_nn_status arm_depthwise_conv_wrapper_f16(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const float16_t *input,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const float16_t *kernel,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const float16_t *bias,
                                                   const cmsis_nn_dims *output_dims,
                                                   float16_t *output);

/**
 * @copydoc arm_depthwise_conv_wrapper_f16
 *
 * @note Float16-lane entry, the fast path (AmbiqAI/ns-cmsis-nn#586, #830): on MVE float builds every route
 *       accumulates in float16 lanes from the bias with no fold, as arm_depthwise_conv_wrapper_f16 did before #586,
 *       for callers that trade accuracy for speed. On windows of at most 32 taps that is also what the default entry
 *       gave before #830. Under -ffast-math (the library's -Ofast) a compiler may vectorize a kernel row of the
 *       generic kernel and reorder its float16 sum at any window size (AmbiqAI/ns-cmsis-nn#693). Its scalar legs
 *       accumulate in float32 as the default entry's do, but take the exact-shape kernels too, whose 2x5 loop orders
 *       taps column by column and clamps before rounding. Same arguments, scratch buffer (and sizer) and return codes
 *       as arm_depthwise_conv_wrapper_f16.
 */
arm_cmsis_nn_status arm_depthwise_conv_wrapper_f16_acc16(const cmsis_nn_context *ctx,
                                                         const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                         const cmsis_nn_dims *input_dims,
                                                         const float16_t *input,
                                                         const cmsis_nn_dims *filter_dims,
                                                         const float16_t *kernel,
                                                         const cmsis_nn_dims *bias_dims,
                                                         const float16_t *bias,
                                                         const cmsis_nn_dims *output_dims,
                                                         float16_t *output);

/**
 * @copydoc arm_depthwise_conv_f32_get_buffer_size
 * @note On MVE float16 builds, eligible one-input-channel routes include space for the packed filter and at least
 *       one patch row. Larger existing allocations are retained to allow processing multiple rows per step.
 */
int32_t arm_depthwise_conv_f16_get_buffer_size(const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                               const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *filter_dims,
                                               const cmsis_nn_dims *output_dims,
                                               arm_nn_tensor_layout layout);

/**
 * @copydoc arm_depthwise_conv_wrapper_f32_get_buffer_size
 */
int32_t arm_depthwise_conv_wrapper_f16_get_buffer_size(const cmsis_nn_dw_conv_params_f16 *dw_conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const cmsis_nn_dims *output_dims);

/**
 * @brief Convolution, NHWC layout.
 *
 * @note Dimensions must be nonnegative and batch/channel/filter metadata must agree. Stride and dilation
 *       are positive; padding is nonnegative. Nonempty work requires positive input spatial/filter/channel
 *       extents and representable accessed products and coordinates. Invalid arguments return ARG_ERROR
 *       without output writes. Valid zero batch or output spatial extent returns SUCCESS without tensor access.
 *       Generic output windows are explicit and out-of-input taps are clipped; an unsafe specialization is
 *       declined rather than imposing a derived output shape. Pointer validity, aliasing and allocation lengths
 *       remain the caller's responsibility. Bias may be NULL.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format: [N, H, W, C_IN].
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN / groups].
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format: [N, H, W, C_OUT].
 * @param[out]    output_data Pointer to the output tensor data.
 *
 * @note When `conv_params->weight_format` is set to
 *       `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`, every single-group convolution path, including
 *       the 1xN kernels and the generic fallback that runs without scratch,
 *       interprets @p filter_data as an already prepacked `NTxN` RHS buffer
 *       instead of the standard public filter layout.
 *
 * Standard filters use `[C_OUT, HK, WK, C_IN / groups]`, with groups inferred from the input and filter channels.
 * Input and output channels must be positive and divisible by groups. Input and output batches must match;
 * matching zero batches or zero output spatial extents select a successful no-op. Kernel extents must be positive.
 * Grouped convolution uses no scratch and requires standard weights.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments, or
 *         `ARM_CMSIS_NN_NO_IMPL_ERROR` for grouped packed weights.
 */
arm_cmsis_nn_status arm_convolve_nhwc_f16(const cmsis_nn_context *ctx,
                                          const cmsis_nn_conv_params_f16 *conv_params,
                                          const cmsis_nn_dims *input_dims,
                                          const float16_t *input_data,
                                          const cmsis_nn_dims *filter_dims,
                                          const float16_t *filter_data,
                                          const cmsis_nn_dims *bias_dims,
                                          const float16_t *bias_data,
                                          const cmsis_nn_dims *output_dims,
                                          float16_t *output_data);

/**
 * @brief Fast float16 grouped convolution for a receptive field of at most eight elements.
 *
 * @param[in,out] ctx         Unused; no scratch buffer is required.
 * @param[in]     conv_params Convolution parameters. Padding must be zero and weights must use the standard format.
 * @param[in]     input_dims  Input dimensions in `[N, H, W, C_IN]` order. A positive `N` must equal the output batch.
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter dimensions in `[C_OUT, H_K, W_K, C_IN / groups]` order.
 * @param[in]     filter_data Pointer to the standard-format filter tensor data.
 * @param[in]     bias_dims   Unused.
 * @param[in]     bias_data   Optional bias tensor with `C_OUT` elements.
 * @param[in]     output_dims Output dimensions in `[N, H, W, C_OUT]` order. Zero batch or spatial dimensions select a
 *                            successful no-op; negative dimensions are invalid.
 * @param[out]    output_data Pointer to the output tensor data.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, `ARM_CMSIS_NN_ARG_ERROR` for NULL required pointers, negative dimensions,
 *         invalid grouped channels or unrepresentable tensor sizes. Unsupported shapes, weight formats and targets
 *         return `ARM_CMSIS_NN_NO_IMPL_ERROR`.
 */
arm_cmsis_nn_status arm_convolve_f16_fast_small_kernel(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_conv_params_f16 *conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float16_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float16_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float16_t *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       float16_t *output_data);

/**
 * @brief Float16 grouped convolution with one input and one output channel per group.
 *
 * This is the Conv2D-layout equivalent of depthwise convolution with channel multiplier one. The filter must use
 * standard `[C_OUT, H_K, W_K, 1]` layout. Stride and dilation must be positive, and padding must be nonnegative.
 *
 * @param[in,out] ctx         Unused; no scratch buffer is required.
 * @param[in]     conv_params Convolution parameters. Stride and dilation must be positive, and weights must use the
 *                            standard format.
 * @param[in]     input_dims  Input dimensions in `[N, H, W, C_IN]` order. Spatial and channel dimensions must be
 *                            positive; a zero batch selects a successful no-op, and a positive `N` must equal the
 *                            output batch.
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter dimensions in `[C_OUT, H_K, W_K, 1]` order. `C_OUT` must equal `C_IN`, and spatial
 *                            dimensions must be positive.
 * @param[in]     filter_data Pointer to the standard-format filter tensor data.
 * @param[in]     bias_dims   Unused.
 * @param[in]     bias_data   Optional bias tensor with `C_OUT` elements.
 * @param[in]     output_dims Output dimensions in `[N, H, W, C_IN]` order. Zero batch or spatial dimensions select a
 *                            successful no-op; negative dimensions are invalid.
 * @param[out]    output_data Pointer to the output tensor data.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or for zero-sized work, `ARM_CMSIS_NN_ARG_ERROR` for NULL required
 *         pointers, invalid dimensions, unrepresentable tensor sizes, or invalid per-group channel counts, or
 *         `ARM_CMSIS_NN_NO_IMPL_ERROR` when packed weights are requested.
 */
arm_cmsis_nn_status arm_convolve_f16_group_ch_mult_1(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f16 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float16_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float16_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float16_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float16_t *output_data);

/**
 * @copydoc arm_convolve_nhwc_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_convolve_nhwc_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_convolve_nhwc_f16.
 */
arm_cmsis_nn_status arm_convolve_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                const cmsis_nn_conv_params_f16 *conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const float16_t *input_data,
                                                const cmsis_nn_dims *filter_dims,
                                                const float16_t *filter_data,
                                                const cmsis_nn_dims *bias_dims,
                                                const float16_t *bias_data,
                                                const cmsis_nn_dims *output_dims,
                                                float16_t *output_data);

/**
 * @brief Convolution, dispatch by layout.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format depends on @p layout.
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions. Format depends on @p layout.
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format depends on @p layout.
 * @param[out]    output_data Pointer to the output tensor data.
 * @param[in]     layout      Tensor layout selector. Current float APIs require `ARM_NN_LAYOUT_NHWC`.
 *
 * @note When `conv_params->weight_format` is set to
 *       `ARM_NN_WEIGHT_FORMAT_NT_N_PACKED`, every single-group convolution path, including
 *       the 1xN kernels and the generic fallback that runs without scratch,
 *       interprets @p filter_data as an already prepacked `NTxN` RHS buffer
 *       instead of the standard public filter layout.
 *
 * Standard filters use `[C_OUT, HK, WK, C_IN / groups]`, with groups inferred from the input and filter channels.
 * Input and output channels must be positive and divisible by groups. Input and output batches must match;
 * matching zero batches or zero output spatial extents select a successful no-op. Kernel extents must be positive.
 * Grouped convolution uses no scratch and requires standard weights.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments, or
 *         `ARM_CMSIS_NN_NO_IMPL_ERROR` for grouped packed weights.
 *
 * @note Accumulation width per leg. Scalar leg (non-MVE builds and ARM_MATH_AUTOVECTORIZE): the
 *       direct OHWI / NT_N_PACKED fallback accumulates bias and every tap in float32 and rounds to
 *       float16 once at the store (AmbiqAI/ns-cmsis-nn#449, #457); the 1x1, 1xN and patch-GEMM
 *       paths go through arm_nn_mat_mult_nt_t_f16 / arm_nn_mat_mult_nt_n_packed_f16, whose scalar
 *       legs do the same, as do the 1xN no-padding OHWI region and the k=3 / k=5 conv1d
 *       specializations (#465). MVE leg: the direct small-C kernel accumulates in float32 (widened
 *       lanes); the direct OHWI / NT_N_PACKED fallback, every matmul-backed path (1x1, 1xN,
 *       patch-GEMM), the 1xN no-padding region and the conv1d specializations use blockwise float16 accumulation
 *       (AmbiqAI/ns-cmsis-nn#586, superseding #446's float16-lane choice for the MVE legs): in the kernel's own tap
 *       order an accumulator lane sums at most 32 taps in float16, then the partial is widened exactly and added into
 *       a float32 accumulator. The float32 sum rounds to float16 once, before the clamp. The `_acc16` entry keeps
 *       float16 lanes throughout. Grouped convolution (`groups > 1`) adds two helpers that widen on both legs:
 *       `arm_convolve_f16_fast_small_kernel` and `arm_convolve_f16_group_ch_mult_1` accumulate bias and every tap in
 *       float32 and round to float16 once at the store. The generic grouped fallback follows the direct fallback:
 *       float32 on the scalar leg and the selected blockwise or `_acc16` policy under MVE.
 */
arm_cmsis_nn_status arm_convolve_f16(const cmsis_nn_context *ctx,
                                     const cmsis_nn_conv_params_f16 *conv_params,
                                     const cmsis_nn_dims *input_dims,
                                     const float16_t *input_data,
                                     const cmsis_nn_dims *filter_dims,
                                     const float16_t *filter_data,
                                     const cmsis_nn_dims *bias_dims,
                                     const float16_t *bias_data,
                                     const cmsis_nn_dims *output_dims,
                                     float16_t *output_data,
                                     arm_nn_tensor_layout layout);

/**
 * @copydoc arm_convolve_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_convolve_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_convolve_f16.
 */
arm_cmsis_nn_status arm_convolve_f16_acc16(const cmsis_nn_context *ctx,
                                           const cmsis_nn_conv_params_f16 *conv_params,
                                           const cmsis_nn_dims *input_dims,
                                           const float16_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const float16_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const float16_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           float16_t *output_data,
                                           arm_nn_tensor_layout layout);

/**
 * @brief Convolution wrapper using the CMSIS-NN baseline path.
 *
 * @param[in,out] ctx         Function context that may hold a temporary scratch buffer.
 * @param[in]     conv_params Convolution parameters (stride, padding, dilation and activation clamp).
 * @param[in]     input_dims  Input tensor dimensions. Format: [N, H, W, C_IN].
 * @param[in]     input_data  Pointer to the input tensor data.
 * @param[in]     filter_dims Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN / groups].
 * @param[in]     filter_data Pointer to the filter tensor data.
 * @param[in]     bias_dims   Bias tensor dimensions. Format: [C_OUT].
 * @param[in]     bias_data   Optional bias tensor data.
 * @param[in]     output_dims Output tensor dimensions. Format: [N, H, W, C_OUT].
 * @param[out]    output_data Pointer to the output tensor data.
 *
 * Standard filters use `[C_OUT, HK, WK, C_IN / groups]`, with groups inferred from the input and filter channels.
 * Input and output channels must be positive and divisible by groups. Input and output batches must match;
 * matching zero batches or zero output spatial extents select a successful no-op. Kernel extents must be positive.
 * Grouped convolution uses no scratch and requires standard weights.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success, `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments, or
 *         `ARM_CMSIS_NN_NO_IMPL_ERROR` for grouped packed weights.
 */
arm_cmsis_nn_status arm_convolve_wrapper_f16(const cmsis_nn_context *ctx,
                                             const cmsis_nn_conv_params_f16 *conv_params,
                                             const cmsis_nn_dims *input_dims,
                                             const float16_t *input_data,
                                             const cmsis_nn_dims *filter_dims,
                                             const float16_t *filter_data,
                                             const cmsis_nn_dims *bias_dims,
                                             const float16_t *bias_data,
                                             const cmsis_nn_dims *output_dims,
                                             float16_t *output_data);

/**
 * @copydoc arm_convolve_wrapper_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_convolve_wrapper_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_convolve_wrapper_f16.
 */
arm_cmsis_nn_status arm_convolve_wrapper_f16_acc16(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_conv_params_f16 *conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const float16_t *input_data,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const float16_t *filter_data,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const float16_t *bias_data,
                                                   const cmsis_nn_dims *output_dims,
                                                   float16_t *output_data);

/**
 * @copydoc arm_convolve_1x1_nhwc_f32
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_f16(const cmsis_nn_context *ctx,
                                              const cmsis_nn_conv_params_f16 *conv_params,
                                              const cmsis_nn_dims *input_dims,
                                              const float16_t *input_data,
                                              const cmsis_nn_dims *filter_dims,
                                              const float16_t *filter_data,
                                              const cmsis_nn_dims *bias_dims,
                                              const float16_t *bias_data,
                                              const cmsis_nn_dims *output_dims,
                                              float16_t *output_data);

/**
 * @copydoc arm_convolve_1x1_nhwc_f16
 *
 * @note For ARM_NN_WEIGHT_FORMAT_STANDARD filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters.
 *       A filter other than 1x1, or any padding, returns <code>ARM_CMSIS_NN_ARG_ERROR</code>, as the format-agnostic
 *       function does; the filter format is checked first.
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_ohwi_f16(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_conv_params_f16 *conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const float16_t *input_data,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const float16_t *filter_data,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const float16_t *bias_data,
                                                   const cmsis_nn_dims *output_dims,
                                                   float16_t *output_data);

/**
 * @copydoc arm_convolve_1x1_nhwc_f16
 *
 * @note For ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_STANDARD filters.
 *       A filter other than 1x1, or any padding, returns <code>ARM_CMSIS_NN_ARG_ERROR</code>, as the format-agnostic
 *       function does; the filter format is checked first.
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_packed_f16(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f16 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float16_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float16_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float16_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float16_t *output_data);

/**
 * @copydoc arm_convolve_1x1_nhwc_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_convolve_1x1_nhwc_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_convolve_1x1_nhwc_f16.
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                    const cmsis_nn_conv_params_f16 *conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const float16_t *input_data,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const float16_t *filter_data,
                                                    const cmsis_nn_dims *bias_dims,
                                                    const float16_t *bias_data,
                                                    const cmsis_nn_dims *output_dims,
                                                    float16_t *output_data);

/**
 * @copydoc arm_convolve_1x1_nhwc_f16_acc16
 *
 * @note For ARM_NN_WEIGHT_FORMAT_STANDARD filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters.
 *       A filter other than 1x1, or any padding, returns <code>ARM_CMSIS_NN_ARG_ERROR</code>, as the format-agnostic
 *       function does; the filter format is checked first.
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_ohwi_f16_acc16(const cmsis_nn_context *ctx,
                                                         const cmsis_nn_conv_params_f16 *conv_params,
                                                         const cmsis_nn_dims *input_dims,
                                                         const float16_t *input_data,
                                                         const cmsis_nn_dims *filter_dims,
                                                         const float16_t *filter_data,
                                                         const cmsis_nn_dims *bias_dims,
                                                         const float16_t *bias_data,
                                                         const cmsis_nn_dims *output_dims,
                                                         float16_t *output_data);

/**
 * @copydoc arm_convolve_1x1_nhwc_f16_acc16
 *
 * @note For ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_STANDARD filters.
 *       A filter other than 1x1, or any padding, returns <code>ARM_CMSIS_NN_ARG_ERROR</code>, as the format-agnostic
 *       function does; the filter format is checked first.
 */
arm_cmsis_nn_status arm_convolve_1x1_nhwc_packed_f16_acc16(const cmsis_nn_context *ctx,
                                                           const cmsis_nn_conv_params_f16 *conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const float16_t *input_data,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const float16_t *filter_data,
                                                           const cmsis_nn_dims *bias_dims,
                                                           const float16_t *bias_data,
                                                           const cmsis_nn_dims *output_dims,
                                                           float16_t *output_data);

/**
 * @copydoc arm_convolve_1x1_f32
 */
arm_cmsis_nn_status arm_convolve_1x1_f16(const cmsis_nn_context *ctx,
                                         const cmsis_nn_conv_params_f16 *conv_params,
                                         const cmsis_nn_dims *input_dims,
                                         const float16_t *input_data,
                                         const cmsis_nn_dims *filter_dims,
                                         const float16_t *filter_data,
                                         const cmsis_nn_dims *bias_dims,
                                         const float16_t *bias_data,
                                         const cmsis_nn_dims *output_dims,
                                         float16_t *output_data,
                                         arm_nn_tensor_layout layout);

/**
 * @copydoc arm_convolve_1x1_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_convolve_1x1_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_convolve_1x1_f16.
 */
arm_cmsis_nn_status arm_convolve_1x1_f16_acc16(const cmsis_nn_context *ctx,
                                               const cmsis_nn_conv_params_f16 *conv_params,
                                               const cmsis_nn_dims *input_dims,
                                               const float16_t *input_data,
                                               const cmsis_nn_dims *filter_dims,
                                               const float16_t *filter_data,
                                               const cmsis_nn_dims *bias_dims,
                                               const float16_t *bias_data,
                                               const cmsis_nn_dims *output_dims,
                                               float16_t *output_data,
                                               arm_nn_tensor_layout layout);

/**
 * @copydoc arm_convolve_1_x_n_nhwc_f32
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_f16(const cmsis_nn_context *ctx,
                                                const cmsis_nn_conv_params_f16 *conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const float16_t *input_data,
                                                const cmsis_nn_dims *filter_dims,
                                                const float16_t *filter_data,
                                                const cmsis_nn_dims *bias_dims,
                                                const float16_t *bias_data,
                                                const cmsis_nn_dims *output_dims,
                                                float16_t *output_data);

/**
 * @copydoc arm_convolve_1_x_n_nhwc_f16
 *
 * @note For ARM_NN_WEIGHT_FORMAT_STANDARD filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters.
 *       A missing ctx, a layer that is not 1xN or an input depth that differs from the filter's returns
 *       <code>ARM_CMSIS_NN_ARG_ERROR</code> before the filter format is checked, and a ctx smaller than the size query
 *       returns it after; as the format-agnostic function does.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_ohwi_f16(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f16 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float16_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float16_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float16_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float16_t *output_data);

/**
 * @copydoc arm_convolve_1_x_n_nhwc_f16
 *
 * @note For ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_STANDARD filters.
 *       A missing ctx, a layer that is not 1xN or an input depth that differs from the filter's returns
 *       <code>ARM_CMSIS_NN_ARG_ERROR</code> before the filter format is checked, and a ctx smaller than the size query
 *       returns it after; as the format-agnostic function does.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_packed_f16(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_conv_params_f16 *conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float16_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float16_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float16_t *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       float16_t *output_data);

/**
 * @copydoc arm_convolve_1_x_n_nhwc_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_convolve_1_x_n_nhwc_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_convolve_1_x_n_nhwc_f16.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                      const cmsis_nn_conv_params_f16 *conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const float16_t *input_data,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const float16_t *filter_data,
                                                      const cmsis_nn_dims *bias_dims,
                                                      const float16_t *bias_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float16_t *output_data);

/**
 * @copydoc arm_convolve_1_x_n_nhwc_f16_acc16
 *
 * @note For ARM_NN_WEIGHT_FORMAT_STANDARD filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters.
 *       A missing ctx, a layer that is not 1xN or an input depth that differs from the filter's returns
 *       <code>ARM_CMSIS_NN_ARG_ERROR</code> before the filter format is checked, and a ctx smaller than the size query
 *       returns it after; as the format-agnostic function does.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_ohwi_f16_acc16(const cmsis_nn_context *ctx,
                                                           const cmsis_nn_conv_params_f16 *conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const float16_t *input_data,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const float16_t *filter_data,
                                                           const cmsis_nn_dims *bias_dims,
                                                           const float16_t *bias_data,
                                                           const cmsis_nn_dims *output_dims,
                                                           float16_t *output_data);

/**
 * @copydoc arm_convolve_1_x_n_nhwc_f16_acc16
 *
 * @note For ARM_NN_WEIGHT_FORMAT_NT_N_PACKED filters only, so that an image links only that format's kernels; returns
 *       <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing for ARM_NN_WEIGHT_FORMAT_STANDARD filters.
 *       A missing ctx, a layer that is not 1xN or an input depth that differs from the filter's returns
 *       <code>ARM_CMSIS_NN_ARG_ERROR</code> before the filter format is checked, and a ctx smaller than the size query
 *       returns it after; as the format-agnostic function does.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_nhwc_packed_f16_acc16(const cmsis_nn_context *ctx,
                                                             const cmsis_nn_conv_params_f16 *conv_params,
                                                             const cmsis_nn_dims *input_dims,
                                                             const float16_t *input_data,
                                                             const cmsis_nn_dims *filter_dims,
                                                             const float16_t *filter_data,
                                                             const cmsis_nn_dims *bias_dims,
                                                             const float16_t *bias_data,
                                                             const cmsis_nn_dims *output_dims,
                                                             float16_t *output_data);

/**
 * @copydoc arm_convolve_1_x_n_f32
 *
 * @note Accumulation width per leg. Scalar leg (non-MVE builds and ARM_MATH_AUTOVECTORIZE): bias and every product
 *       accumulate in float32 and round to float16 once (AmbiqAI/ns-cmsis-nn#449, #465). MVE leg: the padded regions go
 *       through the matmul helpers; the no-padding region goes through a strided kernel, or row by row, read in
 *       place, through the same matmul helpers (see the routing note above); all with blockwise float16 accumulation
 * (AmbiqAI/ns-cmsis-nn#586, superseding #446's float16-lane choice for the MVE legs): in the kernel's own tap order an
 * accumulator lane sums at most 32 taps in float16 (the bias, where the kernel starts from it, opens the first block),
 * then the partial is widened exactly and added into a float32 accumulator; the float32 sum rounds to float16 once,
 * before the clamp. An accumulator of at most 32 taps gives exactly the float16-lane result. The `_acc16` entry keeps
 * float16 lanes throughout. The padded regions multiply a zero-padded patch row, so their outputs count the padded taps
 * as well.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_f16(const cmsis_nn_context *ctx,
                                           const cmsis_nn_conv_params_f16 *conv_params,
                                           const cmsis_nn_dims *input_dims,
                                           const float16_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const float16_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const float16_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           float16_t *output_data,
                                           arm_nn_tensor_layout layout);

/**
 * @copydoc arm_convolve_1_x_n_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_convolve_1_x_n_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_convolve_1_x_n_f16.
 */
arm_cmsis_nn_status arm_convolve_1_x_n_f16_acc16(const cmsis_nn_context *ctx,
                                                 const cmsis_nn_conv_params_f16 *conv_params,
                                                 const cmsis_nn_dims *input_dims,
                                                 const float16_t *input_data,
                                                 const cmsis_nn_dims *filter_dims,
                                                 const float16_t *filter_data,
                                                 const cmsis_nn_dims *bias_dims,
                                                 const float16_t *bias_data,
                                                 const cmsis_nn_dims *output_dims,
                                                 float16_t *output_data,
                                                 arm_nn_tensor_layout layout);

/**
 * @copydoc arm_convolve_f32_get_buffer_size
 * @note Grouped convolution and invalid grouped-channel shapes require zero scratch.
 */
int32_t arm_convolve_f16_get_buffer_size(const cmsis_nn_conv_params_f16 *conv_params,
                                         const cmsis_nn_dims *input_dims,
                                         const cmsis_nn_dims *filter_dims,
                                         const cmsis_nn_dims *output_dims,
                                         arm_nn_tensor_layout layout);

/**
 * @copydoc arm_convolve_wrapper_f32_get_buffer_size
 */
int32_t arm_convolve_wrapper_f16_get_buffer_size(const cmsis_nn_conv_params_f16 *conv_params,
                                                 const cmsis_nn_dims *input_dims,
                                                 const cmsis_nn_dims *filter_dims,
                                                 const cmsis_nn_dims *output_dims);

/**
 * @copydoc arm_convolve_1x1_f32_get_buffer_size
 */
int32_t arm_convolve_1x1_f16_get_buffer_size(const cmsis_nn_conv_params_f16 *conv_params,
                                             const cmsis_nn_dims *input_dims,
                                             const cmsis_nn_dims *filter_dims,
                                             const cmsis_nn_dims *output_dims,
                                             arm_nn_tensor_layout layout);

/**
 * @copydoc arm_convolve_1_x_n_f32_get_buffer_size
 */
int32_t arm_convolve_1_x_n_f16_get_buffer_size(const cmsis_nn_conv_params_f16 *conv_params,
                                               const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *filter_dims,
                                               const cmsis_nn_dims *output_dims,
                                               arm_nn_tensor_layout layout);

/**
 * @copydoc arm_convolve_1d_k5_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k5_nhwc_ohwi_f16(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f16 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float16_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float16_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float16_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float16_t *output_data);

/**
 * @copydoc arm_convolve_1d_k5_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k5_nhwc_ohwi_f16_acc16(const cmsis_nn_context *ctx,
                                                           const cmsis_nn_conv_params_f16 *conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const float16_t *input_data,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const float16_t *filter_data,
                                                           const cmsis_nn_dims *bias_dims,
                                                           const float16_t *bias_data,
                                                           const cmsis_nn_dims *output_dims,
                                                           float16_t *output_data);

/**
 * @copydoc arm_convolve_1d_k5_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k5_nhwc_packed_f16(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_conv_params_f16 *conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float16_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float16_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float16_t *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       float16_t *output_data);

/**
 * @copydoc arm_convolve_1d_k5_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k5_nhwc_packed_f16_acc16(const cmsis_nn_context *ctx,
                                                             const cmsis_nn_conv_params_f16 *conv_params,
                                                             const cmsis_nn_dims *input_dims,
                                                             const float16_t *input_data,
                                                             const cmsis_nn_dims *filter_dims,
                                                             const float16_t *filter_data,
                                                             const cmsis_nn_dims *bias_dims,
                                                             const float16_t *bias_data,
                                                             const cmsis_nn_dims *output_dims,
                                                             float16_t *output_data);

/**
 * @copydoc arm_convolve_1d_k3_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k3_nhwc_ohwi_f16(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params_f16 *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const float16_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const float16_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const float16_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     float16_t *output_data);

/**
 * @copydoc arm_convolve_1d_k3_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k3_nhwc_ohwi_f16_acc16(const cmsis_nn_context *ctx,
                                                           const cmsis_nn_conv_params_f16 *conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const float16_t *input_data,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const float16_t *filter_data,
                                                           const cmsis_nn_dims *bias_dims,
                                                           const float16_t *bias_data,
                                                           const cmsis_nn_dims *output_dims,
                                                           float16_t *output_data);

/**
 * @copydoc arm_convolve_1d_k3_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k3_nhwc_packed_f16(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_conv_params_f16 *conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float16_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float16_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float16_t *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       float16_t *output_data);

/**
 * @copydoc arm_convolve_1d_k3_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_1d_k3_nhwc_packed_f16_acc16(const cmsis_nn_context *ctx,
                                                             const cmsis_nn_conv_params_f16 *conv_params,
                                                             const cmsis_nn_dims *input_dims,
                                                             const float16_t *input_data,
                                                             const cmsis_nn_dims *filter_dims,
                                                             const float16_t *filter_data,
                                                             const cmsis_nn_dims *bias_dims,
                                                             const float16_t *bias_data,
                                                             const cmsis_nn_dims *output_dims,
                                                             float16_t *output_data);

/**
 * @copydoc arm_convolve_small_c_nhwc_f32
 */
arm_cmsis_nn_status arm_convolve_small_c_nhwc_f16(const cmsis_nn_context *ctx,
                                                  const cmsis_nn_conv_params_f16 *conv_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const float16_t *input_data,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const float16_t *filter_data,
                                                  const cmsis_nn_dims *bias_dims,
                                                  const float16_t *bias_data,
                                                  const cmsis_nn_dims *output_dims,
                                                  float16_t *output_data);

/**
 * @copydoc arm_convolve_patch_gemm_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_patch_gemm_nhwc_ohwi_f16(const cmsis_nn_context *ctx,
                                                          const cmsis_nn_conv_params_f16 *conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const float16_t *input_data,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const float16_t *filter_data,
                                                          const cmsis_nn_dims *bias_dims,
                                                          const float16_t *bias_data,
                                                          const cmsis_nn_dims *output_dims,
                                                          float16_t *output_data);

/**
 * @copydoc arm_convolve_patch_gemm_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_patch_gemm_nhwc_ohwi_f16_acc16(const cmsis_nn_context *ctx,
                                                                const cmsis_nn_conv_params_f16 *conv_params,
                                                                const cmsis_nn_dims *input_dims,
                                                                const float16_t *input_data,
                                                                const cmsis_nn_dims *filter_dims,
                                                                const float16_t *filter_data,
                                                                const cmsis_nn_dims *bias_dims,
                                                                const float16_t *bias_data,
                                                                const cmsis_nn_dims *output_dims,
                                                                float16_t *output_data);

/**
 * @copydoc arm_convolve_patch_gemm_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_patch_gemm_nhwc_packed_f16(const cmsis_nn_context *ctx,
                                                            const cmsis_nn_conv_params_f16 *conv_params,
                                                            const cmsis_nn_dims *input_dims,
                                                            const float16_t *input_data,
                                                            const cmsis_nn_dims *filter_dims,
                                                            const float16_t *filter_data,
                                                            const cmsis_nn_dims *bias_dims,
                                                            const float16_t *bias_data,
                                                            const cmsis_nn_dims *output_dims,
                                                            float16_t *output_data);

/**
 * @copydoc arm_convolve_patch_gemm_nhwc_ohwi_f32
 */
arm_cmsis_nn_status arm_convolve_patch_gemm_nhwc_packed_f16_acc16(const cmsis_nn_context *ctx,
                                                                  const cmsis_nn_conv_params_f16 *conv_params,
                                                                  const cmsis_nn_dims *input_dims,
                                                                  const float16_t *input_data,
                                                                  const cmsis_nn_dims *filter_dims,
                                                                  const float16_t *filter_data,
                                                                  const cmsis_nn_dims *bias_dims,
                                                                  const float16_t *bias_data,
                                                                  const cmsis_nn_dims *output_dims,
                                                                  float16_t *output_data);

/**
 * @brief Direct NHWC float16 convolution with standard OHWI weights.
 *
 * @param[in]  ctx         Unused. This entry requires zero scratch bytes.
 * @param[in]  conv_params Stride, padding, dilation, activation bounds and weight format.
 * @param[in]  input_dims  Input dimensions [N, H, W, C_IN].
 * @param[in]  input_data  Input tensor.
 * @param[in]  filter_dims Filter dimensions [C_OUT, H_K, W_K, C_IN / groups]. Groups must divide C_IN and C_OUT.
 * @param[in]  filter_data Weights in the standard OHWI format.
 * @param[in]  bias_dims   Unused.
 * @param[in]  bias_data   Optional bias with C_OUT elements.
 * @param[in]  output_dims Output dimensions [N, H_OUT, W_OUT, C_OUT].
 * @param[out] output_data Output tensor.
 *
 * @return ARM_CMSIS_NN_SUCCESS on completion or for valid empty output, ARM_CMSIS_NN_ARG_ERROR for invalid
 *         arguments including invalid channel grouping, or ARM_CMSIS_NN_NO_IMPL_ERROR for a different weight
 *         format on nonempty output.
 */
arm_cmsis_nn_status arm_convolve_direct_nhwc_ohwi_f16(const cmsis_nn_context *ctx,
                                                      const cmsis_nn_conv_params_f16 *conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const float16_t *input_data,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const float16_t *filter_data,
                                                      const cmsis_nn_dims *bias_dims,
                                                      const float16_t *bias_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float16_t *output_data);

/**
 * @copydoc arm_convolve_direct_nhwc_ohwi_f16
 * @note Uses the accumulation policy of arm_convolve_f16_acc16().
 */
arm_cmsis_nn_status arm_convolve_direct_nhwc_ohwi_f16_acc16(const cmsis_nn_context *ctx,
                                                            const cmsis_nn_conv_params_f16 *conv_params,
                                                            const cmsis_nn_dims *input_dims,
                                                            const float16_t *input_data,
                                                            const cmsis_nn_dims *filter_dims,
                                                            const float16_t *filter_data,
                                                            const cmsis_nn_dims *bias_dims,
                                                            const float16_t *bias_data,
                                                            const cmsis_nn_dims *output_dims,
                                                            float16_t *output_data);

/**
 * @brief Direct NHWC float16 convolution with prepacked NT_N_PACKED weights.
 *
 * @param[in]  ctx         Unused. This entry requires zero scratch bytes.
 * @param[in]  conv_params Stride, padding, dilation, activation bounds and weight format.
 * @param[in]  input_dims  Input dimensions [N, H, W, C_IN].
 * @param[in]  input_data  Input tensor.
 * @param[in]  filter_dims Filter dimensions [C_OUT, H_K, W_K, C_IN]. Filter depth must equal input depth.
 * @param[in]  filter_data Weights in the prepacked NT_N_PACKED format.
 * @param[in]  bias_dims   Unused.
 * @param[in]  bias_data   Optional bias with C_OUT elements.
 * @param[in]  output_dims Output dimensions [N, H_OUT, W_OUT, C_OUT].
 * @param[out] output_data Output tensor.
 *
 * @return ARM_CMSIS_NN_SUCCESS on completion or for valid empty output, ARM_CMSIS_NN_ARG_ERROR for invalid
 *         arguments including unequal channel depths, or ARM_CMSIS_NN_NO_IMPL_ERROR for a different weight
 *         format on nonempty output.
 */
arm_cmsis_nn_status arm_convolve_direct_nhwc_packed_f16(const cmsis_nn_context *ctx,
                                                        const cmsis_nn_conv_params_f16 *conv_params,
                                                        const cmsis_nn_dims *input_dims,
                                                        const float16_t *input_data,
                                                        const cmsis_nn_dims *filter_dims,
                                                        const float16_t *filter_data,
                                                        const cmsis_nn_dims *bias_dims,
                                                        const float16_t *bias_data,
                                                        const cmsis_nn_dims *output_dims,
                                                        float16_t *output_data);

/**
 * @copydoc arm_convolve_direct_nhwc_packed_f16
 * @note Uses the accumulation policy of arm_convolve_f16_acc16().
 */
arm_cmsis_nn_status arm_convolve_direct_nhwc_packed_f16_acc16(const cmsis_nn_context *ctx,
                                                              const cmsis_nn_conv_params_f16 *conv_params,
                                                              const cmsis_nn_dims *input_dims,
                                                              const float16_t *input_data,
                                                              const cmsis_nn_dims *filter_dims,
                                                              const float16_t *filter_data,
                                                              const cmsis_nn_dims *bias_dims,
                                                              const float16_t *bias_data,
                                                              const cmsis_nn_dims *output_dims,
                                                              float16_t *output_data);

/**
 * @copydoc arm_convolve_patch_gemm_f32_get_buffer_size
 *
 * @note For the float16 entries; elements are 2 bytes.
 */
int32_t arm_convolve_patch_gemm_f16_get_buffer_size(const cmsis_nn_conv_params_f16 *conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const cmsis_nn_dims *output_dims);

/** @} */

/**
 * @addtogroup Pooling
 * @{
 */

/**
 * @copydoc arm_max_pool_f32
 *
 * @note The output activation clamp on the scalar (non-MVE) build path is the bit-classified clamp of #380,
 *       so a NaN that reaches the clamp comes back as NaN at every optimization level on the gated
 *       toolchains rather than as a
 *       bound. A NaN rarely reaches it, though: the scalar max reduction uses an ordered compare that drops
 *       a NaN window element (and its NaN behavior at the shipped -Ofast is unspecified), and the MVE
 *       path's vmaxnmq reduction and vmaxnmq/vminnmq clamp suppress NaN, so this kernel does not promise
 *       NaN propagation end to end.
 */
arm_cmsis_nn_status arm_max_pool_f16(const cmsis_nn_context *ctx,
                                     const cmsis_nn_pool_params_f16 *pool_params,
                                     const cmsis_nn_dims *input_dims,
                                     const float16_t *src,
                                     const cmsis_nn_dims *filter_dims,
                                     const cmsis_nn_dims *output_dims,
                                     float16_t *dst);

/**
 * @copydoc arm_avg_pool_f32
 *
 * @note On non-MVE builds every output element goes through the bit-classified scalar clamp of #380, so a
 *       NaN in the pooling window propagates through the window sum and the output activation clamp to the
 *       output element at every optimization level on the gated toolchains, including the shipped
 *       -Ofast. On MVE builds the clamp
 *       is vmaxnmq/vminnmq with no NaN restore, so a NaN resolves to a clamp bound there instead.
 */
arm_cmsis_nn_status arm_avg_pool_f16(const cmsis_nn_context *ctx,
                                     const cmsis_nn_pool_params_f16 *pool_params,
                                     const cmsis_nn_dims *input_dims,
                                     const float16_t *src,
                                     const cmsis_nn_dims *filter_dims,
                                     const cmsis_nn_dims *output_dims,
                                     float16_t *dst);

/** @} */

/**
 * @addtogroup Acti
 * @{
 */

/**
 * @copydoc arm_nn_activation_f32
 *
 * @note The RELU, RELU6 and LEAKY_RELU legs classify NaN on the integer bit pattern (#380 / #382), so a
 *       NaN input comes back as NaN at every optimization level on the gated toolchains, including the
 *       shipped -Ofast. This holds uniformly across build paths: the scalar path serves every build
 *       without MVE float16 (and LEAKY_RELU on MVE builds too), while the MVE RELU/RELU6 legs
 *       (cortex-m55) restore the NaN lanes that vmaxnmq/vminnmq suppress, using the same integer-domain
 *       lane classification as the elementwise clamps. SIGMOID and HARDSWISH are outside this
 *       contract; see the per-helper notes in Include/Internal/arm_nn_activation_flt.h.
 *
 * @note TANH propagates NaN on both scalar and MVE paths, preserves the sign of zero, and maps
 *       +/-Inf to +/-1, including under -Ofast. NaN payload, sign and signaling state are not
 *       specified. The finite LUT interpolation may round differently across paths; bitwise
 *       scalar/MVE agreement is not required. Caller FP control settings are not changed.
 *
 * @note Both legs of the HARDSWISH mux evaluate natively in float16 -- the scalar helper
 *       (arm_nn_hardswish_scalar_f16) with a separately rounded multiply-and-add gate, the MVE helper
 *       (arm_nn_vhardswish_mve_f16) with a float16 vfmaq -- so either can differ by an ulp from the
 *       scalar leg of the standalone @ref arm_hard_swish_f16, which computes in float32 with an fma
 *       gate and rounds to float16 once. Callers that need the documented NaN/Inf contract should call
 *       @ref arm_hard_swish_f16 directly.
 */
arm_cmsis_nn_status arm_nn_activation_f16(const float16_t *input,
                                          float16_t *output,
                                          int32_t size,
                                          arm_nn_activation_type_flt type,
                                          float16_t act_param);

/**
 * @brief Parametric ReLU for float16 data.
 *
 * Computes output = input >= 0 ? input : input * alpha, with alpha broadcast
 * onto the input (TensorFlow Lite semantics): each alpha dimension must equal
 * the matching input dimension or 1.
 *
 * @param[in]  input_dims   Input tensor dimensions. Must equal output_dims.
 * @param[in]  input        Pointer to the input tensor.
 * @param[in]  alpha_dims   Alpha tensor dimensions.
 * @param[in]  alpha        Pointer to the alpha (slope) tensor.
 * @param[in]  output_dims  Output tensor dimensions.
 * @param[out] output       Pointer to the output tensor.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_prelu_f16(const cmsis_nn_dims *input_dims,
                                  const float16_t *input,
                                  const cmsis_nn_dims *alpha_dims,
                                  const float16_t *alpha,
                                  const cmsis_nn_dims *output_dims,
                                  float16_t *output);

/**
 * @brief Hard swish activation for float16 data.
 *
 * Computes output[i] = input[i] * min(max(input[i] + 3, 0), 6) / 6 elementwise. The scalar leg
 * widens each element to float32, evaluates the gate and the product there exactly as in @ref
 * arm_hard_swish_f32, and narrows only the final product, so it is single-rounded. The MVE
 * (cortex-m55) leg evaluates the same expression in float16 throughout, scaling the gate by 1/6
 * before the product so that the multiplier stays in [0, 1]; it rounds the gate and the product
 * separately and so can sit up to 2 float16 ulp away from the scalar leg in the curved region
 * -3 < x < 3. The saturated regions are exact and identical on both legs (x >= 3 returns x
 * bit-exactly, x <= -3 returns zero), as is the NaN/Inf behavior below; NaN lanes agree in
 * NaN-ness but not necessarily in payload. In-place operation (output == input) is supported on
 * both legs.
 *
 * @param[in]  input   Pointer to the input samples.
 * @param[out] output  Pointer to the output samples.
 * @param[in]  size    Number of elements to process. Must be at least 1.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 *
 * @note NaN and Inf behave as in @ref arm_hard_swish_f32, at every optimization level on the gated
 *       toolchains (see docs/guides/verification.md): NaN propagates through the final multiply
 *       (NaN-ness only, not a particular payload), +Inf returns +Inf, and -Inf returns NaN because
 *       the gate is 0 there and (-Inf) * 0 is NaN by IEEE 754, matching TFLite's float hard-swish
 *       reference rather than the mathematical limit 0.
 *
 * @note Nothing in this kernel converts between half and single precision any more, and the float16
 *       kernels that still do are not tied to a particular assembler: they go through
 *       Include/Internal/arm_nn_vcvt_f16.h, which emits the scalar form of VCVTB/VCVTT wherever the
 *       vector form would be mis-encoded (binutils below 2.43). Under CMake the probe measures the
 *       assembler in use and selects the form; a build that never runs it -- the CMSIS-Pack `Source`
 *       Cvariant, `module.mk`, or a CMake project that wires its architecture flags where the probe
 *       cannot read them -- falls back to the compiler major, which is right for every Arm GNU
 *       release and wrong only for a GCC 14 or newer driver paired by hand with an older binutils.
 *       Check `as --version` if you assembled that pair yourself.
 *       See docs/guides/toolchains.md.
 */
arm_cmsis_nn_status arm_hard_swish_f16(const float16_t *input, float16_t *output, int32_t size);

/**
 * @brief Elementwise exact (default) GELU, x * Phi(x), for float16 data.
 *
 * Widens each element to float32, evaluates the exact-mode expression of
 * @ref arm_nn_gelu_f32, 0.5f * x * erfcf(x * -float(1/sqrt(2))), and rounds to
 * float16 once; this is not the tanh approximation. With ref = x * Phi(x) and
 * FPSCR.FZ16 clear, every finite result is within 2^-10 * |ref| + 2^-24 of ref.
 * With FZ16 set, a result with |ref| < 2^-14 may instead be a zero of the same
 * sign. Results depend on the compiler, libm and floating-point environment.
 * NaN propagates, +Inf maps to +Inf and -Inf to NaN, and the sign of zero is
 * kept; NaN payloads and exception flags are not specified. No scratch or vector
 * alignment is required.
 *
 * @param[in]  input   Input vector of size naturally aligned float16 elements.
 * @param[out] output  Output vector; exact alias with input is supported.
 *                     Partial overlap is not supported.
 * @param[in]  size    Element count. Zero succeeds without accessing either pointer,
 *                     which may then be NULL. Negative counts are invalid.
 *
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for a negative count
 *         or a NULL pointer with a positive count. Invalid arguments write nothing.
 */
arm_cmsis_nn_status arm_nn_gelu_f16(const float16_t *input, float16_t *output, int32_t size);

/** @} */

/**
 * @addtogroup groupElementwise
 * @{
 */

/**
 * @copydoc arm_elementwise_add_f32
 */
arm_cmsis_nn_status arm_elementwise_add_f16(const float16_t *input_1_vect,
                                            const float16_t *input_2_vect,
                                            float16_t *output,
                                            float16_t out_activation_min,
                                            float16_t out_activation_max,
                                            int32_t block_size);

/**
 * @brief Legacy float16 elementwise add with fused clamp, kept only for source compatibility with callers that
 *        predate arm_elementwise_add_f16(). New code should call arm_elementwise_add_f16() instead.
 *
 * This entry does NOT share the contract of arm_elementwise_add_f16():
 *
 * @warning No argument validation is performed. A NULL @p input_1_vect, @p input_2_vect or @p output is
 *          dereferenced rather than reported. A @p block_size of 0 writes nothing and still returns
 *          `ARM_CMSIS_NN_SUCCESS`, where arm_elementwise_add_f16() returns `ARM_CMSIS_NN_ARG_ERROR`.
 *
 * @note The clamp does not propagate NaN. Both the Helium path (`vminnm`/`vmaxnm`) and the scalar path (the
 *       non-propagating `MIN`/`MAX` clamp helper) bound against @p out_activation_max first, so a NaN produced
 *       by the addition comes back as @p out_activation_max. arm_elementwise_add_f16() documents TensorFlow
 *       Lite NaN propagation; this entry does not implement it.
 *
 * @param[in]  input_1_vect        Pointer to the first input vector. Must not be NULL.
 * @param[in]  input_2_vect        Pointer to the second input vector. Must not be NULL.
 * @param[out] output              Pointer to the output vector. Must not be NULL.
 * @param[in]  out_activation_min  Minimum output clamp value.
 * @param[in]  out_activation_max  Maximum output clamp value.
 * @param[in]  block_size          Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` unconditionally.
 */
arm_cmsis_nn_status arm_elementwise_add_fp16(const float16_t *input_1_vect,
                                             const float16_t *input_2_vect,
                                             float16_t *output,
                                             const float16_t out_activation_min,
                                             const float16_t out_activation_max,
                                             const int32_t block_size);

/**
 * @copydoc arm_elementwise_sub_f32
 */
arm_cmsis_nn_status arm_elementwise_sub_f16(const float16_t *input_1_vect,
                                            const float16_t *input_2_vect,
                                            float16_t *output,
                                            float16_t out_activation_min,
                                            float16_t out_activation_max,
                                            int32_t block_size);

/**
 * @brief Elementwise squared difference of two float16 vectors.
 *
 * Each output element is calculated as `(input_1_vect[i] - input_2_vect[i])^2`.
 *
 * @param[in]  input_1_vect         Pointer to the first input vector.
 * @param[in]  input_2_vect         Pointer to the second input vector.
 * @param[out] output               Pointer to the output vector.
 * @param[in]  block_size           Number of elements to process.
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` when an input/output pointer is NULL or
 *         @p block_size is less than 1.
 */
arm_cmsis_nn_status arm_elementwise_squared_difference_f16(const float16_t *input_1_vect,
                                                           const float16_t *input_2_vect,
                                                           float16_t *output,
                                                           int32_t block_size);

/**
 * @brief Elementwise squared difference with NHWC broadcasting, without scratch or an activation clamp.
 *
 * Each axis must match or have extent 1 in one operand. At round-to-nearest, arithmetic follows
 * arm_elementwise_squared_difference_f16 on expanded inputs, including its floating-point mode requirements.
 * NaN payloads are unspecified. The output must be disjoint from both inputs.
 *
 * @param[in] input_1_data First contiguous NHWC input.
 * @param[in] input_1_dims First input shape.
 * @param[in] input_2_data Second contiguous NHWC input.
 * @param[in] input_2_dims Second input shape.
 * @param[out] output_data Contiguous NHWC output.
 * @param[in] output_dims Per-axis maximum of the input shapes.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for null pointers, nonpositive or
 * incompatible dimensions, an incorrect output shape, or an output larger than INT32_MAX bytes.
 * Nothing is written on error.
 */
arm_cmsis_nn_status arm_elementwise_squared_difference_broadcast_f16(const float16_t *input_1_data,
                                                                     const cmsis_nn_dims *input_1_dims,
                                                                     const float16_t *input_2_data,
                                                                     const cmsis_nn_dims *input_2_dims,
                                                                     float16_t *output_data,
                                                                     const cmsis_nn_dims *output_dims);

/**
 * @copydoc arm_nn_abs_f32
 */
arm_cmsis_nn_status arm_nn_abs_f16(const float16_t *input, float16_t *output, int32_t block_size);

/** @copydoc arm_nn_neg_f32 */
arm_cmsis_nn_status arm_nn_neg_f16(const float16_t *input, float16_t *output, int32_t count);

/**
 * @brief Fill a float16 vector with one value; bit copy of @p value, NaN payload included.
 *
 * @param[in]  value       Fill value.
 * @param[out] output      Pointer to the output vector.
 * @param[in]  block_size  Number of elements to write (0 is a no-op).
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` when @p block_size is negative or
 *         @p output is NULL with a non-zero @p block_size.
 */
arm_cmsis_nn_status arm_nn_fill_f16(float16_t value, float16_t *output, int32_t block_size);

/**
 * @ingroup Quantization
 * @brief Widen a float16 vector to float32.
 *
 * Gives what the hardware half-to-single conversion gives for each element: with FPSCR.AHP clear, finite
 * values, subnormals (normal in float32), +/-0 and +/-Inf convert exactly. No accumulation, no rounding.
 * Implemented by arm_dequantize_f16_bits_f32(), whose documentation gives the NaN and FPSCR behavior of each path
 * (a NaN keeps its sign and payload). Input and output must not overlap. Serves the
 * f16-weights DEQUANTIZE op (`kws_float_fp16_weights`).
 *
 * @param[in]  input       Pointer to the float16 input vector.
 * @param[out] output      Pointer to the float32 output vector.
 * @param[in]  block_size  Number of elements (0 is a no-op).
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` when @p block_size is negative or a
 *         pointer is NULL with a non-zero @p block_size.
 */
arm_cmsis_nn_status arm_dequantize_f16_f32(const float16_t *input, float32_t *output, int32_t block_size);

/**
 * @copydoc arm_split_f32
 */
arm_cmsis_nn_status arm_split_f16(const float16_t *input_data,
                                  const int32_t input_dims,
                                  const int32_t *input_shape,
                                  const int32_t axis,
                                  const int32_t num_splits,
                                  const int32_t *split_dims,
                                  float16_t *const *output_data);

/**
 * @copydoc arm_strided_slice_f32
 */
arm_cmsis_nn_status arm_strided_slice_f16(const float16_t *input_data,
                                          float16_t *output_data,
                                          const cmsis_nn_dims *const input_dims,
                                          const cmsis_nn_dims *const begin_dims,
                                          const cmsis_nn_dims *const stride_dims,
                                          const cmsis_nn_dims *const output_dims);

/**
 * @brief Elementwise float16_t division: output = clamp(input_1 / input_2).
 * @param[in] input_1_vect Numerator, block_size elements.
 * @param[in] input_2_vect Denominator, block_size elements.
 * @param[out] output Result, block_size elements; exact in-place alias with either input is allowed.
 * @param[in] out_activation_min Lower activation bound (not NaN).
 * @param[in] out_activation_max Upper activation bound (not NaN, at least the lower bound).
 * @param[in] block_size Positive element count, at most INT32_MAX / sizeof(float16_t).
 * @return ARM_CMSIS_NN_ARG_ERROR for null data or invalid count; no output writes on error.
 * @return ARM_CMSIS_NN_SUCCESS otherwise. No scratch buffer is required.
 * @note Uses division, never a rounded reciprocal multiplication. FP16 operands are widened to FP32, divided, then
 * rounded to FP16 before clamping. Round-to-nearest and gradual underflow are required for reference parity. The caller
 * owns the floating-point environment, valid storage and ordered activation bounds. NaNs propagate (payload
 * unspecified); signed zeros and infinities follow IEEE division before clamping. Other partial overlaps are
 * unsupported. MVE and DSP builds use scalar division.
 * Clang/Armclang must compile the DIV source files with -fno-fast-math; both CMake
 * manifests apply this automatically (Clang requires CMake >= 3.18). Pack/manual builds
 * must supply that per-file option.
 */
arm_cmsis_nn_status arm_elementwise_div_f16(const float16_t *input_1_vect,
                                            const float16_t *input_2_vect,
                                            float16_t *output,
                                            float16_t out_activation_min,
                                            float16_t out_activation_max,
                                            int32_t block_size);

/**
 * @brief float16_t division with positive, contiguous NHWC broadcasting.
 * @param[in] input_1_data Numerator tensor.
 * @param[in] input_1_dims Numerator NHWC dimensions.
 * @param[in] input_2_data Denominator tensor.
 * @param[in] input_2_dims Denominator NHWC dimensions.
 * @param[out] output_data Output tensor, disjoint from both inputs and dimension structures.
 * @param[in] output_dims Output NHWC dimensions: the maximum input extent on each axis.
 * @param[in] out_activation_min Lower activation bound (not NaN).
 * @param[in] out_activation_max Upper activation bound (not NaN, at least the lower bound).
 * @return ARM_CMSIS_NN_ARG_ERROR for null pointers, nonpositive extents, incompatible shapes,
 *         or output element count exceeding INT32_MAX / sizeof(float16_t); no output writes on error.
 * @return ARM_CMSIS_NN_SUCCESS otherwise. Each pair of input extents must be equal or one must be 1.
 * @note No scratch or materialized broadcast is needed. Smaller ranks are left-padded with ones.
 *       Arithmetic and activation semantics match arm_elementwise_div_f16; the caller owns
 *       valid storage and ordered activation bounds. Dimension structures must remain unchanged.
 */
arm_cmsis_nn_status arm_elementwise_div_broadcast_f16(const float16_t *input_1_data,
                                                      const cmsis_nn_dims *input_1_dims,
                                                      const float16_t *input_2_data,
                                                      const cmsis_nn_dims *input_2_dims,
                                                      float16_t *output_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float16_t out_activation_min,
                                                      float16_t out_activation_max);

/**
 * @copydoc arm_elementwise_mul_f32
 */
arm_cmsis_nn_status arm_elementwise_mul_f16(const float16_t *input_1_vect,
                                            const float16_t *input_2_vect,
                                            float16_t *output,
                                            float16_t out_activation_min,
                                            float16_t out_activation_max,
                                            int32_t block_size);

/**
 * @copydoc arm_minimum_f32
 */
arm_cmsis_nn_status arm_minimum_f16(const cmsis_nn_context *ctx,
                                    const float16_t *input_1_data,
                                    const cmsis_nn_dims *input_1_dims,
                                    const float16_t *input_2_data,
                                    const cmsis_nn_dims *input_2_dims,
                                    float16_t *output_data,
                                    const cmsis_nn_dims *output_dims);

/**
 * @copydoc arm_maximum_f32
 */
arm_cmsis_nn_status arm_maximum_f16(const cmsis_nn_context *ctx,
                                    const float16_t *input_1_data,
                                    const cmsis_nn_dims *input_1_dims,
                                    const float16_t *input_2_data,
                                    const cmsis_nn_dims *input_2_dims,
                                    float16_t *output_data,
                                    const cmsis_nn_dims *output_dims);

/**
 * @copydoc arm_elementwise_sub_broadcast_f32
 *
 * Half-precision twin: the numerics are those of arm_elementwise_sub_f16 on the materialised operands.
 */
arm_cmsis_nn_status arm_elementwise_sub_broadcast_f16(const float16_t *input_1_data,
                                                      const cmsis_nn_dims *input_1_dims,
                                                      const float16_t *input_2_data,
                                                      const cmsis_nn_dims *input_2_dims,
                                                      float16_t *output_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float16_t out_activation_min,
                                                      float16_t out_activation_max);

/**
 * @copydoc arm_elementwise_add_broadcast_f32
 *
 * Half-precision twin: the numerics are those of arm_elementwise_add_f16 on the materialised operands.
 */
arm_cmsis_nn_status arm_elementwise_add_broadcast_f16(const float16_t *input_1_data,
                                                      const cmsis_nn_dims *input_1_dims,
                                                      const float16_t *input_2_data,
                                                      const cmsis_nn_dims *input_2_dims,
                                                      float16_t *output_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float16_t out_activation_min,
                                                      float16_t out_activation_max);

/**
 * @copydoc arm_elementwise_mul_broadcast_f32
 *
 * Half-precision twin: the numerics are those of arm_elementwise_mul_f16 on the materialised operands.
 */
arm_cmsis_nn_status arm_elementwise_mul_broadcast_f16(const float16_t *input_1_data,
                                                      const cmsis_nn_dims *input_1_dims,
                                                      const float16_t *input_2_data,
                                                      const cmsis_nn_dims *input_2_dims,
                                                      float16_t *output_data,
                                                      const cmsis_nn_dims *output_dims,
                                                      float16_t out_activation_min,
                                                      float16_t out_activation_max);

/**
 * @brief Elementwise square root of a float16 tensor.
 *
 * The value path is scalar on every toolchain, because Helium has no vector square
 * root; armclang and ATfE vectorize the surrounding classification into an MVE loop
 * and produce bit-identical results, verified by executing their objects (#295). Each
 * element is widened to float32, `sqrtf` is evaluated there and the result is rounded
 * once to float16. Verified exhaustively: for every positive finite float16 input,
 * subnormals included, the result is the correctly rounded float16 of the float64
 * square root (0 ulp, #295). Widening first also makes this pair immune to FPSCR.FZ,
 * which flushes float32 subnormals in the f32 pair. Special values are decided on the
 * bit pattern and returned as literals, independent of -ffinite-math-only and
 * FPSCR.DN: +0 -> +0, -0 -> -0, +Inf -> +Inf, negative (including -Inf) -> quiet NaN
 * 0x7E00, NaN -> the same NaN with the quiet bit set (sign and payload kept).
 *
 * @param[in]  input       Pointer to the input tensor.
 * @param[out] output      Pointer to the output tensor; may alias @p input.
 * @param[in]  block_size  Number of tensor elements.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_nn_sqrt_f16(const float16_t *input, float16_t *output, int32_t block_size);

/**
 * @brief Elementwise reciprocal square root of a float16 tensor, `1 / sqrt(x)`.
 *
 * Same value path as arm_nn_sqrt_f16: widen to float32, evaluate `1.0f / sqrtf(x)`
 * there, round once to float16, and so also immune to FPSCR.FZ. Verified exhaustively:
 * for every positive finite float16 input, subnormals included, the result is the
 * correctly rounded float16 of the float64 reciprocal square root (0 ulp, #295).
 * Special values are decided on the bit pattern and returned as literals: +0 -> +Inf,
 * -0 -> -Inf, +Inf -> +0, negative (including -Inf) -> quiet NaN 0x7E00, NaN -> the
 * same NaN with the quiet bit set (sign and payload kept).
 *
 * @param[in]  input       Pointer to the input tensor.
 * @param[out] output      Pointer to the output tensor; may alias @p input.
 * @param[in]  block_size  Number of tensor elements.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_rsqrt_f16(const float16_t *input, float16_t *output, int32_t block_size);

/** @} */

/**
 * @addtogroup FC
 * @{
 */

/**
 * @copydoc arm_fully_connected_nhwc_f32
 */
arm_cmsis_nn_status arm_fully_connected_nhwc_f16(const cmsis_nn_context *ctx,
                                                 const cmsis_nn_fc_params_f16 *fc_params,
                                                 const cmsis_nn_dims *input_dims,
                                                 const float16_t *input,
                                                 const cmsis_nn_dims *filter_dims,
                                                 const float16_t *kernel,
                                                 const cmsis_nn_dims *bias_dims,
                                                 const float16_t *bias,
                                                 const cmsis_nn_dims *output_dims,
                                                 float16_t *output);

/**
 * @copydoc arm_fully_connected_nhwc_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_fully_connected_nhwc_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_fully_connected_nhwc_f16.
 */
arm_cmsis_nn_status arm_fully_connected_nhwc_f16_acc16(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_fc_params_f16 *fc_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const float16_t *input,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const float16_t *kernel,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const float16_t *bias,
                                                       const cmsis_nn_dims *output_dims,
                                                       float16_t *output);

/**
 * @copydoc arm_fully_connected_f32
 *
 * @note Accumulation width follows the matmul helper the weight format selects
 *       (arm_nn_mat_mult_nt_t_f16 / arm_nn_mat_mult_nt_n_packed_f16): the scalar leg (non-MVE
 *       builds and ARM_MATH_AUTOVECTORIZE) accumulates in float32 and rounds to float16 once
 *       before the clamp (AmbiqAI/ns-cmsis-nn#449, #457); the MVE legs use blockwise float16 accumulation
 * (AmbiqAI/ns-cmsis-nn#586, superseding #446's float16-lane choice for the MVE legs): in
 * the kernel's own tap order an accumulator lane sums at most 32 taps in float16 (the bias, where the kernel starts
 * from it, opens the first block), then the partial is widened exactly and added into a float32 accumulator; the
 * float32 sum rounds to float16 once, before the clamp. An accumulator of at most 32 taps gives exactly the
 * float16-lane result. The `_acc16` entry keeps float16 lanes throughout.
 */
arm_cmsis_nn_status arm_fully_connected_f16(const cmsis_nn_context *ctx,
                                            const cmsis_nn_fc_params_f16 *fc_params,
                                            const cmsis_nn_dims *input_dims,
                                            const float16_t *input,
                                            const cmsis_nn_dims *filter_dims,
                                            const float16_t *kernel,
                                            const cmsis_nn_dims *bias_dims,
                                            const float16_t *bias,
                                            const cmsis_nn_dims *output_dims,
                                            float16_t *output,
                                            arm_nn_tensor_layout layout);

/**
 * @copydoc arm_fully_connected_f16
 *
 * @note Float16-lane entry (AmbiqAI/ns-cmsis-nn#586): the MVE legs run with no blockwise fold, exactly as
 *       arm_fully_connected_f16 did before #586 (float16 accumulator lanes wherever it used them), for callers
 *       that trade accuracy on long reductions for speed. Same arguments, scratch buffer (and sizer), return codes and
 * scalar leg as arm_fully_connected_f16.
 */
arm_cmsis_nn_status arm_fully_connected_f16_acc16(const cmsis_nn_context *ctx,
                                                  const cmsis_nn_fc_params_f16 *fc_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const float16_t *input,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const float16_t *kernel,
                                                  const cmsis_nn_dims *bias_dims,
                                                  const float16_t *bias,
                                                  const cmsis_nn_dims *output_dims,
                                                  float16_t *output,
                                                  arm_nn_tensor_layout layout);

/**
 * @copydoc arm_fully_connected_f32_get_buffer_size
 */
int32_t arm_fully_connected_f16_get_buffer_size(const cmsis_nn_fc_params_f16 *fc_params,
                                                const cmsis_nn_dims *input_dims,
                                                const cmsis_nn_dims *filter_dims,
                                                const cmsis_nn_dims *output_dims,
                                                arm_nn_tensor_layout layout);

/** @} */

/**
 * @addtogroup NNSupport
 * @{
 */

/**
 * @copydoc arm_transpose_f32
 */
arm_cmsis_nn_status arm_transpose_f16(const cmsis_nn_context *ctx,
                                      const cmsis_nn_transpose_params_f16 *params,
                                      const cmsis_nn_dims *input_dims,
                                      const float16_t *input,
                                      const cmsis_nn_dims *output_dims,
                                      float16_t *output);

/**
 * @copydoc arm_concatenation_f32_x
 */
void arm_concatenation_f16_x(const float16_t *input,
                             int32_t input_x,
                             int32_t input_y,
                             int32_t input_z,
                             int32_t input_w,
                             float16_t *output,
                             int32_t output_x,
                             uint32_t offset_x);

/**
 * @copydoc arm_concatenation_f32_y
 */
void arm_concatenation_f16_y(const float16_t *input,
                             int32_t input_x,
                             int32_t input_y,
                             int32_t input_z,
                             int32_t input_w,
                             float16_t *output,
                             int32_t output_y,
                             uint32_t offset_y);

/**
 * @copydoc arm_concatenation_f32_z
 */
void arm_concatenation_f16_z(const float16_t *input,
                             int32_t input_x,
                             int32_t input_y,
                             int32_t input_z,
                             int32_t input_w,
                             float16_t *output,
                             int32_t output_z,
                             uint32_t offset_z);

/**
 * @copydoc arm_concatenation_f32_w
 */
void arm_concatenation_f16_w(const float16_t *input,
                             int32_t input_x,
                             int32_t input_y,
                             int32_t input_z,
                             int32_t input_w,
                             float16_t *output,
                             uint32_t offset_w);

/**
 * @copydoc arm_concatenation_f32
 */
arm_cmsis_nn_status arm_concatenation_f16(const float16_t *const *input_data,
                                          int32_t num_inputs,
                                          const int32_t *axis_sizes,
                                          int32_t output_dims,
                                          const int32_t *output_shape,
                                          int32_t axis,
                                          float16_t *output_data);

/**
 * @copydoc arm_pack_f32
 */
arm_cmsis_nn_status arm_pack_f16(const float16_t *const *input_data,
                                 int32_t num_inputs,
                                 int32_t input_dims,
                                 const int32_t *input_shape,
                                 int32_t axis,
                                 float16_t *output_data);

/**
 * @copydoc arm_unpack_f32
 */
arm_cmsis_nn_status arm_unpack_f16(const float16_t *input_data,
                                   int32_t input_dims,
                                   const int32_t *input_shape,
                                   int32_t axis,
                                   float16_t *const *output_data);

/** @} */

/**
 * @addtogroup Pad
 * @{
 */

/**
 * @copydoc arm_pad_f32
 */
arm_cmsis_nn_status arm_pad_f16(const float16_t *input,
                                float16_t *output,
                                float16_t pad_value,
                                const cmsis_nn_dims *input_size,
                                const cmsis_nn_dims *pre_pad,
                                const cmsis_nn_dims *post_pad);

/** @} */

/**
 * @addtogroup NNSupport
 * @{
 */

/**
 * @copydoc arm_batch_norm_f32
 */
arm_cmsis_nn_status arm_batch_norm_f16(const float16_t *input,
                                       float16_t *output,
                                       const float16_t *scale,
                                       const float16_t *bias,
                                       const cmsis_nn_dims *input_dims,
                                       arm_nn_tensor_layout layout);

/**
 * @copydoc arm_reshape_f32
 */
void arm_reshape_f16(const float16_t *input, float16_t *output, uint32_t total_size);

/** @} */

/**
 * @addtogroup Reshape
 * @{
 */

/**
 * @ingroup Reshape
 * @brief Bilinear resize of a float16 NHWC tensor.
 * @param[in] resize_params Default, aligned-corners or half-pixel coordinates. The flags are mutually exclusive.
 * @param[in] input_dims Positive input N,H,W,C. Total byte count must fit INT32_MAX.
 * @param[in] input_data Input tensor, disjoint from output_data.
 * @param[in] output_dims Positive output N,H,W,C with matching N and C. Total byte count must fit INT32_MAX.
 * @param[out] output_data Contiguous output tensor. Caller provides the declared capacity.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR for invalid pointers, shapes or options.
 * @note Integer grid steps identify exact samples. Fractional coordinates and weights use FP32. The four weights are
 *       rounded to FP16 and applied
 *       with FP16 accumulation. Interpolation of finite inputs saturates at the finite binary16 limits.
 *       Contraction and subnormal handling depend on the build and target. Identity resizes and exact
 *       sample locations copy storage bits. No scratch buffer or heap allocation.
 */
arm_cmsis_nn_status arm_resize_bilinear_f16(const cmsis_nn_resize_params *resize_params,
                                            const cmsis_nn_dims *input_dims,
                                            const float16_t *input_data,
                                            const cmsis_nn_dims *output_dims,
                                            float16_t *output_data);

/**
 * @copydoc arm_resize_nearest_neighbor_f32_get_buffer_size
 */
int32_t arm_resize_nearest_neighbor_f16_get_buffer_size(const cmsis_nn_dims *output_dims);

/**
 * @copydoc arm_resize_nearest_neighbor_f32
 * @note    float16 twin: each element is copied as a 16-bit lane with no widening or conversion, so
 *          half-precision NaN payloads and subnormals are preserved exactly and the data is never evaluated in
 *          float32. Scratch is sized by arm_resize_nearest_neighbor_f16_get_buffer_size() (same query as f32).
 */
arm_cmsis_nn_status arm_resize_nearest_neighbor_f16(const cmsis_nn_context *ctx,
                                                    const cmsis_nn_resize_params *resize_params,
                                                    const cmsis_nn_dims *input_shape,
                                                    const float16_t *input_data,
                                                    const cmsis_nn_dims *output_size_shape,
                                                    const int32_t *output_size_data,
                                                    const cmsis_nn_dims *output_shape,
                                                    float16_t *output_data);

/** @} */

/**
 * @addtogroup FC
 * @{
 */

/**
 * @copydoc arm_batch_matmul_f32
 *
 * @note Accumulation width. Without adjoints the product goes through arm_nn_mat_mult_nt_t_f16 /
 *       arm_nn_mat_mult_nt_n_packed_f16 and so takes their rule: on the MVE legs a reduction of more than 32 taps
 *       per output accumulates blockwise (AmbiqAI/ns-cmsis-nn#586), in float16 up to 32. The adjoint paths
 *       accumulate in float16 throughout. There is no `_acc16` entry; a caller that needs float16 lanes on a long
 *       reduction calls arm_nn_mat_mult_nt_t_f16_acc16 / arm_nn_mat_mult_nt_n_packed_f16_acc16 per batch.
 */
arm_cmsis_nn_status arm_batch_matmul_f16(const cmsis_nn_context *ctx,
                                         const cmsis_nn_bmm_params_f16 *bmm_params,
                                         const cmsis_nn_dims *input_lhs_dims,
                                         const float16_t *input_lhs,
                                         const cmsis_nn_dims *input_rhs_dims,
                                         const float16_t *input_rhs,
                                         const cmsis_nn_dims *output_dims,
                                         float16_t *output);

/**
 * @copydoc arm_batch_matmul_f32_get_buffer_size
 */
int32_t arm_batch_matmul_f16_get_buffer_size(const cmsis_nn_bmm_params_f16 *bmm_params,
                                             const cmsis_nn_dims *input_lhs_dims,
                                             const cmsis_nn_dims *input_rhs_dims,
                                             const cmsis_nn_dims *output_dims);

/** @} */

/**
 * @addtogroup NNConv
 * @{
 */

/**
 * @copydoc arm_transpose_conv_wrapper_f32
 */
arm_cmsis_nn_status arm_transpose_conv_wrapper_f16(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_context *output_ctx,
                                                   const cmsis_nn_transpose_conv_params_f16 *transpose_conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const float16_t *input_data,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const float16_t *filter_data,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const float16_t *bias_data,
                                                   const cmsis_nn_dims *output_dims,
                                                   float16_t *output_data,
                                                   arm_nn_tensor_layout layout);

/**
 * @copydoc arm_transpose_conv_nhwc_f32
 */
arm_cmsis_nn_status arm_transpose_conv_nhwc_f16(const cmsis_nn_context *ctx,
                                                const cmsis_nn_context *output_ctx,
                                                const cmsis_nn_transpose_conv_params_f16 *transpose_conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const float16_t *input_data,
                                                const cmsis_nn_dims *filter_dims,
                                                const float16_t *filter_data,
                                                const cmsis_nn_dims *bias_dims,
                                                const float16_t *bias_data,
                                                const cmsis_nn_dims *output_dims,
                                                float16_t *output_data);

/**
 * @copydoc arm_transpose_conv_f32
 */
arm_cmsis_nn_status arm_transpose_conv_f16(const cmsis_nn_context *ctx,
                                           const cmsis_nn_context *output_ctx,
                                           const cmsis_nn_transpose_conv_params_f16 *transpose_conv_params,
                                           const cmsis_nn_dims *input_dims,
                                           const float16_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const float16_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const float16_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           float16_t *output_data,
                                           arm_nn_tensor_layout layout);

/**
 * @copydoc arm_transpose_conv_f32_get_buffer_size
 */
int32_t arm_transpose_conv_f16_get_buffer_size(const cmsis_nn_transpose_conv_params_f16 *transpose_conv_params,
                                               const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *filter_dims,
                                               const cmsis_nn_dims *out_dims);

/**
 * @copydoc arm_transpose_conv_f32_get_reverse_conv_buffer_size
 */
int32_t
arm_transpose_conv_f16_get_reverse_conv_buffer_size(const cmsis_nn_transpose_conv_params_f16 *transpose_conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const cmsis_nn_dims *filter_dims);

/** @} */

/**
 * @addtogroup SVDF
 * @{
 */

/**
 * @brief Stateful singular value decomposition filter, float16 variant.
 *
 * @param[in]     ctx                  Unused by this function. Reserved for future use; may be NULL.
 * @param[in,out] input_ctx            Mandatory, not optional: a NULL input_ctx, or a NULL input_ctx->buf, is
 *                                     diagnosed with ARM_CMSIS_NN_ARG_ERROR on every build. Staging buffer
 *                                     written by this function, holding one element per (input batch, feature
 *                                     batch). Written before it is read, so its contents on entry do not matter,
 *                                     but it is written on EVERY build, not only under MVE.
 *                                     Sized by arm_svdf_f16_input_ctx_get_buffer_size(input_dims,
 *                                     weights_feature_dims):
 *                                     input_dims->n * weights_feature_dims->n * sizeof(float16_t) bytes. Note
 *                                     this is float16_t, half the arm_svdf_f32() figure for the same shape.
 *                                     Setting input_ctx->size lets this function reject an undersized buffer
 *                                     with ARM_CMSIS_NN_ARG_ERROR; leaving it at zero opts out of that check.
 *                                     The caller is expected to clear the buffer, if applicable, for security
 *                                     reasons.
 * @param[in,out] output_ctx           Mandatory, not optional: a NULL output_ctx, or a NULL output_ctx->buf, is
 *                                     diagnosed with ARM_CMSIS_NN_ARG_ERROR on every build. Staging buffer
 *                                     written by this function, holding one element per (input batch, output
 *                                     unit). Written before it is read, so its contents on entry do not matter,
 *                                     but it is written on EVERY build, not only under MVE.
 *                                     Sized by arm_svdf_f16_output_ctx_get_buffer_size(svdf_params, input_dims,
 *                                     weights_feature_dims):
 *                                     input_dims->n * (weights_feature_dims->n / svdf_params->rank) *
 *                                     sizeof(float16_t) bytes, truncating division. Note this is float16_t, half
 *                                     the arm_svdf_f32() figure for the same shape.
 *                                     Setting output_ctx->size lets this function reject an undersized buffer
 *                                     with ARM_CMSIS_NN_ARG_ERROR; leaving it at zero opts out of that check.
 *                                     The caller is expected to clear the buffer, if applicable, for security
 *                                     reasons.
 * @param[in]     svdf_params          SVDF operator parameters.
 * @param[in]     input_dims           Input tensor dimensions.
 * @param[in]     input_data           Pointer to the input tensor data.
 * @param[in]     state_dims           State tensor dimensions.
 * @param[in,out] state_data           Pointer to the mutable state tensor.
 * @param[in]     weights_feature_dims Feature-weight tensor dimensions.
 * @param[in]     weights_feature_data Pointer to the feature-weight tensor.
 * @param[in]     weights_time_dims    Time-weight tensor dimensions.
 * @param[in]     weights_time_data    Pointer to the time-weight tensor.
 * @param[in]     bias_dims            Bias tensor dimensions.
 * @param[in]     bias_data            Optional bias tensor data.
 * @param[in]     output_dims          Output tensor dimensions.
 * @param[out]    output_data          Pointer to the output tensor data.
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 *
 * @note Sizing an f16 layer with the arm_svdf_f32() queries over-allocates and is safe. Sizing an f32 layer with
 *       the arm_svdf_f16() queries under-allocates by half: arm_svdf_f32() returns ARM_CMSIS_NN_ARG_ERROR if
 *       ctx->size carries that undersized figure, but corrupts memory if ctx->size is left at 0, which opts out
 *       of the check.
 *
 * @note NaN propagates through the activation clamps that take the bit-classified scalar clamp of #380, at every
 *       optimization level on the gated toolchains, including the shipped -Ofast: the input-activation
 *       clamp is that scalar clamp on
 *       EVERY build, and the output-activation clamp is on non-MVE builds. On MVE builds the output-activation
 *       clamp is vmaxnmq/vminnmq with no NaN restore, so a NaN resolves to a clamp bound there instead.
 */
arm_cmsis_nn_status arm_svdf_f16(const cmsis_nn_context *ctx,
                                 const cmsis_nn_context *input_ctx,
                                 const cmsis_nn_context *output_ctx,
                                 const cmsis_nn_svdf_params_f16 *svdf_params,
                                 const cmsis_nn_dims *input_dims,
                                 const float16_t *input_data,
                                 const cmsis_nn_dims *state_dims,
                                 float16_t *state_data,
                                 const cmsis_nn_dims *weights_feature_dims,
                                 const float16_t *weights_feature_data,
                                 const cmsis_nn_dims *weights_time_dims,
                                 const float16_t *weights_time_data,
                                 const cmsis_nn_dims *bias_dims,
                                 const float16_t *bias_data,
                                 const cmsis_nn_dims *output_dims,
                                 float16_t *output_data);

/**
 * @brief Get size of the input_ctx staging buffer required by arm_svdf_f16().
 *
 * @param[in] input_dims           Input tensor dimensions, i.e. the same cmsis_nn_dims passed to arm_svdf_f16().
 * @param[in] weights_feature_dims Feature-weight tensor dimensions, i.e. the same cmsis_nn_dims passed to
 *                                 arm_svdf_f16().
 *
 * @return Required buffer size in bytes: input_dims->n * weights_feature_dims->n * sizeof(float16_t). Returns -1
 *         if either pointer is NULL, if input_dims->n or weights_feature_dims->n is negative, or if the product
 *         would not fit in an int32_t. The figure and the validation are the same on every build target, since
 *         arm_svdf_f16() stages this buffer on every build rather than only under MVE.
 *
 * @note   arm_svdf_f16() stages float16_t, so this is HALF the byte count
 *         arm_svdf_f32_input_ctx_get_buffer_size() returns for the same shape. Sizing an f16 layer with the f32
 *         query over-allocates and is safe; sizing an f32 layer with this one under-allocates by half.
 * @note   This query reports an out-of-range shape as -1, following the SVDF family
 *         (arm_svdf_s8_get_buffer_size()), not the 0 used by the float convolution and fully-connected queries in
 *         this header. The reason is that arm_svdf_f16() reads ctx->size, and size == 0 is the opt-out signal for
 *         its scratch-size check: a 0-on-overflow answer fed straight back as `buf = alloc(0), size = 0` would
 *         silently disable the check over a zero-byte allocation, whereas alloc((size_t)-1) fails and the NULL
 *         check catches it.
 * @note   0 is still a valid *return* for a degenerate shape (input_dims->n == 0). Unlike the general rule in
 *         README.md, a 0 here does NOT mean you may pass { NULL, 0 }: arm_svdf_f16() rejects a NULL
 *         input_ctx->buf with ARM_CMSIS_NN_ARG_ERROR regardless of the size.
 */
int32_t arm_svdf_f16_input_ctx_get_buffer_size(const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *weights_feature_dims);

/**
 * @brief Get size of the output_ctx staging buffer required by arm_svdf_f16().
 *
 * @param[in] svdf_params          SVDF operator parameters; only svdf_params->rank is read.
 * @param[in] input_dims           Input tensor dimensions, i.e. the same cmsis_nn_dims passed to arm_svdf_f16().
 * @param[in] weights_feature_dims Feature-weight tensor dimensions, i.e. the same cmsis_nn_dims passed to
 *                                 arm_svdf_f16().
 *
 * @return Required buffer size in bytes:
 *         input_dims->n * (weights_feature_dims->n / svdf_params->rank) * sizeof(float16_t), truncating division
 *         to match the kernel's own unit count. Returns -1 if any pointer is NULL, if svdf_params->rank is zero
 *         or negative, if input_dims->n or weights_feature_dims->n is negative, or if the product would not fit
 *         in an int32_t.
 *
 * @note   arm_svdf_f16() stages float16_t, so this is HALF the byte count
 *         arm_svdf_f32_output_ctx_get_buffer_size() returns for the same shape.
 * @note   Same -1 and degenerate-0 contract as arm_svdf_f16_input_ctx_get_buffer_size(), including that a 0 does
 *         not license passing { NULL, 0 }. A rank greater than weights_feature_dims->n truncates the unit count
 *         to 0 and so returns 0.
 */
int32_t arm_svdf_f16_output_ctx_get_buffer_size(const cmsis_nn_svdf_params_f16 *svdf_params,
                                                const cmsis_nn_dims *input_dims,
                                                const cmsis_nn_dims *weights_feature_dims);

/** @} */

/**
 * @addtogroup LSTM
 * @{
 */

/**
 * @copydoc arm_lstm_unidirectional_f32
 */
arm_cmsis_nn_status arm_lstm_unidirectional_f16(const float16_t *input,
                                                float16_t *output,
                                                const cmsis_nn_lstm_params_f16 *params,
                                                cmsis_nn_lstm_context_f16 *buffers);

/**
 * @brief Unidirectional GRU layer for float16 input, output and state.
 *
 * Implements the reset-after GRU (Keras / TFLite default) when
 * ``params->reset_after`` is non-zero, and the pre-reset variant otherwise.
 * The hidden state is zero-initialised for the first time step, unless
 * ``buffers->hidden_state`` is supplied for streaming state carry
 * (``batch_size == 1``), in which case it seeds the initial state and receives
 * the final hidden state on return.
 *
 * @param[in]   input    Input sequence tensor. Must not overlap ``output``:
 *                       earlier outputs are re-read as the recurrent state
 *                       for later time steps, so aliasing corrupts silently.
 * @param[out]  output   Output (hidden-state) sequence tensor.
 * @param[in]   params   Struct describing the GRU operator.
 * @param[in,out] buffers  Scratch buffers. May be NULL when ``reset_after`` != 0. temp1 is sized by
 *                       arm_gru_unidirectional_f16_temp1_get_buffer_size().
 * @note NaN contract: a NaN in ``input``, the previous hidden state, or the candidate gate's weight or bias
 *       reaches every output unit it feeds, on the scalar and MVE legs alike and at the shipped -Ofast:
 *       the MVE block re-establishes NaN after the table tanh with an integer-domain test that fast-math
 *       cannot elide (#251). A NaN confined to the update or reset gate's weight or bias does not reach the
 *       output: the scalar sigmoid maps NaN to 1.0 (see the note on arm_nn_sigmoid_scalar_f32 in
 *       arm_nnsupportfunctions_flt.h). NaN payloads and signs are not preserved on the MVE leg (default
 *       NaN, architectural). Inf follows the arithmetic.
 * @return               ARM_CMSIS_NN_SUCCESS on success, ARM_CMSIS_NN_ARG_ERROR otherwise.
 */
arm_cmsis_nn_status arm_gru_unidirectional_f16(const float16_t *input,
                                               float16_t *output,
                                               const cmsis_nn_gru_params_f16 *params,
                                               cmsis_nn_gru_context_f16 *buffers);

/**
 * @brief Get size of the temp1 scratch buffer required by arm_lstm_unidirectional_f16(). The contract is
 *        identical to arm_lstm_unidirectional_f32_temp1_get_buffer_size(), and the answer is the same 0 on
 *        every build target (the float16 implementation likewise never dereferences temp1 or temp2, which may
 *        both be NULL).
 *
 * @param[in] lstm_params LSTM operator parameters, i.e. the same cmsis_nn_lstm_params_f16 passed to
 *                        arm_lstm_unidirectional_f16(). No field is read.
 *
 * @return 0 for any non-NULL lstm_params, -1 for a NULL lstm_params.
 */
int32_t arm_lstm_unidirectional_f16_temp1_get_buffer_size(const cmsis_nn_lstm_params_f16 *lstm_params);

/**
 * @brief Get size of the temp2 scratch buffer required by arm_lstm_unidirectional_f16(). The contract is
 *        identical to arm_lstm_unidirectional_f32_temp1_get_buffer_size(), and the answer is the same 0.
 *
 * @copydetails arm_lstm_unidirectional_f16_temp1_get_buffer_size
 */
int32_t arm_lstm_unidirectional_f16_temp2_get_buffer_size(const cmsis_nn_lstm_params_f16 *lstm_params);

/**
 * @brief Get size of the temp1 scratch buffer required by arm_gru_unidirectional_f16(). See
 *        arm_gru_unidirectional_f32_temp1_get_buffer_size() for the -1-on-invalid contract and the pre-reset
 *        degenerate-0 note; both apply here unchanged.
 *
 * @param[in] gru_params GRU operator parameters, i.e. the same cmsis_nn_gru_params_f16 passed to
 *                       arm_gru_unidirectional_f16(). Only reset_after and hidden_size are read.
 *
 * @return Required buffer size in bytes: hidden_size * sizeof(float16_t) when reset_after == 0, 0 when
 *         reset_after != 0 (temp1 is never dereferenced and may be NULL). Half the figure
 *         arm_gru_unidirectional_f32_temp1_get_buffer_size() returns for the same shape - sizing an f16 layer
 *         with the f32 query over-allocates, and the reverse under-allocates.
 */
int32_t arm_gru_unidirectional_f16_temp1_get_buffer_size(const cmsis_nn_gru_params_f16 *gru_params);

/** @} */

/**
 * @addtogroup Softmax
 * @{
 */

/**
 * @copydoc arm_softmax_f32
 */
arm_cmsis_nn_status arm_softmax_f16(const float16_t *input, int32_t num_rows, int32_t row_size, float16_t *output);

/**
 * @ingroup Reduction
 * @copydoc arm_reduce_sum_f32
 */
arm_cmsis_nn_status arm_reduce_sum_f16(const float16_t *input_data,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *axis_dims,
                                       float16_t *output_data,
                                       const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Returns the first minimum's axis-relative INT32 index for a f16 tensor.
 *
 * The input is contiguous NHWC with four extents; axis is a canonical index 0..3.
 * Output contains the product of the other three extents, in row-major order
 * with the reduced axis removed. Logical ranks, negative-axis normalization and
 * squeezed output metadata are the caller's responsibility. No scratch is needed.
 *
 * A NaN never wins, regardless of payload, sign or signaling bit, as in LiteRT's
 * reference ARG_MAX/ARG_MIN: the first non-NaN extremum is selected and an
 * all-NaN line returns index 0. Equal numeric extrema retain the first index, including +0/-0 ties.
 * Infinities and subnormals follow numeric order. Selection uses raw bits, with
 * no floating-point arithmetic or conversion; numerical FP controls and
 * cumulative exception flags are preserved. Native LiteRT FP16 evaluation is not
 * implied.
 *
 * Metadata is required; extents must be nonnegative and the reduced extent must
 * be positive, even when another extent is zero. Declared input and INT32 output
 * byte counts must each fit INT32_MAX; any zero extent makes its tensor count zero.
 * Data pointers may be NULL only for zero-element tensors. Valid empty outputs
 * perform no data accesses. Buffers must be normally aligned, contiguous,
 * adequately allocated and non-overlapping with each other and metadata; capacity
 * and overlap are caller preconditions. All detected errors precede output writes.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis Canonical reduction axis, in [0,3].
 * @param[out] output_data INT32 indices, each in [0,input_dims[axis]).
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status
arm_argmin_f16(const float16_t *input_data, const cmsis_nn_dims *input_dims, int32_t axis, int32_t *output_data);

/**
 * @ingroup Reduction
 * @brief Returns the first maximum's axis-relative INT32 index for a f16 tensor.
 *
 * The input is contiguous NHWC with four extents; axis is a canonical index 0..3.
 * Output contains the product of the other three extents, in row-major order
 * with the reduced axis removed. Logical ranks, negative-axis normalization and
 * squeezed output metadata are the caller's responsibility. No scratch is needed.
 *
 * A NaN never wins, regardless of payload, sign or signaling bit, as in LiteRT's
 * reference ARG_MAX/ARG_MIN: the first non-NaN extremum is selected and an
 * all-NaN line returns index 0. Equal numeric extrema retain the first index, including +0/-0 ties.
 * Infinities and subnormals follow numeric order. Selection uses raw bits, with
 * no floating-point arithmetic or conversion; numerical FP controls and
 * cumulative exception flags are preserved. Native LiteRT FP16 evaluation is not
 * implied.
 *
 * Metadata is required; extents must be nonnegative and the reduced extent must
 * be positive, even when another extent is zero. Declared input and INT32 output
 * byte counts must each fit INT32_MAX; any zero extent makes its tensor count zero.
 * Data pointers may be NULL only for zero-element tensors. Valid empty outputs
 * perform no data accesses. Buffers must be normally aligned, contiguous,
 * adequately allocated and non-overlapping with each other and metadata; capacity
 * and overlap are caller preconditions. All detected errors precede output writes.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis Canonical reduction axis, in [0,3].
 * @param[out] output_data INT32 indices, each in [0,input_dims[axis]).
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status
arm_argmax_f16(const float16_t *input_data, const cmsis_nn_dims *input_dims, int32_t axis, int32_t *output_data);

/**
 * @ingroup Reduction
 * @brief Reduces a f16 NHWC tensor to its maximum along a binary axis mask.
 *
 * Values are selected without floating-point arithmetic, accumulation or conversion.
 * Any NaN in a reduction yields canonical quiet NaN (0x7e00); infinities and subnormals
 * retain their bits. Equal numeric values retain the first input in row-major order,
 * including zero signs. Scalar and MVE paths share this bit contract independently of
 * FP controls. LiteRT nonfinite/zero-sign behavior may differ by shape/resolver. Refs #498.
 *
 * A zero mask copies bits unchanged, including NaN payloads. Reducing a singleton axis
 * instead canonicalizes NaNs. An empty reduced domain produces -Inf; an empty output
 * performs no accesses to data buffers.
 *
 * All metadata pointers are required. Extents must be nonnegative, mask entries exactly
 * 0 or 1, and output extents equal input extents with reduced axes retained as 1.
 * Declared input/output byte counts must each fit INT32_MAX; any zero extent makes its
 * tensor count zero. Data pointers may be NULL only for zero-element tensors. Buffers
 * must be contiguous, normally aligned, adequately allocated and non-overlapping;
 * allocation capacity and overlap are caller preconditions, not runtime checks.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis_dims Four binary reduction flags.
 * @param[out] output_data Output tensor.
 * @param[in] output_dims NHWC output shape with reduced axes retained as 1.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR before any output write.
 */
arm_cmsis_nn_status arm_reduce_max_f16(const float16_t *input_data,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *axis_dims,
                                       float16_t *output_data,
                                       const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Reduces a f16 NHWC tensor to its minimum along a binary axis mask.
 *
 * Values are selected without floating-point arithmetic, accumulation or conversion.
 * Any NaN in a reduction yields canonical quiet NaN (0x7e00); infinities and subnormals
 * retain their bits. Equal numeric values retain the first input in row-major order,
 * including zero signs. Scalar and MVE paths share this bit contract independently of
 * FP controls. LiteRT nonfinite/zero-sign behavior may differ by shape/resolver. Refs #498.
 *
 * A zero mask copies bits unchanged, including NaN payloads. Reducing a singleton axis
 * instead canonicalizes NaNs. An empty reduced domain produces +Inf; an empty output
 * performs no accesses to data buffers.
 *
 * All metadata pointers are required. Extents must be nonnegative, mask entries exactly
 * 0 or 1, and output extents equal input extents with reduced axes retained as 1.
 * Declared input/output byte counts must each fit INT32_MAX; any zero extent makes its
 * tensor count zero. Data pointers may be NULL only for zero-element tensors. Buffers
 * must be contiguous, normally aligned, adequately allocated and non-overlapping;
 * allocation capacity and overlap are caller preconditions, not runtime checks.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis_dims Four binary reduction flags.
 * @param[out] output_data Output tensor.
 * @param[in] output_dims NHWC output shape with reduced axes retained as 1.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR before any output write.
 */
arm_cmsis_nn_status arm_reduce_min_f16(const float16_t *input_data,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *axis_dims,
                                       float16_t *output_data,
                                       const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Reduces a f16 NHWC tensor to its maximum along a binary axis mask, with TFLite REDUCE_MAX results.
 *
 * Bit-exact with TFLM's reference_ops::ReduceGeneric with init = the lowest finite half and the reducer
 * `in > current ? in : current`, for every input: the reduction starts from -65504 (0xfbff), a NaN never
 * replaces the running value (so a window of NaNs, or of -Inf only, gives the start value), an empty
 * reduced domain gives the start value, and a zero mask folds each element into the start value rather than
 * copying it. Otherwise as @ref arm_reduce_max_f16, values are selected without floating-point arithmetic,
 * equal numeric values retain the first input in row-major order including zero signs, and scalar and MVE
 * paths agree independently of FP controls. The arguments and their checks are those of
 * @ref arm_reduce_max_f16. Refs #870.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis_dims Four binary reduction flags.
 * @param[out] output_data Output tensor.
 * @param[in] output_dims NHWC output shape with reduced axes retained as 1.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR before any output write.
 */
arm_cmsis_nn_status arm_reduce_max_tflite_f16(const float16_t *input_data,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *axis_dims,
                                              float16_t *output_data,
                                              const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Reduces a f16 NHWC tensor to its minimum along a binary axis mask, with TFLite REDUCE_MIN results.
 *
 * Bit-exact with TFLM's reference_ops::ReduceGeneric with init = the largest finite half and the reducer
 * `in < current ? in : current`, for every input: the reduction starts from +65504 (0x7bff), a NaN never
 * replaces the running value (so a window of NaNs, or of +Inf only, gives the start value), an empty
 * reduced domain gives the start value, and a zero mask folds each element into the start value rather than
 * copying it. Otherwise as @ref arm_reduce_min_f16, values are selected without floating-point arithmetic,
 * equal numeric values retain the first input in row-major order including zero signs, and scalar and MVE
 * paths agree independently of FP controls. The arguments and their checks are those of
 * @ref arm_reduce_min_f16. Refs #870.
 *
 * @param[in] input_data Input tensor.
 * @param[in] input_dims Four NHWC extents.
 * @param[in] axis_dims Four binary reduction flags.
 * @param[out] output_data Output tensor.
 * @param[in] output_dims NHWC output shape with reduced axes retained as 1.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR before any output write.
 */
arm_cmsis_nn_status arm_reduce_min_tflite_f16(const float16_t *input_data,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *axis_dims,
                                              float16_t *output_data,
                                              const cmsis_nn_dims *output_dims);

/**
 * @ingroup Reduction
 * @brief Computes the mean of a float16 tensor along the specified axes.
 *
 * Values are accumulated and divided in float32, then rounded once to
 * float16. NaN and Inf propagate. Vector and scalar builds may differ in
 * final ulps because float accumulation order differs. Builds at -Ofast
 * (the shipped CMSIS_OPTIMIZATION_LEVEL) may additionally differ from
 * lower optimization levels by 1 ulp for non-power-of-two reduction
 * counts: -freciprocal-math turns the divide-by-count into a
 * multiply-by-reciprocal, which rounds differently.
 *
 * Unlike arm_reduce_sum_f16 (identical signature, null checks only), this
 * kernel validates shapes and returns `ARM_CMSIS_NN_ARG_ERROR` when any
 * input dimension is less than 1, when any @p output_dims entry differs
 * from the input shape with the reduced axes collapsed to 1, or when the
 * input element count or the reduction count does not fit in int32_t.
 * @p output_data must not overlap @p input_data: each output element is
 * written after reading its whole reduction set, so an aliased write can
 * corrupt inputs still to be read.
 *
 * @param[in]   input_data   Pointer to input tensor
 * @param[in]   input_dims   Input tensor dimensions (4D NHWC)
 * @param[in]   axis_dims    4D binary axis mask (non-zero = reduce that axis)
 * @param[out]  output_data  Pointer to output tensor
 * @param[in]   output_dims  Output tensor dimensions (reduced axes have size 1)
 *
 * @return `ARM_CMSIS_NN_SUCCESS` on success or `ARM_CMSIS_NN_ARG_ERROR` on invalid arguments.
 */
arm_cmsis_nn_status arm_nn_mean_f16(const float16_t *input_data,
                                    const cmsis_nn_dims *input_dims,
                                    const cmsis_nn_dims *axis_dims,
                                    float16_t *output_data,
                                    const cmsis_nn_dims *output_dims);

/** @} */

/**
 * @addtogroup Gather
 * @{
 */

/**
 * @brief Gather contiguous slices along an axis.
 *
 * Data rank is 1..4 and indices rank is 0..4; rank-0 indices contain one index.
 * Negative axis normalizes by input_rank; negative batch_dims normalizes by
 * coords_rank. After normalization, 0 <= batch_dims <= coords_rank and
 * batch_dims <= axis < input_rank. Leading batch dimensions must match.
 * The inferred output shape is input_shape[:axis] +
 * indices_shape[batch_dims:] + input_shape[axis + 1:].
 *
 * Shapes use the first rank fields of cmsis_nn_dims in n, h, w, c order;
 * unused fields are ignored. The inferred output rank must be 0..4, and
 * output_dims must match its leading dimensions. A rank-0 output is one element.
 * All dimension extents must be nonnegative. Input, index and output buffer
 * byte counts must each fit INT32_MAX; this is a CORE capacity limit.
 *
 * All metadata pointers are required. A NULL data, indices or output pointer is
 * accepted only when that respective buffer has zero elements. Valid empty
 * calls copy nothing. All supplied indices are checked, even for empty output.
 * Coordinates must be nonnegative and below their corresponding axis extent.
 * Invalid metadata or indices return ARG_ERROR without changing output.
 *
 * This operation preserves all bits, including NaN payloads, signed zero and
 * subnormals, independently of floating-point controls. Buffers must not overlap.
 * No scratch buffer is required. Portable copies use existing MVE copy paths
 * when enabled.
 *
 * @param[in] input_data Input data buffer.
 * @param[in] input_dims Input shape in leading-dimension order.
 * @param[in] indices_data Signed 32-bit indices.
 * @param[in] indices_dims Indices shape in leading-dimension order.
 * @param[in] params Ranks and gathering parameters.
 * @param[out] output_data Output data buffer.
 * @param[in] output_dims Inferred output shape in leading-dimension order.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_gather_f16(const float16_t *input_data,
                                   const cmsis_nn_dims *input_dims,
                                   const int32_t *indices_data,
                                   const cmsis_nn_dims *indices_dims,
                                   const cmsis_nn_gather_params *params,
                                   float16_t *output_data,
                                   const cmsis_nn_dims *output_dims);

/**
 * @brief Gather contiguous slices using coordinate tuples.
 *
 * Data rank is 1..4 and indices rank is 1..4. The final indices dimension
 * is the tuple width, which must be at least one. batch_dims is a TensorFlow-style
 * extension (not a LiteRT builtin option): 0 <= batch_dims < indices_rank,
 * batch_dims < params_rank, and batch_dims + tuple_width <= params_rank.
 * Leading batch dimensions must match. The inferred output shape is
 * indices_shape[:-1] + params_shape[batch_dims + tuple_width:].
 * Empty data with a nonempty index buffer is rejected.
 *
 * Shapes use the first rank fields of cmsis_nn_dims in n, h, w, c order;
 * unused fields are ignored. The inferred output rank must be 0..4, and
 * output_dims must match its leading dimensions. A rank-0 output is one element.
 * All dimension extents must be nonnegative. Input, index and output buffer
 * byte counts must each fit INT32_MAX; this is a CORE capacity limit.
 *
 * All metadata pointers are required. A NULL data, indices or output pointer is
 * accepted only when that respective buffer has zero elements. Valid empty
 * calls copy nothing. All supplied indices are checked, even for empty output.
 * Coordinates must be nonnegative and below their corresponding axis extent.
 * Invalid metadata or indices return ARG_ERROR without changing output.
 *
 * This operation preserves all bits, including NaN payloads, signed zero and
 * subnormals, independently of floating-point controls. Buffers must not overlap.
 * No scratch buffer is required. Portable copies use existing MVE copy paths
 * when enabled.
 *
 * @param[in] params_data Input data buffer.
 * @param[in] params_dims Input shape in leading-dimension order.
 * @param[in] indices_data Signed 32-bit indices.
 * @param[in] indices_dims Indices shape in leading-dimension order.
 * @param[in] params Ranks and gathering parameters.
 * @param[out] output_data Output data buffer.
 * @param[in] output_dims Inferred output shape in leading-dimension order.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_gather_nd_f16(const float16_t *params_data,
                                      const cmsis_nn_dims *params_dims,
                                      const int32_t *indices_data,
                                      const cmsis_nn_dims *indices_dims,
                                      const cmsis_nn_gather_nd_params *params,
                                      float16_t *output_data,
                                      const cmsis_nn_dims *output_dims);

    /** @} */

#endif /* ARM_NN_ENABLE_F16 */

#ifdef __cplusplus
}
#endif

#endif /* ARM_NNFUNCTIONS_FLT_H */
