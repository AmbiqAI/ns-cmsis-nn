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
 * Title:        arm_nnfunctions.h
 * Description:  Public header file for CMSIS NN Library
 *
 * $Date:        21 December 2026
 * $Revision:    V.19.3.0
 *
 * Target :  Arm(R) M-Profile Architecture
 * -------------------------------------------------------------------- */

/**
 * @defgroup Public Public
 * A collection of functions to perform basic operations for neural network layers. Functions with a _s8 suffix support
 * TensorFlow Lite framework.
 */

#ifndef ARM_NNFUNCTIONS_H
#define ARM_NNFUNCTIONS_H

/** Exact-rational INT8 bilinear resize direct entries are available. */
#define ARM_NN_HAS_RESIZE_BILINEAR_S8 1

/** Boolean casts to INT32 and enabled FP32, and direct true-count reduction. */
#define ARM_NN_HAS_BOOL_CAST 1

/** Direct paired FP32 sine and cosine entry is available. */
#define ARM_NN_HAS_SINCOS_F32 1

/** Direct paired FP16 sine and cosine entry is available. */
#define ARM_NN_HAS_SINCOS_F16 1

/* Direct row-wise FP32 L2 normalization. */
#define ARM_NN_HAS_L2_NORMALIZATION_F32 1

/** FP32 ordered GREATER with NHWC broadcasting and bit-preserving strided SELECT_V2. */
#define ARM_NN_HAS_PREDICATES_F32 1

/** Bilinear resize with exact grid indexing and interpolation in the enabled tensor precision. */
#define ARM_NN_HAS_RESIZE_BILINEAR_FLOAT 1

/** arm_dequantize_f16_bits_f32 keeps a NaN's sign and payload on the MVE vector path too (#871). */
#define ARM_NN_HAS_DEQUANTIZE_F16_NAN_PAYLOAD 1

/** The default float16 depthwise entries accumulate every tap in float32 on MVE builds too; the _acc16 entries are the
 *  float16-lane fast path (#830). */
#define ARM_NN_HAS_DEPTHWISE_F16_ACC32 1

/** NHWC broadcast squared difference for enabled floating-point types. */
#define ARM_NN_HAS_SQUARED_DIFFERENCE_BROADCAST_FLOAT 1

/** The float32 NHWC convolution and direct OHWI entries accept grouped standard filters. */
#define ARM_NN_HAS_GROUPED_CONV_F32 1

#include "arm_nn_math_types.h"
#include "arm_nn_types.h"

#if ARM_NN_FLOAT_API_ENABLED
    #include "arm_nnfunctions_flt.h"
#endif

#define USE_INTRINSIC

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup NNConv Convolution Functions
 *
 * Collection of convolution, depthwise convolution functions and their variants.
 *
 * The convolution is implemented in 2 steps: im2col and General Matrix Multiplication(GEMM)
 *
 * im2col is a process of converting each patch of image data into
 * a column. After im2col, the convolution is computed as matrix-matrix
 * multiplication.
 *
 * To reduce the memory footprint, the im2col is performed partially.
 * Each iteration, only a few column (i.e., patches) are generated followed
 * by GEMM.
 *
 */

/**
 * @brief s4 convolution layer wrapper function with the main purpose to call the optimal kernel available in
 *        cmsis-nn  to perform the convolution.
 *
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_wrapper_s4_get_buffer_size will return the buffer_size if required.
 *                                The caller is expected to clear the buffer ,if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                Range of conv_params->input_offset  : [-127, 128]
 *                                Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the
 *                                spatial filter dimensions
 * @param[in]      filter_data    Filter data pointer. Data type: int8 packed with 2x int4
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Bias data pointer. Data type: int32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 */
arm_cmsis_nn_status arm_convolve_wrapper_s4(const cmsis_nn_context *ctx,
                                            const cmsis_nn_conv_params *conv_params,
                                            const cmsis_nn_per_channel_quant_params *quant_params,
                                            const cmsis_nn_dims *input_dims,
                                            const int8_t *input_data,
                                            const cmsis_nn_dims *filter_dims,
                                            const int8_t *filter_data,
                                            const cmsis_nn_dims *bias_dims,
                                            const int32_t *bias_data,
                                            const cmsis_nn_dims *output_dims,
                                            int8_t *output_data);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s4
 *
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                Range of conv_params->input_offset  : [-127, 128]
 *                                Range of conv_params->output_offset : [-128, 127]
 * @param[in]      input_dims     Input (activation) dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims    Filter dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the spatial
 *                                filter dimensions
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         The function returns required buffer size in bytes, or -1 if the shape is out of range - a
 *                 dimension the selected route reads is negative, or the required size would not fit in an
 *                 int32_t. A route that needs no scratch buffer returns 0 for an in-range shape, but any route,
 *                 including one that needs no buffer, may return -1 when a dimension it inspects is negative, so
 *                 always test for -1 before using the value. Which dimensions a route inspects is
 *                 build-dependent, so a 0 return is not a statement that the shape is valid.
 *
 * @details    Where a byte count is computed, an out-of-range shape is reported as -1 rather than a wrapped
 *             size. Which routes compute a byte count is build-dependent - the 1x1 routes need no buffer on any
 *             build, though the 1x1 fast route still rejects a negative input_dims->c with -1, and on a Helium
 *             build the 1xN route needs none when its padding lines up with the stride - so a caller that needs
 *             its dimensions validated must validate them rather than infer validity from a non-negative return.
 */
int32_t arm_convolve_wrapper_s4_get_buffer_size(const cmsis_nn_conv_params *conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const cmsis_nn_dims *filter_dims,
                                                const cmsis_nn_dims *output_dims);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s4 for Arm(R) Helium Architecture case.
 * @copydetails arm_convolve_wrapper_s4_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_convolve_wrapper_s4_get_buffer_size(). Currently this operator does not have an
 *             mve implementation, so dsp will be used.
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a 0 from a route needing no buffer is not a statement that the shape is valid.
 *
 */
int32_t arm_convolve_wrapper_s4_get_buffer_size_mve(const cmsis_nn_conv_params *conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const cmsis_nn_dims *output_dims);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s4 for processors with DSP extension.
 * @copydetails arm_convolve_wrapper_s4_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_convolve_wrapper_s4_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a 0 from a route needing no buffer is not a statement that the shape is valid.
 *
 */
int32_t arm_convolve_wrapper_s4_get_buffer_size_dsp(const cmsis_nn_conv_params *conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const cmsis_nn_dims *output_dims);

/**
 * @brief s8 convolution layer wrapper function with the main purpose to call the optimal kernel available in
 *        cmsis-nn  to perform the convolution.
 *
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_wrapper_s8_get_buffer_size will return the buffer_size if required.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      weight_sum_ctx Per-output-channel weight sums, supplied by the caller. The selected kernel only
 *                                reads this buffer and never writes it, so it is filled once and may then be
 *                                reused for as long as filter_data, bias_data and conv_params->input_offset are
 *                                unchanged - see arm_convolve_weight_sum() for the layout and the full reuse
 *                                rules.
 *                                Fill it with arm_convolve_weight_sum(), passing conv_params->input_offset as
 *                                lhs_offset and the same bias_data given here, so that entry j holds
 *                                input_offset * sum(weights of output channel j) + bias_data[j]. That helper
 *                                returns ARM_CMSIS_NN_NO_IMPL_ERROR on non-MVE builds, which is not a failure.
 *                                Pass a valid context on every build: this wrapper dispatches to
 *                                arm_convolve_s8(), arm_convolve_1x1_s8(), arm_convolve_1x1_s8_fast(),
 *                                arm_convolve_1_x_n_s8() and arm_convolve_1x1_out_s8(). The buffer contents are
 *                                consumed only on builds with the MVE extension (ARM_MATH_MVEI), and on those
 *                                builds every one of those kernels diagnoses a NULL buf with
 *                                ARM_CMSIS_NN_ARG_ERROR; on other builds the buffer contents are unread and a NULL
 *                                buf is accepted, but the context struct itself is still dereferenced, so
 *                                weight_sum_ctx must be non-NULL on every build. An allocated-but-unfilled buffer
 *                                cannot be diagnosed that way: on MVE it yields wrong output while still
 *                                returning ARM_CMSIS_NN_SUCCESS, since an all-zero weight-sum vector is a legal
 *                                result. None of this is a guarantee about future versions.
 *                                Sized by arm_convolve_s8_get_weights_sum_size():
 *                                output_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise, and -1
 *                                for an output_dims->c that is negative or too large to size.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                Range of conv_params->input_offset  : [-127, 128]
 *                                Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the
 *                                spatial filter dimensions
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Bias data pointer. Data type: int32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - On builds with ARM_MATH_MVEI (without ARM_MATH_AUTOVECTORIZE), a layer that would run arm_convolve_s8() and
 *      is in the gate of arm_convolve_s8_small_cin() or arm_convolve_s8_3x3_c16_s1() runs that entry instead, with
 *      the same result, scratch and weight sums. The input depth is checked first, so other layers skip both gates.
 *
 */
arm_cmsis_nn_status arm_convolve_wrapper_s8(const cmsis_nn_context *ctx,
                                            const cmsis_nn_context *weight_sum_ctx,
                                            const cmsis_nn_conv_params *conv_params,
                                            const cmsis_nn_per_channel_quant_params *quant_params,
                                            const cmsis_nn_dims *input_dims,
                                            const int8_t *input_data,
                                            const cmsis_nn_dims *filter_dims,
                                            const int8_t *filter_data,
                                            const cmsis_nn_dims *bias_dims,
                                            const int32_t *bias_data,
                                            const cmsis_nn_dims *output_dims,
                                            int8_t *output_data);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s8
 *
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                Range of conv_params->input_offset  : [-127, 128]
 *                                Range of conv_params->output_offset : [-128, 127]
 * @param[in]      input_dims     Input (activation) dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims    Filter dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the spatial
 *                                filter dimensions
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         The function returns required buffer size in bytes, or -1 if the shape is out of range - a
 *                 dimension the selected route reads is negative, or the required size would not fit in an
 *                 int32_t. A route that needs no scratch buffer returns 0 for an in-range shape, but any route,
 *                 including one that needs no buffer, may return -1 when a dimension it inspects is negative, so
 *                 always test for -1 before using the value. Which dimensions a route inspects is
 *                 build-dependent, so a 0 return is not a statement that the shape is valid.
 *
 * @details    Where a byte count is computed, an out-of-range shape is reported as -1 rather than a wrapped
 *             size, and where this function composes sub-sizer results the sentinel is propagated before any
 *             ARM_NN_MAX() or sum, so it can never collapse into a plausible positive size. Which routes compute a
 *             byte count is build-dependent, and on a DSP build also compiler-dependent - the 1x1 route that is
 *             not the fast variant needs no buffer on any build, and the 1x1 fast route needs none on a DSP
 *             build outside armclang - so a caller that needs its dimensions validated must validate them
 *             rather than infer validity from a non-negative return.
 */
int32_t arm_convolve_wrapper_s8_get_buffer_size(const cmsis_nn_conv_params *conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const cmsis_nn_dims *filter_dims,
                                                const cmsis_nn_dims *output_dims);

/**
 * @brief Get the required buffer size for arm_convolve_s8 for Arm(R) Helium Architecture case.
 * @copydetails arm_convolve_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_convolve_s8_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher.
 *
 */
int32_t arm_convolve_s8_get_buffer_size_mve(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s8 for Arm(R) Helium Architecture case.
 * @copydetails arm_convolve_wrapper_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_convolve_wrapper_s8_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a 0 from a route needing no buffer is not a statement that the shape is valid.
 *
 */
int32_t arm_convolve_wrapper_s8_get_buffer_size_mve(const cmsis_nn_conv_params *conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const cmsis_nn_dims *output_dims);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s8 for processors with DSP extension.
 * @copydetails arm_convolve_wrapper_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_convolve_wrapper_s8_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a 0 from a route needing no buffer is not a statement that the shape is valid.
 *
 */
int32_t arm_convolve_wrapper_s8_get_buffer_size_dsp(const cmsis_nn_conv_params *conv_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const cmsis_nn_dims *output_dims);

/**
 * @brief s16 convolution layer wrapper function with the main purpose to call the optimal kernel available in
 *        cmsis-nn to perform the convolution.
 *
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_wrapper_s8_get_buffer_size will return the buffer_size if required
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                conv_params->input_offset  : Not used
 *                                conv_params->output_offset : Not used
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, CK] where HK and WK are the
 *                                spatial filter dimensions and CK = C_IN / groups
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Struct with optional bias data pointer. Bias data type can be int64 or int32 depending
 *                                flag in struct.
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int16
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail, including C_IN or CK not
 *                  positive, C_OUT negative, C_IN not a multiple of CK or C_OUT not a multiple of the groups, or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 */
arm_cmsis_nn_status arm_convolve_wrapper_s16(const cmsis_nn_context *ctx,
                                             const cmsis_nn_conv_params *conv_params,
                                             const cmsis_nn_per_channel_quant_params *quant_params,
                                             const cmsis_nn_dims *input_dims,
                                             const int16_t *input_data,
                                             const cmsis_nn_dims *filter_dims,
                                             const int8_t *filter_data,
                                             const cmsis_nn_dims *bias_dims,
                                             const cmsis_nn_bias_data *bias_data,
                                             const cmsis_nn_dims *output_dims,
                                             int16_t *output_data);

/**
 * @brief s16 grouped convolution optimized for the case where filter_dims->c == 1
 *        and input_ch == output_ch (channel multiplier = 1).
 *
 * @param[in]      ctx            Function context (unused, pass NULL-initialised).
 * @param[in]      conv_params    Convolution parameters (strides, dilations, pads, activation).
 * @param[in]      quant_params   Per-channel quantization info (multiplier and shift).
 * @param[in]      input_dims     Input tensor dimensions.  Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input data pointer.  Data type: int16
 * @param[in]      filter_dims    Filter tensor dimensions.  Format: [C_OUT, HK, WK, 1]
 * @param[in]      filter_data    Filter data pointer.  Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions (unused, may be zero-initialised).
 * @param[in]      bias_data      Optional bias struct (int32 or int64).  May be NULL.
 * @param[in]      output_dims    Output tensor dimensions.  Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer.  Data type: int16
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success.
 */
arm_cmsis_nn_status arm_convolve_s16_group_ch_mult_1(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_conv_params *conv_params,
                                                     const cmsis_nn_per_channel_quant_params *quant_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const int16_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const int8_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const cmsis_nn_bias_data *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     int16_t *output_data);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s16.
 *
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                conv_params->input_offset  : Not used
 *                                conv_params->output_offset : Not used
 * @param[in]      input_dims     Input (activation) dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims    Filter dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the spatial
 *                                filter dimensions
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return         The function returns required buffer size in bytes, or -1 if any dimension it reads is
 *                 negative or the required size would not fit in an int32_t
 *
 * @details    An out-of-range shape is reported as -1 rather than a wrapped size. Where this function
 *             composes sub-sizer results, the sentinel is propagated before any ARM_NN_MAX() or sum, so it can
 *             never collapse into a plausible positive size.
 */
int32_t arm_convolve_wrapper_s16_get_buffer_size(const cmsis_nn_conv_params *conv_params,
                                                 const cmsis_nn_dims *input_dims,
                                                 const cmsis_nn_dims *filter_dims,
                                                 const cmsis_nn_dims *output_dims);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s16 for for processors with DSP extension.
 * @copydetails arm_convolve_wrapper_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_convolve_wrapper_s16_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher.
 *
 */
int32_t arm_convolve_wrapper_s16_get_buffer_size_dsp(const cmsis_nn_conv_params *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const cmsis_nn_dims *output_dims);

/**
 * @brief Get the required buffer size for arm_convolve_wrapper_s16 for Arm(R) Helium Architecture case.
 * @copydetails arm_convolve_wrapper_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_convolve_wrapper_s16_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher.
 *
 */
int32_t arm_convolve_wrapper_s16_get_buffer_size_mve(const cmsis_nn_conv_params *conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const cmsis_nn_dims *output_dims);

/**
 * @brief Basic s4 convolution function
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_s4_get_buffer_size will return the buffer_size if required.
 *                                The caller is expected to clear the buffer ,if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                Range of conv_params->input_offset  : [-127, 128]
 *                                Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the
 *                                spatial filter dimensions
 * @param[in]      filter_data    Packed Filter data pointer. Data type: int8 packed with 2x int4
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Optional bias data pointer. Data type: int32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8

 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - ctx->buf is NULL, or a dimension, padding, stride or
 *                                                      dilation that arm_convolve_s8() rejects. The filter C is not
 *                                                      read; it is taken to be C_IN.
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 *    2. Additional memory is required for optimization. Refer to argument 'ctx' for details.
 *
 */
arm_cmsis_nn_status arm_convolve_s4(const cmsis_nn_context *ctx,
                                    const cmsis_nn_conv_params *conv_params,
                                    const cmsis_nn_per_channel_quant_params *quant_params,
                                    const cmsis_nn_dims *input_dims,
                                    const int8_t *input_data,
                                    const cmsis_nn_dims *filter_dims,
                                    const int8_t *filter_data,
                                    const cmsis_nn_dims *bias_dims,
                                    const int32_t *bias_data,
                                    const cmsis_nn_dims *output_dims,
                                    int8_t *output_data);

/**
 * @brief Basic s4 convolution function with a requirement of even number of kernels.
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_even_s4_get_buffer_size will return the buffer_size if required.
 *                                The caller is expected to clear the buffer ,if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                Range of conv_params->input_offset  : [-127, 128]
 *                                Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the
 *                                spatial filter dimensions. Note the product must be even.
 * @param[in]      filter_data    Packed Filter data pointer. Data type: int8 packed with 2x int4
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Optional bias data pointer. Data type: int32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> if successful or
 *                                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if incorrect arguments or
 *                                  <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> if not for MVE
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 *    2. Additional memory is required for optimization. Refer to argument 'ctx' for details.
 *
 */
arm_cmsis_nn_status arm_convolve_even_s4(const cmsis_nn_context *ctx,
                                         const cmsis_nn_conv_params *conv_params,
                                         const cmsis_nn_per_channel_quant_params *quant_params,
                                         const cmsis_nn_dims *input_dims,
                                         const int8_t *input_data,
                                         const cmsis_nn_dims *filter_dims,
                                         const int8_t *filter_data,
                                         const cmsis_nn_dims *bias_dims,
                                         const int32_t *bias_data,
                                         const cmsis_nn_dims *output_dims,
                                         int8_t *output_data);

/**
 * @brief Basic s8 convolution function
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_s8_get_buffer_size will return the buffer_size if required.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      weight_sum_ctx Per-output-channel weight sums, supplied by the caller. This function only reads
 *                                the buffer and never writes it, so it is filled once and may then be reused for
 *                                as long as filter_data, bias_data and conv_params->input_offset are unchanged -
 *                                see arm_convolve_weight_sum() for the layout and the full reuse rules.
 *                                Fill it with arm_convolve_weight_sum(), passing conv_params->input_offset as
 *                                lhs_offset and the same bias_data given here, so that entry j holds
 *                                input_offset * sum(weights of output channel j) + bias_data[j]. For grouped
 *                                convolution the entries run over all output_dims->c channels, groups laid out
 *                                consecutively. That helper returns ARM_CMSIS_NN_NO_IMPL_ERROR on non-MVE builds,
 *                                which is not a failure.
 *                                Pass a valid context on every build. Currently the contents are read only on
 *                                builds with the MVE extension (ARM_MATH_MVEI); an unfilled buffer there yields
 *                                wrong output while still returning ARM_CMSIS_NN_SUCCESS, and a NULL buf is
 *                                currently reported as ARM_CMSIS_NN_ARG_ERROR. On other builds this function
 *                                currently derives the same quantity itself and does not read the context. None
 *                                of this is a guarantee about future versions.
 *                                Sized by arm_convolve_s8_get_weights_sum_size():
 *                                output_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise, and -1
 *                                for an output_dims->c that is negative or too large to size.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                Range of conv_params->input_offset  : [-127, 128]
 *                                Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, CK] where HK, WK and CK are the
 *                                spatial filter dimensions. CK != C_IN is used for grouped convolution, in which
 *                                case the required conditions are C_IN = N * CK and C_OUT = N * M for N groups of
 *                                size M.
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Optional bias data pointer. Data type: int32
 * @param[in]      upscale_dims   Upscale tensor dimensions for transpose. Format: [H_UP, W_UP]. An upscale factor
 *                                of 2 in H or W upscales that axis (any other value is read as 1); a grouped
 *                                layer with a factor of 2 returns ARM_CMSIS_NN_ARG_ERROR.
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> if successful or
 *                                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if incorrect arguments (among them a C_IN or
 *                                  CK that is not positive, a negative C_OUT, a C_IN that is not a multiple of CK, a
 *                                  C_OUT that is not a multiple of the group count, a grouped layer with an upscale
 *                                  factor of 2, or a value the kernel cannot hold: a C_IN, C_OUT, W, H, padding or
 *                                  stride outside [0, 65,535], a patch KW * KH * CK above INT32_MAX / 4, a filter
 *                                  C_OUT * KW * KH * CK or an input or output H * W or H * W * C above INT32_MAX, an
 *                                  output W or H times the stride above INT32_MAX / 2, or a (KW - 1) or (KH - 1)
 *                                  times the dilation outside +-INT32_MAX / 2) or
 *                                  <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 *    2. Additional memory is required for optimization. Refer to argument 'ctx' for details.
 *
 */
arm_cmsis_nn_status arm_convolve_s8(const cmsis_nn_context *ctx,
                                    const cmsis_nn_context *weight_sum_ctx,
                                    const cmsis_nn_conv_params *conv_params,
                                    const cmsis_nn_per_channel_quant_params *quant_params,
                                    const cmsis_nn_dims *input_dims,
                                    const int8_t *input_data,
                                    const cmsis_nn_dims *filter_dims,
                                    const int8_t *filter_data,
                                    const cmsis_nn_dims *bias_dims,
                                    const int32_t *bias_data,
                                    const cmsis_nn_dims *upscale_dims,
                                    const cmsis_nn_dims *output_dims,
                                    int8_t *output_data);

/**
 * @brief s8 1x1 convolution for input depths of 1 to 16, where one vector holds a whole dot product. Output channels
 *        are the outer loop, so each filter row stays in a register across all pixels, and four pixels are reduced,
 *        requantized and stored per step; an input depth of 8 loads two pixels per vector.
 *
 * @param[in]      ctx            Function context; unused, the entry needs no scratch
 * @param[in]      weight_sum_ctx Per-output-channel weight sums, as for arm_convolve_1x1_s8_fast()
 * @param[in]      conv_params    Convolution parameters, as for arm_convolve_1x1_s8_fast()
 * @param[in]      quant_params   Per-channel quantization info
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, 1, 1, C_IN]
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Bias data pointer. Data type: int32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - weight_sum_ctx->buf is NULL on builds with ARM_MATH_MVEI
 *                                                      and without ARM_MATH_AUTOVECTORIZE (checked before the
 *                                                      gate)
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the layer is outside the gate, C_OUT is not positive
 *                                                          or differs from the filter's output depth, N x H x W x
 *                                                          C_OUT, C_OUT x C_IN or the weight sums' C_OUT x 4 bytes
 *                                                          exceed INT32_MAX, or the build lacks
 *                                                          ARM_MATH_MVEI or defines ARM_MATH_AUTOVECTORIZE; nothing is
 *                                                          written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - Without CMSIS_NN_USE_SINGLE_ROUNDING the output is identical to arm_convolve_1x1_s8_fast(). Input and
 *      output must not overlap. The bias is read through the weight sums, which arm_convolve_weight_sum() fills as
 *      for arm_convolve_1x1_s8_fast(); bias_dims and bias_data are unused.
 *    - Gate, as arm_nn_is_convolve_s8_1x1_short_k computes it: a 1x1 kernel with no padding, unit stride and
 *      dilation, CK equal to C_IN, C_IN from 1 to 16, and N, H and W positive. No scratch is used.
 *    - It is a direct entry for callers that select the kernel per layer ahead of time: neither
 *      arm_convolve_1x1_s8_fast() nor arm_convolve_wrapper_s8() calls it. Such a caller calls it for layers in the
 *      gate and arm_convolve_1x1_s8_fast() otherwise, or on <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>. It is faster
 *      than arm_convolve_1x1_s8_fast() from about 8 pixels per call; both take the same arguments and weight sums.
 *
 */
arm_cmsis_nn_status arm_convolve_1x1_s8_short_k(const cmsis_nn_context *ctx,
                                                const cmsis_nn_context *weight_sum_ctx,
                                                const cmsis_nn_conv_params *conv_params,
                                                const cmsis_nn_per_channel_quant_params *quant_params,
                                                const cmsis_nn_dims *input_dims,
                                                const int8_t *input_data,
                                                const cmsis_nn_dims *filter_dims,
                                                const int8_t *filter_data,
                                                const cmsis_nn_dims *bias_dims,
                                                const int32_t *bias_data,
                                                const cmsis_nn_dims *output_dims,
                                                int8_t *output_data);

/**
 * @brief s8 1x1 convolution with unit stride for processors with the DSP extension and no MVE (Cortex-M4, M7, M33).
 *        Two pixels x two output channels per block over a widened pixel pair, with the requantization fused; one
 *        pixel x four channels for an odd last row or a single pixel.
 *
 * @param[in, out] ctx            Function context with arm_convolve_1x1_s8_dsp_get_buffer_size() bytes of scratch,
 *                                all of which may be written; it must not overlap the input or output. ctx->size is
 *                                not read.
 * @param[in]      conv_params    Convolution parameters, as for arm_convolve_1x1_s8_fast()
 * @param[in]      quant_params   Per-channel quantization info
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, 1, 1, C_IN]
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]; unused
 * @param[in]      bias_data      Optional bias data pointer. Data type: int32
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - ctx->buf is NULL; a negative N, H, W or C_OUT, a C_IN
 *                                                      below 1, an output H or W other than the input's, or a pixel
 *                                                      count past INT32_MAX; an input offset outside
 *                                                      [-32640, 32640] (the offset input is kept as int16); or an
 *                                                      activation bound outside int8. Nothing is written
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the layer is outside arm_nn_is_convolve_s8_1x1_dsp
 *                                                          (padding or a stride other than 1 included), or the
 *                                                          build lacks the DSP extension or unaligned access, is
 *                                                          big-endian, has MVE, uses RWPI, enforces branch targets
 *                                                          (-mbranch-protection) or defines
 *                                                          CMSIS_NN_USE_SINGLE_ROUNDING;
 *                                                          nothing is written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_convolve_1x1_s8_fast() (double rounding) for every multiplier and shift; any
 *      but those TFLite computes (2^30 to 2^31 - 1 with a shift from -31 to -1, or zero with a shift from -31 to 0)
 *      runs in C.
 *      Input and output must not overlap. The assembly uses r9, so the build must not reserve it (-ffixed-r9).
 *    - Gate, as arm_nn_is_convolve_s8_1x1_dsp computes it from the shape alone: a 1x1 kernel with no padding,
 *      unit stride and dilation, CK equal to C_IN, and C_IN of at least 4.
 *    - arm_convolve_wrapper_s8() does not route to it: a caller that selects kernels per layer calls it directly
 *      and falls back to arm_convolve_wrapper_s8() on ARM_CMSIS_NN_NO_IMPL_ERROR.
 *
 */
arm_cmsis_nn_status arm_convolve_1x1_s8_dsp(const cmsis_nn_context *ctx,
                                            const cmsis_nn_conv_params *conv_params,
                                            const cmsis_nn_per_channel_quant_params *quant_params,
                                            const cmsis_nn_dims *input_dims,
                                            const int8_t *input_data,
                                            const cmsis_nn_dims *filter_dims,
                                            const int8_t *filter_data,
                                            const cmsis_nn_dims *bias_dims,
                                            const int32_t *bias_data,
                                            const cmsis_nn_dims *output_dims,
                                            int8_t *output_data);

/**
 * @brief Get the required buffer size for arm_convolve_1x1_s8_dsp(): the widened pixel pair (16 bytes per group of
 *        four input channels) and a parameter table of 768 bytes, plus 4 bytes of alignment.
 *
 * @param[in]       input_dims   Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *
 * @return          The required buffer size in bytes, or -1 when C_IN is negative or the size exceeds INT32_MAX
 *
 */
int32_t arm_convolve_1x1_s8_dsp_get_buffer_size(const cmsis_nn_dims *input_dims);

/**
 * @brief s8 convolution for input depths of 1 to 3, such as the first layer of an image or audio model. It copies
 *        each kernel row with one predicated vector load and multiplies four output channels per step.
 *
 * @param[in, out] ctx            Function context with arm_convolve_s8_get_buffer_size() bytes of scratch, all of
 *                                which may be written
 * @param[in]      weight_sum_ctx Per-output-channel weight sums, as for arm_convolve_s8()
 * @param[in]      conv_params    Convolution parameters, as for arm_convolve_s8()
 * @param[in]      quant_params   Per-channel quantization info
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, CK]
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Bias data pointer. Data type: int32
 * @param[in]      upscale_dims   Upscale tensor dimensions for transpose. Format: [H_UP, W_UP]
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - an argument error that arm_convolve_s8() reports (ctx->buf is
 *                                                      NULL, or a dimension, padding, stride or dilation it
 *                                                      rejects), or weight_sum_ctx->buf is NULL on builds with
 *                                                      ARM_MATH_MVEI. These are checked before the gate.
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the layer is outside the gate below, or the build lacks
 *                                                          ARM_MATH_MVEI or defines ARM_MATH_AUTOVECTORIZE; nothing
 *                                                          is written, to the output or to the scratch
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_convolve_s8(). The bias is read through the weight sums, which
 *      arm_convolve_weight_sum() fills as for arm_convolve_s8(); bias_dims and bias_data are unused.
 *    - Gate: upscale_dims NULL, C_IN from 1 to 3 with CK equal to C_IN (one group), dilation 1 in both dimensions,
 *      WK and HK at least 1 with WK x C_IN at most 16 and HK x WK x C_IN at most 48, and C_OUT a positive multiple
 *      of 4. Stride, padding and batch count are as for arm_convolve_s8().
 *    - Scratch: ctx->buf holds arm_convolve_s8_get_buffer_size() bytes (4 x 16 x ceil(HK x WK x C_IN / 16) on
 *      ARM_MATH_MVEI builds), the same as arm_convolve_s8(), and needs no alignment.
 *    - It is a direct entry: arm_convolve_s8() does not call it, and arm_convolve_wrapper_s8() calls it for layers in
 *      the gate that it would otherwise pass to arm_convolve_s8(). A caller that selects the kernel per layer ahead of
 *      time calls it for layers in the gate and arm_convolve_s8() for every other layer, or on
 *      <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>. Both take the same arguments, scratch and weight sums.
 *
 */
arm_cmsis_nn_status arm_convolve_s8_small_cin(const cmsis_nn_context *ctx,
                                              const cmsis_nn_context *weight_sum_ctx,
                                              const cmsis_nn_conv_params *conv_params,
                                              const cmsis_nn_per_channel_quant_params *quant_params,
                                              const cmsis_nn_dims *input_dims,
                                              const int8_t *input_data,
                                              const cmsis_nn_dims *filter_dims,
                                              const int8_t *filter_data,
                                              const cmsis_nn_dims *bias_dims,
                                              const int32_t *bias_data,
                                              const cmsis_nn_dims *upscale_dims,
                                              const cmsis_nn_dims *output_dims,
                                              int8_t *output_data);

/**
 * @brief s8 3x3 convolution over 16 input channels with unit stride. It reads the kernel rows of a patch inside the
 *        input in place, copying only patches that cross the border, and multiplies four output pixels per filter
 *        load.
 *
 * @param[in, out] ctx            Function context with arm_convolve_s8_get_buffer_size() bytes of scratch (576 bytes
 *                                on ARM_MATH_MVEI builds), all of which may be written
 * @param[in]      weight_sum_ctx Per-output-channel weight sums, as for arm_convolve_s8()
 * @param[in]      conv_params    Convolution parameters, as for arm_convolve_s8()
 * @param[in]      quant_params   Per-channel quantization info
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, CK]
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Bias data pointer. Data type: int32
 * @param[in]      upscale_dims   Upscale tensor dimensions for transpose. Format: [H_UP, W_UP]
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - as for arm_convolve_s8_small_cin()
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the layer is outside the gate below, or the build lacks
 *                                                          ARM_MATH_MVEI or defines ARM_MATH_AUTOVECTORIZE; nothing
 *                                                          is written, to the output or to the scratch
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_convolve_s8(). The bias is read through the weight sums; bias_dims and
 *      bias_data are unused.
 *    - Gate: upscale_dims NULL, C_IN and CK both 16 (one group), HK and WK both 3, and stride and dilation 1 in both
 *      dimensions. Padding, batch count and C_OUT are as for arm_convolve_s8().
 *    - It is a direct entry: arm_convolve_s8() does not call it, and arm_convolve_wrapper_s8() calls it for layers in
 *      the gate that it would otherwise pass to arm_convolve_s8(). A caller that selects the kernel per layer ahead of
 *      time calls it for layers in the gate and arm_convolve_s8() for every other layer, or on
 *      <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>. The gate does not overlap that of arm_convolve_s8_small_cin().
 *
 */
arm_cmsis_nn_status arm_convolve_s8_3x3_c16_s1(const cmsis_nn_context *ctx,
                                               const cmsis_nn_context *weight_sum_ctx,
                                               const cmsis_nn_conv_params *conv_params,
                                               const cmsis_nn_per_channel_quant_params *quant_params,
                                               const cmsis_nn_dims *input_dims,
                                               const int8_t *input_data,
                                               const cmsis_nn_dims *filter_dims,
                                               const int8_t *filter_data,
                                               const cmsis_nn_dims *bias_dims,
                                               const int32_t *bias_data,
                                               const cmsis_nn_dims *upscale_dims,
                                               const cmsis_nn_dims *output_dims,
                                               int8_t *output_data);

/**
 * @brief Get the required buffer size for s4 convolution function
 *
 * @param[in]       input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims           Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK
 * are the spatial filter dimensions
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative
 *                  or the required size would not fit in an int32_t
 *
 * @details    The dimensions and the byte count are both checked here, so an out-of-range shape returns -1 on
 *             every build target rather than a wrapped size.
 */
int32_t arm_convolve_s4_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

/**
 * @brief Get the required buffer size for arm_convolve_even_s4
 *
 * @param[in]       input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims           Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK
 * are the spatial filter dimensions
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative
 *                  or the required size would not fit in an int32_t
 *
 * @details    Forwards to arm_convolve_s4_get_buffer_size(): the even_s4 kernel stages up to four im2col rows of
 *             filter_dims->w * filter_dims->h * input_dims->c int8 elements, byte-for-byte the size that sizer
 *             returns. The equality, including the -1 answers for out-of-range shapes, is pinned by a Unity test.
 */
int32_t arm_convolve_even_s4_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

/**
 * @brief Get the required buffer size for s8 convolution function
 *
 * @param[in]       input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims           Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK
 * are the spatial filter dimensions
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative
 *                  or the required size would not fit in an int32_t
 *
 * @details    The dimensions are checked here, so a negative dimension returns -1 on every build target. The byte
 *             count is range-checked inside the selected leg instead, because the Helium and non-Helium legs use
 *             different formulas, so a shape whose dimension product overflows is only reported by the leg that
 *             actually computes a buffer for it.
 */
int32_t arm_convolve_s8_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

/**
 * @brief Get the required buffer size for s8 convolution and depthwise convolution weight sum
 *
 * @param[in]       output_dims            Output (activation) tensor dimensions. Format: [N, H, W, C_COUT]
 * @return          The function returns required weight sum buffer size in bytes, or -1 if output_dims->c is
 *                  negative or the required size would not fit in an int32_t
 *
 * @details    For a valid (non-negative, in-range) output_dims->c, returns output_dims->c * sizeof(int32_t) on
 *             builds with the MVE extension and 0 elsewhere. A negative or out-of-range output_dims->c returns -1
 *             on builds with the MVE extension; elsewhere no weight sum buffer is used and the answer stays 0.
 */
int32_t arm_convolve_s8_get_weights_sum_size(const cmsis_nn_dims *output_dims);

/**
 * @brief Wrapper to select optimal transposed convolution algorithm depending on parameters.
 * @param[in, out] ctx                   Function context that contains the additional buffer if required by the
 *                                       function.
 *                                       arm_transpose_conv_s8_get_buffer_size() will return the buffer_size if
 *                                       required.
 *                                       The caller is expected to clear the buffer, if applicable, for security
 *                                       reasons.
 * @param[in]      weight_sum_ctx        Per-output-channel weight sums, supplied by the caller. The function
 *                                       only reads this buffer and never writes it, so it is filled once and
 *                                       may then be reused for as long as filter_data, bias_data and
 *                                       transpose_conv_params->input_offset are unchanged - see
 *                                       arm_convolve_weight_sum() for the layout and the full reuse rules.
 *                                       Fill it with arm_convolve_weight_sum(), passing
 *                                       transpose_conv_params->input_offset as lhs_offset and the same bias_data
 *                                       given here, so that entry j holds
 *                                       input_offset * sum(weights of output channel j) + bias_data[j]. That
 *                                       helper returns ARM_CMSIS_NN_NO_IMPL_ERROR on non-MVE builds, which is
 *                                       not a failure.
 *                                       Compute the sums over filter_data exactly as passed to this function:
 *                                       this wrapper guarantees that whatever filter preparation it performs
 *                                       internally preserves the per-output-channel sums, so no reversed or
 *                                       otherwise rearranged copy of the weights is needed for this step.
 *                                       Pass a valid context on every build. Currently the contents are read
 *                                       only on builds with the MVE extension (ARM_MATH_MVEI), where the
 *                                       reverse-convolution route forwards this context to arm_convolve_s8();
 *                                       an unfilled buffer there yields wrong output while still returning
 *                                       ARM_CMSIS_NN_SUCCESS, and a NULL buf is currently reported as
 *                                       ARM_CMSIS_NN_ARG_ERROR. On other builds the contents are currently not
 *                                       read. None of this is a guarantee about future versions.
 *                                       Sized by arm_convolve_s8_get_weights_sum_size():
 *                                       output_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise,
 *                                       and -1 for an output_dims->c that is negative or too large to size.
 *                                       The caller is expected to clear the buffer, if applicable, for security
 *                                       reasons.
 * @param[in, out] reverse_conv_ctx      Function context for the reversed filter used when this wrapper routes to the
 *                                       reverse convolution. Holds filter height * filter width * input channels *
 *                                       output channels int8 values;
 *                                       arm_transpose_conv_s8_get_reverse_conv_buffer_size() returns the required size
 *                                       (0 when the reverse-convolution route is not taken).
 *                                       The caller is expected to clear the buffer, if applicable, for security
 *                                        reasons.
 * @param[in]      transpose_conv_params Convolution parameters (e.g. strides, dilations, pads,...).
 *                                       Range of transpose_conv_params->input_offset  : [-127, 128]
 *                                       Range of transpose_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params          Per-channel quantization info.
 *                                       It contains the multiplier and shift values to be applied to each out channel.
 * @param[in]      input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data            Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims           Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the
 *                                       spatial filter dimensions
 * @param[in]      filter_data           Filter data pointer. Data type: int8
 * @param[in]      bias_dims             Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data             Optional bias data pointer. Data type: int32
 * @param[in]      output_dims           Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data           Output data pointer. Data type: int8

 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 *    2. Additional memory is required for optimization. Refer to arguments 'ctx' and 'reverse_conv_ctx' for details.
 *    3. Dilation is not supported: transpose_conv_params->dilation must be 1 in both dimensions,
 *       otherwise <code>ARM_CMSIS_NN_ARG_ERROR</code> is returned.
 *
 */
arm_cmsis_nn_status arm_transpose_conv_wrapper_s8(const cmsis_nn_context *ctx,
                                                  const cmsis_nn_context *weight_sum_ctx,
                                                  const cmsis_nn_context *reverse_conv_ctx,
                                                  const cmsis_nn_transpose_conv_params *transpose_conv_params,
                                                  const cmsis_nn_per_channel_quant_params *quant_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const int8_t *input_data,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const int8_t *filter_data,
                                                  const cmsis_nn_dims *bias_dims,
                                                  const int32_t *bias_data,
                                                  const cmsis_nn_dims *output_dims,
                                                  int8_t *output_data);

/**
 * @brief Basic s8 transpose convolution function
 * @param[in, out] ctx                   Function context that contains the additional buffer if required by the
 *                                       function.
 *                                       arm_transpose_conv_s8_get_buffer_size will return the buffer_size if required.
 *                                       The caller is expected to clear the buffer, if applicable, for
 *                                       security reasons.
 * @param[in, out] output_ctx            Not accessed by this function: its buffer is neither read nor written, and it
 *                                       therefore has no size requirement. The parameter exists only to keep one
 *                                       signature across the transpose-conv family, whose float twins ignore it the
 *                                       same way; arm_transpose_conv_wrapper_s8() forwards its reverse_conv_ctx into
 *                                       this slot. In-tree callers pass a valid context, whose buf may be NULL.
 * @param[in]      transpose_conv_params Convolution parameters (e.g. strides, dilations, pads,...).
 *                                       Range of transpose_conv_params->input_offset  : [-127, 128]
 *                                       Range of transpose_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params          Per-channel quantization info.
 *                                       It contains the multiplier and shift values to be applied to each out channel.
 * @param[in]      input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data            Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims           Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the
 *                                       spatial filter dimensions
 * @param[in]      filter_data           Filter data pointer. Data type: int8
 * @param[in]      bias_dims             Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data             Optional bias data pointer. Data type: int32
 * @param[in]      output_dims           Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data           Output data pointer. Data type: int8

 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 *    2. Additional memory is required for optimization. Refer to argument 'ctx' for details; 'output_ctx' is unused.
 *    3. Dilation is not supported: transpose_conv_params->dilation must be 1 in both dimensions,
 *       otherwise <code>ARM_CMSIS_NN_ARG_ERROR</code> is returned.
 *    4. Spatial and channel dimensions and strides must be positive. Batch count and padding must be nonnegative,
 *       with consistent batch/channel dimensions. Input channels must not exceed INT32_MAX - 15, so the MVE
 *       channel-rounding expression is representable. Tensor and scratch sizes and row arithmetic must fit int32_t.
 *       Requested output width plus padding must not exceed (input width - 1) * stride width +
 *       max(filter width, stride width). Output height must not exceed max(0, input height * stride height -
 *       padding height) + max(0, filter height - stride height). Unsupported geometry returns
 *       <code>ARM_CMSIS_NN_ARG_ERROR</code> before tensor or scratch access; cropped outputs remain supported.
 *
 */
arm_cmsis_nn_status arm_transpose_conv_s8(const cmsis_nn_context *ctx,
                                          const cmsis_nn_context *output_ctx,
                                          const cmsis_nn_transpose_conv_params *transpose_conv_params,
                                          const cmsis_nn_per_channel_quant_params *quant_params,
                                          const cmsis_nn_dims *input_dims,
                                          const int8_t *input_data,
                                          const cmsis_nn_dims *filter_dims,
                                          const int8_t *filter_data,
                                          const cmsis_nn_dims *bias_dims,
                                          const int32_t *bias_data,
                                          const cmsis_nn_dims *output_dims,
                                          int8_t *output_data);

/**
 * @brief Get the required buffer size for ctx in s8 transpose conv function
 *
 * @param[in]       transposed_conv_params  Transposed convolution parameters
 * @param[in]       input_dims              Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims             Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK
 *                                          are the spatial filter dimensions
 * @param[in]       out_dims                Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative,
 *                  either stride is not positive, or the required size would not fit in an int32_t
 *
 * @details    The returned size is safe for both arm_transpose_conv_s8() and
 *             arm_transpose_conv_wrapper_s8(): it is the larger of the two routes' requirements,
 *             so it may exceed what the wrapper's reverse-convolution route alone would need. When either route
 *             is out of range the sentinel is propagated ahead of that comparison, so -1 is never collapsed into
 *             a plausible positive size by the other route.
 */
int32_t arm_transpose_conv_s8_get_buffer_size(const cmsis_nn_transpose_conv_params *transposed_conv_params,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *filter_dims,
                                              const cmsis_nn_dims *out_dims);

/**
 * @brief Get the required buffer size for output_ctx in s8 transpose conv function
 *
 * @param[in]       transposed_conv_params  Transposed convolution parameters
 * @param[in]       input_dims              Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims             Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK
 *                                        are the spatial filter dimensions
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative
 *                  or the required size would not fit in an int32_t
 *
 */
int32_t arm_transpose_conv_s8_get_reverse_conv_buffer_size(const cmsis_nn_transpose_conv_params *transposed_conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const cmsis_nn_dims *filter_dims);

/**
 * @brief Get size of additional buffer required by arm_transpose_conv_s8() for Arm(R) Helium Architecture case.
 * @copydetails arm_transpose_conv_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_transpose_conv_s8_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher.
 *
 */
int32_t arm_transpose_conv_s8_get_buffer_size_mve(const cmsis_nn_transpose_conv_params *transposed_conv_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const cmsis_nn_dims *out_dims);

/**
 * @brief Basic s16 transpose convolution function (A16W8)
 * @param[in, out] ctx                   Function context. This function does not access ctx->buf, and
 *                                       arm_transpose_conv_s16_get_buffer_size() returns 0 for every valid shape.
 *                                       Callers should still size ctx from that function, since a later
 *                                       implementation may need scratch.
 * @param[in, out] output_ctx            Not accessed by this function and has no size requirement. The parameter
 *                                       keeps the signature of arm_transpose_conv_s8().
 * @param[in]      transpose_conv_params Convolution parameters (e.g. strides, pads,...).
 *                                       transpose_conv_params->input_offset  : Not used (input zero point is 0)
 *                                       transpose_conv_params->output_offset : Not used (output zero point is 0)
 *                                       transpose_conv_params->padding_offsets : Not used
 * @param[in]      quant_params          Per-channel quantization info.
 *                                       It contains the multiplier and shift values to be applied to each out channel.
 * @param[in]      input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data            Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims           Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the
 *                                       spatial filter dimensions (TFLite TRANSPOSE_CONV OHWI layout)
 * @param[in]      filter_data           Filter data pointer. Data type: int8
 * @param[in]      bias_dims             Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data             Optional bias data pointer. Data type: int64. May be NULL.
 * @param[in]      output_dims           Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data           Output data pointer. Data type: int16
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if a stride is not positive or a dilation is not 1, or
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro, int16x8 TRANSPOSE_CONV. The result is bit-exact with
 *       reference_integer_ops::TransposeConv using an int64 bias and an int64 scratch, for inputs that meet the
 *       preconditions TFLite asserts in MultiplyByQuantizedMultiplier(int64_t, int32_t, int), in both its
 *       single- and double-rounding builds. For every output channel and output element:
 *       - quant_params->multiplier[c] >= 0
 *       - quant_params->shift[c] in [-31, 7]
 *       - acc + bias in [-2^47, 2^47)
 *       - the requantized result, before the activation clamp, fits int32
 *       This function does not check them at run time. Outside them:
 *       - A negative multiplier or a shift in [8, 14] uses the same int64 arithmetic as TFLite, so the results
 *         still match while the next two conditions hold.
 *       - |acc + bias| < 2^48 keeps acc * reduced_multiplier within int64. Beyond that, the product overflows
 *         int64, which is undefined behaviour here and in TFLite.
 *       - A shift >= 15 makes the shift count zero or negative, which is undefined behaviour here and in TFLite.
 *       - A result outside int32 differs: TFLite truncates it to int32 before the clamp, while this function
 *         clamps the int64 result to [activation.min, activation.max].
 *    2. Integer widths: input int16, weights int8, bias int64, accumulator int64. Each int16 x int8 product is
 *       formed in int32 and added to the int64 accumulator; the bias is added once after the last product.
 *    3. Requantization matches TFLite MultiplyByQuantizedMultiplier(int64_t, int32_t, int): the multiplier is
 *       reduced to 16 bits, (multiplier + 2^15) >> 16 saturated at 0x7FFF, then
 *       result = (acc * reduced + 2^(14 - shift)) >> (15 - shift), computed in int64 and clamped to
 *       [activation.min, activation.max]. Zero points are 0 on input and output.
 *    4. Scratch: none. ctx and output_ctx are not accessed.
 *    5. Output position (y, x) of out channel o sums every input (iy, ix) and tap (ky, kx) with
 *       iy * stride.h - padding.h + ky == y and ix * stride.w - padding.w + kx == x.
 *    6. Dilation is not supported: transpose_conv_params->dilation must be 1 in both dimensions.
 *    7. This is a plain C kernel with the same code on every core. It keeps the int64 accumulation of the
 *       reference; narrowing it to int32 for a given model is left to an optimized implementation.
 *
 */
arm_cmsis_nn_status arm_transpose_conv_s16(const cmsis_nn_context *ctx,
                                           const cmsis_nn_context *output_ctx,
                                           const cmsis_nn_transpose_conv_params *transpose_conv_params,
                                           const cmsis_nn_per_channel_quant_params *quant_params,
                                           const cmsis_nn_dims *input_dims,
                                           const int16_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const int8_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const int64_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           int16_t *output_data);

/**
 * @brief Get the required buffer size for ctx in s16 transpose conv function
 *
 * @param[in]       transposed_conv_params  Transposed convolution parameters
 * @param[in]       input_dims              Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims             Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK
 *                                          are the spatial filter dimensions
 * @param[in]       out_dims                Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @return          The function returns the required buffer size in bytes, which is 0 for this implementation,
 *                  or -1 if any dimension is negative or either stride is not positive
 *
 */
int32_t arm_transpose_conv_s16_get_buffer_size(const cmsis_nn_transpose_conv_params *transposed_conv_params,
                                               const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *filter_dims,
                                               const cmsis_nn_dims *out_dims);

/**
 * @brief Get size of additional buffer required by arm_transpose_conv_s16() for Arm(R) Helium Architecture case.
 * @copydetails arm_transpose_conv_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_transpose_conv_s16_get_buffer_size().
 *
 */
int32_t arm_transpose_conv_s16_get_buffer_size_mve(const cmsis_nn_transpose_conv_params *transposed_conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const cmsis_nn_dims *out_dims);

/**
 * @brief Basic s16 convolution function
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_s16_get_buffer_size will return the buffer_size if required.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                conv_params->input_offset  : Not used
 *                                conv_params->output_offset : Not used
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, CK] where HK and WK are the
 *                                spatial filter dimensions and CK = C_IN / groups
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Struct with optional bias data pointer. Bias data type can be int64 or int32 depending
 *                                flag in struct.
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int16
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> if successful or
 *                                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if incorrect arguments, including C_IN or
 *                                  CK not positive, C_OUT negative, C_IN not a multiple of CK or C_OUT not a
 *                                  multiple of the groups, or
 *                                  <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 *    2. Additional memory is required for optimization. Refer to argument 'ctx' for details.
 *
 */
arm_cmsis_nn_status arm_convolve_s16(const cmsis_nn_context *ctx,
                                     const cmsis_nn_conv_params *conv_params,
                                     const cmsis_nn_per_channel_quant_params *quant_params,
                                     const cmsis_nn_dims *input_dims,
                                     const int16_t *input_data,
                                     const cmsis_nn_dims *filter_dims,
                                     const int8_t *filter_data,
                                     const cmsis_nn_dims *bias_dims,
                                     const cmsis_nn_bias_data *bias_data,
                                     const cmsis_nn_dims *output_dims,
                                     int16_t *output_data);

/**
 * @brief Pointwise s16 convolution function: no stride, no padding, no dilation.
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_s16_get_buffer_size will return the buffer_size if required.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                conv_params->input_offset  : Not used
 *                                conv_params->output_offset : Not used
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK are the
 *                                spatial filter dimensions
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Struct with optional bias data pointer. Bias data type can be int64 or int32 depending
 *                                flag in struct.
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int16
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> if successful or
 *                                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if incorrect arguments (among them a C_IN
 *                                  that is not positive, a negative C_OUT, a filter C other than C_IN, a filter
 *                                  other than 1x1, or an output H or W other than the input's) or
 *                                  <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 *
 */
arm_cmsis_nn_status arm_convolve_1x1_s16_ns_np_nd(const cmsis_nn_context *ctx,
                                                  const cmsis_nn_conv_params *conv_params,
                                                  const cmsis_nn_per_channel_quant_params *quant_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const int16_t *input_data,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const int8_t *filter_data,
                                                  const cmsis_nn_dims *bias_dims,
                                                  const cmsis_nn_bias_data *bias_data,
                                                  const cmsis_nn_dims *output_dims,
                                                  int16_t *output_data);

/**
 * @brief arm_convolve_s16_fast_small_kernel function. The kernel size is <=8
 * @param[in, out] ctx            Function context that contains the additional buffer if required by the function.
 *                                arm_convolve_s16_get_buffer_size will return the buffer_size if required.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params    Convolution parameters (e.g. strides, dilations, pads,...).
 *                                conv_params->input_offset  : Not used
 *                                conv_params->output_offset : Not used
 * @param[in]      quant_params   Per-channel quantization info.
 *                                It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims     Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data     Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims    Filter tensor dimensions. Format: [C_OUT, HK, WK, CK] where HK and WK are the
 *                                spatial filter dimensions and CK = C_IN / groups
 * @param[in]      filter_data    Filter data pointer. Data type: int8
 * @param[in]      bias_dims      Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data      Struct with optional bias data pointer. Bias data type can be int64 or int32 depending
 *                                flag in struct.
 * @param[in]      output_dims    Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data    Output data pointer. Data type: int16
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> if successful or
 *                                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if incorrect arguments, including C_IN or
 *                                  CK not positive, C_OUT negative, C_IN not a multiple of CK or C_OUT not a
 *                                  multiple of the groups, or
 *                                  <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 *
 */
arm_cmsis_nn_status arm_convolve_s16_fast_small_kernel(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_conv_params *conv_params,
                                                       const cmsis_nn_per_channel_quant_params *quant_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const int16_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const int8_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const cmsis_nn_bias_data *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       int16_t *output_data);

/**
 * @brief Get the required buffer size for s16 convolution function
 *
 * @param[in]       input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims   Filter tensor dimensions. Format: [C_OUT, HK, WK, C_IN] where HK and WK
 *                                are the spatial filter dimensions
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative
 *                  or the required size would not fit in an int32_t
 *
 * @details    The dimensions are checked here, so a negative dimension returns -1 on every build target. The byte
 *             count is range-checked inside the selected leg instead, because the Helium and non-Helium legs use
 *             different formulas.
 */
int32_t arm_convolve_s16_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

/**
 * @brief Fast s4 version for 1x1 convolution (non-square shape)
 *
 * @param[in, out] ctx           Function context that contains the additional buffer if required by the function.
 *                               arm_convolve_1x1_s4_fast_get_buffer_size will return the buffer_size if required.
 *                               The caller is expected to clear the buffer ,if applicable, for security reasons.
 * @param[in]      conv_params   Convolution parameters (e.g. strides, dilations, pads,...).
 *                               Range of conv_params->input_offset  : [-127, 128]
 *                               Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-channel quantization info.
 *                               It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Filter tensor dimensions. Format: [C_OUT, 1, 1, C_IN]
 * @param[in]      filter_data   Filter data pointer. Data type: int8 packed with 2x int4
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data     Optional bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data   Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - The following constrains on the arguments apply
 *      -# conv_params->padding.w = conv_params->padding.h = 0
 *      -# conv_params->stride.w = conv_params->stride.h = 1
 *
 */
arm_cmsis_nn_status arm_convolve_1x1_s4_fast(const cmsis_nn_context *ctx,
                                             const cmsis_nn_conv_params *conv_params,
                                             const cmsis_nn_per_channel_quant_params *quant_params,
                                             const cmsis_nn_dims *input_dims,
                                             const int8_t *input_data,
                                             const cmsis_nn_dims *filter_dims,
                                             const int8_t *filter_data,
                                             const cmsis_nn_dims *bias_dims,
                                             const int32_t *bias_data,
                                             const cmsis_nn_dims *output_dims,
                                             int8_t *output_data);

/**
 * @brief s4 version for 1x1 convolution with support for non-unity stride values
 *
 * @param[in, out] ctx           Function context that contains the additional buffer if required by the function.
 *                               None is required by this function.
 * @param[in]      conv_params   Convolution parameters (e.g. strides, dilations, pads,...).
 *                               Range of conv_params->input_offset  : [-127, 128]
 *                               Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-channel quantization info.
 *                               It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Filter tensor dimensions. Format: [C_OUT, 1, 1, C_IN]
 * @param[in]      filter_data   Filter data pointer. Data type: int8 packed with 2x int4
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data     Optional bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data   Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - The following constrains on the arguments apply
 *      -# conv_params->padding.w = conv_params->padding.h = 0
 *
 */
arm_cmsis_nn_status arm_convolve_1x1_s4(const cmsis_nn_context *ctx,
                                        const cmsis_nn_conv_params *conv_params,
                                        const cmsis_nn_per_channel_quant_params *quant_params,
                                        const cmsis_nn_dims *input_dims,
                                        const int8_t *input_data,
                                        const cmsis_nn_dims *filter_dims,
                                        const int8_t *filter_data,
                                        const cmsis_nn_dims *bias_dims,
                                        const int32_t *bias_data,
                                        const cmsis_nn_dims *output_dims,
                                        int8_t *output_data);

/**
 * @brief Fast s8 version for 1x1 convolution (non-square shape)
 *
 * @param[in, out] ctx           Function context that contains the additional buffer if required by the function.
 *                               arm_convolve_1x1_s8_fast_get_buffer_size will return the buffer_size if required.
 *                               The caller is expected to clear the buffer, if applicable, for security reasons.
 *
 * @param[in]      weight_sum_ctx Per-output-channel weight sums, supplied by the caller. This function only reads
 *                                the buffer and never writes it, so it is filled once and may then be reused for
 *                                as long as filter_data, bias_data and conv_params->input_offset are unchanged -
 *                                see arm_convolve_weight_sum() for the layout and the full reuse rules.
 *                                Fill it with arm_convolve_weight_sum(), passing conv_params->input_offset as
 *                                lhs_offset and the same bias_data given here. That helper returns
 *                                ARM_CMSIS_NN_NO_IMPL_ERROR on non-MVE builds, which is not a failure.
 *                                This function reads the buffer contents only on builds with the MVE extension
 *                                (ARM_MATH_MVEI), where a NULL buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR. On
 *                                other builds the buffer contents are unread and a NULL buf is accepted, but the
 *                                context struct itself is still dereferenced, so weight_sum_ctx must be non-NULL
 *                                on every build. An allocated-but-unfilled buffer cannot be diagnosed the same
 *                                way: on MVE it yields wrong output while still returning ARM_CMSIS_NN_SUCCESS,
 *                                since an all-zero weight-sum vector is a legal result.
 *                                Note also that on an Arm Compiler build (__ARMCC_VERSION >= 6010050) with
 *                                ARM_MATH_DSP and without ARM_MATH_MVEI, supplying ctx->buf selects a buffered
 *                                path that never reads weight_sum_ctx. None of this is a guarantee about future
 *                                versions.
 *                                Sized by arm_convolve_s8_get_weights_sum_size():
 *                                output_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise, and -1
 *                                for an output_dims->c that is negative or too large to size.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params   Convolution parameters (e.g. strides, dilations, pads,...).
 *                               Range of conv_params->input_offset  : [-127, 128]
 *                               Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-channel quantization info.
 *                               It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Filter tensor dimensions. Format: [C_OUT, 1, 1, C_IN]
 * @param[in]      filter_data   Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data     Optional bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data   Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail (among them a negative N, H, W
 *                  or C_OUT, a C_IN below 1, an output H or W other than the input's, or a pixel count
 *                  N * H * W above INT32_MAX), or
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion. When the input N, H or W, or C_OUT, is
 *                  0 and no other argument is in error, the output is empty and it returns
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> at once, writing nothing.
 *                  On MVE a NULL weight_sum_ctx->buf is still an error.
 *
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - The following constrains on the arguments apply
 *      -# conv_params->padding.w = conv_params->padding.h = 0
 *      -# conv_params->stride.w = conv_params->stride.h = 1
 *
 */
arm_cmsis_nn_status arm_convolve_1x1_s8_fast(const cmsis_nn_context *ctx,
                                             const cmsis_nn_context *weight_sum_ctx,
                                             const cmsis_nn_conv_params *conv_params,
                                             const cmsis_nn_per_channel_quant_params *quant_params,
                                             const cmsis_nn_dims *input_dims,
                                             const int8_t *input_data,
                                             const cmsis_nn_dims *filter_dims,
                                             const int8_t *filter_data,
                                             const cmsis_nn_dims *bias_dims,
                                             const int32_t *bias_data,
                                             const cmsis_nn_dims *output_dims,
                                             int8_t *output_data);

/**
 * @brief Get the required buffer size for arm_convolve_1x1_s4_fast
 *
 * @param[in]       input_dims            Input (activation) dimensions
 * @return          The function returns the required buffer size in bytes, or -1 if input_dims->c is negative. No
 *                  build needs this scratch buffer, so every valid shape returns 0.
 *
 */
int32_t arm_convolve_1x1_s4_fast_get_buffer_size(const cmsis_nn_dims *input_dims);

/**
 * @brief Get the required buffer size for arm_convolve_1x1_s8_fast
 *
 * @param[in]       input_dims            Input (activation) dimensions
 * @return          The function returns the required buffer size in bytes, or -1 if input_dims->c is negative. On
 *                  builds that need this scratch buffer it also returns -1 if the required size would not fit in an
 *                  int32_t; other builds need no buffer and return 0.
 *
 */
int32_t arm_convolve_1x1_s8_fast_get_buffer_size(const cmsis_nn_dims *input_dims);

/**
 * @brief s8 version for 1x1 convolution with support for non-unity stride values
 *
 * @param[in, out] ctx           Function context that contains the additional buffer if required by the function.
 *                               None is required by this function.
 * @param[in]      weight_sum_ctx Per-output-channel weight sums, supplied by the caller. This function only reads
 *                                the buffer and never writes it, so it is filled once and may then be reused for
 *                                as long as filter_data, bias_data and conv_params->input_offset are unchanged -
 *                                see arm_convolve_weight_sum() for the layout and the full reuse rules.
 *                                Fill it with arm_convolve_weight_sum(), passing conv_params->input_offset as
 *                                lhs_offset and the same bias_data given here. That helper returns
 *                                ARM_CMSIS_NN_NO_IMPL_ERROR on non-MVE builds, which is not a failure.
 *                                This function reads the buffer contents only on builds with the MVE extension
 *                                (ARM_MATH_MVEI), where a NULL buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR. On
 *                                other builds the buffer contents are unread and a NULL buf is accepted, but the
 *                                context struct itself is still dereferenced, so weight_sum_ctx must be non-NULL
 *                                on every build. An allocated-but-unfilled buffer cannot be diagnosed the same
 *                                way: on MVE it yields wrong output while still returning ARM_CMSIS_NN_SUCCESS,
 *                                since an all-zero weight-sum vector is a legal result.
 *                                None of this is a guarantee about future versions.
 *                                Sized by arm_convolve_s8_get_weights_sum_size():
 *                                output_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise, and -1
 *                                for an output_dims->c that is negative or too large to size.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params   Convolution parameters (e.g. strides, dilations, pads,...).
 *                               Range of conv_params->input_offset  : [-127, 128]
 *                               Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-channel quantization info.
 *                               It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Filter tensor dimensions. Format: [C_OUT, 1, 1, C_IN]
 * @param[in]      filter_data   Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data     Optional bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data   Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail, among them a padding other
 *                  than 0, a stride below 1, a negative output W or H, a C_IN below 1, or an output W or H whose
 *                  last pixel, (W - 1) * stride, lies at or past the input's W or H, or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - The following constrains on the arguments apply
 *      -# conv_params->padding.w = conv_params->padding.h = 0
 *
 */
arm_cmsis_nn_status arm_convolve_1x1_s8(const cmsis_nn_context *ctx,
                                        const cmsis_nn_context *weight_sum_ctx,
                                        const cmsis_nn_conv_params *conv_params,
                                        const cmsis_nn_per_channel_quant_params *quant_params,
                                        const cmsis_nn_dims *input_dims,
                                        const int8_t *input_data,
                                        const cmsis_nn_dims *filter_dims,
                                        const int8_t *filter_data,
                                        const cmsis_nn_dims *bias_dims,
                                        const int32_t *bias_data,
                                        const cmsis_nn_dims *output_dims,
                                        int8_t *output_data);

/**
 * @brief 1xn convolution
 *
 * @param[in, out] ctx           Function context that contains the additional buffer if required by the function.
 *                               arm_convolve_1_x_n_s8_get_buffer_size will return the buffer_size if required.
 *                               buf must not be NULL. On builds with the MVE extension (ARM_MATH_MVEI) a non-zero
 *                               ctx->size smaller than the staging the layer needs is rejected with
 *                               ARM_CMSIS_NN_ARG_ERROR.
 *                               The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      weight_sum_ctx Per-output-channel weight sums, supplied by the caller. This function only reads
 *                                the buffer and never writes it, so it is filled once and may then be reused for
 *                                as long as filter_data, bias_data and conv_params->input_offset are unchanged -
 *                                see arm_convolve_weight_sum() for the layout and the full reuse rules.
 *                                Fill it with arm_convolve_weight_sum(), passing conv_params->input_offset as
 *                                lhs_offset and the same bias_data given here. That helper returns
 *                                ARM_CMSIS_NN_NO_IMPL_ERROR on non-MVE builds, which is not a failure.
 *                                Pass a valid context on every build. The contents are read only on builds with
 *                                the MVE extension (ARM_MATH_MVEI), where a NULL buf is diagnosed with
 *                                ARM_CMSIS_NN_ARG_ERROR; on other builds the parameter is unread and NULL is
 *                                accepted. An allocated-but-unfilled buffer cannot be diagnosed the same way: on
 *                                MVE it yields wrong output while still returning ARM_CMSIS_NN_SUCCESS, since an
 *                                all-zero weight-sum vector is a legal result. None of this is a guarantee about
 *                                future versions.
 *                                Sized by arm_convolve_s8_get_weights_sum_size():
 *                                output_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise, and -1
 *                                for an output_dims->c that is negative or too large to size.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params   Convolution parameters (e.g. strides, dilations, pads,...).
 *                               Range of conv_params->input_offset  : [-127, 128]
 *                               Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-channel quantization info.
 *                               It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Filter tensor dimensions. Format: [C_OUT, 1, WK, C_IN] where WK is the horizontal
 *                               spatial filter dimension
 * @param[in]      filter_data   Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data     Optional bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data   Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - The following constraints on the arguments apply
 *      -# input_dims->h, filter_dims->h and output_dims->h equal 1, and conv_params->padding.h is 0
 *      -# conv_params->dilation.w is 1 and conv_params->stride.w is positive
 *      -# conv_params->stride.w * input_dims->c is a multiple of 4
 *      -# conv_params->padding.w, input_dims->w and output_dims->w are not negative, and filter_dims->w is at least 1
 *   - Any horizontal padding and output width are handled, including an odd total padding, a filter wider than the
 *     input and a VALID layer whose stride leaves trailing input unused. On MVE builds the output columns whose
 *     window starts before or ends past the input read a padded copy of the input columns they span, staged in ctx;
 *     the other columns read the input in place.
 *
 */
arm_cmsis_nn_status arm_convolve_1_x_n_s8(const cmsis_nn_context *ctx,
                                          const cmsis_nn_context *weight_sum_ctx,
                                          const cmsis_nn_conv_params *conv_params,
                                          const cmsis_nn_per_channel_quant_params *quant_params,
                                          const cmsis_nn_dims *input_dims,
                                          const int8_t *input_data,
                                          const cmsis_nn_dims *filter_dims,
                                          const int8_t *filter_data,
                                          const cmsis_nn_dims *bias_dims,
                                          const int32_t *bias_data,
                                          const cmsis_nn_dims *output_dims,
                                          int8_t *output_data);

/**
 * @brief Pre-computes per-output-channel weight sums for a standard convolution
 *
 * @param[out]    vector_sum_buf  Pointer to the buffer that will hold the weight sums.
 * @param[in]     rhs             Pointer to the filter weights. Data type: int8
 * @param[in]     input_dims      Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]     filter_dims     Filter tensor dimensions. Format: [C_OUT, KH, KW, C_IN]
 * @param[in]     output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[in]     lhs_offset      Input-offset added to every input element before MAC. Range: [-127, 128]
 * @param[in]     bias_data       Optional bias pointer. Data type: int32
 *
 * @return        <code>ARM_CMSIS_NN_ARG_ERROR</code> on invalid arguments,
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> on builds without the MVE extension, where the sums are
 *                currently not consumed and the buffer is left untouched, or
 *                <code>ARM_CMSIS_NN_SUCCESS</code> on success. Portable code should not treat the
 *                <code>NO_IMPL_ERROR</code> case as a failure.
 *
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - The buffer pointed to by @p vector_sum_buf must be at least
 *     <code>output_dims->c × sizeof(int32_t)</code> bytes.
 *     arm_convolve_s8_get_weights_sum_size() returns that size on builds that use the sums, 0 elsewhere, and -1
 *     for an output_dims->c that is negative or too large to size.
 *   - Layout: one int32 per output channel, indexed 0..<code>output_dims->c - 1</code>. Entry j holds
 *     <code>lhs_offset * sum(weights of output channel j) + bias_data[j]</code>, i.e. the bias and the
 *     input-offset contribution folded together. For grouped convolution the entries run over all
 *     output channels, with the groups laid out consecutively.
 *   - This is the buffer the @p weight_sum_ctx parameter of the s8 convolution kernels carries. Those kernels
 *     currently treat it as an input they only read, so it has to be filled before the call - see the
 *     individual functions for what each one currently does on MVE and non-MVE builds.
 *   - Reuse and invalidation: the contents depend only on @p rhs, @p bias_data and @p lhs_offset. They do not
 *     depend on the activations, so a buffer stays valid across calls and across batches for as long as those
 *     three are unchanged - for a static model the sums can be computed once at load time rather than per
 *     inference. Recompute whenever the weights, the bias or the input offset change (for example on
 *     requantization or a weight reload). The buffer is sized by one layer's <code>output_dims->c</code> and is
 *     specific to that layer's weights, so it cannot be shared between layers; give each layer its own.
 *   - Returns <code>ARM_CMSIS_NN_ARG_ERROR</code>, writing nothing, when @p vector_sum_buf is NULL, when KH, KW or
 *     C_IN is negative, when <code>KH * KW</code> or the patch <code>KH * KW * C_IN</code> exceeds INT32_MAX, when
 *     arm_convolve_s8_get_weights_sum_size() returns -1 for @p output_dims, or when the filter holds more than
 *     <code>INT32_MAX - 15</code> weights (<code>output_dims->c * KH * KW * C_IN</code>).
 *   - Returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> on builds without the MVE extension, where the sums are
 *     currently not consumed.
 */
arm_cmsis_nn_status arm_convolve_weight_sum(int32_t *vector_sum_buf,
                                            const int8_t *rhs,
                                            const cmsis_nn_dims *input_dims,
                                            const cmsis_nn_dims *filter_dims,
                                            const cmsis_nn_dims *output_dims,
                                            const int32_t lhs_offset,
                                            const int32_t *bias_data);

/**
 * @brief Pre-computes per-channel weight sums for a depthwise convolution
 *
 * @param[out]    vector_sum_buf  Buffer to hold the computed weight sums.
 * @param[in,out] scratch_buf     Currently unused: the implementation does not read or write it on any build, so
 *                                NULL is accepted. Retained for signature compatibility; if a real buffer is
 *                                passed, the caller is expected to clear it for security reasons.
 * @param[in]     rhs             Depthwise convolution weights. Data type: int8
 * @param[in]     dw_conv_params  Depthwise-convolution parameters (stride, dilation, pad, etc.)
 * @param[in]     input_dims      Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]     filter_dims     Filter tensor dimensions. Format: [1, KH, KW, C_OUT]
 * @param[in]     output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[in]     lhs_offset      Input-offset applied before MAC. Range: [-127, 128]
 * @param[in]     bias_data       Optional bias pointer. Data type: int32
 *
 * @return        <code>ARM_CMSIS_NN_ARG_ERROR</code> on invalid arguments,
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> on builds without the MVE extension, where the sums are
 *                currently not consumed and the buffer is left untouched, or
 *                <code>ARM_CMSIS_NN_SUCCESS</code> on success. Portable code should not treat the
 *                <code>NO_IMPL_ERROR</code> case as a failure.
 *
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - Layout: one int32 per channel, sized by arm_convolve_s8_get_weights_sum_size(). Entry j holds
 *     <code>bias_data[j] + lhs_offset * sum(kernel values of channel j)</code>.
 *   - Reuse and invalidation follow the same rules as arm_convolve_weight_sum(): the contents depend only on
 *     @p rhs, @p bias_data and @p lhs_offset, so they may be computed once and reused until one of those changes,
 *     and they are specific to a single layer.
 *   - Returns <code>ARM_CMSIS_NN_ARG_ERROR</code>, writing nothing, when @p vector_sum_buf is NULL, when KH or KW is
 *     negative, when <code>KH * KW</code> exceeds INT32_MAX, or when arm_convolve_s8_get_weights_sum_size() returns
 *     -1 for @p output_dims.
 *   - Returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> on builds without the MVE extension, where the sums are
 *     currently not consumed.
 *   - Not interchangeable with arm_convolve_weight_sum(): this function walks the channel-interleaved depthwise
 *     layout <code>[1, KH, KW, C_OUT]</code> with a stride of C_OUT, whereas arm_convolve_weight_sum() sums
 *     contiguous runs of <code>KH * KW * C_IN</code> weights. The two agree only by coincidence. Several in-tree
 *     tests do fill a depthwise weight_sum_ctx with arm_convolve_weight_sum() and are still correct, for one of
 *     three unrelated reasons: arm_depthwise_conv_wrapper_s8() does not consume the buffer on that route at all
 *     (ch_mult != 1, batches != 1, or a dilation the optimized route does not take - see that function); the
 *     wrapper converts the layer to a regular convolution, so conv-style sums are what is wanted; or C_OUT is 1,
 *     which collapses the stride-C_OUT walk to a contiguous one and makes the two helpers compute identical values.
 *     None of those generalise, so do not read them as licence to substitute one helper for the other. Use this
 *     function wherever the sums are actually read.
 */
arm_cmsis_nn_status arm_depthwise_convolve_weight_sum(int32_t *vector_sum_buf,
                                                      int8_t *scratch_buf,
                                                      const int8_t *rhs,
                                                      const cmsis_nn_dw_conv_params *dw_conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const cmsis_nn_dims *output_dims,
                                                      const int32_t lhs_offset,
                                                      const int32_t *bias_data);

/**
 * @brief Optimised convolution for 1x1 output images (shape of BX1x1xC_OUT) for 8x8 computations
 *
 * @param[in,out] ctx             Function context that supplies a scratch buffer for activation rearrangement.
 *                                A NULL buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR. The buffer must hold one
 *                                4-byte-aligned GEMM row, that is
 *                                round_up_4(filter_dims->h * filter_dims->w * filter_dims->c) bytes, as returned
 *                                by arm_convolve_1x1_out_s8_get_buffer_size(). Setting ctx->size lets this
 *                                function reject an undersized buffer with ARM_CMSIS_NN_ARG_ERROR; leaving it at
 *                                zero opts out of that check, which is what TFLite Micro and derivatives do today.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 *
 * @param[in]     weight_sum_ctx  Per-output-channel weight sums, supplied by the caller. This function only reads
 *                                the buffer and never writes it, so it is filled once and may then be reused for
 *                                as long as filter_data, bias_data and conv_params->input_offset are unchanged -
 *                                see arm_convolve_weight_sum() for the layout and the full reuse rules.
 *                                Fill it with arm_convolve_weight_sum(), passing conv_params->input_offset as
 *                                lhs_offset and the same bias_data given here. That helper returns
 *                                ARM_CMSIS_NN_NO_IMPL_ERROR on non-MVE builds, which is not a failure.
 *                                Pass a valid context on every build. The contents are read only on builds with
 *                                the MVE extension (ARM_MATH_MVEI), where a NULL buf is diagnosed with
 *                                ARM_CMSIS_NN_ARG_ERROR; on other builds the parameter is unread and NULL is
 *                                accepted. An allocated-but-unfilled buffer cannot be diagnosed the same way: on
 *                                MVE it yields wrong output while still returning ARM_CMSIS_NN_SUCCESS, since an
 *                                all-zero weight-sum vector is a legal result. None of this is a guarantee about
 *                                future versions.
 *                                Sized by arm_convolve_s8_get_weights_sum_size():
 *                                output_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise, and -1
 *                                for an output_dims->c that is negative or too large to size.
 *                                The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]     conv_params     Convolution parameters (stride, dilation, pad, offsets).
 *                                Range of conv_params->input_offset  : [-127, 128]
 *                                Range of conv_params->output_offset : [-128, 127]
 * @param[in]     quant_params    Per-channel quantisation multipliers and shifts.
 * @param[in]     input_dims      Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]     input_data      Pointer to input data. Data type: int8
 * @param[in]     filter_dims     Filter tensor dimensions. Format: [C_OUT, KH, KW, C_IN]
 * @param[in]     filter_data     Pointer to filter data. Data type: int8
 * @param[in]     bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]     bias_data       Optional bias pointer. Data type: int32
 * @param[in]     output_dims     Output tensor dimensions. Format: [N, 1, 1, C_OUT]
 * @param[out]    output_data     Pointer to output data. Data type: int8
 *
 * @return        <code>ARM_CMSIS_NN_ARG_ERROR</code> on an argument error that arm_convolve_s8() reports, a grouped
 *                layer, an output other than 1x1, an undersized ctx->size or a NULL weight_sum_ctx->buf, or
 *                <code>ARM_CMSIS_NN_SUCCESS</code> on success.
 *
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - Optimised for Bx1×1xC output CNN layers.
 *   - Constraints:
 *      -# @p output_dims->h and @p output_dims->w must equal 1
 *      -# @p output_dims->c is expected to be a multiple of 4 for best performance
 *      -# The argument check of arm_convolve_s8() and one group: @p input_dims->c must equal @p filter_dims->c,
 *         else <code>ARM_CMSIS_NN_ARG_ERROR</code>; arm_convolve_s8() takes grouped layers
 */
arm_cmsis_nn_status arm_convolve_1x1_out_s8(const cmsis_nn_context *ctx,
                                            const cmsis_nn_context *weight_sum_ctx,
                                            const cmsis_nn_conv_params *conv_params,
                                            const cmsis_nn_per_channel_quant_params *quant_params,
                                            const cmsis_nn_dims *input_dims,
                                            const int8_t *input_data,
                                            const cmsis_nn_dims *filter_dims,
                                            const int8_t *filter_data,
                                            const cmsis_nn_dims *bias_dims,
                                            const int32_t *bias_data,
                                            const cmsis_nn_dims *output_dims,
                                            int8_t *output_data);

/**
 * @brief Get the required scratch buffer size for arm_convolve_1x1_out_s8().
 *
 * @param[in]   filter_dims   Filter tensor dimensions. Format: [C_OUT, KH, KW, C_IN]
 *
 * @return      For valid (non-negative, in-range) filter dimensions, the buffer size in bytes:
 *              round_up_4(KH * KW * C_IN) on builds with the MVE extension (ARM_MATH_MVEI), 0 otherwise, since
 *              arm_convolve_1x1_out_s8() only exists on MVE builds. Returns -1 if any of filter_dims->w,
 *              filter_dims->h or filter_dims->c is negative or out of int32_t range, or if the rounded-up
 *              product exceeds INT32_MAX. The validation runs on every build target, not just the MVE leg, so
 *              the contract does not vary by target.
 *
 * @note        Callers reaching the kernel through arm_convolve_wrapper_s8() must size the buffer with
 *              arm_convolve_wrapper_s8_get_buffer_size() instead, which covers every kernel the wrapper may
 *              dispatch to. This function is for callers that invoke arm_convolve_1x1_out_s8() directly.
 */
int32_t arm_convolve_1x1_out_s8_get_buffer_size(const cmsis_nn_dims *filter_dims);

/**
 * @brief 1xn convolution for s4 weights
 *
 * @param[in, out] ctx           Function context that contains the additional buffer if required by the function.
 *                               arm_convolve_1_x_n_s4_get_buffer_size will return the buffer_size if required
 *                               The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      conv_params   Convolution parameters (e.g. strides, dilations, pads,...).
 *                               Range of conv_params->input_offset  : [-127, 128]
 *                               Range of conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-channel quantization info.
 *                               It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Filter tensor dimensions. Format: [C_OUT, 1, WK, C_IN] where WK is the horizontal
 *                               spatial filter dimension
 * @param[in]      filter_data   Filter data pointer. Data type: int8 as packed int4
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data     Optional bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data   Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - The following constrains on the arguments apply
 *      -# stride.w * input_dims->c is a multiple of 4
 *      -# Explicit constraints(since it is for 1xN convolution)
 *      -## input_dims->h equals 1
 *      -## output_dims->h equals 1
 *      -## filter_dims->h equals 1
 *@todo  Remove constraint on output_dims->w to make the function generic.
 *
 */
arm_cmsis_nn_status arm_convolve_1_x_n_s4(const cmsis_nn_context *ctx,
                                          const cmsis_nn_conv_params *conv_params,
                                          const cmsis_nn_per_channel_quant_params *quant_params,
                                          const cmsis_nn_dims *input_dims,
                                          const int8_t *input_data,
                                          const cmsis_nn_dims *filter_dims,
                                          const int8_t *filter_data,
                                          const cmsis_nn_dims *bias_dims,
                                          const int32_t *bias_data,
                                          const cmsis_nn_dims *output_dims,
                                          int8_t *output_data);

/**
 * @brief Get the required additional buffer size for 1xn convolution
 *
 * @param[in]       conv_params           Convolution parameters (e.g. strides, dilations, pads,...).
 *                                        Range of conv_params->input_offset  : [-127, 128]
 *                                        Range of conv_params->output_offset : [-128, 127]
 * @param[in]       input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims           Filter tensor dimensions. Format: [C_OUT, 1, WK, C_IN] where WK is the
 *                                        horizontal spatial filter dimension
 * @param[in]       output_dims           Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative or
 *                  conv_params->stride.w is not positive. On builds with the MVE extension (ARM_MATH_MVEI) that is
 *                  the staging size of arm_convolve_1_x_n_s8(), at least filter W * C_IN bytes, or -1 if it would not
 *                  fit in an int32_t; other builds return arm_convolve_s8_get_buffer_size().
 *
 */
int32_t arm_convolve_1_x_n_s8_get_buffer_size(const cmsis_nn_conv_params *conv_params,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *filter_dims,
                                              const cmsis_nn_dims *output_dims);

/**
 * @brief Get the required additional buffer size for 1xn convolution
 *
 * @param[in]       conv_params           Convolution parameters (e.g. strides, dilations, pads,...).
 *                                        Range of conv_params->input_offset  : [-127, 128]
 *                                        Range of conv_params->output_offset : [-128, 127]
 * @param[in]       input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       filter_dims           Filter tensor dimensions. Format: [C_OUT, 1, WK, C_IN] where WK is the
 *                                        horizontal spatial filter dimension
 * @param[in]       output_dims           Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative or
 *                  conv_params->stride.w is not positive. It also returns -1 if the required size would not fit in an
 *                  int32_t; on a Helium build the route whose padding lines up with the stride needs no buffer and
 *                  returns 0 without computing one.
 *
 */
int32_t arm_convolve_1_x_n_s4_get_buffer_size(const cmsis_nn_conv_params *conv_params,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *filter_dims,
                                              const cmsis_nn_dims *output_dims);

/**
 * @brief Wrapper function to pick the right optimized s8 depthwise convolution function
 *
 * @param[in, out] ctx             Function context (e.g. temporary buffer). Size ctx->buf with
 *                                 arm_depthwise_conv_wrapper_s8_get_buffer_size(), which accounts for whichever route
 *                                 this wrapper selects. It returns 0 when no buffer is needed, in which case ctx->buf
 *                                 may be NULL. arm_depthwise_conv_wrapper_s8_get_buffer_size_dsp() and
 *                                 arm_depthwise_conv_wrapper_s8_get_buffer_size_mve() each size the buffer for one
 *                                 specific target and are not interchangeable. Use the variant matching the build the
 *                                 library is compiled for; when unsure, call the unsuffixed dispatching sizer, which
 *                                 always matches the wrapper's own routing.
 *                                 The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      weight_sum_ctx  Per-channel weight sums, supplied by the caller. The selected kernel only reads
 *                                 this buffer and never writes it, so it is filled once and may then be reused for
 *                                 as long as filter, bias and dw_conv_params->input_offset are unchanged - see
 *                                 arm_depthwise_convolve_weight_sum() for the layout and the full reuse rules.
 *                                 Whether the buffer is consumed at all depends on the route this wrapper takes.
 *                                 It is forwarded to arm_depthwise_conv_s8_opt(), which reads it under MVE, only
 *                                 when dw_conv_params->ch_mult == 1, input_dims->n == 1, and either both dilations
 *                                 are 1 or the layer is 1D and dilated along the width only: filter, input and
 *                                 output height 1, stride 1 in both dimensions, dw_conv_params->padding.h == 0,
 *                                 dilation.h == 1 and dilation.w >= 1. Such a dilated 1D layer therefore reads the
 *                                 sums too. On MVE (not ARM_MATH_AUTOVECTORIZE), a 3x3 layer on that route is first
 *                                 offered to arm_depthwise_conv_s8_opt_3x3_c64_s1() (64 channels, stride.h 1) or
 *                                 arm_depthwise_conv_s8_opt_3x3(), which read the same sums and fall back to
 *                                 arm_depthwise_conv_s8_opt() for any layer or ctx->size outside their gate. They
 *                                 run only when ctx->size states the buffer's size: a ctx->size of 0, which
 *                                 arm_depthwise_conv_s8_opt() accepts as unknown, keeps the layer on
 *                                 arm_depthwise_conv_s8_opt(), so a buffer sized before these entries existed is
 *                                 never overrun.
 *                                 Outside those cases the wrapper calls arm_depthwise_conv_s8(), which
 *                                 has no such parameter and ignores the context entirely - which is why several
 *                                 in-tree tests legitimately pass sums built by arm_convolve_weight_sum(), or none
 *                                 at all, on those routes (a 2D-dilated layer, for example). On MVE with
 *                                 input_dims->c == 1 and an output channel count above
 *                                 CONVERT_DW_CONV_WITH_ONE_INPUT_CH_AND_OUTPUT_CH_ABOVE_THRESHOLD (8 on armclang, 1
 *                                 otherwise), the layer is instead converted to a regular convolution, and
 *                                 conv-style sums from arm_convolve_weight_sum() are what that route wants.
 *                                 Where the sums are actually read, fill the buffer with
 *                                 arm_depthwise_convolve_weight_sum(), passing dw_conv_params->input_offset as
 *                                 lhs_offset and the same bias given here, so that entry j holds
 *                                 input_offset * sum(weights of channel j) + bias[j]. That helper returns
 *                                 ARM_CMSIS_NN_NO_IMPL_ERROR on non-MVE builds, which is not a failure.
 *                                 Pass a valid context on every build. On the arm_depthwise_conv_s8_opt() route, a
 *                                 NULL buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR on builds where the buffer is
 *                                 actually read (ARM_MATH_DSP and ARM_MATH_MVEI both defined); on other builds the
 *                                 parameter is unread and NULL is accepted. On MVE with input_dims->c == 1 and an
 *                                 output channel count above
 *                                 CONVERT_DW_CONV_WITH_ONE_INPUT_CH_AND_OUTPUT_CH_ABOVE_THRESHOLD (8 on armclang, 1
 *                                 otherwise), this wrapper instead diverts to arm_convolve_wrapper_s8(). That
 *                                 diversion exists only on MVE, and every kernel it can dispatch to diagnoses a
 *                                 NULL buf with ARM_CMSIS_NN_ARG_ERROR, so that route is covered too. None of this
 *                                 is a guarantee about future versions.
 *                                 Sized by arm_convolve_s8_get_weights_sum_size():
 *                                 output_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise, and -1
 *                                 for an output_dims->c that is negative or too large to size.
 *                                 The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 Dilation is supported in both dimensions; see weight_sum_ctx for which dilated
 *                                 layers take the arm_depthwise_conv_s8_opt() route.
 *                                 Range of dw_conv_params->input_offset : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [H, W, C_IN]
 *                                 Batch argument N is not used and assumed to be 1.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion, or
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> on the arm_depthwise_conv_s8_opt() route if ctx->buf is NULL
 *                when a scratch buffer is required, or if weight_sum_ctx->buf is NULL on builds where it is read
 *                (ARM_MATH_DSP and ARM_MATH_MVEI both defined), or if ctx->size is non-zero and below
 *                arm_depthwise_conv_s8_opt_get_buffer_size() for a layer its channel path runs, or if that sizer
 *                returns -1 (a negative dimension or a byte count it cannot represent), or on the MVE
 *                arm_convolve_wrapper_s8() diversion route if weight_sum_ctx->buf is NULL, or for any other
 *                argument error of the function it picks, among them those of arm_depthwise_conv_s8()'s generic
 *                kernel.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 *    - Picks one of the the following functions
 *        -# arm_depthwise_conv_s8()
 *        -# arm_depthwise_conv_3x3_s8() - Cortex-M CPUs with DSP extension only
 *        -# arm_depthwise_conv_s8_opt_3x3_c64_s1() - Cortex-M CPUs with MVE extension only, 3x3 layers in its gate
 *        -# arm_depthwise_conv_s8_opt_3x3() - Cortex-M CPUs with MVE extension only, 3x3 layers in its gate
 *        -# arm_depthwise_conv_s8_opt()
 *    - Check details of arm_depthwise_conv_s8_opt() for potential data that can be accessed outside of the
 * boundary.
 */
arm_cmsis_nn_status arm_depthwise_conv_wrapper_s8(const cmsis_nn_context *ctx,
                                                  const cmsis_nn_context *weight_sum_ctx,
                                                  const cmsis_nn_dw_conv_params *dw_conv_params,
                                                  const cmsis_nn_per_channel_quant_params *quant_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const int8_t *input_data,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const int8_t *filter_data,
                                                  const cmsis_nn_dims *bias_dims,
                                                  const int32_t *bias_data,
                                                  const cmsis_nn_dims *output_dims,
                                                  int8_t *output_data);

/**
 * @brief Wrapper function to pick the right optimized s4 depthwise convolution function
 *
 * @param[in, out] ctx             Function context (e.g. temporary buffer). Size ctx->buf with
 *                                 arm_depthwise_conv_wrapper_s4_get_buffer_size(), which accounts for whichever route
 *                                 this wrapper selects. It returns 0 when no buffer is needed, in which case ctx->buf
 *                                 may be NULL. arm_depthwise_conv_wrapper_s4_get_buffer_size_dsp() and
 *                                 arm_depthwise_conv_wrapper_s4_get_buffer_size_mve() each size the buffer for one
 *                                 specific target and are not interchangeable. Use the variant matching the build the
 *                                 library is compiled for; when unsure, call the unsuffixed dispatching sizer, which
 *                                 always matches the wrapper's own routing.
 *                                 The caller is expected to clear the buffer ,if applicable, for security reasons.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 dw_conv_params->dilation is honoured.
 *                                 Range of dw_conv_params->input_offset : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [H, W, C_IN]
 *                                 Batch argument N is not used and assumed to be 1.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8_t packed 4-bit weights, e.g four sequential
 *                                 weights [0x1, 0x2, 0x3, 0x4]  packed as [0x21, 0x43].
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 * @return     The function returns
 *                <code>ARM_CMSIS_NN_SUCCESS</code>   -  Successful completion, or
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> -  an argument error of the function it picks.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_depthwise_conv_wrapper_s4(const cmsis_nn_context *ctx,
                                                  const cmsis_nn_dw_conv_params *dw_conv_params,
                                                  const cmsis_nn_per_channel_quant_params *quant_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const int8_t *input_data,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const int8_t *filter_data,
                                                  const cmsis_nn_dims *bias_dims,
                                                  const int32_t *bias_data,
                                                  const cmsis_nn_dims *output_dims,
                                                  int8_t *output_data);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s8()
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 Range of dw_conv_params->input_offset : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [H, W, C_IN]
 *                                 Batch argument N is not used and assumed to be 1.
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [1, H, W, C_OUT]
 * @return                         Size of additional memory required for optimizations in bytes, or -1 if the
 *                                 shape is out of range - a dimension the selected route reads is negative, or
 *                                 the required size would not fit in an int32_t. A route that needs no scratch
 *                                 buffer returns 0 for an in-range shape, but any route, including one that
 *                                 needs no buffer, may return -1 when a dimension it inspects is negative, so
 *                                 always test for -1 before using the value. A shape that does not select an
 *                                 optimized depthwise route returns 0 without range-checking the dimensions,
 *                                 so a 0 return is not a statement that the shape is valid.
 *
 * @details    Where a byte count is computed, an out-of-range shape is reported as -1 rather than a wrapped
 *             size, and the sentinel is propagated before any ARM_NN_MAX() or sum over sub-sizer results, so it can
 *             never collapse into a plausible positive size. Which routes compute a byte count is
 *             build-dependent - a shape that does not select an optimized depthwise route, and the 3x3 route on
 *             builds without the MVE extension, need no buffer and short-circuit to 0 for any dimensions - so a
 *             caller that needs its dimensions validated must validate them rather than infer validity from a
 *             non-negative return.
 *
 *             On MVE builds without ARM_MATH_AUTOVECTORIZE, and from
 *             arm_depthwise_conv_wrapper_s8_get_buffer_size_mve() on any build, a layer that
 *             arm_depthwise_conv_s8_opt_3x3() would run gets the larger of its scratch and
 *             arm_depthwise_conv_s8_opt()'s. The wrapper takes the 3x3 entry only when ctx->size is set to at
 *             least that size; with ctx->size 0 it runs arm_depthwise_conv_s8_opt() in the smaller part of the buffer.
 */
int32_t arm_depthwise_conv_wrapper_s8_get_buffer_size(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const cmsis_nn_dims *output_dims);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s8() for processors with DSP extension.
 * @copydetails arm_depthwise_conv_wrapper_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_depthwise_conv_wrapper_s8_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a shape which needs no scratch buffer returns 0 without the dimensions being
 *             range-checked.
 *
 */
int32_t arm_depthwise_conv_wrapper_s8_get_buffer_size_dsp(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const cmsis_nn_dims *output_dims);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s8() for Arm(R) Helium Architecture case.
 * @copydetails arm_depthwise_conv_wrapper_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_depthwise_conv_wrapper_s8_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a shape which needs no scratch buffer returns 0 without the dimensions being
 *             range-checked.
 *
 */
int32_t arm_depthwise_conv_wrapper_s8_get_buffer_size_mve(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const cmsis_nn_dims *output_dims);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s4()
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 Range of dw_conv_params->input_offset : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [H, W, C_IN]
 *                                 Batch argument N is not used and assumed to be 1.
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [1, H, W, C_OUT]
 * @return                         Size of additional memory required for optimizations in bytes, or -1 if the
 *                                 shape is out of range - a dimension the selected leg reads is negative, or the
 *                                 required size would not fit in an int32_t. A shape that does not select the
 *                                 optimized depthwise route needs no buffer and returns 0 without range-checking
 *                                 the dimensions, so a 0 return is not a statement that the shape is valid.
 *
 * @details    This sizer routes straight to the s8 _mve/_dsp legs, both of which apply the same dimension check
 *             as arm_depthwise_conv_s8_opt_get_buffer_size(), so a negative input_dims->c, a negative filter
 *             dimension or an overflowing byte count is reported as -1 on every build target. A shape that does
 *             not select the optimized depthwise route short-circuits to 0 without the dimensions being
 *             range-checked, so a caller that needs its dimensions validated must validate them rather than infer
 *             validity from a non-negative return.
 */
int32_t arm_depthwise_conv_wrapper_s4_get_buffer_size(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                      const cmsis_nn_dims *input_dims,
                                                      const cmsis_nn_dims *filter_dims,
                                                      const cmsis_nn_dims *output_dims);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s4() for processors with DSP extension.
 * @copydetails arm_depthwise_conv_wrapper_s4_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_depthwise_conv_wrapper_s4_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a shape which needs no scratch buffer returns 0 without the dimensions being
 *             range-checked. This variant forwards to the top-level dispatcher, so it follows the build's leg; both
 *             legs inspect input_dims->c.
 *
 */
int32_t arm_depthwise_conv_wrapper_s4_get_buffer_size_dsp(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const cmsis_nn_dims *output_dims);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s4() for Arm(R) Helium Architecture case.
 * @copydetails arm_depthwise_conv_wrapper_s4_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_depthwise_conv_wrapper_s4_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a shape which needs no scratch buffer returns 0 without the dimensions being
 *             range-checked. The Helium leg sizes its buffer from a fixed channel block rather than from
 *             input_dims->c, but it checks that dimension anyway so that this variant answers a negative channel
 *             count with the same -1 the dispatcher returns (issue #318).
 *
 */
int32_t arm_depthwise_conv_wrapper_s4_get_buffer_size_mve(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const cmsis_nn_dims *output_dims);

/**
 * @brief Basic s8 depthwise convolution function subject to the route-specific limits under @return.
 *
 * @param[in]      ctx             Function context. This kernel uses no additional buffer, so ctx->buf may be NULL and
 *                                 there is deliberately no arm_depthwise_conv_s8_get_buffer_size(). If you reached this
 *                                 kernel through arm_depthwise_conv_wrapper_s8(), size the context with
 *                                 arm_depthwise_conv_wrapper_s8_get_buffer_size() instead, because another route
 *                                 through that wrapper does require a buffer.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 Dilation is supported in both dimensions.
 *                                 Range of dw_conv_params->input_offset : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                                 Batch argument N is not used.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>, or <code>ARM_CMSIS_NN_ARG_ERROR</code> with
 *             nothing written when the generic kernel would run (a channel multiplier that is not a multiple of 4,
 *             more than one batch, or a dilation other than 1) and a dimension, ch_mult, padding, stride or
 *             dilation is outside [0, 65,535], a padding or stride is above 32,767, or (output W or H - 1) *
 *             stride - padding is above 32,767: that kernel takes those values as uint16_t and keeps the first tap
 *             index of an output as int16_t.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_depthwise_conv_s8(const cmsis_nn_context *ctx,
                                          const cmsis_nn_dw_conv_params *dw_conv_params,
                                          const cmsis_nn_per_channel_quant_params *quant_params,
                                          const cmsis_nn_dims *input_dims,
                                          const int8_t *input_data,
                                          const cmsis_nn_dims *filter_dims,
                                          const int8_t *filter_data,
                                          const cmsis_nn_dims *bias_dims,
                                          const int32_t *bias_data,
                                          const cmsis_nn_dims *output_dims,
                                          int8_t *output_data);

/**
 * @brief Basic s4 depthwise convolution function subject to the limits under @return.
 *
 * @param[in]      ctx             Function context. This kernel uses no additional buffer, so ctx->buf may be NULL and
 *                                 there is deliberately no arm_depthwise_conv_s4_get_buffer_size(). If you reached this
 *                                 kernel through arm_depthwise_conv_wrapper_s4(), size the context with
 *                                 arm_depthwise_conv_wrapper_s4_get_buffer_size() instead, because another route
 *                                 through that wrapper does require a buffer.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 dw_conv_params->dilation is honoured.
 *                                 Range of dw_conv_params->input_offset : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                                 Batch argument N is not used.
 * @param[in]      input           Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      kernel          Filter data pointer. Data type: int8_t packed 4-bit weights, e.g four sequential
 *                                 weights [0x1, 0x2, 0x3, 0x4]  packed as [0x21, 0x43].
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias            Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[in, out] output          Output data pointer. Data type: int8
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>, or <code>ARM_CMSIS_NN_ARG_ERROR</code> with
 *             nothing written when a padding or stride is outside [0, 32,767] or (output W or H - 1) * stride -
 *             padding is above 32,767: the kernel keeps the first tap index of an output as int16_t.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_depthwise_conv_s4(const cmsis_nn_context *ctx,
                                          const cmsis_nn_dw_conv_params *dw_conv_params,
                                          const cmsis_nn_per_channel_quant_params *quant_params,
                                          const cmsis_nn_dims *input_dims,
                                          const int8_t *input,
                                          const cmsis_nn_dims *filter_dims,
                                          const int8_t *kernel,
                                          const cmsis_nn_dims *bias_dims,
                                          const int32_t *bias,
                                          const cmsis_nn_dims *output_dims,
                                          int8_t *output);

/**
 * @brief Basic s16 depthwise convolution function for any layer whose dimensions fit the limits under @return.
 *
 * @param[in]      ctx             Function context. This kernel uses no additional buffer, so ctx->buf may be NULL and
 *                                 there is deliberately no arm_depthwise_conv_s16_get_buffer_size(). If you reached
 *                                 this kernel through arm_depthwise_conv_wrapper_s16(), size the context with
 *                                 arm_depthwise_conv_wrapper_s16_get_buffer_size() instead, because another route
 *                                 through that wrapper does require a buffer.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 conv_params->input_offset  : Not used
 *                                 conv_params->output_offset : Not used
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                                 N, W, H and C are each at most 65,535 where the generic kernel runs.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int64
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int16
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>, or <code>ARM_CMSIS_NN_ARG_ERROR</code> with
 *             nothing written when a dimension, ch_mult, padding, stride or dilation is outside [0, INT32_MAX / 4],
 *             a stride or dilation is 0, an input or output plane H * W or the input, filter or output (C * ch_mult
 *             channels) holds more than INT32_MAX elements, a KW or KH times the dilation or an output W or H times
 *             the stride or C * ch_mult is above INT32_MAX / 2, or KW * KH, KW * C * ch_mult, stride W * C,
 *             max(KW, 1) * dilation W * C or max(KH, 1) * dilation H * W * max(C, 1) is above INT32_MAX. Where the
 *             generic kernel runs (builds without the MVE kernel, empty input/filter width or height, and
 *             filters of 512 or more taps), it is also an
 *             argument error when a dimension, ch_mult, padding, stride or dilation is above 65,535, since that
 *             kernel takes them as uint16_t, or a padding or stride is above 32,767 or (output W or H - 1) * stride
 *             - padding is above 32,767, since it keeps the first tap index of an output as int16_t.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_depthwise_conv_s16(const cmsis_nn_context *ctx,
                                           const cmsis_nn_dw_conv_params *dw_conv_params,
                                           const cmsis_nn_per_channel_quant_params *quant_params,
                                           const cmsis_nn_dims *input_dims,
                                           const int16_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const int8_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const int64_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           int16_t *output_data);

/**
 * @brief Wrapper function to pick the right optimized s16 depthwise convolution function
 *
 * @param[in, out] ctx             Function context (e.g. temporary buffer). Size ctx->buf with
 *                                 arm_depthwise_conv_wrapper_s16_get_buffer_size(), which accounts for whichever route
 *                                 this wrapper selects. It returns 0 when no buffer is needed, in which case ctx->buf
 *                                 may be NULL. arm_depthwise_conv_wrapper_s16_get_buffer_size_dsp() and
 *                                 arm_depthwise_conv_wrapper_s16_get_buffer_size_mve() each size the buffer for one
 *                                 specific target and are not interchangeable. Use the variant matching the build the
 *                                 library is compiled for; when unsure, call the unsuffixed dispatching sizer, which
 *                                 always matches the wrapper's own routing.
 *                                 The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 Dilation is supported in both dimensions. When ch_mult == 1 and
 *                                 filter_dims->w * filter_dims->h < 512, arm_depthwise_conv_fast_s16() is used for an
 *                                 undilated layer and for a 1D layer dilated along the width only: filter, input and
 *                                 output height 1, stride 1 in both dimensions, dw_conv_params->padding.h == 0,
 *                                 dilation.h == 1 and dilation.w >= 1. Other layers use arm_depthwise_conv_s16().
 *                                 Range of dw_conv_params->input_offset : Not used
 *                                 Range of dw_conv_params->output_offset : Not used
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                                 N, W, H and C are each at most 65,535 where the generic kernel of
 *                                 arm_depthwise_conv_s16() runs.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int64
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int16
 * @return     The function returns
 *                <code>ARM_CMSIS_NN_SUCCESS</code>   -  Successful completion, or
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> -  an argument error of the function it picks.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 *    - Picks one of the the following functions
 *        -# arm_depthwise_conv_s16()
 *        -# arm_depthwise_conv_fast_s16()  - Cortex-M CPUs with DSP extension only
 */
arm_cmsis_nn_status arm_depthwise_conv_wrapper_s16(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_dw_conv_params *dw_conv_params,
                                                   const cmsis_nn_per_channel_quant_params *quant_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const int16_t *input_data,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const int8_t *filter_data,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const int64_t *bias_data,
                                                   const cmsis_nn_dims *output_dims,
                                                   int16_t *output_data);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s16()
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 Range of dw_conv_params->input_offset : Not used
 *                                 Range of dw_conv_params->input_offset : Not used
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [H, W, C_IN]
 *                                 Batch argument N is not used and assumed to be 1.
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [1, H, W, C_OUT]
 * @return                         Size of additional memory required for optimizations in bytes, or -1 if the
 *                                 shape is out of range - a dimension the selected route reads is negative, or
 *                                 the required size would not fit in an int32_t. Only the fast depthwise route
 *                                 produces the -1, and it rejects a negative dimension on every build
 *                                 target, including the plain-C build where it needs no buffer - a route
 *                                 that needs no buffer may return -1,
 *                                 so always test for -1 before using the value. A shape that does not select
 *                                 the fast depthwise route returns 0 without range-checking the dimensions, so
 *                                 a 0 return is not a statement that the shape is valid.
 *
 * @details    Where a byte count is computed, an out-of-range shape is reported as -1 rather than a wrapped
 *             size, and the sentinel is propagated before any ARM_NN_MAX() or sum over sub-sizer results, so it can
 *             never collapse into a plausible positive size. A caller that needs its dimensions validated must
 *             validate them rather than infer validity from a non-negative return.
 */
int32_t arm_depthwise_conv_wrapper_s16_get_buffer_size(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const cmsis_nn_dims *output_dims);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s16() for processors with DSP extension.
 * @copydetails arm_depthwise_conv_wrapper_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_depthwise_conv_wrapper_s16_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a shape which needs no scratch buffer returns 0 without the dimensions being
 *             range-checked.
 *
 */
int32_t arm_depthwise_conv_wrapper_s16_get_buffer_size_dsp(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const cmsis_nn_dims *output_dims);

/**
 * @brief Get size of additional buffer required by arm_depthwise_conv_wrapper_s16() for Arm(R) Helium Architecture
 * case.
 * @copydetails arm_depthwise_conv_wrapper_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_depthwise_conv_wrapper_s16_get_buffer_size().
 * @note       An out-of-range shape is reported as -1, matching the top-level dispatcher, including the same
 *             caveat that a shape which needs no scratch buffer returns 0 without the dimensions being
 *             range-checked.
 *
 */
int32_t arm_depthwise_conv_wrapper_s16_get_buffer_size_mve(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                           const cmsis_nn_dims *input_dims,
                                                           const cmsis_nn_dims *filter_dims,
                                                           const cmsis_nn_dims *output_dims);

/**
 * @brief Optimized s16 depthwise convolution function with constraint that in_channel equals out_channel.
 *
 * @param[in, out] ctx             Function context that contains the additional buffer if required by the function.
 *                                 arm_depthwise_conv_fast_s16_get_buffer_size() will return the buffer_size if
 *                                 required.
 *                                 The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 dw_conv_params->dilation.w is honoured; dw_conv_params->dilation.h must be 1.
 *                                 dw_conv_params->input_offset  : Not used
 *                                 dw_conv_params->output_offset : Not used
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                                 N, W, H and C are each at most 65,535 on builds without DSP, and C on DSP
 *                                 builds without the MVE kernel.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int64
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int16
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - ctx-buff == NULL and
 *                                                      arm_depthwise_conv_fast_s16_get_buffer_size() != 0 or
 *                                                      input channel != output channel or
 *                                                      dw_conv_params->ch_mult != 1 or
 *                                                      filter_dims->w * filter_dims->h >= MAX_COL_COUNT (512) or
 *                                                      dw_conv_params->dilation.h != 1 or
 *                                                      dw_conv_params->dilation.w < 1 or the bounds of
 *                                                      arm_depthwise_conv_s16() other than those of its generic
 *                                                      kernel or, on the DSP path (DSP builds without the MVE
 *                                                      kernel), more than 65,535 channels, a padding or stride
 *                                                      above 32,767 or (output W or H - 1) * stride - padding
 *                                                      above 32,767; builds without DSP, and MVE calls with
 *                                                      empty input/filter width or height, run
 *                                                      arm_depthwise_conv_s16() and return its errors
 *
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 *    - The following constraints on the arguments apply
 *        -# ch_mult == 1: the number of input channels equals the number of output channels
 *        -# filter_dims->w * filter_dims->h < MAX_COL_COUNT (512)
 *        -# dw_conv_params->dilation.h == 1 and dw_conv_params->dilation.w >= 1
 *    - Recommended when number of channels is 4 or greater.
 *
 */
arm_cmsis_nn_status arm_depthwise_conv_fast_s16(const cmsis_nn_context *ctx,
                                                const cmsis_nn_dw_conv_params *dw_conv_params,
                                                const cmsis_nn_per_channel_quant_params *quant_params,
                                                const cmsis_nn_dims *input_dims,
                                                const int16_t *input_data,
                                                const cmsis_nn_dims *filter_dims,
                                                const int8_t *filter_data,
                                                const cmsis_nn_dims *bias_dims,
                                                const int64_t *bias_data,
                                                const cmsis_nn_dims *output_dims,
                                                int16_t *output_data);

/**
 * @brief Get the required buffer size for optimized s16 depthwise convolution
 * function with constraint that in_channel equals out_channel.
 * @param[in]       input_dims   Input (activation) tensor dimensions. Format: [1, H, W, C_IN]
 *                               Batch argument N is not used.
 * @param[in]       filter_dims  Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative
 *                  or the required size would not fit in an int32_t
 *
 * @details    The dimensions are checked here, so a negative dimension returns -1 on every build target. The byte
 *             count is range-checked inside the selected leg instead, because the Helium and DSP legs use
 *             different formulas and the plain-C build needs no buffer at all.
 */
int32_t arm_depthwise_conv_fast_s16_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

/**
 * @brief Optimized s8 depthwise convolution function for 3x3 kernel size with some constraints on
 *        the input arguments(documented below).
 * @param[in]      ctx             Function context. This kernel uses no additional buffer, so ctx->buf may be NULL.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 dw_conv_params->dilation is not used.
 *                                 Range of dw_conv_params->input_offset : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                                 Batch argument N is not used.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - Unsupported dimension of tensors
 *                                                    - Unsupported pad size along the x axis
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *   - Supported framework : TensorFlow Lite Micro
 *   - The following constrains on the arguments apply
 *      -# Number of input channel equals number of output channels
 *      -# Filter height and width equals 3
 *      -# Padding along x is either 0 or 1.
 *
 */
arm_cmsis_nn_status arm_depthwise_conv_3x3_s8(const cmsis_nn_context *ctx,
                                              const cmsis_nn_dw_conv_params *dw_conv_params,
                                              const cmsis_nn_per_channel_quant_params *quant_params,
                                              const cmsis_nn_dims *input_dims,
                                              const int8_t *input_data,
                                              const cmsis_nn_dims *filter_dims,
                                              const int8_t *filter_data,
                                              const cmsis_nn_dims *bias_dims,
                                              const int32_t *bias_data,
                                              const cmsis_nn_dims *output_dims,
                                              int8_t *output_data);

/**
 * @brief Optimized s8 depthwise convolution function with constraint that in_channel equals out_channel.
 *
 * @param[in, out] ctx             Function context that contains the additional buffer if required by the function.
 *                                 arm_depthwise_conv_s8_opt_get_buffer_size() will return the buffer_size if required.
 *                                 The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      weight_sum_ctx  Per-channel weight sums, supplied by the caller and only read by this
 *                                 function. See the note below for how to size, fill and reuse the buffer and for
 *                                 when a NULL buf is diagnosed.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 dw_conv_params->dilation.w is honoured; dw_conv_params->dilation.h must be 1.
 *                                 Range of dw_conv_params->input_offset  : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                                 Batch argument N is not used.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 *
 * @note       The second argument, weight_sum_ctx, has no counterpart on arm_depthwise_conv_s8(), so it is
 *             described here rather than by reference. It carries per-channel weight sums that the caller
 *             supplies: this function only reads the buffer and never writes it, so it is filled once and may
 *             then be reused for as long as the weights, the bias and dw_conv_params->input_offset are
 *             unchanged - see arm_depthwise_convolve_weight_sum() for the layout and the full reuse rules.
 *             Fill it with arm_depthwise_convolve_weight_sum(), which walks the channel-interleaved depthwise
 *             weight layout; arm_convolve_weight_sum() sums a different set of weights and is not a substitute
 *             here. That helper returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> on non-MVE builds, which is not
 *             a failure. Size the buffer with arm_convolve_s8_get_weights_sum_size(): output_dims->c *
 *             sizeof(int32_t) where the sums are used, 0 otherwise, and -1 for an output_dims->c that is negative
 *             or too large to size. Clear the buffer afterwards if applicable for security reasons.
 *             Pass a valid context on every build. On builds where the buffer is actually read (ARM_MATH_DSP and
 *             ARM_MATH_MVEI both defined), a NULL buf is diagnosed and this function returns
 *             <code>ARM_CMSIS_NN_ARG_ERROR</code>, matching arm_convolve_s8(). On other builds the parameter is
 *             unread and NULL is accepted. An allocated-but-unfilled buffer cannot be diagnosed the same way: it
 *             still produces wrong output while returning <code>ARM_CMSIS_NN_SUCCESS</code>, since an all-zero
 *             weight-sum vector is a legal result. None of this is a guarantee about future versions.
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - input channel != output channel or ch_mult != 1, or
 *                                                      on builds without DSP, an argument error of
 *                                                      arm_depthwise_conv_s8(), which they run, or
 *                                                      dw_conv_params->dilation.h != 1 or
 *                                                      dw_conv_params->dilation.w < 1, or
 *                                                      ctx->buf is NULL when a scratch buffer is required, or
 *                                                      ctx->size is non-zero and below
 *                                                      arm_depthwise_conv_s8_opt_get_buffer_size() for a layer
 *                                                      the channel path runs, or
 *                                                      that sizer returns -1 (a negative dimension or a byte
 *                                                      count it cannot represent) on the channel path, or
 *                                                      weight_sum_ctx->buf is NULL on builds where it is read
 *                                                      (ARM_MATH_DSP and ARM_MATH_MVEI both defined), or, on
 *                                                      builds with DSP and without MVE, more than 65,535 channels
 *                                                      or filter taps (W * H)
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @note       ctx->size is optional: a caller that leaves it at zero opts out of the size check, as TFLM does. On
 *             the channel path, a non-zero ctx->size below arm_depthwise_conv_s8_opt_get_buffer_size() is rejected
 *             before any write. A layer the planar path takes needs only its plane, so it can succeed with less.
 * @note       MVE channel tail loads and stores are predicated, so channel-indexed arrays are not accessed beyond
 *             the number of channels.
 * @details
 *    - Supported framework: TensorFlow Lite
 *    - The following constrains on the arguments apply
 *        -# Number of input channel equals number of output channels or ch_mult equals 1
 *    - Reccomended when number of channels is 4 or greater.
 *    - On builds with ARM_MATH_DSP and ARM_MATH_MVEI, layers that arm_depthwise_conv_s8_opt_planar_supported()
 *      accepts run the planar path, with the same result as arm_depthwise_conv_s8_opt_planar(), unless ctx->size
 *      cannot hold its plane; every other layer runs the channel path of arm_depthwise_conv_s8_opt_channelwise().
 *      Callers that choose the path ahead of time can call either one directly.
 *
 */
arm_cmsis_nn_status arm_depthwise_conv_s8_opt(const cmsis_nn_context *ctx,
                                              const cmsis_nn_context *weight_sum_ctx,
                                              const cmsis_nn_dw_conv_params *dw_conv_params,
                                              const cmsis_nn_per_channel_quant_params *quant_params,
                                              const cmsis_nn_dims *input_dims,
                                              const int8_t *input_data,
                                              const cmsis_nn_dims *filter_dims,
                                              const int8_t *filter_data,
                                              const cmsis_nn_dims *bias_dims,
                                              const int32_t *bias_data,
                                              const cmsis_nn_dims *output_dims,
                                              int8_t *output_data);

/**
 * @brief Whether arm_depthwise_conv_s8_opt() runs a layer on its planar path, vectorized across the output pixels of
 *        each channel plane rather than across channels.
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return     1 when the planar path takes the layer with a scratch of arm_depthwise_conv_s8_opt_get_buffer_size_mve()
 *             bytes, 0 otherwise.
 *
 * @details
 *    - The rule is plain C and evaluates the same on every build, so a code generator can apply it ahead of time.
 *      The planar path itself exists only on builds with ARM_MATH_DSP and ARM_MATH_MVEI.
 *    - It depends only on the shapes and dw_conv_params: batch 1, C_IN equal to C_OUT, positive dimensions, stride 1,
 *      ch_mult 1, dilation.h 1, dilation.w at least 1 and at most 128 / C (integer division), at most 32 channels,
 *      the widths the path is faster for, and a plane that fits the scratch. This function is the reference for
 *      the rule; a mirror should be checked against it.
 *    - The width thresholds follow measured speed and may be retuned in a later release. A caller that calls
 *      arm_depthwise_conv_s8_opt_planar() directly must handle <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>, for
 *      example by calling arm_depthwise_conv_s8_opt_channelwise().
 *
 */
int32_t arm_depthwise_conv_s8_opt_planar_supported(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const cmsis_nn_dims *output_dims);

/**
 * @brief The planar path of arm_depthwise_conv_s8_opt() on its own: s8 depthwise convolution vectorized across the
 *        output pixels of each channel plane.
 *
 * @param[in, out] ctx             Function context with the arm_depthwise_conv_s8_opt_get_buffer_size() scratch
 * @param[in]      weight_sum_ctx  Per-channel weight sums, as for arm_depthwise_conv_s8_opt()
 * @param[in]      dw_conv_params  Depthwise convolution parameters, as for arm_depthwise_conv_s8_opt()
 * @param[in]      quant_params    Per-channel quantization info
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - as for arm_depthwise_conv_s8_opt(), except its channel-path
 *                                                      ctx->size check: a ctx->size too small for the plane
 *                                                      returns ARM_CMSIS_NN_NO_IMPL_ERROR instead
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - arm_depthwise_conv_s8_opt_planar_supported() rejects the
 *                                                          layer, ctx->size cannot hold its plane, or the build
 *                                                          lacks ARM_MATH_DSP or ARM_MATH_MVEI; nothing is written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_depthwise_conv_s8_opt() and arm_depthwise_conv_s8(). The bias is read through
 *      the weight sums; bias_dims and bias_data are unused.
 *
 */
arm_cmsis_nn_status arm_depthwise_conv_s8_opt_planar(const cmsis_nn_context *ctx,
                                                     const cmsis_nn_context *weight_sum_ctx,
                                                     const cmsis_nn_dw_conv_params *dw_conv_params,
                                                     const cmsis_nn_per_channel_quant_params *quant_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const int8_t *input_data,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const int8_t *filter_data,
                                                     const cmsis_nn_dims *bias_dims,
                                                     const int32_t *bias_data,
                                                     const cmsis_nn_dims *output_dims,
                                                     int8_t *output_data);

/**
 * @brief The channel-vectorized path of arm_depthwise_conv_s8_opt() on its own, without the planar attempt.
 *
 * @param[in, out] ctx             Function context with the arm_depthwise_conv_s8_opt_get_buffer_size() scratch
 * @param[in]      weight_sum_ctx  Per-channel weight sums, as for arm_depthwise_conv_s8_opt()
 * @param[in]      dw_conv_params  Depthwise convolution parameters, as for arm_depthwise_conv_s8_opt()
 * @param[in]      quant_params    Per-channel quantization info
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - as for arm_depthwise_conv_s8_opt()
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_depthwise_conv_s8_opt() and arm_depthwise_conv_s8() for every layer.
 *
 */
arm_cmsis_nn_status arm_depthwise_conv_s8_opt_channelwise(const cmsis_nn_context *ctx,
                                                          const cmsis_nn_context *weight_sum_ctx,
                                                          const cmsis_nn_dw_conv_params *dw_conv_params,
                                                          const cmsis_nn_per_channel_quant_params *quant_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const int8_t *input_data,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const int8_t *filter_data,
                                                          const cmsis_nn_dims *bias_dims,
                                                          const int32_t *bias_data,
                                                          const cmsis_nn_dims *output_dims,
                                                          int8_t *output_data);

/**
 * @brief Whether arm_depthwise_conv_s8_opt_3x3() takes a layer: the gate below its buffers.
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return     1 when the layer is in the gate of arm_depthwise_conv_s8_opt_3x3(), 0 otherwise.
 *
 * @details
 *    - The rule is plain C and evaluates the same on every build, so a code generator can apply it ahead of time.
 *      The entry itself runs only on builds with ARM_MATH_MVEI and without ARM_MATH_AUTOVECTORIZE, and also needs
 *      the buffers its documentation lists.
 *
 */
int32_t arm_depthwise_conv_s8_opt_3x3_supported(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                const cmsis_nn_dims *input_dims,
                                                const cmsis_nn_dims *filter_dims,
                                                const cmsis_nn_dims *output_dims);

/**
 * @brief Whether arm_depthwise_conv_s8_opt_3x3_c64_s1() takes a layer: C_IN 64, stride.h 1 and the gate of
 *        arm_depthwise_conv_s8_opt_3x3_supported().
 *
 * @param[in]      dw_conv_params  Depthwise convolution parameters
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 *
 * @return     1 when the layer is in the gate of arm_depthwise_conv_s8_opt_3x3_c64_s1(), 0 otherwise.
 *
 * @details
 *    - Plain C, the same on every build, as arm_depthwise_conv_s8_opt_3x3_supported().
 *
 */
int32_t arm_depthwise_conv_s8_opt_3x3_c64_s1_supported(const cmsis_nn_dw_conv_params *dw_conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const cmsis_nn_dims *output_dims);

/** Both s8 3x3 direct entries decline without writing output when ARM_MATH_AUTOVECTORIZE is defined. */
#define ARM_NN_DEPTHWISE_CONV_S8_OPT_3X3_AUTOVECTORIZE_DECLINES 1

/**
 * @brief s8 3x3 depthwise convolution that reads the input in place, without the im2col copy of
 *        arm_depthwise_conv_s8_opt(), for layers in its gate. It computes three output rows per weight load.
 *
 * @param[in, out] ctx             Function context with at least arm_depthwise_conv_s8_opt_3x3_get_buffer_size()
 *                                 bytes of scratch
 * @param[in]      weight_sum_ctx  Per-channel weight sums, as for arm_depthwise_conv_s8_opt()
 * @param[in]      dw_conv_params  Depthwise convolution parameters, as for arm_depthwise_conv_s8_opt()
 * @param[in]      quant_params    Per-channel quantization info
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - the layer or a buffer is outside the gate below, or the
 *                                                          build lacks ARM_MATH_MVEI or defines ARM_MATH_AUTOVECTORIZE;
 *                                                          nothing is written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_depthwise_conv_s8_opt() and arm_depthwise_conv_s8(). The bias is read through
 *      the weight sums, which arm_depthwise_convolve_weight_sum() fills as for arm_depthwise_conv_s8_opt();
 *      bias_dims and bias_data are unused.
 *    - Gate: filter 3x3, dilation 1, N 1, C_IN equal to C_OUT with 16 <= C <= 2048, stride 1 or 2 and
 *      padding 0 or 1 in each dimension, input W >= 3 and H >= 1, output H >= 3 and W x H >= 16, every dimension at
 *      most 4096 and each tensor at most INT32_MAX elements, and the centre of the last output column's window inside
 *      the input: (output W - 1) x stride.w - padding.w + 1 < input W. Input rows above or below the input count as
 *      padding, as in arm_depthwise_conv_s8(). arm_depthwise_conv_s8_opt_3x3_supported() evaluates it.
 *    - Buffers: ctx and weight_sum_ctx and their buf are non-NULL, and ctx->size is at least
 *      arm_depthwise_conv_s8_opt_3x3_get_buffer_size() (3008 + input W x C + 16 bytes). ctx->buf needs no alignment.
 *    - arm_depthwise_conv_s8_opt() does not call it, but on ARM_MATH_MVEI builds without ARM_MATH_AUTOVECTORIZE
 *      arm_depthwise_conv_wrapper_s8() routes a layer in its gate to it (or to arm_depthwise_conv_s8_opt_3x3_c64_s1()),
 *      falling back to arm_depthwise_conv_s8_opt() when it declines, and
 *      arm_depthwise_conv_wrapper_s8_get_buffer_size() sizes the scratch for it, so callers of the wrapper get it
 *      without selecting it. A caller that selects the kernel per layer
 *      ahead of time calls arm_depthwise_conv_s8_opt_3x3_c64_s1() for C 64 with stride.h 1, this function for the
 *      rest of the gate, and arm_depthwise_conv_s8_opt() for every other layer, or on
 *      <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>. All three take the same arguments and the same weight sums; a ctx
 *      that serves all three holds the larger of arm_depthwise_conv_s8_opt_3x3_get_buffer_size() and
 *      arm_depthwise_conv_s8_opt_get_buffer_size(). On ARM_MATH_MVEI builds the second is the larger for a 3x3
 *      filter when input W x C <= 1440.
 *
 */
arm_cmsis_nn_status arm_depthwise_conv_s8_opt_3x3(const cmsis_nn_context *ctx,
                                                  const cmsis_nn_context *weight_sum_ctx,
                                                  const cmsis_nn_dw_conv_params *dw_conv_params,
                                                  const cmsis_nn_per_channel_quant_params *quant_params,
                                                  const cmsis_nn_dims *input_dims,
                                                  const int8_t *input_data,
                                                  const cmsis_nn_dims *filter_dims,
                                                  const int8_t *filter_data,
                                                  const cmsis_nn_dims *bias_dims,
                                                  const int32_t *bias_data,
                                                  const cmsis_nn_dims *output_dims,
                                                  int8_t *output_data);

/**
 * @brief arm_depthwise_conv_s8_opt_3x3() specialized for 64 channels and a vertical stride of 1, with fixed channel
 *        offsets and edge columns that skip their zero taps. It is the faster entry for those layers.
 *
 * @param[in, out] ctx             Function context with at least arm_depthwise_conv_s8_opt_3x3_get_buffer_size()
 *                                 bytes of scratch
 * @param[in]      weight_sum_ctx  Per-channel weight sums, as for arm_depthwise_conv_s8_opt()
 * @param[in]      dw_conv_params  Depthwise convolution parameters, as for arm_depthwise_conv_s8_opt()
 * @param[in]      quant_params    Per-channel quantization info
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - C_IN is not 64, dw_conv_params->stride.h is not 1, the
 *                                                          layer or a buffer is outside the gate of
 *                                                          arm_depthwise_conv_s8_opt_3x3(), or the build lacks
 *                                                          ARM_MATH_MVEI or defines ARM_MATH_AUTOVECTORIZE;
 *                                                          nothing is written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_depthwise_conv_s8_opt_3x3(), arm_depthwise_conv_s8_opt() and
 *      arm_depthwise_conv_s8(). The bias is read through the weight sums; bias_dims and bias_data are unused.
 *    - The two entries share only their gate, parameter packing and the code for the output_y % 3 remainder rows,
 *      so a build with -ffunction-sections and section garbage collection keeps only the code of the entries it calls.
 *
 */
arm_cmsis_nn_status arm_depthwise_conv_s8_opt_3x3_c64_s1(const cmsis_nn_context *ctx,
                                                         const cmsis_nn_context *weight_sum_ctx,
                                                         const cmsis_nn_dw_conv_params *dw_conv_params,
                                                         const cmsis_nn_per_channel_quant_params *quant_params,
                                                         const cmsis_nn_dims *input_dims,
                                                         const int8_t *input_data,
                                                         const cmsis_nn_dims *filter_dims,
                                                         const int8_t *filter_data,
                                                         const cmsis_nn_dims *bias_dims,
                                                         const int32_t *bias_data,
                                                         const cmsis_nn_dims *output_dims,
                                                         int8_t *output_data);

/**
 * @brief Get the scratch size in bytes of arm_depthwise_conv_s8_opt_3x3() and arm_depthwise_conv_s8_opt_3x3_c64_s1().
 *
 * @param[in]       input_dims   Input (activation) tensor dimensions. Format: [N, H, W, C_IN]. Only W and C_IN
 *                               are read.
 * @return          3008 + W x C_IN + 16 bytes, or -1 if W or C_IN is negative or the size would not fit in an int32_t
 *
 * @details
 *    - The size is the minimum ctx->size both entries accept. It depends only on the input width and channel count,
 *      since the filter is always 3x3.
 *    - The function is plain C and returns the same size on every build, including builds without ARM_MATH_MVEI where
 *      the entries return <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code>, so a code generator can size the scratch ahead of
 *      time. A non-negative size is not a statement that the layer is in the gate of the entries.
 */
int32_t arm_depthwise_conv_s8_opt_3x3_get_buffer_size(const cmsis_nn_dims *input_dims);

/**
 * @brief Optimized s4 depthwise convolution function with constraint that in_channel equals out_channel.
 *
 * @param[in, out] ctx             Function context that contains the additional buffer required by the function.
 *                                 arm_depthwise_conv_s4_opt_get_buffer_size() will return the buffer_size. A NULL
 *                                 ctx->buf, or a non-zero ctx->size below that size, is diagnosed with
 *                                 <code>ARM_CMSIS_NN_ARG_ERROR</code>; a ctx->size of zero opts out of the size check.
 *                                 The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      dw_conv_params  Depthwise convolution parameters (e.g. strides, dilations, pads,...)
 *                                 dw_conv_params->dilation is not used.
 *                                 Range of dw_conv_params->input_offset  : [-127, 128]
 *                                 Range of dw_conv_params->output_offset : [-128, 127]
 * @param[in]      quant_params    Per-channel quantization info.
 *                                 It contains the multiplier and shift values to be applied to each
 *                                 output channel
 * @param[in]      input_dims      Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                                 Batch argument N is not used.
 * @param[in]      input_data      Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims     Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @param[in]      filter_data     Filter data pointer. Data type: int8_t packed 4-bit weights, e.g four sequential
 *                                 weights [0x1, 0x2, 0x3, 0x4]  packed as [0x21, 0x43].
 * @param[in]      bias_dims       Bias tensor dimensions. Format: [C_OUT]
 * @param[in]      bias_data       Bias data pointer. Data type: int32
 * @param[in]      output_dims     Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output_data     Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - input channel != output channel or
 *                                                      on builds without MVE, more than 65,535 channels or
 *                                                      filter taps (W * H) or
 *                                                      arm_depthwise_conv_s4_opt_get_buffer_size() returns -1
 *                                                      (a negative channel count, filter width or filter height,
 *                                                      or a size it cannot hold) or the ctx check above fails
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @note       MVE channel tail loads and stores are predicated, so channel-indexed arrays are not accessed beyond
 *             the number of channels.
 * @details
 *    - Supported framework: TensorFlow Lite
 *    - The following constrains on the arguments apply
 *        -# Number of input channel equals number of output channels or ch_mult equals 1
 *    - Reccomended when number of channels is 4 or greater.
 *
 */
arm_cmsis_nn_status arm_depthwise_conv_s4_opt(const cmsis_nn_context *ctx,
                                              const cmsis_nn_dw_conv_params *dw_conv_params,
                                              const cmsis_nn_per_channel_quant_params *quant_params,
                                              const cmsis_nn_dims *input_dims,
                                              const int8_t *input_data,
                                              const cmsis_nn_dims *filter_dims,
                                              const int8_t *filter_data,
                                              const cmsis_nn_dims *bias_dims,
                                              const int32_t *bias_data,
                                              const cmsis_nn_dims *output_dims,
                                              int8_t *output_data);

/**
 * @brief Get the required buffer size for optimized s8 depthwise convolution
 * function with constraint that in_channel equals out_channel.
 * @param[in]       input_dims   Input (activation) tensor dimensions. Format: [1, H, W, C_IN]
 *                               Batch argument N is not used.
 * @param[in]       filter_dims  Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @return          The function returns required buffer size in bytes, or -1 if any dimension it reads is negative
 *                  or the required size would not fit in an int32_t
 *
 * @details    The dimensions are checked here, so a negative dimension returns -1 on every build target. The byte
 *             count is range-checked inside the selected leg instead, because the Helium and DSP legs use
 *             different formulas and the plain-C build needs no buffer at all.
 */
int32_t arm_depthwise_conv_s8_opt_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

/**
 * @brief Get the required buffer size for optimized s4 depthwise convolution
 * function with constraint that in_channel equals out_channel.
 * @param[in]       input_dims   Input (activation) tensor dimensions. Format: [1, H, W, C_IN]
 *                               Batch argument N is not used.
 * @param[in]       filter_dims  Filter tensor dimensions. Format: [1, H, W, C_OUT]
 * @return          The function returns required buffer size in bytes, or -1 if input_dims->c or a filter
 *                  dimension it reads is negative, or the required size would not fit in an int32_t.
 *
 * @details    The dimensions are not checked here: the query routes straight to the s8 _mve/_dsp leg and relies
 *             on the range checks inside that leg. Both legs apply the same check as
 *             arm_depthwise_conv_s8_opt_get_buffer_size(), so the answer for an out-of-range shape is the same on
 *             every build target.
 */
int32_t arm_depthwise_conv_s4_opt_get_buffer_size(const cmsis_nn_dims *input_dims, const cmsis_nn_dims *filter_dims);

/**
 * @defgroup FC Fully-connected Layer Functions
 *
 * Collection of fully-connected and matrix multiplication functions.
 *
 * Fully-connected layer is basically a matrix-vector multiplication
 * with bias. The matrix is the weights and the input/output vectors
 * are the activation values. Supported {weight, activation} precisions
 * include {8-bit, 8-bit} and {8-bit, 16-bit}
 *
 *
 */

/**
 * @brief Basic s4 Fully Connected function.
 *
 * @param[in]      ctx           Function context. This kernel uses no additional buffer, so ctx->buf may be NULL and
 *                               there is deliberately no arm_fully_connected_s4_get_buffer_size(). Do not size this
 *                               context with arm_fully_connected_s8_get_buffer_size(): that sizes the kernel-sum buffer
 *                               of a different kernel and does not describe this argument.
 * @param[in]      fc_params     Fully Connected layer parameters.
 *                               Range of fc_params->input_offset  : [-127, 128]
 *                               fc_params->filter_offset : 0
 *                               Range of fc_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-tensor quantization info.
 *                               It contains the multiplier and shift value to be applied to the output tensor.
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                               Input dimension is taken as Nx(H * W * C_IN)
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Two dimensional filter dimensions. Format: [N, C]
 *                               N : accumulation depth and equals (H * W * C_IN) from input_dims
 *                               C : output depth and equals C_OUT in output_dims
 *                               H & W : Not used
 * @param[in]      filter_data   Filter data pointer. Data type: int8_t packed 4-bit weights, e.g four sequential
 *                               weights [0x1, 0x2, 0x3, 0x4]  packed as [0x21, 0x43].
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 *                               N, H, W : Not used
 * @param[in]      bias_data     Bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, C_OUT]
 *                               N : Batches
 *                               C_OUT : Output depth
 *                               H & W : Not used.
 * @param[out]     output_data    Output data pointer. Data type: int8
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_fully_connected_s4(const cmsis_nn_context *ctx,
                                           const cmsis_nn_fc_params *fc_params,
                                           const cmsis_nn_per_tensor_quant_params *quant_params,
                                           const cmsis_nn_dims *input_dims,
                                           const int8_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const int8_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const int32_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           int8_t *output_data);

/**
 * @brief Basic s8 Fully Connected function.
 *
 * @param[in]      ctx           Per-output-channel kernel sums, supplied by the caller - not scratch memory that
 *                               this function fills in. The library never populates ctx->buf for this function, and
 *                               on builds with the MVE extension clearing it makes the output silently wrong,
 *                               because the sums also carry the bias term.
 *                               Fill it with arm_vector_sum_s8(), passing filter_dims->n as vector_cols,
 *                               output_dims->c as vector_rows, filter_data as vector_data, fc_params->input_offset
 *                               as lhs_offset, fc_params->filter_offset as rhs_offset and the same bias_data given
 *                               here, so that entry j holds bias_data[j] plus input_offset times the sum of the
 *                               weights of output channel j, where each of those filter_dims->n weights first has
 *                               filter_offset added to it. That helper is available on every build and returns
 *                               ARM_CMSIS_NN_SUCCESS.
 *                               This function only reads the buffer and never writes it, so it is filled once and
 *                               may then be reused for as long as filter_data, bias_data, fc_params->input_offset
 *                               and fc_params->filter_offset are unchanged.
 *                               Pass a valid context on every build; ctx itself is dereferenced unconditionally.
 *                               Currently the contents are read only on builds with the MVE extension
 *                               (ARM_MATH_MVEI), where the bias_data argument is ignored because the sums already
 *                               carry it and a NULL buf is reported as ARM_CMSIS_NN_ARG_ERROR; an unfilled or
 *                               cleared buffer there yields wrong output while still returning
 *                               ARM_CMSIS_NN_SUCCESS. On other builds this function adds bias_data directly and
 *                               does not read ctx->buf. None of this is a guarantee about future versions.
 *                               Sized by arm_fully_connected_s8_get_buffer_size():
 *                               filter_dims->c * sizeof(int32_t) where the sums are used, 0 otherwise.
 *                               Do NOT clear this buffer between calls: zeroing it is indistinguishable from
 *                               leaving it unfilled, and produces the silently wrong output described above. If it
 *                               must be cleared for security reasons, clear it after the last call that uses it,
 *                               and refill it before any further call.
 * @param[in]      fc_params     Fully Connected layer parameters.
 *                               Range of fc_params->input_offset  : [-127, 128]
 *                               fc_params->filter_offset : 0
 *                               Range of fc_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-tensor quantization info.
 *                               It contains the multiplier and shift value to be applied to the output tensor.
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                               Input dimension is taken as Nx(H * W * C_IN)
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Two dimensional filter dimensions. Format: [N, C]
 *                               N : accumulation depth and equals (H * W * C_IN) from input_dims
 *                               C : output depth and equals C_OUT in output_dims
 *                               H & W : Not used
 * @param[in]      filter_data   Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 *                               N, H, W : Not used
 * @param[in]      bias_data     Bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, C_OUT]
 *                               N : Batches
 *                               C_OUT : Output depth
 *                               H & W : Not used.
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_fully_connected_s8(const cmsis_nn_context *ctx,
                                           const cmsis_nn_fc_params *fc_params,
                                           const cmsis_nn_per_tensor_quant_params *quant_params,
                                           const cmsis_nn_dims *input_dims,
                                           const int8_t *input_data,
                                           const cmsis_nn_dims *filter_dims,
                                           const int8_t *filter_data,
                                           const cmsis_nn_dims *bias_dims,
                                           const int32_t *bias_data,
                                           const cmsis_nn_dims *output_dims,
                                           int8_t *output_data);

/**
 * @brief Basic s8 Fully Connected function using per channel quantization.
 *
 * @param[in]      ctx           Per-output-channel kernel sums, supplied by the caller - not scratch memory that
 *                               this function fills in. The library never populates ctx->buf for this function, and
 *                               on builds with the MVE extension clearing it makes the output silently wrong,
 *                               because the sums also carry the bias term.
 *                               Fill it with arm_vector_sum_s8(), passing filter_dims->n as vector_cols,
 *                               output_dims->c as vector_rows, filter_data as vector_data, fc_params->input_offset
 *                               as lhs_offset, fc_params->filter_offset as rhs_offset and the same bias_data given
 *                               here, so that entry j holds bias_data[j] plus input_offset times the sum of the
 *                               weights of output channel j, where each of those filter_dims->n weights first has
 *                               filter_offset added to it. That helper is available on every build and returns
 *                               ARM_CMSIS_NN_SUCCESS.
 *                               This function only reads the buffer and never writes it, so it is filled once and
 *                               may then be reused for as long as filter_data, bias_data, fc_params->input_offset
 *                               and fc_params->filter_offset are unchanged.
 *                               Pass a valid context on every build; ctx itself is dereferenced unconditionally.
 *                               Currently the contents are read only on builds with the MVE extension
 *                               (ARM_MATH_MVEI), where the bias_data argument is ignored because the sums already
 *                               carry it and a NULL buf is reported as ARM_CMSIS_NN_ARG_ERROR; an unfilled or
 *                               cleared buffer there yields wrong output while still returning
 *                               ARM_CMSIS_NN_SUCCESS. On other builds this function adds bias_data directly and
 *                               does not read ctx->buf. None of this is a guarantee about future versions.
 *                               There is no per-channel sizer; arm_fully_connected_s8_get_buffer_size() returns
 *                               the same quantity this function needs, filter_dims->c * sizeof(int32_t) where the
 *                               sums are used and 0 otherwise.
 *                               Do NOT clear this buffer between calls: zeroing it is indistinguishable from
 *                               leaving it unfilled, and produces the silently wrong output described above. If it
 *                               must be cleared for security reasons, clear it after the last call that uses it,
 *                               and refill it before any further call.
 * @param[in]      fc_params     Fully Connected layer parameters.
 *                               Range of fc_params->input_offset  : [-127, 128]
 *                               fc_params->filter_offset : 0
 *                               Range of fc_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-channel quantization info.
 *                               It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                               Input dimension is taken as Nx(H * W * C_IN)
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Two dimensional filter dimensions. Format: [N, C]
 *                               N : accumulation depth and equals (H * W * C_IN) from input_dims
 *                               C : output depth and equals C_OUT in output_dims
 *                               H & W : Not used
 * @param[in]      filter_data   Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 *                               N, H, W : Not used
 * @param[in]      bias_data     Bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, C_OUT]
 *                               N : Batches
 *                               C_OUT : Output depth
 *                               H & W : Not used.
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_fully_connected_per_channel_s8(const cmsis_nn_context *ctx,
                                                       const cmsis_nn_fc_params *fc_params,
                                                       const cmsis_nn_per_channel_quant_params *quant_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const int8_t *input_data,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const int8_t *filter_data,
                                                       const cmsis_nn_dims *bias_dims,
                                                       const int32_t *bias_data,
                                                       const cmsis_nn_dims *output_dims,
                                                       int8_t *output_data);

/**
 * @brief Size in bytes of the packed weight stream of arm_fully_connected_per_channel_packed_s8().
 *
 * @param[in]      filter_dims   Filter dimensions. Format: [N, C]; N is the accumulation depth, C the output depth
 *
 * @return         ceil(C / 4) x (4 x KP + 48), with KP the accumulation depth rounded up to a multiple of 16; 0 for
 *                 a NULL argument, a non-positive depth, or a size above INT32_MAX
 *
 * @details
 *    - Stream layout, per block of four output channels in order:
 *      - for each 16-byte group of the accumulation depth: 16 bytes of each of the block's four filter rows (zero
 *        beyond the depth);
 *      - four kernel sums, four multipliers and four shifts, each int32 in native byte order.
 *    - A last block with fewer than four channels is padded with zero rows and zero parameters.
 */
int32_t arm_fully_connected_per_channel_packed_s8_get_packed_size(const cmsis_nn_dims *filter_dims);

/**
 * @brief Pack a per-channel s8 fully connected layer into the stream arm_fully_connected_per_channel_packed_s8()
 *        reads. This function defines the layout; a code generator that packs ahead of time must produce the same
 *        bytes.
 *
 * @param[in]      filter_dims   Filter dimensions. Format: [N, C]; N is the accumulation depth, C the output depth
 * @param[in]      filter_data   Filter data, C rows of N. Data type: int8
 * @param[in]      kernel_sum    Per output channel: the sum of the row times the input offset, plus the bias, as
 *                               arm_vector_sum_s8() gives it. Data type: int32
 * @param[in]      quant_params  Per-channel multipliers and shifts; every channel right-shift-only
 * @param[out]     packed_data   Stream of arm_fully_connected_per_channel_packed_s8_get_packed_size() bytes
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - a NULL argument, a non-positive depth, a stream above
 *                                                      INT32_MAX bytes, or a channel with a shift of 0 or more and a
 *                                                      non-zero multiplier
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 */
arm_cmsis_nn_status
arm_fully_connected_per_channel_packed_s8_pack(const cmsis_nn_dims *filter_dims,
                                               const int8_t *filter_data,
                                               const int32_t *kernel_sum,
                                               const cmsis_nn_per_channel_quant_params *quant_params,
                                               int8_t *packed_data);

/**
 * @brief Basic s8 per-channel fully connected layer on a weight stream packed ahead of time, for weights read from
 *        slow memory such as MRAM.
 *
 * @param[in]      fc_params     Fully connected parameters: output_offset and activation are used; filter_offset must
 *                               be 0; input_offset is already in the stream's kernel sums
 * @param[in]      input_dims    Input dimensions. Format: [N, H, W, C_IN]; N batches of H x W x C_IN = the
 *                               accumulation depth
 * @param[in]      input_data    Input data pointer. Data type: int8
 * @param[in]      filter_dims   Filter dimensions. Format: [N, C]; N is the accumulation depth, C the output depth
 * @param[in]      packed_data   Stream from arm_fully_connected_per_channel_packed_s8_pack(), 4-byte aligned
 * @param[in]      output_dims   Output dimensions. Format: [N, C_OUT]
 * @param[out]     output_data   Output data pointer. Data type: int8
 *
 * @return     The function returns one of the following
 *                <code>ARM_CMSIS_NN_ARG_ERROR</code> - a NULL argument, a non-positive depth or batch count, a stream
 *                                                      above INT32_MAX bytes, H x W x C_IN unlike the accumulation
 *                                                      depth, C_OUT unlike the filter's output depth, an output batch
 *                                                      count unlike the input's, or packed_data not 4-byte aligned
 *                <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> - a non-zero filter offset, or a build without
 *                                                          ARM_MATH_MVEI, with ARM_MATH_AUTOVECTORIZE or with
 *                                                          CMSIS_NN_USE_SINGLE_ROUNDING; nothing is written
 *                <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @details
 *    - The output is identical to arm_fully_connected_per_channel_s8() for the same layer.
 *    - Gate, as arm_nn_fc_packed_s8_supported computes it: filter offset 0 and every output channel
 *      right-shift-only. A caller selecting the kernel per layer ahead of time packs layers in the gate and calls
 *      arm_fully_connected_per_channel_s8() for the others. No wrapper calls this entry.
 *    - The stream is read once per batch, front to back, by one advancing pointer: each weight and parameter byte
 *      once, in address order. Lanes past the accumulation depth in its last 16-byte group are predicated off and
 *      not read. No scratch is used.
 */
arm_cmsis_nn_status arm_fully_connected_per_channel_packed_s8(const cmsis_nn_fc_params *fc_params,
                                                              const cmsis_nn_dims *input_dims,
                                                              const int8_t *input_data,
                                                              const cmsis_nn_dims *filter_dims,
                                                              const int8_t *packed_data,
                                                              const cmsis_nn_dims *output_dims,
                                                              int8_t *output_data);

/**
 * @brief s8 Fully Connected layer wrapper function
 *
 * @param[in]      ctx           Per-output-channel kernel sums, supplied by the caller - not scratch memory that
 *                               this wrapper fills in. The library never populates ctx->buf here, and on builds
 *                               with the MVE extension clearing it makes the output silently wrong, because the
 *                               sums also carry the bias term. The context is passed straight through to
 *                               arm_fully_connected_per_channel_s8() or arm_fully_connected_s8() depending on
 *                               quant_params->is_per_channel, and both read it the same way.
 *                               Fill it with arm_vector_sum_s8(), passing filter_dims->n as vector_cols,
 *                               output_dims->c as vector_rows, filter_data as vector_data, fc_params->input_offset
 *                               as lhs_offset, fc_params->filter_offset as rhs_offset and the same bias_data given
 *                               here, so that entry j holds bias_data[j] plus input_offset times the sum of the
 *                               weights of output channel j, where each of those filter_dims->n weights first has
 *                               filter_offset added to it. That helper is available on every build and returns
 *                               ARM_CMSIS_NN_SUCCESS.
 *                               Neither selected kernel writes the buffer, so it is filled once and may then be
 *                               reused for as long as filter_data, bias_data, fc_params->input_offset and
 *                               fc_params->filter_offset are unchanged.
 *                               Pass a valid context on every build; ctx itself is dereferenced unconditionally.
 *                               Currently the contents are read only on builds with the MVE extension
 *                               (ARM_MATH_MVEI), where the bias_data argument is ignored because the sums already
 *                               carry it and a NULL buf is reported as ARM_CMSIS_NN_ARG_ERROR; an unfilled or
 *                               cleared buffer there yields wrong output while still returning
 *                               ARM_CMSIS_NN_SUCCESS. On other builds the selected kernel adds bias_data directly
 *                               and does not read ctx->buf. None of this is a guarantee about future versions.
 *                               There is no wrapper sizer; arm_fully_connected_s8_get_buffer_size() returns the
 *                               quantity both routes need, filter_dims->c * sizeof(int32_t) where the sums are
 *                               used and 0 otherwise.
 *                               Do NOT clear this buffer between calls: zeroing it is indistinguishable from
 *                               leaving it unfilled, and produces the silently wrong output described above. If it
 *                               must be cleared for security reasons, clear it after the last call that uses it,
 *                               and refill it before any further call.
 * @param[in]      fc_params     Fully Connected layer parameters.
 *                               Range of fc_params->input_offset  : [-127, 128]
 *                               fc_params->filter_offset : 0
 *                               Range of fc_params->output_offset : [-128, 127]
 * @param[in]      quant_params  Per-channel or per-tensor quantization info. Check struct defintion for details.
 *                               It contains the multiplier and shift value(s) to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                               Input dimension is taken as Nx(H * W * C_IN)
 * @param[in]      input_data    Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims   Two dimensional filter dimensions. Format: [N, C]
 *                               N : accumulation depth and equals (H * W * C_IN) from input_dims
 *                               C : output depth and equals C_OUT in output_dims
 *                               H & W : Not used
 * @param[in]      filter_data   Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 *                               N, H, W : Not used
 * @param[in]      bias_data     Bias data pointer. Data type: int32
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, C_OUT]
 *                               N : Batches
 *                               C_OUT : Output depth
 *                               H & W : Not used.
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_fully_connected_wrapper_s8(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_fc_params *fc_params,
                                                   const cmsis_nn_quant_params *quant_params,
                                                   const cmsis_nn_dims *input_dims,
                                                   const int8_t *input_data,
                                                   const cmsis_nn_dims *filter_dims,
                                                   const int8_t *filter_data,
                                                   const cmsis_nn_dims *bias_dims,
                                                   const int32_t *bias_data,
                                                   const cmsis_nn_dims *output_dims,
                                                   int8_t *output_data);

/**
 * @brief Calculate the sum of each row in vector_data, multiply by lhs_offset and optionally add s32 bias_data.
 * @param[in, out]      vector_sum_buf              Buffer for vector sums
 * @param[in]           vector_cols                 Number of vector columns
 * @param[in]           vector_rows                 Number of vector rows
 * @param[in]           vector_data                 Vector of weigths data
 * @param[in]           lhs_offset                  Constant multiplied with each sum
 * @param[in]           rhs_offset                  Constant added to each vector element before sum
 * @param[in]           bias_data                   Vector of bias data, added to each sum.
 * @return              The function returns
 *                         <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 */
arm_cmsis_nn_status arm_vector_sum_s8(int32_t *vector_sum_buf,
                                      const int32_t vector_cols,
                                      const int32_t vector_rows,
                                      const int8_t *vector_data,
                                      const int32_t lhs_offset,
                                      const int32_t rhs_offset,
                                      const int32_t *bias_data);

/**
 * @brief Calculate the sum of each row in vector_data, multiply by lhs_offset and optionally add s64 bias_data.
 * @param[in, out]      vector_sum_buf              Buffer for vector sums
 * @param[in]           vector_cols                 Number of vector columns
 * @param[in]           vector_rows                 Number of vector rows
 * @param[in]           vector_data                 Vector of weigths data
 * @param[in]           lhs_offset                  Constant multiplied with each sum
 * @param[in]           bias_data                   Vector of bias data, added to each sum.
 * @return              The function returns
 *                         <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 */
arm_cmsis_nn_status arm_vector_sum_s8_s64(int64_t *vector_sum_buf,
                                          const int32_t vector_cols,
                                          const int32_t vector_rows,
                                          const int8_t *vector_data,
                                          const int32_t lhs_offset,
                                          const int64_t *bias_data);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_s8().
 *        See also arm_vector_sum_s8, which is required if buffer size is > 0.
 * @param[in]      filter_dims             dimension of filter
 * @return         The function returns    required buffer size in bytes, or -1 if filter_dims->c is negative or
 *                                         the required size would not fit in an int32_t
 *
 * @details    For a valid (non-negative, in-range) filter_dims->c, returns filter_dims->c * sizeof(int32_t) on
 *             builds with the MVE extension and 0 elsewhere. For an invalid filter_dims->c, returns -1 on every
 *             build target.
 */
int32_t arm_fully_connected_s8_get_buffer_size(const cmsis_nn_dims *filter_dims);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_s8() for processors with DSP extension.
 * @copydetails arm_fully_connected_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_fully_connected_s8_get_buffer_size().
 * @note       Also validates dims like the top-level dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_fully_connected_s8_get_buffer_size_dsp(const cmsis_nn_dims *filter_dims);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_s8() for Arm(R) Helium Architecture case.
 * @copydetails arm_fully_connected_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_fully_connected_s8_get_buffer_size().
 * @note       Also validates dims like the top-level dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_fully_connected_s8_get_buffer_size_mve(const cmsis_nn_dims *filter_dims);

/**
 * @brief Basic s16 Fully Connected function.
 *
 * @param[in]      ctx           Unused. This function currently ignores the context entirely on every build - it
 *                               neither reads nor writes ctx->buf - and arm_fully_connected_s16_get_buffer_size()
 *                               returns 0 accordingly, so { NULL, 0 } is accepted. Unlike the s8 variants, no
 *                               precomputed kernel sums are required here. None of this is a guarantee about
 *                               future versions.
 * @param[in]      fc_params     Fully Connected layer parameters.
 *                               fc_params->input_offset  : 0
 *                               fc_params->filter_offset : 0
 *                               fc_params->output_offset : 0
 * @param[in]      quant_params  Per-tensor quantization info.
 *                               It contains the multiplier and shift value to be applied to the output tensor.
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                               Input dimension is taken as Nx(H * W * C_IN)
 * @param[in]      input_data    Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims   Two dimensional filter dimensions. Format: [N, C]
 *                               N : accumulation depth and equals (H * W * C_IN) from input_dims
 *                               C : output depth and equals C_OUT in output_dims
 *                               H & W : Not used
 * @param[in]      filter_data   Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 *                               N, H, W : Not used
 * @param[in]      bias_data     Bias data pointer. Data type: int64
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, C_OUT]
 *                               N : Batches
 *                               C_OUT : Output depth
 *                               H & W : Not used.
 * @param[out]     output_data    Output data pointer. Data type: int16
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_fully_connected_s16(const cmsis_nn_context *ctx,
                                            const cmsis_nn_fc_params *fc_params,
                                            const cmsis_nn_per_tensor_quant_params *quant_params,
                                            const cmsis_nn_dims *input_dims,
                                            const int16_t *input_data,
                                            const cmsis_nn_dims *filter_dims,
                                            const int8_t *filter_data,
                                            const cmsis_nn_dims *bias_dims,
                                            const int64_t *bias_data,
                                            const cmsis_nn_dims *output_dims,
                                            int16_t *output_data);

/**
 * @brief Basic s16 Fully Connected function using per channel quantization.
 *
 * @param[in, out] ctx           Scratch buffer that this function writes before it reads, on every build. It is
 *                               filled here with one reduced int32 multiplier per output channel derived from
 *                               quant_params->multiplier, so the caller supplies the storage only and the incoming
 *                               contents are never used. Unlike the s8 variants, no precomputed kernel sums are
 *                               expected, and clearing the buffer is harmless.
 *                               Required on every build, not only under MVE: ctx or ctx->buf being NULL is
 *                               reported as ARM_CMSIS_NN_ARG_ERROR, as is a non-zero ctx->size smaller than the
 *                               requirement. A ctx->size of 0 is treated as undeclared and is not checked.
 *                               Sized by arm_fully_connected_per_channel_s16_get_buffer_size():
 *                               filter_dims->c * sizeof(int32_t), which equals the output_dims->c entries written.
 *                               The caller is expected to clear the buffer afterwards, if applicable, for security
 *                               reasons.
 * @param[in]      fc_params     Fully Connected layer parameters.
 *                               Range of fc_params->input_offset  : 0
 *                               fc_params->filter_offset : 0
 *                               Range of fc_params->output_offset : 0
 * @param[in]      quant_params  Per-channel quantization info.
 *                               It contains the multiplier and shift values to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                               Input dimension is taken as Nx(H * W * C_IN)
 * @param[in]      input_data    Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims   Two dimensional filter dimensions. Format: [N, C]
 *                               N : accumulation depth and equals (H * W * C_IN) from input_dims
 *                               C : output depth and equals C_OUT in output_dims
 *                               H & W : Not used
 * @param[in]      kernel        Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 *                               N, H, W : Not used
 * @param[in]      bias_data     Bias data pointer. Data type: int64
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, C_OUT]
 *                               N : Batches
 *                               C_OUT : Output depth
 *                               H & W : Not used.
 * @param[out]     output_data    Output data pointer. Data type: int16
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported framework: TensorFlow Lite
 */
arm_cmsis_nn_status arm_fully_connected_per_channel_s16(const cmsis_nn_context *ctx,
                                                        const cmsis_nn_fc_params *fc_params,
                                                        const cmsis_nn_per_channel_quant_params *quant_params,
                                                        const cmsis_nn_dims *input_dims,
                                                        const int16_t *input_data,
                                                        const cmsis_nn_dims *filter_dims,
                                                        const int8_t *kernel,
                                                        const cmsis_nn_dims *bias_dims,
                                                        const int64_t *bias_data,
                                                        const cmsis_nn_dims *output_dims,
                                                        int16_t *output_data);

/**
 * @brief s16 Fully Connected layer wrapper function
 * @param[in, out] ctx           Scratch buffer, whose use depends on the route taken. Unlike the s8 wrapper, no
 *                               precomputed kernel sums are expected on either route, and clearing the buffer is
 *                               harmless.
 *                               When quant_params->is_per_channel is set, the context is passed to
 *                               arm_fully_connected_per_channel_s16(), which writes it before reading it, on every
 *                               build: it is filled there with one reduced int32 multiplier per output channel, so
 *                               the caller supplies the storage only. On that route ctx or ctx->buf being NULL is
 *                               reported as ARM_CMSIS_NN_ARG_ERROR, as is a non-zero ctx->size smaller than
 *                               filter_dims->c * sizeof(int32_t); a ctx->size of 0 is treated as undeclared and is
 *                               not checked. Size it with arm_fully_connected_per_channel_s16_get_buffer_size().
 *                               Otherwise the context goes to arm_fully_connected_s16(), which currently ignores
 *                               it entirely, so { NULL, 0 } is accepted on that route.
 *                               A caller that does not know the route in advance should size for the per-channel
 *                               case, since arm_fully_connected_s16_get_buffer_size() returns 0. None of this is a
 *                               guarantee about future versions.
 *                               The caller is expected to clear the buffer afterwards, if applicable, for security
 *                               reasons.
 * @param[in]      fc_params     Fully Connected layer parameters.
 *                               Range of fc_params->input_offset  : 0
 *                               fc_params->filter_offset : 0
 *                               Range of fc_params->output_offset : 0
 * @param[in]      quant_params  Per-channel or per-tensor quantization info. Check struct defintion for details.
 *                               It contains the multiplier and shift value(s) to be applied to each output channel
 * @param[in]      input_dims    Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 *                               Input dimension is taken as Nx(H * W * C_IN)
 * @param[in]      input_data    Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims   Two dimensional filter dimensions. Format: [N, C]
 *                               N : accumulation depth and equals (H * W * C_IN) from input_dims
 *                               C : output depth and equals C_OUT in output_dims
 *                               H & W : Not used
 * @param[in]      filter_data   Filter data pointer. Data type: int8
 * @param[in]      bias_dims     Bias tensor dimensions. Format: [C_OUT]
 *                               N, H, W : Not used
 * @param[in]      bias_data     Bias data pointer. Data type: int64
 * @param[in]      output_dims   Output tensor dimensions. Format: [N, C_OUT]
 *                               N : Batches
 *                               C_OUT : Output depth
 *                               H & W : Not used.
 * @param[out]     output_data    Output data pointer. Data type: int16
 * @return     The function returns either
 *                 <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 * @details
 *   - Supported framework: TensorFlow Lite
 */

arm_cmsis_nn_status arm_fully_connected_wrapper_s16(const cmsis_nn_context *ctx,
                                                    const cmsis_nn_fc_params *fc_params,
                                                    const cmsis_nn_quant_params *quant_params,
                                                    const cmsis_nn_dims *input_dims,
                                                    const int16_t *input_data,
                                                    const cmsis_nn_dims *filter_dims,
                                                    const int8_t *filter_data,
                                                    const cmsis_nn_dims *bias_dims,
                                                    const int64_t *bias_data,
                                                    const cmsis_nn_dims *output_dims,
                                                    int16_t *output_data);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_s16().
 * @param[in]      filter_dims             dimension of filter
 * @return         The function returns    required buffer size in bytes
 *
 */
int32_t arm_fully_connected_s16_get_buffer_size(const cmsis_nn_dims *filter_dims);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_s16() for processors with DSP extension.
 * @copydetails arm_fully_connected_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_fully_connected_s16_get_buffer_size().
 *
 */
int32_t arm_fully_connected_s16_get_buffer_size_dsp(const cmsis_nn_dims *filter_dims);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_s16() for Arm(R) Helium Architecture case.
 * @copydetails arm_fully_connected_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_fully_connected_s16_get_buffer_size().
 *
 */
int32_t arm_fully_connected_s16_get_buffer_size_mve(const cmsis_nn_dims *filter_dims);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_per_channel_s16().
 * @param[in]      filter_dims             dimension of filter
 * @return         The function returns    required buffer size in bytes, or -1 if filter_dims->c is negative or
 *                                         the required size would not fit in an int32_t
 *
 * @details    For a valid (non-negative, in-range) filter_dims->c, returns filter_dims->c * sizeof(int32_t) on
 *             every build target. For an invalid filter_dims->c, returns -1 on every build target.
 */
int32_t arm_fully_connected_per_channel_s16_get_buffer_size(const cmsis_nn_dims *filter_dims);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_per_channel_s16() for processors with DSP
 * extension.
 * @copydetails arm_fully_connected_per_channel_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_fully_connected_per_channel_s16_get_buffer_size().
 * @note       Also validates dims like the top-level dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_fully_connected_per_channel_s16_get_buffer_size_dsp(const cmsis_nn_dims *filter_dims);

/**
 * @brief Get size of additional buffer required by arm_fully_connected_per_channel_s16() for Arm(R) Helium Architecture
 * case.
 * @copydetails arm_fully_connected_per_channel_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_fully_connected_per_channel_s16_get_buffer_size().
 * @note       Also validates dims like the top-level dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_fully_connected_per_channel_s16_get_buffer_size_mve(const cmsis_nn_dims *filter_dims);

/**
 * @defgroup groupElementwise Elementwise Functions
 *
 * Elementwise add and multiplication functions.
 *
 */

/**
 * @brief s8 elementwise add of two tensors with support for broadcasting.
 * @param[in]       input1_data        pointer to input tensor 1
 * @param[in]       input1_dims        pointer to input tensor 1 dimensions
 * @param[in]       input2_data        pointer to input tensor 2
 * @param[in]       input2_dims        pointer to input tensor 2 dimensions
 * @param[in]       input1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input1_mult        multiplier for input 1
 * @param[in]       input1_shift       shift for input 1
 * @param[in]       input2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input2_mult        multiplier for input 2
 * @param[in]       input2_shift       shift for input 2
 * @param[in]       left_shift         left shift applied to the result.
 *                                     Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                     range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                     most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                     validated by the kernel.
 * @param[out]      output_data        pointer to output tensor
 * @param[in]       output_dims        pointer to output tensor dimensions
 * @param[in]       out_offset         output offset. Range: -128 to 127
 * @param[in]       out_mult           output multiplier
 * @param[in]       out_shift          output shift
 * @param[in]       out_activation_min minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max maximum value to clamp output to. Max: 127
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape.
 */
arm_cmsis_nn_status arm_add_s8(const int8_t *input1_data,
                               const cmsis_nn_dims *input1_dims,
                               const int8_t *input2_data,
                               const cmsis_nn_dims *input2_dims,
                               const int32_t input1_offset,
                               const int32_t input1_mult,
                               const int32_t input1_shift,
                               const int32_t input2_offset,
                               const int32_t input2_mult,
                               const int32_t input2_shift,
                               const int32_t left_shift,
                               int8_t *output_data,
                               const cmsis_nn_dims *output_dims,
                               const int32_t out_offset,
                               const int32_t out_mult,
                               const int32_t out_shift,
                               const int32_t out_activation_min,
                               const int32_t out_activation_max);

/**
 * @copydoc arm_add_s8
 *
 * @note The row-broadcast route of arm_add_s8() as a direct entry: one input broadcast along W with the same depth
 *       C of 2 or more, as in [N | 1, H | 1, W, C] and [N | 1, H | 1, 1, C], with an output W above 1 (the gate
 *       arm_nn_is_row_broadcast computes). Returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing outside
 * the gate. The output is identical to arm_add_s8() on every build; the entry references neither the generic broadcast
 * walk nor the scalar kernels, only its row block and arm_elementwise_add_s8().
 */
arm_cmsis_nn_status arm_add_row_broadcast_s8(const int8_t *input1_data,
                                             const cmsis_nn_dims *input1_dims,
                                             const int8_t *input2_data,
                                             const cmsis_nn_dims *input2_dims,
                                             const int32_t input1_offset,
                                             const int32_t input1_mult,
                                             const int32_t input1_shift,
                                             const int32_t input2_offset,
                                             const int32_t input2_mult,
                                             const int32_t input2_shift,
                                             const int32_t left_shift,
                                             int8_t *output_data,
                                             const cmsis_nn_dims *output_dims,
                                             const int32_t out_offset,
                                             const int32_t out_mult,
                                             const int32_t out_shift,
                                             const int32_t out_activation_min,
                                             const int32_t out_activation_max);

/**
 * @brief s8 elementwise add of scalar and vector
 * @param[in]       input_1_vect        pointer to input scalar
 * @param[in]       input_2_vect        pointer to input vector
 * @param[in]       input_1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          left shift applied to the result.
 *                                      Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                      range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                      most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset. Range: -128 to 127
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_add_scalar_s8(const int8_t *input_1_vect,
                                      const int8_t *input_2_vect,
                                      const int32_t input_1_offset,
                                      const int32_t input_1_mult,
                                      const int32_t input_1_shift,
                                      const int32_t input_2_offset,
                                      const int32_t input_2_mult,
                                      const int32_t input_2_shift,
                                      const int32_t left_shift,
                                      int8_t *output,
                                      const int32_t out_offset,
                                      const int32_t out_mult,
                                      const int32_t out_shift,
                                      const int32_t out_activation_min,
                                      const int32_t out_activation_max,
                                      const int32_t block_size);
/**
 * @brief s8 elementwise add of two vectors
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in]       input_1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          input left shift.
 *                                      Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                      range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                      most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[in,out]   output              pointer to output vector
 * @param[in]       out_offset          output offset.  Range: -128 to 127
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 * @return          The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_elementwise_add_s8(const int8_t *input_1_vect,
                                           const int8_t *input_2_vect,
                                           const int32_t input_1_offset,
                                           const int32_t input_1_mult,
                                           const int32_t input_1_shift,
                                           const int32_t input_2_offset,
                                           const int32_t input_2_mult,
                                           const int32_t input_2_shift,
                                           const int32_t left_shift,
                                           int8_t *output,
                                           const int32_t out_offset,
                                           const int32_t out_mult,
                                           const int32_t out_shift,
                                           const int32_t out_activation_min,
                                           const int32_t out_activation_max,
                                           const int32_t block_size);

/**
 * @brief s8 elementwise absolute value
 * @param[in]       input               pointer to input vector
 * @param[in]       input_offset        input offset
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       needs_rescale       indicates if output requantization is needed
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 * @return          The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_abs_s8(const int8_t *input,
                               const int32_t input_offset,
                               int8_t *output,
                               const int32_t out_offset,
                               const int32_t out_mult,
                               const int32_t out_shift,
                               const bool needs_rescale,
                               const int32_t out_activation_min,
                               const int32_t out_activation_max,
                               const int32_t block_size);

/**
 * @brief s8 elementwise square root
 * @param[in]       input               pointer to input vector
 * @param[in]       input_dims          pointer to input tensor dimensions
 * @param[out]      output              pointer to output vector
 * @param[in]       sqrt_lut            pointer to 256-entry lookup table
 * @return          The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status
arm_sqrt_s8(const int8_t *input, const cmsis_nn_dims *input_dims, int8_t *output, const int8_t *sqrt_lut);

/**
 * @brief s16 elementwise square root using piecewise LUT with linear interpolation
 * @param[in]       input               pointer to input vector
 * @param[in]       input_dims          pointer to input tensor dimensions
 * @param[out]      output              pointer to output vector
 * @param[in]       sqrt_lut            pointer to 513-entry lookup table (int16_t)
 * @return          The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status
arm_sqrt_s16(const int16_t *input, const cmsis_nn_dims *input_dims, int16_t *output, const int16_t *sqrt_lut);

/**
 * @brief s16 elementwise square root without a lookup table
 *
 * Approximates output[i] = trunc(sqrt(input[i] * scale)) saturated to 32767, which
 * is LiteRT's int16 SQRT (dequantize in float32, sqrtf, divide by the output scale,
 * truncate, clamp) for zero points 0, to within 1 LSB of LiteRT at every
 * non-negative input for input scales 1e-7 to 1e-1 and output scales from 0.01x to
 * 10x the full-range scale, saturating ones included. Inputs at or below 0 produce
 * 0. Needs no table; the int16 API does not depend on ARM_NN_ENABLE_F32/F16, and on
 * targets without a floating-point unit the plain C path uses fmaf from the C
 * library.
 *
 * @param[in]       input               pointer to input vector
 * @param[in]       input_dims          pointer to input tensor dimensions
 * @param[out]      output              pointer to output vector
 * @param[in]       scale               input_scale / (output_scale * output_scale) as float32: take
 *                                      the float32-rounded tensor scales, evaluate in float64 and
 *                                      round once to float32. Must be finite and greater than 0.
 * @return          The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status
arm_sqrt_s16_tablefree(const int16_t *input, const cmsis_nn_dims *input_dims, int16_t *output, const float scale);

/**
 * @brief s16 elementwise absolute value
 * @param[in]       input               pointer to input vector
 * @param[in]       input_offset        input offset
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       needs_rescale       indicates if output requantization is needed
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 * @return          The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_abs_s16(const int16_t *input,
                                const int32_t input_offset,
                                int16_t *output,
                                const int32_t out_offset,
                                const int32_t out_mult,
                                const int32_t out_shift,
                                const bool needs_rescale,
                                const int32_t out_activation_min,
                                const int32_t out_activation_max,
                                const int32_t block_size);

/**
 * @brief INT16 reciprocal square root using a per-operator LUT.
 *
 * @param[in]  input               Pointer to the input buffer.
 * @param[in]  input_offset        Input tensor zero offset. The kernel evaluates
 *                                 each element as `input - input_offset` before the
 *                                 LUT lookup.
 * @param[out] output              Pointer to the output buffer.
 * @param[in]  out_offset          Output tensor zero offset.
 * @param[in]  out_activation_min  Minimum output clamp.
 * @param[in]  out_activation_max  Maximum output clamp.
 * @param[in]  block_size          Number of elements.
 * @param[in]  lut                 Pointer to a 513-entry INT16 LUT in output domain.
 * @return                         The function returns ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_rsqrt_s16_per_op(const int16_t *input,
                                         const int32_t input_offset,
                                         int16_t *output,
                                         const int32_t out_offset,
                                         const int32_t out_activation_min,
                                         const int32_t out_activation_max,
                                         const int32_t block_size,
                                         const int16_t *lut);

/**
 * @brief INT16 reciprocal square root using a shared universal LUT.
 *
 * In universal mode all RSQRT operators share a single LUT that captures the
 * base 1/sqrt(x) shape, and operator-specific quantization is applied
 * afterward via @p out_mult / @p out_shift.  Because this two-step process
 * introduces extra rounding stages, the output may differ from the
 * per-op variant (@ref arm_rsqrt_s16_per_op) by up to ±3 LSB per element.
 * This is expected and acceptable for deployment.
 *
 * @param[in]  input               Pointer to the input buffer.
 * @param[in]  input_offset        Input tensor zero offset. The kernel evaluates
 *                                 each element as `input - input_offset` before the
 *                                 LUT lookup.
 * @param[out] output              Pointer to the output buffer.
 * @param[in]  out_offset          Output tensor zero offset.
 * @param[in]  out_mult            Output requantization multiplier.
 * @param[in]  out_shift           Output requantization shift.
 * @param[in]  needs_rescale       Whether requantization is required.
 * @param[in]  out_activation_min  Minimum output clamp.
 * @param[in]  out_activation_max  Maximum output clamp.
 * @param[in]  block_size          Number of elements.
 * @param[in]  lut                 Pointer to a 513-entry INT32 shared LUT in Q30 domain.
 * @return                         The function returns ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_rsqrt_s16_universal(const int16_t *input,
                                            const int32_t input_offset,
                                            int16_t *output,
                                            const int32_t out_offset,
                                            const int32_t out_mult,
                                            const int32_t out_shift,
                                            const bool needs_rescale,
                                            const int32_t out_activation_min,
                                            const int32_t out_activation_max,
                                            const int32_t block_size,
                                            const int32_t *lut);

/**
 * @brief s8 elementwise subtraction of two tensors with support for broadcasting.
 * @param[in]       input1_data        pointer to input tensor 1
 * @param[in]       input1_dims        pointer to input tensor 1 dimensions
 * @param[in]       input2_data        pointer to input tensor 2
 * @param[in]       input2_dims        pointer to input tensor 2 dimensions
 * @param[in]       input1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input1_mult        multiplier for input 1
 * @param[in]       input1_shift       shift for input 1
 * @param[in]       input2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input2_mult        multiplier for input 2
 * @param[in]       input2_shift       shift for input 2
 * @param[in]       left_shift         left shift applied to the result.
 *                                     Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                     range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                     most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                     validated by the kernel.
 * @param[out]      output_data        pointer to output tensor
 * @param[in]       output_dims        pointer to output tensor dimensions
 * @param[in]       out_offset         output offset. Range: -128 to 127
 * @param[in]       out_mult           output multiplier
 * @param[in]       out_shift          output shift
 * @param[in]       out_activation_min minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max maximum value to clamp output to. Max: 127
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape.
 */
arm_cmsis_nn_status arm_sub_s8(const int8_t *input1_data,
                               const cmsis_nn_dims *input1_dims,
                               const int8_t *input2_data,
                               const cmsis_nn_dims *input2_dims,
                               const int32_t input1_offset,
                               const int32_t input1_mult,
                               const int32_t input1_shift,
                               const int32_t input2_offset,
                               const int32_t input2_mult,
                               const int32_t input2_shift,
                               const int32_t left_shift,
                               int8_t *output_data,
                               const cmsis_nn_dims *output_dims,
                               const int32_t out_offset,
                               const int32_t out_mult,
                               const int32_t out_shift,
                               const int32_t out_activation_min,
                               const int32_t out_activation_max);

/**
 * @brief s8 elementwise subtract of scalar and vector (scalar - vector)
 * @param[in]       input_1_vect        pointer to input scalar
 * @param[in]       input_2_vect        pointer to input vector
 * @param[in]       input_1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          left shift applied to the result.
 *                                      Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                      range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                      most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset. Range: -128 to 127
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_sub_scalar_s8(const int8_t *input_1_vect,
                                      const int8_t *input_2_vect,
                                      const int32_t input_1_offset,
                                      const int32_t input_1_mult,
                                      const int32_t input_1_shift,
                                      const int32_t input_2_offset,
                                      const int32_t input_2_mult,
                                      const int32_t input_2_shift,
                                      const int32_t left_shift,
                                      int8_t *output,
                                      const int32_t out_offset,
                                      const int32_t out_mult,
                                      const int32_t out_shift,
                                      const int32_t out_activation_min,
                                      const int32_t out_activation_max,
                                      const int32_t block_size);
/**
 * @brief s8 elementwise subtract of two vectors
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in]       input_1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          input left shift.
 *                                      Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                      range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                      most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[in,out]   output              pointer to output vector
 * @param[in]       out_offset          output offset.  Range: -128 to 127
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 * @return          The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_elementwise_sub_s8(const int8_t *input_1_vect,
                                           const int8_t *input_2_vect,
                                           const int32_t input_1_offset,
                                           const int32_t input_1_mult,
                                           const int32_t input_1_shift,
                                           const int32_t input_2_offset,
                                           const int32_t input_2_mult,
                                           const int32_t input_2_shift,
                                           const int32_t left_shift,
                                           int8_t *output,
                                           const int32_t out_offset,
                                           const int32_t out_mult,
                                           const int32_t out_shift,
                                           const int32_t out_activation_min,
                                           const int32_t out_activation_max,
                                           const int32_t block_size);

/**
 * @brief s16 elementwise add of two tensors with support for broadcasting.
 * @param[in]       input1_data        pointer to input tensor 1
 * @param[in]       input1_dims        pointer to input tensor 1 dimensions
 * @param[in]       input2_data        pointer to input tensor 2
 * @param[in]       input2_dims        pointer to input tensor 2 dimensions
 * @param[in]       input1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input1_mult        multiplier for input 1
 * @param[in]       input1_shift       shift for input 1
 * @param[in]       input2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input2_mult        multiplier for input 2
 * @param[in]       input2_shift       shift for input 2
 * @param[in]       left_shift         left shift applied to the result.
 *                                     Bound: the kernel evaluates value << left_shift in int32; the offsets are unused,
 *                                     so with full-range int16 inputs the extremes are +32767 and -32768, and
 *                                     -32768 << 16 is exactly INT32_MIN, which makes 16 the last shift that stays
 *                                     representable. The scale 1 << left_shift is itself representable up to 30. Not
 *                                     validated by the kernel.
 * @param[out]      output_data        pointer to output tensor
 * @param[in]       output_dims        pointer to output tensor dimensions
 * @param[in]       out_offset         output offset. Range: -128 to 127
 * @param[in]       out_mult           output multiplier
 * @param[in]       out_shift          output shift
 * @param[in]       out_activation_min minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max maximum value to clamp output to. Max: 127
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape.
 */
arm_cmsis_nn_status arm_add_s16(const int16_t *input1_data,
                                const cmsis_nn_dims *input1_dims,
                                const int16_t *input2_data,
                                const cmsis_nn_dims *input2_dims,
                                const int32_t input1_offset,
                                const int32_t input1_mult,
                                const int32_t input1_shift,
                                const int32_t input2_offset,
                                const int32_t input2_mult,
                                const int32_t input2_shift,
                                const int32_t left_shift,
                                int16_t *output_data,
                                const cmsis_nn_dims *output_dims,
                                const int32_t out_offset,
                                const int32_t out_mult,
                                const int32_t out_shift,
                                const int32_t out_activation_min,
                                const int32_t out_activation_max);

/**
 * @brief s16 elementwise add of scalar and vector
 * @param[in]       input_1_vect        pointer to input scalar
 * @param[in]       input_2_vect        pointer to input vector
 * @param[in]       input_1_offset      offset for input 1. Not used.
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Not used.
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          left shift applied to the result.
 *                                      Bound: the kernel evaluates value << left_shift in int32; the offsets are
 *                                      unused, so with full-range int16 inputs the extremes are +32767 and -32768, and
 *                                      -32768 << 16 is exactly INT32_MIN, which makes 16 the last shift that stays
 *                                      representable. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset. Not used.
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_add_scalar_s16(const int16_t *input_1_vect,
                                       const int16_t *input_2_vect,
                                       const int32_t input_1_offset,
                                       const int32_t input_1_mult,
                                       const int32_t input_1_shift,
                                       const int32_t input_2_offset,
                                       const int32_t input_2_mult,
                                       const int32_t input_2_shift,
                                       const int32_t left_shift,
                                       int16_t *output,
                                       const int32_t out_offset,
                                       const int32_t out_mult,
                                       const int32_t out_shift,
                                       const int32_t out_activation_min,
                                       const int32_t out_activation_max,
                                       const int32_t block_size);

/**
 * @brief s16 elementwise add of two vectors
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in]       input_1_offset      offset for input 1. Not used.
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Not used.
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          input left shift.
 *                                      Bound: the kernel evaluates value << left_shift in int32; the offsets are
 *                                      unused, so with full-range int16 inputs the extremes are +32767 and -32768, and
 *                                      -32768 << 16 is exactly INT32_MIN, which makes 16 the last shift that stays
 *                                      representable. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[in,out]   output              pointer to output vector
 * @param[in]       out_offset          output offset. Not used.
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 * @return          The function returns  ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_elementwise_add_s16(const int16_t *input_1_vect,
                                            const int16_t *input_2_vect,
                                            const int32_t input_1_offset,
                                            const int32_t input_1_mult,
                                            const int32_t input_1_shift,
                                            const int32_t input_2_offset,
                                            const int32_t input_2_mult,
                                            const int32_t input_2_shift,
                                            const int32_t left_shift,
                                            int16_t *output,
                                            const int32_t out_offset,
                                            const int32_t out_mult,
                                            const int32_t out_shift,
                                            const int32_t out_activation_min,
                                            const int32_t out_activation_max,
                                            const int32_t block_size);

/**
 * @brief s16 elementwise subtraction of two tensors with support for broadcasting.
 * @param[in]       input1_data        pointer to input tensor 1
 * @param[in]       input1_dims        pointer to input tensor 1 dimensions
 * @param[in]       input2_data        pointer to input tensor 2
 * @param[in]       input2_dims        pointer to input tensor 2 dimensions
 * @param[in]       input1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input1_mult        multiplier for input 1
 * @param[in]       input1_shift       shift for input 1
 * @param[in]       input2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input2_mult        multiplier for input 2
 * @param[in]       input2_shift       shift for input 2
 * @param[in]       left_shift         left shift applied to the result.
 *                                     Bound: the kernel evaluates value << left_shift in int32; the offsets are unused,
 *                                     so with full-range int16 inputs the extremes are +32767 and -32768, and
 *                                     -32768 << 16 is exactly INT32_MIN, which makes 16 the last shift that stays
 *                                     representable. The scale 1 << left_shift is itself representable up to 30. Not
 *                                     validated by the kernel.
 * @param[out]      output_data        pointer to output tensor
 * @param[in]       output_dims        pointer to output tensor dimensions
 * @param[in]       out_offset         output offset. Range: -128 to 127
 * @param[in]       out_mult           output multiplier
 * @param[in]       out_shift          output shift
 * @param[in]       out_activation_min minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max maximum value to clamp output to. Max: 127
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape.
 */
arm_cmsis_nn_status arm_sub_s16(const int16_t *input1_data,
                                const cmsis_nn_dims *input1_dims,
                                const int16_t *input2_data,
                                const cmsis_nn_dims *input2_dims,
                                const int32_t input1_offset,
                                const int32_t input1_mult,
                                const int32_t input1_shift,
                                const int32_t input2_offset,
                                const int32_t input2_mult,
                                const int32_t input2_shift,
                                const int32_t left_shift,
                                int16_t *output_data,
                                const cmsis_nn_dims *output_dims,
                                const int32_t out_offset,
                                const int32_t out_mult,
                                const int32_t out_shift,
                                const int32_t out_activation_min,
                                const int32_t out_activation_max);

/**
 * @brief s16 elementwise subtract of scalar and vector (scalar - vector)
 * @param[in]       input_1_vect        pointer to input scalar
 * @param[in]       input_2_vect        pointer to input vector
 * @param[in]       input_1_offset      offset for input 1. Not used.
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Not used.
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          left shift applied to the result.
 *                                      Bound: the kernel evaluates value << left_shift in int32; the offsets are
 *                                      unused, so with full-range int16 inputs the extremes are +32767 and -32768, and
 *                                      -32768 << 16 is exactly INT32_MIN, which makes 16 the last shift that stays
 *                                      representable. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset. Not used.
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_sub_scalar_s16(const int16_t *input_1_vect,
                                       const int16_t *input_2_vect,
                                       const int32_t input_1_offset,
                                       const int32_t input_1_mult,
                                       const int32_t input_1_shift,
                                       const int32_t input_2_offset,
                                       const int32_t input_2_mult,
                                       const int32_t input_2_shift,
                                       const int32_t left_shift,
                                       int16_t *output,
                                       const int32_t out_offset,
                                       const int32_t out_mult,
                                       const int32_t out_shift,
                                       const int32_t out_activation_min,
                                       const int32_t out_activation_max,
                                       const int32_t block_size);

/**
 * @brief s16 elementwise subtract of two vectors
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in]       input_1_offset      offset for input 1. Not used.
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Not used.
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          input left shift.
 *                                      Bound: the kernel evaluates value << left_shift in int32; the offsets are
 *                                      unused, so with full-range int16 inputs the extremes are +32767 and -32768, and
 *                                      -32768 << 16 is exactly INT32_MIN, which makes 16 the last shift that stays
 *                                      representable. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[in,out]   output              pointer to output vector
 * @param[in]       out_offset          output offset. Not used.
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 * @return          The function returns  ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_elementwise_sub_s16(const int16_t *input_1_vect,
                                            const int16_t *input_2_vect,
                                            const int32_t input_1_offset,
                                            const int32_t input_1_mult,
                                            const int32_t input_1_shift,
                                            const int32_t input_2_offset,
                                            const int32_t input_2_mult,
                                            const int32_t input_2_shift,
                                            const int32_t left_shift,
                                            int16_t *output,
                                            const int32_t out_offset,
                                            const int32_t out_mult,
                                            const int32_t out_shift,
                                            const int32_t out_activation_min,
                                            const int32_t out_activation_max,
                                            const int32_t block_size);

/**
 * @brief s8 elementwise squared difference of two tensors with support for broadcasting.
 * @param[in]       input1_data        pointer to input tensor 1
 * @param[in]       input1_dims        pointer to input tensor 1 dimensions
 * @param[in]       input2_data        pointer to input tensor 2
 * @param[in]       input2_dims        pointer to input tensor 2 dimensions
 * @param[in]       input1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input1_mult        multiplier for input 1
 * @param[in]       input1_shift       shift for input 1
 * @param[in]       input2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input2_mult        multiplier for input 2
 * @param[in]       input2_shift       shift for input 2
 * @param[in]       left_shift         Common left shift applied to both inputs before requantization.
 *                                     Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                     range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                     most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                     validated by the kernel.
 * @param[out]      output_data        pointer to output tensor
 * @param[in]       output_dims        pointer to output tensor dimensions
 * @param[in]       out_offset         output offset. Range: -128 to 127
 * @param[in]       out_mult           output multiplier
 * @param[in]       out_shift          output shift
 * @param[in]       out_activation_min minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max maximum value to clamp output to. Max: 127
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape.
 */
arm_cmsis_nn_status arm_squared_difference_s8(const int8_t *input1_data,
                                              const cmsis_nn_dims *input1_dims,
                                              const int8_t *input2_data,
                                              const cmsis_nn_dims *input2_dims,
                                              const int32_t input1_offset,
                                              const int32_t input1_mult,
                                              const int32_t input1_shift,
                                              const int32_t input2_offset,
                                              const int32_t input2_mult,
                                              const int32_t input2_shift,
                                              const int32_t left_shift,
                                              int8_t *output_data,
                                              const cmsis_nn_dims *output_dims,
                                              const int32_t out_offset,
                                              const int32_t out_mult,
                                              const int32_t out_shift,
                                              const int32_t out_activation_min,
                                              const int32_t out_activation_max);

/**
 * @brief s8 elementwise squared difference of scalar and vector.
 * @param[in]       input_1_vect        pointer to input scalar
 * @param[in]       input_2_vect        pointer to input vector
 * @param[in]       input_1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          Common left shift applied to both inputs before requantization.
 *                                      Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                      range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                      most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset. Range: -128 to 127
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_squared_difference_scalar_s8(const int8_t *input_1_vect,
                                                     const int8_t *input_2_vect,
                                                     const int32_t input_1_offset,
                                                     const int32_t input_1_mult,
                                                     const int32_t input_1_shift,
                                                     const int32_t input_2_offset,
                                                     const int32_t input_2_mult,
                                                     const int32_t input_2_shift,
                                                     const int32_t left_shift,
                                                     int8_t *output,
                                                     const int32_t out_offset,
                                                     const int32_t out_mult,
                                                     const int32_t out_shift,
                                                     const int32_t out_activation_min,
                                                     const int32_t out_activation_max,
                                                     const int32_t block_size);

/**
 * @brief s8 elementwise squared difference of two vectors.
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in]       input_1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2. Range: -127 to 128
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          Common left shift applied to both inputs before requantization.
 *                                      Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                      range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                      most 23. The scale 1 << left_shift is itself representable up to 30. Not
 *                                      validated by the kernel.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset. Range: -128 to 127
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_elementwise_squared_difference_s8(const int8_t *input_1_vect,
                                                          const int8_t *input_2_vect,
                                                          const int32_t input_1_offset,
                                                          const int32_t input_1_mult,
                                                          const int32_t input_1_shift,
                                                          const int32_t input_2_offset,
                                                          const int32_t input_2_mult,
                                                          const int32_t input_2_shift,
                                                          const int32_t left_shift,
                                                          int8_t *output,
                                                          const int32_t out_offset,
                                                          const int32_t out_mult,
                                                          const int32_t out_shift,
                                                          const int32_t out_activation_min,
                                                          const int32_t out_activation_max,
                                                          const int32_t block_size);

/**
 * @brief s16 elementwise squared difference of two tensors with support for broadcasting.
 * @param[in]       input1_data        pointer to input tensor 1
 * @param[in]       input1_dims        pointer to input tensor 1 dimensions
 * @param[in]       input2_data        pointer to input tensor 2
 * @param[in]       input2_dims        pointer to input tensor 2 dimensions
 * @param[in]       input1_offset      offset for input 1
 * @param[in]       input1_mult        multiplier for input 1
 * @param[in]       input1_shift       shift for input 1
 * @param[in]       input2_offset      offset for input 2
 * @param[in]       input2_mult        multiplier for input 2
 * @param[in]       input2_shift       shift for input 2
 * @param[in]       left_shift         Common left shift applied to both inputs before requantization.
 *                                     Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                     range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                     left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                     left_shift is itself representable up to 30. Not validated by the kernel.
 * @param[out]      output_data        pointer to output tensor
 * @param[in]       output_dims        pointer to output tensor dimensions
 * @param[in]       out_offset         output offset
 * @param[in]       out_mult           output multiplier
 * @param[in]       out_shift          output shift
 * @param[in]       out_activation_min minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max maximum value to clamp output to. Max: 32767
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape.
 */
arm_cmsis_nn_status arm_squared_difference_s16(const int16_t *input1_data,
                                               const cmsis_nn_dims *input1_dims,
                                               const int16_t *input2_data,
                                               const cmsis_nn_dims *input2_dims,
                                               const int32_t input1_offset,
                                               const int32_t input1_mult,
                                               const int32_t input1_shift,
                                               const int32_t input2_offset,
                                               const int32_t input2_mult,
                                               const int32_t input2_shift,
                                               const int32_t left_shift,
                                               int16_t *output_data,
                                               const cmsis_nn_dims *output_dims,
                                               const int32_t out_offset,
                                               const int32_t out_mult,
                                               const int32_t out_shift,
                                               const int32_t out_activation_min,
                                               const int32_t out_activation_max);

/**
 * @brief s16 elementwise squared difference of scalar and vector.
 * @param[in]       input_1_vect        pointer to input scalar
 * @param[in]       input_2_vect        pointer to input vector
 * @param[in]       input_1_offset      offset for input 1
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          Common left shift applied to both inputs before requantization.
 *                                      Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                      range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                      left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                      left_shift is itself representable up to 30. Not validated by the kernel.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_squared_difference_scalar_s16(const int16_t *input_1_vect,
                                                      const int16_t *input_2_vect,
                                                      const int32_t input_1_offset,
                                                      const int32_t input_1_mult,
                                                      const int32_t input_1_shift,
                                                      const int32_t input_2_offset,
                                                      const int32_t input_2_mult,
                                                      const int32_t input_2_shift,
                                                      const int32_t left_shift,
                                                      int16_t *output,
                                                      const int32_t out_offset,
                                                      const int32_t out_mult,
                                                      const int32_t out_shift,
                                                      const int32_t out_activation_min,
                                                      const int32_t out_activation_max,
                                                      const int32_t block_size);

/**
 * @brief s16 elementwise squared difference of two vectors.
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in]       input_1_offset      offset for input 1
 * @param[in]       input_1_mult        multiplier for input 1
 * @param[in]       input_1_shift       shift for input 1
 * @param[in]       input_2_offset      offset for input 2
 * @param[in]       input_2_mult        multiplier for input 2
 * @param[in]       input_2_shift       shift for input 2
 * @param[in]       left_shift          Common left shift applied to both inputs before requantization.
 *                                      Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                      range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                      left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                      left_shift is itself representable up to 30. Not validated by the kernel.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_elementwise_squared_difference_s16(const int16_t *input_1_vect,
                                                           const int16_t *input_2_vect,
                                                           const int32_t input_1_offset,
                                                           const int32_t input_1_mult,
                                                           const int32_t input_1_shift,
                                                           const int32_t input_2_offset,
                                                           const int32_t input_2_mult,
                                                           const int32_t input_2_shift,
                                                           const int32_t left_shift,
                                                           int16_t *output,
                                                           const int32_t out_offset,
                                                           const int32_t out_mult,
                                                           const int32_t out_shift,
                                                           const int32_t out_activation_min,
                                                           const int32_t out_activation_max,
                                                           const int32_t block_size);

/**
 * @brief s8 elementwise multiplication of two tensors with support for broadcasting.
 * @param[in]       input1_data        pointer to input tensor 1
 * @param[in]       input1_dims        pointer to input tensor 1 dimensions
 * @param[in]       input2_data        pointer to input tensor 2
 * @param[in]       input2_dims        pointer to input tensor 2 dimensions
 * @param[in]       input1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input2_offset      offset for input 2. Range: -127 to 128
 * @param[out]      output_data        pointer to output tensor
 * @param[in]       output_dims        pointer to output tensor dimensions
 * @param[in]       out_offset         output offset. Range: -128 to 127
 * @param[in]       out_mult           output multiplier
 * @param[in]       out_shift          output shift
 * @param[in]       out_activation_min minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max maximum value to clamp output to. Max: 127
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape.
 */
arm_cmsis_nn_status arm_mul_s8(const int8_t *input1_data,
                               const cmsis_nn_dims *input1_dims,
                               const int8_t *input2_data,
                               const cmsis_nn_dims *input2_dims,
                               const int32_t input1_offset,
                               const int32_t input2_offset,
                               int8_t *output_data,
                               const cmsis_nn_dims *output_dims,
                               const int32_t out_offset,
                               const int32_t out_mult,
                               const int32_t out_shift,
                               const int32_t out_activation_min,
                               const int32_t out_activation_max);

/**
 * @copydoc arm_mul_s8
 *
 * @note The row-broadcast route of arm_mul_s8() as a direct entry: one input broadcast along W with the same depth
 *       C of 2 or more, as in [N | 1, H | 1, W, C] and [N | 1, H | 1, 1, C], with an output W above 1 (the gate
 *       arm_nn_is_row_broadcast computes). Returns <code>ARM_CMSIS_NN_NO_IMPL_ERROR</code> and writes nothing outside
 * the gate. The output is identical to arm_mul_s8() on every build; the entry references neither the generic broadcast
 * walk nor the scalar kernels, only its row block and arm_elementwise_mul_s8().
 */
arm_cmsis_nn_status arm_mul_row_broadcast_s8(const int8_t *input1_data,
                                             const cmsis_nn_dims *input1_dims,
                                             const int8_t *input2_data,
                                             const cmsis_nn_dims *input2_dims,
                                             const int32_t input1_offset,
                                             const int32_t input2_offset,
                                             int8_t *output_data,
                                             const cmsis_nn_dims *output_dims,
                                             const int32_t out_offset,
                                             const int32_t out_mult,
                                             const int32_t out_shift,
                                             const int32_t out_activation_min,
                                             const int32_t out_activation_max);

/**
 * @brief s8 elementwise multiplication of scalar and vector
 * @param[in]       input_1_vect        pointer to input scalar
 * @param[in]       input_2_vect        pointer to input vector
 * @param[in]       input_1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input_2_offset      offset for input 2. Range: -127 to 128
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset. Range: -128 to 127
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_mul_scalar_s8(const int8_t *input_1_vect,
                                      const int8_t *input_2_vect,
                                      const int32_t input_1_offset,
                                      const int32_t input_2_offset,
                                      int8_t *output,
                                      const int32_t out_offset,
                                      const int32_t out_mult,
                                      const int32_t out_shift,
                                      const int32_t out_activation_min,
                                      const int32_t out_activation_max,
                                      const int32_t block_size);

/**
 * @brief s8 elementwise multiplication
 * @param[in]       input_1_vect        pointer to input vector 1
 * @param[in]       input_2_vect        pointer to input vector 2
 * @param[in]       input_1_offset      offset for input 1. Range: -127 to 128
 * @param[in]       input_2_offset      offset for input 2. Range: -127 to 128
 * @param[in,out]   output              pointer to output vector
 * @param[in]       out_offset          output offset. Range: -128 to 127
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -128
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 127
 * @param[in]       block_size          number of samples
 * @return          The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 *
 * @details   Supported framework: TensorFlow Lite micro
 */
arm_cmsis_nn_status arm_elementwise_mul_s8(const int8_t *input_1_vect,
                                           const int8_t *input_2_vect,
                                           const int32_t input_1_offset,
                                           const int32_t input_2_offset,
                                           int8_t *output,
                                           const int32_t out_offset,
                                           const int32_t out_mult,
                                           const int32_t out_shift,
                                           const int32_t out_activation_min,
                                           const int32_t out_activation_max,
                                           const int32_t block_size);

/**
 * @brief s16 elementwise multiplication of two tensors with support for broadcasting.
 * @param[in]       input1_data        pointer to input tensor 1
 * @param[in]       input1_dims        pointer to input tensor 1 dimensions
 * @param[in]       input2_data        pointer to input tensor 2
 * @param[in]       input2_dims        pointer to input tensor 2 dimensions
 * @param[in]       input1_offset      offset for input 1. Not used.
 * @param[in]       input2_offset      offset for input 2. Not used.
 * @param[out]      output_data        pointer to output tensor
 * @param[in]       output_dims        pointer to output tensor dimensions
 * @param[in]       out_offset         output offset. Not used.
 * @param[in]       out_mult           output multiplier
 * @param[in]       out_shift          output shift
 * @param[in]       out_activation_min minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max maximum value to clamp output to. Max: 32767
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape.
 */
arm_cmsis_nn_status arm_mul_s16(const int16_t *input1_data,
                                const cmsis_nn_dims *input1_dims,
                                const int16_t *input2_data,
                                const cmsis_nn_dims *input2_dims,
                                const int32_t input1_offset,
                                const int32_t input2_offset,
                                int16_t *output_data,
                                const cmsis_nn_dims *output_dims,
                                const int32_t out_offset,
                                const int32_t out_mult,
                                const int32_t out_shift,
                                const int32_t out_activation_min,
                                const int32_t out_activation_max);

/**
 * @brief s16 elementwise multiplication of scalar and vector
 * @param[in]       input_1_vect        pointer to input scalar
 * @param[in]       input_2_vect        pointer to input vector
 * @param[in]       input_1_offset      offset for input 1. Not used.
 * @param[in]       input_2_offset      offset for input 2. Not used.
 * @param[out]      output              pointer to output vector
 * @param[in]       out_offset          output offset. Not used.
 * @param[in]       out_mult            output multiplier
 * @param[in]       out_shift           output shift
 * @param[in]       out_activation_min  minimum value to clamp output to. Min: -32768
 * @param[in]       out_activation_max  maximum value to clamp output to. Max: 32767
 * @param[in]       block_size          number of samples
 *
 * @return     The function returns    ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_mul_scalar_s16(const int16_t *input_1_vect,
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
 * @brief s16 elementwise multiplication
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
 * @return          The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 *
 * @details   Supported framework: TensorFlow Lite micro
 */
arm_cmsis_nn_status arm_elementwise_mul_s16(const int16_t *input_1_vect,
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
 * @brief s8 elementwise minimum w/ support for broadcasting and scalar inputs.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor
 * @param[in]   output_dims           Output tensor dimensions
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape. @p ctx is unused and may be NULL.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_minimum_s8(const cmsis_nn_context *ctx,
                                   const int8_t *input_1_data,
                                   const cmsis_nn_dims *input_1_dims,
                                   const int8_t *input_2_data,
                                   const cmsis_nn_dims *input_2_dims,
                                   int8_t *output_data,
                                   const cmsis_nn_dims *output_dims);

/**
 * @brief s8 elementwise maximum w/ support for broadcasting and scalar inputs.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor
 * @param[in]   output_dims           Output tensor dimensions
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape. @p ctx is unused and may be NULL.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_maximum_s8(const cmsis_nn_context *ctx,
                                   const int8_t *input_1_data,
                                   const cmsis_nn_dims *input_1_dims,
                                   const int8_t *input_2_data,
                                   const cmsis_nn_dims *input_2_dims,
                                   int8_t *output_data,
                                   const cmsis_nn_dims *output_dims);

/**
 * @brief s16 elementwise minimum w/ support for broadcasting and scalar inputs.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor
 * @param[in]   output_dims           Output tensor dimensions
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape. @p ctx is unused and may be NULL.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_minimum_s16(const cmsis_nn_context *ctx,
                                    const int16_t *input_1_data,
                                    const cmsis_nn_dims *input_1_dims,
                                    const int16_t *input_2_data,
                                    const cmsis_nn_dims *input_2_dims,
                                    int16_t *output_data,
                                    const cmsis_nn_dims *output_dims);

/**
 * @brief s16 elementwise maximum w/ support for broadcasting and scalar inputs.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor
 * @param[in]   output_dims           Output tensor dimensions
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape. @p ctx is unused and may be NULL.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_maximum_s16(const cmsis_nn_context *ctx,
                                    const int16_t *input_1_data,
                                    const cmsis_nn_dims *input_1_dims,
                                    const int16_t *input_2_data,
                                    const cmsis_nn_dims *input_2_dims,
                                    int16_t *output_data,
                                    const cmsis_nn_dims *output_dims);

/**
 * @defgroup Comparison Comparison Functions
 * @ingroup Public
 * @brief Comparison operators with optional broadcasting support.
 */

/**
 * @brief Boolean AND with NHWC singleton broadcasting (scalar through rank four).
 * @param[in] input_1 First Boolean tensor.
 * @param[in] input_1_dims First shape, left-padded with ones to NHWC.
 * @param[in] input_2 Second Boolean tensor.
 * @param[in] input_2_dims Second shape, left-padded with ones to NHWC.
 * @param[out] output Boolean result, sized by output_dims.
 * @param[in] output_dims Exact broadcast output shape.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR without writes for null
 *         arguments, nonpositive/incompatible dimensions or output count exceeding INT32_MAX.
 * @details No quantization or scratch. Inputs must contain valid C bool objects
 *          (one-byte 0/1 on Arm); this is logical, not integer bitwise, AND.
 *          Output must not overlap either input. Buffer capacity and valid object
 *          representations are the caller's responsibility. Generic, DSP and MVE supported.
 */
arm_cmsis_nn_status arm_logical_and_bool(const bool *input_1,
                                         const cmsis_nn_dims *input_1_dims,
                                         const bool *input_2,
                                         const cmsis_nn_dims *input_2_dims,
                                         bool *output,
                                         const cmsis_nn_dims *output_dims);

/**
 * @brief Boolean OR with the same shape, buffer and validation contract as arm_logical_and_bool.
 * @param[in] input_1 First Boolean tensor.
 * @param[in] input_1_dims First shape, left-padded with ones to NHWC.
 * @param[in] input_2 Second Boolean tensor.
 * @param[in] input_2_dims Second shape, left-padded with ones to NHWC.
 * @param[out] output Boolean result, sized by output_dims.
 * @param[in] output_dims Exact broadcast output shape.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR without writes for invalid arguments.
 */
arm_cmsis_nn_status arm_logical_or_bool(const bool *input_1,
                                        const cmsis_nn_dims *input_1_dims,
                                        const bool *input_2,
                                        const cmsis_nn_dims *input_2_dims,
                                        bool *output,
                                        const cmsis_nn_dims *output_dims);

/**
 * @ingroup Comparison
 * @brief Convert a contiguous Boolean mask to INT32 zero or one.
 * @param[in] input Contiguous valid C bool objects (one-byte 0/1 on Arm).
 * @param[out] output Contiguous result with count elements, disjoint from the input.
 * @param[in] count Positive number of elements, at most INT32_MAX / 4.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR for null pointers or invalid count.
 * @note No caller scratch is required.
 */
arm_cmsis_nn_status arm_nn_cast_bool_s32(const bool *input, int32_t *output, int32_t count);

/**
 * @ingroup Comparison
 * @brief Count the true values in a contiguous Boolean tensor.
 * @param[in] input Contiguous valid C bool objects (one-byte 0/1 on Arm).
 * @param[out] output One INT32 result, disjoint from the input.
 * @param[in] count Positive number of Boolean elements.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR for null pointers or invalid count.
 * @note No caller scratch is required.
 */
arm_cmsis_nn_status arm_nn_count_true(const bool *input, int32_t *output, int32_t count);

/**
 * @brief Boolean NOT over a contiguous tensor of any rank.
 * @param[in] input Valid C bool objects (one-byte 0/1 on Arm).
 * @param[out] output Nonoverlapping Boolean result with capacity for count elements.
 * @param[in] count Positive number of elements.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR without writes for null
 *         arguments or nonpositive count. Buffer capacity and object validity are caller-owned.
 * @details No quantization or scratch. Generic, DSP and MVE supported.
 */
arm_cmsis_nn_status arm_logical_not_bool(const bool *input, bool *output, int32_t count);

/**
 * @brief Exact signed INT32 equality with NHWC singleton broadcasting.
 *
 * Compares full-width signed values without quantization or subtraction. All
 * dimensions must be positive, input extents equal or one, and output dimensions
 * must be their broadcast shape. Output count must be <= INT32_MAX / sizeof(int32_t).
 * Logical lower ranks use leading singleton dimensions. NULL arguments and invalid
 * geometry return ARG_ERROR before writes. Buffers must be adequately sized,
 * naturally aligned and nonoverlapping; output contains one-byte bool values.
 * No scratch or float support is required.
 *
 * @param[in] input_1 First operand.
 * @param[in] input_1_dims First operand shape.
 * @param[in] input_2 Second operand.
 * @param[in] input_2_dims Second operand shape.
 * @param[out] output Boolean results.
 * @param[in] output_dims Broadcast result shape.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_equal_s32(const int32_t *input_1,
                                  const cmsis_nn_dims *input_1_dims,
                                  const int32_t *input_2,
                                  const cmsis_nn_dims *input_2_dims,
                                  bool *output,
                                  const cmsis_nn_dims *output_dims);

/**
 * @brief Exact signed INT32 not equal comparison.
 * @copydetails arm_equal_s32
 */
arm_cmsis_nn_status arm_not_equal_s32(const int32_t *input_1,
                                      const cmsis_nn_dims *input_1_dims,
                                      const int32_t *input_2,
                                      const cmsis_nn_dims *input_2_dims,
                                      bool *output,
                                      const cmsis_nn_dims *output_dims);

/**
 * @brief Exact signed INT32 greater comparison.
 * @copydetails arm_equal_s32
 */
arm_cmsis_nn_status arm_greater_s32(const int32_t *input_1,
                                    const cmsis_nn_dims *input_1_dims,
                                    const int32_t *input_2,
                                    const cmsis_nn_dims *input_2_dims,
                                    bool *output,
                                    const cmsis_nn_dims *output_dims);

/**
 * @brief Exact signed INT32 greater equal comparison.
 * @copydetails arm_equal_s32
 */
arm_cmsis_nn_status arm_greater_equal_s32(const int32_t *input_1,
                                          const cmsis_nn_dims *input_1_dims,
                                          const int32_t *input_2,
                                          const cmsis_nn_dims *input_2_dims,
                                          bool *output,
                                          const cmsis_nn_dims *output_dims);

/**
 * @brief Exact signed INT32 less comparison.
 * @copydetails arm_equal_s32
 */
arm_cmsis_nn_status arm_less_s32(const int32_t *input_1,
                                 const cmsis_nn_dims *input_1_dims,
                                 const int32_t *input_2,
                                 const cmsis_nn_dims *input_2_dims,
                                 bool *output,
                                 const cmsis_nn_dims *output_dims);

/**
 * @brief Exact signed INT32 less equal comparison.
 * @copydetails arm_equal_s32
 */
arm_cmsis_nn_status arm_less_equal_s32(const int32_t *input_1,
                                       const cmsis_nn_dims *input_1_dims,
                                       const int32_t *input_2,
                                       const cmsis_nn_dims *input_2_dims,
                                       bool *output,
                                       const cmsis_nn_dims *output_dims);

/**
 * @brief Boolean equality with the same shape and buffer contract as arm_logical_and_bool.
 * @param[in] input_1 First Boolean tensor.
 * @param[in] input_1_dims First positive shape, left-padded with ones to NHWC.
 * @param[in] input_2 Second Boolean tensor.
 * @param[in] input_2_dims Second positive shape, left-padded with ones to NHWC.
 * @param[out] output Nonoverlapping Boolean result, sized by output_dims.
 * @param[in] output_dims Exact broadcast output shape.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR without writes for null
 *         arguments, nonpositive/incompatible dimensions or output count exceeding INT32_MAX.
 * @details Inputs must be valid one-byte C bool objects (0/1 on Arm). Caller owns
 *          capacity and nonoverlap. Generic, DSP and MVE supported; no scratch or quantization.
 */
arm_cmsis_nn_status arm_equal_bool(const bool *input_1,
                                   const cmsis_nn_dims *input_1_dims,
                                   const bool *input_2,
                                   const cmsis_nn_dims *input_2_dims,
                                   bool *output,
                                   const cmsis_nn_dims *output_dims);

/**
 * @brief Boolean inequality (Boolean XOR) with the same shape and buffer contract as arm_logical_and_bool.
 * @param[in] input_1 First Boolean tensor.
 * @param[in] input_1_dims First positive shape, left-padded with ones to NHWC.
 * @param[in] input_2 Second Boolean tensor.
 * @param[in] input_2_dims Second positive shape, left-padded with ones to NHWC.
 * @param[out] output Nonoverlapping Boolean result, sized by output_dims.
 * @param[in] output_dims Exact broadcast output shape.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR without writes for null
 *         arguments, nonpositive/incompatible dimensions or output count exceeding INT32_MAX.
 * @details Inputs must be valid one-byte C bool objects (0/1 on Arm). Caller owns
 *          capacity and nonoverlap. Generic, DSP and MVE supported; no scratch or quantization.
 */
arm_cmsis_nn_status arm_not_equal_bool(const bool *input_1,
                                       const cmsis_nn_dims *input_1_dims,
                                       const bool *input_2,
                                       const cmsis_nn_dims *input_2_dims,
                                       bool *output,
                                       const cmsis_nn_dims *output_dims);

/**
 * @brief Boolean ANY reduction over selected NHWC axes.
 * @param[in] input Valid one-byte C bool objects (0/1 on Arm).
 * @param[in] input_dims Nonnegative input shape, left-padded with ones to NHWC.
 * @param[in] axis_dims Binary axis mask: 1 reduces the axis, 0 preserves it.
 * @param[out] output Nonoverlapping Boolean result with capacity for output_dims.
 * @param[in] output_dims Input dimensions with each reduced axis replaced by one.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR without writes for null
 *         arguments, invalid shapes/masks or nonempty input/output counts above INT32_MAX.
 * @details Empty reductions produce false; empty outputs write nothing. All pointers
 *          must be nonnull even for empty tensors. A zero mask copies input to output.
 *          The caller normalizes axis lists (including negative/duplicate axes) to the
 *          mask. Reduced dimensions stay one in output_dims for both keep_dims modes;
 *          removing those dimensions changes metadata only, not flat output order.
 *          Caller owns buffer capacity, valid bool objects and nonoverlap, including
 *          dimension structures. No scratch or quantization; generic, DSP and MVE supported.
 */
arm_cmsis_nn_status arm_reduce_any_bool(const bool *input,
                                        const cmsis_nn_dims *input_dims,
                                        const cmsis_nn_dims *axis_dims,
                                        bool *output,
                                        const cmsis_nn_dims *output_dims);

/**
 * @brief Boolean ALL reduction over selected NHWC axes.
 * @param[in] input Valid one-byte C bool objects (0/1 on Arm).
 * @param[in] input_dims Nonnegative input shape, left-padded with ones to NHWC.
 * @param[in] axis_dims Binary axis mask: 1 reduces the axis, 0 preserves it.
 * @param[out] output Nonoverlapping Boolean result with capacity for output_dims.
 * @param[in] output_dims Input dimensions with each reduced axis replaced by one.
 * @return ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR without writes for null
 *         arguments, invalid shapes/masks or nonempty input/output counts above INT32_MAX.
 * @details Empty reductions produce true; empty outputs write nothing. All pointers
 *          must be nonnull even for empty tensors. A zero mask copies input to output.
 *          The caller normalizes axis lists (including negative/duplicate axes) to the
 *          mask. Reduced dimensions stay one in output_dims for both keep_dims modes;
 *          removing those dimensions changes metadata only, not flat output order.
 *          Caller owns buffer capacity, valid bool objects and nonoverlap, including
 *          dimension structures. No scratch or quantization; generic, DSP and MVE supported.
 */
arm_cmsis_nn_status arm_reduce_all_bool(const bool *input,
                                        const cmsis_nn_dims *input_dims,
                                        const cmsis_nn_dims *axis_dims,
                                        bool *output,
                                        const cmsis_nn_dims *output_dims);

/**
 * @brief s8 elementwise comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                    most 23. The scale 1 << left_shift is itself representable up to 30. Not validated
 *                                    by the kernel.
 * @param[in]   operation             Comparison operation to perform
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape. @p ctx is unused and may be NULL.
 */
arm_cmsis_nn_status arm_comparison_s8(const cmsis_nn_context *ctx,
                                      const int8_t *input_1_data,
                                      const cmsis_nn_dims *input_1_dims,
                                      const int8_t *input_2_data,
                                      const cmsis_nn_dims *input_2_dims,
                                      bool *output_data,
                                      const cmsis_nn_dims *output_dims,
                                      const int32_t input_1_offset,
                                      const int32_t input_1_mult,
                                      const int32_t input_1_shift,
                                      const int32_t input_2_offset,
                                      const int32_t input_2_mult,
                                      const int32_t input_2_shift,
                                      const int32_t left_shift,
                                      arm_nn_compare_operation operation);

/**
 * @brief s16 elementwise comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                    left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                    left_shift is itself representable up to 30. Not validated by the kernel.
 * @param[in]   operation             Comparison operation to perform
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a dimension is
 *             not positive, the two input shapes are not broadcast-compatible, or the output shape is not
 *             their broadcast shape. @p ctx is unused and may be NULL.
 */
arm_cmsis_nn_status arm_comparison_s16(const cmsis_nn_context *ctx,
                                       const int16_t *input_1_data,
                                       const cmsis_nn_dims *input_1_dims,
                                       const int16_t *input_2_data,
                                       const cmsis_nn_dims *input_2_dims,
                                       bool *output_data,
                                       const cmsis_nn_dims *output_dims,
                                       const int32_t input_1_offset,
                                       const int32_t input_1_mult,
                                       const int32_t input_1_shift,
                                       const int32_t input_2_offset,
                                       const int32_t input_2_mult,
                                       const int32_t input_2_shift,
                                       const int32_t left_shift,
                                       arm_nn_compare_operation operation);

/**
 * @brief s8 elementwise equality comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                    most 23. The scale 1 << left_shift is itself representable up to 30. Not validated
 *                                    by the kernel.
 *
 * @return     As arm_comparison_s8(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_equal_s8(const cmsis_nn_context *ctx,
                                 const int8_t *input_1_data,
                                 const cmsis_nn_dims *input_1_dims,
                                 const int8_t *input_2_data,
                                 const cmsis_nn_dims *input_2_dims,
                                 bool *output_data,
                                 const cmsis_nn_dims *output_dims,
                                 const int32_t input_1_offset,
                                 const int32_t input_1_mult,
                                 const int32_t input_1_shift,
                                 const int32_t input_2_offset,
                                 const int32_t input_2_mult,
                                 const int32_t input_2_shift,
                                 const int32_t left_shift);

/**
 * @brief s8 elementwise inequality comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                    most 23. The scale 1 << left_shift is itself representable up to 30. Not validated
 *                                    by the kernel.
 *
 * @return     As arm_comparison_s8(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_not_equal_s8(const cmsis_nn_context *ctx,
                                     const int8_t *input_1_data,
                                     const cmsis_nn_dims *input_1_dims,
                                     const int8_t *input_2_data,
                                     const cmsis_nn_dims *input_2_dims,
                                     bool *output_data,
                                     const cmsis_nn_dims *output_dims,
                                     const int32_t input_1_offset,
                                     const int32_t input_1_mult,
                                     const int32_t input_1_shift,
                                     const int32_t input_2_offset,
                                     const int32_t input_2_mult,
                                     const int32_t input_2_shift,
                                     const int32_t left_shift);

/**
 * @brief s8 elementwise greater-than comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                    most 23. The scale 1 << left_shift is itself representable up to 30. Not validated
 *                                    by the kernel.
 *
 * @return     As arm_comparison_s8(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_greater_s8(const cmsis_nn_context *ctx,
                                   const int8_t *input_1_data,
                                   const cmsis_nn_dims *input_1_dims,
                                   const int8_t *input_2_data,
                                   const cmsis_nn_dims *input_2_dims,
                                   bool *output_data,
                                   const cmsis_nn_dims *output_dims,
                                   const int32_t input_1_offset,
                                   const int32_t input_1_mult,
                                   const int32_t input_1_shift,
                                   const int32_t input_2_offset,
                                   const int32_t input_2_mult,
                                   const int32_t input_2_shift,
                                   const int32_t left_shift);

/**
 * @brief s8 elementwise greater-or-equal comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                    most 23. The scale 1 << left_shift is itself representable up to 30. Not validated
 *                                    by the kernel.
 *
 * @return     As arm_comparison_s8(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_greater_equal_s8(const cmsis_nn_context *ctx,
                                         const int8_t *input_1_data,
                                         const cmsis_nn_dims *input_1_dims,
                                         const int8_t *input_2_data,
                                         const cmsis_nn_dims *input_2_dims,
                                         bool *output_data,
                                         const cmsis_nn_dims *output_dims,
                                         const int32_t input_1_offset,
                                         const int32_t input_1_mult,
                                         const int32_t input_1_shift,
                                         const int32_t input_2_offset,
                                         const int32_t input_2_mult,
                                         const int32_t input_2_shift,
                                         const int32_t left_shift);

/**
 * @brief s8 elementwise less-than comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                    most 23. The scale 1 << left_shift is itself representable up to 30. Not validated
 *                                    by the kernel.
 *
 * @return     As arm_comparison_s8(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_less_s8(const cmsis_nn_context *ctx,
                                const int8_t *input_1_data,
                                const cmsis_nn_dims *input_1_dims,
                                const int8_t *input_2_data,
                                const cmsis_nn_dims *input_2_dims,
                                bool *output_data,
                                const cmsis_nn_dims *output_dims,
                                const int32_t input_1_offset,
                                const int32_t input_1_mult,
                                const int32_t input_1_shift,
                                const int32_t input_2_offset,
                                const int32_t input_2_mult,
                                const int32_t input_2_shift,
                                const int32_t left_shift);

/**
 * @brief s8 elementwise less-or-equal comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int8 inputs and zero-points the widest operand is 255, so left_shift is at
 *                                    most 23. The scale 1 << left_shift is itself representable up to 30. Not validated
 *                                    by the kernel.
 *
 * @return     As arm_comparison_s8(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_less_equal_s8(const cmsis_nn_context *ctx,
                                      const int8_t *input_1_data,
                                      const cmsis_nn_dims *input_1_dims,
                                      const int8_t *input_2_data,
                                      const cmsis_nn_dims *input_2_dims,
                                      bool *output_data,
                                      const cmsis_nn_dims *output_dims,
                                      const int32_t input_1_offset,
                                      const int32_t input_1_mult,
                                      const int32_t input_1_shift,
                                      const int32_t input_2_offset,
                                      const int32_t input_2_mult,
                                      const int32_t input_2_shift,
                                      const int32_t left_shift);

/**
 * @brief s16 elementwise equality comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                    left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                    left_shift is itself representable up to 30. Not validated by the kernel.
 *
 * @return     As arm_comparison_s16(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_equal_s16(const cmsis_nn_context *ctx,
                                  const int16_t *input_1_data,
                                  const cmsis_nn_dims *input_1_dims,
                                  const int16_t *input_2_data,
                                  const cmsis_nn_dims *input_2_dims,
                                  bool *output_data,
                                  const cmsis_nn_dims *output_dims,
                                  const int32_t input_1_offset,
                                  const int32_t input_1_mult,
                                  const int32_t input_1_shift,
                                  const int32_t input_2_offset,
                                  const int32_t input_2_mult,
                                  const int32_t input_2_shift,
                                  const int32_t left_shift);

/**
 * @brief s16 elementwise inequality comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                    left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                    left_shift is itself representable up to 30. Not validated by the kernel.
 *
 * @return     As arm_comparison_s16(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_not_equal_s16(const cmsis_nn_context *ctx,
                                      const int16_t *input_1_data,
                                      const cmsis_nn_dims *input_1_dims,
                                      const int16_t *input_2_data,
                                      const cmsis_nn_dims *input_2_dims,
                                      bool *output_data,
                                      const cmsis_nn_dims *output_dims,
                                      const int32_t input_1_offset,
                                      const int32_t input_1_mult,
                                      const int32_t input_1_shift,
                                      const int32_t input_2_offset,
                                      const int32_t input_2_mult,
                                      const int32_t input_2_shift,
                                      const int32_t left_shift);

/**
 * @brief s16 elementwise greater-than comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                    left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                    left_shift is itself representable up to 30. Not validated by the kernel.
 *
 * @return     As arm_comparison_s16(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_greater_s16(const cmsis_nn_context *ctx,
                                    const int16_t *input_1_data,
                                    const cmsis_nn_dims *input_1_dims,
                                    const int16_t *input_2_data,
                                    const cmsis_nn_dims *input_2_dims,
                                    bool *output_data,
                                    const cmsis_nn_dims *output_dims,
                                    const int32_t input_1_offset,
                                    const int32_t input_1_mult,
                                    const int32_t input_1_shift,
                                    const int32_t input_2_offset,
                                    const int32_t input_2_mult,
                                    const int32_t input_2_shift,
                                    const int32_t left_shift);

/**
 * @brief s16 elementwise greater-or-equal comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                    left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                    left_shift is itself representable up to 30. Not validated by the kernel.
 *
 * @return     As arm_comparison_s16(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_greater_equal_s16(const cmsis_nn_context *ctx,
                                          const int16_t *input_1_data,
                                          const cmsis_nn_dims *input_1_dims,
                                          const int16_t *input_2_data,
                                          const cmsis_nn_dims *input_2_dims,
                                          bool *output_data,
                                          const cmsis_nn_dims *output_dims,
                                          const int32_t input_1_offset,
                                          const int32_t input_1_mult,
                                          const int32_t input_1_shift,
                                          const int32_t input_2_offset,
                                          const int32_t input_2_mult,
                                          const int32_t input_2_shift,
                                          const int32_t left_shift);

/**
 * @brief s16 elementwise less-than comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                    left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                    left_shift is itself representable up to 30. Not validated by the kernel.
 *
 * @return     As arm_comparison_s16(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_less_s16(const cmsis_nn_context *ctx,
                                 const int16_t *input_1_data,
                                 const cmsis_nn_dims *input_1_dims,
                                 const int16_t *input_2_data,
                                 const cmsis_nn_dims *input_2_dims,
                                 bool *output_data,
                                 const cmsis_nn_dims *output_dims,
                                 const int32_t input_1_offset,
                                 const int32_t input_1_mult,
                                 const int32_t input_1_shift,
                                 const int32_t input_2_offset,
                                 const int32_t input_2_mult,
                                 const int32_t input_2_shift,
                                 const int32_t left_shift);

/**
 * @brief s16 elementwise less-or-equal comparison with support for broadcasting.
 *
 * @param[in]   ctx                   Unused; may be NULL.
 * @param[in]   input_1_data          Pointer to input1 tensor
 * @param[in]   input_1_dims          Input1 tensor dimensions
 * @param[in]   input_2_data          Pointer to input2 tensor
 * @param[in]   input_2_dims          Input2 tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor (bool values)
 * @param[in]   output_dims           Output tensor dimensions
 * @param[in]   input_1_offset        Zero-point for input1 tensor
 * @param[in]   input_1_mult          Multiplier for input1 tensor
 * @param[in]   input_1_shift         Shift for input1 tensor
 * @param[in]   input_2_offset        Zero-point for input2 tensor
 * @param[in]   input_2_mult          Multiplier for input2 tensor
 * @param[in]   input_2_shift         Shift for input2 tensor
 * @param[in]   left_shift            Common left shift prior to requantization.
 *                                    Bound: the kernel evaluates (value + offset) << left_shift in int32; with full-
 *                                    range int16 inputs and a zero zero-point the widest operand is 32768, so
 *                                    left_shift is at most 16, and a non-zero zero-point lowers it. The scale 1 <<
 *                                    left_shift is itself representable up to 30. Not validated by the kernel.
 *
 * @return     As arm_comparison_s16(): ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR for invalid arguments.
 */
arm_cmsis_nn_status arm_less_equal_s16(const cmsis_nn_context *ctx,
                                       const int16_t *input_1_data,
                                       const cmsis_nn_dims *input_1_dims,
                                       const int16_t *input_2_data,
                                       const cmsis_nn_dims *input_2_dims,
                                       bool *output_data,
                                       const cmsis_nn_dims *output_dims,
                                       const int32_t input_1_offset,
                                       const int32_t input_1_mult,
                                       const int32_t input_1_shift,
                                       const int32_t input_2_offset,
                                       const int32_t input_2_mult,
                                       const int32_t input_2_shift,
                                       const int32_t left_shift);

/**
 * @defgroup Acti Activation Functions
 *
 * Perform activation layers, including ReLU (Rectified Linear Unit),
 * sigmoid and tanh
 *
 */

/**
 * @brief Q7 RELU function
 * @param[in,out]   data        pointer to input
 * @param[in]       size        number of elements
 */
void arm_relu_q7(int8_t *data, uint16_t size);

/**
 * @brief Q7 RELU6 function
 * @param[in,out]   data        pointer to input
 * @param[in]       size        number of elements
 */
void arm_relu6_q7(int8_t *data, uint16_t size);

/**
 * @brief Q15 RELU function
 * @param[in,out]   data        pointer to input
 * @param[in]       size        number of elements
 */
void arm_relu_q15(int16_t *data, uint16_t size);

/**
 * @brief S8 clamp function
 * @param[in] input             Pointer to input
 * @param[in] act_min           Minimum value to clamp to
 * @param[in] act_max           Maximum value to clamp to
 * @param[out] output           Pointer to output
 * @param[in] output_size       Number of elements in the tensor
 * @return    The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details This function clamps each element in the input tensor to the range.
 * This can be useful for activations such as relu(0, 6), relu(-1,1), etc.
 */
arm_cmsis_nn_status arm_clamp_s8(const int8_t *input,
                                 const int8_t act_min,
                                 const int8_t act_max,
                                 int8_t *output,
                                 const int32_t output_size);

/**
 * @brief S16 clamp function
 * @param[in] input             Pointer to input
 * @param[in] act_min           Minimum value to clamp to
 * @param[in] act_max           Maximum value to clamp to
 * @param[out] output           Pointer to output
 * @param[in] output_size       Number of elements in the tensor
 * @return    The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details This function clamps each element in the input tensor to the range.
 * This can be useful for activations such as relu(0, 6), relu(-1,1), etc.
 */
arm_cmsis_nn_status arm_clamp_s16(const int16_t *input,
                                  const int16_t act_min,
                                  const int16_t act_max,
                                  int16_t *output,
                                  const int32_t output_size);

/**
 * @brief S8 ReLU activation function
 * lower and upper bounds are quantized representations of 0 and 127
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier           Output multiplier
 * @param[in]      output_shift                Output shift
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the tensor
 * @return         The function returns ARM_MATH_SUCCESS
 */
arm_cmsis_nn_status arm_relu_s8(const int8_t *input,
                                const int32_t input_offset,
                                const int32_t output_offset,
                                const int32_t output_multiplier,
                                const int32_t output_shift,
                                int8_t *output,
                                const int32_t output_size);

/**
 * @brief S8 ReLU activation function (generic version)
 * This generic version allows to set custom lower and upper bounds to implement ReLU6, etc.
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier           Output multiplier
 * @param[in]      output_shift                Output shift
 * @param[in]      act_min                     Minimum value to clamp the output to
 * @param[in]      act_max                     Maximum value to clamp the output to
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the tensor
 * @return         The function returns ARM_MATH_SUCCESS
 */
arm_cmsis_nn_status arm_relu_generic_s8(const int8_t *input,
                                        const int32_t input_offset,
                                        const int32_t output_offset,
                                        const int32_t output_multiplier,
                                        const int32_t output_shift,
                                        const int32_t act_min,
                                        const int32_t act_max,
                                        int8_t *output,
                                        const int32_t output_size);

/**
 * @brief S16 ReLU activation function
 * lower and upper bounds are quantized representations of 0 and 32767
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier           Output multiplier
 * @param[in]      output_shift                Output shift
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the tensor
 * @return         The function returns ARM_MATH_SUCCESS
 */
arm_cmsis_nn_status arm_relu_s16(const int16_t *input,
                                 const int32_t input_offset,
                                 const int32_t output_offset,
                                 const int32_t output_multiplier,
                                 const int32_t output_shift,
                                 int16_t *output,
                                 const int32_t output_size);

/**
 * @brief S16 ReLU activation function (generic version)
 * This generic version allows to set custom lower and upper bounds to implement ReLU6, etc.
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier           Output multiplier
 * @param[in]      output_shift                Output shift
 * @param[in]      act_min                     Minimum value to clamp the output to
 * @param[in]      act_max                     Maximum value to clamp the output to
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the tensor
 * @return         The function returns ARM_MATH_SUCCESS
 */
arm_cmsis_nn_status arm_relu_generic_s16(const int16_t *input,
                                         const int32_t input_offset,
                                         const int32_t output_offset,
                                         const int32_t output_multiplier,
                                         const int32_t output_shift,
                                         const int32_t act_min,
                                         const int32_t act_max,
                                         int16_t *output,
                                         const int32_t output_size);

/**
 * @brief S8 Leaky ReLU activation function
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier_alpha     Output multiplier for the alpha parameter
 * @param[in]      output_shift_alpha          Output shift for the alpha parameter
 * @param[in]      output_multiplier_identity  Output multiplier for the identity parameter
 * @param[in]      output_shift_identity       Output shift for the identity parameter
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the tensor
 * @return         The function returns ARM_MATH_SUCCESS
 *
 */
arm_cmsis_nn_status arm_leaky_relu_s8(const int8_t *input,
                                      const int32_t input_offset,
                                      const int32_t output_offset,
                                      const int32_t output_multiplier_alpha,
                                      const int32_t output_shift_alpha,
                                      const int32_t output_multiplier_identity,
                                      const int32_t output_shift_identity,
                                      int8_t *output,
                                      const int32_t output_size);

/**
 * @brief S16 Leaky ReLU activation function
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier_alpha     Output multiplier for the alpha parameter
 * @param[in]      output_shift_alpha          Output shift for the alpha parameter
 * @param[in]      output_multiplier_identity  Output multiplier for the identity parameter
 * @param[in]      output_shift_identity       Output shift for the identity parameter
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the input tensor
 * @return         The function returns ARM_MATH_SUCCESS
 *
 */
arm_cmsis_nn_status arm_leaky_relu_s16(const int16_t *input,
                                       const int32_t input_offset,
                                       const int32_t output_offset,
                                       const int32_t output_multiplier_alpha,
                                       const int32_t output_shift_alpha,
                                       const int32_t output_multiplier_identity,
                                       const int32_t output_shift_identity,
                                       int16_t *output,
                                       const int32_t output_size);

/**
 * @brief Logistic activation function for s16
 * @param[in]  input              Pointer to the input tensor
 * @param[out] output             Pointer to the output tensor
 * @param[in]  input_size         Number of elements in the input tensor
 * @param[in]  input_multiplier   Input quantization multiplier
 * @param[in]  input_left_shift   Input quantization shift within the range [0, 31]
 * @return                        The function returns
 *                                    <code>ARM_CMSIS_NN_ARG_ERROR</code> Argument error check failed
 *                                    <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 */
arm_cmsis_nn_status arm_logistic_s16(const int16_t *input,
                                     int16_t *output,
                                     const int32_t input_size,
                                     int32_t input_multiplier,
                                     int32_t input_left_shift);

/**
 * @brief Tanh activation function for s16
 * @param[in]  input              Pointer to the input tensor
 * @param[out] output             Pointer to the output tensor
 * @param[in]  input_size         Number of elements in the input tensor
 * @param[in]  input_multiplier   Input quantization multiplier
 * @param[in]  input_left_shift   Input quantization shift within the range [0, 31]
 * @return                        The function returns
 *                                    <code>ARM_CMSIS_NN_ARG_ERROR</code> Argument error check failed
 *                                    <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 */
arm_cmsis_nn_status arm_tanh_s16(const int16_t *input,
                                 int16_t *output,
                                 const int32_t input_size,
                                 int32_t input_multiplier,
                                 int32_t input_left_shift);

/**
 * @brief s16 neural network activation function using direct table look-up
 * @param[in]       input       pointer to input data
 * @param[out]      output      pointer to output
 * @param[in]       size        number of elements
 * @param[in]       left_shift  bit-width of the integer part, assumed to be smaller than 3.
 * @param[in]       type        type of activation functions
 * @return                      The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details Supported framework: TensorFlow Lite for Microcontrollers.
 * This activation function must be bit precise congruent with the corresponding TFLM tanh and sigmoid activation
 * functions
 */
arm_cmsis_nn_status arm_nn_activation_s16(const int16_t *input,
                                          int16_t *output,
                                          const int32_t size,
                                          const int32_t left_shift,
                                          const arm_nn_activation_type type);

/**
 * @brief S8 Hard-Swish activation function (compatibility version)
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier_fp        Output multiplier in fixed point format
 * @param[in]      output_multiplier_exp       Exponent for output multiplier
 * @param[in]      relu_multiplier_fp          ReLU6 multiplier in fixed point format
 * @param[in]      relu_multiplier_exp         Exponent for ReLU6 multiplier
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the tensor
 * @return         ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR if output_multiplier_exp is positive.
 *
 * @details This version is compatible with TFLite implementation of Hard-Swish.
 * hires_input_scale = (1.0 / 128.0) * float(input_scale)
 * relu_scale = 3.0 / 32768.0
 * out_mul_real = hires_input_scale / float(output_scale)
 * relu_mul_real = hires_input_scale / relu_scale
 * output_multiplier_fp, output_multiplier_exp = to_q15_exp(out_mul_real)
 * relu_multiplier_fp, relu_multiplier_exp = to_q15_exp(relu_mul_real)
 * Here to_q15_exp quantizes to Q31 with a frexp exponent, then rounds and saturates the Q31 multiplier to Q15.
 * For input_scale = output_scale = 0.125, the output pair is (16384, -6) and the ReLU pair is (21845, 4).
 */
arm_cmsis_nn_status arm_hard_swish_compat_s8(const int8_t *input,
                                             const int32_t input_offset,
                                             const int32_t output_offset,
                                             const int32_t output_multiplier_fp,
                                             const int32_t output_multiplier_exp,
                                             const int32_t relu_multiplier_fp,
                                             const int32_t relu_multiplier_exp,
                                             int8_t *output,
                                             const int32_t output_size);

/**
 * @brief S8 Hard-Swish activation function (precise version)
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier           Output multiplier
 * @param[in]      output_shift                Output shift
 * @param[in]      relu_q3                     ReLU6 Q3 value
 * @param[in]      relu_q6                     ReLU6 Q6 value
 * @param[in]      prescale                    Prescale to apply to input
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the tensor
 * @return         The function returns ARM_MATH_SUCCESS
 *
 * @details This version uses int32_t for intermediate computations to provide better accuracy.
 * relu_q3, relu_q6 = round(3 / input_scale), round(6 / input_scale)
 * prescale = min value to multiply input by to avoid overflow in intermediate computations
 * M = ((input_scale**2) / (6.0 * output_scale)) * (1 << prescale)
 * output_multiplier, output_shift = quantize_multiplier(M)
 */
arm_cmsis_nn_status arm_hard_swish_precise_s8(const int8_t *input,
                                              const int32_t input_offset,
                                              const int32_t output_offset,
                                              const int32_t output_multiplier,
                                              const int32_t output_shift,
                                              const int32_t relu_q3,
                                              const int32_t relu_q6,
                                              const int32_t prescale,
                                              int8_t *output,
                                              const int32_t output_size);

/**
 * @brief S16 Hard-Swish activation function (precise version)
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier           Output multiplier
 * @param[in]      output_shift                Output shift
 * @param[in]      relu_q3                     ReLU6 Q3 value
 * @param[in]      relu_q6                     ReLU6 Q6 value
 * @param[in]      prescale                    Prescale to apply to input
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      output_size                 Number of elements in the tensor
 * @return         The function returns ARM_MATH_SUCCESS
 *
 * @details This version uses int32_t for intermediate computations to provide better accuracy.
 * relu_q3, relu_q6 = round(3 / input_scale), round(6 / input_scale)
 * prescale = min value to multiply input by to avoid overflow in intermediate computations
 * M = ((input_scale**2) / (6.0 * output_scale)) * (1 << prescale)
 * output_multiplier, output_shift = quantize_multiplier(M)
 */
arm_cmsis_nn_status arm_hard_swish_precise_s16(const int16_t *input,
                                               const int32_t input_offset,
                                               const int32_t output_offset,
                                               const int32_t output_multiplier,
                                               const int32_t output_shift,
                                               const int32_t relu_q3,
                                               const int32_t relu_q6,
                                               const int32_t prescale,
                                               int16_t *output,
                                               const int32_t output_size);

/**
 * @brief S8 PReLU activation function
 *
 * @param[in]      input_dims                  Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      alpha_dims                  Alpha tensor dimensions. Format: [N, H, W, C]
 * @param[in]      alpha                       Pointer to the alpha buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      alpha_offset                Alpha tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier_identity         Output multiplier 1
 * @param[in]      output_shift_identity              Output shift 1
 * @param[in]      output_multiplier_alpha         Output multiplier 2
 * @param[in]      output_shift_alpha              Output shift 2
 * @param[in]      output_dims                 Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output                      Pointer to the output buffer
 * @return         ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a
 *                 dimension is not positive, alpha does not broadcast into the input, or the output
 *                 dimensions do not match the input dimensions.
 */
arm_cmsis_nn_status arm_prelu_s8(const cmsis_nn_dims *input_dims,
                                 const int8_t *input,
                                 const cmsis_nn_dims *alpha_dims,
                                 const int8_t *alpha,
                                 const int32_t input_offset,
                                 const int32_t alpha_offset,
                                 const int32_t output_offset,
                                 const int32_t output_multiplier_identity,
                                 const int32_t output_shift_identity,
                                 const int32_t output_multiplier_alpha,
                                 const int32_t output_shift_alpha,
                                 const cmsis_nn_dims *output_dims,
                                 int8_t *output);

/**
 * @brief Elementwise S8 PReLU activation function
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      alpha                       Pointer to the alpha buffer (same shape as input)
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      alpha_offset                Alpha tensor zero offset
 * @param[in]      out_offset                  Output tensor zero offset
 * @param[in]      output_multiplier_identity         Output multiplier when input >= 0
 * @param[in]      output_shift_identity              Output shift when input >= 0
 * @param[in]      output_multiplier_alpha         Output multiplier when input < 0
 * @param[in]      output_shift_alpha              Output shift when input < 0
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      block_size                  Number of elements to process
 * @return         The function returns ARM_MATH_SUCCESS
 */
arm_cmsis_nn_status arm_elementwise_prelu_s8(const int8_t *input,
                                             const int8_t *alpha,
                                             const int32_t input_offset,
                                             const int32_t alpha_offset,
                                             const int32_t out_offset,
                                             const int32_t output_multiplier_identity,
                                             const int32_t output_shift_identity,
                                             const int32_t output_multiplier_alpha,
                                             const int32_t output_shift_alpha,
                                             int8_t *output,
                                             const int32_t block_size);

/**
 * @brief Scalar S8 PReLU activation function
 *
 * @param[in]      scalar_vect                 Pointer to the scalar buffer (single value)
 * @param[in]      non_scalar_vect             Pointer to the non-scalar buffer
 * @param[in]      scalar_is_input             True if the scalar buffer holds the input value, false if it holds alpha
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      alpha_offset                Alpha tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier_identity         Output multiplier when input >= 0
 * @param[in]      output_shift_identity              Output shift when input >= 0
 * @param[in]      output_multiplier_alpha         Output multiplier when input < 0
 * @param[in]      output_shift_alpha              Output shift when input < 0
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      block_size                  Number of elements to process when the non-scalar vector is used
 * @return         The function returns ARM_MATH_SUCCESS
 */
arm_cmsis_nn_status arm_prelu_scalar_s8(const int8_t *scalar_vect,
                                        const int8_t *non_scalar_vect,
                                        const bool scalar_is_input,
                                        const int32_t input_offset,
                                        const int32_t alpha_offset,
                                        const int32_t output_offset,
                                        const int32_t output_multiplier_identity,
                                        const int32_t output_shift_identity,
                                        const int32_t output_multiplier_alpha,
                                        const int32_t output_shift_alpha,
                                        int8_t *output,
                                        const int32_t block_size);

/**
 * @brief S16 PReLU activation function
 *
 * @param[in]      input_dims                  Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      alpha_dims                  Alpha tensor dimensions. Format: [N, H, W, C]
 * @param[in]      alpha                       Pointer to the alpha buffer
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      alpha_offset                Alpha tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier_identity  Output multiplier when input >= 0
 * @param[in]      output_shift_identity       Output shift when input >= 0
 * @param[in]      output_multiplier_alpha     Output multiplier when input < 0
 * @param[in]      output_shift_alpha          Output shift when input < 0
 * @param[in]      output_dims                 Output tensor dimensions. Format: [N, H, W, C_OUT]
 * @param[out]     output                      Pointer to the output buffer
 * @return         ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR when a pointer is NULL, a
 *                 dimension is not positive, alpha does not broadcast into the input, or the output
 *                 dimensions do not match the input dimensions.
 */
arm_cmsis_nn_status arm_prelu_s16(const cmsis_nn_dims *input_dims,
                                  const int16_t *input,
                                  const cmsis_nn_dims *alpha_dims,
                                  const int16_t *alpha,
                                  const int32_t input_offset,
                                  const int32_t alpha_offset,
                                  const int32_t output_offset,
                                  const int32_t output_multiplier_identity,
                                  const int32_t output_shift_identity,
                                  const int32_t output_multiplier_alpha,
                                  const int32_t output_shift_alpha,
                                  const cmsis_nn_dims *output_dims,
                                  int16_t *output);

/**
 * @brief Elementwise S16 PReLU activation function
 *
 * @param[in]      input                       Pointer to the input buffer
 * @param[in]      alpha                       Pointer to the alpha buffer (same shape as input)
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      alpha_offset                Alpha tensor zero offset
 * @param[in]      out_offset                  Output tensor zero offset
 * @param[in]      output_multiplier_identity  Output multiplier when input >= 0
 * @param[in]      output_shift_identity       Output shift when input >= 0
 * @param[in]      output_multiplier_alpha     Output multiplier when input < 0
 * @param[in]      output_shift_alpha          Output shift when input < 0
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      block_size                  Number of elements to process
 * @return         ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_elementwise_prelu_s16(const int16_t *input,
                                              const int16_t *alpha,
                                              const int32_t input_offset,
                                              const int32_t alpha_offset,
                                              const int32_t out_offset,
                                              const int32_t output_multiplier_identity,
                                              const int32_t output_shift_identity,
                                              const int32_t output_multiplier_alpha,
                                              const int32_t output_shift_alpha,
                                              int16_t *output,
                                              const int32_t block_size);

/**
 * @brief Scalar S16 PReLU activation function
 *
 * @param[in]      scalar_vect                 Pointer to the scalar buffer (single value)
 * @param[in]      non_scalar_vect             Pointer to the non-scalar buffer
 * @param[in]      scalar_is_input             True if the scalar buffer holds the input value, false if it holds alpha
 * @param[in]      input_offset                Input tensor zero offset
 * @param[in]      alpha_offset                Alpha tensor zero offset
 * @param[in]      output_offset               Output tensor zero offset
 * @param[in]      output_multiplier_identity  Output multiplier when input >= 0
 * @param[in]      output_shift_identity       Output shift when input >= 0
 * @param[in]      output_multiplier_alpha     Output multiplier when input < 0
 * @param[in]      output_shift_alpha          Output shift when input < 0
 * @param[out]     output                      Pointer to the output buffer
 * @param[in]      block_size                  Number of elements to process when the non-scalar vector is used
 * @return         ARM_CMSIS_NN_SUCCESS
 */
arm_cmsis_nn_status arm_prelu_scalar_s16(const int16_t *scalar_vect,
                                         const int16_t *non_scalar_vect,
                                         const bool scalar_is_input,
                                         const int32_t input_offset,
                                         const int32_t alpha_offset,
                                         const int32_t output_offset,
                                         const int32_t output_multiplier_identity,
                                         const int32_t output_shift_identity,
                                         const int32_t output_multiplier_alpha,
                                         const int32_t output_shift_alpha,
                                         int16_t *output,
                                         const int32_t block_size);

/**
 * @defgroup Pooling Pooling Functions
 *
 * Perform max and average pooling operations
 *
 */

/**
 * @brief s8 average pooling function.
 *
 * @param[in, out] ctx          Function context. Size ctx->buf with arm_avgpool_s8_get_buffer_size(output_dims->w,
 *                              input_dims->c). Note that it takes the output width and the input channel count rather
 *                              than a cmsis_nn_dims. arm_avgpool_s8_get_buffer_size_dsp() and
 *                              arm_avgpool_s8_get_buffer_size_mve() size the same buffer for a specific target. It
 *                              returns 0 where no buffer is needed, in which case ctx->buf may be NULL.
 *                              The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      pool_params  Pooling parameters
 * @param[in]      input_dims   Input (activation) tensor dimensions. Format: [H, W, C_IN]
 * @param[in]      input_data   Input (activation) data pointer. Data type: int8
 * @param[in]      filter_dims  Filter tensor dimensions. Format: [H, W]
 *                              Argument N and C are not used.
 * @param[in]      output_dims  Output tensor dimensions. Format: [H, W, C_OUT]
 *                              Argument N is not used.
 *                              C_OUT equals C_IN.
 * @param[out]     output_data Output data pointer. Data type: int8
 *
 * @return                        The function returns
 *                                    <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation, including an output with
 *                                    no rows or no columns (an extent of 0 or less), which writes nothing and does
 *                                    not use ctx
 *                                    <code>ARM_CMSIS_NN_ARG_ERROR</code> - In case of invalid arguments, including a
 *                                    negative channel count, a pooling window that does not overlap the input,
 *                                    window positions (output index times stride minus padding, including one
 *                                    stride past the last window, plus the filter extent, and input size minus
 *                                    position) that do not fit in an int32_t, or,
 *                                    on builds without MVE, a NULL ctx, or a NULL ctx->buf where the sizer asks for
 *                                    a buffer. Nothing is written to output_data then.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_avgpool_s8(const cmsis_nn_context *ctx,
                                   const cmsis_nn_pool_params *pool_params,
                                   const cmsis_nn_dims *input_dims,
                                   const int8_t *input_data,
                                   const cmsis_nn_dims *filter_dims,
                                   const cmsis_nn_dims *output_dims,
                                   int8_t *output_data);

/**
 * @brief Get the required buffer size for S8 average pooling function
 * @param[in]       dim_dst_width         output tensor dimension
 * @param[in]       ch_src                number of input tensor channels
 * @return          The function returns required buffer size in bytes, or -1 if ch_src is negative or the required
 *                  size would not fit in an int32_t
 *
 * @details    Unlike the fully connected and SVDF families, it is the DSP leg that carries a byte count here: for a
 *             valid (non-negative, in-range) ch_src this returns ch_src * sizeof(int32_t) on builds with the DSP
 *             extension but no MVE, and 0 on builds with MVE and on plain-C builds. For an invalid ch_src it
 *             returns -1 on every build target. arm_avgpool_s8() depends on that sentinel being non-zero, since it
 *             reads a non-zero size as "ctx->buf is required" before touching the accumulator buffer.
 */
int32_t arm_avgpool_s8_get_buffer_size(const int dim_dst_width, const int ch_src);

/**
 * @brief Get the required buffer size for S8 average pooling function for processors with DSP extension.
 * @copydetails arm_avgpool_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_avgpool_s8_get_buffer_size().
 * @note       This is the leg that computes a byte count, so it also validates ch_src like the top-level
 *             dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_avgpool_s8_get_buffer_size_dsp(const int dim_dst_width, const int ch_src);

/**
 * @brief Get the required buffer size for S8 average pooling function for Arm(R) Helium Architecture case.
 * @copydetails arm_avgpool_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_avgpool_s8_get_buffer_size().
 * @note       This variant needs no buffer, so it returns 0 for every in-range shape. It still validates ch_src
 *             like the top-level dispatcher and the DSP leg, returning -1 for a negative ch_src or one whose byte
 *             count would not fit in an int32_t, so all three entry points answer an out-of-range shape alike.
 *
 */
int32_t arm_avgpool_s8_get_buffer_size_mve(const int dim_dst_width, const int ch_src);

/**
 * @brief s16 average pooling function.
 *
 * @param[in, out] ctx          Function context. Size ctx->buf with arm_avgpool_s16_get_buffer_size(output_dims->w,
 *                              input_dims->c). Note that it takes the output width and the input channel count rather
 *                              than a cmsis_nn_dims. arm_avgpool_s16_get_buffer_size_dsp() and
 *                              arm_avgpool_s16_get_buffer_size_mve() size the same buffer for a specific target. It
 *                              returns 0 where no buffer is needed, in which case ctx->buf may be NULL.
 *                              The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]      pool_params  Pooling parameters
 * @param[in]      input_dims   Input (activation) tensor dimensions. Format: [H, W, C_IN]
 * @param[in]      input_data   Input (activation) data pointer. Data type: int16
 * @param[in]      filter_dims  Filter tensor dimensions. Format: [H, W]
 *                              Argument N and C are not used.
 * @param[in]      output_dims  Output tensor dimensions. Format: [H, W, C_OUT]
 *                              Argument N is not used.
 *                              C_OUT equals C_IN.
 * @param[out]     output_data  Output data pointer. Data type: int16
 *
 * @return                        The function returns
 *                                    <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation, including an output with
 *                                    no rows or no columns (an extent of 0 or less), which writes nothing and does
 *                                    not use ctx
 *                                    <code>ARM_CMSIS_NN_ARG_ERROR</code> - In case of invalid arguments, including a
 *                                    negative channel count, a pooling window that does not overlap the input,
 *                                    window positions (output index times stride minus padding, including one
 *                                    stride past the last window, plus the filter extent, and input size minus
 *                                    position) that do not fit in an int32_t, or,
 *                                    on builds that use the buffer, a NULL ctx, or a NULL ctx->buf where the sizer
 *                                    asks for a buffer. Nothing is written to output_data then.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_avgpool_s16(const cmsis_nn_context *ctx,
                                    const cmsis_nn_pool_params *pool_params,
                                    const cmsis_nn_dims *input_dims,
                                    const int16_t *input_data,
                                    const cmsis_nn_dims *filter_dims,
                                    const cmsis_nn_dims *output_dims,
                                    int16_t *output_data);

/**
 * @brief Get the required buffer size for S16 average pooling function
 * @param[in]       dim_dst_width         output tensor dimension
 * @param[in]       ch_src                number of input tensor channels
 * @return          The function returns required buffer size in bytes, or -1 if ch_src is negative or the required
 *                  size would not fit in an int32_t
 *
 * @details    As in the s8 variant, it is the DSP leg that carries a byte count here: for a valid (non-negative,
 *             in-range) ch_src this returns ch_src * sizeof(int32_t) on builds with the DSP extension but no MVE,
 *             and 0 on builds with MVE and on plain-C builds. For an invalid ch_src it returns -1 on every build
 *             target.
 */
int32_t arm_avgpool_s16_get_buffer_size(const int dim_dst_width, const int ch_src);

/**
 * @brief Get the required buffer size for S16 average pooling function for processors with DSP extension.
 * @copydetails arm_avgpool_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_avgpool_s16_get_buffer_size().
 * @note       This is the leg that computes a byte count, so it also validates ch_src like the top-level
 *             dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_avgpool_s16_get_buffer_size_dsp(const int dim_dst_width, const int ch_src);

/**
 * @brief Get the required buffer size for S16 average pooling function for Arm(R) Helium Architecture case.
 * @copydetails arm_avgpool_s16_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_avgpool_s16_get_buffer_size().
 * @note       This variant needs no buffer, so it returns 0 for every in-range shape. It still validates ch_src
 *             like the top-level dispatcher and the DSP leg, returning -1 for a negative ch_src or one whose byte
 *             count would not fit in an int32_t, so all three entry points answer an out-of-range shape alike.
 *
 */
int32_t arm_avgpool_s16_get_buffer_size_mve(const int dim_dst_width, const int ch_src);

/**
 * @brief s8 max pooling function.
 *
 * @param[in]      ctx          Function context. This kernel uses no additional buffer, so ctx->buf may be NULL and
 *                              there is deliberately no arm_max_pool_s8_get_buffer_size(). Max pooling needs no
 *                              accumulator scratch, unlike arm_avgpool_s8(), whose sizer does not describe this
 *                              argument.
 * @param[in]      pool_params  Pooling parameters
 * @param[in]      input_dims   Input (activation) tensor dimensions. Format: [H, W, C_IN]
 * @param[in]      input_data   Input (activation) data pointer. The input tensor must not
 *                              overlap with the output tensor. Data type: int8
 * @param[in]      filter_dims  Filter tensor dimensions. Format: [H, W]
 *                              Argument N and C are not used.
 * @param[in]      output_dims  Output tensor dimensions. Format: [H, W, C_OUT]
 *                              Argument N is not used.
 *                              C_OUT equals C_IN.
 * @param[out]     output_data    Output data pointer. Data type: int8
 *
 * @return     The function returns
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation, including an output with no rows or no
 *                  columns, which writes nothing
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> - In case of invalid arguments: a batch count below 1, a
 *                  pooling window that does not overlap the input, or window positions (output index * stride -
 *                  padding, including one stride past the last window, plus the filter extent, and input size minus
 *                  position) that do not fit in an int32_t. Nothing is written to output_data then.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_max_pool_s8(const cmsis_nn_context *ctx,
                                    const cmsis_nn_pool_params *pool_params,
                                    const cmsis_nn_dims *input_dims,
                                    const int8_t *input_data,
                                    const cmsis_nn_dims *filter_dims,
                                    const cmsis_nn_dims *output_dims,
                                    int8_t *output_data);

/**
 * @brief s16 max pooling function.
 *
 * @param[in]      ctx          Function context. This kernel uses no additional buffer, so ctx->buf may be NULL and
 *                              there is deliberately no arm_max_pool_s16_get_buffer_size(). Max pooling needs no
 *                              accumulator scratch, unlike arm_avgpool_s16(), whose sizer does not describe this
 *                              argument.
 * @param[in]      pool_params  Pooling parameters
 * @param[in]      input_dims   Input (activation) tensor dimensions. Format: [H, W, C_IN]
 * @param[in]      src          Input (activation) data pointer. The input tensor must not
 *                              overlap with the output tensor. Data type: int16
 * @param[in]      filter_dims  Filter tensor dimensions. Format: [H, W]
 *                              Argument N and C are not used.
 * @param[in]      output_dims  Output tensor dimensions. Format: [H, W, C_OUT]
 *                              Argument N is not used.
 *                              C_OUT equals C_IN.
 * @param[in, out] dst          Output data pointer. Data type: int16
 *
 * @return     The function returns
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation, including an output with no rows or no
 *                  columns, which writes nothing
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> - In case of invalid arguments: a batch count below 1, a
 *                  pooling window that does not overlap the input, or window positions (output index * stride -
 *                  padding, including one stride past the last window, plus the filter extent, and input size minus
 *                  position) that do not fit in an int32_t. Nothing is written to dst then.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_max_pool_s16(const cmsis_nn_context *ctx,
                                     const cmsis_nn_pool_params *pool_params,
                                     const cmsis_nn_dims *input_dims,
                                     const int16_t *src,
                                     const cmsis_nn_dims *filter_dims,
                                     const cmsis_nn_dims *output_dims,
                                     int16_t *dst);

/**
 * @defgroup Softmax Softmax Functions
 *
 *
 */

/**
 * @brief S8 softmax function
 * @param[in]  input     Pointer to the input tensor
 * @param[in]  num_rows  Number of rows in the input tensor
 * @param[in]  row_size  Number of elements in each input row
 * @param[in]  mult      Input quantization multiplier
 * @param[in]  shift     Input quantization shift within the range [0, 31]
 * @param[in]  diff_min  Minimum difference with max in row. Used to check if
 *                       the quantized exponential operation can be performed
 * @param[out] output    Pointer to the output tensor
 *
 * @note Supported framework: TensorFlow Lite micro (bit-accurate)
 *
 */
void arm_softmax_s8(const int8_t *input,
                    const int32_t num_rows,
                    const int32_t row_size,
                    const int32_t mult,
                    const int32_t shift,
                    const int32_t diff_min,
                    int8_t *output);

/**
 * @brief S8 to s16 softmax function
 * @param[in]  input     Pointer to the input tensor
 * @param[in]  num_rows  Number of rows in the input tensor
 * @param[in]  row_size  Number of elements in each input row
 * @param[in]  mult      Input quantization multiplier
 * @param[in]  shift     Input quantization shift within the range [0, 31]
 * @param[in]  diff_min  Minimum difference with max in row. Used to check if
 *                       the quantized exponential operation can be performed
 * @param[out] output    Pointer to the output tensor
 *
 * @note Supported framework: TensorFlow Lite micro (bit-accurate)
 *
 */
void arm_softmax_s8_s16(const int8_t *input,
                        const int32_t num_rows,
                        const int32_t row_size,
                        const int32_t mult,
                        const int32_t shift,
                        const int32_t diff_min,
                        int16_t *output);

/**
 * @brief S16 softmax function
 * @param[in]  input           Pointer to the input tensor
 * @param[in]  num_rows        Nonnegative number of rows in the input tensor
 * @param[in]  row_size        Nonnegative number of elements in each input row
 * @param[in]  mult            Input quantization multiplier
 * @param[in]  shift           Input quantization shift within the range [-31, 31]
 * @param[in]  softmax_params  Softmax s16 layer parameters with two pointers to LUTs speficied below.
 *                             For indexing the high 9 bits are used and 7 remaining for interpolation.
 *                             That means 512 entries for the 9-bit indexing and 1 extra for interpolation, i.e. 513
 *                             values for each LUT.
 *                             - Lookup table for exp(x), where x uniform distributed between [-10.0 , 0.0]
 *                             - Lookup table for 1 / (1 + x), where x uniform distributed between [0.0 , 1.0]
 * @param[out] output          Pointer to the output tensor
 * @return                        The function returns
 *                                    <code>ARM_CMSIS_NN_ARG_ERROR</code> Argument error check failed
 *                                    <code>ARM_CMSIS_NN_SUCCESS</code> - Successful operation
 *
 * @note Negative dimensions and missing LUT pointers return an argument error. With valid LUT pointers, a zero
 *       extent succeeds without accessing the input or output. Quantization parameters remain the caller's
 *       responsibility: shifts below 31 retain arm_nn_requantize's intermediate representability requirements.
 *       At shift 31, the exact wide product is saturated to the exp LUT's input domain before recentering.
 *
 * @note Supported framework: TensorFlow Lite micro (bit-accurate)
 *
 */
arm_cmsis_nn_status arm_softmax_s16(const int16_t *input,
                                    const int32_t num_rows,
                                    const int32_t row_size,
                                    const int32_t mult,
                                    const int32_t shift,
                                    const cmsis_nn_softmax_lut_s16 *softmax_params,
                                    int16_t *output);

/**
 * @brief U8 softmax function
 * @param[in]  input     Pointer to the input tensor
 * @param[in]  num_rows  Number of rows in the input tensor
 * @param[in]  row_size  Number of elements in each input row
 * @param[in]  mult      Input quantization multiplier
 * @param[in]  shift     Input quantization shift within the range [0, 31]
 * @param[in]  diff_min  Minimum difference with max in row. Used to check if
 *                       the quantized exponential operation can be performed
 * @param[out] output    Pointer to the output tensor
 *
 * @note Supported framework: TensorFlow Lite micro (bit-accurate)
 *
 */

void arm_softmax_u8(const uint8_t *input,
                    const int32_t num_rows,
                    const int32_t row_size,
                    const int32_t mult,
                    const int32_t shift,
                    const int32_t diff_min,
                    uint8_t *output);

/**
 * @defgroup Reshape Reshape Functions
 *
 */

/**
 * @brief Reshape a s8 vector into another with different shape
 * @param[in]  input      points to the s8 input vector
 * @param[out] output     points to the s8 output vector
 * @param[in]  total_size total size of the input and output vectors in bytes
 *
 * @note The output is expected to be in a memory area that does not overlap with the input's
 *
 */
void arm_reshape_s8(const int8_t *input, int8_t *output, const uint32_t total_size);

/**
 * @brief Exact rational bilinear resize of an NHWC s8 tensor, without scratch storage.
 *
 * @param[in]  resize_params Coordinate options: align_corners and half_pixel_centers are mutually exclusive.
 * @param[in]  input_dims    Positive input dimensions [N, H, W, C], total elements <= INT32_MAX.
 * @param[in]  input_data    Input tensor data.
 * @param[in]  output_dims   Positive output dimensions [N, H, W, C], total elements <= INT32_MAX.
 * @param[out] output_data   Output tensor data; must not overlap input_data.
 *
 * @return ARM_CMSIS_NN_ARG_ERROR for null arguments, invalid dimensions/options, or unequal N/C;
 *         ARM_CMSIS_NN_SUCCESS otherwise.
 * @note Input and output must have identical quantization. Coordinates are clamped to the input edges.
 *       Interpolation is exact rational arithmetic, rounded once with half ties away from zero.
 *       This can differ from LiteRT's Q10 coordinate approximation for non-dyadic ratios, and from
 *       its SINGLE_ROUNDING treatment of negative ties. Buffer capacity/overlap and quantization
 *       are the caller's responsibility. This entry does not reference specialized kernels.
 */
arm_cmsis_nn_status arm_resize_bilinear_s8(const cmsis_nn_resize_params *resize_params,
                                           const cmsis_nn_dims *input_dims,
                                           const int8_t *input_data,
                                           const cmsis_nn_dims *output_dims,
                                           int8_t *output_data);

/**
 * @brief Direct power-of-two half-pixel bilinear upsampling of an NHWC s8 tensor.
 * @param[in]  resize_params Requires half_pixel_centers true and align_corners false.
 * @param[in]  input_dims    Positive input dimensions [N, H, W, C], total elements <= INT32_MAX.
 * @param[in]  input_data    Input tensor data.
 * @param[in]  output_dims   Positive output dimensions with equal N/C and power-of-two H/W upsample ratios.
 * @param[out] output_data   Non-overlapping output tensor with the same quantization as input_data.
 * @return ARM_CMSIS_NN_ARG_ERROR for invalid arguments, ratios, or ratio product > 2^21;
 *         ARM_CMSIS_NN_SUCCESS otherwise.
 * @note Each spatial ratio may be one; their product must be <= 2^21 to bound INT32 intermediates.
 *       Uses the exact coordinate, rounding and caller buffer contract of arm_resize_bilinear_s8.
 *       No scratch or general-kernel fallback. MVE uses predicated channels or, for C <= 2,
 *       adjacent output elements. Scalar builds implement the same arithmetic contract.
 */
arm_cmsis_nn_status arm_resize_bilinear_s8_pow2(const cmsis_nn_resize_params *resize_params,
                                                const cmsis_nn_dims *input_dims,
                                                const int8_t *input_data,
                                                const cmsis_nn_dims *output_dims,
                                                int8_t *output_data);

/**
 * @brief Nearest neighbor resize function for s8 data
 *
 * @param[in]   ctx                      Pointer to the context buffer. The buffer must hold at least
 *                                       (output_height + output_width) int32_t elements.
 * @param[in]   resize_params            Resize parameters
 * @param[in]   input_shape              Input tensor dimensions. Format: [N, H, W, C]
 * @param[in]   input_data               Pointer to input tensor data
 * @param[in]   output_size_shape        Output size tensor dimensions
 * @param[in]   output_size_data         Output size tensor data
 * @param[in]   output_shape             Output tensor dimensions. Format: [N, H, W, C]
 * @param[out]  output_data              Pointer to output tensor data
 *
 * @return     The function returns either <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail.
 *             or, <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_resize_nearest_neighbor_s8(const cmsis_nn_context *ctx,
                                                   const cmsis_nn_resize_params *resize_params,
                                                   const cmsis_nn_dims *input_shape,
                                                   const int8_t *input_data,
                                                   const cmsis_nn_dims *output_size_shape,
                                                   const int32_t *output_size_data,
                                                   const cmsis_nn_dims *output_shape,
                                                   int8_t *output_data);

/**
 * @brief Nearest neighbor resize function for s16 data
 *
 * @param[in]   ctx                      Pointer to the context buffer. The buffer must hold at least
 *                                       (output_height + output_width) int32_t elements.
 * @param[in]   resize_params            Resize parameters
 * @param[in]   input_shape              Input tensor dimensions. Format: [N, H, W, C]
 * @param[in]   input_data               Pointer to input tensor data
 * @param[in]   output_size_shape        Output size tensor dimensions
 * @param[in]   output_size_data         Output size tensor data
 * @param[in]   output_shape             Output tensor dimensions. Format: [N, H, W, C]
 * @param[out]  output_data              Pointer to output tensor data
 *
 * @return     The function returns either <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail.
 *             or, <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_resize_nearest_neighbor_s16(const cmsis_nn_context *ctx,
                                                    const cmsis_nn_resize_params *resize_params,
                                                    const cmsis_nn_dims *input_shape,
                                                    const int16_t *input_data,
                                                    const cmsis_nn_dims *output_size_shape,
                                                    const int32_t *output_size_data,
                                                    const cmsis_nn_dims *output_shape,
                                                    int16_t *output_data);

/**
 * @brief Space to Depth function for s8 data type
 * @param[in]  input_data   Pointer to the input tensor. Data type: int8
 * @param[in]  input_dims   Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]  block_size   Block size for space to depth transformation
 * @param[out] output_data  Pointer to the output tensor. Data type: int8
 * @param[in]  output_dims  Output tensor dimensions. Format: [N, H/block_size, W/block_size,
 * C_IN*block_size*block_size]
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_space_to_depth_s8(const int8_t *input_data,
                                          const cmsis_nn_dims *input_dims,
                                          const int32_t block_size,
                                          int8_t *output_data,
                                          const cmsis_nn_dims *output_dims);

/**
 * @brief Space to Depth function for s16 data type
 * @param[in]  input_data   Pointer to the input tensor. Data type: int16
 * @param[in]  input_dims   Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]  block_size   Block size for space to depth transformation
 * @param[out] output_data  Pointer to the output tensor. Data type: int16
 * @param[in]  output_dims  Output tensor dimensions. Format: [N, H/block_size, W/block_size,
 * C_IN*block_size*block_size]
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_space_to_depth_s16(const int16_t *input_data,
                                           const cmsis_nn_dims *input_dims,
                                           const int32_t block_size,
                                           int16_t *output_data,
                                           const cmsis_nn_dims *output_dims);

/**
 * @brief Depth to Space function for s8 data type
 * @param[in]  input_data   Pointer to the input tensor. Data type: int8
 * @param[in]  input_dims   Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]  block_size   Block size for depth to space transformation
 * @param[out] output_data  Pointer to the output tensor. Data type: int8
 * @param[in]  output_dims  Output tensor dimensions. Format: [N, H*block_size, W*block_size,
 * C_IN/(block_size*block_size)]
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_depth_to_space_s8(const int8_t *input_data,
                                          const cmsis_nn_dims *input_dims,
                                          const int32_t block_size,
                                          int8_t *output_data,
                                          const cmsis_nn_dims *output_dims);

/**
 * @brief Depth to Space function for s16 data type
 * @param[in]  input_data   Pointer to the input tensor. Data type: int16
 * @param[in]  input_dims   Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]  block_size   Block size for depth to space transformation
 * @param[out] output_data  Pointer to the output tensor. Data type: int16
 * @param[in]  output_dims  Output tensor dimensions. Format: [N, H*block_size, W*block_size,
 * C_IN/(block_size*block_size)]
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_depth_to_space_s16(const int16_t *input_data,
                                           const cmsis_nn_dims *input_dims,
                                           const int32_t block_size,
                                           int16_t *output_data,
                                           const cmsis_nn_dims *output_dims);

/**
 * @brief Space to Batch ND function for s8 data type
 * @param[in]  input_data   Pointer to the input tensor. Data type: int8
 * @param[in]  input_dims   Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]  block_shape  Block shape for space to batch transformation
 * @param[in]  pad          Padding for height and width. Format: [n->top, h->left, w->bottom, c->right]
 * @param[out] output_data  Pointer to the output tensor. Data type: int8
 * @param[in]  output_dims  Output tensor dimensions. Format: [N*block_shape[0]*block_shape[1], (H + pad_top +
 * pad_bottom)/block_shape[0], (W + pad_left + pad_right)/block_shape[1], C_IN]
 * @param[in]  output_offset  Zero offset for the output tensor
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_space_to_batch_nd_s8(const int8_t *input_data,
                                             const cmsis_nn_dims *input_dims,
                                             const cmsis_nn_tile *block_shape,
                                             const cmsis_nn_dims *pad, // n->top, h->left, w->bottom, c->right
                                             int8_t *output_data,
                                             const cmsis_nn_dims *output_dims,
                                             const int32_t output_offset);

/**
 * @brief Space to Batch ND function for s16 data type
 * @param[in]  input_data   Pointer to the input tensor. Data type: int16
 * @param[in]  input_dims   Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]  block_shape  Block shape for space to batch transformation
 * @param[in]  pad          Padding for height and width. Format: [n->top, h->left, w->bottom, c->right]
 * @param[out] output_data  Pointer to the output tensor. Data type: int16
 * @param[in]  output_dims  Output tensor dimensions. Format: [N*block_shape[0]*block_shape[1], (H + pad_top +
 * pad_bottom)/block_shape[0], (W + pad_left + pad_right)/block_shape[1], C_IN]
 * @param[in]  output_offset  Zero offset for the output tensor. NOT USED. Assume symmetric quantization for s16.
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_space_to_batch_nd_s16(const int16_t *input_data,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_tile *block_shape,
                                              const cmsis_nn_dims *pad, // n->top, h->left, w->bottom, c->right
                                              int16_t *output_data,
                                              const cmsis_nn_dims *output_dims,
                                              const int32_t output_offset);

/**
 * @brief Batch to Space ND function for s8 data type
 * @param[in]  input_data   Pointer to the input tensor. Data type: int8
 * @param[in]  input_dims   Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]  block_shape  Block shape for batch to space transformation
 * @param[in]  crop         Cropping for height and width. Format: [n->top, h->left, w->bottom, c->right]
 * @param[out] output_data  Pointer to the output tensor. Data type: int8
 * @param[in]  output_dims  Output tensor dimensions. Format: [N/(block_shape[0]*block_shape[1]), H*block_shape[0] -
 * crop_top - crop_bottom, W*block_shape[1] - crop_left - crop_right, C_IN]
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_batch_to_space_nd_s8(const int8_t *input_data,
                                             const cmsis_nn_dims *input_dims,
                                             const cmsis_nn_tile *block_shape,
                                             const cmsis_nn_dims *crop, // n->top, h->left, w->bottom, c->right
                                             int8_t *output_data,
                                             const cmsis_nn_dims *output_dims);

/**
 * @brief Batch to Space ND function for s16 data type
 * @param[in]  input_data   Pointer to the input tensor. Data type: int16
 * @param[in]  input_dims   Input tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]  block_shape  Block shape for batch to space transformation
 * @param[in]  crop         Cropping for height and width. Format: [n->top, h->left, w->bottom, c->right]
 * @param[out] output_data  Pointer to the output tensor. Data type: int16
 * @param[in]  output_dims  Output tensor dimensions. Format: [N/(block_shape[0]*block_shape[1]), H*block_shape[0] -
 * crop_top - crop_bottom, W*block_shape[1] - crop_left - crop_right, C_IN]
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    - Supported Framework: TensorFlow Lite
 *
 */
arm_cmsis_nn_status arm_batch_to_space_nd_s16(const int16_t *input_data,
                                              const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_tile *block_shape,
                                              const cmsis_nn_dims *crop, // n->top, h->left, w->bottom, c->right
                                              int16_t *output_data,
                                              const cmsis_nn_dims *output_dims);

/**
 * @defgroup Transpose Transpose Functions
 *
 */

/**
 * @brief Basic transpose function
 *
 * @param[in]       input_data            Input (activation) data pointer. Data type: int8
 * @param[out]      output_data           Output data pointer. Data type: int8
 * @param[in]       input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       output_dims           Output tensor dimensions. Format may be arbitrary relative to input format.
 *                                        The output dimension will depend on the permutation dimensions.
 *                                        In other words the out dimensions are the result of applying the permutation
 *                                        to the input dimensions. The first transpose_params->num_dims fields, taken
 *                                        in the order [N, H, W, C], must satisfy output[i] == input[permutations[i]];
 *                                        the function returns <code>ARM_CMSIS_NN_ARG_ERROR</code> and writes nothing
 *                                        if they do not.
 * @param[in]       transpose_params      Transpose parameters. Contains permutation dimensions.
 *                                        num_dims must be in [1, 4] and permutations must be a bijection over
 *                                        [0, num_dims - 1].
 *
 * @return          The function returns either
 *                      <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                      <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 */
arm_cmsis_nn_status arm_transpose_s8(const int8_t *input_data,
                                     int8_t *const output_data,
                                     const cmsis_nn_dims *const input_dims,
                                     const cmsis_nn_dims *const output_dims,
                                     const cmsis_nn_transpose_params *const transpose_params);

/**
 * @brief Basic s16 transpose function
 *
 * @param[in]       input_data            Input (activation) data pointer. Data type: int16
 * @param[out]      output_data           Output data pointer. Data type: int16
 * @param[in]       input_dims            Input (activation) tensor dimensions. Format: [N, H, W, C_IN]
 * @param[in]       output_dims           Output tensor dimensions. Format may be arbitrary relative to input format.
 *                                        The output dimension will depend on the permutation dimensions.
 *                                        In other words the out dimensions are the result of applying the permutation
 *                                        to the input dimensions. The first transpose_params->num_dims fields, taken
 *                                        in the order [N, H, W, C], must satisfy output[i] == input[permutations[i]];
 *                                        the function returns <code>ARM_CMSIS_NN_ARG_ERROR</code> and writes nothing
 *                                        if they do not.
 * @param[in]       transpose_params      Transpose parameters. Contains permutation dimensions.
 *                                        num_dims must be in [1, 4] and permutations must be a bijection over
 *                                        [0, num_dims - 1].
 *
 * @return          The function returns either
 *                      <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                      <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 */
arm_cmsis_nn_status arm_transpose_s16(const int16_t *input_data,
                                      int16_t *const output_data,
                                      const cmsis_nn_dims *const input_dims,
                                      const cmsis_nn_dims *const output_dims,
                                      const cmsis_nn_transpose_params *const transpose_params);

/**
 * @defgroup Concatenation Concatenation Functions
 *
 */

/**
 * @brief int8/uint8 concatenation function to be used for concatenating N-tensors along the X axis
 *        This function should be called for each input tensor to concatenate. The argument offset_x
 *        will be used to store the input tensor in the correct position in the output tensor
 *
 *        i.e.    offset_x = 0
 *                for(i = 0 i < num_input_tensors; ++i)
 *                {
 *                    arm_concatenation_s8_x(&input[i], ..., &output, ..., ..., offset_x)
 *                    offset_x += input_x[i]
 *                }
 *
 *        This function assumes that the output tensor has:
 *        -# The same height of the input tensor
 *        -# The same number of channels of the input tensor
 *        -# The same batch size of the input tensor
 *
 *        Unless specified otherwise, arguments are mandatory.
 *
 * @note This function, data layout independent, can be used to concatenate either int8 or uint8 tensors because it
 *      does not involve any arithmetic operation
 *
 * @param[in]  input    Pointer to input tensor. Input tensor must not overlap with the output tensor.
 * @param[in]  input_x  Width of input tensor
 * @param[in]  input_y  Height of input tensor
 * @param[in]  input_z  Channels in input tensor
 * @param[in]  input_w  Batch size in input tensor
 * @param[out] output   Pointer to output tensor. Expected to be at least
 *                          (input_x * input_y * input_z * input_w) + offset_x
 *                      bytes.
 * @param[in]  output_x Width of output tensor
 * @param[in]  offset_x The offset (in number of elements) on the X axis to start concatenating the input tensor
 *                      It is user responsibility to provide the correct value
 *
 * <b> Input constraints</b>
 * offset_x is less than output_x
 *
 */
void arm_concatenation_s8_x(const int8_t *input,
                            const uint16_t input_x,
                            const uint16_t input_y,
                            const uint16_t input_z,
                            const uint16_t input_w,
                            int8_t *output,
                            const uint16_t output_x,
                            const uint32_t offset_x);

/**
 * @brief int8/uint8 concatenation function to be used for concatenating N-tensors along the Y axis
 *        This function should be called for each input tensor to concatenate. The argument offset_y
 *        will be used to store the input tensor in the correct position in the output tensor
 *
 *        i.e.    offset_y = 0
 *                for(i = 0 i < num_input_tensors; ++i)
 *                {
 *                    arm_concatenation_s8_y(&input[i], ..., &output, ..., ..., offset_y)
 *                    offset_y += input_y[i]
 *                }
 *
 *        This function assumes that the output tensor has:
 *        -# The same width of the input tensor
 *        -# The same number of channels of the input tensor
 *        -# The same batch size of the input tensor
 *
 *        Unless specified otherwise, arguments are mandatory.
 *
 * @note This function, data layout independent, can be used to concatenate either int8 or uint8 tensors because it
 *       does not involve any arithmetic operation
 *
 * @param[in]  input    Pointer to input tensor. Input tensor must not overlap with the output tensor.
 * @param[in]  input_x  Width of input tensor
 * @param[in]  input_y  Height of input tensor
 * @param[in]  input_z  Channels in input tensor
 * @param[in]  input_w  Batch size in input tensor
 * @param[out] output   Pointer to output tensor. Expected to be at least
 *                          (input_z * input_w * input_x * input_y) + offset_y
 *                      bytes.
 * @param[in]  output_y Height of output tensor
 * @param[in]  offset_y The offset on the Y axis to start concatenating the input tensor
 *                      It is user responsibility to provide the correct value
 *
 * <b> Input constraints</b>
 * offset_y is less than output_y
 *
 */
void arm_concatenation_s8_y(const int8_t *input,
                            const uint16_t input_x,
                            const uint16_t input_y,
                            const uint16_t input_z,
                            const uint16_t input_w,
                            int8_t *output,
                            const uint16_t output_y,
                            const uint32_t offset_y);

/**
 * @brief int8/uint8 concatenation function to be used for concatenating N-tensors along the Z axis
 *        This function should be called for each input tensor to concatenate. The argument offset_z
 *        will be used to store the input tensor in the correct position in the output tensor
 *
 *        i.e.    offset_z = 0
 *                for(i = 0 i < num_input_tensors; ++i)
 *                {
 *                    arm_concatenation_s8_z(&input[i], ..., &output, ..., ..., offset_z)
 *                    offset_z += input_z[i]
 *                }
 *
 *        This function assumes that the output tensor has:
 *        -# The same width of the input tensor
 *        -# The same height of the input tensor
 *        -# The same batch size of the input tensor
 *
 *        Unless specified otherwise, arguments are mandatory.
 *
 * @note This function, data layout independent, can be used to concatenate either int8 or uint8 tensors because it
 *       does not involve any arithmetic operation
 *
 * @param[in]  input    Pointer to input tensor. Input tensor must not overlap with output tensor.
 * @param[in]  input_x  Width of input tensor
 * @param[in]  input_y  Height of input tensor
 * @param[in]  input_z  Channels in input tensor
 * @param[in]  input_w  Batch size in input tensor
 * @param[out] output   Pointer to output tensor. Expected to be at least
 *                          (input_x * input_y * input_z * input_w) + offset_z
 *                      bytes.
 * @param[in]  output_z Channels in output tensor
 * @param[in]  offset_z The offset on the Z axis to start concatenating the input tensor
 *                      It is user responsibility to provide the correct value
 *
 * <b> Input constraints</b>
 * offset_z is less than output_z
 *
 */
void arm_concatenation_s8_z(const int8_t *input,
                            const uint16_t input_x,
                            const uint16_t input_y,
                            const uint16_t input_z,
                            const uint16_t input_w,
                            int8_t *output,
                            const uint16_t output_z,
                            const uint32_t offset_z);

/**
 * @brief int8/uint8 concatenation function to be used for concatenating N-tensors along the W axis (Batch size)
 *        This function should be called for each input tensor to concatenate. The argument offset_w
 *        will be used to store the input tensor in the correct position in the output tensor
 *
 *        i.e.    offset_w = 0
 *                for(i = 0 i < num_input_tensors; ++i)
 *                {
 *                    arm_concatenation_s8_w(&input[i], ..., &output, ..., ..., offset_w)
 *                    offset_w += input_w[i]
 *                }
 *
 *        This function assumes that the output tensor has:
 *        -# The same width of the input tensor
 *        -# The same height of the input tensor
 *        -# The same number o channels of the input tensor
 *
 *        Unless specified otherwise, arguments are mandatory.
 *
 * @note This function, data layout independent, can be used to concatenate either int8 or uint8 tensors because it
 *       does not involve any arithmetic operation
 *
 * @param[in]  input    Pointer to input tensor
 * @param[in]  input_x  Width of input tensor
 * @param[in]  input_y  Height of input tensor
 * @param[in]  input_z  Channels in input tensor
 * @param[in]  input_w  Batch size in input tensor
 * @param[out] output   Pointer to output tensor. Expected to be at least
 *                          input_x * input_y * input_z * input_w
 *                      bytes.
 * @param[in]  offset_w The offset on the W axis to start concatenating the input tensor
 *                      It is user responsibility to provide the correct value
 *
 */
void arm_concatenation_s8_w(const int8_t *input,
                            const uint16_t input_x,
                            const uint16_t input_y,
                            const uint16_t input_z,
                            const uint16_t input_w,
                            int8_t *output,
                            const uint32_t offset_w);

/**
 * @brief int8/uint8 concatenation function to be used for concatenating N-tensors along the target axis
 *
 * @param[in]  input_data          Pointer to input tensors
 * @param[in]  inputs_count        Number of input tensors
 * @param[in]  input_concat_dims   Dimensions of the input tensors along the target axis
 * @param[in]  axis                Target axis to concatenate the input tensors
 * @param[out] output_data         Pointer to output tensor
 * @param[in]  output_dims         Output tensor dimensions
 * @param[in]  output_shape        Output tensor shape
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 *
 * @note This function, data layout independent, can be used to concatenate either int8 or uint8 tensors because it
 *      does not involve any arithmetic operation
 *
 */
arm_cmsis_nn_status arm_concatenation_s8(const int8_t *const *input_data,
                                         const int32_t inputs_count,
                                         const int32_t *input_concat_dims,
                                         const int32_t axis,
                                         int8_t *output_data,
                                         const int32_t output_dims,
                                         const int32_t *output_shape);

/**
 * @brief int16/uint16 concatenation function to be used for concatenating N-tensors along the target axis
 *
 * @param[in]  input_data          Pointer to input tensors
 * @param[in]  inputs_count        Number of input tensors
 * @param[in]  input_concat_dims   Dimensions of the input tensors along the target axis
 * @param[in]  axis                Target axis to concatenate the input tensors
 * @param[out] output_data         Pointer to output tensor
 * @param[in]  output_dims         Output tensor dimensions
 * @param[in]  output_shape        Output tensor shape
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 *
 * @note This function, data layout independent, can be used to concatenate either int16 or uint16 tensors because it
 *      does not involve any arithmetic operation
 *
 */
arm_cmsis_nn_status arm_concatenation_s16(const int16_t *const *input_data,
                                          const int32_t inputs_count,
                                          const int32_t *input_concat_dims,
                                          const int32_t axis,
                                          int16_t *output_data,
                                          const int32_t output_dims,
                                          const int32_t *output_shape);

/**
 * @brief int32/uint32 concatenation function to be used for concatenating N-tensors along the target axis
 *
 * @param[in]  input_data          Pointer to input tensors
 * @param[in]  inputs_count        Number of input tensors
 * @param[in]  input_concat_dims   Dimensions of the input tensors along the target axis
 * @param[in]  axis                Target axis to concatenate the input tensors
 * @param[out] output_data         Pointer to output tensor
 * @param[in]  output_dims         Output tensor dimensions
 * @param[in]  output_shape        Output tensor shape
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 *
 * @note This function, data layout independent, can be used to concatenate either int32 or uint32 tensors because it
 *      does not involve any arithmetic operation
 *
 */
arm_cmsis_nn_status arm_concatenation_s32(const int32_t *const *input_data,
                                          const int32_t inputs_count,
                                          const int32_t *input_concat_dims,
                                          const int32_t axis,
                                          int32_t *output_data,
                                          const int32_t output_dims,
                                          const int32_t *output_shape);

/**
 * @brief  int8/uint8 split function to be used for splitting a tensor into multiple tensors along the target axis
 * @param[in]  input_data      Pointer to the flattened input tensor data.
 * @param[in]  input_dims      Number of dimensions in input_shape.
 * @param[in]  input_shape     Array of length input_dims describing the shape of input_data.
 * @param[in]  axis            Axis along which to split (0 <= axis < input_dims).
 * @param[in]  num_splits      Number of output tensors to produce.
 * @param[in]  split_dims      Array of length num_splits giving size of each slice along axis.
 * @param[out] output_data     Array of pointers; output_data[i] points to storage for the i-th output tensor.
 *
 * @return ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR if split_dims sum mismatch.
 *
 * @note This function, data layout independent, can be used to split either int8 or uint8 tensors because it
 *       does not involve any arithmetic operation.
 */
arm_cmsis_nn_status arm_split_s8(const int8_t *input_data,
                                 const int32_t input_dims,
                                 const int32_t *input_shape,
                                 const int32_t axis,
                                 const int32_t num_splits,
                                 const int32_t *split_dims,
                                 int8_t *const *output_data);

/**
 * @brief  int16/uint16 split function to be used for splitting a tensor into multiple tensors along the target axis
 * @param[in]  input_data      Pointer to the flattened input tensor data.
 * @param[in]  input_dims      Number of dimensions in input_shape.
 * @param[in]  input_shape     Array of length input_dims describing the shape of input_data.
 * @param[in]  axis            Axis along which to split (0 <= axis < input_dims).
 * @param[in]  num_splits      Number of output tensors to produce.
 * @param[in]  split_dims      Array of length num_splits giving size of each slice along axis.
 * @param[out] output_data     Array of pointers; output_data[i] points to storage for the i-th output tensor.
 *
 * @return ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR if split_dims sum mismatch.
 *
 * @note This function, data layout independent, can be used to split either int8 or uint8 tensors because it
 *       does not involve any arithmetic operation.
 */
arm_cmsis_nn_status arm_split_s16(const int16_t *input_data,
                                  const int32_t input_dims,
                                  const int32_t *input_shape,
                                  const int32_t axis,
                                  const int32_t num_splits,
                                  const int32_t *split_dims,
                                  int16_t *const *output_data);

/**
 * @defgroup SVDF SVDF Functions
 *
 */

/**
 * @brief s8 SVDF function with 8 bit state tensor and 8 bit time weights
 *
 * @param[in]   ctx                   Precomputed per-feature-batch kernel sums, supplied by the caller. This is an
 *                                    input the function only reads, not scratch it fills: an allocated but unfilled
 *                                    buffer yields wrong output while still returning ARM_CMSIS_NN_SUCCESS.
 *                                    Mandatory on builds with the MVE extension (ARM_MATH_MVEI), where a NULL
 *                                    ctx->buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR. Unused on every other
 *                                    build, where ctx->buf may be NULL.
 *                                    Sized by arm_svdf_s8_get_buffer_size(weights_feature_dims):
 *                                    weights_feature_dims->n * sizeof(int32_t) where the sums are used, 0 otherwise.
 *                                    Note this is weights_feature_dims->n, not a filter_dims->c - do not size this
 *                                    buffer with arm_fully_connected_s8_get_buffer_size(), which reads a different
 *                                    field and under-allocates.
 *                                    Fill it with
 *                                    arm_vector_sum_s8(ctx->buf, input_dims->h, weights_feature_dims->n,
 *                                                      weights_feature_data, -svdf_params->input_offset, 0, NULL)
 *                                    so that entry j holds
 *                                    -input_offset * sum(weights_feature row j).
 *                                    The contents depend only on weights_feature_data and
 *                                    svdf_params->input_offset, so they may be computed once at load time and
 *                                    reused across calls until one of those changes. The buffer is specific to one
 *                                    layer's weights and cannot be shared between layers.
 *                                    Do NOT clear this buffer between calls: zeroing it is indistinguishable from
 *                                    leaving it unfilled, and produces the silently wrong output described above.
 *                                    If it must be cleared for security reasons, clear it after the last call that
 *                                    uses it, and refill it before any further call.
 * @param[in]   input_ctx             Scratch buffer written by this function, holding one int32_t accumulator per
 *                                    (input batch, feature batch). Written before it is read, so its contents on
 *                                    entry do not matter, but it is written on EVERY build, not only under MVE.
 *                                    Mandatory: a NULL buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR on every
 *                                    build.
 *                                    Sized by arm_svdf_s8_input_ctx_get_buffer_size(input_dims,
 *                                    weights_feature_dims):
 *                                    input_dims->n * weights_feature_dims->n * sizeof(int32_t) bytes, the same
 *                                    figure on every build target.
 *                                    This function does not read input_ctx->size, so an undersized buffer is not
 *                                    diagnosed: query the sizer above and honour it.
 *                                    The caller is expected to clear the buffer, if applicable, for security
 * reasons.
 * @param[in]   output_ctx            Scratch buffer written by this function, holding one int32_t accumulator per
 *                                    (input batch, output unit). Written before it is read, so its contents on
 *                                    entry do not matter, but it is written on EVERY build, not only under MVE.
 *                                    Mandatory: a NULL buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR on every
 *                                    build.
 *                                    Sized by arm_svdf_s8_output_ctx_get_buffer_size(svdf_params, input_dims,
 *                                    weights_feature_dims):
 *                                    input_dims->n * (weights_feature_dims->n / svdf_params->rank) *
 *                                    sizeof(int32_t) bytes, truncating division, the same figure on every build
 *                                    target.
 *                                    This function does not read output_ctx->size, so an undersized buffer is not
 *                                    diagnosed: query the sizer above and honour it.
 *                                    The caller is expected to clear the buffer, if applicable, for security
 * reasons.
 * @param[in]   svdf_params           SVDF Parameters
 *                                    Range of svdf_params->input_offset  : [-128, 127]
 *                                    Range of svdf_params->output_offset  : [-128, 127]
 * @param[in]   input_quant_params    Input quantization parameters
 * @param[in]   output_quant_params   Output quantization parameters
 * @param[in]   input_dims            Input tensor dimensions
 * @param[in]   input_data            Pointer to input tensor
 * @param[in]   state_dims            State tensor dimensions
 * @param[in, out] state_data          Pointer to state tensor
 * @param[in]   weights_feature_dims  Weights (feature) tensor dimensions
 * @param[in]   weights_feature_data  Pointer to the weights (feature) tensor
 * @param[in]   weights_time_dims     Weights (time) tensor dimensions
 * @param[in]   weights_time_data     Pointer to the weights (time) tensor
 * @param[in]   bias_dims             Bias tensor dimensions
 * @param[in]   bias_data             Pointer to bias tensor
 * @param[in]   output_dims           Output tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor
 *
 * @return     The function returns either
 *                  <code>ARM_CMSIS_NN_ARG_ERROR</code> if argument constraints fail. or,
 *                  <code>ARM_CMSIS_NN_SUCCESS</code> on successful completion.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 */
arm_cmsis_nn_status arm_svdf_s8(const cmsis_nn_context *ctx,
                                const cmsis_nn_context *input_ctx,
                                const cmsis_nn_context *output_ctx,
                                const cmsis_nn_svdf_params *svdf_params,
                                const cmsis_nn_per_tensor_quant_params *input_quant_params,
                                const cmsis_nn_per_tensor_quant_params *output_quant_params,
                                const cmsis_nn_dims *input_dims,
                                const int8_t *input_data,
                                const cmsis_nn_dims *state_dims,
                                int8_t *state_data,
                                const cmsis_nn_dims *weights_feature_dims,
                                const int8_t *weights_feature_data,
                                const cmsis_nn_dims *weights_time_dims,
                                const int8_t *weights_time_data,
                                const cmsis_nn_dims *bias_dims,
                                const int32_t *bias_data,
                                const cmsis_nn_dims *output_dims,
                                int8_t *output_data);

/**
 * @brief s8 SVDF function with 16 bit state tensor and 16 bit time weights
 *
 * @param[in]   input_ctx             Scratch buffer written by this function, holding one int32_t accumulator per
 *                                    (input batch, feature batch). Written before it is read, so its contents on
 *                                    entry do not matter, but it is written on EVERY build, not only under MVE.
 *                                    Mandatory: a NULL buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR on every
 *                                    build.
 *                                    Sized by arm_svdf_state_s16_s8_input_ctx_get_buffer_size(input_dims,
 *                                    weights_feature_dims):
 *                                    input_dims->n * weights_feature_dims->n * sizeof(int32_t) bytes, the same
 *                                    figure on every build target. Note the accumulators are int32_t even though
 *                                    the state tensor is int16_t - this buffer does not shrink with the state
 *                                    width.
 *                                    This function does not read input_ctx->size, so an undersized buffer is not
 *                                    diagnosed: query the sizer above and honour it.
 *                                    The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]   output_ctx            Scratch buffer written by this function, holding one int32_t accumulator per
 *                                    (input batch, output unit). Written before it is read, so its contents on
 *                                    entry do not matter, but it is written on EVERY build, not only under MVE.
 *                                    Mandatory: a NULL buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR on every
 *                                    build.
 *                                    Sized by arm_svdf_state_s16_s8_output_ctx_get_buffer_size(svdf_params,
 *                                    input_dims, weights_feature_dims):
 *                                    input_dims->n * (weights_feature_dims->n / svdf_params->rank) *
 *                                    sizeof(int32_t) bytes, truncating division, the same figure on every build
 *                                    target.
 *                                    This function does not read output_ctx->size, so an undersized buffer is not
 *                                    diagnosed: query the sizer above and honour it.
 *                                    The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]   svdf_params           SVDF Parameters
 *                                    Range of svdf_params->input_offset  : [-128, 127]
 *                                    Range of svdf_params->output_offset  : [-128, 127]
 * @param[in]   input_quant_params    Input quantization parameters
 * @param[in]   output_quant_params   Output quantization parameters
 * @param[in]   input_dims            Input tensor dimensions
 * @param[in]   input_data            Pointer to input tensor
 * @param[in]   state_dims            State tensor dimensions
 * @param[in, out] state_data          Pointer to state tensor
 * @param[in]   weights_feature_dims  Weights (feature) tensor dimensions
 * @param[in]   weights_feature_data  Pointer to the weights (feature) tensor
 * @param[in]   weights_time_dims     Weights (time) tensor dimensions
 * @param[in]   weights_time_data     Pointer to the weights (time) tensor
 * @param[in]   bias_dims             Bias tensor dimensions
 * @param[in]   bias_data             Pointer to bias tensor
 * @param[in]   output_dims           Output tensor dimensions
 * @param[out]  output_data           Pointer to the output tensor
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite micro
 */
arm_cmsis_nn_status arm_svdf_state_s16_s8(const cmsis_nn_context *input_ctx,
                                          const cmsis_nn_context *output_ctx,
                                          const cmsis_nn_svdf_params *svdf_params,
                                          const cmsis_nn_per_tensor_quant_params *input_quant_params,
                                          const cmsis_nn_per_tensor_quant_params *output_quant_params,
                                          const cmsis_nn_dims *input_dims,
                                          const int8_t *input_data,
                                          const cmsis_nn_dims *state_dims,
                                          int16_t *state_data,
                                          const cmsis_nn_dims *weights_feature_dims,
                                          const int8_t *weights_feature_data,
                                          const cmsis_nn_dims *weights_time_dims,
                                          const int16_t *weights_time_data,
                                          const cmsis_nn_dims *bias_dims,
                                          const int32_t *bias_data,
                                          const cmsis_nn_dims *output_dims,
                                          int8_t *output_data);

/**
 * @brief Get size of the kernel-sum buffer required by arm_svdf_s8().
 * @param[in]      weights_feature_dims    dimensions of the weights (feature) tensor, i.e. the same
 *                                         cmsis_nn_dims passed to arm_svdf_s8()
 * @return         The function returns    required buffer size in bytes, or -1 if weights_feature_dims->n is
 *                                         negative or the required size would not fit in an int32_t
 *
 * @details    For a valid (non-negative, in-range) weights_feature_dims->n, returns
 *             weights_feature_dims->n * sizeof(int32_t) on builds with the MVE extension and 0 elsewhere. For an
 *             invalid weights_feature_dims->n, returns -1 on every build target. arm_svdf_s8() has no filter_dims
 *             argument, and the buffer is indexed by weights_feature_dims->n, so no other cmsis_nn_dims of that
 *             call can size it - in particular arm_fully_connected_s8_get_buffer_size() reads a different field
 *             and under-allocates.
 *             See arm_svdf_s8() for the buffer's layout, how to fill it and when it may be reused.
 */
int32_t arm_svdf_s8_get_buffer_size(const cmsis_nn_dims *weights_feature_dims);

/**
 * @brief Get size of the kernel-sum buffer required by arm_svdf_s8() for processors with DSP extension.
 * @copydetails arm_svdf_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_svdf_s8_get_buffer_size().
 * @note       Also validates dims like the top-level dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_svdf_s8_get_buffer_size_dsp(const cmsis_nn_dims *weights_feature_dims);

/**
 * @brief Get size of the kernel-sum buffer required by arm_svdf_s8() for Arm(R) Helium Architecture case.
 * @copydetails arm_svdf_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_svdf_s8_get_buffer_size().
 * @note       Also validates dims like the top-level dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_svdf_s8_get_buffer_size_mve(const cmsis_nn_dims *weights_feature_dims);

/**
 * @brief Get size of the input_ctx staging buffer required by arm_svdf_s8().
 *
 * @param[in]   input_dims             Input tensor dimensions, i.e. the same cmsis_nn_dims passed to arm_svdf_s8()
 * @param[in]   weights_feature_dims   Weights (feature) tensor dimensions, i.e. the same cmsis_nn_dims passed to
 *                                     arm_svdf_s8()
 * @return      The function returns   required buffer size in bytes, or -1 if either pointer is NULL, if
 *                                     input_dims->n or weights_feature_dims->n is negative, or if the required
 *                                     size would not fit in an int32_t
 *
 * @details    Returns input_dims->n * weights_feature_dims->n * sizeof(int32_t). Unlike
 *             arm_svdf_s8_get_buffer_size(), this figure does not vary by build target: arm_svdf_s8() stages this
 *             buffer on every build, not only under MVE, so there is no _dsp / _mve pair to choose between and
 *             the validation runs on every target.
 * @note       This is a different buffer from the one arm_svdf_s8_get_buffer_size() describes. That one sizes the
 *             read-only kernel sums passed as ctx; this one sizes the scratch passed as input_ctx.
 * @note       0 is a valid return for a degenerate shape (input_dims->n == 0). Unlike the general rule in
 *             README.md, a 0 here does NOT mean you may pass { NULL, 0 }: arm_svdf_s8() rejects a NULL
 *             input_ctx->buf with ARM_CMSIS_NN_ARG_ERROR regardless of the size. -1 is used only for an
 *             out-of-range or NULL argument.
 */
int32_t arm_svdf_s8_input_ctx_get_buffer_size(const cmsis_nn_dims *input_dims,
                                              const cmsis_nn_dims *weights_feature_dims);

/**
 * @brief Get size of the output_ctx staging buffer required by arm_svdf_s8().
 *
 * @param[in]   svdf_params            SVDF parameters; only svdf_params->rank is read
 * @param[in]   input_dims             Input tensor dimensions, i.e. the same cmsis_nn_dims passed to arm_svdf_s8()
 * @param[in]   weights_feature_dims   Weights (feature) tensor dimensions, i.e. the same cmsis_nn_dims passed to
 *                                     arm_svdf_s8()
 * @return      The function returns   required buffer size in bytes, or -1 if any pointer is NULL, if
 *                                     svdf_params->rank is zero, negative or outside int16_t range, if
 *                                     input_dims->n or weights_feature_dims->n is negative, or if the required
 *                                     size would not fit in an int32_t
 *
 * @details    Returns input_dims->n * (weights_feature_dims->n / svdf_params->rank) * sizeof(int32_t). The
 *             division truncates, matching the kernel's own unit count. As with
 *             arm_svdf_s8_input_ctx_get_buffer_size(), the figure is the same on every build target and the
 *             validation runs on every target.
 * @note       Same degenerate-0 contract as arm_svdf_s8_input_ctx_get_buffer_size(), including that a 0 does not
 *             license passing { NULL, 0 }. A rank greater than weights_feature_dims->n truncates the unit count
 *             to 0 and so returns 0.
 * @note       arm_svdf_s8() narrows svdf_params->rank to int16_t before dividing by it, so a rank outside
 *             int16_t range would make this query and the kernel disagree - 65538 narrows to 2. The kernel can
 *             then write unboundedly more than the untruncated formula reports, because that formula truncates to
 *             0 whenever weights_feature_dims->n < 65538: at weights_feature_dims->n = 100 it would report 0
 *             bytes while the kernel writes 50 units, i.e. 200 bytes. Such a rank returns -1 rather than a number
 *             the kernel will not honour. Ranks that survive the int16_t round trip, that is within
 *             [-32768, 32767], are unaffected; this library does not otherwise constrain svdf_params->rank.
 */
int32_t arm_svdf_s8_output_ctx_get_buffer_size(const cmsis_nn_svdf_params *svdf_params,
                                               const cmsis_nn_dims *input_dims,
                                               const cmsis_nn_dims *weights_feature_dims);

/**
 * @brief Get size of the input_ctx staging buffer required by arm_svdf_state_s16_s8().
 * @copydetails arm_svdf_s8_input_ctx_get_buffer_size
 *
 * @details    Returns input_dims->n * weights_feature_dims->n * sizeof(int32_t) - the same figure as
 *             arm_svdf_s8_input_ctx_get_buffer_size() for the same shape. The accumulators are int32_t even though
 *             arm_svdf_state_s16_s8() carries an int16_t state tensor, so this buffer does not shrink with the
 *             state width.
 */
int32_t arm_svdf_state_s16_s8_input_ctx_get_buffer_size(const cmsis_nn_dims *input_dims,
                                                        const cmsis_nn_dims *weights_feature_dims);

/**
 * @brief Get size of the output_ctx staging buffer required by arm_svdf_state_s16_s8().
 * @copydetails arm_svdf_s8_output_ctx_get_buffer_size
 *
 * @details    Returns input_dims->n * (weights_feature_dims->n / svdf_params->rank) * sizeof(int32_t), truncating
 *             division - the same figure as arm_svdf_s8_output_ctx_get_buffer_size() for the same shape.
 */
int32_t arm_svdf_state_s16_s8_output_ctx_get_buffer_size(const cmsis_nn_svdf_params *svdf_params,
                                                         const cmsis_nn_dims *input_dims,
                                                         const cmsis_nn_dims *weights_feature_dims);

/**
 * @defgroup LSTM LSTM Layer Functions
 *
 */

/**
 * @brief LSTM unidirectional function with 8 bit input and output and 16 bit gate output, 32 bit bias.
 *
 * @param[in]   input                      Pointer to input data
 * @param[out]  output                     Pointer to output data
 * @param[in]   params                     Struct containing all information about the lstm operator, see arm_nn_types.
 * @param[in, out] buffers                 Struct containing pointers to all temporary scratch buffers needed for the
 * lstm operator, see arm_nn_types. Size temp1 with arm_lstm_unidirectional_s8_temp1_get_buffer_size() and
 * temp2 with arm_lstm_unidirectional_s8_temp2_get_buffer_size() - both hold int16_t gate vectors even though
 * the layer datatype is s8, so sizing them in s8 elements under-allocates by half.
 *
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_lstm_unidirectional_s8(const int8_t *input,
                                               int8_t *output,
                                               const cmsis_nn_lstm_params *params,
                                               cmsis_nn_lstm_context *buffers);

/**
 * @brief LSTM unidirectional function with 16 bit input and output and 16 bit gate output, 64 bit bias.
 *
 * @param[in]   input                      Pointer to input data
 * @param[out]  output                     Pointer to output data
 * @param[in]   params                     Struct containing all information about the lstm operator, see arm_nn_types.
 * @param[in, out] buffers                 Struct containing pointers to all temporary scratch buffers needed for the
 * lstm operator, see arm_nn_types. Size temp1 with arm_lstm_unidirectional_s16_temp1_get_buffer_size() and
 * temp2 with arm_lstm_unidirectional_s16_temp2_get_buffer_size().
 *
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_lstm_unidirectional_s16(const int16_t *input,
                                                int16_t *output,
                                                const cmsis_nn_lstm_params *params,
                                                cmsis_nn_lstm_context *buffers);

/**
 * @brief Get size of the temp1 scratch buffer required by arm_lstm_unidirectional_s8().
 *
 * @param[in] lstm_params LSTM operator parameters, i.e. the same cmsis_nn_lstm_params passed to
 *                        arm_lstm_unidirectional_s8(). Only time_major, batch_size and hidden_size are read.
 *
 * @return Required buffer size in bytes:
 *         (time_major != 0 ? batch_size : 1) * hidden_size * sizeof(int16_t). The elements are int16_t gate
 *         outputs even though the layer datatype is s8. batch_size enters only for a time-major layer because
 *         the batch-major wrapper always re-invokes the step kernel one batch at a time. Returns -1 if
 *         lstm_params is NULL, if batch_size or hidden_size is negative, or if the product would not fit in an
 *         int32_t. The figure and the range checks are the same on every build target.
 *
 * @note   time_steps does not enter the requirement: the buffer is reused by every step. A layer with
 *         time_steps == 0 runs no step and never dereferences the buffer, but the query still reports the
 *         per-step figure rather than 0.
 * @note   0 is only returned for a degenerate shape (batch_size or hidden_size of 0), for which
 *         arm_lstm_unidirectional_s8() makes no scratch access, so { NULL } is acceptable there per the
 *         README.md buffer convention. There is no runtime enforcement: the kernel does not range-check the
 *         buffers, and an undersized allocation is written past on every build target.
 */
int32_t arm_lstm_unidirectional_s8_temp1_get_buffer_size(const cmsis_nn_lstm_params *lstm_params);

/**
 * @brief Get size of the temp2 scratch buffer required by arm_lstm_unidirectional_s8().
 * @copydetails arm_lstm_unidirectional_s8_temp1_get_buffer_size
 *
 * @return Required buffer size in bytes: the same figure as arm_lstm_unidirectional_s8_temp1_get_buffer_size()
 *         for the same params. temp2 stages the cell-gate vector and the tanh(cell_state) vector, both of the
 *         same extent as the gate vectors staged in temp1.
 */
int32_t arm_lstm_unidirectional_s8_temp2_get_buffer_size(const cmsis_nn_lstm_params *lstm_params);

/**
 * @brief Get size of the temp1 scratch buffer required by arm_lstm_unidirectional_s16().
 * @copydetails arm_lstm_unidirectional_s8_temp1_get_buffer_size
 *
 * @return Required buffer size in bytes:
 *         (time_major != 0 ? batch_size : 1) * hidden_size * sizeof(int16_t) - the same figure as
 *         arm_lstm_unidirectional_s8_temp1_get_buffer_size() for the same params, since both layer datatypes
 *         stage int16_t gate vectors.
 */
int32_t arm_lstm_unidirectional_s16_temp1_get_buffer_size(const cmsis_nn_lstm_params *lstm_params);

/**
 * @brief Get size of the temp2 scratch buffer required by arm_lstm_unidirectional_s16().
 * @copydetails arm_lstm_unidirectional_s8_temp1_get_buffer_size
 *
 * @return Required buffer size in bytes: the same figure as arm_lstm_unidirectional_s16_temp1_get_buffer_size()
 *         for the same params.
 */
int32_t arm_lstm_unidirectional_s16_temp2_get_buffer_size(const cmsis_nn_lstm_params *lstm_params);

/**
 * @brief Batch matmul function with 8 bit input and output.
 *
 * @param[in, out] ctx                Temporary scratch buffer for the per-row kernel sums of the RHS.
 *                                    Mandatory on builds with the MVE extension (ARM_MATH_MVEI), where a NULL
 *                                    ctx->buf is diagnosed with ARM_CMSIS_NN_ARG_ERROR. Unused on every other
 *                                    build, where ctx->buf may be NULL.
 *                                    Sized by arm_batch_matmul_s8_get_buffer_size(input_rhs_dims) - pass the same
 *                                    input_rhs_dims given below. That is input_rhs_dims->w * sizeof(int32_t) where
 *                                    the sums are used, 0 otherwise. Do not size this buffer with
 *                                    arm_fully_connected_s8_get_buffer_size(): it reads a different field, and an
 *                                    allocation short of input_rhs_dims->w words is written past its end.
 *                                    The function fills the buffer itself before each use, so the caller does not
 *                                    need to initialize it. ctx->buf must be aligned to sizeof(int32_t).
 *                                    If ctx->size is non-zero it is validated against the requirement and a buffer
 *                                    too small is rejected with ARM_CMSIS_NN_ARG_ERROR; a ctx->size of 0 skips
 *                                    that check. A negative input_rhs_dims->w, or one large enough that the required
 *                                    size exceeds INT32_MAX, is rejected with ARM_CMSIS_NN_ARG_ERROR regardless of
 *                                    ctx->size.
 *                                    The caller is expected to clear the buffer, if applicable, for security reasons.
 * @param[in]   bmm_params            Batch matmul Parameters
 *                                    Adjoint flags are currently unused and do not transpose either input; callers
 *                                    must supply the tensors in the layouts described below.
 * @param[in]   quant_params          Quantization parameters
 * @param[in]   input_lhs_dims        Input lhs tensor dimensions.
 *                                    This s8 function treats w as the row count and c as the inner dimension.
 *                                    This differs from arm_batch_matmul_f32(), so its dimension mapping must not be
 *                                    reused here.
 * @param[in]   input_lhs             Pointer to input tensor
 * @param[in]   input_rhs_dims        Input rhs tensor dimensions. The RHS must already be transposed, with w as its
 *                                    row count and c equal to input_lhs_dims->c.
 * @param[in]   input_rhs             Pointer to transposed input tensor
 * @param[in]   output_dims           Output tensor dimensions
 * @param[out]  output                Pointer to the output tensor
 *
 * @return     The function returns one of the following:
 *               - <code>ARM_CMSIS_NN_ARG_ERROR</code> if an MVE build receives an invalid context, a negative or
 *                 unrepresentable RHS row count, or a declared context size below the requirement.
 *               - <code>ARM_CMSIS_NN_SUCCESS</code> on success.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *    2. Performs row * row matrix multiplication with the RHS transposed.
 *
 */
arm_cmsis_nn_status arm_batch_matmul_s8(const cmsis_nn_context *ctx,
                                        const cmsis_nn_bmm_params *bmm_params,
                                        const cmsis_nn_per_tensor_quant_params *quant_params,
                                        const cmsis_nn_dims *input_lhs_dims,
                                        const int8_t *input_lhs,
                                        const cmsis_nn_dims *input_rhs_dims,
                                        const int8_t *input_rhs,
                                        const cmsis_nn_dims *output_dims,
                                        int8_t *output);

/**
 * @brief Batch matmul function with 16 bit input and output.
 *
 * @param[in]   ctx                   Unused: this function requires no scratch buffer and does not read or write
 *                                    ctx on any build, so ctx->buf may be NULL. Retained for signature
 *                                    compatibility with arm_batch_matmul_s8(). There is deliberately no
 *                                    arm_batch_matmul_s16_get_buffer_size(); in particular
 *                                    arm_fully_connected_s8_get_buffer_size() is not the sizer for this argument.
 *                                    If a real buffer is passed, the caller is expected to clear it, if
 *                                    applicable, for security reasons.
 * @param[in]   bmm_params            Batch matmul Parameters
 *                                    Adjoint flags are currently unused.
 * @param[in]   quant_params          Quantization parameters
 * @param[in]   input_lhs_dims        Input lhs tensor dimensions.
 *                                    This should be NHWC where LHS.C = RHS.C
 * @param[in]   input_lhs             Pointer to input tensor
 * @param[in]   input_rhs_dims        Input lhs tensor dimensions.
 *                                    This is expected to be transposed so
 *                                    should be NHWC where LHS.C = RHS.C
 * @param[in]   input_rhs             Pointer to transposed input tensor
 * @param[in]   output_dims           Output tensor dimensions
 * @param[out]  output                Pointer to the output tensor
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *    2. Performs row * row matrix multiplication with the RHS transposed.
 *
 */
arm_cmsis_nn_status arm_batch_matmul_s16(const cmsis_nn_context *ctx,
                                         const cmsis_nn_bmm_params *bmm_params,
                                         const cmsis_nn_per_tensor_quant_params *quant_params,
                                         const cmsis_nn_dims *input_lhs_dims,
                                         const int16_t *input_lhs,
                                         const cmsis_nn_dims *input_rhs_dims,
                                         const int16_t *input_rhs,
                                         const cmsis_nn_dims *output_dims,
                                         int16_t *output);

/**
 * @brief Get size of the scratch buffer required by arm_batch_matmul_s8().
 * @param[in]      input_rhs_dims          dimensions of the (transposed) rhs tensor, i.e. the same
 *                                         cmsis_nn_dims passed to arm_batch_matmul_s8()
 * @return         The function returns    required buffer size in bytes, or -1 if input_rhs_dims->w is negative
 *                                         or the required size would not fit in an int32_t
 *
 * @details    For a valid (non-negative, in-range) input_rhs_dims->w, returns input_rhs_dims->w * sizeof(int32_t)
 *             on builds with the MVE extension and 0 elsewhere. For an invalid input_rhs_dims->w, returns -1 on
 *             every build target. input_rhs_dims->w is the rhs row count, which is what the kernel-sum buffer is
 *             indexed by; sizing this buffer from any other dims (in particular with
 *             arm_fully_connected_s8_get_buffer_size(), which reads .c) writes past the allocation whenever
 *             the rhs has more rows than columns.
 *             arm_batch_matmul_s16() needs no scratch buffer and so has no corresponding sizer.
 */
int32_t arm_batch_matmul_s8_get_buffer_size(const cmsis_nn_dims *input_rhs_dims);

/**
 * @brief Get size of the scratch buffer required by arm_batch_matmul_s8() for processors with DSP extension.
 * @copydetails arm_batch_matmul_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_batch_matmul_s8_get_buffer_size().
 * @note       Also validates dims like the top-level dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_batch_matmul_s8_get_buffer_size_dsp(const cmsis_nn_dims *input_rhs_dims);

/**
 * @brief Get size of the scratch buffer required by arm_batch_matmul_s8() for Arm(R) Helium Architecture case.
 * @copydetails arm_batch_matmul_s8_get_buffer_size
 *
 * @note       Intended for compilation on Host. If compiling for an Arm target, use
 *             arm_batch_matmul_s8_get_buffer_size().
 * @note       Also validates dims like the top-level dispatcher, returning -1 for invalid values.
 *
 */
int32_t arm_batch_matmul_s8_get_buffer_size_mve(const cmsis_nn_dims *input_rhs_dims);

/**
 * @defgroup Pad Pad Layer Functions:
 *
 */

/**
 * @brief Expands the size of the input by adding constant values before and after the data, in all dimensions.
 *
 * @param[in]   input                      Pointer to input data
 * @param[out]  output                     Pointer to output data
 * @param[in]   pad_value                  Value to pad with
 * @param[in]   input_size                 Input tensor dimensions
 * @param[in]   pre_pad                           Padding to apply before data in each dimension
 * @param[in]        post_pad                   Padding to apply after data in each dimension
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_pad_s8(const int8_t *input,
                               int8_t *output,
                               const int8_t pad_value,
                               const cmsis_nn_dims *input_size,
                               const cmsis_nn_dims *pre_pad,
                               const cmsis_nn_dims *post_pad);

/**
 * @brief Expands the size of the input by adding constant values before and after the data, in all dimensions.
 *
 * @param[in]   input                      Pointer to input data
 * @param[out]  output                     Pointer to output data
 * @param[in]   pad_value                  Value to pad with
 * @param[in]   input_size                 Input tensor dimensions
 * @param[in]   pre_pad                    Padding to apply before data in each dimension
 * @param[in]   post_pad                   Padding to apply after data in each dimension
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_pad_s16(const int16_t *input,
                                int16_t *output,
                                const int16_t pad_value,
                                const cmsis_nn_dims *input_size,
                                const cmsis_nn_dims *pre_pad,
                                const cmsis_nn_dims *post_pad);

/**
 * @defgroup Reduction Reduction Functions
 *
 */

/**
 * @brief Computes the mean of the input tensor along the specified axis.
 * The output multipler and shift must have the output count folded into them.
 *
 * @param[in]   input_data          Pointer to input tensor
 * @param[in]   input_dims          Input tensor dimensions
 * @param[in]   input_offset        Input offset
 * @param[in]   axis_dims           Axis dimensions to compute mean over
 * @param[out]  output_data         Pointer to output tensor
 * @param[in]   output_dims         Output tensor dimensions: @p input_dims with each reduced axis set to 1, also
 *                                  when the model drops the reduced axes ([N, H, W, C] reduced over H and W is
 *                                  [N, 1, 1, C])
 * @param[in]   out_offset          Output offset
 * @param[in]   out_mult            Output quantization multiplier
 * @param[in]   out_shift           Output quantization shift
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_mean_s8(const int8_t *input_data,
                                const cmsis_nn_dims *input_dims,
                                const int32_t input_offset,
                                const cmsis_nn_dims *axis_dims,
                                int8_t *output_data,
                                const cmsis_nn_dims *output_dims,
                                const int32_t out_offset,
                                const int32_t out_mult,
                                const int32_t out_shift);

/**
 * @brief Computes the mean of the input tensor along the specified axis.
 * The output multipler and shift must have the output count folded into them.
 *
 * @param[in]   input_data          Pointer to input tensor
 * @param[in]   input_dims          Input tensor dimensions
 * @param[in]   input_offset        Input offset
 * @param[in]   axis_dims           Axis dimensions to compute mean over
 * @param[out]  output_data         Pointer to output tensor
 * @param[in]   output_dims         Output tensor dimensions
 * @param[in]   out_offset          Output offset
 * @param[in]   out_mult            Output quantization multiplier
 * @param[in]   out_shift           Output quantization shift
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_mean_s16(const int16_t *input_data,
                                 const cmsis_nn_dims *input_dims,
                                 const int32_t input_offset,
                                 const cmsis_nn_dims *axis_dims,
                                 int16_t *output_data,
                                 const cmsis_nn_dims *output_dims,
                                 const int32_t out_offset,
                                 const int32_t out_mult,
                                 const int32_t out_shift);

/**
 * @brief Compute ArgMax indices of an s8 tensor along a specific axis.
 * @param[in]  input_data     Pointer to input tensor
 * @param[in]  input_dims     Input tensor dimensions (NHWC layout)
 * @param[in]  axis           Reduction axis in range [0, 3]
 * @param[out] output_data    Pointer to output indices (int32_t)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> for a valid axis,
 *             otherwise <code>ARM_CMSIS_NN_ARG_ERROR</code>.
 */
arm_cmsis_nn_status
arm_argmax_s8(const int8_t *input_data, const cmsis_nn_dims *input_dims, const int32_t axis, int32_t *output_data);

/**
 * @brief Compute ArgMin indices of an s8 tensor along a specific axis.
 * @param[in]  input_data     Pointer to input tensor
 * @param[in]  input_dims     Input tensor dimensions (NHWC layout)
 * @param[in]  axis           Reduction axis in range [0, 3]
 * @param[out] output_data    Pointer to output indices (int32_t)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> for a valid axis,
 *             otherwise <code>ARM_CMSIS_NN_ARG_ERROR</code>.
 */
arm_cmsis_nn_status
arm_argmin_s8(const int8_t *input_data, const cmsis_nn_dims *input_dims, const int32_t axis, int32_t *output_data);

/**
 * @brief Compute ArgMax indices of an s16 tensor along a specific axis.
 * @param[in]  input_data     Pointer to input tensor
 * @param[in]  input_dims     Input tensor dimensions (NHWC layout)
 * @param[in]  axis           Reduction axis in range [0, 3]
 * @param[out] output_data    Pointer to output indices (int32_t)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> for a valid axis,
 *             otherwise <code>ARM_CMSIS_NN_ARG_ERROR</code>.
 */
arm_cmsis_nn_status
arm_argmax_s16(const int16_t *input_data, const cmsis_nn_dims *input_dims, const int32_t axis, int32_t *output_data);

/**
 * @brief Compute ArgMin indices of an s16 tensor along a specific axis.
 * @param[in]  input_data     Pointer to input tensor
 * @param[in]  input_dims     Input tensor dimensions (NHWC layout)
 * @param[in]  axis           Reduction axis in range [0, 3]
 * @param[out] output_data    Pointer to output indices (int32_t)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code> for a valid axis,
 *             otherwise <code>ARM_CMSIS_NN_ARG_ERROR</code>.
 */
arm_cmsis_nn_status
arm_argmin_s16(const int16_t *input_data, const cmsis_nn_dims *input_dims, const int32_t axis, int32_t *output_data);

/**
 * @brief Computes the max of the input tensor along the specified axis.
 *
 * @param[in]   input_data          Pointer to input tensor
 * @param[in]   input_dims          Input tensor dimensions
 * @param[in]   axis_dims           Axis dimensions to compute mean over
 * @param[out]  output_data         Pointer to output tensor
 * @param[in]   output_dims         Output tensor dimensions
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_reduce_max_s8(const int8_t *input_data,
                                      const cmsis_nn_dims *input_dims,
                                      const cmsis_nn_dims *axis_dims,
                                      int8_t *output_data,
                                      const cmsis_nn_dims *output_dims);

/**
 * @brief Computes the max of the input tensor along the specified axis.
 *
 * @param[in]   input_data          Pointer to input tensor
 * @param[in]   input_dims          Input tensor dimensions
 * @param[in]   axis_dims           Axis dimensions to compute mean over
 * @param[out]  output_data         Pointer to output tensor
 * @param[in]   output_dims         Output tensor dimensions
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_reduce_max_s16(const int16_t *input_data,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *axis_dims,
                                       int16_t *output_data,
                                       const cmsis_nn_dims *output_dims);

/**
 * @brief Computes the min of the input tensor along the specified axis.
 *
 * @param[in]   input_data          Pointer to input tensor
 * @param[in]   input_dims          Input tensor dimensions
 * @param[in]   axis_dims           Axis dimensions to compute mean over
 * @param[out]  output_data         Pointer to output tensor
 * @param[in]   output_dims         Output tensor dimensions
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_reduce_min_s8(const int8_t *input_data,
                                      const cmsis_nn_dims *input_dims,
                                      const cmsis_nn_dims *axis_dims,
                                      int8_t *output_data,
                                      const cmsis_nn_dims *output_dims);

/**
 * @brief Computes the min of the input tensor along the specified axis.
 *
 * @param[in]   input_data          Pointer to input tensor
 * @param[in]   input_dims          Input tensor dimensions
 * @param[in]   axis_dims           Axis dimensions to compute mean over
 * @param[out]  output_data         Pointer to output tensor
 * @param[in]   output_dims         Output tensor dimensions
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_reduce_min_s16(const int16_t *input_data,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *axis_dims,
                                       int16_t *output_data,
                                       const cmsis_nn_dims *output_dims);
/**
 * @defgroup Quantization Quantization Functions:
 *
 */

/**
 * @brief Quantize a floating-point array into int8_t format.
 * @param[in]   input       Pointer to the input float array.
 * @param[out]  output      Pointer to the output int8_t array.
 * @param[in]   size        Number of elements in the arrays.
 * @param[in]   zero_point  Zero point (offset) to apply during quantization.
 * @param[in]   scale       Scale factor to apply during quantization. Must be a positive finite number. A scale
 *                         that is zero, negative, NaN, Inf, or small enough that its reciprocal overflows is
 *                         unsupported, and the result is then unspecified: the scalar and Helium legs are not
 *                         guaranteed to agree for such a scale. Denormal inputs are likewise unspecified: the
 *                         Helium leg flushes them to zero, so the two legs are not guaranteed to agree for a
 *                         denormal input at any scale. Screen denormals if you need them to match.
 *
 * @return     ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR when @p zero_point lies outside the int8_t range.
 *             Values round half away from zero and saturate to the int8_t range after the zero point is applied;
 *             NaN maps to @p zero_point.
 */
arm_cmsis_nn_status
arm_quantize_f32_s8(const float *input, int8_t *output, int32_t size, int32_t zero_point, float scale);

/**
 * @brief Quantize a floating-point array into int16_t format.
 * @param[in]   input       Pointer to the input float array.
 * @param[out]  output      Pointer to the output int16_t array.
 * @param[in]   size        Number of elements in the arrays.
 * @param[in]   zero_point  Zero point (offset) to apply during quantization.
 * @param[in]   scale       Scale factor to apply during quantization. Must be a positive finite number. A scale
 *                         that is zero, negative, NaN, Inf, or small enough that its reciprocal overflows is
 *                         unsupported, and the result is then unspecified: the scalar and Helium legs are not
 *                         guaranteed to agree for such a scale. Denormal inputs are likewise unspecified: the
 *                         Helium leg flushes them to zero, so the two legs are not guaranteed to agree for a
 *                         denormal input at any scale. Screen denormals if you need them to match.
 *
 * @return     ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR when @p zero_point lies outside the int16_t range.
 *             Values round half away from zero and saturate to the int16_t range after the zero point is applied;
 *             NaN maps to @p zero_point.
 */
arm_cmsis_nn_status
arm_quantize_f32_s16(const float *input, int16_t *output, int32_t size, int32_t zero_point, float scale);

/**
 * @brief Requantize an int8_t array to another int8_t range with a different scale.
 * @param[in]   input                   Pointer to the input int8_t array.
 * @param[out]  output                  Pointer to the output int8_t array.
 * @param[in]   size                    Number of elements in the arrays. A nonpositive size performs no accesses.
 * @param[in]   effective_scale_multiplier   Nonnegative Q31 multiplier in [0, INT32_MAX].
 * @param[in]   effective_scale_shift   Scale exponent in [-31, 30]; positive values increase the scale.
 * @param[in]   input_zeropoint         Zero point of the input data, in [-128, 127].
 * @param[in]   output_zeropoint        Zero point of the output data, in [-128, 127].
 *
 * @note       Scale and zero-point ranges are caller preconditions; they are not checked.
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 */
arm_cmsis_nn_status arm_requantize_s8_s8(const int8_t *input,
                                         int8_t *output,
                                         int32_t size,
                                         int32_t effective_scale_multiplier,
                                         int32_t effective_scale_shift,
                                         int32_t input_zeropoint,
                                         int32_t output_zeropoint);

/**
 * @brief Requantize an int8_t array to a uint8_t range with a different scale.
 * @param[in]   input                   Pointer to the input int8_t array.
 * @param[out]  output                  Pointer to the output uint8_t array.
 * @param[in]   size                    Number of elements in the arrays. A nonpositive size performs no accesses.
 * @param[in]   effective_scale_multiplier   Nonnegative Q31 multiplier in [0, INT32_MAX].
 * @param[in]   effective_scale_shift   Scale exponent in [-31, 30]; positive values increase the scale.
 * @param[in]   input_zeropoint         Zero point of the input data, in [-128, 127].
 * @param[in]   output_zeropoint        Zero point of the output data, in [0, 255].
 *
 * @note       Scale and zero-point ranges are caller preconditions; they are not checked.
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 *
 * @details    Computes the same value as arm_requantize_s8_s8() before saturating it to [0, 255].
 */
arm_cmsis_nn_status arm_requantize_s8_u8(const int8_t *input,
                                         uint8_t *output,
                                         int32_t size,
                                         int32_t effective_scale_multiplier,
                                         int32_t effective_scale_shift,
                                         int32_t input_zeropoint,
                                         int32_t output_zeropoint);

/**
 * @brief Requantize a uint8_t array to an int8_t range with a different scale.
 * @param[in]   input                   Pointer to the input uint8_t array.
 * @param[out]  output                  Pointer to the output int8_t array.
 * @param[in]   size                    Number of elements in the arrays. A nonpositive size performs no accesses.
 * @param[in]   effective_scale_multiplier   Nonnegative Q31 multiplier in [0, INT32_MAX].
 * @param[in]   effective_scale_shift   Scale exponent in [-31, 30]; positive values increase the scale.
 * @param[in]   input_zeropoint         Zero point of the input data, in [0, 255].
 * @param[in]   output_zeropoint        Zero point of the output data, in [-128, 127].
 *
 * @note       Scale and zero-point ranges are caller preconditions; they are not checked.
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 *
 * @details    Computes the same value as arm_requantize_s8_s8(), with each input element read as uint8_t.
 */
arm_cmsis_nn_status arm_requantize_u8_s8(const uint8_t *input,
                                         int8_t *output,
                                         int32_t size,
                                         int32_t effective_scale_multiplier,
                                         int32_t effective_scale_shift,
                                         int32_t input_zeropoint,
                                         int32_t output_zeropoint);

/**
 * @brief Requantize an int16_t array to another int16_t range with a different scale.
 * @param[in]   input                   Pointer to the input int16_t array.
 * @param[out]  output                  Pointer to the output int16_t array.
 * @param[in]   size                    Number of elements in the arrays. A nonpositive size performs no accesses.
 * @param[in]   effective_scale_multiplier   Nonnegative Q31 multiplier in [0, INT32_MAX].
 * @param[in]   effective_scale_shift   Scale exponent in [-31, 30]; positive values increase the scale.
 * @param[in]   input_zeropoint         Zero point of the input data, in [-32768, 32767].
 * @param[in]   output_zeropoint        Zero point of the output data, in [-32768, 32767].
 *
 * @note       Scale and zero-point ranges are caller preconditions; they are not checked.
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</CODE>
 */
arm_cmsis_nn_status arm_requantize_s16_s16(const int16_t *input,
                                           int16_t *output,
                                           int32_t size,
                                           int32_t effective_scale_multiplier,
                                           int32_t effective_scale_shift,
                                           int32_t input_zeropoint,
                                           int32_t output_zeropoint);

/**
 * @brief Dequantize an int8_t array back to floating-point format.
 * @param[in]   input       Pointer to the input int8_t array.
 * @param[out]  output      Pointer to the output float array.
 * @param[in]   size        Nonnegative number of elements. Zero performs no tensor accesses.
 * @param[in]   zero_point  Zero point of the input data, in [-128, 127].
 * @param[in]   scale       Scale factor that was used during quantization. Not validated.
 *
 * @note Negative size or an out-of-range zero point is rejected before tensor accesses.
 *       For positive size, input and output must
 *       provide the stated number of elements in valid, nonoverlapping storage; output must be float-aligned.
 *       Each output is computed as (input[i] - zero_point) * scale, with the integer difference converted to float.
 *       MVE floating-point assembly is used with ARM_MATH_MVEF and without ARM_MATH_AUTOVECTORIZE; otherwise
 *       the C loop is used. Subnormal or NaN scales and nondefault floating-point rounding/control settings
 *       can give different results across these paths. NaN payload preservation and bitwise path equivalence
 *       are not guaranteed; scalar results also depend on the compiler's floating-point options.
 *
 * @return     ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR, with nothing written, when @p size is negative or
 *             @p zero_point lies outside the int8_t range.
 */
arm_cmsis_nn_status
arm_dequantize_s8_f32(const int8_t *input, float *output, int32_t size, int32_t zero_point, float scale);

/**
 * @brief Dequantize an int16_t array back to floating-point format.
 * @param[in]   input       Pointer to the input int16_t array.
 * @param[out]  output      Pointer to the output float array.
 * @param[in]   size        Nonnegative number of elements. Zero performs no tensor accesses.
 * @param[in]   zero_point  Zero point of the input data, in [-32768, 32767].
 * @param[in]   scale       Scale factor that was used during quantization. Not validated.
 *
 * @note Negative size or an out-of-range zero point is rejected before tensor accesses.
 *       For positive size, input and output must
 *       provide the stated number of elements in valid, nonoverlapping storage; output must be float-aligned.
 *       Each output is computed as (input[i] - zero_point) * scale, with the integer difference converted to float.
 *       MVE floating-point assembly is used with ARM_MATH_MVEF and without ARM_MATH_AUTOVECTORIZE; otherwise
 *       the C loop is used. Subnormal or NaN scales and nondefault floating-point rounding/control settings
 *       can give different results across these paths. NaN payload preservation and bitwise path equivalence
 *       are not guaranteed; scalar results also depend on the compiler's floating-point options.
 *
 * @return     ARM_CMSIS_NN_SUCCESS, or ARM_CMSIS_NN_ARG_ERROR, with nothing written, when @p size is negative or
 *             @p zero_point lies outside the int16_t range.
 */
arm_cmsis_nn_status
arm_dequantize_s16_f32(const int16_t *input, float *output, int32_t size, int32_t zero_point, float scale);

/**
 * @brief Widen float16 values, given as their raw IEEE 754 binary16 bits, to float32.
 *
 * Each element gives what the path's hardware half-to-single conversion instruction gives. With FPSCR.AHP clear,
 * finite values, subnormals (normal in float32), +/-0 and +/-Inf convert exactly, whatever FPSCR.FZ and FZ16
 * hold. Needs no float16 support from the toolchain or the build (ARM_NN_ENABLE_F16 may be off), so float32 code
 * can widen stored float16 weights. The inline arm_nn_dequantize_f16_bits_f32 in arm_nnsupportfunctions.h is the
 * same conversion without the argument checks. A NaN keeps its sign and payload and comes back quiet on every path,
 * bit-exact with LiteRT's Float16BitsToFloat32, except where FPSCR.DN is set on the scalar FPU path. Paths:
 *  - MVE float16, ARM_NN_ENABLE_F16 and no ARM_MATH_AUTOVECTORIZE: the vector VCVTB (or, where the assembler
 *    needs it, the scalar form, #427, see Internal/arm_nn_vcvt_f16.h), with NaN lanes rebuilt from the input
 *    bits, so FPSCR.DN does not apply.
 *  - Otherwise, a little-endian M-profile core with an FPU: the scalar VCVTB/VCVTT, two elements per word;
 *    FPSCR.DN set gives the default NaN (0x7FC00000).
 *  - Otherwise: integer widening with the scalar VCVTB's result at reset FPSCR.
 *
 * On the two hardware paths FPSCR.AHP set reads exponent 31 as a number (on the MVE path, Inf only: a NaN pattern is
 * still rebuilt as a NaN), and a signaling NaN sets FPSCR.IOC.
 * arm_dequantize_f16_f32() calls this function. Input and output must not overlap.
 *
 * @param[in]   input       Pointer to the binary16 bit patterns.
 * @param[out]  output      Pointer to the float32 output array, 4-byte aligned like any float storage.
 * @param[in]   block_size  Number of elements (0 is a no-op).
 *
 * @return `ARM_CMSIS_NN_SUCCESS`, or `ARM_CMSIS_NN_ARG_ERROR` when @p block_size is negative or a
 *         pointer is NULL with a non-zero @p block_size.
 */
arm_cmsis_nn_status arm_dequantize_f16_bits_f32(const uint16_t *input, float *output, int32_t block_size);

/**
 * @defgroup StridedSlice Slicing Functions:
 *
 */

/**
 * @brief Strided slice function for int8 data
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
 * @param[in]   input_data         Pointer to input tensor
 * @param[out]  output_data        Pointer to output tensor
 * @param[in]   input_dims         Input tensor dimensions, each at least 1
 * @param[in]   begin_dims         Index of the first element read on each input axis
 * @param[in]   stride_dims        Step between elements read on each input axis, nonzero; negative walks backwards
 * @param[in]   output_dims        Number of elements to read on each input axis, each at least 1 (see above)
 *
 * @return     <code>ARM_CMSIS_NN_SUCCESS</code>, or <code>ARM_CMSIS_NN_ARG_ERROR</code> when a pointer is NULL, an
 *             input_dims or output_dims value is less than 1, or a stride_dims value is 0.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_strided_slice_s8(const int8_t *input_data,
                                         int8_t *output_data,
                                         const cmsis_nn_dims *const input_dims,
                                         const cmsis_nn_dims *const begin_dims,
                                         const cmsis_nn_dims *const stride_dims,
                                         const cmsis_nn_dims *const output_dims);

/**
 * @brief Strided slice function for int16 data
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
 * @param[in]   input_data         Pointer to input tensor
 * @param[out]  output_data        Pointer to output tensor
 * @param[in]   input_dims         Input tensor dimensions, each at least 1
 * @param[in]   begin_dims         Index of the first element read on each input axis
 * @param[in]   stride_dims        Step between elements read on each input axis, nonzero; negative walks backwards
 * @param[in]   output_dims        Number of elements to read on each input axis, each at least 1 (see above)
 *
 * @return     <code>ARM_CMSIS_NN_SUCCESS</code>, or <code>ARM_CMSIS_NN_ARG_ERROR</code> when a pointer is NULL, an
 *             input_dims or output_dims value is less than 1, or a stride_dims value is 0.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_strided_slice_s16(const int16_t *input_data,
                                          int16_t *output_data,
                                          const cmsis_nn_dims *const input_dims,
                                          const cmsis_nn_dims *const begin_dims,
                                          const cmsis_nn_dims *const stride_dims,
                                          const cmsis_nn_dims *const output_dims);

/**
 * @brief Strided slice function for int32 data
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
 * @param[in]   input_data         Pointer to input tensor
 * @param[out]  output_data        Pointer to output tensor
 * @param[in]   input_dims         Input tensor dimensions, each at least 1
 * @param[in]   begin_dims         Index of the first element read on each input axis
 * @param[in]   stride_dims        Step between elements read on each input axis, nonzero; negative walks backwards
 * @param[in]   output_dims        Number of elements to read on each input axis, each at least 1 (see above)
 *
 * @return     <code>ARM_CMSIS_NN_SUCCESS</code>, or <code>ARM_CMSIS_NN_ARG_ERROR</code> when a pointer is NULL, an
 *             input_dims or output_dims value is less than 1, or a stride_dims value is 0.
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_strided_slice_s32(const int32_t *input_data,
                                          int32_t *output_data,
                                          const cmsis_nn_dims *const input_dims,
                                          const cmsis_nn_dims *const begin_dims,
                                          const cmsis_nn_dims *const stride_dims,
                                          const cmsis_nn_dims *const output_dims);

/**
 * @defgroup Gather Gather Functions:
 *
 */

/**
 * @brief Gather elements along an axis for int8 tensors.
 *
 * @param[in]   input_data      Pointer to input tensor data
 * @param[in]   input_dims      Input tensor dimensions
 * @param[in]   indices_data    Pointer to indices tensor data (int32)
 * @param[in]   indices_dims    Indices tensor dimensions
 * @param[in]   params          Pointer to gather parameters
 * @param[out]  output_data     Pointer to output tensor data
 * @param[in]   output_dims     Output tensor dimensions
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_gather_s8(const int8_t *input_data,
                                  const cmsis_nn_dims *input_dims,
                                  const int32_t *indices_data,
                                  const cmsis_nn_dims *indices_dims,
                                  const cmsis_nn_gather_params *params,
                                  int8_t *output_data,
                                  const cmsis_nn_dims *output_dims);

/**
 * @brief Gather elements along an axis for int16 tensors.
 *
 * @param[in]   input_data      Pointer to input tensor data
 * @param[in]   input_dims      Input tensor dimensions
 * @param[in]   indices_data    Pointer to indices tensor data (int32)
 * @param[in]   indices_dims    Indices tensor dimensions
 * @param[in]   params          Pointer to gather parameters
 * @param[out]  output_data     Pointer to output tensor data
 * @param[in]   output_dims     Output tensor dimensions
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_gather_s16(const int16_t *input_data,
                                   const cmsis_nn_dims *input_dims,
                                   const int32_t *indices_data,
                                   const cmsis_nn_dims *indices_dims,
                                   const cmsis_nn_gather_params *params,
                                   int16_t *output_data,
                                   const cmsis_nn_dims *output_dims);

/**
 * @brief Gather_nd slices for int8 tensors.
 *
 * @param[in]   params_data     Pointer to params tensor data
 * @param[in]   params_dims     Params tensor dimensions
 * @param[in]   indices_data    Pointer to indices tensor data (int32)
 * @param[in]   indices_dims    Indices tensor dimensions
 * @param[in]   params          Pointer to gather_nd parameters
 * @param[out]  output_data     Pointer to output tensor data
 * @param[in]   output_dims     Output tensor dimensions
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_gather_nd_s8(const int8_t *params_data,
                                     const cmsis_nn_dims *params_dims,
                                     const int32_t *indices_data,
                                     const cmsis_nn_dims *indices_dims,
                                     const cmsis_nn_gather_nd_params *params,
                                     int8_t *output_data,
                                     const cmsis_nn_dims *output_dims);

/**
 * @brief Gather_nd slices for int16 tensors.
 *
 * @param[in]   params_data     Pointer to params tensor data
 * @param[in]   params_dims     Params tensor dimensions
 * @param[in]   indices_data    Pointer to indices tensor data (int32)
 * @param[in]   indices_dims    Indices tensor dimensions
 * @param[in]   params          Pointer to gather_nd parameters
 * @param[out]  output_data     Pointer to output tensor data
 * @param[in]   output_dims     Output tensor dimensions
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *
 */
arm_cmsis_nn_status arm_gather_nd_s16(const int16_t *params_data,
                                      const cmsis_nn_dims *params_dims,
                                      const int32_t *indices_data,
                                      const cmsis_nn_dims *indices_dims,
                                      const cmsis_nn_gather_nd_params *params,
                                      int16_t *output_data,
                                      const cmsis_nn_dims *output_dims);

/**
 * @defgroup Tile Tile Functions:
 *
 */

/**
 * @brief Tile an int8 tensor along each dimension.
 *
 * @param[in]   input       Pointer to input tensor data
 * @param[in]   params      Pointer to tile parameters (rank, input_shape, multiples)
 * @param[out]  output      Pointer to output tensor data (pre-allocated by caller)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Supported framework: TensorFlow Lite Micro
 *    2. Maximum rank: 8
 *
 */
arm_cmsis_nn_status arm_tile_s8(const int8_t *input, const cmsis_nn_tile_params *params, int8_t *output);

/**
 * @brief Tile an int16 tensor along each dimension.
 *
 * @param[in]   input       Pointer to input tensor data
 * @param[in]   params      Pointer to tile parameters (rank, input_shape, multiples)
 * @param[out]  output      Pointer to output tensor data (pre-allocated by caller)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_tile_s16(const int16_t *input, const cmsis_nn_tile_params *params, int16_t *output);

/**
 * @defgroup Broadcast Broadcast Functions:
 *
 */

/**
 * @brief Broadcast an int8 tensor to a target shape.
 *
 * @param[in]   input       Pointer to input tensor data
 * @param[in]   params      Pointer to broadcast parameters (rank, input/output shapes)
 * @param[out]  output      Pointer to output tensor data (pre-allocated by caller)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 * @details
 *    1. Input dimensions must be 1 or match the output dimension for each axis.
 *    2. Maximum rank: 8
 *
 */
arm_cmsis_nn_status
arm_broadcast_to_s8(const int8_t *input, const cmsis_nn_broadcast_to_params *params, int8_t *output);

/**
 * @brief Broadcast an int16 tensor to a target shape.
 *
 * @param[in]   input       Pointer to input tensor data
 * @param[in]   params      Pointer to broadcast parameters (rank, input/output shapes)
 * @param[out]  output      Pointer to output tensor data (pre-allocated by caller)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status
arm_broadcast_to_s16(const int16_t *input, const cmsis_nn_broadcast_to_params *params, int16_t *output);

/**
 * @defgroup ScatterND ScatterND Functions:
 *
 */

/**
 * @brief Scatter updates into a zero-initialized output tensor for int8.
 *
 * @details Supply dense row-major strides in elements for the indexed dimensions. An empty trailing
 *          slice has zero output size and zero indexed strides. Coordinates must still be nonnegative;
 *          the caller must check their upper bounds since the strides do not encode those extents.
 *
 * @param[in]   indices     Pointer to indices data (int32, shape [num_updates, index_depth])
 * @param[in]   updates     Pointer to updates data
 * @param[in]   params      Pointer to scatter_nd parameters
 * @param[out]  output      Pointer to output tensor data (pre-allocated by caller)
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR for invalid parameters or an
 *             coordinate outside the bounds described above. Earlier updates may already have been applied on error.
 *
 */
arm_cmsis_nn_status arm_scatter_nd_s8(const int32_t *indices,
                                      const int8_t *updates,
                                      const cmsis_nn_scatter_nd_params *params,
                                      int8_t *output);

/**
 * @brief Scatter updates into a zero-initialized output tensor for int16.
 *
 * @param[in]   indices     Pointer to indices data (int32, shape [num_updates, index_depth])
 * @param[in]   updates     Pointer to updates data
 * @param[in]   params      Pointer to scatter_nd parameters
 * @param[out]  output      Pointer to output tensor data (pre-allocated by caller)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_scatter_nd_s16(const int32_t *indices,
                                       const int16_t *updates,
                                       const cmsis_nn_scatter_nd_params *params,
                                       int16_t *output);

/**
 * @defgroup MirrorPad Mirror Pad Functions:
 *
 */

/**
 * @brief Mirror-pad an int8 tensor (REFLECT or SYMMETRIC mode).
 *
 * @param[in]   input       Pointer to input tensor data
 * @param[in]   params      Pointer to mirror_pad parameters
 * @param[out]  output      Pointer to output tensor data (pre-allocated by caller)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_mirror_pad_s8(const int8_t *input, const cmsis_nn_mirror_pad_params *params, int8_t *output);

/**
 * @brief Mirror-pad an int16 tensor (REFLECT or SYMMETRIC mode).
 *
 * @param[in]   input       Pointer to input tensor data
 * @param[in]   params      Pointer to mirror_pad parameters
 * @param[out]  output      Pointer to output tensor data (pre-allocated by caller)
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_mirror_pad_s16(const int16_t *input, const cmsis_nn_mirror_pad_params *params, int16_t *output);

/**
 * @defgroup Select Select/Where Functions:
 *
 */

/**
 * @brief WHERE operator: return coordinates of non-zero elements in condition.
 *
 * @param[in]   condition   Pointer to condition tensor data (int8, non-zero = true)
 * @param[in]   params      Pointer to where parameters (rank, shape)
 * @param[out]  output      Pointer to output coordinates (int64, shape [max_true, rank])
 * @param[out]  num_true    Number of true elements found
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status
arm_where_s8(const int8_t *condition, const cmsis_nn_where_params *params, int64_t *output, int32_t *num_true);

/**
 * @brief WHERE operator: return coordinates of non-zero elements in condition (int16).
 *
 * @param[in]   condition   Pointer to condition tensor data (int16, non-zero = true)
 * @param[in]   params      Pointer to where parameters (rank, shape)
 * @param[out]  output      Pointer to output coordinates (int64, shape [max_true, rank])
 * @param[out]  num_true    Number of true elements found
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status
arm_where_s16(const int16_t *condition, const cmsis_nn_where_params *params, int64_t *output, int32_t *num_true);

/**
 * @brief SELECT_V2 with broadcast or strided INT32 values and a BOOL condition.
 *
 * Rank is 1..8; represent a scalar as shape [1]. Output extents must be positive.
 * Strides are nonnegative element offsets, with zero broadcasting that dimension.
 * Output bytes and the maximum reachable input byte spans must fit INT32_MAX.
 * NULL pointers, invalid rank/extents/strides or overflow return ARG_ERROR before
 * output writes. The caller supplies valid bool representations, naturally aligned
 * and adequately sized buffers, and output disjoint from inputs/metadata.
 * Values are copied exactly; no quantization, scratch or float support is required.
 *
 * @param[in] condition Boolean condition buffer.
 * @param[in] x Values selected by true.
 * @param[in] y Values selected by false.
 * @param[in] params Rank, output shape and input element strides.
 * @param[out] output Contiguous INT32 result buffer.
 * @return ARM_CMSIS_NN_SUCCESS or ARM_CMSIS_NN_ARG_ERROR.
 */
arm_cmsis_nn_status arm_select_v2_s32(const bool *condition,
                                      const int32_t *x,
                                      const int32_t *y,
                                      const cmsis_nn_select_v2_params *params,
                                      int32_t *output);

/**
 * @brief SELECT_V2 with broadcast for int8 tensors.
 *
 * @param[in]   condition   Pointer to condition tensor data (bool)
 * @param[in]   x           Pointer to x tensor data (selected when condition is true)
 * @param[in]   y           Pointer to y tensor data (selected when condition is false)
 * @param[in]   params      Pointer to select_v2 parameters (broadcast strides)
 * @param[out]  output      Pointer to output tensor data
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_select_v2_s8(const bool *condition,
                                     const int8_t *x,
                                     const int8_t *y,
                                     const cmsis_nn_select_v2_params *params,
                                     int8_t *output);

/**
 * @brief SELECT_V2 with broadcast for int16 tensors.
 *
 * @param[in]   condition   Pointer to condition tensor data (bool)
 * @param[in]   x           Pointer to x tensor data
 * @param[in]   y           Pointer to y tensor data
 * @param[in]   params      Pointer to select_v2 parameters (broadcast strides)
 * @param[out]  output      Pointer to output tensor data
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_select_v2_s16(const bool *condition,
                                      const int16_t *x,
                                      const int16_t *y,
                                      const cmsis_nn_select_v2_params *params,
                                      int16_t *output);

/**
 * @defgroup ReverseSequence ReverseSequence Functions:
 *
 */

/**
 * @brief Reverse variable-length sequences along a dimension for int8.
 *
 * @details The sequence and batch axes must be distinct.
 *
 * @param[in]   input         Pointer to input tensor data
 * @param[in]   seq_lengths   Pointer to per-batch sequence lengths (int32)
 * @param[in]   params        Pointer to reverse_sequence parameters
 * @param[out]  output        Pointer to output tensor data
 *
 * @return     ARM_CMSIS_NN_SUCCESS on success, or ARM_CMSIS_NN_ARG_ERROR for invalid parameters or a
 *             sequence length outside [0, shape[seq_dim]].
 *
 */
arm_cmsis_nn_status arm_reverse_sequence_s8(const int8_t *input,
                                            const int32_t *seq_lengths,
                                            const cmsis_nn_reverse_sequence_params *params,
                                            int8_t *output);

/**
 * @brief Reverse variable-length sequences along a dimension for int16.
 *
 * @param[in]   input         Pointer to input tensor data
 * @param[in]   seq_lengths   Pointer to per-batch sequence lengths (int32)
 * @param[in]   params        Pointer to reverse_sequence parameters
 * @param[out]  output        Pointer to output tensor data
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_reverse_sequence_s16(const int16_t *input,
                                             const int32_t *seq_lengths,
                                             const cmsis_nn_reverse_sequence_params *params,
                                             int16_t *output);

/**
 * @defgroup DynamicUpdateSlice DynamicUpdateSlice Functions:
 *
 */

/**
 * @brief Update a slice of an int8 operand tensor at runtime-determined indices.
 *
 * @param[in]   operand       Pointer to operand tensor data (copied to output first)
 * @param[in]   update        Pointer to update tensor data
 * @param[in]   start_indices Pointer to start index per dimension (int32, length = rank)
 * @param[in]   params        Pointer to dynamic_update_slice parameters
 * @param[out]  output        Pointer to output tensor data
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_dynamic_update_slice_s8(const int8_t *operand,
                                                const int8_t *update,
                                                const int32_t *start_indices,
                                                const cmsis_nn_dynamic_update_slice_params *params,
                                                int8_t *output);

/**
 * @brief Update a slice of an int16 operand tensor at runtime-determined indices.
 *
 * @param[in]   operand       Pointer to operand tensor data (copied to output first)
 * @param[in]   update        Pointer to update tensor data
 * @param[in]   start_indices Pointer to start index per dimension (int32, length = rank)
 * @param[in]   params        Pointer to dynamic_update_slice parameters
 * @param[out]  output        Pointer to output tensor data
 *
 * @return     The function returns <code>ARM_CMSIS_NN_SUCCESS</code>
 *
 */
arm_cmsis_nn_status arm_dynamic_update_slice_s16(const int16_t *operand,
                                                 const int16_t *update,
                                                 const int32_t *start_indices,
                                                 const cmsis_nn_dynamic_update_slice_params *params,
                                                 int16_t *output);

#ifdef __cplusplus
}
#endif

#endif /* ARM_NNFUNCTIONS_H */
