/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

/*
 * Route selection of the s8 wrappers, one copy shared by the wrapper, its scratch query and an ahead-of-time planner
 * (RFC #829). Each selector returns the kernel its wrapper calls for the given layer on the build described by
 * ARM_NN_ROUTE_MVEI, ARM_NN_ROUTE_AUTOVECTORIZE and ARM_NN_TOOLCHAIN_ARMCLANG. The selectors only read dims and params;
 * they do not validate them, which stays with the kernel that is selected. The buffer sizes that depend on the build
 * but have no per-ISA public query are here too, for the same readers.
 */

#ifndef ARM_NN_DISPATCH_H
#define ARM_NN_DISPATCH_H

#include "arm_nn_build_target.h"
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

/* The build a selector routes for. A library build takes its own; a host planner defines these (0 or 1) to route for a
 * target without compiling that target's intrinsics. */
#ifndef ARM_NN_ROUTE_MVEI
    #define ARM_NN_ROUTE_MVEI ARM_NN_BUILD_HAS_MVEI
#endif
#ifndef ARM_NN_ROUTE_AUTOVECTORIZE
    #define ARM_NN_ROUTE_AUTOVECTORIZE ARM_NN_BUILD_HAS_AUTOVECTORIZE
#endif

/* A wrapper calls the kernel its selector names, so the two must describe the same build. */
#define ARM_NN_ROUTES_MATCH_BUILD                                                                                      \
    ((ARM_NN_ROUTE_MVEI == ARM_NN_BUILD_HAS_MVEI) && (ARM_NN_ROUTE_AUTOVECTORIZE == ARM_NN_BUILD_HAS_AUTOVECTORIZE))

/** The kernel arm_convolve_wrapper_s8() calls. */
typedef enum
{
    ARM_NN_CONV_S8_ROUTE_1X1_FAST = 0,   /**< arm_convolve_1x1_s8_fast() */
    ARM_NN_CONV_S8_ROUTE_1X1 = 1,        /**< arm_convolve_1x1_s8() */
    ARM_NN_CONV_S8_ROUTE_1_X_N = 2,      /**< arm_convolve_1_x_n_s8() */
    ARM_NN_CONV_S8_ROUTE_1X1_OUT = 3,    /**< arm_convolve_1x1_out_s8() (MVE) */
    ARM_NN_CONV_S8_ROUTE_SMALL_CIN = 4,  /**< arm_convolve_s8_small_cin() (MVE, not AUTOVECTORIZE) */
    ARM_NN_CONV_S8_ROUTE_3X3_C16_S1 = 5, /**< arm_convolve_s8_3x3_c16_s1() (MVE, not AUTOVECTORIZE) */
    ARM_NN_CONV_S8_ROUTE_GENERIC = 6     /**< arm_convolve_s8() */
} arm_nn_conv_s8_route;

/** The kernel arm_depthwise_conv_wrapper_s8() calls. */
typedef enum
{
    ARM_NN_DW_CONV_S8_ROUTE_TO_CONV = 0,        /**< arm_depthwise_conv_to_conv_s8() (MVE, one input channel) */
    ARM_NN_DW_CONV_S8_ROUTE_3X3 = 1,            /**< arm_depthwise_conv_3x3_s8() (not MVE) */
    ARM_NN_DW_CONV_S8_ROUTE_OPT = 2,            /**< arm_depthwise_conv_s8_opt() */
    ARM_NN_DW_CONV_S8_ROUTE_GENERIC = 3,        /**< arm_depthwise_conv_s8() */
    ARM_NN_DW_CONV_S8_ROUTE_OPT_3X3 = 4,        /**< arm_depthwise_conv_s8_opt_3x3() (MVE, not AUTOVECTORIZE) */
    ARM_NN_DW_CONV_S8_ROUTE_OPT_3X3_C64_S1 = 5, /**< arm_depthwise_conv_s8_opt_3x3_c64_s1() (MVE, not AUTOVECTORIZE) */
} arm_nn_dw_conv_s8_route;
/* An opt_3x3 entry declines when ctx->size is below its scratch, including ctx->size 0, and the wrapper then runs
   arm_depthwise_conv_s8_opt(): the route is the kernel a buffer sized by
   arm_depthwise_conv_wrapper_s8_get_buffer_size() runs. */

/** The path arm_depthwise_conv_s8_opt() runs. */
typedef enum
{
    ARM_NN_DW_OPT_S8_ROUTE_PLANAR = 0,     /**< arm_depthwise_conv_s8_opt_planar() (MVE) */
    ARM_NN_DW_OPT_S8_ROUTE_CHANNELWISE = 1 /**< arm_depthwise_conv_s8_opt_channelwise() */
} arm_nn_dw_opt_s8_route;

/** The kernel arm_fully_connected_wrapper_s8() calls. */
typedef enum
{
    ARM_NN_FC_S8_ROUTE_PER_CHANNEL = 0, /**< arm_fully_connected_per_channel_s8() */
    ARM_NN_FC_S8_ROUTE_PER_TENSOR = 1   /**< arm_fully_connected_s8() */
} arm_nn_fc_s8_route;

__STATIC_FORCEINLINE arm_nn_conv_s8_route arm_nn_convolve_wrapper_s8_select(const cmsis_nn_conv_params *conv_params,
                                                                            const cmsis_nn_dims *input_dims,
                                                                            const cmsis_nn_dims *filter_dims,
                                                                            const cmsis_nn_dims *output_dims)
{
    if (arm_nn_is_convolve_1x1(conv_params, input_dims, filter_dims))
    {
        return arm_nn_is_convolve_1x1_fast(conv_params) ? ARM_NN_CONV_S8_ROUTE_1X1_FAST : ARM_NN_CONV_S8_ROUTE_1X1;
    }
    if (arm_nn_is_convolve_1_x_n(conv_params, input_dims, filter_dims) &&
        arm_nn_convolve_1_x_n_s8_padding_supported(conv_params, filter_dims, output_dims))
    {
        return ARM_NN_CONV_S8_ROUTE_1_X_N;
    }
#if ARM_NN_ROUTE_MVEI
    // MVE optimization of the Bx1x1xC case.
    if ((output_dims->h == 1) && (output_dims->w == 1) && (((int64_t)conv_params->stride.w * input_dims->c) % 4 == 0) &&
        (input_dims->c == filter_dims->c))
    {
        return ARM_NN_CONV_S8_ROUTE_1X1_OUT;
    }
#endif
#if ARM_NN_ROUTE_MVEI && !ARM_NN_ROUTE_AUTOVECTORIZE
    /* Layers in the gate of a direct entry run it, with the same result and scratch as arm_convolve_s8(). The input
       depth rejects most layers before the rest of either gate is read. */
    if (input_dims->c <= 3)
    {
        if (arm_nn_is_convolve_s8_small_cin(conv_params, input_dims, filter_dims, output_dims, NULL))
        {
            return ARM_NN_CONV_S8_ROUTE_SMALL_CIN;
        }
    }
    else if (input_dims->c == 16)
    {
        if (arm_nn_is_convolve_s8_3x3_c16_s1(conv_params, input_dims, filter_dims, NULL))
        {
            return ARM_NN_CONV_S8_ROUTE_3X3_C16_S1;
        }
    }
#endif
    return ARM_NN_CONV_S8_ROUTE_GENERIC;
}

__STATIC_FORCEINLINE arm_nn_dw_conv_s8_route
arm_nn_depthwise_conv_wrapper_s8_select(const cmsis_nn_dw_conv_params *dw_conv_params,
                                        const cmsis_nn_dims *input_dims,
                                        const cmsis_nn_dims *filter_dims,
                                        const cmsis_nn_dims *output_dims)
{
#if ARM_NN_ROUTE_MVEI
    if (input_dims->c == 1 && output_dims->c > CONVERT_DW_CONV_WITH_ONE_INPUT_CH_AND_OUTPUT_CH_ABOVE_THRESHOLD)
    {
        return ARM_NN_DW_CONV_S8_ROUTE_TO_CONV;
    }
#endif
    if (1 == dw_conv_params->ch_mult && input_dims->n == 1 &&
        arm_nn_dw_conv_opt_dilation_supported(dw_conv_params, input_dims, filter_dims, output_dims))
    {
#if !ARM_NN_ROUTE_MVEI
        if (filter_dims->w == 3 && filter_dims->h == 3 && dw_conv_params->padding.h <= 1 &&
            dw_conv_params->padding.w <= 1 && dw_conv_params->dilation.w == 1 && dw_conv_params->dilation.h == 1)
        {
            return ARM_NN_DW_CONV_S8_ROUTE_3X3;
        }
#elif !ARM_NN_ROUTE_AUTOVECTORIZE
        /* A layer in the gate of a direct 3x3 entry runs it, with the same output and weight sums as
           arm_depthwise_conv_s8_opt() and the scratch arm_depthwise_conv_wrapper_s8_get_buffer_size() adds for it. The
           filter size rejects most layers before the rest of the gate is read. */
        if (filter_dims->w == 3 && filter_dims->h == 3 &&
            arm_depthwise_conv_s8_opt_3x3_supported(dw_conv_params, input_dims, filter_dims, output_dims))
        {
            return input_dims->c == 64 && dw_conv_params->stride.h == 1 ? ARM_NN_DW_CONV_S8_ROUTE_OPT_3X3_C64_S1
                                                                        : ARM_NN_DW_CONV_S8_ROUTE_OPT_3X3;
        }
#endif
        return ARM_NN_DW_CONV_S8_ROUTE_OPT;
    }
    return ARM_NN_DW_CONV_S8_ROUTE_GENERIC;
}

/* plane_bytes is arm_nn_depthwise_conv_s8_planar_bytes() of the layer. The planar kernel runs only when the plane fits
 * ctx->size and the MVE scratch and both buffers are set; otherwise it declines and arm_depthwise_conv_s8_opt() runs
 * channelwise. */
__STATIC_FORCEINLINE arm_nn_dw_opt_s8_route arm_nn_depthwise_conv_s8_opt_select(const int32_t plane_bytes,
                                                                                const cmsis_nn_context *ctx,
                                                                                const cmsis_nn_context *weight_sum_ctx,
                                                                                const cmsis_nn_dims *input_dims,
                                                                                const cmsis_nn_dims *filter_dims)
{
#if ARM_NN_ROUTE_MVEI
    if (plane_bytes < 0 || ctx == NULL || ctx->buf == NULL || plane_bytes > ctx->size || weight_sum_ctx == NULL ||
        weight_sum_ctx->buf == NULL ||
        plane_bytes > arm_depthwise_conv_s8_opt_get_buffer_size_mve(input_dims, filter_dims))
    {
        return ARM_NN_DW_OPT_S8_ROUTE_CHANNELWISE;
    }
    return ARM_NN_DW_OPT_S8_ROUTE_PLANAR;
#else
    (void)plane_bytes;
    (void)ctx;
    (void)weight_sum_ctx;
    (void)input_dims;
    (void)filter_dims;
    return ARM_NN_DW_OPT_S8_ROUTE_CHANNELWISE;
#endif
}

/* arm_convolve_s8_get_weights_sum_size(): only MVE kernels read the sums. -1 when the size does not fit int32_t. */
__STATIC_FORCEINLINE int32_t arm_nn_convolve_s8_weights_sum_bytes(const cmsis_nn_dims *output_dims)
{
#if !ARM_NN_ROUTE_MVEI
    (void)output_dims;
    return 0;
#else
    const int64_t weights_sums_size = (int64_t)output_dims->c * (int64_t)sizeof(int32_t);

    if ((output_dims->c < 0) || (weights_sums_size > INT32_MAX))
    {
        return -1;
    }

    return (int32_t)weights_sums_size;
#endif
}

__STATIC_FORCEINLINE arm_nn_fc_s8_route
arm_nn_fully_connected_wrapper_s8_select(const cmsis_nn_quant_params *quant_params)
{
    return quant_params->is_per_channel ? ARM_NN_FC_S8_ROUTE_PER_CHANNEL : ARM_NN_FC_S8_ROUTE_PER_TENSOR;
}

#endif
