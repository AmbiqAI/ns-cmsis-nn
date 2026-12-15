/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

/*
 * Ahead-of-time planning for ns-cmsis-nn layers (RFC #829), built for the host.
 *
 * A plan answers, for one layer on one target, which kernel a call reaches and what the caller must provide for it:
 * the size and role of the ctx buffer and the size of any prepared constant stream. It uses the library's own route
 * selectors (Include/Internal/arm_nn_dispatch.h) and scratch-size queries, so a planner and the firmware cannot
 * disagree. The ISA, autovectorization and rounding of the target are runtime inputs; the toolchain is fixed when
 * this library is built (a few routes and sizes depend on it at compile time) and a target naming another toolchain
 * is rejected.
 *
 * Every function validates its arguments and returns a status; a plan is written only on ARM_NN_PLAN_OK. Nothing here
 * allocates, and no size is computed in a type that can overflow.
 */

#ifndef ARM_NN_PLAN_H
#define ARM_NN_PLAN_H

#include "arm_nn_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Version of the functions and structures below; bumped on any incompatible change. */
#define ARM_NN_PLAN_ABI_VERSION 1

/** Most input elements one arm_avgpool_s8() window may cover (255 x 65537): past it the kernel's int32_t rounding
    wraps for an input of -128. */
#define ARM_NN_PLAN_AVGPOOL_S8_MAX_WINDOW 16711935

/** Instruction set the target library is built for. */
typedef enum
{
    ARM_NN_PLAN_ISA_SCALAR = 0, /**< neither ARM_MATH_DSP nor ARM_MATH_MVEI (Cortex-M0/M0+) */
    ARM_NN_PLAN_ISA_DSP = 1,    /**< ARM_MATH_DSP without ARM_MATH_MVEI (Cortex-M4/M7/M33) */
    ARM_NN_PLAN_ISA_MVE = 2     /**< ARM_MATH_MVEI (Cortex-M55/M85) */
} arm_nn_plan_isa;

/** Compiler the target library is built with. */
typedef enum
{
    ARM_NN_PLAN_TOOLCHAIN_GCC = 0,     /**< GCC, or any compiler that is not Arm Compiler 6 */
    ARM_NN_PLAN_TOOLCHAIN_ARMCLANG = 1 /**< Arm Compiler 6 */
} arm_nn_plan_toolchain;

/** The build of the target library a plan is for. */
typedef struct
{
    int32_t isa;             /**< arm_nn_plan_isa */
    int32_t autovectorize;   /**< 1 when the library is built with ARM_MATH_AUTOVECTORIZE (MVE only), else 0 */
    int32_t single_rounding; /**< 1 when the library is built with CMSIS_NN_USE_SINGLE_ROUNDING, else 0 */
    int32_t toolchain;       /**< arm_nn_plan_toolchain; must equal arm_nn_plan_toolchain_built() */
} arm_nn_plan_target;

/** Outcome of a plan. */
typedef enum
{
    ARM_NN_PLAN_OK = 0,
    ARM_NN_PLAN_E_NULL = 1,       /**< a required pointer is NULL */
    ARM_NN_PLAN_E_TARGET = 2,     /**< a target field is out of range, or names a toolchain this library is not for */
    ARM_NN_PLAN_E_SHAPE = 3,      /**< a dimension is not positive, or the dims and params disagree in a way the
                                       kernel cannot compute (output H and W need not follow from the input) */
    ARM_NN_PLAN_E_RANGE = 4,      /**< a tensor or buffer size does not fit int32_t, or a given buffer size is negative
                                       or one the call rejects */
    ARM_NN_PLAN_E_UNSUPPORTED = 5 /**< the entry declines this layer or target (ARM_CMSIS_NN_NO_IMPL_ERROR) or does
                                       not compute all of it there, or the planner does not evaluate the size query
                                       named */
} arm_nn_plan_status;

/** What the ctx argument of the planned call holds. */
typedef enum
{
    ARM_NN_PLAN_CTX_NONE = 0,       /**< not read; ctx->buf may be NULL */
    ARM_NN_PLAN_CTX_SCRATCH = 1,    /**< scratch, contents undefined between calls */
    ARM_NN_PLAN_CTX_KERNEL_SUMS = 2 /**< prepared once with arm_vector_sum_s8() and kept for every call */
} arm_nn_plan_ctx_role;

/** The plan of one call. */
typedef struct
{
    const char *kernel;     /**< name of the kernel the call reaches (static string, not owned by the caller) */
    const char *route_id;   /**< the route's id in Tests/KernelContracts/kernel_implementations.json, or NULL for a
                                 direct entry (static string) */
    int32_t route;          /**< the wrapper's route (Include/Internal/arm_nn_dispatch.h), or -1 for a direct entry */
    int32_t ctx_role;       /**< arm_nn_plan_ctx_role */
    int32_t ctx_bytes;      /**< bytes ctx->buf must hold; 0 with ARM_NN_PLAN_CTX_NONE */
    int32_t prepared_bytes; /**< bytes of a prepared stream that replaces the filter data, else 0 */
} arm_nn_plan_result;

/**
 * Operands of one size query, named as the query's parameters. A query reads the operands it takes; every other one
 * must be NULL.
 */
typedef struct
{
    const cmsis_nn_dw_conv_params *dw_conv_params;
    const cmsis_nn_dims *input_dims;
    const cmsis_nn_dims *filter_dims;
    const cmsis_nn_dims *output_dims;
    const int32_t *dim_dst_width;
    const int32_t *ch_src;
} arm_nn_plan_size_operands;

/** ARM_NN_PLAN_ABI_VERSION of the library. */
int32_t arm_nn_plan_abi_version(void);

/** The arm_nn_plan_toolchain this library plans for. */
int32_t arm_nn_plan_toolchain_built(void);

/**
 * @brief Plan arm_depthwise_conv_wrapper_s8().
 *
 * Dims: input [N, H, W, C_IN], filter [1, H, W, C_OUT], output [N, H, W, C_OUT] with C_OUT = C_IN * ch_mult.
 * ctx is scratch sized as arm_depthwise_conv_wrapper_s8_get_buffer_size() for the target. A layer the selected
 * kernel rejects on the target (ARM_CMSIS_NN_ARG_ERROR: the generic kernel's uint16_t values and int16_t tap index,
 * the DSP channelwise kernel's uint16_t channel and tap counts, the limits of the convolution the to_conv route runs)
 * is ARM_NN_PLAN_E_RANGE, as is a layer whose weight sums (arm_convolve_s8_get_weights_sum_size(), read by the MVE
 * opt and to_conv routes) do not fit int32_t bytes. Output H and W need not follow from the input geometry: the
 * kernels count a tap outside the input as padding, as the reference does, except that arm_depthwise_conv_3x3_s8()
 * reads every output column's centre tap unchecked, so on the conv_3x3 route a layer with
 * (output W - 1) * stride.w - padding.w + 1 >= input W is ARM_NN_PLAN_E_SHAPE.
 */
arm_nn_plan_status arm_nn_plan_depthwise_conv_wrapper_s8(const arm_nn_plan_target *target,
                                                         const cmsis_nn_dw_conv_params *dw_conv_params,
                                                         const cmsis_nn_dims *input_dims,
                                                         const cmsis_nn_dims *filter_dims,
                                                         const cmsis_nn_dims *output_dims,
                                                         arm_nn_plan_result *plan);

/**
 * @brief Plan arm_depthwise_conv_s8_opt(), which runs its planar path or its channelwise path.
 *
 * Dims: input [N, H, W, C], filter [1, H, W, C], output [N, H, W, C]; ch_mult must be 1, dilation.h 1 and dilation.w
 * positive, as the entry requires on every build. ctx_size is the ctx->size of a call whose ctx->buf and
 * weight_sum_ctx->buf are set: the planar path needs its plane to fit it, and the channelwise path rejects a
 * non-zero ctx_size below its scratch, and a layer past its kernel's limits on the target (ARM_NN_PLAN_E_RANGE). The
 * planar path takes N == 1 only, and the DSP and MVE channelwise kernels compute only the first batch, so N != 1 on
 * those targets is ARM_NN_PLAN_E_UNSUPPORTED; a scalar target runs arm_depthwise_conv_s8(), which takes any N. The
 * plan's ctx_bytes is arm_depthwise_conv_s8_opt_get_buffer_size() for the target. Weight sums past int32_t bytes on
 * MVE are ARM_NN_PLAN_E_RANGE. Output H and W need not follow from the input geometry: every path counts a tap
 * outside the input as padding.
 */
arm_nn_plan_status arm_nn_plan_depthwise_conv_s8_opt(const arm_nn_plan_target *target,
                                                     const cmsis_nn_dw_conv_params *dw_conv_params,
                                                     const cmsis_nn_dims *input_dims,
                                                     const cmsis_nn_dims *filter_dims,
                                                     const cmsis_nn_dims *output_dims,
                                                     int32_t ctx_size,
                                                     arm_nn_plan_result *plan);

/**
 * @brief Plan a direct call of one s8 depthwise entry, named by its implementation id in
 *        Tests/KernelContracts/kernel_implementations.json: depthwise_conv_s8, depthwise_conv_3x3_s8,
 *        depthwise_conv_s8_opt_channelwise, depthwise_conv_s8_opt_planar, depthwise_conv_s8_opt_3x3 or
 *        depthwise_conv_s8_opt_3x3_c64_s1.
 *
 * Dims as for arm_nn_plan_depthwise_conv_wrapper_s8(). A plan is written only for a layer the entry computes in full
 * on the target, with ctx->buf and weight_sum_ctx->buf set and ctx->size at least the plan's ctx_bytes: a limit the
 * entry reports (ARM_CMSIS_NN_ARG_ERROR), or one past which it computes part of the layer, is ARM_NN_PLAN_E_RANGE, or
 * ARM_NN_PLAN_E_SHAPE when it holds on every build; an entry that declines the layer or target
 * (ARM_CMSIS_NN_NO_IMPL_ERROR), or that computes only the first batch, is ARM_NN_PLAN_E_UNSUPPORTED, as is an
 * implementation id this function does not plan. The 3x3 entry's limits are those of the wrapper's conv_3x3 route,
 * including its output-width rule, and the channelwise entry takes dilation.w > 1 only where
 * arm_nn_dw_conv_opt_dilation_supported() holds.
 */
arm_nn_plan_status arm_nn_plan_depthwise_conv_s8_entry(const arm_nn_plan_target *target,
                                                       const char *implementation_id,
                                                       const cmsis_nn_dw_conv_params *dw_conv_params,
                                                       const cmsis_nn_dims *input_dims,
                                                       const cmsis_nn_dims *filter_dims,
                                                       const cmsis_nn_dims *output_dims,
                                                       arm_nn_plan_result *plan);

/**
 * @brief Plan arm_fully_connected_wrapper_s8().
 *
 * Dims: input [N, H, W, C_IN] (accumulation depth H * W * C_IN), filter [N = accumulation depth, C = output depth],
 * output [N, C_OUT]; the filter's and output's H and W are not read. On MVE ctx holds the kernel sums; elsewhere it is
 * not read.
 */
arm_nn_plan_status arm_nn_plan_fully_connected_wrapper_s8(const arm_nn_plan_target *target,
                                                          const cmsis_nn_quant_params *quant_params,
                                                          const cmsis_nn_dims *input_dims,
                                                          const cmsis_nn_dims *filter_dims,
                                                          const cmsis_nn_dims *output_dims,
                                                          arm_nn_plan_result *plan);

/**
 * @brief Plan a direct call of arm_fully_connected_s8() or arm_fully_connected_per_channel_s8(), named by its
 *        implementation id (fully_connected_s8 or fully_connected_per_channel_s8).
 *
 * Dims and ctx as for arm_nn_plan_fully_connected_wrapper_s8(); an implementation id this function does not plan is
 * ARM_NN_PLAN_E_UNSUPPORTED.
 */
arm_nn_plan_status arm_nn_plan_fully_connected_s8_entry(const arm_nn_plan_target *target,
                                                        const char *implementation_id,
                                                        const cmsis_nn_dims *input_dims,
                                                        const cmsis_nn_dims *filter_dims,
                                                        const cmsis_nn_dims *output_dims,
                                                        arm_nn_plan_result *plan);

/**
 * @brief Plan arm_fully_connected_per_channel_packed_s8(), which no wrapper reaches.
 *
 * The layer must pass arm_nn_fc_packed_s8_supported() and the target must be MVE without ARM_MATH_AUTOVECTORIZE or
 * CMSIS_NN_USE_SINGLE_ROUNDING, else ARM_NN_PLAN_E_UNSUPPORTED. The plan's prepared_bytes is the stream
 * arm_fully_connected_per_channel_packed_s8_pack() writes; ctx is not read.
 */
arm_nn_plan_status
arm_nn_plan_fully_connected_per_channel_packed_s8(const arm_nn_plan_target *target,
                                                  const cmsis_nn_fc_params *fc_params,
                                                  const cmsis_nn_per_channel_quant_params *quant_params,
                                                  const cmsis_nn_dims *filter_dims,
                                                  arm_nn_plan_result *plan);

/**
 * @brief Plan arm_avgpool_s8() (and arm_max_pool_s8() when max is 1).
 *
 * Dims: input [N, H, W, C], filter [-, H, W, -], output [N, H, W, C]. avgpool scratch is sized as
 * arm_avgpool_s8_get_buffer_size() for the target; max pooling reads no ctx. Every pooling window must overlap the
 * input and its bounds fit int32_t, as both kernels require (ARM_NN_PLAN_E_SHAPE). An average pool whose window
 * could cover more than ARM_NN_PLAN_AVGPOOL_S8_MAX_WINDOW input elements, min(K, IN) per axis, is ARM_NN_PLAN_E_RANGE.
 */
arm_nn_plan_status arm_nn_plan_pool_s8(const arm_nn_plan_target *target,
                                       int32_t max,
                                       const cmsis_nn_pool_params *pool_params,
                                       const cmsis_nn_dims *input_dims,
                                       const cmsis_nn_dims *filter_dims,
                                       const cmsis_nn_dims *output_dims,
                                       arm_nn_plan_result *plan);

/**
 * @brief Bytes a buffer size query returns for the target: the size_query.symbol of a buffer in
 *        Tests/KernelContracts/kernel_implementations.json, answered by the library's own query for the target ISA.
 *
 * Every dims operand must have positive dimensions within int32_t elements (a fully connected filter its N and C
 * only), dw_conv_params a valid window that agrees with the dims (as for arm_nn_plan_depthwise_conv_wrapper_s8()) and
 * the int32_t operands must be positive. The size is the query's answer whether or not the buffer's entry runs on the
 * target. A query that names no size in range (its -1) is ARM_NN_PLAN_E_RANGE; *bytes is written only on
 * ARM_NN_PLAN_OK.
 *
 * @return ARM_NN_PLAN_E_UNSUPPORTED for a query this planner does not evaluate, ARM_NN_PLAN_E_NULL for a missing
 *         operand the query takes, ARM_NN_PLAN_E_SHAPE for an operand it does not take.
 */
arm_nn_plan_status arm_nn_plan_buffer_bytes(const arm_nn_plan_target *target,
                                            const char *size_query,
                                            const arm_nn_plan_size_operands *operands,
                                            int32_t *bytes);

#ifdef __cplusplus
}
#endif

#endif
