/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 *
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 *
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

arm_cmsis_nn_status arm_nn_cast_bool_s32(const bool *input, int32_t *output, int32_t count)
{
    if (!input || !output || count <= 0 || count > INT32_MAX / (int32_t)sizeof(*output))
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }

    int32_t i = 0;
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    for (; i < count; i += 4)
    {
        const mve_pred16_t pred = vctp32q(count - i);
        const uint32x4_t mask = vldrbq_z_u32((const uint8_t *)input + i, pred);
        vstrwq_p_s32(output + i, vreinterpretq_s32_u32(mask), pred);
    }
#else
    #if defined(ARM_MATH_DSP) && !defined(ARM_MATH_AUTOVECTORIZE)
        /* Bound DSP unrolling to keep ATfE firmware size predictable. */
        #if defined(__clang__)
            #pragma clang loop unroll_count(4)
        #endif
    for (; i <= count - 4; i += 4)
    {
        for (int lane = 0; lane < 4; ++lane)
        {
            output[i + lane] = input[i + lane];
        }
    }
        #if defined(__clang__)
            #pragma clang loop unroll(disable)
        #endif
    #endif
    for (; i < count; ++i)
    {
        output[i] = input[i];
    }
#endif
    return ARM_CMSIS_NN_SUCCESS;
}
