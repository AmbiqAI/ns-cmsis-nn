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

arm_cmsis_nn_status arm_nn_count_true(const bool *input, int32_t *output, int32_t count)
{
    if (!input || !output || count <= 0)
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }

    uint32_t total = 0;
    uint32_t i = 0;
#if defined(ARM_MATH_MVEI) && !defined(ARM_MATH_AUTOVECTORIZE)
    for (; i < (uint32_t)count; i += 16)
    {
        const mve_pred16_t pred = vctp8q((uint32_t)count - i);
        total = vaddvaq_u8(total, vldrbq_z_u8((const uint8_t *)input + i, pred));
    }
#else
    #if defined(__ARM_FEATURE_SIMD32) && !defined(ARM_MATH_AUTOVECTORIZE)
    const uint32_t end = (uint32_t)count & ~3U;
        /* USADA8 sums four one-byte Boolean values into the running count. */
        /* Bound DSP unrolling to keep ATfE firmware size predictable. */
        #if defined(__clang__)
            #pragma clang loop unroll_count(4)
        #endif
    for (; i < end; i += 4)
    {
        uint32_t packed;
        memcpy(&packed, input + i, sizeof(packed));
        total = __usada8(packed, 0, total);
    }
        #if defined(__clang__)
            #pragma clang loop unroll(disable)
        #endif
    #endif
    for (; i < (uint32_t)count; ++i)
    {
        total += input[i];
    }
#endif
    *output = (int32_t)total;
    return ARM_CMSIS_NN_SUCCESS;
}
