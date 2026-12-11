/*
 * SPDX-FileCopyrightText: Copyright 2026 Ambiq
 *
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 *
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

/* arm_avg_pool_f32 (#630): average pooling cases in the shared pooling-window template. */

#define PW_PREFIX avg_pool_f32
#define PW_KERNEL arm_avg_pool_f32
#define PW_T float32_t
#define PW_PARAMS_T cmsis_nn_pool_params_f32
#define PW_ACT_MIN (-1000.0f)
#define PW_ACT_MAX 1000.0f
#define PW_AVG 1
#define PW_TOL 1.0e-5f
#define PW_CH 5

#include "../Utils/pool_window_cases.h"

/* Windows 5 and 7 elements wide, clipped by the padding to every width from 3 to 7: tap-row lengths on both sides of
   an unroll factor of 4, so a build that unrolled the tap loop would run its unrolled copy and its remainder. */
void avg_pool_f32_wide_windows(void)
{
    pw_fill_input();
    /* in_h, in_w, ch, k_h, k_w, stride_h, stride_w, pad_h, pad_w, out_h, out_w */
    const pw_geom cases[] = {
        {5, 7, PW_CH, 3, 5, 1, 1, 1, 2, 5, 7},
        {5, 7, PW_CH, 2, 7, 2, 2, 0, 3, 2, 4},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
    {
        pw_check_valid(&cases[i], 1);
    }
}
