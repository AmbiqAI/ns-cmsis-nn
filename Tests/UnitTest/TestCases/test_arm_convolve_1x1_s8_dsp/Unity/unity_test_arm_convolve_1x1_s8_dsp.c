/*
 * SPDX-FileCopyrightText: 2026 Ambiq
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */
#include "../test_arm_convolve_1x1_s8_dsp.c"
#ifdef USING_FVP_CORSTONE_300
extern void uart_init(void);
#endif
void setUp(void)
{
#ifdef USING_FVP_CORSTONE_300
    uart_init();
#endif
}
void tearDown(void) {}
void test_kernel1x1_arm_convolve_1x1_s8_dsp(void) { kernel1x1_arm_convolve_1x1_s8_dsp(); }
void test_differential_arm_convolve_1x1_s8_dsp(void) { differential_arm_convolve_1x1_s8_dsp(); }
void test_arguments_arm_convolve_1x1_s8_dsp(void) { arguments_arm_convolve_1x1_s8_dsp(); }
void test_buffer_size_arm_convolve_1x1_s8_dsp(void) { buffer_size_arm_convolve_1x1_s8_dsp(); }
