# SPDX-FileCopyrightText: 2026 Ambiq
# SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK

add_cmsis_nn_unit_test_executable(test_arm_convolve_1x1_s8_dsp)
target_sources(test_arm_convolve_1x1_s8_dsp PRIVATE
    Unity/unity_test_arm_convolve_1x1_s8_dsp.c
    Unity/TestRunner/unity_test_arm_convolve_1x1_s8_dsp_runner.c)
