/*
 * SPDX-FileCopyrightText: Copyright 2026 Ambiq
 *
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 *
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../test_arm_nn_l2_normalization_f32.c"
#include "unity.h"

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

void test_l2_embeddings(void) { l2_embeddings(); }
void test_l2_tails(void) { l2_tails(); }
void test_l2_epsilon(void) { l2_epsilon(); }
void test_l2_nonfinite(void) { l2_nonfinite(); }
void test_l2_overflow_boundary(void) { l2_overflow_boundary(); }
void test_l2_invalid(void) { l2_invalid(); }
