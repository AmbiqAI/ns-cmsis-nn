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

#include "../test_arm_float_predicates.c"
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

void test_float_predicates_reference(void) { predicates_reference(); }
void test_float_predicates_order(void) { predicates_order(); }
void test_float_predicates_tail(void) { predicates_tail(); }
void test_float_predicates_packed_mask(void) { predicates_packed_mask(); }
void test_float_predicates_strides(void) { predicates_strides(); }
void test_float_predicates_select_scalar_payload(void) { predicates_select_scalar_payload(); }
void test_float_predicates_reject(void) { predicates_reject(); }
