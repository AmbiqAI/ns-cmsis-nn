/*
 * SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
 *
 * SPDX-License-Identifier: LicenseRef-Ambiq-Apollo-SDK
 *
 * Licensed under the Ambiq Apollo SDK License.
 * See LICENSE (root) or LICENSES/LicenseRef-Ambiq-Apollo-SDK.txt for the full text.
 */

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        arm_convolve_1x1_s8_dsp.c
 * Description:  s8 1x1 convolution with unit stride for processors with the DSP extension and no MVE.
 *
 * Target :  Arm(R) M-Profile Architecture (Cortex-M4, Cortex-M7, Cortex-M33)
 *
 * -------------------------------------------------------------------- */

#include "arm_nn_build_target.h"
#include "arm_nnfunctions.h"
#include "arm_nnsupportfunctions.h"

/**
 *  @ingroup Public
 */

/**
 * @addtogroup NNConv
 * @{
 */

/* Parameter-table entries (channel pairs) per weight tile, as arm_convolve_1x1_s8_dsp_get_buffer_size() sizes them */
#define CONV1X1_DSP_TABLE_PAIRS ARM_NN_CONV_1X1_S8_DSP_TABLE_PAIRS
/* Weight bytes per tile: every pixel pair runs over one tile of weight rows before the next, so the tile stays in a
   small NVM cache. */
#define CONV1X1_DSP_WEIGHT_TILE 8192

/* The assembly reads words at any byte address in little-endian lane order, uses r9 and enters its block loops by a
   computed branch, so it needs unaligned access, little-endian data, a free r9 (no RWPI) and no branch target
   enforcement */
#if ARM_NN_BUILD_HAS_DSP && !ARM_NN_BUILD_HAS_MVEI && !ARM_NN_BUILD_HAS_SINGLE_ROUNDING &&                             \
    defined(__ARM_FEATURE_UNALIGNED) && !defined(__ARM_BIG_ENDIAN) && !defined(__APCS_RWPI) && !defined(__ARM_RWPI) && \
    !defined(__ARM_FEATURE_BTI_DEFAULT)
    #define CONV1X1_DSP_IMPL

    /* The assembly functions are naked: their first instruction must be the first one written. Without the last two
       attributes, coverage, profiling and function-entry instrumentation (--coverage, -fprofile-arcs, -pg,
       -finstrument-functions, -fprofile-instr-generate) insert code there that overwrites argument and callee-saved
       registers. */
    #define CONV1X1_DSP_ASM __attribute__((naked, noinline, no_instrument_function, no_profile_instrument_function))

/*
 * Two pixels x two output channels per block. The pixel pair is widened once per weight tile into the scratch
 * buffer (int16, input offset folded in by SXTAB16, the two pixels interleaved per group of four columns); each
 * weight word is widened once for both pixels; 16 MACs per group of four columns.
 *
 * Per weight tile a parameter table holds one 24-byte entry per channel pair: b0, b1, X0, X1, r0, r1, where
 * X = 2 * m - 2^32 as int32 and r = -shift (dead channels, m = 0: b = 0, X = INT32_MIN, r = 32). Requantization is
 * six instructions per output and bit-identical to arm_nn_requantize() plus the output offset:
 *     t = SMMLAR(acc, X, acc + (acc >> 31)); t = (t >> r) + carry; t += out_off; SSAT #8
 * For 2^30 <= m < 2^31, acc * X = 2 * acc * m - acc * 2^32, so SMMLAR returns the rounded doubling high product h
 * plus (acc >> 31); the sign of acc stands in for the sign of h (they differ only when h is 0, where both give 0).
 * Exact for every int32 acc (the sum wraps, the true result fits) and every shift from -31 to -1. A dead channel
 * must give 0 for any acc (at large input depths the dot product alone can reach INT32_MIN or INT32_MAX): an
 * arithmetic shift by 32 leaves only sign bits and carries out bit 31, so the shift plus carry is 0 for every t.
 * Any other multiplier or shift (none that TFLite computes) takes a dead entry, and after each tile the C path
 * rewrites those channels of every pixel with arm_nn_requantize(); the block loop never tests for them.
 *
 * The block loop is entered at a computed point (no remainder branches per block); the tail (input depth not a
 * multiple of 4) and clamp variants are chosen once per call. Pixel words are read by LDR pairs straight behind the
 * weight loads, which pipeline (LDRD does not). An odd last row, and a call with one pixel, run one pixel x four
 * channels per block over the same table and buffer.
 */
typedef struct
{
    const int8_t *w;     /* 0 */
    const int32_t *buf;  /* 4 */
    const int32_t *tbl;  /* 8 */
    const int32_t *tend; /* 12 */
    int8_t *out;         /* 16 */
    int32_t cout;        /* 20 */
    int32_t stride;      /* 24 */
    int32_t cnt;         /* 28: loop iterations, ceil(groups / 4) */
    int32_t entry_off;   /* 32: bytes into the loop body */
    uint32_t lo4, hi4;   /* 36, 40 */
    int32_t rem;         /* 44 */
    int32_t tail_lsr;    /* 48 */
    int32_t out_off;     /* 52 */
} conv1x1_dsp_args_t;

    #define C1_GRP                                                                                                     \
        "ldr r6, [r10, r11]\n"                                                                                         \
        "ldr r4, [r10], #4\n"                                                                                          \
        "ldr r9, [r12, #4]\n"                                                                                          \
        "ldr r8, [r12], #8\n"                                                                                          \
        "sxtb16 r5, r4, ror #8\n"                                                                                      \
        "sxtb16 r4, r4\n"                                                                                              \
        "sxtb16 r7, r6, ror #8\n"                                                                                      \
        "sxtb16 r6, r6\n"                                                                                              \
        "smlad r0, r4, r8, r0\n"                                                                                       \
        "smlad r0, r5, r9, r0\n"                                                                                       \
        "smlad r2, r6, r8, r2\n"                                                                                       \
        "smlad r2, r7, r9, r2\n"                                                                                       \
        "ldr r9, [r12, #4]\n"                                                                                          \
        "ldr r8, [r12], #8\n"                                                                                          \
        "smlad r1, r4, r8, r1\n"                                                                                       \
        "smlad r1, r5, r9, r1\n"                                                                                       \
        "smlad r3, r6, r8, r3\n"                                                                                       \
        "smlad r3, r7, r9, r3\n"
    #define C1_GRP_BYTES 72

    /* tail: last partial group, read in bounds and shifted down (padded positions get zero weights) */
    #define C1_TAIL                                                                                                    \
        "ldr r8, [sp, #36]\n"                                                                                          \
        "ldr lr, [sp, #40]\n"                                                                                          \
        "add r10, r10, r8\n"                                                                                           \
        "ldr r4, [r10, #-4]\n"                                                                                         \
        "add r7, r10, r11\n"                                                                                           \
        "ldr r6, [r7, #-4]\n"                                                                                          \
        "lsr r4, r4, lr\n"                                                                                             \
        "lsr r6, r6, lr\n"                                                                                             \
        "ldr r9, [r12, #4]\n"                                                                                          \
        "ldr r8, [r12], #8\n"                                                                                          \
        "sxtb16 r5, r4, ror #8\n"                                                                                      \
        "sxtb16 r4, r4\n"                                                                                              \
        "sxtb16 r7, r6, ror #8\n"                                                                                      \
        "sxtb16 r6, r6\n"                                                                                              \
        "smlad r0, r4, r8, r0\n"                                                                                       \
        "smlad r0, r5, r9, r0\n"                                                                                       \
        "smlad r2, r6, r8, r2\n"                                                                                       \
        "smlad r2, r7, r9, r2\n"                                                                                       \
        "ldr r9, [r12, #4]\n"                                                                                          \
        "ldr r8, [r12], #8\n"                                                                                          \
        "smlad r1, r4, r8, r1\n"                                                                                       \
        "smlad r1, r5, r9, r1\n"                                                                                       \
        "smlad r3, r6, r8, r3\n"                                                                                       \
        "smlad r3, r7, r9, r3\n"

    #define C1_RQ(acc, x, rs)                                                                                          \
        "add lr, " acc ", " acc ", asr #31\n"                                                                          \
        "smmlar " acc ", " acc ", " x ", lr\n"                                                                         \
        "asrs " acc ", " acc ", " rs "\n"                                                                              \
        "adc " acc ", " acc ", #0\n"                                                                                   \
        "add " acc ", " acc ", r8\n"                                                                                   \
        "ssat " acc ", #8, " acc "\n"

    /* frame: 0 buf, 4 cnt, 8 entry, 12 tbl, 16 out, 20 cout, 24 tend, 28 lo4, 32 hi4, 36 rem, 40 tail_lsr, 44 out_off
     */
    #define C1_PRO                                                                                                     \
        "push {r4-r11, lr}\n"                                                                                          \
        "sub sp, sp, #48\n"                                                                                            \
        "ldr r10, [r0, #0]\n"                                                                                          \
        "ldr r11, [r0, #24]\n"                                                                                         \
        "ldr r1, [r0, #4]\n"                                                                                           \
        "ldr r2, [r0, #28]\n"                                                                                          \
        "ldr r3, [r0, #32]\n"                                                                                          \
        "adr r4, 6f\n"                                                                                                 \
        "add r3, r3, r4\n"                                                                                             \
        "orr r3, r3, #1\n"                                                                                             \
        "strd r1, r2, [sp, #0]\n"                                                                                      \
        "str r3, [sp, #8]\n"                                                                                           \
        "ldr r1, [r0, #8]\n"                                                                                           \
        "ldr r2, [r0, #16]\n"                                                                                          \
        "ldr r3, [r0, #20]\n"                                                                                          \
        "ldr r4, [r0, #12]\n"                                                                                          \
        "strd r1, r2, [sp, #12]\n"                                                                                     \
        "strd r3, r4, [sp, #20]\n"                                                                                     \
        "ldr r1, [r0, #36]\n"                                                                                          \
        "ldr r2, [r0, #40]\n"                                                                                          \
        "ldr r3, [r0, #44]\n"                                                                                          \
        "ldr r4, [r0, #48]\n"                                                                                          \
        "strd r1, r2, [sp, #28]\n"                                                                                     \
        "strd r3, r4, [sp, #36]\n"                                                                                     \
        "ldr r1, [r0, #52]\n"                                                                                          \
        "str r1, [sp, #44]\n"                                                                                          \
        "1:\n"                                                                                                         \
        "ldr r12, [sp, #0]\n"                                                                                          \
        "ldr r4, [sp, #12]\n"                                                                                          \
        "ldr lr, [sp, #4]\n"                                                                                           \
        "ldrd r0, r2, [r4]\n"                                                                                          \
        "mov r1, r0\n"                                                                                                 \
        "mov r3, r2\n"                                                                                                 \
        "ldr pc, [sp, #8]\n"                                                                                           \
        ".p2align 4\n"                                                                                                 \
        "6:\n" C1_GRP C1_GRP C1_GRP C1_GRP "subs lr, lr, #1\n"                                                         \
        "bne 6b\n"

    #define C1_MID                                                                                                     \
        "add r10, r10, r11\n"                                                                                          \
        "ldr r12, [sp, #12]\n"                                                                                         \
        "ldr r8, [sp, #44]\n"                                                                                          \
        "add r12, r12, #8\n"                                                                                           \
        "ldm r12!, {r4-r7}\n"                                                                                          \
        "str r12, [sp, #12]\n" C1_RQ("r0", "r4", "r6") C1_RQ("r1", "r4", "r6") C1_RQ("r2", "r5", "r7")                 \
            C1_RQ("r3", "r5", "r7") "ldr r4, [sp, #24]\n"                                                              \
                                    "ldr r5, [sp, #16]\n"                                                              \
                                    "ldr r6, [sp, #20]\n"                                                              \
                                    "cmp r12, r4\n"

    #define C1_STORE_PLAIN                                                                                             \
        "strb r0, [r5]\n"                                                                                              \
        "strb r2, [r5, #1]\n"                                                                                          \
        "strb r1, [r5, r6]\n"                                                                                          \
        "add r6, r6, r5\n"                                                                                             \
        "strb r3, [r6, #1]\n"                                                                                          \
        "add r5, r5, #2\n"                                                                                             \
        "str r5, [sp, #16]\n"

    #define C1_STORE_CLAMP                                                                                             \
        "bfi r0, r2, #8, #8\n"                                                                                         \
        "bfi r0, r1, #16, #8\n"                                                                                        \
        "bfi r0, r3, #24, #8\n"                                                                                        \
        "ldrd r7, r8, [sp, #28]\n"                                                                                     \
        "ssub8 r9, r0, r7\n"                                                                                           \
        "sel r0, r0, r7\n"                                                                                             \
        "ssub8 r9, r0, r8\n"                                                                                           \
        "sel r0, r8, r0\n"                                                                                             \
        "strh r0, [r5]\n"                                                                                              \
        "lsr r0, r0, #16\n"                                                                                            \
        "strh r0, [r5, r6]\n"                                                                                          \
        "add r5, r5, #2\n"                                                                                             \
        "str r5, [sp, #16]\n"

    #define C1_EPI                                                                                                     \
        "bne 1b\n"                                                                                                     \
        "add sp, sp, #48\n"                                                                                            \
        "pop {r4-r11, pc}\n"

CONV1X1_DSP_ASM static void conv1x1_dsp_pair_p(const conv1x1_dsp_args_t *a __attribute__((unused)))
{
    __asm__ volatile(C1_PRO C1_MID C1_STORE_PLAIN C1_EPI);
}
CONV1X1_DSP_ASM static void conv1x1_dsp_pair_c(const conv1x1_dsp_args_t *a __attribute__((unused)))
{
    __asm__ volatile(C1_PRO C1_MID C1_STORE_CLAMP C1_EPI);
}
CONV1X1_DSP_ASM static void conv1x1_dsp_pair_tp(const conv1x1_dsp_args_t *a __attribute__((unused)))
{
    __asm__ volatile(C1_PRO C1_TAIL C1_MID C1_STORE_PLAIN C1_EPI);
}
CONV1X1_DSP_ASM static void conv1x1_dsp_pair_tc(const conv1x1_dsp_args_t *a __attribute__((unused)))
{
    __asm__ volatile(C1_PRO C1_TAIL C1_MID C1_STORE_CLAMP C1_EPI);
}

    /* One pixel x four output channels (odd last row, and calls with one pixel). The pixel is widened as a pair with
       itself, so the buffer is read with a 16-byte step. r0-r3 channels 0-3; r10 rows 0/1, r7 rows 2/3 (r10 + 2 rows).
     */
    #define C1R_GRP                                                                                                    \
        "ldr r9, [r12, #4]\n"                                                                                          \
        "ldr r8, [r12], #16\n"                                                                                         \
        "ldr r4, [r10, r11]\n"                                                                                         \
        "ldr r6, [r10], #4\n"                                                                                          \
        "sxtb16 r5, r4, ror #8\n"                                                                                      \
        "sxtb16 r4, r4\n"                                                                                              \
        "smlad r1, r4, r8, r1\n"                                                                                       \
        "smlad r1, r5, r9, r1\n"                                                                                       \
        "sxtb16 r5, r6, ror #8\n"                                                                                      \
        "sxtb16 r6, r6\n"                                                                                              \
        "smlad r0, r6, r8, r0\n"                                                                                       \
        "smlad r0, r5, r9, r0\n"                                                                                       \
        "ldr r4, [r7, r11]\n"                                                                                          \
        "ldr r6, [r7], #4\n"                                                                                           \
        "sxtb16 r5, r4, ror #8\n"                                                                                      \
        "sxtb16 r4, r4\n"                                                                                              \
        "smlad r3, r4, r8, r3\n"                                                                                       \
        "smlad r3, r5, r9, r3\n"                                                                                       \
        "sxtb16 r5, r6, ror #8\n"                                                                                      \
        "sxtb16 r6, r6\n"                                                                                              \
        "smlad r2, r6, r8, r2\n"                                                                                       \
        "smlad r2, r5, r9, r2\n"
    #define C1R_GRP_BYTES 88
    #define C1R_TAIL                                                                                                   \
        "ldr r8, [sp, #32]\n"                                                                                          \
        "ldr lr, [sp, #36]\n"                                                                                          \
        "add r10, r10, r8\n"                                                                                           \
        "add r7, r7, r8\n"                                                                                             \
        "add r5, r10, r11\n"                                                                                           \
        "ldr r4, [r5, #-4]\n"                                                                                          \
        "ldr r6, [r10, #-4]\n"                                                                                         \
        "lsr r4, r4, lr\n"                                                                                             \
        "lsr r6, r6, lr\n"                                                                                             \
        "ldr r9, [r12, #4]\n"                                                                                          \
        "ldr r8, [r12], #16\n"                                                                                         \
        "sxtb16 r5, r4, ror #8\n"                                                                                      \
        "sxtb16 r4, r4\n"                                                                                              \
        "smlad r1, r4, r8, r1\n"                                                                                       \
        "smlad r1, r5, r9, r1\n"                                                                                       \
        "sxtb16 r5, r6, ror #8\n"                                                                                      \
        "sxtb16 r6, r6\n"                                                                                              \
        "smlad r0, r6, r8, r0\n"                                                                                       \
        "smlad r0, r5, r9, r0\n"                                                                                       \
        "add r5, r7, r11\n"                                                                                            \
        "ldr r4, [r5, #-4]\n"                                                                                          \
        "ldr r6, [r7, #-4]\n"                                                                                          \
        "lsr r4, r4, lr\n"                                                                                             \
        "lsr r6, r6, lr\n"                                                                                             \
        "sxtb16 r5, r4, ror #8\n"                                                                                      \
        "sxtb16 r4, r4\n"                                                                                              \
        "smlad r3, r4, r8, r3\n"                                                                                       \
        "smlad r3, r5, r9, r3\n"                                                                                       \
        "sxtb16 r5, r6, ror #8\n"                                                                                      \
        "sxtb16 r6, r6\n"                                                                                              \
        "smlad r2, r6, r8, r2\n"                                                                                       \
        "smlad r2, r5, r9, r2\n"

    /* frame: 0 buf, 4 cnt, 8 entry, 12 tbl, 16 out, 20 tend, 24 lo4, 28 hi4, 32 rem, 36 tail_lsr, 40 out_off */
    #define C1R_PRO                                                                                                    \
        "push {r4-r11, lr}\n"                                                                                          \
        "sub sp, sp, #48\n"                                                                                            \
        "ldr r10, [r0, #0]\n"                                                                                          \
        "ldr r11, [r0, #24]\n"                                                                                         \
        "ldr r1, [r0, #4]\n"                                                                                           \
        "ldr r2, [r0, #28]\n"                                                                                          \
        "ldr r3, [r0, #32]\n"                                                                                          \
        "adr r4, 6f\n"                                                                                                 \
        "add r3, r3, r4\n"                                                                                             \
        "orr r3, r3, #1\n"                                                                                             \
        "strd r1, r2, [sp, #0]\n"                                                                                      \
        "str r3, [sp, #8]\n"                                                                                           \
        "ldr r1, [r0, #8]\n"                                                                                           \
        "ldr r2, [r0, #16]\n"                                                                                          \
        "strd r1, r2, [sp, #12]\n"                                                                                     \
        "ldr r1, [r0, #12]\n"                                                                                          \
        "str r1, [sp, #20]\n"                                                                                          \
        "ldr r1, [r0, #36]\n"                                                                                          \
        "ldr r2, [r0, #40]\n"                                                                                          \
        "strd r1, r2, [sp, #24]\n"                                                                                     \
        "ldr r1, [r0, #44]\n"                                                                                          \
        "ldr r2, [r0, #48]\n"                                                                                          \
        "strd r1, r2, [sp, #32]\n"                                                                                     \
        "ldr r1, [r0, #52]\n"                                                                                          \
        "str r1, [sp, #40]\n"                                                                                          \
        "1:\n"                                                                                                         \
        "ldr r12, [sp, #0]\n"                                                                                          \
        "ldr r4, [sp, #12]\n"                                                                                          \
        "ldr lr, [sp, #4]\n"                                                                                           \
        "ldr r0, [r4]\n"                                                                                               \
        "ldr r1, [r4, #4]\n"                                                                                           \
        "ldr r2, [r4, #24]\n"                                                                                          \
        "ldr r3, [r4, #28]\n"                                                                                          \
        "add r7, r10, r11, lsl #1\n"                                                                                   \
        "ldr pc, [sp, #8]\n"                                                                                           \
        ".p2align 4\n"                                                                                                 \
        "6:\n" C1R_GRP C1R_GRP C1R_GRP C1R_GRP "subs lr, lr, #1\n"                                                     \
        "bne 6b\n"
    #define C1R_MID                                                                                                    \
        "add r10, r10, r11, lsl #1\n"                                                                                  \
        "add r10, r10, r11\n"                                                                                          \
        "ldr r12, [sp, #12]\n"                                                                                         \
        "ldr r8, [sp, #40]\n"                                                                                          \
        "add lr, r12, #8\n"                                                                                            \
        "ldm lr, {r4-r7}\n" C1_RQ("r0", "r4", "r6")                                                                    \
            C1_RQ("r1", "r5", "r7") "add lr, r12, #32\n"                                                               \
                                    "ldm lr, {r4-r7}\n" C1_RQ("r2", "r4", "r6")                                        \
                                        C1_RQ("r3", "r5", "r7") "add r12, r12, #48\n"                                  \
                                                                "str r12, [sp, #12]\n"                                 \
                                                                "ldr r4, [sp, #20]\n"                                  \
                                                                "ldr r5, [sp, #16]\n"                                  \
                                                                "cmp r12, r4\n"
    #define C1R_STORE_PLAIN                                                                                            \
        "strb r0, [r5]\n"                                                                                              \
        "strb r1, [r5, #1]\n"                                                                                          \
        "strb r2, [r5, #2]\n"                                                                                          \
        "strb r3, [r5, #3]\n"                                                                                          \
        "add r5, r5, #4\n"                                                                                             \
        "str r5, [sp, #16]\n"
    #define C1R_STORE_CLAMP                                                                                            \
        "bfi r0, r1, #8, #8\n"                                                                                         \
        "bfi r0, r2, #16, #8\n"                                                                                        \
        "bfi r0, r3, #24, #8\n"                                                                                        \
        "ldrd r7, r8, [sp, #24]\n"                                                                                     \
        "ssub8 r9, r0, r7\n"                                                                                           \
        "sel r0, r0, r7\n"                                                                                             \
        "ssub8 r9, r0, r8\n"                                                                                           \
        "sel r0, r8, r0\n"                                                                                             \
        "str r0, [r5]\n"                                                                                               \
        "add r5, r5, #4\n"                                                                                             \
        "str r5, [sp, #16]\n"

CONV1X1_DSP_ASM static void conv1x1_dsp_row_p(const conv1x1_dsp_args_t *a __attribute__((unused)))
{
    __asm__ volatile(C1R_PRO C1R_MID C1R_STORE_PLAIN C1_EPI);
}
CONV1X1_DSP_ASM static void conv1x1_dsp_row_c(const conv1x1_dsp_args_t *a __attribute__((unused)))
{
    __asm__ volatile(C1R_PRO C1R_MID C1R_STORE_CLAMP C1_EPI);
}
CONV1X1_DSP_ASM static void conv1x1_dsp_row_tp(const conv1x1_dsp_args_t *a __attribute__((unused)))
{
    __asm__ volatile(C1R_PRO C1R_TAIL C1R_MID C1R_STORE_PLAIN C1_EPI);
}
CONV1X1_DSP_ASM static void conv1x1_dsp_row_tc(const conv1x1_dsp_args_t *a __attribute__((unused)))
{
    __asm__ volatile(C1R_PRO C1R_TAIL C1R_MID C1R_STORE_CLAMP C1_EPI);
}

    /* Widen `groups` groups of four columns of two pixel rows into the interleaved buffer, input offset folded in:
       per group px0 (cols 0,2), px0 (1,3), px1 (0,2), px1 (1,3). Unaligned word reads, as arm_nn_read_s8x4. */
    #define C1_WGRP                                                                                                    \
        "ldr r4, [r0], #4\n"                                                                                           \
        "ldr r6, [r1], #4\n"                                                                                           \
        "sxtab16 r5, r12, r4, ror #8\n"                                                                                \
        "sxtab16 r4, r12, r4\n"                                                                                        \
        "sxtab16 r7, r12, r6, ror #8\n"                                                                                \
        "sxtab16 r6, r12, r6\n"                                                                                        \
        "stm r2!, {r4-r7}\n"
CONV1X1_DSP_ASM static void conv1x1_dsp_widen(const int8_t *p0 __attribute__((unused)),
                                              const int8_t *p1 __attribute__((unused)),
                                              int32_t *buf __attribute__((unused)),
                                              int32_t groups __attribute__((unused)),
                                              uint32_t off2 __attribute__((unused)))
{
    __asm__ volatile("ldr r12, [sp, #0]\n"
                     "push {r4-r7}\n"
                     "lsrs r3, r3, #1\n"
                     "bcc 2f\n" C1_WGRP "2:\n"
                     "cbz r3, 3f\n"
                     "1:\n" C1_WGRP C1_WGRP "subs r3, r3, #1\n"
                     "bne 1b\n"
                     "3:\n"
                     "pop {r4-r7}\n"
                     "bx lr\n");
}

/* 1 when the table's requantization is exact for the channel: a normalized multiplier with a shift from -31 to -1,
   or a zero multiplier (a dead channel) with a shift from -31 to 0. */
__STATIC_FORCEINLINE int32_t conv1x1_dsp_tabled(int32_t m, int32_t s)
{
    return (m == 0 && s >= -31 && s <= 0) || (m >= (1 << 30) && s <= -1 && s >= -31);
}

/* The layer as the C path reads it */
typedef struct
{
    const int8_t *rhs;
    const int32_t *bias;
    const int32_t *mult;
    const int32_t *shift;
    int32_t cin;
    int32_t in_off;
    int32_t out_off;
    int32_t act_min;
    int32_t act_max;
} conv1x1_dsp_layer_t;

/* Output channel c of one pixel in C: a modular sum, as SMLAD's (a saturated bias plus the dot product wraps rather
   than overflowing), then arm_nn_requantize() for any multiplier and shift. */
static int8_t conv1x1_dsp_one(const conv1x1_dsp_layer_t *l, const int8_t *px, int32_t c)
{
    const int8_t *w = l->rhs + c * l->cin;
    uint32_t acc = l->bias ? (uint32_t)l->bias[c] : 0u;
    #if defined(__clang__)
        /* Runs for a few channels per call; an unrolled copy is inlined at every call site. */
        #pragma clang loop unroll(disable)
    #endif
    for (int32_t i = 0; i < l->cin; i++)
    {
        acc += (uint32_t)(w[i] * (px[i] + l->in_off));
    }
    int32_t v = arm_nn_requantize((int32_t)acc, l->mult[c], l->shift[c]) + l->out_off;
    v = v < l->act_min ? l->act_min : v;
    v = v > l->act_max ? l->act_max : v;
    return (int8_t)v;
}

/* Rewrites the channels in [c0, c1) of one pixel that the table cannot requantize exactly. */
static void conv1x1_dsp_fix(const conv1x1_dsp_layer_t *l, const int8_t *px, int8_t *out, int32_t c0, int32_t c1)
{
    for (int32_t c = c0; c < c1; c++)
    {
        if (!conv1x1_dsp_tabled(l->mult[c], l->shift[c]))
        {
            out[c] = conv1x1_dsp_one(l, px, c);
        }
    }
}

#endif /* CONV1X1_DSP_IMPL */

/*
 * s8 1x1 convolution with unit stride, DSP extension
 *
 * Refer header file for details.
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
                                            int8_t *output_data)
{
    (void)bias_dims;
    /* The argument checks of arm_convolve_1x1_s8_fast(), the values this kernel keeps in a narrower type (the offset
       input as int16_t, the activation range as int8_t) and the pixel count N * H * W, formed in int32_t */
    if (ctx->buf == NULL || input_dims->n < 0 || input_dims->h < 0 || input_dims->w < 0 || input_dims->c < 1 ||
        output_dims->c < 0 || output_dims->h != input_dims->h || output_dims->w != input_dims->w ||
        conv_params->input_offset < -32640 || conv_params->input_offset > 32640 || conv_params->activation.min < -128 ||
        conv_params->activation.min > 127 || conv_params->activation.max < -128 || conv_params->activation.max > 127 ||
        (int64_t)input_dims->h * input_dims->w > INT32_MAX ||
        (int64_t)input_dims->n * (input_dims->h * input_dims->w) > INT32_MAX)
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }
#if defined(CONV1X1_DSP_IMPL)
    if (!arm_nn_is_convolve_s8_1x1_dsp(conv_params, input_dims, filter_dims))
    {
        return ARM_CMSIS_NN_NO_IMPL_ERROR;
    }
    if (input_dims->n == 0 || input_dims->h == 0 || input_dims->w == 0 || output_dims->c == 0)
    {
        return ARM_CMSIS_NN_SUCCESS;
    }
    const int8_t *lhs = input_data;
    const int8_t *rhs = filter_data;
    const int32_t *bias = bias_data;
    const int32_t *mult = quant_params->multiplier;
    const int32_t *shift = quant_params->shift;
    int8_t *dst = output_data;
    const int32_t rows = input_dims->n * input_dims->h * input_dims->w;
    const int32_t cin = input_dims->c, cout = output_dims->c, lhs_stride = cin;
    const int32_t in_off = conv_params->input_offset, out_off = conv_params->output_offset;
    const int32_t act_min = conv_params->activation.min, act_max = conv_params->activation.max;
    const conv1x1_dsp_layer_t layer = {rhs, bias, mult, shift, cin, in_off, out_off, act_min, act_max};

    const int32_t groups = cin >> 2, rem = cin & 3;
    const uint32_t off2 = ((uint32_t)in_off & 0xFFFFu) | ((uint32_t)in_off << 16);
    int32_t *buf = (int32_t *)(((uintptr_t)ctx->buf + 3) & ~(uintptr_t)3);
    int32_t *tbl = buf + 4 * ((cin + 3) / 4);
    const int32_t pairs = cout >> 1;
    const int32_t clamp = act_min != -128 || act_max != 127;
    void (*const block)(const conv1x1_dsp_args_t *) =
        rem ? (clamp ? conv1x1_dsp_pair_tc : conv1x1_dsp_pair_tp) : (clamp ? conv1x1_dsp_pair_c : conv1x1_dsp_pair_p);
    void (*const row)(const conv1x1_dsp_args_t *) =
        rem ? (clamp ? conv1x1_dsp_row_tc : conv1x1_dsp_row_tp) : (clamp ? conv1x1_dsp_row_c : conv1x1_dsp_row_p);
    const int32_t entry2 = ((4 - (groups & 3)) & 3) * C1_GRP_BYTES, entry1 = ((4 - (groups & 3)) & 3) * C1R_GRP_BYTES;
    const int32_t blocks = rows >> 1;
    int32_t tile = CONV1X1_DSP_WEIGHT_TILE / (2 * cin);
    /* even: whole quads per tile for the one-pixel block */
    tile = tile < 2 ? 2 : (tile > CONV1X1_DSP_TABLE_PAIRS ? CONV1X1_DSP_TABLE_PAIRS : tile & ~1);
    conv1x1_dsp_args_t a;
    a.cout = cout;
    a.stride = cin;
    a.cnt = (groups + 3) >> 2;
    a.lo4 = (uint32_t)(uint8_t)act_min * 0x01010101u;
    a.hi4 = (uint32_t)(uint8_t)act_max * 0x01010101u;
    a.rem = rem;
    a.tail_lsr = 8 * (4 - rem);
    a.out_off = out_off;
    a.buf = buf;
    a.tbl = tbl;
    int32_t t0 = 0;
    do
    {
        const int32_t tp = pairs - t0 < tile ? pairs - t0 : tile;
        const int last = t0 + tp >= pairs;
        int32_t fix = 0;
    #if defined(__clang__)
        /* Once per tile, not per pixel: unrolling it only adds code. */
        #pragma clang loop unroll(disable)
    #endif
        for (int32_t k = 0; k < tp; k++)
        {
            int32_t *e = tbl + 6 * k;
            for (int32_t j = 0; j < 2; j++)
            {
                const int32_t c = 2 * (t0 + k) + j;
                const int32_t m = mult[c];
                const int32_t tabled = conv1x1_dsp_tabled(m, shift[c]);
                const int32_t live = m != 0 && tabled;
                fix |= !tabled;
                e[j] = bias && live ? bias[c] : 0; /* a dead channel's output does not depend on acc */
                e[2 + j] = live ? (int32_t)(2u * (uint32_t)m) : INT32_MIN;
                e[4 + j] = live ? -shift[c] : 32;
            }
        }
        a.tend = tbl + 6 * tp;
        a.entry_off = entry2;
        for (int32_t b = 0; b < blocks; b++)
        {
            const int8_t *p0 = lhs + 2 * b * lhs_stride;
            const int8_t *p1 = p0 + lhs_stride;
            conv1x1_dsp_widen(p0, p1, buf, groups, off2);
            int32_t *d = buf + 4 * groups;
            p0 += 4 * groups;
            p1 += 4 * groups;
            if (rem)
            {
                /* the padded lanes meet zero weights, so any value works; build them from in-row bytes */
                uint32_t x0 = 0, x1 = 0;
                for (int32_t i = rem - 1; i >= 0; i--)
                {
                    x0 = (x0 << 8) | (uint8_t)p0[i];
                    x1 = (x1 << 8) | (uint8_t)p1[i];
                }
                d[0] = (int32_t)SXTAB16(off2, x0);
                d[1] = (int32_t)SXTAB16_RORn(off2, x0, 8);
                d[2] = (int32_t)SXTAB16(off2, x1);
                d[3] = (int32_t)SXTAB16_RORn(off2, x1, 8);
            }
            int8_t *out = dst + 2 * b * cout;
            if (tp)
            {
                a.w = rhs + 2 * t0 * cin;
                a.out = out + 2 * t0;
                block(&a);
            }
            if (last && (cout & 1))
            {
                const int8_t *px0 = lhs + 2 * b * lhs_stride;
                out[cout - 1] = conv1x1_dsp_one(&layer, px0, cout - 1);
                out[2 * cout - 1] = conv1x1_dsp_one(&layer, px0 + lhs_stride, cout - 1);
            }
        }
        if (rows & 1)
        {
            /* last row: one pixel x four channels, then up to three channels in C */
            const int8_t *p0 = lhs + (rows - 1) * lhs_stride;
            conv1x1_dsp_widen(p0, p0, buf, groups, off2);
            if (rem)
            {
                uint32_t x0 = 0;
                for (int32_t i = rem - 1; i >= 0; i--)
                {
                    x0 = (x0 << 8) | (uint8_t)p0[4 * groups + i];
                }
                buf[4 * groups] = (int32_t)SXTAB16(off2, x0);
                buf[4 * groups + 1] = (int32_t)SXTAB16_RORn(off2, x0, 8);
            }
            int8_t *out = dst + (rows - 1) * cout;
            const int32_t quads = tp >> 1;
            if (quads)
            {
                a.w = rhs + 2 * t0 * cin;
                a.out = out + 2 * t0;
                a.tend = tbl + 12 * quads;
                a.entry_off = entry1;
                row(&a);
            }
            const int32_t c_end = last ? cout : 2 * (t0 + tp);
            for (int32_t c = 2 * (t0 + 2 * quads); c < c_end; c++)
            {
                out[c] = conv1x1_dsp_one(&layer, p0, c);
            }
        }
        if (fix)
        {
            for (int32_t r = 0; r < rows; r++)
            {
                conv1x1_dsp_fix(&layer, lhs + r * lhs_stride, dst + r * cout, 2 * t0, 2 * (t0 + tp));
            }
        }
        t0 += tp;
    } while (t0 < pairs);
    return ARM_CMSIS_NN_SUCCESS;
#else
    (void)quant_params;
    (void)filter_dims;
    (void)input_data;
    (void)filter_data;
    (void)bias_data;
    (void)output_data;
    return ARM_CMSIS_NN_NO_IMPL_ERROR;
#endif
}

/**
 * @} end of NNConv group
 */
