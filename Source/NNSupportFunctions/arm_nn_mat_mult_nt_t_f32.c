/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* ----------------------------------------------------------------------
 * Project:      CMSIS NN Library
 * Title:        arm_nn_mat_mult_nt_t_f32.c
 * Description:  Support: matrix multiply (lhs non-transposed, rhs transposed)
 *
 * $Date:        19 March 2026
 * $Revision:    V.1.0.0
 *
 * Target :  Arm(R) M-Profile Architecture
 * -------------------------------------------------------------------- */

#include "Internal/arm_nn_activation_flt.h"
#include "arm_nnsupportfunctions.h"

#if ARM_NN_ENABLE_F32

/**
 * @ingroup Private
 */

/**
 * @addtogroup groupSupport
 * @{
 */

    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
        #define ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS (4)
        #define ARM_NN_MAT_MULT_NT_T_F32_MVE_DUAL_BLOCK_ROWS (8)
        /* Contiguous-K kernel (#417): from this K on, rhs rows are dotted in groups of CONTIG_ROWS with
         * contiguous vector loads instead of per-k gathers. Below it the gather kernels are unchanged. */
        #define ARM_NN_MAT_MULT_NT_T_F32_CONTIG_MIN_K (32)
        #define ARM_NN_MAT_MULT_NT_T_F32_CONTIG_ROWS (4)
    #endif

    /* The register-blocked scalar kernels are for cores without Helium. A Helium core built with
     * ARM_MATH_AUTOVECTORIZE keeps the one-row loop, which its compiler vectorizes. An Arm core without
     * single-precision hardware has no registers to block into and also keeps the one-row loop. */
    #if !defined(ARM_MATH_MVEF) && !(defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 2)) &&                         \
        (!defined(__arm__) || (defined(__ARM_FP) && (__ARM_FP & 0x4)))
        #define ARM_NN_MAT_MULT_NT_T_F32_SCALAR_BLOCKS
        /* The one-row loop rounds like the blocks, so an output's value does not depend on its position. */
        #define ARM_NN_MAT_MULT_NT_T_F32_ATTR ARM_NN_F32_NO_CONTRACT
    #else
        #define ARM_NN_MAT_MULT_NT_T_F32_ATTR
    #endif

    #if defined(ARM_NN_MAT_MULT_NT_T_F32_SCALAR_BLOCKS)
/* Four lhs rows by four rhs rows, results in acc[4 * lhs row + rhs row]. Each k costs 8 loads for 16 products, and the
 * 16 sums and 8 operands fit the 32 single-precision registers. Contraction is off because a fused multiply-add
 * takes 3 cycles on Cortex-M4 and a separate multiply and add take 1 each. */
static ARM_NN_F32_NO_CONTRACT void mat_mult_nt_t_f32_4x4(const float32_t *__RESTRICT lhs0,
                                                         const float32_t *__RESTRICT rhs0,
                                                         int32_t len,
                                                         float32_t *__RESTRICT acc)
{
    const float32_t *lhs1 = lhs0 + len;
    const float32_t *lhs2 = lhs1 + len;
    const float32_t *lhs3 = lhs2 + len;
    const float32_t *rhs1 = rhs0 + len;
    const float32_t *rhs2 = rhs1 + len;
    const float32_t *rhs3 = rhs2 + len;
    float32_t a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float32_t a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float32_t a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float32_t a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    for (int32_t k = 0; k < len; ++k)
    {
        const float32_t l0 = lhs0[k];
        const float32_t l1 = lhs1[k];
        const float32_t l2 = lhs2[k];
        const float32_t l3 = lhs3[k];
        const float32_t r0 = rhs0[k];
        const float32_t r1 = rhs1[k];
        const float32_t r2 = rhs2[k];
        const float32_t r3 = rhs3[k];
        a00 += l0 * r0;
        a01 += l0 * r1;
        a02 += l0 * r2;
        a03 += l0 * r3;
        a10 += l1 * r0;
        a11 += l1 * r1;
        a12 += l1 * r2;
        a13 += l1 * r3;
        a20 += l2 * r0;
        a21 += l2 * r1;
        a22 += l2 * r2;
        a23 += l2 * r3;
        a30 += l3 * r0;
        a31 += l3 * r1;
        a32 += l3 * r2;
        a33 += l3 * r3;
    }

    acc[0] = a00;
    acc[1] = a01;
    acc[2] = a02;
    acc[3] = a03;
    acc[4] = a10;
    acc[5] = a11;
    acc[6] = a12;
    acc[7] = a13;
    acc[8] = a20;
    acc[9] = a21;
    acc[10] = a22;
    acc[11] = a23;
    acc[12] = a30;
    acc[13] = a31;
    acc[14] = a32;
    acc[15] = a33;
}

/* Two lhs rows by four rhs rows, for the two or three rows left after the 4x4 blocks: results in
 * acc[4 * lhs row + rhs row]. k is unrolled by two, so 12 loads feed 16 products. */
static ARM_NN_F32_NO_CONTRACT void mat_mult_nt_t_f32_2x4(const float32_t *__RESTRICT lhs0,
                                                         const float32_t *__RESTRICT rhs0,
                                                         int32_t len,
                                                         float32_t *__RESTRICT acc)
{
    const float32_t *lhs1 = lhs0 + len;
    const float32_t *rhs1 = rhs0 + len;
    const float32_t *rhs2 = rhs1 + len;
    const float32_t *rhs3 = rhs2 + len;
    float32_t a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float32_t a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    int32_t k = 0;

    for (; k + 2 <= len; k += 2)
    {
        const float32_t l0a = lhs0[k];
        const float32_t l0b = lhs0[k + 1];
        const float32_t l1a = lhs1[k];
        const float32_t l1b = lhs1[k + 1];
        const float32_t r0a = rhs0[k];
        const float32_t r0b = rhs0[k + 1];
        const float32_t r1a = rhs1[k];
        const float32_t r1b = rhs1[k + 1];
        const float32_t r2a = rhs2[k];
        const float32_t r2b = rhs2[k + 1];
        const float32_t r3a = rhs3[k];
        const float32_t r3b = rhs3[k + 1];
        a00 += l0a * r0a;
        a01 += l0a * r1a;
        a02 += l0a * r2a;
        a03 += l0a * r3a;
        a10 += l1a * r0a;
        a11 += l1a * r1a;
        a12 += l1a * r2a;
        a13 += l1a * r3a;
        a00 += l0b * r0b;
        a01 += l0b * r1b;
        a02 += l0b * r2b;
        a03 += l0b * r3b;
        a10 += l1b * r0b;
        a11 += l1b * r1b;
        a12 += l1b * r2b;
        a13 += l1b * r3b;
    }
    if (k < len)
    {
        const float32_t l0 = lhs0[k];
        const float32_t l1 = lhs1[k];
        a00 += l0 * rhs0[k];
        a01 += l0 * rhs1[k];
        a02 += l0 * rhs2[k];
        a03 += l0 * rhs3[k];
        a10 += l1 * rhs0[k];
        a11 += l1 * rhs1[k];
        a12 += l1 * rhs2[k];
        a13 += l1 * rhs3[k];
    }

    acc[0] = a00;
    acc[1] = a01;
    acc[2] = a02;
    acc[3] = a03;
    acc[4] = a10;
    acc[5] = a11;
    acc[6] = a12;
    acc[7] = a13;
}

/* One output row of a block: adds the bias to four sums, clamps and stores them. */
__STATIC_FORCEINLINE void mat_mult_nt_t_f32_store_4(float32_t *dst,
                                                    const float32_t *acc,
                                                    const float32_t *bias,
                                                    float32_t activation_min,
                                                    float32_t activation_max)
{
    for (int32_t j = 0; j < 4; ++j)
    {
        const float32_t b = bias ? bias[j] : 0.0f;
        dst[j] = ARM_NN_CLAMP(b + acc[j], activation_max, activation_min);
    }
}

/* Writes the first blocked_cols columns of as many leading rows as the 4x4 and 2x4 blocks cover, and returns that
 * row count. Out of line so that a call too small for a block does not pay for the blocks' stack and registers. */
__attribute__((noinline)) static ARM_NN_F32_NO_CONTRACT int32_t mat_mult_nt_t_f32_blocks(const float32_t *lhs,
                                                                                         const float32_t *rhs,
                                                                                         const float32_t *bias,
                                                                                         float32_t *dst,
                                                                                         int32_t lhs_rows,
                                                                                         int32_t blocked_cols,
                                                                                         int32_t rhs_cols,
                                                                                         int32_t row_address_offset,
                                                                                         float32_t activation_min,
                                                                                         float32_t activation_max)
{
    int32_t blocked_rows = 0;
    for (; blocked_rows + 4 <= lhs_rows; blocked_rows += 4)
    {
        const float32_t *lhs_block = lhs + (size_t)blocked_rows * rhs_cols;
        float32_t *dst_block = dst + (size_t)blocked_rows * row_address_offset;
        for (int32_t c = 0; c < blocked_cols; c += 4)
        {
            const float32_t *bias_c = bias ? bias + c : NULL;
            float32_t acc[16];
            mat_mult_nt_t_f32_4x4(lhs_block, rhs + (size_t)c * rhs_cols, rhs_cols, acc);
            for (int32_t i = 0; i < 4; ++i)
            {
                float32_t *dst_c = dst_block + (size_t)i * row_address_offset + c;
                mat_mult_nt_t_f32_store_4(dst_c, acc + 4 * i, bias_c, activation_min, activation_max);
            }
        }
    }
    if (blocked_rows + 2 <= lhs_rows)
    {
        const float32_t *lhs_block = lhs + (size_t)blocked_rows * rhs_cols;
        float32_t *dst_block = dst + (size_t)blocked_rows * row_address_offset;
        for (int32_t c = 0; c < blocked_cols; c += 4)
        {
            const float32_t *bias_c = bias ? bias + c : NULL;
            float32_t acc[8];
            mat_mult_nt_t_f32_2x4(lhs_block, rhs + (size_t)c * rhs_cols, rhs_cols, acc);
            mat_mult_nt_t_f32_store_4(dst_block + c, acc, bias_c, activation_min, activation_max);
            mat_mult_nt_t_f32_store_4(
                dst_block + row_address_offset + c, acc + 4, bias_c, activation_min, activation_max);
        }
        blocked_rows += 2;
    }
    return blocked_rows;
}
    #endif

    #if !defined(ARM_MATH_MVEF) || defined(ARM_MATH_AUTOVECTORIZE)
__STATIC_INLINE ARM_NN_MAT_MULT_NT_T_F32_ATTR float32_t dot_nt_t_f32_scalar(const float32_t *__RESTRICT lhs_row,
                                                                            const float32_t *__RESTRICT rhs_row,
                                                                            int32_t len)
{
    float32_t acc = 0.0f;
    for (int32_t i = 0; i < len; ++i)
    {
        acc += lhs_row[i] * rhs_row[i];
    }
    return acc;
}
    #endif

    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
__STATIC_INLINE
float32_t dot_nt_t_f32_mve(const float32_t *__RESTRICT lhs_row, const float32_t *__RESTRICT rhs_row, int32_t len)
{
    /* Full blocks unpredicated, one predicated tail: no vctp inside a loop. */
    float32x4_t vacc = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS <= len; i += ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS)
    {
        vacc = vfmaq(vacc, vld1q(lhs_row + i), vld1q(rhs_row + i));
    }
    if (i < len)
    {
        const mve_pred16_t p = vctp32q((uint32_t)(len - i));
        vacc = vfmaq_m(vacc, vld1q_z(lhs_row + i, p), vld1q_z(rhs_row + i, p), p);
    }

    return arm_nn_vec_reduce_add_f32(vacc);
}

/* CONTIG_ROWS rhs rows against one lhs row: one contiguous lhs load feeds four accumulators, each reduced once.
 * Kept out of line so the small-K gather loops below keep their original register allocation (#417). */
__attribute__((noinline)) static void mat_mult_nt_t_f32_contig_rows(const float32_t *__RESTRICT lhs_row,
                                                                    const float32_t *__RESTRICT rhs_block,
                                                                    const float32_t *__RESTRICT bias,
                                                                    float32_t *__RESTRICT dst,
                                                                    int32_t len,
                                                                    float32_t activation_min,
                                                                    float32_t activation_max)
{
    const float32_t *rhs0 = rhs_block;
    const float32_t *rhs1 = rhs0 + len;
    const float32_t *rhs2 = rhs1 + len;
    const float32_t *rhs3 = rhs2 + len;
    float32x4_t vacc0 = vdupq_n_f32(0.0f);
    float32x4_t vacc1 = vdupq_n_f32(0.0f);
    float32x4_t vacc2 = vdupq_n_f32(0.0f);
    float32x4_t vacc3 = vdupq_n_f32(0.0f);
    int32_t k = 0;

    for (; k + ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS <= len; k += ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS)
    {
        const float32x4_t vlhs = vld1q(lhs_row + k);
        vacc0 = vfmaq(vacc0, vlhs, vld1q(rhs0 + k));
        vacc1 = vfmaq(vacc1, vlhs, vld1q(rhs1 + k));
        vacc2 = vfmaq(vacc2, vlhs, vld1q(rhs2 + k));
        vacc3 = vfmaq(vacc3, vlhs, vld1q(rhs3 + k));
    }
    if (k < len)
    {
        const mve_pred16_t p = vctp32q((uint32_t)(len - k));
        const float32x4_t vlhs = vld1q_z(lhs_row + k, p);
        vacc0 = vfmaq_m(vacc0, vlhs, vld1q_z(rhs0 + k, p), p);
        vacc1 = vfmaq_m(vacc1, vlhs, vld1q_z(rhs1 + k, p), p);
        vacc2 = vfmaq_m(vacc2, vlhs, vld1q_z(rhs2 + k, p), p);
        vacc3 = vfmaq_m(vacc3, vlhs, vld1q_z(rhs3 + k, p), p);
    }

    float32_t acc0 = arm_nn_vec_reduce_add_f32(vacc0);
    float32_t acc1 = arm_nn_vec_reduce_add_f32(vacc1);
    float32_t acc2 = arm_nn_vec_reduce_add_f32(vacc2);
    float32_t acc3 = arm_nn_vec_reduce_add_f32(vacc3);
    if (bias)
    {
        acc0 += bias[0];
        acc1 += bias[1];
        acc2 += bias[2];
        acc3 += bias[3];
    }
    dst[0] = ARM_NN_CLAMP(acc0, activation_max, activation_min);
    dst[1] = ARM_NN_CLAMP(acc1, activation_max, activation_min);
    dst[2] = ARM_NN_CLAMP(acc2, activation_max, activation_min);
    dst[3] = ARM_NN_CLAMP(acc3, activation_max, activation_min);
}
    #endif

/* Refer header file for details. */
ARM_NN_MAT_MULT_NT_T_F32_ATTR arm_cmsis_nn_status arm_nn_mat_mult_nt_t_f32(const float32_t *__RESTRICT lhs,
                                                                           const float32_t *__RESTRICT rhs,
                                                                           const float32_t *__RESTRICT bias,
                                                                           float32_t *__RESTRICT dst,
                                                                           int32_t lhs_rows,
                                                                           int32_t rhs_rows,
                                                                           int32_t rhs_cols,
                                                                           int32_t row_address_offset,
                                                                           float32_t activation_min,
                                                                           float32_t activation_max)
{
    if (!lhs || !rhs || !dst || lhs_rows <= 0 || rhs_rows <= 0 || rhs_cols <= 0 || row_address_offset <= 0)
    {
        return ARM_CMSIS_NN_ARG_ERROR;
    }

    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
    const uint32_t rhs_cols_u32 = (uint32_t)rhs_cols;
    const uint32x4_t offsets = vmulq(vidupq_u32((uint32_t)0, 1), rhs_cols_u32);
    const uint32x4_t offsets_hi = vaddq(offsets, (uint32_t)(ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS * rhs_cols_u32));
    const float32x4_t vmin = vdupq_n_f32(activation_min);
    const float32x4_t vmax = vdupq_n_f32(activation_max);
    #endif

    #if defined(ARM_NN_MAT_MULT_NT_T_F32_SCALAR_BLOCKS)
    /* Register blocks write the first blocked_cols columns of the first blocked_rows rows; the loop below writes
     * every other element one at a time. */
    const int32_t blocked_cols = rhs_rows & ~3;
    int32_t blocked_rows = 0;
    if (lhs_rows >= 2 && blocked_cols > 0)
    {
        blocked_rows = mat_mult_nt_t_f32_blocks(
            lhs, rhs, bias, dst, lhs_rows, blocked_cols, rhs_cols, row_address_offset, activation_min, activation_max);
    }
    #endif

    for (int32_t r = 0; r < lhs_rows; ++r)
    {
        const float32_t *lhs_row = lhs + (size_t)r * rhs_cols;
        float32_t *dst_row = dst + (size_t)r * row_address_offset;

    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
        int32_t c = 0;
        if (rhs_cols >= ARM_NN_MAT_MULT_NT_T_F32_CONTIG_MIN_K)
        {
            for (; c + ARM_NN_MAT_MULT_NT_T_F32_CONTIG_ROWS <= rhs_rows; c += ARM_NN_MAT_MULT_NT_T_F32_CONTIG_ROWS)
            {
                mat_mult_nt_t_f32_contig_rows(lhs_row,
                                              rhs + (size_t)c * rhs_cols,
                                              bias ? bias + c : NULL,
                                              dst_row + c,
                                              rhs_cols,
                                              activation_min,
                                              activation_max);
            }
        }

        for (; c + ARM_NN_MAT_MULT_NT_T_F32_MVE_DUAL_BLOCK_ROWS <= rhs_rows;
             c += ARM_NN_MAT_MULT_NT_T_F32_MVE_DUAL_BLOCK_ROWS)
        {
            const float32_t *rhs_block = rhs + (size_t)c * rhs_cols;
            float32x4_t vacc_lo = bias ? vld1q(bias + c) : vdupq_n_f32(0.0f);
            float32x4_t vacc_hi = bias ? vld1q(bias + c + ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS) : vdupq_n_f32(0.0f);

            for (int32_t k = 0; k < rhs_cols; ++k)
            {
                const float32_t lhs_v = lhs_row[k];
                const float32x4_t vrhs_lo = vldrwq_gather_shifted_offset(rhs_block + k, offsets);
                const float32x4_t vrhs_hi = vldrwq_gather_shifted_offset(rhs_block + k, offsets_hi);
                vacc_lo = vfmaq(vacc_lo, vrhs_lo, lhs_v);
                vacc_hi = vfmaq(vacc_hi, vrhs_hi, lhs_v);
            }

            vacc_lo = arm_nn_clamp_mve_f32(vacc_lo, vmin, vmax);
            vacc_hi = arm_nn_clamp_mve_f32(vacc_hi, vmin, vmax);
            vst1q(dst_row + c, vacc_lo);
            vst1q(dst_row + c + ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS, vacc_hi);
        }

        for (; c + ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS <= rhs_rows; c += ARM_NN_MAT_MULT_NT_T_F32_MVE_BLOCK_ROWS)
        {
            const float32_t *rhs_block = rhs + (size_t)c * rhs_cols;
            float32x4_t vacc = bias ? vld1q(bias + c) : vdupq_n_f32(0.0f);

            for (int32_t k = 0; k < rhs_cols; ++k)
            {
                const float32x4_t vrhs = vldrwq_gather_shifted_offset(rhs_block + k, offsets);
                vacc = vfmaq(vacc, vrhs, lhs_row[k]);
            }

            vacc = arm_nn_clamp_mve_f32(vacc, vmin, vmax);
            vst1q(dst_row + c, vacc);
        }
    #elif defined(ARM_NN_MAT_MULT_NT_T_F32_SCALAR_BLOCKS)
        int32_t c = (r < blocked_rows) ? blocked_cols : 0;
    #else
        int32_t c = 0;
    #endif

        for (; c < rhs_rows; ++c)
        {
            const float32_t *rhs_row = rhs + (size_t)c * rhs_cols;
            float32_t acc = bias ? bias[c] : 0.0f;

    #if defined(ARM_MATH_MVEF) && !defined(ARM_MATH_AUTOVECTORIZE)
            acc += dot_nt_t_f32_mve(lhs_row, rhs_row, rhs_cols);
    #else
            acc += dot_nt_t_f32_scalar(lhs_row, rhs_row, rhs_cols);
    #endif
            dst_row[c] = ARM_NN_CLAMP(acc, activation_max, activation_min);
        }
    }

    return ARM_CMSIS_NN_SUCCESS;
}

/**
 * @} end of groupSupport group
 */

#endif /* ARM_NN_ENABLE_F32 */
