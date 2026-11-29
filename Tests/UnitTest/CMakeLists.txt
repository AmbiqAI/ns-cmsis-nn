#
# SPDX-FileCopyrightText: Copyright 2019-2024, 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
#
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the License); you may
# not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an AS IS BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

cmake_minimum_required(VERSION 3.15.6)

project(cmsis_nn_unit_tests VERSION 0.0.1)

set(CMSIS_PATH "</path/to/CMSIS>" CACHE PATH "Path to CMSIS.")

add_compile_options(-Werror
                    -Wimplicit-function-declaration
                    -Wunused-variable
                    -Wunused-function
                    -Wno-redundant-decls
                    -Wvla)

if (CMAKE_C_COMPILER_ID STREQUAL "GNU")
    add_compile_options(-Wjump-misses-init)
endif()

option(BUILD_CMSIS_NN_UNIT "If building the unit tests from another project, i.e. \
platform dependencies need to be provided externally." OFF)

if (${CMSIS_PATH} STREQUAL "</path/to/CMSIS>")
  message(FATAL_ERROR "CMSIS_PATH not set. Did you provide -DCMSIS_PATH=<path/to/CMSIS>?")
endif()

if(NOT BUILD_CMSIS_NN_UNIT)
    set(BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300 ON)
    # Only target builds omit the frame pointer. Applying it to host builds too would
    # override a -fno-omit-frame-pointer passed in CMAKE_C_FLAGS, because add_compile_options
    # lands after CMAKE_C_FLAGS on the command line and the last of the pair wins.
    add_compile_options(-fomit-frame-pointer)
else()
    set(BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300 OFF)
endif()

if(BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300)
    set(FVP_CORSTONE_300_PATH "${CMAKE_CURRENT_SOURCE_DIR}/Corstone-300" CACHE PATH
        "Dependencies for using FVP based on Arm Corstone-300 software.")
    set(CMAKE_EXECUTABLE_SUFFIX ".elf")
elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
    # The host Clang regression build treats -Ofast as deprecated and Unity
    # relies on isnan/isinf checks, so use a conforming optimization level.
    set(CMSIS_OPTIMIZATION_LEVEL "-O3" CACHE STRING "Compiler optimization level." FORCE)
endif()

# Build the functions to be tested.
set(CMSIS_NN_TEST_LIBRARY "" CACHE FILEPATH "Prebuilt library for cross-toolchain execution.")
set(CMSIS_NN_TEST_ARMCLANG_ROOT "" CACHE PATH "ACfE root for a GNU harness executing an Arm-compiled archive.")
if(CMSIS_NN_TEST_ARMCLANG_ROOT AND NOT CMSIS_NN_TEST_LIBRARY)
    message(FATAL_ERROR "CMSIS_NN_TEST_ARMCLANG_ROOT requires CMSIS_NN_TEST_LIBRARY.")
endif()
if(CMSIS_NN_TEST_LIBRARY)
    add_library(cmsis-nn STATIC IMPORTED)
    set_target_properties(cmsis-nn PROPERTIES IMPORTED_LOCATION "${CMSIS_NN_TEST_LIBRARY}")
    target_include_directories(cmsis-nn INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/../../Include)
    include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/ns_cmsis_nn_configuration.cmake)
    _ns_cmsis_nn_float_definitions(cmsis-nn INTERFACE "${ARM_NN_ENABLE_F32}" "${ARM_NN_ENABLE_F16}")
    if(CMSIS_NN_TEST_ARMCLANG_ROOT)
        include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/armclang_runtime.cmake)
        cmsis_nn_link_armclang_test_runtime(cmsis-nn "${CMSIS_NN_TEST_ARMCLANG_ROOT}")
    else()
        # The archive and the float suites call libm (floorf, roundf); source builds get it from the library target.
        target_link_libraries(cmsis-nn INTERFACE m)
    endif()
else()
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. cmsis-nn)
endif()
if(NOT CMSIS_NN_TEST_LIBRARY AND NOT BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300 AND CMAKE_C_COMPILER_ID MATCHES "Clang")
    target_compile_options(cmsis-nn PRIVATE -Wno-error=unknown-attributes)
endif()
# The library above keeps its own optimisation level. Everything configured below inherits these
# directory-level options -- the Unity harness and the suites, and on the Corstone-300 build the
# retarget/uart shims and the CMSIS startup/system objects too -- and so is built with finite-math
# assumptions disabled on every compiler. Unity's TEST_ASSERT_FLOAT_IS_NAN/IS_INF go through
# UNITY_IS_NAN/UNITY_IS_INF, which with a math.h in scope expand to __builtin_isnan() and
# __builtin_isinf_sign() (`n != n` is only Unity's fallback when math.h supplies no isnan macro).
# -ffinite-math-only, implied by -Ofast, folds both to false, and Unity's failure printer -- guarded
# by the same builtins -- then loops forever on the non-finite value it is asked to print. On a
# Cortex-M0 build that hangs test_arm_reduce_sum_f32's NaN/Inf case indefinitely; on the host it
# reproduces at -Ofast. armclang goes further and rejects the INFINITY/NAN literals in those suites
# outright at -Ofast (-Werror,-Wnan-infinity-disabled). The four non-test objects that also take the
# flag -- Corstone-300's retarget.c and uart.c, and CMSIS_5's startup_ARMCM*.c and system_ARMCM*.c --
# are unchanged in code: only their .ARM.attributes Tag_ABI_FP_number_model tag moves from Finite to
# IEEE 754.
#
# This flag only bites where -Ofast (or -ffast-math) is in force, which is the Corstone-300 branch
# above; the host job builds at -O1, where the flag is a no-op -- __FINITE_MATH_ONLY__ is already 0
# with or without it, and stripping it there leaves the host suites byte-for-byte green.
# legacy-tester.yml, the -Ofast FVP leg, is called from release.yml and nightly.yml and never on a
# pull request; unity-f16-exec-gcc-floor.yml is what executes -Ofast on the PR path, see
# AmbiqAI/ns-cmsis-nn#429. Do not remove this flag on the grounds that CI stays green.
if(BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300)
    add_compile_options(${CMSIS_OPTIMIZATION_LEVEL} -fno-finite-math-only)
elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
    # The host Clang build also swaps the deprecated -Ofast for -O3.
    add_compile_options(-O3
                        -fno-finite-math-only
                        -Wno-error=unknown-attributes)
else()
    add_compile_options(${CMSIS_OPTIMIZATION_LEVEL} -fno-finite-math-only)
endif()

enable_testing()

# Target for all unit tests.
add_custom_target(cmsis_nn_unit_tests)

# This function should be used instead of add_executable.
set_property(GLOBAL PROPERTY cmsis_nn_unit_test_executables)
function(add_cmsis_nn_unit_test_executable)
    get_property(tmp GLOBAL PROPERTY cmsis_nn_unit_test_executables)
    foreach(target ${ARGV})
        set(tmp "${tmp} ${target}")
        add_executable(${target})
        # The test sources include the library's inline float16 helpers, so they take the VCVT form the library's
        # assembler probe chose (#427), not the compiler-major fallback.
        get_target_property(_gas_defs cmsis-nn COMPILE_DEFINITIONS)
        if(_gas_defs)
            list(FILTER _gas_defs INCLUDE REGEX "^ARM_NN_GAS_")
            target_compile_definitions(${target} PRIVATE ${_gas_defs})
        endif()
        if (BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
            target_link_options(${target} PRIVATE "--specs=nosys.specs")
        endif()
        add_dependencies(cmsis_nn_unit_tests ${target})
        if(NOT BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300)
            # Host builds run every suite through ctest; the FVP flow runs the .elf images itself.
            add_test(NAME ${target} COMMAND ${target})
        endif()
    endforeach()
    set_property(GLOBAL PROPERTY cmsis_nn_unit_test_executables "${tmp}")
endfunction(add_cmsis_nn_unit_test_executable)

add_subdirectory(TestCases/test_arm_avgpool_s16)
add_subdirectory(TestCases/test_arm_avgpool_s8)
add_subdirectory(TestCases/test_arm_batch_matmul_s8)
add_subdirectory(TestCases/test_arm_batch_matmul_s16)
add_subdirectory(TestCases/test_arm_convolve_1x1_s8_fast)
add_subdirectory(TestCases/test_arm_convolve_1x1_s4_fast)
add_subdirectory(TestCases/test_arm_convolve_s16)
add_subdirectory(TestCases/test_arm_convolve_s8)
add_subdirectory(TestCases/test_arm_convolve_s4)
add_subdirectory(TestCases/test_arm_convolve_1_x_n_s8)
add_subdirectory(TestCases/test_arm_depthwise_conv_3x3_s8)
add_subdirectory(TestCases/test_arm_depthwise_conv_fast_s16)
add_subdirectory(TestCases/test_arm_depthwise_conv_s16)
add_subdirectory(TestCases/test_arm_depthwise_conv_s4)
add_subdirectory(TestCases/test_arm_depthwise_conv_s4_opt)
add_subdirectory(TestCases/test_arm_depthwise_conv_s8)
add_subdirectory(TestCases/test_arm_depthwise_conv_s8_opt)
add_subdirectory(TestCases/test_arm_ds_cnn_l_s8)
add_subdirectory(TestCases/test_arm_ds_cnn_s_s8)
add_subdirectory(TestCases/test_arm_elementwise_add_s16)
add_subdirectory(TestCases/test_arm_elementwise_sub_s16)
add_subdirectory(TestCases/test_arm_elementwise_add_s8)
add_subdirectory(TestCases/test_arm_elementwise_sub_s8)
add_subdirectory(TestCases/test_arm_argminmax_s8)
add_subdirectory(TestCases/test_arm_elementwise_mul_s16)
add_subdirectory(TestCases/test_arm_elementwise_mul_s8)
add_subdirectory(TestCases/test_arm_fully_connected_s16)
add_subdirectory(TestCases/test_arm_fully_connected_s8)
add_subdirectory(TestCases/test_arm_fully_connected_s4)
add_subdirectory(TestCases/test_arm_grouped_convolve_s8)
add_subdirectory(TestCases/test_arm_lstm_unidirectional_s8)
add_subdirectory(TestCases/test_arm_nn_accumulator_wrap_s8)
add_subdirectory(TestCases/test_arm_lstm_unidirectional_s16)
add_subdirectory(TestCases/test_arm_maximum_minimum_s8)
add_subdirectory(TestCases/test_arm_maximum_minimum_s16)
add_subdirectory(TestCases/test_arm_logical_bool)
add_subdirectory(TestCases/test_arm_int32_predicates)
add_subdirectory(TestCases/test_arm_comparison_s8)
add_subdirectory(TestCases/test_arm_comparison_s16)
add_subdirectory(TestCases/test_arm_max_pool_s16)
add_subdirectory(TestCases/test_arm_max_pool_s8)
add_subdirectory(TestCases/test_arm_nn_copy_fill_words_s8)
add_subdirectory(TestCases/test_arm_dequantize_f16_bits_f32)
add_subdirectory(TestCases/test_arm_nn_struct_abi)
add_subdirectory(TestCases/test_arm_pad_s8)
add_subdirectory(TestCases/test_arm_pad_s16)
add_subdirectory(TestCases/test_arm_relu_s8)
add_subdirectory(TestCases/test_arm_relu_s16)
add_subdirectory(TestCases/test_arm_activation_lut_s16)
add_subdirectory(TestCases/test_arm_reverse_transpose_conv_s8)
add_subdirectory(TestCases/test_arm_softmax_s16)
add_subdirectory(TestCases/test_arm_softmax_s8)
add_subdirectory(TestCases/test_arm_softmax_s8_s16)
add_subdirectory(TestCases/test_arm_svdf_s8)
add_subdirectory(TestCases/test_arm_svdf_state_s16_s8)
add_subdirectory(TestCases/test_arm_transpose_conv_s16)
add_subdirectory(TestCases/test_arm_transpose_conv_s8)
add_subdirectory(TestCases/test_arm_transpose_s8)
add_subdirectory(TestCases/test_arm_transpose_s16)
add_subdirectory(TestCases/test_arm_leaky_relu_s8)
add_subdirectory(TestCases/test_arm_prelu_s8)
add_subdirectory(TestCases/test_arm_prelu_s16)
add_subdirectory(TestCases/test_arm_quantize_f32_s16)
add_subdirectory(TestCases/test_arm_quantize_f32_s8)
add_subdirectory(TestCases/test_arm_quantize_s8_s8)
add_subdirectory(TestCases/test_arm_quantize_s16_s16)
add_subdirectory(TestCases/test_arm_dequantize_s8_f32)
add_subdirectory(TestCases/test_arm_dequantize_s16_f32)
add_subdirectory(TestCases/test_arm_concatenation_s32)
add_subdirectory(TestCases/test_arm_strided_slice_s8)
add_subdirectory(TestCases/test_arm_strided_slice_s16)
add_subdirectory(TestCases/test_arm_strided_slice_s32)
add_subdirectory(TestCases/test_arm_gather_s8)
add_subdirectory(TestCases/test_arm_gather_s16)
add_subdirectory(TestCases/test_arm_gather_nd_s8)
add_subdirectory(TestCases/test_arm_gather_nd_s16)
add_subdirectory(TestCases/test_arm_add_s8)
add_subdirectory(TestCases/test_arm_sub_s8)
add_subdirectory(TestCases/test_arm_mul_s8)
add_subdirectory(TestCases/test_arm_squared_difference_s8)
add_subdirectory(TestCases/test_arm_squared_difference_s16)
add_subdirectory(TestCases/test_arm_add_s16)
add_subdirectory(TestCases/test_arm_sub_s16)
add_subdirectory(TestCases/test_arm_mul_s16)
add_subdirectory(TestCases/test_arm_mean_s8)
add_subdirectory(TestCases/test_arm_mean_s16)
add_subdirectory(TestCases/test_arm_reduce_max_s8)
add_subdirectory(TestCases/test_arm_reduce_max_s16)
add_subdirectory(TestCases/test_arm_reduce_min_s8)
add_subdirectory(TestCases/test_arm_reduce_min_s16)
add_subdirectory(TestCases/test_arm_argminmax_s16)
add_subdirectory(TestCases/test_arm_hard_swish_s8)
add_subdirectory(TestCases/test_arm_hard_swish_s16)
add_subdirectory(TestCases/test_arm_rsqrt_s16)
add_subdirectory(TestCases/test_arm_space_to_depth_s8)
add_subdirectory(TestCases/test_arm_depth_to_space_s8)
add_subdirectory(TestCases/test_arm_space_to_batch_nd_s8)
add_subdirectory(TestCases/test_arm_batch_to_space_nd_s8)
add_subdirectory(TestCases/test_arm_space_to_depth_s16)
add_subdirectory(TestCases/test_arm_depth_to_space_s16)
add_subdirectory(TestCases/test_arm_space_to_batch_nd_s16)
add_subdirectory(TestCases/test_arm_batch_to_space_nd_s16)
add_subdirectory(TestCases/test_arm_resize_bilinear_s8)
add_subdirectory(TestCases/test_arm_resize_nearest_neighbor_s8)
add_subdirectory(TestCases/test_arm_resize_nearest_neighbor_s16)
add_subdirectory(TestCases/test_arm_abs_s8)
add_subdirectory(TestCases/test_arm_abs_s16)
add_subdirectory(TestCases/test_arm_sqrt_s8)
add_subdirectory(TestCases/test_arm_sqrt_s16)
add_subdirectory(TestCases/test_arm_broadcast_to_s8)
add_subdirectory(TestCases/test_arm_broadcast_to_s16)
add_subdirectory(TestCases/test_arm_dynamic_update_slice_s8)
add_subdirectory(TestCases/test_arm_dynamic_update_slice_s16)
add_subdirectory(TestCases/test_arm_mirror_pad_s8)
add_subdirectory(TestCases/test_arm_mirror_pad_s16)
add_subdirectory(TestCases/test_arm_reverse_sequence_s8)
add_subdirectory(TestCases/test_arm_reverse_sequence_s16)
add_subdirectory(TestCases/test_arm_scatter_nd_s8)
add_subdirectory(TestCases/test_arm_scatter_nd_s16)
add_subdirectory(TestCases/test_arm_select_v2_s8)
add_subdirectory(TestCases/test_arm_select_v2_s16)
add_subdirectory(TestCases/test_arm_tile_s8)
add_subdirectory(TestCases/test_arm_tile_s16)
add_subdirectory(TestCases/test_arm_where_s8)
add_subdirectory(TestCases/test_arm_where_s16)

if(ARM_NN_ENABLE_F32)
    add_subdirectory(TestCases/test_arm_convolve_packed_f32)
    add_subdirectory(TestCases/test_arm_depthwise_conv_f32)
    add_subdirectory(TestCases/test_arm_nn_abs_f32)
    add_subdirectory(TestCases/test_arm_nn_neg_f32)
    add_subdirectory(TestCases/test_arm_elementwise_div_f32)
    add_subdirectory(TestCases/test_arm_nn_fill_f32)
    add_subdirectory(TestCases/test_arm_concatenation_f32)
    add_subdirectory(TestCases/test_arm_pack_f32)
    add_subdirectory(TestCases/test_arm_split_f32)
    add_subdirectory(TestCases/test_arm_unpack_f32)
    add_subdirectory(TestCases/test_arm_gather_f32)
    add_subdirectory(TestCases/test_arm_gather_nd_f32)
    add_subdirectory(TestCases/test_arm_batch_matmul_f32)
    add_subdirectory(TestCases/test_arm_nn_activation_helpers_f32)
    add_subdirectory(TestCases/test_arm_elementwise_add_f32)
    add_subdirectory(TestCases/test_arm_elementwise_mul_f32)
    add_subdirectory(TestCases/test_arm_elementwise_squared_difference_f32)
    add_subdirectory(TestCases/test_arm_elementwise_sub_f32)
    add_subdirectory(TestCases/test_arm_elementwise_sub_broadcast_f32)
    add_subdirectory(TestCases/test_arm_elementwise_add_broadcast_f32)
    add_subdirectory(TestCases/test_arm_elementwise_mul_broadcast_f32)
    add_subdirectory(TestCases/test_arm_fully_connected_f32)
    add_subdirectory(TestCases/test_arm_gru_unidirectional_f32)
    add_subdirectory(TestCases/test_arm_hard_swish_f32)
    add_subdirectory(TestCases/test_arm_nn_gelu_f32)
    add_subdirectory(TestCases/test_arm_lstm_unidirectional_f32)
    add_subdirectory(TestCases/test_arm_max_pool_f32)
    add_subdirectory(TestCases/test_arm_avg_pool_f32)
    add_subdirectory(TestCases/test_arm_maximum_minimum_f32)
    add_subdirectory(TestCases/test_arm_nn_lstm_step_f32)
    add_subdirectory(TestCases/test_arm_nn_l2_normalization_f32)
    add_subdirectory(TestCases/test_arm_nn_mat_mult_nt_t_f32)
    add_subdirectory(TestCases/test_arm_nn_mean_f32)
    add_subdirectory(TestCases/test_arm_nn_sincos_f32)
    add_subdirectory(TestCases/test_arm_nn_sqrt_f32)
    add_subdirectory(TestCases/test_arm_nn_exp_f32)
    add_subdirectory(TestCases/test_arm_nn_rbf_kernel_f32)
    add_subdirectory(TestCases/test_arm_nn_tree_walk_f32)
    add_subdirectory(TestCases/test_arm_nn_tree_walk_mean_argmax_f32)
    add_subdirectory(TestCases/test_arm_nn_tree_walk_values_f32)
    add_subdirectory(TestCases/test_arm_nn_tree_walk_mean_argmax_differential_f32)
    add_subdirectory(TestCases/test_arm_nn_tree_walk_values_differential_f32)
    add_subdirectory(TestCases/test_arm_nn_tree_walk_inline_f32)
    add_subdirectory(TestCases/test_arm_prelu_f32)
    add_subdirectory(TestCases/test_arm_argmin_f32)
    add_subdirectory(TestCases/test_arm_argmax_f32)
    add_subdirectory(TestCases/test_arm_topk_v2_f32)
    add_subdirectory(TestCases/test_arm_reduce_max_f32)
    add_subdirectory(TestCases/test_arm_reduce_min_f32)
    add_subdirectory(TestCases/test_arm_reduce_max_tflite_f32)
    add_subdirectory(TestCases/test_arm_reduce_min_tflite_f32)
    add_subdirectory(TestCases/test_arm_reduce_sum_f32)
    add_subdirectory(TestCases/test_arm_reshape_f32)
    add_subdirectory(TestCases/test_arm_float_predicates)
    add_subdirectory(TestCases/test_arm_resize_bilinear_f32)
    add_subdirectory(TestCases/test_arm_resize_nearest_neighbor_f32)
    add_subdirectory(TestCases/test_arm_rsqrt_f32)
    add_subdirectory(TestCases/test_arm_strided_slice_f32)
    add_subdirectory(TestCases/test_arm_transpose_conv_f32)
    add_subdirectory(TestCases/test_arm_transpose_f32)
endif()

if(ARM_NN_ENABLE_F16)
    add_subdirectory(TestCases/test_arm_nn_abs_f16)
    add_subdirectory(TestCases/test_arm_nn_neg_f16)
    add_subdirectory(TestCases/test_arm_elementwise_div_f16)
    add_subdirectory(TestCases/test_arm_nn_fill_f16)
    add_subdirectory(TestCases/test_arm_concatenation_f16)
    add_subdirectory(TestCases/test_arm_dequantize_f16_f32)
    add_subdirectory(TestCases/test_arm_pack_f16)
    add_subdirectory(TestCases/test_arm_unpack_f16)
    add_subdirectory(TestCases/test_arm_gather_f16)
    add_subdirectory(TestCases/test_arm_gather_nd_f16)
    add_subdirectory(TestCases/test_arm_nn_activation_helpers_f16)
    add_subdirectory(TestCases/test_arm_batch_matmul_f16)
    add_subdirectory(TestCases/test_arm_convolve_packed_f16)
    add_subdirectory(TestCases/test_arm_depthwise_conv_f16)
    add_subdirectory(TestCases/test_arm_elementwise_sub_f16)
    add_subdirectory(TestCases/test_arm_elementwise_sub_broadcast_f16)
    add_subdirectory(TestCases/test_arm_elementwise_add_broadcast_f16)
    add_subdirectory(TestCases/test_arm_elementwise_mul_broadcast_f16)
    add_subdirectory(TestCases/test_arm_elementwise_squared_difference_f16)
    add_subdirectory(TestCases/test_arm_f16_block_accum)
    add_subdirectory(TestCases/test_arm_fully_connected_f16)
    add_subdirectory(TestCases/test_arm_gru_unidirectional_f16)
    add_subdirectory(TestCases/test_arm_hard_swish_f16)
    add_subdirectory(TestCases/test_arm_nn_gelu_f16)
    add_subdirectory(TestCases/test_arm_lstm_unidirectional_f16)
    add_subdirectory(TestCases/test_arm_max_pool_f16)
    add_subdirectory(TestCases/test_arm_avg_pool_f16)
    add_subdirectory(TestCases/test_arm_maximum_minimum_f16)
    add_subdirectory(TestCases/test_arm_nn_lstm_step_f16)
    add_subdirectory(TestCases/test_arm_nn_mean_f16)
    add_subdirectory(TestCases/test_arm_nn_sincos_f16)
    add_subdirectory(TestCases/test_arm_nn_sqrt_f16)
    add_subdirectory(TestCases/test_arm_prelu_f16)
    add_subdirectory(TestCases/test_arm_argmin_f16)
    add_subdirectory(TestCases/test_arm_argmax_f16)
    add_subdirectory(TestCases/test_arm_reduce_max_f16)
    add_subdirectory(TestCases/test_arm_reduce_min_f16)
    add_subdirectory(TestCases/test_arm_reduce_max_tflite_f16)
    add_subdirectory(TestCases/test_arm_reduce_min_tflite_f16)
    add_subdirectory(TestCases/test_arm_reduce_sum_f16)
    add_subdirectory(TestCases/test_arm_reshape_f16)
    add_subdirectory(TestCases/test_arm_resize_bilinear_f16)
    add_subdirectory(TestCases/test_arm_resize_nearest_neighbor_f16)
    add_subdirectory(TestCases/test_arm_rsqrt_f16)
    add_subdirectory(TestCases/test_arm_softmax_f16)
    add_subdirectory(TestCases/test_arm_softmax_f16_shapes)
    add_subdirectory(TestCases/test_arm_split_f16)
    add_subdirectory(TestCases/test_arm_strided_slice_f16)
    add_subdirectory(TestCases/test_arm_transpose_conv_f16)
    add_subdirectory(TestCases/test_arm_transpose_f16)
endif()

# These standalone GNU float probes rebuild their kernel objects with
# -Ofast -ffinite-math-only, overriding the inherited -fno-finite-math-only.
# They are not Unity suites: the FVP flow does not run them, and their directory
# names omit test_arm so unittest_targets.py does not generate Unity runners.
# GNU-only because the Clang configuration replaces deprecated -Ofast with -O3.
if(NOT BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300
   AND CMAKE_C_COMPILER_ID STREQUAL "GNU"
   AND ARM_NN_ENABLE_F32
   AND ARM_NN_ENABLE_F16)
    add_subdirectory(TestCases/elementwise_nan_ofast_probe)
    add_subdirectory(TestCases/activation_nan_ofast_probe)
    add_subdirectory(TestCases/reduction_nan_ofast_probe)
endif()

# Constant evaluation checks pointer formation without a memory access.
if(NOT BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300 AND NOT CMAKE_CROSSCOMPILING)
    add_subdirectory(TestCases/concatenation_pointer_probe)
    add_subdirectory(TestCases/kernel_pointer_probe)
    add_subdirectory(TestCases/quantize_pointer_probe)
    add_subdirectory(TestCases/vector_svdf_pointer_probe)
endif()

# The standalone integer probes build their own kernel objects with shift-base checks, whatever the library flags.
# Cross toolchains need not provide the host sanitizer runtimes.
# No test_arm directory prefix: unittest_targets.py reserves that for Unity suites.
if(NOT BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300
   AND NOT CMAKE_CROSSCOMPILING
   AND CMAKE_C_COMPILER_ID STREQUAL "GNU")
    add_subdirectory(TestCases/int4_decode_probe)
    add_subdirectory(TestCases/hard_swish_compat_probe)
    add_subdirectory(TestCases/softmax_shift_probe)
    add_subdirectory(TestCases/resize_bilinear_wide_probe)
    add_subdirectory(TestCases/transpose_skipped_rows_probe)
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(MAKE_CMD "${Python3_EXECUTABLE}")
set(MAKE_CMD_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/unittest_targets.py")
set(MAKE_CMD_SCRIPT_OPTION "--download-and-generate-test-runners")
set(UNITY_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
MESSAGE(STATUS "Downloading Unity and generating test runners for CMSIS-NN unit tests if needed..")
execute_process(COMMAND ${MAKE_CMD} ${MAKE_CMD_SCRIPT} ${MAKE_CMD_SCRIPT_OPTION}
                        --output-dir ${UNITY_GENERATED_DIR}
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                        RESULT_VARIABLE GENERATOR_RESULT)
if(NOT GENERATOR_RESULT EQUAL 0)
    message(FATAL_ERROR "Unity generation failed: ${GENERATOR_RESULT}")
endif()
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "Allow vendored Unity CMake compatibility with CMake 4" FORCE)
add_subdirectory(${UNITY_GENERATED_DIR}/Unity Unity)

# Link common dependencies.
get_property(executables GLOBAL PROPERTY cmsis_nn_unit_test_executables)
string(REPLACE " " ";" cmsis_nn_unit_test_list_of_executables ${executables})
foreach(target ${cmsis_nn_unit_test_list_of_executables})
    get_target_property(_sources ${target} SOURCES)
    get_target_property(_source_dir ${target} SOURCE_DIR)
    set(_generated_sources)
    foreach(_source IN LISTS _sources)
        if(_source MATCHES "Unity/TestRunner/.*_runner\\.c$")
            file(RELATIVE_PATH _relative "${CMAKE_CURRENT_SOURCE_DIR}" "${_source_dir}/${_source}")
            list(APPEND _generated_sources "${UNITY_GENERATED_DIR}/${_relative}")
        else()
            list(APPEND _generated_sources "${_source}")
        endif()
    endforeach()
    set_property(TARGET ${target} PROPERTY SOURCES ${_generated_sources})
    target_link_libraries(${target} LINK_PUBLIC unity)
    target_link_libraries(${target} LINK_PUBLIC cmsis-nn)
    if(NOT BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300)
        target_link_libraries(${target} PRIVATE m)
    endif()
endforeach()

if(BUILD_CMSIS_NN_UNIT_TESTS_FOR_FVP_BASED_CORSTONE_300)
    add_library(retarget STATIC
        ${FVP_CORSTONE_300_PATH}/retarget.c
        ${FVP_CORSTONE_300_PATH}/uart.c)

    # Build CMSIS startup dependencies based on TARGET_CPU.
    string(REGEX REPLACE "^cortex-m([0-9]+)$" "ARMCM\\1" ARM_CPU ${CMAKE_SYSTEM_PROCESSOR})
    if(${CMAKE_SYSTEM_PROCESSOR} STREQUAL "cortex-m33")
        set(ARM_FEATURES "_DSP_FP")
    elseif(${CMAKE_SYSTEM_PROCESSOR} STREQUAL "cortex-m4")
        set(ARM_FEATURES "_FP")
    elseif(${CMAKE_SYSTEM_PROCESSOR} STREQUAL "cortex-m7")
        set(ARM_FEATURES "_DP")
    else()
        set(ARM_FEATURES "")
    endif()
    add_library(cmsis_startup STATIC)
    target_sources(cmsis_startup PRIVATE
        ${CMSIS_PATH}/Device/ARM/${ARM_CPU}/Source/startup_${ARM_CPU}.c
        ${CMSIS_PATH}/Device/ARM/${ARM_CPU}/Source/system_${ARM_CPU}.c)
    target_include_directories(cmsis_startup PUBLIC
        ${CMSIS_PATH}/Device/ARM/${ARM_CPU}/Include
        ${CMSIS_PATH}/CMSIS/Core/Include)
    target_compile_options(cmsis_startup INTERFACE -include${ARM_CPU}${ARM_FEATURES}.h)
    target_compile_definitions(cmsis_startup PRIVATE ${ARM_CPU}${ARM_FEATURES})

    # Linker file settings.
    set(LINK_FILE "${FVP_CORSTONE_300_PATH}/linker" CACHE PATH "Linker file.")
    if (CMAKE_CXX_COMPILER_ID STREQUAL "ARMClang")
        set(LINK_FILE "${FVP_CORSTONE_300_PATH}/linker.scatter")
        set(LINK_FILE_OPTION "--scatter")
        set(LINK_ENTRY_OPTION "--entry")
        set(LINK_ENTRY "Reset_Handler")
    elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(LINK_FILE "${FVP_CORSTONE_300_PATH}/linker.ld")
        set(LINK_FILE_OPTION "-T")
        set(LINK_ENTRY_OPTION "")
        set(LINK_ENTRY "")
    endif()

    # Link in FVP dependencies to every unit test.
    get_property(executables GLOBAL PROPERTY cmsis_nn_unit_test_executables)
    string(REPLACE " " ";" cmsis_nn_unit_test_list_of_executables ${executables})
    foreach(target ${cmsis_nn_unit_test_list_of_executables})
        target_link_libraries(${target} PRIVATE retarget)
        target_link_libraries(${target} PRIVATE $<TARGET_OBJECTS:cmsis_startup> cmsis_startup)
        add_dependencies(${target} retarget cmsis_startup)

        target_compile_definitions(${target} PUBLIC USING_FVP_CORSTONE_300)

        target_link_options(${target} PRIVATE ${LINK_FILE_OPTION} ${LINK_FILE} ${LINK_ENTRY_OPTION} ${LINK_ENTRY})
        set_target_properties(${target} PROPERTIES LINK_DEPENDS ${LINK_FILE})
    endforeach()
endif()
