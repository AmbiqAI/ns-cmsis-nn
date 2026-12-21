#
# Copyright (C) 2010-2021 Arm Limited or its affiliates. All rights reserved.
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

add_cmsis_nn_unit_test_executable(test_arm_depthwise_conv_s8_opt)

target_sources(test_arm_depthwise_conv_s8_opt PRIVATE
    Unity/unity_test_arm_depthwise_conv_s8_opt.c
    Unity/TestRunner/unity_test_arm_depthwise_conv_s8_opt_runner.c)

# dw3_wrapper_arm_depthwise_conv_s8_opt checks which kernel arm_depthwise_conv_wrapper_s8() ran: the output is the same
# on every route. The suite wraps the kernels the wrapper calls, which are calls between the library's objects, to see
# that. GNU ld and LLD support --wrap; Apple's ld64 does not, and there the test is ignored.
if(CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$" AND NOT APPLE)
    target_link_options(test_arm_depthwise_conv_s8_opt PRIVATE
        "LINKER:--wrap=arm_depthwise_conv_s8_opt_3x3"
        "LINKER:--wrap=arm_depthwise_conv_s8_opt_3x3_c64_s1"
        "LINKER:--wrap=arm_depthwise_conv_s8_opt")
    target_compile_definitions(test_arm_depthwise_conv_s8_opt PRIVATE DW3_ROUTE_COUNTS)
endif()
