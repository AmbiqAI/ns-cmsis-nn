#
# SPDX-FileCopyrightText: Copyright 2026 Ambiq <opensource@ambiq.com>
#
# SPDX-License-Identifier: Apache-2.0
#
# find_package(ns-cmsis-nn) consumer regression test.
#
# Runs at CMake configure time. Builds a per-arch SDK tarball from the
# repo's current state into the build dir, extracts it, then exercises
# find_package() against that extracted tree and asserts on the target
# graph it produces.
#
# Parameterised by -DCASE=<case>, where <case> is one of:
#
#   happy           (default) — find_package() succeeds, ns::cmsis-nn imported,
#                               headers and lib paths wired up, version match
#                               works for exact + >=, and a consumer compiles
#                               with both "arm_*.h" and "Include/arm_*.h".
#   version_mismatch          — plain versions match that release or a later
#                               one of the same major; ranges are honoured,
#                               upper bound included.
#   cpu_mismatch              — consumer's CMAKE_C_FLAGS specifies a different
#                               -mcpu, config must FATAL_ERROR.
#   features_superset         — archive built with a buildconfig.json sidecar
#                               reporting f32/f16=true; expect
#                               NS_CMSIS_NN_HAS_F32/F16=TRUE and
#                               ARM_NN_ENABLE_F32=1;ARM_NN_ENABLE_F16=1
#                               auto-forwarded onto cmsis-nn.
#   features_legacy_manifest  — manifest.json has no "features" block
#                               (pre-existing schema_version 1 package);
#                               expect the conservative integer-only
#                               fallback (NS_CMSIS_NN_HAS_F32/F16=FALSE,
#                               no ARM_NN_ENABLE_* forwarded).
#
# Invoke as:
#
#     cmake -S cmake/tests/find_package -B build/find_package -DCASE=happy
#
# Requires bash + tar + sha256sum + a fake .a (no real toolchain needed).
# string(JSON ...) (used by features_superset) requires CMake >= 3.19.
cmake_minimum_required(VERSION 3.19)
project(ns_cmsis_nn_find_package_test C)

set(CASE "happy" CACHE STRING "Which find_package case to exercise.")
set_property(CACHE CASE PROPERTY STRINGS
  happy version_mismatch cpu_mismatch features_superset features_legacy_manifest)

get_filename_component(_repo_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
set(_fake_version "9.9.9")
set(_target_cpu   "cortex-m4")
set(_toolchain    "gcc")

# ----------------------------------------------------------------------------
# Stage a fake static library, then drive build_sdk_tarball.sh against it.
# We don't need a real Cortex-M build to exercise find_package's wiring.
# ----------------------------------------------------------------------------
set(_fake_lib "${CMAKE_BINARY_DIR}/libns-cmsis-nn-${_target_cpu}-${_fake_version}.a")
file(WRITE "${_fake_lib}" "fake archive\n")

# features_superset drives build_sdk_tarball.sh's authoritative sidecar path
# by writing a "<fake_lib>.buildconfig.json" next to the fake archive — no
# real Cortex-M toolchain build is required to exercise this wiring.
if(CASE STREQUAL "features_superset")
  file(WRITE "${_fake_lib}.buildconfig.json" "{
  \"target_cpu\": \"${_target_cpu}\",
  \"toolchain\": \"${_toolchain}\",
  \"version\": \"${_fake_version}\",
  \"arm_nn_enable_f32\": true,
  \"arm_nn_enable_f16\": true,
  \"cmsis_nn_use_requantize_inline_assembly\": false
}
")
endif()


set(_pkg_outdir "${CMAKE_BINARY_DIR}/sdk")
file(MAKE_DIRECTORY "${_pkg_outdir}")

execute_process(
  COMMAND bash "${_repo_root}/scripts/build_sdk_tarball.sh"
    --target-cpu        "${_target_cpu}"
    --version           "${_fake_version}"
    --staticlib         "${_fake_lib}"
    --toolchain         "${_toolchain}"
    --toolchain-version "test-9.9"
    --outdir            "${_pkg_outdir}"
  RESULT_VARIABLE _rc
  OUTPUT_VARIABLE _out
  ERROR_VARIABLE  _err)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR
    "build_sdk_tarball.sh failed (rc=${_rc})\nstdout:\n${_out}\nstderr:\n${_err}")
endif()

set(_tarball "${_pkg_outdir}/ns-cmsis-nn-${_target_cpu}-${_toolchain}-${_fake_version}.tar.gz")
if(NOT EXISTS "${_tarball}")
  message(FATAL_ERROR "build_sdk_tarball.sh produced no tarball at ${_tarball}")
endif()

set(_extract_root "${CMAKE_BINARY_DIR}/extracted")
file(REMOVE_RECURSE "${_extract_root}")
file(MAKE_DIRECTORY "${_extract_root}")
execute_process(
  COMMAND tar -xzf "${_tarball}" -C "${_extract_root}"
  RESULT_VARIABLE _rc)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "extracting ${_tarball} failed (rc=${_rc})")
endif()

set(_pkg_dir "${_extract_root}/ns-cmsis-nn-${_target_cpu}-${_toolchain}-${_fake_version}")

# features_legacy_manifest simulates a pre-existing schema_version 1
# package (published before float support existed): overwrite the
# freshly-rendered manifest.json/cmake config with the old, feature-less
# shape so we can assert on the documented conservative fallback.
if(CASE STREQUAL "features_legacy_manifest")
  file(WRITE "${_pkg_dir}/manifest.json" "{
  \"schema_version\": 1,
  \"package\": \"ns-cmsis-nn\",
  \"version\": \"${_fake_version}\",
  \"target_cpu\": \"${_target_cpu}\"
}
")
  # An old cmake config template never had NS_CMSIS_NN_HAS_* vars either;
  # simulate that by dropping those lines from the rendered config.
  file(READ "${_pkg_dir}/cmake/ns-cmsis-nn-config.cmake" _legacy_cfg)
  string(REGEX REPLACE "set\\(NS_CMSIS_NN_HAS_[A-Z_]+ +[a-z]+\\)\n" "" _legacy_cfg "${_legacy_cfg}")
  string(REGEX REPLACE "if\\(NS_CMSIS_NN_HAS_[A-Z_]+\\)\n *list\\(APPEND[^\n]*\n *endif\\(\\)\n" "" _legacy_cfg "${_legacy_cfg}")
  file(WRITE "${_pkg_dir}/cmake/ns-cmsis-nn-config.cmake" "${_legacy_cfg}")
endif()

# ----------------------------------------------------------------------------
# Failure collector.
# ----------------------------------------------------------------------------
set(_failures "")
function(_fail msg)
  set(_failures "${_failures}\n  - ${msg}" PARENT_SCOPE)
endfunction()

# ----------------------------------------------------------------------------
# Drive find_package per CASE.
# ----------------------------------------------------------------------------
if(CASE STREQUAL "happy")
  find_package(ns-cmsis-nn ${_fake_version} EXACT REQUIRED
               PATHS "${_pkg_dir}/cmake" NO_DEFAULT_PATH)

  if(NOT ns-cmsis-nn_FOUND)
    _fail("find_package(ns-cmsis-nn EXACT ${_fake_version}) did not set _FOUND")
  endif()
  foreach(_t cmsis-nn ns-cmsis-nn ns::cmsis-nn)
    if(NOT TARGET ${_t})
      _fail("target '${_t}' not created by find_package")
    endif()
  endforeach()
  if(TARGET cmsis-nn)
    get_target_property(_loc cmsis-nn IMPORTED_LOCATION)
    if(NOT _loc STREQUAL "${_pkg_dir}/lib/libns-cmsis-nn.a")
      _fail("IMPORTED_LOCATION='${_loc}' (expected ${_pkg_dir}/lib/libns-cmsis-nn.a)")
    endif()
    get_target_property(_incs cmsis-nn INTERFACE_INCLUDE_DIRECTORIES)
    if(NOT _incs STREQUAL "${_pkg_dir}/include;${_pkg_dir}/compat")
      _fail("INTERFACE_INCLUDE_DIRECTORIES='${_incs}' (expected ${_pkg_dir}/include;${_pkg_dir}/compat)")
    endif()
  endif()

  # compat/Include/ mirrors include/ exactly, one forwarding line per header,
  # each naming the real header by its path relative to the forwarder.
  file(GLOB_RECURSE _hdrs RELATIVE "${_pkg_dir}/include" "${_pkg_dir}/include/*")
  file(GLOB_RECURSE _fwds RELATIVE "${_pkg_dir}/compat/Include" "${_pkg_dir}/compat/Include/*")
  list(SORT _hdrs)
  list(SORT _fwds)
  if(NOT _hdrs)
    _fail("include/ is empty")
  endif()
  if(NOT _fwds STREQUAL _hdrs)
    _fail("compat/Include/ files '${_fwds}' do not match include/ files '${_hdrs}'")
  else()
    foreach(_h IN LISTS _hdrs)
      get_filename_component(_fwd_dir "${_pkg_dir}/compat/Include/${_h}" DIRECTORY)
      file(RELATIVE_PATH _target "${_fwd_dir}" "${_pkg_dir}/include/${_h}")
      file(READ "${_pkg_dir}/compat/Include/${_h}" _body)
      if(NOT _body STREQUAL "#include \"${_target}\"\n")
        _fail("compat/Include/${_h} is '${_body}' (expected a single #include \"${_target}\")")
      endif()
    endforeach()
  endif()

  # A consumer of ns::cmsis-nn compiles with both spellings, including a
  # nested Internal/ header, in either order. Built as a static library so
  # the fake archive is never linked.
  set(_spellings_src "${CMAKE_BINARY_DIR}/include_spellings.c")
  file(WRITE "${_spellings_src}" "\
#include \"Include/arm_nnfunctions.h\"
#include \"Include/arm_nnsupportfunctions.h\"
#include \"Include/Internal/arm_nn_compiler.h\"
#include \"arm_nnfunctions.h\"
#include \"arm_nnsupportfunctions.h\"
#include \"arm_nn_types.h\"
#include \"Include/arm_nn_types.h\"
int include_spellings(const cmsis_nn_dims *dims) { return dims->n; }
")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  try_compile(_spellings_ok "${CMAKE_BINARY_DIR}/include_spellings"
    SOURCES "${_spellings_src}"
    LINK_LIBRARIES ns::cmsis-nn
    OUTPUT_VARIABLE _spellings_out)
  unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
  if(NOT _spellings_ok)
    _fail("consumer including both header spellings did not compile:\n${_spellings_out}")
  endif()

  # A package assembled without compat/ still resolves and exports include/
  # alone, never a directory that does not exist.
  set(_nocompat "${CMAKE_BINARY_DIR}/_nocompat")
  file(REMOVE_RECURSE "${_nocompat}")
  file(COPY "${_pkg_dir}/" DESTINATION "${_nocompat}/pkg")
  file(REMOVE_RECURSE "${_nocompat}/pkg/compat")
  file(WRITE "${_nocompat}/CMakeLists.txt"
"cmake_minimum_required(VERSION 3.15)
project(probe C)
find_package(ns-cmsis-nn REQUIRED PATHS \"${_nocompat}/pkg/cmake\" NO_DEFAULT_PATH)
get_target_property(_incs cmsis-nn INTERFACE_INCLUDE_DIRECTORIES)
if(NOT _incs STREQUAL \"${_nocompat}/pkg/include\")
  message(FATAL_ERROR \"INTERFACE_INCLUDE_DIRECTORIES='\${_incs}'\")
endif()
")
  execute_process(
    COMMAND ${CMAKE_COMMAND} -S "${_nocompat}" -B "${_nocompat}/_b"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE  _err)
  if(NOT _rc EQUAL 0)
    _fail("package without compat/ did not resolve to include/ alone:\n${_err}")
  endif()
  if(NOT NS_CMSIS_NN_VERSION STREQUAL _fake_version)
    _fail("NS_CMSIS_NN_VERSION='${NS_CMSIS_NN_VERSION}' (expected ${_fake_version})")
  endif()
  if(NOT NS_CMSIS_NN_TARGET_CPU STREQUAL _target_cpu)
    _fail("NS_CMSIS_NN_TARGET_CPU='${NS_CMSIS_NN_TARGET_CPU}' (expected ${_target_cpu})")
  endif()
  if(NOT NS_CMSIS_NN_TOOLCHAIN STREQUAL _toolchain)
    _fail("NS_CMSIS_NN_TOOLCHAIN='${NS_CMSIS_NN_TOOLCHAIN}' (expected ${_toolchain})")
  endif()
  if(NOT NS_CMSIS_NN_TOOLCHAIN_COMPILER STREQUAL "GNU")
    _fail("NS_CMSIS_NN_TOOLCHAIN_COMPILER='${NS_CMSIS_NN_TOOLCHAIN_COMPILER}' (expected GNU)")
  endif()

elseif(CASE STREQUAL "version_mismatch")
  # Against a 9.9.9 package: a plain version takes that release or a later 9.x; a range is honoured as written,
  # upper bound included. Each request runs in a child cmake, since a found package defines its targets.
  foreach(_req
      "=1" "0=0" "9.0.0=1" "9.9.9=1" "8.0.0=0" "10.0.0=0" "99.0.0=0"
      "9.0.0...<10.0.0=1" "8.0.0...<10.0.0=1" "9.0.0...9.9.9=1" "9.0.0...<9.9.9=0" "10.0.0...<11.0.0=0")
    string(REPLACE "=" ";" _req "${_req}")
    list(GET _req 0 _spec)
    list(GET _req 1 _want)
    set(_probe "${CMAKE_BINARY_DIR}/_version_probe")
    file(REMOVE_RECURSE "${_probe}")
    file(WRITE "${_probe}/CMakeLists.txt"
"cmake_minimum_required(VERSION 3.19)
project(probe C)
find_package(ns-cmsis-nn ${_spec} QUIET PATHS \"${_pkg_dir}/cmake\" NO_DEFAULT_PATH)
if(ns-cmsis-nn_FOUND)
  file(WRITE \"${_probe}/found\" 1)
else()
  file(WRITE \"${_probe}/found\" 0)
endif()
")
    execute_process(COMMAND ${CMAKE_COMMAND} -S "${_probe}" -B "${_probe}/_b"
                    RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_VARIABLE _err)
    if(NOT _rc EQUAL 0)
      _fail("find_package(ns-cmsis-nn ${_spec}) probe did not configure:\n${_err}")
    else()
      file(READ "${_probe}/found" _got)
      if(NOT _got STREQUAL _want)
        _fail("find_package(ns-cmsis-nn ${_spec}) against ${_fake_version}: found=${_got}, expected ${_want}")
      endif()
    endif()
  endforeach()

elseif(CASE STREQUAL "cpu_mismatch")
  # Pretend the consumer is building for cortex-m0 — the package is for m4.
  set(CMAKE_C_FLAGS "-mcpu=cortex-m0 -mthumb" CACHE STRING "" FORCE)
  # Capture the FATAL_ERROR by driving find_package in a child cmake.
  # We expect a non-zero exit.
  set(_probe "${CMAKE_BINARY_DIR}/_cpu_probe")
  file(REMOVE_RECURSE "${_probe}")
  file(MAKE_DIRECTORY "${_probe}")
  file(WRITE "${_probe}/CMakeLists.txt"
"cmake_minimum_required(VERSION 3.15)
project(probe C)
set(CMAKE_C_FLAGS \"-mcpu=cortex-m0 -mthumb\")
find_package(ns-cmsis-nn REQUIRED PATHS \"${_pkg_dir}/cmake\" NO_DEFAULT_PATH)
")
  execute_process(
    COMMAND ${CMAKE_COMMAND} -S "${_probe}" -B "${_probe}/_b"
    RESULT_VARIABLE _rc
    OUTPUT_VARIABLE _out
    ERROR_VARIABLE  _err)
  if(_rc EQUAL 0)
    _fail("cpu mismatch probe unexpectedly succeeded (expected FATAL_ERROR)\n${_out}\n${_err}")
  endif()
  string(FIND "${_err}" "Download the matching per-arch tarball" _msg_idx)
  if(_msg_idx EQUAL -1)
    _fail("cpu mismatch probe failed but without the expected diagnostic; stderr:\n${_err}")
  endif()

elseif(CASE STREQUAL "features_superset")
  find_package(ns-cmsis-nn ${_fake_version} EXACT REQUIRED
               PATHS "${_pkg_dir}/cmake" NO_DEFAULT_PATH)

  if(NOT NS_CMSIS_NN_HAS_F32)
    _fail("features_superset: NS_CMSIS_NN_HAS_F32='${NS_CMSIS_NN_HAS_F32}', expected true")
  endif()
  if(NOT NS_CMSIS_NN_HAS_F16)
    _fail("features_superset: NS_CMSIS_NN_HAS_F16='${NS_CMSIS_NN_HAS_F16}', expected true")
  endif()
  if(TARGET cmsis-nn)
    get_target_property(_defs cmsis-nn INTERFACE_COMPILE_DEFINITIONS)
    list(FIND _defs "ARM_NN_ENABLE_F32=1" _f32_idx)
    if(_f32_idx EQUAL -1)
      _fail("features_superset: ARM_NN_ENABLE_F32=1 not auto-forwarded onto cmsis-nn; got: ${_defs}")
    endif()
    list(FIND _defs "ARM_NN_ENABLE_F16=1" _f16_idx)
    if(_f16_idx EQUAL -1)
      _fail("features_superset: ARM_NN_ENABLE_F16=1 not auto-forwarded onto cmsis-nn; got: ${_defs}")
    endif()
  endif()
  # manifest.json itself must also record the same capabilities (what was
  # actually compiled in, per the buildconfig.json sidecar) — not just the
  # cmake config's mirror of it.
  file(READ "${_pkg_dir}/manifest.json" _manifest_json)
  string(JSON _manifest_f32 GET "${_manifest_json}" features f32)
  string(JSON _manifest_f16 GET "${_manifest_json}" features f16)
  string(JSON _manifest_verified GET "${_manifest_json}" features verified)
  if(NOT _manifest_f32)
    _fail("features_superset: manifest.json features.f32='${_manifest_f32}', expected true")
  endif()
  if(NOT _manifest_f16)
    _fail("features_superset: manifest.json features.f16='${_manifest_f16}', expected true")
  endif()
  if(NOT _manifest_verified)
    _fail("features_superset: manifest.json features.verified='${_manifest_verified}', expected true (sourced from buildconfig.json sidecar)")
  endif()

elseif(CASE STREQUAL "features_legacy_manifest")
  find_package(ns-cmsis-nn ${_fake_version} EXACT REQUIRED
               PATHS "${_pkg_dir}/cmake" NO_DEFAULT_PATH)

  # Conservative fallback: a manifest/config with no feature metadata at
  # all must never claim float capability.
  if(NS_CMSIS_NN_HAS_F32)
    _fail("features_legacy_manifest: NS_CMSIS_NN_HAS_F32='${NS_CMSIS_NN_HAS_F32}', expected unset/FALSE for a feature-less legacy package")
  endif()
  if(NS_CMSIS_NN_HAS_F16)
    _fail("features_legacy_manifest: NS_CMSIS_NN_HAS_F16='${NS_CMSIS_NN_HAS_F16}', expected unset/FALSE for a feature-less legacy package")
  endif()
  if(TARGET cmsis-nn)
    get_target_property(_defs cmsis-nn INTERFACE_COMPILE_DEFINITIONS)
    list(FIND _defs "ARM_NN_ENABLE_F32=1" _f32_idx)
    if(NOT _f32_idx EQUAL -1)
      _fail("features_legacy_manifest: ARM_NN_ENABLE_F32=1 unexpectedly forwarded for a legacy package with no features block")
    endif()
    list(FIND _defs "ARM_NN_ENABLE_F16=1" _f16_idx)
    if(NOT _f16_idx EQUAL -1)
      _fail("features_legacy_manifest: ARM_NN_ENABLE_F16=1 unexpectedly forwarded for a legacy package with no features block")
    endif()
  endif()

else()
  message(FATAL_ERROR "Unknown CASE='${CASE}'. Valid: happy, version_mismatch, cpu_mismatch, features_superset, features_legacy_manifest.")
endif()

# ----------------------------------------------------------------------------
# Report.
# ----------------------------------------------------------------------------
if(_failures)
  message(FATAL_ERROR "find_package wiring [${CASE}] FAILED:${_failures}")
endif()

message(STATUS "find_package wiring [${CASE}] OK.")
