# ns-cmsis-nn host planner

Plans ns-cmsis-nn layers ahead of time for a target build (RFC #829): which kernel a call reaches, the size and role
of its `ctx` buffer, and the size of any prepared constant stream. It reuses the library's own route selectors
(`Include/Internal/arm_nn_dispatch.h`) and scratch-size queries, compiled for the host, so a planner and the firmware
cannot disagree. API: `include/arm_nn_plan.h`.
A plan stays valid on later releases of the same major version, from the first release the
[compatibility policy](../docs/guides/releases.md#compatibility-within-a-major-version) covers.

- The target ISA (scalar, DSP, MVE), `ARM_MATH_AUTOVECTORIZE` and `CMSIS_NN_USE_SINGLE_ROUNDING` are runtime inputs.
  `Include/arm_nn_build_target.h` derives the firmware build's values from the compiler's macros
  (`ARM_NN_BUILD_ISA`, `ARM_NN_BUILD_HAS_*`), and `ns_cmsis_nn_contracts.unmet()` names the features a planned
  implementation requires that a build lacks. A caller that generates code writes its own build check from them.
  Those tokens only say whether an entry can run on a build. A plan's route and sizes hold for the ISA, the
  autovectorize and single-rounding settings and the toolchain it was made for, so a caller that keeps a plan must
  also stop a build for another target: `arm_avgpool_s8`, for example, needs no scratch on MVE and a scratch buffer
  on DSP, and both builds meet its tokens.
- The target toolchain is fixed per build (`ARM_NN_PLAN_TOOLCHAIN=gcc|armclang`) because a few routes and sizes
  depend on it at compile time; a plan for another toolchain returns `ARM_NN_PLAN_E_TARGET`.
- Covered so far: `arm_depthwise_conv_wrapper_s8`, `arm_depthwise_conv_s8_opt` (planar or channelwise for a given
  `ctx->size`), `arm_fully_connected_wrapper_s8`, `arm_fully_connected_per_channel_packed_s8` and `arm_avgpool_s8` /
  `arm_max_pool_s8`. A caller that picks the kernel itself plans a direct call by manifest implementation id:
  `arm_nn_plan_depthwise_conv_s8_entry` (the generic, 3x3, channelwise, planar and both opt_3x3 entries) and
  `arm_nn_plan_fully_connected_s8_entry` (`arm_fully_connected_s8`, `arm_fully_connected_per_channel_s8`). Each
  applies the entry's own gate (`arm_depthwise_conv_s8_opt_3x3_supported()`, `..._c64_s1_supported()`,
  `arm_depthwise_conv_s8_opt_planar_supported()`) and the limits past which it rejects or miscomputes a layer.
- `arm_nn_plan_buffer_bytes` answers every buffer `size_query` in `Tests/KernelContracts/kernel_implementations.json`
  for a target ISA, with the library's own query; a new query in the manifest needs an entry there.

```
cmake -S Planner -B build/plan -DARM_NN_PLAN_TOOLCHAIN=gcc
cmake --build build/plan
```

`sources.txt` lists the sources (planner and the library queries it calls); `scripts/tests/test_planner.py` builds
from it and checks every plan against those queries.
