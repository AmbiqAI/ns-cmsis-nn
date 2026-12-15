# ns_cmsis_nn_contracts

The one reader of an ns-cmsis-nn checkout's kernel contracts (RFC #829), shared by helia-core-tester and heliaAOT so
neither keeps its own port of the library's dispatch, sizing or weight preparation.

- `load_signatures(root)`: `Tests/KernelContracts/kernel_contracts.json`, every public prototype, cross-checked
  against the headers it names.
- `load_implementations(root, signatures)`: `Tests/KernelContracts/kernel_implementations.json`, per implementation its
  entry, wrapper route, build features, buffers and their size queries, preparation steps and numerics claim; bound to
  the signature export by sha256.
- `build_planner(root, toolchain)` and `Planner`: the host planner library (`Planner/`), built with the host C
  compiler from the checkout's own sources and cached by their content. A plan names the kernel, the manifest
  implementation it reaches and the bytes its buffers need; `buffer_bytes(target, implementation_id, buffer, **operands)`
  evaluates one manifest buffer's size query for the target; `depthwise_conv_s8_entry(target, implementation_id, ...)`
  and `fully_connected_s8_entry(...)` plan a direct call of the entry a manifest implementation names; a routed plan's `route_value` is what the wrapper's
  `arm_nn_*_select()` returns on the target and `route_name` its `arm_nn_dispatch.h` constant (`route_enums(root)`); `vector_sum_s8` and
  `pack_fully_connected_per_channel_packed_s8` run the library's own preparation code.
- `open_planner(root, toolchain)`: all three, bound together. Without `root` it is the release the installed wheel
  carries (`bundled_root()`), with the planner prebuilt: no checkout, no git URL and no host compiler.
- `unmet(implementation, features)`: the `requires` tokens of an implementation and of its route that a build with
  `features` (manifest feature tokens) lacks.
- `render_requirements(implementations)`: the C block for generated code that calls those implementations. It
  includes `Include/arm_nn_build_target.h` and, for each `requires` token of each implementation and of its route,
  tests the token's `ARM_NN_BUILD_HAS_*` macro, so a build that lacks one stops with an `#error` naming the
  implementation and the token. It pins no ISA or toolchain, so portable source can carry it to every build that
  meets the tokens.

Every inconsistency raises (`ContractError`, `PlannerError`, `PlanRefused`); nothing falls back
to a default.

A release wheel's version is the ns-cmsis-nn release (the manifest's `library_version`); any other build is
`<release>.post0.dev0`, after the release its manifest names and before the next, so it never satisfies
`==<release>`. Releases publish `py3-none` wheels to
[PyPI](https://pypi.org/project/ns-cmsis-nn-contracts/) for Linux (x86-64, arm64; glibc), macOS (universal2) and
Windows (x86-64) and no sdist, so other hosts install from a checkout (below); releases older than the package's
first upload are not on PyPI. Each wheel carries `Include/`, both exports and the planner for both toolchains,
and `open_planner()` refuses a bundle whose release differs from the installed distribution's:

```
pip install ns-cmsis-nn-contracts==<release>
```

From a checkout (development, CI) the package stays pure Python and builds the planner on first use with the host C
compiler, cached per user. Warnings stop that build only with `NS_CMSIS_NN_PLAN_WERROR=1`, which CI sets:

```
pip install "ns-cmsis-nn-contracts @ git+https://github.com/AmbiqAI/ns-cmsis-nn@<sha>#subdirectory=python"
```

`NS_CMSIS_NN_CONTRACTS_BUNDLE=1` makes a build write the bundle (`.github/workflows/wheels.yml` builds the release
wheels with cibuildwheel).

```python
from ns_cmsis_nn_contracts import Target, open_planner, render_requirements, unmet

planner = open_planner()  # the wheel's release; open_planner(cmsis_nn_root, "gcc") plans from a checkout
plan = planner.depthwise_conv_wrapper_s8(Target("mve"), input_dims=(1, 8, 8, 16), filter_dims=(1, 3, 3, 16),
                                         output_dims=(1, 8, 8, 16), ch_mult=1, padding=(1, 1))
plan.implementation.id, plan.ctx_bytes

assert not unmet(plan.implementation, {"mvei", "dsp", "mvef", "mve_f16"})  # an M55 build's features
model_c_prelude = render_requirements([plan.implementation])  # stops a firmware build that lacks one
```

Tests: `python -m pytest python/tests` (needs a host C compiler; `tests/test_installed_wheel.py` runs against an
installed wheel, and `NS_CMSIS_NN_REQUIRE_BUNDLE=1` turns its skip into a failure) and `scripts/tests/test_build_target_cross.py` (needs
arm-none-eabi-gcc; `NS_CMSIS_NN_REQUIRE_CROSS=1` turns its skip into a failure).
