# Changelog

## [7.51.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.50.0...v7.51.0) (2026-12-15)


### Features

* **conv:** add arm_convolve_1x1_s8_dsp, a DSP pointwise entry for per-layer selection ([#952](https://github.com/AmbiqAI/ns-cmsis-nn/issues/952)) ([f4fefd9](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f4fefd9ef7aa7f5f01f2987f98bb2657a390cee7))


### Bug Fixes

* **conv:** keep instrumentation out of arm_convolve_1x1_s8_dsp's assembly and cover the entry ([#960](https://github.com/AmbiqAI/ns-cmsis-nn/issues/960)) ([abb7843](https://github.com/AmbiqAI/ns-cmsis-nn/commit/abb7843d03e532f13b3551c5a30b3a25282c0745))

## [7.50.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.49.0...v7.50.0) (2026-12-10)


### Features

* **contracts:** publish ns-cmsis-nn-contracts as release wheels ([ed85276](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ed85276ab9b483a1bf5efce670eb6e06452f4d5b))
* **contracts:** publish ns-cmsis-nn-contracts as release wheels ([976b9be](https://github.com/AmbiqAI/ns-cmsis-nn/commit/976b9bed585e6641309359e71ce5f8d1b8683e46))
* merge dev/kernel-contracts into main ([54b3959](https://github.com/AmbiqAI/ns-cmsis-nn/commit/54b39593eb302710433c74c07d23e9e21350e22e))
* **planner:** plan direct calls of the depthwise and fully connected entries ([#944](https://github.com/AmbiqAI/ns-cmsis-nn/issues/944)) ([7fb3982](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7fb39823688964426f43b45069882ca4bdb3f0fa))


### Bug Fixes

* **contracts:** address Copilot review of the wheels workflow ([9ca8014](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9ca8014f3cc3ceee16e603efffe46579e361ba36))
* **contracts:** check out the contract exports with LF everywhere ([c9ffc4c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c9ffc4c1cf9545bde07412edabf8f3368ee2a399))
* **contracts:** give wheels built outside a release a dev version ([#942](https://github.com/AmbiqAI/ns-cmsis-nn/issues/942)) ([f330300](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f3303000fc76608ccf3133fcd139dd2d567d6591))
* **contracts:** ship the licence files in the wheel's dist-info ([#941](https://github.com/AmbiqAI/ns-cmsis-nn/issues/941)) ([092dfda](https://github.com/AmbiqAI/ns-cmsis-nn/commit/092dfda251eb10d51061cddde46dc7f4e10fc979))
* **kc:** address Copilot review of [#899](https://github.com/AmbiqAI/ns-cmsis-nn/issues/899) ([dfd54f2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/dfd54f2101f84fa449d8dca7dfb23dbad8f0002d))
* **kc:** address Copilot review of [#899](https://github.com/AmbiqAI/ns-cmsis-nn/issues/899) ([09e2409](https://github.com/AmbiqAI/ns-cmsis-nn/commit/09e24093eed7a72903024704d00e2c201c64fbe7))
* **releases:** state what stays compatible within a major version and enforce it in find_package ([#943](https://github.com/AmbiqAI/ns-cmsis-nn/issues/943)) ([2e416e5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2e416e53e605087136c692428a6ebcc98d328bc2))

## [7.49.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.48.0...v7.49.0) (2026-11-29)


### Features

* add Boolean mask casts and direct true-count reduction ([#934](https://github.com/AmbiqAI/ns-cmsis-nn/issues/934)) ([1bf1508](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1bf1508a012825bfeec7296e2cd25e7125a0c62a))
* add FP32 GREATER and SELECT_V2 with broadcasting ([#926](https://github.com/AmbiqAI/ns-cmsis-nn/issues/926)) ([21abfd4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/21abfd49f6512884e85bd2309ad06c0f6d47abb1))
* add FP32 last-axis L2 normalization for embedding heads ([#931](https://github.com/AmbiqAI/ns-cmsis-nn/issues/931)) ([1f89d66](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1f89d668fa0ade7673d877367f99bc3477fbd31a))
* add native FP16 paired sine and cosine ([#933](https://github.com/AmbiqAI/ns-cmsis-nn/issues/933)) ([e32a33a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e32a33a18df3780909c68777e47e9c12c6dd6ce5))
* add paired FP32 sine and cosine for Cortex-M ([#932](https://github.com/AmbiqAI/ns-cmsis-nn/issues/932)) ([943cf96](https://github.com/AmbiqAI/ns-cmsis-nn/commit/943cf9677bc79ce1312e9d427e05c89df2db9c9d))
* broadcast FP16 and FP32 squared difference ([#915](https://github.com/AmbiqAI/ns-cmsis-nn/issues/915)) ([08ca750](https://github.com/AmbiqAI/ns-cmsis-nn/commit/08ca7502f3db76975a22eeefa34caa85dde09ac1))
* **conv:** support grouped convolution in float16 ([#236](https://github.com/AmbiqAI/ns-cmsis-nn/issues/236)) ([92448e2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/92448e2c99db02fe0ee578f794e8e5b33166c781))
* **conv:** support grouped float32 convolution ([#497](https://github.com/AmbiqAI/ns-cmsis-nn/issues/497)) ([f8e41ee](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f8e41ee1ba23d606310ee4f620b4868ed54ce706))
* **resize:** add FP32 and FP16 bilinear resize ([#923](https://github.com/AmbiqAI/ns-cmsis-nn/issues/923)) ([5f8f478](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5f8f478b57c13723bd8e083fb6f88608c04b3e27))


### Performance

* **predicates:** accelerate Cortex-M4 FP32 comparison and selection ([#927](https://github.com/AmbiqAI/ns-cmsis-nn/issues/927)) ([09d823e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/09d823ecf79870afe35fd171fb2d1a273417462e))
* **predicates:** accelerate MVE FP32 comparison and broadcast selection ([#930](https://github.com/AmbiqAI/ns-cmsis-nn/issues/930)) ([b34931d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b34931d1eabdcf9a96fbf5cd5dc006594b946eea))

## [7.48.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.47.2...v7.48.0) (2026-11-22)


### Features

* add a Corstone-320 NSX entry point for integer kernels ([#913](https://github.com/AmbiqAI/ns-cmsis-nn/issues/913)) ([5a2d78b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5a2d78be4eecf376bb1c6bc5c6f568447ca2bea7))


### Bug Fixes

* **headers:** make FP16 finite limits valid in strict C11 ([#912](https://github.com/AmbiqAI/ns-cmsis-nn/issues/912)) ([ee830b5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ee830b50b4c336129b6cbe1044f047a299b33a04))

## [7.47.2](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.47.1...v7.47.2) (2026-11-21)


### Bug Fixes

* **kernels:** validate ReverseSequence and ScatterND indices and bound MVE activation lookups ([#908](https://github.com/AmbiqAI/ns-cmsis-nn/issues/908)) ([efe7771](https://github.com/AmbiqAI/ns-cmsis-nn/commit/efe7771d0e97505e3c1d2188ab3a53269a7e7156))

## [7.47.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.47.0...v7.47.1) (2026-11-20)


### Bug Fixes

* **ci:** refresh Python certificate trust after emSign incident ([#895](https://github.com/AmbiqAI/ns-cmsis-nn/issues/895)) ([fc15b5c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/fc15b5cf8a87d19078d913295766c6858166c3c4)), closes [#893](https://github.com/AmbiqAI/ns-cmsis-nn/issues/893)
* **ci:** use verified emSign remediation image ([#897](https://github.com/AmbiqAI/ns-cmsis-nn/issues/897)) ([a15e5b1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a15e5b14d2bce570917de764f55d9140b66fa108)), closes [#893](https://github.com/AmbiqAI/ns-cmsis-nn/issues/893)
* **zephyr:** support Apollo510 MVE word accesses with default integer types ([#907](https://github.com/AmbiqAI/ns-cmsis-nn/issues/907)) ([8dbfbef](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8dbfbef6ab1c8a0bb1e52ad28e5d6b62e83b8b88))

## [7.47.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.46.0...v7.47.0) (2026-10-18)


### Notes for integrators

The default FP16 depthwise entries now accumulate in float32 on MVE and run more instructions than in 7.46.0; for speed, call the `_acc16` entries, which keep the 7.46.0 float16-lane results for windows of at most 32 taps (target latency is not yet measured).


### Features

* **conv:** accumulate the default FP16 depthwise entries in float32 on MVE ([#881](https://github.com/AmbiqAI/ns-cmsis-nn/issues/881)) ([05f0384](https://github.com/AmbiqAI/ns-cmsis-nn/commit/05f03844586b12de37d9c43d0b26554f0f44e806))


### Bug Fixes

* **basicmath:** keep subnormal squares on the MVE path of arm_elementwise_squared_difference_f32 ([#878](https://github.com/AmbiqAI/ns-cmsis-nn/issues/878)) ([2bef3ae](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2bef3ae931dae757b16fc5372e484d7e3e601a24)), closes [#877](https://github.com/AmbiqAI/ns-cmsis-nn/issues/877)

## [7.46.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.45.1...v7.46.0) (2026-10-17)


### Features

* **kernels:** helia-rt parity for reduce, dequantize, PReLU and strided slice ([#875](https://github.com/AmbiqAI/ns-cmsis-nn/issues/875)) ([a51e075](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a51e075b0500f7e3e33d3b79b2a6f649d4c391ed))


### Bug Fixes

* **compiler:** use the builtin CLZ for clang without ACLE ([#874](https://github.com/AmbiqAI/ns-cmsis-nn/issues/874)) ([517012f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/517012f02259dfaf7f0ef996843296dd7acb8067))

## [7.45.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.45.0...v7.45.1) (2026-10-17)


### Notes for integrators

* ATfE (LLVM) Cortex-M55 builds of `arm_reduce_max_f32/f16` and `arm_reduce_min_f32/f16` in earlier releases returned ±0 where a subnormal input's exact bits were required; GCC and armclang builds were unaffected. Rebuild or update ATfE Cortex-M55 libraries (#853).
* `arm_softmax_f32` and `arm_softmax_f16` no longer return `ARM_CMSIS_NN_ARG_ERROR` for rows holding NaN, +Inf or only -Inf. The status now reflects argument validity only, and such rows have unspecified outputs while every other row is still computed. Previously an all -Inf row returned the error on MVE builds but not on scalar builds, and NaN/+Inf rows depended on the compiler (#854).
* ATfE fast-math builds could select a different source pixel in nearest-neighbor resize at float32 rounding boundaries (#852).
* The scalar FP16 softmax and sigmoid exponential no longer floors at 2^-14, so wide scalar FP16 softmax rows normalize correctly (#861).
* An LLVM miscompile of the scalar FP16 softmax LUT in `ARM_MATH_AUTOVECTORIZE` builds (ATfE 19.1.5/22.1/23.1, armclang 6.24) is avoided and guarded in CI (#864). Shipped libraries use explicit MVE and were not affected.

### Bug Fixes

* **ci:** bound legacy simulator runs and retain diagnostics ([14182c0](https://github.com/AmbiqAI/ns-cmsis-nn/commit/14182c0353977bf196e71acf0264fa66d0a8076a)), closes [#843](https://github.com/AmbiqAI/ns-cmsis-nn/issues/843)
* **conv:** preserve wide DSP 1x1 column counts ([93f9710](https://github.com/AmbiqAI/ns-cmsis-nn/commit/93f971045b9d861978298db5bd7d252448b57959)), closes [#771](https://github.com/AmbiqAI/ns-cmsis-nn/issues/771)
* **depthwise:** bound MVE s16 cursor arithmetic ([3358b59](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3358b59b8335ed82f63de2c7286a13bec3ae221c)), closes [#772](https://github.com/AmbiqAI/ns-cmsis-nn/issues/772)
* **reduce:** keep float reduce max/min subnormals under LLVM ([#858](https://github.com/AmbiqAI/ns-cmsis-nn/issues/858)) ([4fd2704](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4fd27044f602516eae5636f3a510e1c16a845f0e)), closes [#853](https://github.com/AmbiqAI/ns-cmsis-nn/issues/853)
* **resize:** preserve float32 nearest-neighbor rounding ([#856](https://github.com/AmbiqAI/ns-cmsis-nn/issues/856)) ([4fe23e9](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4fe23e9f443d31d85a73d09500458f76ff51e1a0)), closes [#852](https://github.com/AmbiqAI/ns-cmsis-nn/issues/852)
* **softmax:** avoid Clang MVE FP16 LUT miscompile ([0dc07ec](https://github.com/AmbiqAI/ns-cmsis-nn/commit/0dc07ecd020cd95e33547104d5f30e5e986f2a8d)), closes [#864](https://github.com/AmbiqAI/ns-cmsis-nn/issues/864)
* **softmax:** make float softmax status independent of input values ([#859](https://github.com/AmbiqAI/ns-cmsis-nn/issues/859)) ([777c133](https://github.com/AmbiqAI/ns-cmsis-nn/commit/777c1330461804290cbfe1cee1927779750555f9)), closes [#854](https://github.com/AmbiqAI/ns-cmsis-nn/issues/854)
* **softmax:** preserve scalar f16 exponential underflow ([0e559e6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/0e559e6acd6a9364482551eeb3ecd0beb00a08a7)), closes [#861](https://github.com/AmbiqAI/ns-cmsis-nn/issues/861)
* **test:** initialize UART in accumulator wrap suite ([55fffd1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/55fffd133e87370207038507d6dd5d29113b90a9)), closes [#843](https://github.com/AmbiqAI/ns-cmsis-nn/issues/843) [#813](https://github.com/AmbiqAI/ns-cmsis-nn/issues/813)
* **test:** link ACfE runtime dependencies in GNU harnesses ([#857](https://github.com/AmbiqAI/ns-cmsis-nn/issues/857)) ([a4b88a1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a4b88a1e48f92170f18a8f8f2ddf5b3cb32171d2)), closes [#340](https://github.com/AmbiqAI/ns-cmsis-nn/issues/340)


### Performance

* **conv:** batch four outputs per requantise in s16 group conv ([5e9381c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5e9381c7013312d2af9f5fdbf2cab4eda3f13a0c))
* **conv:** cache small-channel FP16 weights ([#851](https://github.com/AmbiqAI/ns-cmsis-nn/issues/851)) ([7cc4bb0](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7cc4bb04783c06a0b44471d0985ae7aa58248b59)), closes [#480](https://github.com/AmbiqAI/ns-cmsis-nn/issues/480)
* **conv:** route bounded four-channel f32 shapes through MVE tiles ([ab25ae2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ab25ae2aafbc11bea1190a8da6510a50dfc91bd4)), closes [#480](https://github.com/AmbiqAI/ns-cmsis-nn/issues/480)
* **depthwise:** streamline MVE tap traversal ([#860](https://github.com/AmbiqAI/ns-cmsis-nn/issues/860)) ([ff323d8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ff323d84813be5ef0dac899de85311a94f422c56)), closes [#855](https://github.com/AmbiqAI/ns-cmsis-nn/issues/855)


### Refactoring

* **core:** share reverse-subtraction helper declarations ([#869](https://github.com/AmbiqAI/ns-cmsis-nn/issues/869)) ([6d03777](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6d037777bd5cd447875c6c7147d451541d2d2449)), closes [#728](https://github.com/AmbiqAI/ns-cmsis-nn/issues/728)

## [7.45.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.44.2...v7.45.0) (2026-10-16)


### Notes for integrators

* FP16 depthwise convolution with one input channel now queries enough scratch for the packed filter plus a KH × KW × 2-byte patch row. Affected 1×1 cases need two extra bytes; this is not a universal two-byte increment. Consumers that calculate scratch independently must update their calculation (heliaAOT PR781). Existing smaller buffers retain the generic fallback; regenerate allocations to use the intended optimized route. The existing packed and generic routes can differ on NaN clamping.
* Issue #771 retains a separate fast s8 1×1 DSP counter-width concern. References below identify related work, not completion of every referenced issue or backlog ledger.

### Features

* add Boolean logical AND OR and NOT kernels ([#820](https://github.com/AmbiqAI/ns-cmsis-nn/issues/820)) ([5e0ba6b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5e0ba6b1fe522900d8fc965c3b75205f80522869))
* add Boolean reductions and equality kernels ([27abf23](https://github.com/AmbiqAI/ns-cmsis-nn/commit/27abf23e8ecc130550f62c97a6928c99905536ed))
* add FP16 and FP32 negation kernels ([#827](https://github.com/AmbiqAI/ns-cmsis-nn/issues/827)) ([f1fbe5e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f1fbe5e968e5c9c8e04aa0b4ca0ce245fa457478)); Refs [#824](https://github.com/AmbiqAI/ns-cmsis-nn/issues/824)
* add FP32 and FP16 division with broadcasting ([#832](https://github.com/AmbiqAI/ns-cmsis-nn/issues/832)) ([2235856](https://github.com/AmbiqAI/ns-cmsis-nn/commit/22358568848eb584ec35188a918b838d18b4ef33)); Refs [#831](https://github.com/AmbiqAI/ns-cmsis-nn/issues/831)
* add FP32 elementwise squared difference ([9473fb6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9473fb635f5a6ee1e9a752c410aadc087d4f47e1)); Refs [#840](https://github.com/AmbiqAI/ns-cmsis-nn/issues/840) [#523](https://github.com/AmbiqAI/ns-cmsis-nn/issues/523)
* add INT32 comparisons and SELECT_V2 ([#826](https://github.com/AmbiqAI/ns-cmsis-nn/issues/826)) ([39fb1f8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/39fb1f8d49e4b866a5372e6e012baa20c9b73624)); Refs [#825](https://github.com/AmbiqAI/ns-cmsis-nn/issues/825)


### Bug Fixes

* **ci:** cover specialization and enum macro contracts ([a338d1d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a338d1d5edf054bdc9db6b165a03249915d038b0))
* **conv:** bound s8 transpose convolution geometry ([#803](https://github.com/AmbiqAI/ns-cmsis-nn/issues/803)) ([32e922e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/32e922eb8e6bd100b10d7ce88e5958aa6cac2a0d)); Refs [#795](https://github.com/AmbiqAI/ns-cmsis-nn/issues/795)
* **conv:** correct batch outputs and bound convolution geometry ([#823](https://github.com/AmbiqAI/ns-cmsis-nn/issues/823)) ([6c6d692](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6c6d692496351f0be5bc6d4ccf873758ae2d0319)); Refs [#770](https://github.com/AmbiqAI/ns-cmsis-nn/issues/770) [#779](https://github.com/AmbiqAI/ns-cmsis-nn/issues/779) [#780](https://github.com/AmbiqAI/ns-cmsis-nn/issues/780) [#786](https://github.com/AmbiqAI/ns-cmsis-nn/issues/786) [#771](https://github.com/AmbiqAI/ns-cmsis-nn/issues/771)
* **conv:** validate floating-point convolution domains ([882fb6d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/882fb6de74e6e054fb89860f28b794b63d71b040)); Refs [#682](https://github.com/AmbiqAI/ns-cmsis-nn/issues/682)
* define s16 softmax shift and empty-row handling ([c6515c0](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c6515c02177fa6f19eb0ef152e9f535227374b64)); Refs [#796](https://github.com/AmbiqAI/ns-cmsis-nn/issues/796) [#797](https://github.com/AmbiqAI/ns-cmsis-nn/issues/797)
* **depthwise:** reserve sufficient FP16 cin1 scratch ([#839](https://github.com/AmbiqAI/ns-cmsis-nn/issues/839)) ([2dec4eb](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2dec4eb3c6c11e2303b0bdc73eefdbe23de88dc3)); Refs [#694](https://github.com/AmbiqAI/ns-cmsis-nn/issues/694)
* keep quantization tail pointers within arrays ([#818](https://github.com/AmbiqAI/ns-cmsis-nn/issues/818)) ([66354be](https://github.com/AmbiqAI/ns-cmsis-nn/commit/66354be28d2bb9317ca2c1745e89f9187591637d)); Refs [#762](https://github.com/AmbiqAI/ns-cmsis-nn/issues/762)
* keep vector sum and SVDF tail pointers within arrays ([#819](https://github.com/AmbiqAI/ns-cmsis-nn/issues/819)) ([c299f86](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c299f8689a025de1b7989002816194b4536bfda8)); Refs [#762](https://github.com/AmbiqAI/ns-cmsis-nn/issues/762)
* **kernels:** correct float build guards and s8 row-broadcast pointers ([e06deae](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e06deae749c2160d57aab73876e0f6ab224bc37b))
* **kernels:** guard f16 routing and dequantization/transpose bounds ([705ffb5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/705ffb5dd08ea7618c51760c033b211da667d434))
* **nn:** define s8 accumulator and weight-sum wrapping ([#837](https://github.com/AmbiqAI/ns-cmsis-nn/issues/837)) ([d49029e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d49029e7e002a572dd8f7110ed56a9cf7bda0cd3)); Refs [#788](https://github.com/AmbiqAI/ns-cmsis-nn/issues/788) [#688](https://github.com/AmbiqAI/ns-cmsis-nn/issues/688)
* **nn:** define s8 accumulator wrapping across five helper kernels ([2d3b712](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2d3b712c28556a4b32d308f713fd8f65e64b661d))
* **nn:** keep matrix and transpose pointers within objects ([79ab06c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/79ab06cfa8e6c81b96b1d9ea69a6aa8692fd8cc8)); Refs [#669](https://github.com/AmbiqAI/ns-cmsis-nn/issues/669) [#794](https://github.com/AmbiqAI/ns-cmsis-nn/issues/794)
* **pack:** use ASCII component descriptions ([3b12c27](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3b12c2700d84fe0ea9fde8a79d485b7386cebd04)); Refs [#762](https://github.com/AmbiqAI/ns-cmsis-nn/issues/762)
* preserve dividend for exponent-zero assembly division ([3199014](https://github.com/AmbiqAI/ns-cmsis-nn/commit/319901408d7fbba39ec34752c319e17fb96e6d73)); Refs [#713](https://github.com/AmbiqAI/ns-cmsis-nn/issues/713)
* **requantize:** correct single-rounding MVE tails and convolution references ([#838](https://github.com/AmbiqAI/ns-cmsis-nn/issues/838)) ([2325cf6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2325cf624d2f53bcee26b1aee6345b5c4a2f58ab))
* select floating-point control registers by Arm execution state ([#836](https://github.com/AmbiqAI/ns-cmsis-nn/issues/836)) ([f3a473e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f3a473e749467f524e9c91e1f6c276123e44b7ef)); Refs [#835](https://github.com/AmbiqAI/ns-cmsis-nn/issues/835)
* **softmax:** correct probability boundaries and shift-31 arithmetic ([#828](https://github.com/AmbiqAI/ns-cmsis-nn/issues/828)) ([3066137](https://github.com/AmbiqAI/ns-cmsis-nn/commit/306613718783c53acd363b58691259930bc2bb54)); Refs [#792](https://github.com/AmbiqAI/ns-cmsis-nn/issues/792) [#710](https://github.com/AmbiqAI/ns-cmsis-nn/issues/710)
* **test:** initialize ignored SVDF metadata ([91730ec](https://github.com/AmbiqAI/ns-cmsis-nn/commit/91730ec6e9576b06922b7175a43546d9884b5c05))
* **test:** isolate Unity generation and complete build validation ([855ec5f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/855ec5f5f605fd5f158f8c17d867ea9e46b12398))


### Performance

* **conv:** keep the input pixel resident in 1x1 s16 convolution ([d0a3226](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d0a3226cde62647568235e7166d86a2928e02586))
* **depthwise:** support partial channel groups in MVE 3x3 kernels ([#816](https://github.com/AmbiqAI/ns-cmsis-nn/issues/816)) ([cddb190](https://github.com/AmbiqAI/ns-cmsis-nn/commit/cddb1909cf6d7b318d127faca2326e3d0adb7ebc)); Refs [#814](https://github.com/AmbiqAI/ns-cmsis-nn/issues/814)
* **elementwise:** fold the caller's left shift into the s16 requantise ([2bcb2ce](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2bcb2ce324b3a5c321d8ba467435295fe060bb4e))
* **mean:** vectorize single-axis s16 reduction ([fe6218c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/fe6218c71476fc74e13ecd199a89ec2a1fd80e40))
* **quantize:** peel the tail so the s16 requantise loop drops predication ([8e1896e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8e1896e1e7f906b2ca925dc5ff5fa91d45cd2481))
* **reshape:** coalesce depth and space transform copies ([#817](https://github.com/AmbiqAI/ns-cmsis-nn/issues/817)) ([8358d65](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8358d65a4aeb0beafce856b3e5be43837c122394)); Refs [#814](https://github.com/AmbiqAI/ns-cmsis-nn/issues/814)
* **resize:** add int8 bilinear kernels with MVE power-of-two paths ([#815](https://github.com/AmbiqAI/ns-cmsis-nn/issues/815)) ([dc30a55](https://github.com/AmbiqAI/ns-cmsis-nn/commit/dc30a55fbb13bbeeb8b52e9c1421aff5add15939)); Refs [#814](https://github.com/AmbiqAI/ns-cmsis-nn/issues/814)


### Refactoring

* **mean:** route every arm_mean_s8 scalar finish through one helper ([4dc7f42](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4dc7f422a7d51115034fab4623bc3b2ec764c2c3))
* **mean:** route every arm_mean_s8 scalar finish through one helper ([e46561a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e46561a6a535b810237260a2417578dac26191d6)); Refs [#685](https://github.com/AmbiqAI/ns-cmsis-nn/issues/685)

## [7.44.2](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.44.1...v7.44.2) (2026-10-11)


### Notes for integrators

This patch restores s16 depthwise convolution layers that 7.44.0 and 7.44.1 rejected for having a dimension, padding, stride or dilation above 65,535. The fix applies fully where the MVE kernel runs (MVE builds without `ARM_MATH_AUTOVECTORIZE`), and on the DSP path within the limits below. Scratch sizes are unchanged.

* **s16 depthwise layers above 65,535 ([#787](https://github.com/AmbiqAI/ns-cmsis-nn/issues/787), [#789](https://github.com/AmbiqAI/ns-cmsis-nn/pull/789)).** Since 7.44.0, `arm_depthwise_conv_fast_s16()` returned `ARM_CMSIS_NN_ARG_ERROR` on MVE and DSP builds for any layer with a value above 65,535.
  * For example, a 1x3 filter dilated by 65,536 over an input 131,073 wide: 7.43.0 computed it, and 7.44.2 computes it again.
  * Both kernels of `arm_depthwise_conv_fast_s16()`, the MVE one and the DSP one, form their indices in int32_t. The DSP kernel keeps its channel counters as uint16_t and the first tap index of an output as int16_t.
  * **Limits by path:**
    * **MVE kernel:** each value up to INT32_MAX / 4, within the existing int32_t product bounds.
    * **DSP path** (DSP builds without the MVE kernel, including Cortex-M55 with `ARM_MATH_AUTOVECTORIZE`): also at most 65,535 channels, padding and stride at most 32,767, and (output W or H - 1) * stride - padding at most 32,767.
      * An input W or H above 65,535 therefore runs there only when the output extent is small, for example with a large stride or dilation.
      * 7.43.0 could give wrong output for layers these limits reject.
    * **Builds without DSP:** run the generic kernel, which takes its values as uint16_t, so these layers remain an argument error there.
  * `arm_depthwise_conv_s16()` takes the same layers on MVE builds without `ARM_MATH_AUTOVECTORIZE` when its filter has fewer than 512 taps; otherwise it runs its generic kernel.
  * `arm_depthwise_conv_wrapper_s16()` follows whichever function it routes to.
  * `arm_nn_depthwise_conv_s16_args_invalid()` in `arm_nnsupportfunctions.h` now holds only the generic kernel's 16-bit rule. The int32_t bounds moved to `arm_nn_depthwise_conv_s16_index_invalid()`.
  * **Code size:**
    * The new argument checks add about 0.2 to 0.4 KB to `arm_depthwise_conv_s16()` on every build, and about 0.2 KB to `arm_depthwise_conv_fast_s16()` on MVE and DSP builds.
    * With compilers that inline the DSP kernel (clang-based ones such as ATfE and Arm Compiler 6), `arm_depthwise_conv_fast_s16()` also grows by a second inlined copy of the kernel. With ATfE on Cortex-M4 that is about 1.7 KB at -Os and up to about 3 KB at -O3.
    * Under GCC the kernel itself is the same as in 7.44.1.


### Bug Fixes

* **conv:** let the s16 depthwise MVE and DSP kernels take values above 65,535 ([#789](https://github.com/AmbiqAI/ns-cmsis-nn/issues/789)) ([1d12780](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1d12780be2d965b0fdb9adbc6260d19e5918565f)); Refs [#787](https://github.com/AmbiqAI/ns-cmsis-nn/issues/787)

## [7.44.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.44.0...v7.44.1) (2026-10-11)


### Notes for integrators

This patch fixes out-of-bounds writes and reads and wrong output in depthwise and s16 convolution kernels, mostly on builds without MVE. The library also builds for integer-only MVE now. Scratch sizes are unchanged.

* **Depthwise im2col fills ([#766](https://github.com/AmbiqAI/ns-cmsis-nn/issues/766), [#781](https://github.com/AmbiqAI/ns-cmsis-nn/pull/781)).** These im2col paths wrote past their scratch buffer when padding was taller than the filter, when an output row lay wholly below the input, or when the input was empty:
  * the DSP path of `arm_depthwise_conv_fast_s16()` (builds with DSP and without MVE, and MVE builds with `ARM_MATH_AUTOVECTORIZE`);
  * the DSP channel path of `arm_depthwise_conv_s8_opt()` and `arm_depthwise_conv_s8_opt_channelwise()` (builds with DSP and without MVE);
  * the non-MVE path of `arm_depthwise_conv_s4_opt()` (every build without MVE, including Cortex-M0).

  They now fill exactly the filter's rows, and their outputs equal the generic kernels' outputs. The `arm_depthwise_conv_wrapper_*` functions that route to them are covered.

  `arm_depthwise_conv_s4_opt()` now also returns `ARM_CMSIS_NN_ARG_ERROR`, on every build, for a negative channel count, filter width or filter height.
* **s16 convolution past 512 columns ([#777](https://github.com/AmbiqAI/ns-cmsis-nn/issues/777), [#782](https://github.com/AmbiqAI/ns-cmsis-nn/pull/782)).** On builds without MVE, `arm_convolve_s16()` with an int64 bias and more than 512 filter columns per group had two defects:
  * **Leftover pixel:** the output pixel left over from an odd number of output pixels accumulated in int32. Near-full-scale inputs overflowed it and gave wrong output.
  * **Last odd channel (DSP builds):** the last of an odd number of output channels read up to three columns past the filter and im2col rows, and added them to the output, when the column count was not a multiple of 4.

  The leftover pixel now accumulates past 512 columns in int64, as the other outputs already did, and the odd channel takes its tail count from the first 512 columns only. MVE builds are unchanged.

  With an int32 bias, accumulation stays int32, as in TFLite's reference, so full-scale filters of about 517 columns or more can still overflow in both (#777).
* **Integer-only MVE builds ([#778](https://github.com/AmbiqAI/ns-cmsis-nn/issues/778), [#783](https://github.com/AmbiqAI/ns-cmsis-nn/pull/783)).** The library now builds for a Cortex-M55 without the MVE floating-point extension, for example `-mcpu=cortex-m55+nomve.fp`. `arm_dequantize_s8_f32()` and `arm_dequantize_s16_f32()` use their scalar loop there, as on builds without MVE. Full-MVE builds without `ARM_MATH_AUTOVECTORIZE` are unchanged.

  With `ARM_MATH_AUTOVECTORIZE`, these two functions now also use the scalar loop. It can be slower where the compiler does not vectorize it (GCC 14.2 does not). Outputs match for normal scales in the default rounding mode.


### Bug Fixes

* **conv:** accumulate s16 convolutions in int64 past 512 columns ([#782](https://github.com/AmbiqAI/ns-cmsis-nn/issues/782)) ([d7ee593](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d7ee593f8937ba240a9322bd9e7702a495d9294e)); Refs [#777](https://github.com/AmbiqAI/ns-cmsis-nn/issues/777)
* **conv:** keep the depthwise DSP im2col fills inside their buffers ([#781](https://github.com/AmbiqAI/ns-cmsis-nn/issues/781)) ([9dbd61e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9dbd61e3e5ebd9182d5f42774431e720076688d8)); Refs [#766](https://github.com/AmbiqAI/ns-cmsis-nn/issues/766)
* **quant:** build the s8 and s16 dequantize kernels for integer-only MVE ([#783](https://github.com/AmbiqAI/ns-cmsis-nn/issues/783)) ([3758fa6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3758fa6397e5ef2bc5b85251b8eb11a5dd7843f1)); Refs [#778](https://github.com/AmbiqAI/ns-cmsis-nn/issues/778)

## [7.44.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.43.0...v7.44.0) (2026-10-11)


### Notes for integrators

This release changes ABI and argument behavior under a minor version; read these notes before upgrading.

* **ABI: enum-valued fields in public structs are now `int32_t` ([#764](https://github.com/AmbiqAI/ns-cmsis-nn/issues/764), [#765](https://github.com/AmbiqAI/ns-cmsis-nn/pull/765)).** This covers the weight-format, layout and activation-type fields of the conv, fully connected, batch matmul, transpose and LSTM parameter structs (f32, f16 and the int8 LSTM gate). Their size no longer depends on the compiler's enum convention.
  * **Who must rebuild:** every caller or library compiled with short enums: arm-none-eabi-gcc by default, or any compiler given `-fshort-enums`, as heliaRT gives armclang and ATfE. Each of these fields grows from 1 to 4 bytes.
  * **Size and offset changes:** two f16 structs change size or offset. `cmsis_nn_fc_params_f16` goes from 6 to 8 bytes. `cmsis_nn_bmm_params_f16` goes from 8 to 12 bytes, with `rhs_format` moving from offset 6 to 8.
  * **Why same-size structs still need a rebuild:** in every other struct the field now fills former padding, so the size is the same. An old caller still leaves three bytes of the field undefined, and the new library reads them.
  * **Unaffected builds:** builds with int-sized enums (the default for armclang, ATfE and host compilers) are unchanged.
  * **Source compatibility:** C code that assigns the enum constants compiles unchanged. C++ code that reads one of these fields back into an enum-typed variable needs a cast.
* **Convolution argument checks ([#773](https://github.com/AmbiqAI/ns-cmsis-nn/pull/773)).** These entries now return `ARM_CMSIS_NN_ARG_ERROR` and write nothing for arguments their kernels would narrow, wrap or overflow. Accepted calls produce the same output as before, except that a non-MVE `arm_convolve_s8()` patch wider than 65,535 values, which was truncated, is now computed correctly.
  * **`arm_convolve_s8()`** and its direct entries `arm_convolve_1x1_out_s8()`, `arm_convolve_s8_small_cin()` and `arm_convolve_s8_3x3_c16_s1()` reject:
    * dimensions, padding or strides outside [0, 65,535];
    * filter, input or output tensors or planes above INT32_MAX elements;
    * a patch above INT32_MAX / 4 values, or an output size times stride or a dilated kernel span above INT32_MAX / 2.
  * **`arm_depthwise_conv_s16()` and `arm_depthwise_conv_fast_s16()`** reject:
    * dimensions, padding, strides or dilations outside [0, 65,535];
    * a stride or dilation of 0;
    * sizes past the kernels' int32 indices.

    Where a kernel keeps the first tap index in int16, they also reject padding or stride above 32,767 and a first-tap index above 32,767. That covers builds without the MVE kernel, filters of 512 or more taps, and the DSP path of `arm_depthwise_conv_fast_s16()`.
  * **`arm_convolve_1x1_s8_fast()`** rejects a negative N, H, W or C_OUT, a C_IN below 1, and a pixel count above INT32_MAX. It returns success without writing when N, H, W or C_OUT is 0.
  * **`arm_convolve_1x1_s16_ns_np_nd()`** rejects a negative C_OUT, which wrote uninitialized accumulators ([#763](https://github.com/AmbiqAI/ns-cmsis-nn/issues/763)). It also rejects a C_IN or filter depth below 1, grouped layers, and a C_IN that differs from the filter depth.
  * **Support header:** `arm_nn_convolve_s8_groups_invalid()` in `arm_nnsupportfunctions.h` is replaced by the out-of-line `arm_nn_convolve_s8_args_invalid(conv_params, input_dims, filter_dims, output_dims)`, defined in the new `Source/NNSupportFunctions/arm_nn_convolve_s8_args_invalid.c`. The CMake, pack and module lists include the file; hand-maintained source lists must add it.
* **s16 depthwise on MVE ([#751](https://github.com/AmbiqAI/ns-cmsis-nn/pull/751)).** `arm_depthwise_conv_s16()` and `arm_depthwise_conv_fast_s16()` share a vectorized MVE kernel with identical outputs.
  * **Speed:** across 28 cases on Apollo510, the geometric mean speed-up is 2.8–3.4x depending on toolchain and memory, and the slowest case is 1.7x.
  * **Size:** adds 3,128 bytes of `.text` with GCC 14.2 and 2,158 bytes with ATfE 22.1 on Cortex-M55.
  * **Buffer:** MVE builds still size and require the fast kernel's im2col buffer, which the MVE kernel does not read.
* **`arm_depthwise_conv_fast_s16()` and `ch_mult`.** It now returns `ARM_CMSIS_NN_ARG_ERROR` on every build when `ch_mult` is not 1, as documented ([#751](https://github.com/AmbiqAI/ns-cmsis-nn/pull/751)).


### Bug Fixes

* **api:** make enum-typed fields of public structs fixed-width ([#765](https://github.com/AmbiqAI/ns-cmsis-nn/issues/765)) ([9d8ea11](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9d8ea110279b0d721b6f81f569234e0b3c382161)); Refs [#764](https://github.com/AmbiqAI/ns-cmsis-nn/issues/764) [#693](https://github.com/AmbiqAI/ns-cmsis-nn/issues/693)
* **conv:** reject s8 and s16 convolution arguments that wrap their sizes and indices ([#773](https://github.com/AmbiqAI/ns-cmsis-nn/issues/773)) ([4a84143](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4a84143e478f3882f3cd38424c9c2c4fcaf7891d))


### Performance

* **conv:** vectorize s16 depthwise with a shared MVE kernel ([#751](https://github.com/AmbiqAI/ns-cmsis-nn/issues/751)) ([074a3ac](https://github.com/AmbiqAI/ns-cmsis-nn/commit/074a3ac493759ca1c0cb67135016bfec59a07a18))


### Chores

* **release:** retype the pending release as 7.44.0 ([#776](https://github.com/AmbiqAI/ns-cmsis-nn/issues/776)) ([09d42e8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/09d42e80f58e08b05dc2272df67a9144f3b8c15f)); Refs [#762](https://github.com/AmbiqAI/ns-cmsis-nn/issues/762)

## [7.43.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.42.0...v7.43.0) (2026-10-10)


### Features

* add exact float16 GELU activation ([#761](https://github.com/AmbiqAI/ns-cmsis-nn/issues/761)) ([9109611](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9109611837ac62714f960498978004661b1d0dc9)), closes [#743](https://github.com/AmbiqAI/ns-cmsis-nn/issues/743)


### Bug Fixes

* route s8/s16 transpose last-axis swaps to the MVE path ([#759](https://github.com/AmbiqAI/ns-cmsis-nn/issues/759)) ([9f233a4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9f233a4504d4a7ed94311de08eec3bf42f2c518f))

## [7.42.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.41.0...v7.42.0) (2026-10-09)


### Features

* add exact float32 GELU activation ([945affd](https://github.com/AmbiqAI/ns-cmsis-nn/commit/945affd987dd47e0b1e1c5a6f11f04f1e8ac0916)), closes [#743](https://github.com/AmbiqAI/ns-cmsis-nn/issues/743)
* **conv:** add direct s16 transpose convolution (golden) ([319d78f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/319d78fe637c2537327c2022a033ef8736771a6f))
* **conv:** add direct s16 transpose convolution (golden) ([6180ce4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6180ce4db48ac6b169359d5e1bffd6fe01901dc8)), closes [#750](https://github.com/AmbiqAI/ns-cmsis-nn/issues/750)


### Bug Fixes

* **conv:** check every dimension in the s16 transpose conv sizer ([b27999e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b27999e4a89aad509fe425faf9cccc6723c15335))
* **conv:** scope the s16 transpose conv bit-exact claim ([ba4ab29](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ba4ab29adb86b66ee554ce9a700f88fe0908c69d)), closes [#750](https://github.com/AmbiqAI/ns-cmsis-nn/issues/750)
* keep concat copy destinations within output bounds ([7cee5fc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7cee5fc553590026ace1f100f259dcd69e921c54)), closes [#755](https://github.com/AmbiqAI/ns-cmsis-nn/issues/755)

## [7.41.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.40.0...v7.41.0) (2026-10-07)


### Features

* add precise packed FP16 matrix multiplication ([bcf000c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/bcf000c0a88ea99697366f151f503a6f80e262d1)), closes [#643](https://github.com/AmbiqAI/ns-cmsis-nn/issues/643)
* **quant:** add mixed-sign 8-bit requantization ([203e736](https://github.com/AmbiqAI/ns-cmsis-nn/commit/203e736bdd0f64a903e3a192c19ebba9d9a2a0ba)), closes [#729](https://github.com/AmbiqAI/ns-cmsis-nn/issues/729)


### Bug Fixes

* **quant:** preserve s16 saturation and bound vector tails ([4fcd2aa](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4fcd2aa954ffe8796397d58deb6822113d0977a3)), closes [#733](https://github.com/AmbiqAI/ns-cmsis-nn/issues/733) [#729](https://github.com/AmbiqAI/ns-cmsis-nn/issues/729)

## [7.40.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.39.3...v7.40.0) (2026-10-05)


### Features

* **float:** direct entries for each route of arm_convolve_f16/f32 and arm_depthwise_conv_f16 ([#698](https://github.com/AmbiqAI/ns-cmsis-nn/issues/698)) ([bef5d95](https://github.com/AmbiqAI/ns-cmsis-nn/commit/bef5d958a78ee0672297416ad477cfb81a8c3403)), closes [#674](https://github.com/AmbiqAI/ns-cmsis-nn/issues/674)
* **quant:** widen float16 bits to float32 without float16 support ([#719](https://github.com/AmbiqAI/ns-cmsis-nn/issues/719)) ([3ae7f30](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3ae7f309229763bddade5d37529a8d4758bd86dc)), closes [#717](https://github.com/AmbiqAI/ns-cmsis-nn/issues/717)
* **s8:** row-broadcast direct entries for arm_mul_s8 and arm_add_s8 ([#695](https://github.com/AmbiqAI/ns-cmsis-nn/issues/695)) ([20f5bde](https://github.com/AmbiqAI/ns-cmsis-nn/commit/20f5bde46d5d50a5d540e63b2867e82605d38dd3)), closes [#676](https://github.com/AmbiqAI/ns-cmsis-nn/issues/676)


### Bug Fixes

* **conv:** compute weight-sum sizes in int32 and reject sizes that do not fit ([#687](https://github.com/AmbiqAI/ns-cmsis-nn/issues/687)) ([2fde446](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2fde4462c88e246773d738027d5f020888be6e37)), closes [#679](https://github.com/AmbiqAI/ns-cmsis-nn/issues/679)
* **conv:** keep a NULL bias NULL across the groups of arm_convolve_s8 and arm_convolve_1x1_out_s8 ([#701](https://github.com/AmbiqAI/ns-cmsis-nn/issues/701)) ([a7c7a27](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a7c7a270f5e735d5d3311fe022edb442c482414d)), closes [#697](https://github.com/AmbiqAI/ns-cmsis-nn/issues/697)
* **conv:** reject s16 convolution depths that do not make whole groups ([#725](https://github.com/AmbiqAI/ns-cmsis-nn/issues/725)) ([7b309f3](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7b309f3ff918846530dff3181979a2ed77ecc926)), closes [#706](https://github.com/AmbiqAI/ns-cmsis-nn/issues/706)
* **conv:** reject the grouped shapes arm_convolve_s8 and arm_convolve_1x1_out_s8 cannot compute ([#708](https://github.com/AmbiqAI/ns-cmsis-nn/issues/708)) ([3e435e5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3e435e535f62602844d70c5050017f03cde8c3e4)), closes [#699](https://github.com/AmbiqAI/ns-cmsis-nn/issues/699) [#700](https://github.com/AmbiqAI/ns-cmsis-nn/issues/700) [#702](https://github.com/AmbiqAI/ns-cmsis-nn/issues/702)
* **softmax:** correctly round long rows of near-equal values in s8, s8_s16 and u8 ([#715](https://github.com/AmbiqAI/ns-cmsis-nn/issues/715)) ([abd765d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/abd765ddba66a4405be249f33b786c2d5011d4dc))
* **softmax:** left-shift unsigned values in the s8 and u8 softmax requantization ([#712](https://github.com/AmbiqAI/ns-cmsis-nn/issues/712)) ([42148d0](https://github.com/AmbiqAI/ns-cmsis-nn/commit/42148d07ea80f2661f37f2473b03b2c46529c755)), closes [#704](https://github.com/AmbiqAI/ns-cmsis-nn/issues/704)


### Performance

* **conv:** fill depth-1 im2col taps in one call per pixel in arm_convolve_s8 ([#724](https://github.com/AmbiqAI/ns-cmsis-nn/issues/724)) ([07fb2ee](https://github.com/AmbiqAI/ns-cmsis-nn/commit/07fb2eeee1d74f9d257cc6ab5f643431a3bfb6ba)), closes [#718](https://github.com/AmbiqAI/ns-cmsis-nn/issues/718)
* **mean:** reduce H and W in arm_mean_s8 without MVE in four-channel passes ([#689](https://github.com/AmbiqAI/ns-cmsis-nn/issues/689)) ([ecc4289](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ecc42893fd32d2b80c8524492d459583e9fef8c5)), closes [#678](https://github.com/AmbiqAI/ns-cmsis-nn/issues/678)
* **support:** copy and fill a word at a time on ATfE's byte-loop C library targets ([#716](https://github.com/AmbiqAI/ns-cmsis-nn/issues/716)) ([bad50f9](https://github.com/AmbiqAI/ns-cmsis-nn/commit/bad50f9d9bc1423aa8df18187c2f57b9b16f7d97)), closes [#714](https://github.com/AmbiqAI/ns-cmsis-nn/issues/714)

## [7.39.3](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.39.2...v7.39.3) (2026-10-04)


### Bug Fixes

* **concat:** accept any input count in arm_concatenation_s32 ([#668](https://github.com/AmbiqAI/ns-cmsis-nn/issues/668)) ([4d7d48e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4d7d48e35b515d65abefdfadb9a685adc3e3eba3)), closes [#667](https://github.com/AmbiqAI/ns-cmsis-nn/issues/667)


### Performance

* **conv:** add a short-K direct entry for pointwise layers with up to 16 input channels ([#677](https://github.com/AmbiqAI/ns-cmsis-nn/issues/677)) ([f3261a3](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f3261a34b73cc70f92e1cdfd343091afb5b52056)), closes [#672](https://github.com/AmbiqAI/ns-cmsis-nn/issues/672)
* **conv:** run long-K 1xN no-padding rows through the contiguous-K matmul ([#663](https://github.com/AmbiqAI/ns-cmsis-nn/issues/663)) ([ce01c57](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ce01c57ce2549f86e07dd55c8dc32ef4c046a5d1)), closes [#659](https://github.com/AmbiqAI/ns-cmsis-nn/issues/659)
* **fc:** add a per-channel s8 fully connected entry on a weight stream packed ahead of time ([#686](https://github.com/AmbiqAI/ns-cmsis-nn/issues/686)) ([a08d4f6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a08d4f6beee230c9932bdec7d2d2f8930ada6f33)), closes [#675](https://github.com/AmbiqAI/ns-cmsis-nn/issues/675)
* **s8:** requantize right-shift-only layers without the left-shift step ([#664](https://github.com/AmbiqAI/ns-cmsis-nn/issues/664)) ([16af1d0](https://github.com/AmbiqAI/ns-cmsis-nn/commit/16af1d0ad7d2370f74262085ab2d6dbffcc599be)), closes [#660](https://github.com/AmbiqAI/ns-cmsis-nn/issues/660)

## [7.39.2](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.39.1...v7.39.2) (2026-10-02)


### Bug Fixes

* **pack:** export the pack root as an include path ([#658](https://github.com/AmbiqAI/ns-cmsis-nn/issues/658)) ([b07f524](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b07f52405542a6d5de9308d81018284aff46299d)), closes [#657](https://github.com/AmbiqAI/ns-cmsis-nn/issues/657) [#512](https://github.com/AmbiqAI/ns-cmsis-nn/issues/512)
* **pool:** share one window check across the pooling kernels and admit an INT32_MIN final step ([#655](https://github.com/AmbiqAI/ns-cmsis-nn/issues/655)) ([e9b868b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e9b868b142fd5e85c0f3b106b7ed32cb1fe75994)), closes [#652](https://github.com/AmbiqAI/ns-cmsis-nn/issues/652) [#555](https://github.com/AmbiqAI/ns-cmsis-nn/issues/555)

## [7.39.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.39.0...v7.39.1) (2026-10-01)


### Bug Fixes

* **arg:** float ARG_MAX/ARG_MIN skip NaN as LiteRT does ([#650](https://github.com/AmbiqAI/ns-cmsis-nn/issues/650)) ([1be3538](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1be35389f8a61fb885998ef3cec13d7158e0a8a6))
* **dw:** stop the float depthwise sizers reserving to-conv scratch for ch_mult 1 ([#646](https://github.com/AmbiqAI/ns-cmsis-nn/issues/646)) ([b0be438](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b0be43888e8a1be260e336b2db7b14b3cb507166)), closes [#625](https://github.com/AmbiqAI/ns-cmsis-nn/issues/625)
* **f16:** accumulate the generic depthwise scalar leg in float32 ([#647](https://github.com/AmbiqAI/ns-cmsis-nn/issues/647)) ([03fba7a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/03fba7abc95f634b348dfe6b4d3a6326778e7325)), closes [#645](https://github.com/AmbiqAI/ns-cmsis-nn/issues/645) [#386](https://github.com/AmbiqAI/ns-cmsis-nn/issues/386)
* **pool:** reject empty and out-of-range pooling windows before any write ([#651](https://github.com/AmbiqAI/ns-cmsis-nn/issues/651)) ([5576282](https://github.com/AmbiqAI/ns-cmsis-nn/commit/55762829be17b728759f8a48cf7980427366284c)), closes [#630](https://github.com/AmbiqAI/ns-cmsis-nn/issues/630)

## [7.39.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.38.1...v7.39.0) (2026-10-01)


### Features

* **sqrt:** add a table-free int16 square root ([#642](https://github.com/AmbiqAI/ns-cmsis-nn/issues/642)) ([e6d6819](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e6d68190e347374e8866eefc427df9b5c34e9289))


### Bug Fixes

* **avgpool:** reject empty s16 pooling windows before any output write ([#627](https://github.com/AmbiqAI/ns-cmsis-nn/issues/627)) ([a0a65a4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a0a65a4e7dd0ed258589cb09e08fe41f40762548)), closes [#623](https://github.com/AmbiqAI/ns-cmsis-nn/issues/623)
* **f16:** define ARM_NN_F16_FINITE_LOWEST without promoting __fp16 ([#641](https://github.com/AmbiqAI/ns-cmsis-nn/issues/641)) ([ce093cd](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ce093cdb7de0ca7a0f8e291b8062662ce42d52bd)), closes [#637](https://github.com/AmbiqAI/ns-cmsis-nn/issues/637)
* **f32:** make the MVE tanh NaN and signed-zero results toolchain-independent ([#640](https://github.com/AmbiqAI/ns-cmsis-nn/issues/640)) ([2c01e87](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2c01e8753e7734f8d55a8494f1e22a568688ad62)), closes [#635](https://github.com/AmbiqAI/ns-cmsis-nn/issues/635)
* **pack:** declare every header each heliaCORE component includes ([#631](https://github.com/AmbiqAI/ns-cmsis-nn/issues/631)) ([8741755](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8741755d2c1878798ea37cfeec9aaa6721353364)), closes [#514](https://github.com/AmbiqAI/ns-cmsis-nn/issues/514)
* **sdk:** resolve Include/-prefixed header spellings from the SDK tarball ([#632](https://github.com/AmbiqAI/ns-cmsis-nn/issues/632)) ([9f2d5aa](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9f2d5aaef50ca474a14c3711017a6fad7af3cd28)), closes [#512](https://github.com/AmbiqAI/ns-cmsis-nn/issues/512)

## [7.38.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.38.0...v7.38.1) (2026-09-30)


### Bug Fixes

* **conv:** keep strided 1xN layers the s8 1xN kernel mis-stages off the 1xN route ([#618](https://github.com/AmbiqAI/ns-cmsis-nn/issues/618)) ([bac628b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/bac628bf7b45b94e5e42928e55010e066ecb2d8e)), closes [#616](https://github.com/AmbiqAI/ns-cmsis-nn/issues/616)
* **conv:** keep the MVE s8 GEMM's filter loads inside each filter row ([#606](https://github.com/AmbiqAI/ns-cmsis-nn/issues/606)) ([b641089](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b641089f075378b244c743e675f443f4e64b14ad))
* **conv:** route 1xN layers whose padding the 1xN kernels mishandle to other convolutions ([#615](https://github.com/AmbiqAI/ns-cmsis-nn/issues/615)) ([1e90466](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1e9046686560fa66189953e125f2909702304320)), closes [#614](https://github.com/AmbiqAI/ns-cmsis-nn/issues/614)
* **conv:** stage every padded window of the s8 1xN kernel from its geometry ([#620](https://github.com/AmbiqAI/ns-cmsis-nn/issues/620)) ([93fcf7d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/93fcf7d3f7792c50895bd780adc53a146580ec9b)), closes [#619](https://github.com/AmbiqAI/ns-cmsis-nn/issues/619) [#616](https://github.com/AmbiqAI/ns-cmsis-nn/issues/616)
* **depthwise:** reject a declared ctx-&gt;size below the s8_opt channel path's scratch ([#611](https://github.com/AmbiqAI/ns-cmsis-nn/issues/611)) ([377f258](https://github.com/AmbiqAI/ns-cmsis-nn/commit/377f258f43099cee026746e82213307f415959ae)), closes [#582](https://github.com/AmbiqAI/ns-cmsis-nn/issues/582)
* **f16:** run conv1d k5 whole channel steps outside a tail-predicated loop ([#610](https://github.com/AmbiqAI/ns-cmsis-nn/issues/610)) ([ae21330](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ae21330b86477f0c80cc2d41cb00312eb100f99e))
* **nn:** load each MVE GEMM and vec-mat chunk inside its own iteration ([#608](https://github.com/AmbiqAI/ns-cmsis-nn/issues/608)) ([f1d2bc6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f1d2bc671238c2927ca1ce1b0e652a10826ede45)), closes [#605](https://github.com/AmbiqAI/ns-cmsis-nn/issues/605)
* **s4:** decode int4 nibbles without shifting negative values ([#612](https://github.com/AmbiqAI/ns-cmsis-nn/issues/612)) ([47d8693](https://github.com/AmbiqAI/ns-cmsis-nn/commit/47d8693fe154ae1b60b51c96e0d134f95fbfa915))
* **test:** pass a Unity suite only on its zero-failure summary line ([#607](https://github.com/AmbiqAI/ns-cmsis-nn/issues/607)) ([8f62e0c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8f62e0c7e3af9757d6d1bd52e72685a05bcb2fe7)), closes [#559](https://github.com/AmbiqAI/ns-cmsis-nn/issues/559)

## [7.38.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.37.0...v7.38.0) (2026-09-29)


### Performance

* **f16:** fold MVE float16 accumulation into float32 every 32 taps ([#600](https://github.com/AmbiqAI/ns-cmsis-nn/issues/600)) ([1f6ec4e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1f6ec4eef63ae7b1acfa485bdf8c3605f5dc16d5)), closes [#586](https://github.com/AmbiqAI/ns-cmsis-nn/issues/586)


### Docs

* **contributing:** describe how kernels are structured to keep images small ([#604](https://github.com/AmbiqAI/ns-cmsis-nn/issues/604)) ([f34eea8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f34eea85a8ec27a0ee0f37a9b732d15c913b89ea)), closes [#594](https://github.com/AmbiqAI/ns-cmsis-nn/issues/594)

## [7.37.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.36.1...v7.37.0) (2026-09-29)


### Features

* **depthwise:** expose the planar and channel-vectorized s8 depthwise paths and their rule ([#580](https://github.com/AmbiqAI/ns-cmsis-nn/issues/580)) ([60898a4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/60898a4cbb59ed2d2df13beb3cd17fcfc5ec9cda)), closes [#568](https://github.com/AmbiqAI/ns-cmsis-nn/issues/568)


### Bug Fixes

* **depthwise:** index generic s4 weights by nibble for odd channel counts ([#574](https://github.com/AmbiqAI/ns-cmsis-nn/issues/574)) ([050f339](https://github.com/AmbiqAI/ns-cmsis-nn/commit/050f3391ffcaef2357cffc1a4639ca1614450cb5)), closes [#570](https://github.com/AmbiqAI/ns-cmsis-nn/issues/570)
* **depthwise:** keep the MVE s4 and padded s8 depthwise tails inside their operands ([#573](https://github.com/AmbiqAI/ns-cmsis-nn/issues/573)) ([7250afc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7250afccee68702404e3eb2bca1a5c7e8052b2da)), closes [#568](https://github.com/AmbiqAI/ns-cmsis-nn/issues/568)
* **docs:** add the optional emnapi packages npm 11.19 requires to the site lockfile ([#585](https://github.com/AmbiqAI/ns-cmsis-nn/issues/585)) ([670af6f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/670af6fbe79c2710c980a515098ee916ce3382f6)), closes [#584](https://github.com/AmbiqAI/ns-cmsis-nn/issues/584)


### Performance

* **conv:** add low input-depth direct entries and route them from arm_convolve_wrapper_s8 ([#595](https://github.com/AmbiqAI/ns-cmsis-nn/issues/595)) ([8e6535c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8e6535c1b3ece20aa8c92672e3b950085aaeaded)), closes [#578](https://github.com/AmbiqAI/ns-cmsis-nn/issues/578)
* **depthwise:** add direct 3x3 s8 depthwise entries that read the input in place ([#593](https://github.com/AmbiqAI/ns-cmsis-nn/issues/593)) ([2adc614](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2adc61482768b8df1ce4298ecac45567d2697fa7)), closes [#581](https://github.com/AmbiqAI/ns-cmsis-nn/issues/581)

## [7.36.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.36.0...v7.36.1) (2026-09-27)


### Bug Fixes

* **basicmath:** saturate the output offset in the MVE s8 multiply ([#565](https://github.com/AmbiqAI/ns-cmsis-nn/issues/565)) ([ee03cbc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ee03cbc0e765a545b2500d04bf96dcfa1425058d)), closes [#561](https://github.com/AmbiqAI/ns-cmsis-nn/issues/561)
* **depthwise:** keep the MVE s16 fast kernel inside its operands ([#558](https://github.com/AmbiqAI/ns-cmsis-nn/issues/558)) ([570cd1c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/570cd1c4a0a549d20c375418db5c9ffbf0488d34)), closes [#557](https://github.com/AmbiqAI/ns-cmsis-nn/issues/557)


### Performance

* **basicmath:** fuse W-broadcast s8 add and mul and drop no-op add requantize steps ([#569](https://github.com/AmbiqAI/ns-cmsis-nn/issues/569)) ([81e4418](https://github.com/AmbiqAI/ns-cmsis-nn/commit/81e4418bc51f4da894e01646185882971ae5174c)), closes [#562](https://github.com/AmbiqAI/ns-cmsis-nn/issues/562)
* **depthwise:** vectorize few-channel and 1xk s8 depthwise across output pixels ([#566](https://github.com/AmbiqAI/ns-cmsis-nn/issues/566)) ([9d73416](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9d73416e4708c981bb41cf2635903446c369327b)), closes [#563](https://github.com/AmbiqAI/ns-cmsis-nn/issues/563)
* **mean:** vectorize float MEAN when the reduced axes are followed by kept axes ([#567](https://github.com/AmbiqAI/ns-cmsis-nn/issues/567)) ([94c8bf8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/94c8bf8ffb20ae0bf79ba4bcd4ce2a9516d33191)), closes [#564](https://github.com/AmbiqAI/ns-cmsis-nn/issues/564)

## [7.36.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.35.1...v7.36.0) (2026-09-26)


### Features

* **basicmath:** add float16 squared difference ([f41b773](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f41b773f08188b04bf3a37a58184ed39fed78ba9))


### Bug Fixes

* **activation:** define compatibility Hard Swish signed arithmetic ([#533](https://github.com/AmbiqAI/ns-cmsis-nn/issues/533)) ([4b1681e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4b1681e22fcc0205acf3947ec880a533f76fc07f))
* **activation:** preserve FP16 tanh NaNs and signed zeros ([#537](https://github.com/AmbiqAI/ns-cmsis-nn/issues/537)) ([834dde0](https://github.com/AmbiqAI/ns-cmsis-nn/commit/834dde068e0dfa61d53cf6b7663997eecd6eb1a6))
* complete [@param](https://github.com/param) documentation for the public headers and const-qualify the arm_sqrt_s8 LUT ([b87a0ca](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b87a0cad5ea2f1b5e51233a5c557091a6911aa3f))
* **f16:** accumulate the scalar 1xN and packed conv1d f16 legs in float32 ([#551](https://github.com/AmbiqAI/ns-cmsis-nn/issues/551)) ([28e947b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/28e947b79fa842769fcb2f58f0b3b6bf9e58709c)), closes [#465](https://github.com/AmbiqAI/ns-cmsis-nn/issues/465) [#386](https://github.com/AmbiqAI/ns-cmsis-nn/issues/386)
* **float:** reject float16 without MVE on GCC before 15.3 ([#545](https://github.com/AmbiqAI/ns-cmsis-nn/issues/545)) ([6517949](https://github.com/AmbiqAI/ns-cmsis-nn/commit/65179491c2114ccff173bec06d3f52edac850444)), closes [#487](https://github.com/AmbiqAI/ns-cmsis-nn/issues/487)
* **float:** require IEEE binary16 for float16 builds ([#544](https://github.com/AmbiqAI/ns-cmsis-nn/issues/544)) ([c000c30](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c000c3097b74151b9f193916e98ee544dd249d09)), closes [#511](https://github.com/AmbiqAI/ns-cmsis-nn/issues/511) [#538](https://github.com/AmbiqAI/ns-cmsis-nn/issues/538)
* **int4:** define low-nibble decoding in convolution paths ([#529](https://github.com/AmbiqAI/ns-cmsis-nn/issues/529)) ([112f487](https://github.com/AmbiqAI/ns-cmsis-nn/commit/112f487e6fdc8f7a5f296f5c40fad355579e723e))
* **tooling:** accept GitHub SSH URL remotes ([#486](https://github.com/AmbiqAI/ns-cmsis-nn/issues/486)) ([3bcf7d7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3bcf7d780b1f9ad854b8e5f250d52bda210654bd)), closes [#485](https://github.com/AmbiqAI/ns-cmsis-nn/issues/485)


### Performance

* **depthwise:** route dilated 1D 16x8 depthwise layers to the fast kernel ([#553](https://github.com/AmbiqAI/ns-cmsis-nn/issues/553)) ([b42ce32](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b42ce3229b6ba11385dcb2680f063d4b3ebf32a8)), closes [#473](https://github.com/AmbiqAI/ns-cmsis-nn/issues/473)
* **depthwise:** route dilated 1D int8 depthwise layers to the optimized kernel ([#552](https://github.com/AmbiqAI/ns-cmsis-nn/issues/552)) ([016743a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/016743a62b333a8fb5d9547a1f746ec8ea8c6f65)), closes [#473](https://github.com/AmbiqAI/ns-cmsis-nn/issues/473) [#476](https://github.com/AmbiqAI/ns-cmsis-nn/issues/476)


### Refactoring

* **cmake:** share source-build configuration across integrations ([#535](https://github.com/AmbiqAI/ns-cmsis-nn/issues/535)) ([377baeb](https://github.com/AmbiqAI/ns-cmsis-nn/commit/377baeb96127c012395360922945758801fd7dac))
* **test:** consolidate float probe registration ([#534](https://github.com/AmbiqAI/ns-cmsis-nn/issues/534)) ([1bbfb3f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1bbfb3fc3ddc0b823a6e12567bfb3d21c69619af))

## [7.35.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.35.0...v7.35.1) (2026-09-15)


### Bug Fixes

* include declared license files in CMSIS pack ([f0e8bbf](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f0e8bbf0fc2290d423b7fd59adcad7e63c8daae1)), closes [#506](https://github.com/AmbiqAI/ns-cmsis-nn/issues/506)


### Refactoring

* clarify float ARG representation constants ([#507](https://github.com/AmbiqAI/ns-cmsis-nn/issues/507)) ([795ff5d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/795ff5d8ffcae2bfaa708fcc7f0574531a0c985d)), closes [#505](https://github.com/AmbiqAI/ns-cmsis-nn/issues/505)

## [7.35.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.34.0...v7.35.0) (2026-09-13)


### Features

* add float argmin and argmax index reductions ([#503](https://github.com/AmbiqAI/ns-cmsis-nn/issues/503)) ([041adf8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/041adf863f60147290177094a01d470b6ca190fe))

## [7.34.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.33.1...v7.34.0) (2026-09-12)


### Features

* add FP16 and FP32 GATHER and GATHER_ND ([#496](https://github.com/AmbiqAI/ns-cmsis-nn/issues/496)) ([1327b17](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1327b17ee4cd2bfd42eab3e87af443587e25dc95))
* **float:** add FP16 and FP32 reduce-min/max kernels ([#499](https://github.com/AmbiqAI/ns-cmsis-nn/issues/499)) ([7c28064](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7c28064c047cde53cd87d8b9b61257ff43bdc549))

## [7.33.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.33.0...v7.33.1) (2026-09-10)

### Performance

* Improve FP32/FP16 ReduceSum generic traversal and spatial H/W/HW reductions, including portable scalar paths for supported non-MVE and autovectorized builds. Preserve sequential FP32 accumulation, one final FP16 narrowing, caller FP controls and existing API behavior. ([#488](https://github.com/AmbiqAI/ns-cmsis-nn/pull/488); Refs [#484](https://github.com/AmbiqAI/ns-cmsis-nn/issues/484)).

### Bug Fixes

* Handle valid empty FP16/FP32 UNPACK, PACK, SPLIT and rank-agnostic CONCATENATION calls without accessing null data buffers; retain metadata validation. ([#491](https://github.com/AmbiqAI/ns-cmsis-nn/pull/491); Refs [#489](https://github.com/AmbiqAI/ns-cmsis-nn/issues/489)).

### Notes for integrators

* No public kernel signatures, scratch requirements or numerical tolerances change. The known GCC Cortex-M55 `+nomve` scalar FP16 fault remains unqualified ([#487](https://github.com/AmbiqAI/ns-cmsis-nn/issues/487)).
* CORE retains direct ReduceSum compatibility and FP-control tests. The reviewed coverage baseline transition preserves the 81% floor and 0.15-point regression tolerance, then resumes normal comparison after a successful main run records the new epoch (Refs [#484](https://github.com/AmbiqAI/ns-cmsis-nn/issues/484)).

## [7.33.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.32.0...v7.33.0) (2026-09-07)


### Features

* add float16 nearest-neighbor resize ([42b5ba7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/42b5ba7cbd40503f5f2033ebc05a702cce80214b))
* **basicmath:** add arm_nn_sqrt_f32 and arm_nn_sqrt_f16 ([fd3fb3e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/fd3fb3e626d17d87b5bcfafc409b83e58d125980)), closes [#295](https://github.com/AmbiqAI/ns-cmsis-nn/issues/295)
* **basicmath:** add arm_rsqrt_f32 ([20f22e7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/20f22e75af14297da89365934c51a9b701c9b065)), closes [#295](https://github.com/AmbiqAI/ns-cmsis-nn/issues/295)
* **basicmath:** add f16 reciprocal square root ([b0c9ffc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b0c9ffcf56490bccebec5598f71909b208d25511))
* **basicmath:** float sqrt and rsqrt kernels ([#477](https://github.com/AmbiqAI/ns-cmsis-nn/issues/477)) ([575fcf1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/575fcf1a7c4646a96647f9e27ee977fd09542f02)), closes [#295](https://github.com/AmbiqAI/ns-cmsis-nn/issues/295)
* **float:** dequantize f16 to f32, rank-agnostic split/concat/pack/unpack, and fill ([#475](https://github.com/AmbiqAI/ns-cmsis-nn/issues/475)) ([ab60825](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ab60825d2e3c37443800c40362d8f9a5a7c28adc)), closes [#411](https://github.com/AmbiqAI/ns-cmsis-nn/issues/411)
* **reshape:** float nearest-neighbor resize, f32 and f16 ([#478](https://github.com/AmbiqAI/ns-cmsis-nn/issues/478)) ([e581b1e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e581b1eddfb33d78a9bc76d3b0e05f1d70a875a9)), closes [#254](https://github.com/AmbiqAI/ns-cmsis-nn/issues/254) [#411](https://github.com/AmbiqAI/ns-cmsis-nn/issues/411)
* **reshape:** shared float nearest-neighbor resize walker, f32 twin, sizers ([0fa4301](https://github.com/AmbiqAI/ns-cmsis-nn/commit/0fa4301c7b7b22a7e00132f01d93bea18d3661f4))


### Bug Fixes

* **basicmath:** guard rsqrt IEEE bit handling ([4b147c4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4b147c4199c4b6203d8f29001a543debbbdebf1b))
* **basicmath:** preserve rsqrt special values ([49fe4bf](https://github.com/AmbiqAI/ns-cmsis-nn/commit/49fe4bf53708bb098dc2c8e02572b7f32229fe97))
* **ci:** publish final commits before draft promotion ([#481](https://github.com/AmbiqAI/ns-cmsis-nn/issues/481)) ([ef63559](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ef6355935fb7198d9d63c04b769c0df39ec7f98e)), closes [#459](https://github.com/AmbiqAI/ns-cmsis-nn/issues/459)
* **reshape:** unblock the header placeholder gate; guard the resize walker's stride math ([8c38226](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8c382263f574a2e8b18d8a620cbfc1a60d6fa65c)), closes [#254](https://github.com/AmbiqAI/ns-cmsis-nn/issues/254) [#411](https://github.com/AmbiqAI/ns-cmsis-nn/issues/411)


### Performance

* **basicmath:** use native f16 rsqrt operations ([90275dc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/90275dc0f7266a63a282e42fc27cfd1097fa87e0))


### Refactoring

* **basicmath:** evaluate arm_rsqrt_f16 in float32 and round once ([302af18](https://github.com/AmbiqAI/ns-cmsis-nn/commit/302af18b61a975b79ae85f4f2fb22d05651fd42a)), closes [#295](https://github.com/AmbiqAI/ns-cmsis-nn/issues/295)

## [7.32.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.31.0...v7.32.0) (2026-09-06)


### Notes for integrators

* **Float build switches, one name (breaking on the experimental float surface, no major version bump).** `NSX_CMSIS_NN_ENABLE_F32`/`_F16` are removed; set `ARM_NN_ENABLE_F32`/`_F16` on the top-level and NSX paths (Zephyr keeps `NS_CMSIS_NN_ENABLE_*` in Kconfig), or call `ns_cmsis_nn_float_support` to query what a build was actually compiled with ([#420](https://github.com/AmbiqAI/ns-cmsis-nn/issues/420), [#454](https://github.com/AmbiqAI/ns-cmsis-nn/pull/454)). A stale name is a configure-time error that lists every stale name it saw.
* **Depthwise float support symbols removed.** `arm_nn_depthwise_conv3x3_nhwc_f32/f16` and `arm_nn_depthwise_conv_nt_t_f32/f16` are gone with the direct kernel; use `arm_depthwise_conv_wrapper_f32/f16`. `arm_depthwise_conv_f32/f16_get_buffer_size` now return 0 for every route except the MVE one-input-channel to-convolution route ([#448](https://github.com/AmbiqAI/ns-cmsis-nn/issues/448)).
* **hard_swish s8 compat rounding.** `arm_hard_swish_compat_s8` on MVE now truncates toward zero like the scalar leg and TFLM, so outputs that were one LSB low for inputs below the zero point or with a negative output multiplier change by one LSB ([#461](https://github.com/AmbiqAI/ns-cmsis-nn/pull/461)). The precise kernel is numerically unchanged.
* **GRU NaN contract.** `arm_gru_unidirectional_f32/f16` state their NaN behavior on the public declarations and the tester asserts it strictly on target ([#467](https://github.com/AmbiqAI/ns-cmsis-nn/pull/467), [#474](https://github.com/AmbiqAI/ns-cmsis-nn/pull/474)).
* **Transpose validation.** `arm_transpose_s8/s16/f16/f32` return `ARM_CMSIS_NN_ARG_ERROR` and write nothing for invalid dims or perm; the 2-D integer identity permutation now copies ([#443](https://github.com/AmbiqAI/ns-cmsis-nn/issues/443)).
* **int4.** int4 kernels are inherited from upstream CMSIS-NN; the tester covers fully connected, convolution and depthwise convolution for int4.

### Features

* **cortex-m0 float32** is supported through the soft-float scalar path and executed on every pull request on the Corstone-300 FVP ([#447](https://github.com/AmbiqAI/ns-cmsis-nn/issues/447), [#457](https://github.com/AmbiqAI/ns-cmsis-nn/pull/457)).
* **activation:** add arm_hard_swish_f16/f32 ([#413](https://github.com/AmbiqAI/ns-cmsis-nn/issues/413)) ([a82949c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a82949c31fe5866fbf0a54b6d12c32956859eb84))
* **basicmath:** add arm_nn_mean_f16 reduction ([#412](https://github.com/AmbiqAI/ns-cmsis-nn/issues/412)) ([628578b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/628578b91d73f72e4fe4d568529f78e5e5f8af3d))
* **basicmath:** add arm_nn_mean_f32 reduction ([#414](https://github.com/AmbiqAI/ns-cmsis-nn/issues/414)) ([9deca03](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9deca03c3879228c5e585248dc24f4d4b6f24a66))
* **basicmath:** NHWC broadcasting for the float elementwise sub/add/mul kernels ([#451](https://github.com/AmbiqAI/ns-cmsis-nn/issues/451)) ([32ab59b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/32ab59b1963d6e445dbfaa47dbbc4a6a2fe8f790)), closes [#415](https://github.com/AmbiqAI/ns-cmsis-nn/issues/415)


### Bug Fixes

* **activation:** scalar f16 tanh via LUT interpolation ([#426](https://github.com/AmbiqAI/ns-cmsis-nn/issues/426)) ([4fe041b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4fe041bc69fddada1ae09c0ecbe7f926f672b281))
* **api:** namespace the MAX/MIN/CLAMP helper macros ([#431](https://github.com/AmbiqAI/ns-cmsis-nn/issues/431)) ([18a89ff](https://github.com/AmbiqAI/ns-cmsis-nn/commit/18a89fffcaa127c83afd56e7dac1aa7ffacc3e03))
* **basicmath:** make the arm_sqrt_s16 MVE tail dlstp-safe ([#416](https://github.com/AmbiqAI/ns-cmsis-nn/issues/416)) ([b09fa9c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b09fa9ca69f44d233d0afe9c0d50fd4fc2ee3ff6))
* **build:** one name for the float switches on every entry path and a query for consumers ([#454](https://github.com/AmbiqAI/ns-cmsis-nn/issues/454)) ([5d1dcd2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5d1dcd294c787db5d3b92500ae7c558c9d4db049)), closes [#420](https://github.com/AmbiqAI/ns-cmsis-nn/issues/420)
* **build:** set CMP0123 for armclang and assert the archive symbol index ([#439](https://github.com/AmbiqAI/ns-cmsis-nn/issues/439)) ([2c7ab62](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2c7ab62d4be8f972f07c4a5ea994c76cb4ec1a71)), closes [#292](https://github.com/AmbiqAI/ns-cmsis-nn/issues/292) [#291](https://github.com/AmbiqAI/ns-cmsis-nn/issues/291)
* **f16:** accumulate the scalar conv/matmul f16 legs in float32 ([#462](https://github.com/AmbiqAI/ns-cmsis-nn/issues/462)) ([393c4de](https://github.com/AmbiqAI/ns-cmsis-nn/commit/393c4de2dc1ffdffc091d7ed597d800fd02acccb))
* **f16:** keep float16 correct on the GCC releases whose assembler mis-encodes the MVE conversions ([#434](https://github.com/AmbiqAI/ns-cmsis-nn/issues/434)) ([85dbe33](https://github.com/AmbiqAI/ns-cmsis-nn/commit/85dbe33d607baf3279fb477977951275f1d125f9)), closes [#427](https://github.com/AmbiqAI/ns-cmsis-nn/issues/427)
* **kernels:** validate transpose dims and the identity permutation, initialize s4 bias_dims, bound the left shift ([#455](https://github.com/AmbiqAI/ns-cmsis-nn/issues/455)) ([11644c6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/11644c6bdd285c4ba27bfdec597aca4dd12fb15a)), closes [#443](https://github.com/AmbiqAI/ns-cmsis-nn/issues/443) [#442](https://github.com/AmbiqAI/ns-cmsis-nn/issues/442) [#357](https://github.com/AmbiqAI/ns-cmsis-nn/issues/357)
* **pack:** source gen-pack from GEN_PACK_LIB_PATH and fail loud when it is missing ([#404](https://github.com/AmbiqAI/ns-cmsis-nn/issues/404)) ([249305f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/249305f13da5d8d2f4419d93ff727a55562bb905)), closes [#401](https://github.com/AmbiqAI/ns-cmsis-nn/issues/401)


### Performance

* **activation:** hard_swish s8 via a per-call table, and fix the MVE compat rounding ([#461](https://github.com/AmbiqAI/ns-cmsis-nn/issues/461)) ([ca6572e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ca6572ef5b96bf16aaffee41a19328847f493392)), closes [#289](https://github.com/AmbiqAI/ns-cmsis-nn/issues/289)
* **depthwise:** direct channel-vectorized float depthwise kernel for ch_mult == 1 ([#471](https://github.com/AmbiqAI/ns-cmsis-nn/issues/471)) ([b1143c3](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b1143c3c9220ee700170b92324d4354dfef63fd2)), closes [#448](https://github.com/AmbiqAI/ns-cmsis-nn/issues/448)
* **float:** direct small-input-channel conv kernel and contiguous-K matmul ([#445](https://github.com/AmbiqAI/ns-cmsis-nn/issues/445)) ([b541b6a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b541b6ac5bf565d4cc029b9e921b8b71ae6edd3c))
* **gru:** hoist the pre-reset product and block the float GRU step by vector width ([#456](https://github.com/AmbiqAI/ns-cmsis-nn/issues/456)) ([11c6d22](https://github.com/AmbiqAI/ns-cmsis-nn/commit/11c6d22eae285067699c2fa2f052f2be0bf98ba6))

## [7.31.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.30.0...v7.31.0) (2026-09-01)

### Notes for integrators

* **New public API (the reason this is a minor release).** Seven LSTM/GRU temp scratch sizers — `arm_lstm_unidirectional_{s8,s16,f32,f16}_temp{1,2}_get_buffer_size` and `arm_gru_unidirectional_{f32,f16}_temp1_get_buffer_size` ([#381](https://github.com/AmbiqAI/ns-cmsis-nn/issues/381)) — and `arm_convolve_even_s4_get_buffer_size` ([#379](https://github.com/AmbiqAI/ns-cmsis-nn/issues/379)). Arena code should call these instead of transcribing buffer formulas; the f32/f16 LSTM queries return 0 (those buffers are unused) and range-check nothing.
* **Float NaN semantics.** The float elementwise add/sub/mul kernels and the RELU/RELU6/LEAKY_RELU activations now propagate NaN (TensorFlow Lite semantics) on every gated toolchain and optimization level, including the cortex-m55 MVE legs, where a NaN previously resolved to 0.0 or a clamp bound ([#380](https://github.com/AmbiqAI/ns-cmsis-nn/issues/380), [#388](https://github.com/AmbiqAI/ns-cmsis-nn/issues/388)). Only NaN-ness is guaranteed, not the payload. Finite results are unchanged, with one exception: f32 LEAKY_RELU at exactly size 4 on MVE builds now takes the vector leg, so negative inputs below about 1e-36 in magnitude follow its denormal flushing, consistent with sizes 5 and above.
* **Undefined-behavior removal, no numeric change.** Every offset/value-packing and scale-shift site, including the shared `PACK_S8x4_32x1` / `PACK_Q15x2_32x1` macros, now uses the defined unsigned-shift idiom ([#365](https://github.com/AmbiqAI/ns-cmsis-nn/issues/365), [#387](https://github.com/AmbiqAI/ns-cmsis-nn/issues/387)); outputs are bit-identical.
* **Sizer contracts.** Every `get_buffer_size` query documents which routes return -1 (negative dimensions or int32 overflow) and that a 0 return does not mean the shape was validated; callers must test for -1 before use.


### Bug Fixes

* **activation:** propagate NaN through the f16 MVE and f32 activation legs ([#388](https://github.com/AmbiqAI/ns-cmsis-nn/issues/388)) ([9af2827](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9af28276101b24acd82f0b64f228127fe9f28bde)), closes [#382](https://github.com/AmbiqAI/ns-cmsis-nn/issues/382)
* **basicmath:** propagate NaN through the float elementwise clamps at every optimization level ([#380](https://github.com/AmbiqAI/ns-cmsis-nn/issues/380)) ([3ea1238](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3ea12385cd3c78e63e04465491dee304342d8905))
* **conv:** gate the 1x1-fast dsp leg and fold the 1xN routing arithmetic to 64 bits ([#371](https://github.com/AmbiqAI/ns-cmsis-nn/issues/371)) ([79fd939](https://github.com/AmbiqAI/ns-cmsis-nn/commit/79fd939d1be0d83059d53faadb1970f01b93e067))
* **docs:** verify and retry the Doxygen download before extracting ([#352](https://github.com/AmbiqAI/ns-cmsis-nn/issues/352)) ([b7b7498](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b7b74984a856ee6ebc1ead1013ce667fc26f3a3b))
* **dsp:** convert the shared pack macros to the defined unsigned-shift idiom ([#387](https://github.com/AmbiqAI/ns-cmsis-nn/issues/387)) ([609db42](https://github.com/AmbiqAI/ns-cmsis-nn/commit/609db425d5c55116569cc9f0c78dc2b45a74ddd3))
* **dsp:** stop shifting negative values in offset packing and scale expressions ([#365](https://github.com/AmbiqAI/ns-cmsis-nn/issues/365)) ([6c1d3c6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6c1d3c6cc15cb8fc5fb65742923029c006da22da))
* **lstm:** public temp-buffer sizers for the LSTM/GRU scratch class ([#381](https://github.com/AmbiqAI/ns-cmsis-nn/issues/381)) ([b0574c7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b0574c79b9511f56441917ec414112baba3d73e2))
* **sizers:** apply the generic gates to the *_get_buffer_size_dsp variants ([#364](https://github.com/AmbiqAI/ns-cmsis-nn/issues/364)) ([5260f6f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5260f6ff983b49e449ed5185d965e3c5f5547ab2))
* **sizers:** pin arm_convolve_even_s4's buffer contract with a forwarding sizer ([#379](https://github.com/AmbiqAI/ns-cmsis-nn/issues/379)) ([8a56f0f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8a56f0fba4448a7fc91405b28a74de333a6f1e69))


### Chores

* **release:** retype the pending release as 7.31.0 ([#389](https://github.com/AmbiqAI/ns-cmsis-nn/issues/389)) ([036106a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/036106ae44bcb99eb3916efbfebbf1846cf1e370))

## [7.30.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.29.2...v7.30.0) (2026-08-30)


### ⚠ Removed APIs and behaviour changes

This release removes exported symbols and changes what several public entry
points return for out-of-range arguments. The version is a minor bump by
explicit decision — the removed float16 entries predate the `_f16` API and have
no known callers — so a dependency resolver will not flag it. If you hit an
undefined reference or a newly rejected shape after upgrading, this is why.

* **Removed**, in [#329](https://github.com/AmbiqAI/ns-cmsis-nn/issues/329):
  `arm_fully_connected_fp16` and `arm_nn_vec_mat_mult_t_fp16`. Use
  `arm_fully_connected_f16` and `arm_nn_vec_mat_mult_t_f16`.
* **No longer built for integer-only consumers**, same PR:
  `arm_elementwise_add_fp16` is now gated on `ARM_NN_ENABLE_F16`. Pack and
  `module.mk` builds previously received it unconditionally, because the pdsc
  ships a single file list and `module.mk` globs `Source/BasicMathFunctions/*.c`.
* **Renamed**, in [#313](https://github.com/AmbiqAI/ns-cmsis-nn/issues/313): the
  four float LUT data symbols no longer carry the table size in their names.
* **Argument validation**, in [#342](https://github.com/AmbiqAI/ns-cmsis-nn/issues/342):
  `arm_add_s8/s16`, `arm_sub_s8/s16`, `arm_mul_s8/s16`,
  `arm_squared_difference_s8/s16` and `arm_prelu_s8/s16` now return
  `ARM_CMSIS_NN_ARG_ERROR` without writing output for non-broadcastable shapes, an
  output shape that is not the broadcast shape, a non-positive dimension, or a NULL
  pointer. Previously the first two returned success with a partial result, the
  third returned success with the buffer untouched, and NULL dereferenced.
  Integrators that discard the return status will see an unwritten output tensor
  rather than an error.
* **Documented contract retracted**, in [#335](https://github.com/AmbiqAI/ns-cmsis-nn/issues/335):
  the float elementwise add, subtract and multiply headers previously stated that a
  NaN propagates through the fused clamp with TensorFlow Lite semantics. That was
  not true of the shipped build and is now documented as unspecified — a NaN may
  come back as a NaN or as either clamp bound, depending on the toolchain. No code
  changed; the promise did. Callers needing TFLite NaN semantics must screen their
  inputs. See [#333](https://github.com/AmbiqAI/ns-cmsis-nn/issues/333).
* **Buffer-size queries**, in [#348](https://github.com/AmbiqAI/ns-cmsis-nn/issues/348):
  on a Helium build, `arm_depthwise_conv_wrapper_s4_get_buffer_size` — a top-level
  dispatcher, not a leg variant — now returns `-1` for a negative `input_dims->c`
  where it previously returned a positive size. The `*_get_buffer_size_mve`
  variants for avgpool s8/s16 and depthwise s8 now report `-1` on the same shapes
  their generic siblings already rejected. Only shapes carrying an out-of-range
  dimension are affected.


### Features

* **activation:** add arm_prelu_f16/f32 kernels with alpha broadcast ([#241](https://github.com/AmbiqAI/ns-cmsis-nn/issues/241)) ([6749953](https://github.com/AmbiqAI/ns-cmsis-nn/commit/67499530ee88a11b8b947061374ae7e5525b19ef))
* **basicmath:** add arm_elementwise_sub_f32 and arm_abs_f16/f32 kernels ([#240](https://github.com/AmbiqAI/ns-cmsis-nn/issues/240)) ([04cfa38](https://github.com/AmbiqAI/ns-cmsis-nn/commit/04cfa381a3e91da461f969085dd12e28c2b19ddf))
* **basicmath:** add arm_reduce_sum_f16/f32 kernels ([#244](https://github.com/AmbiqAI/ns-cmsis-nn/issues/244)) ([1e75c94](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1e75c944f307ba61f36febc4104337c803b48400))
* **lstm:** add arm_gru_unidirectional_f32 kernel ([#249](https://github.com/AmbiqAI/ns-cmsis-nn/issues/249)) ([913cd63](https://github.com/AmbiqAI/ns-cmsis-nn/commit/913cd637701c6fa928c70549e3bf37a943914d9d))
* **stridedslice:** collapse dtype variants into shared core, add f32 kernel ([#239](https://github.com/AmbiqAI/ns-cmsis-nn/issues/239)) ([acff421](https://github.com/AmbiqAI/ns-cmsis-nn/commit/acff421d3dc959a56ea9d2f003f34078ba49b65c))
* **svdf:** publish the eight ctx scratch sizers and reject a narrowing rank ([#309](https://github.com/AmbiqAI/ns-cmsis-nn/issues/309)) ([d39dd33](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d39dd332ea7e5f7e4065bbfbecf3a82c719bf0d6))


### Bug Fixes

* **activation:** cast the vaddq literal to its lane type to avoid the MVE _Generic undef trap ([#306](https://github.com/AmbiqAI/ns-cmsis-nn/issues/306)) ([6231b0f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6231b0f05078d21388af44f3b91ed377e142980e)), closes [#305](https://github.com/AmbiqAI/ns-cmsis-nn/issues/305)
* **activation:** extend f32 tanh LUT window to |x|&lt;6 and define NaN behavior ([#303](https://github.com/AmbiqAI/ns-cmsis-nn/issues/303)) ([9af0179](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9af0179479d07f65f8b4f24defcb223782f915ba)), closes [#250](https://github.com/AmbiqAI/ns-cmsis-nn/issues/250)
* **activation:** keep NaN out of the f32 tanh table index on soft-float targets ([#327](https://github.com/AmbiqAI/ns-cmsis-nn/issues/327)) ([d510487](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d510487f8cf0feacf2902b02a24c045b8be63ed2)), closes [#314](https://github.com/AmbiqAI/ns-cmsis-nn/issues/314)
* Add GCC 15/Zephyr compatibility shim for vldrwq_s32() MVE intrinsic ([2d43de7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2d43de78a67a5e4b7d4c7e890ece733052792752))
* **conv,fc,svdf:** guard the remaining get_buffer_size queries against overflow ([#304](https://github.com/AmbiqAI/ns-cmsis-nn/issues/304)) ([9faf6a4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9faf6a40)), closes [#293](https://github.com/AmbiqAI/ns-cmsis-nn/issues/293)
* **basicmath,comparison:** replace the shared NHWC broadcast walk that dropped rows ([#321](https://github.com/AmbiqAI/ns-cmsis-nn/issues/321)) ([60c66e6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/60c66e64724f90153eae5209c70044bba40dec0f))
* **basicmath:** gate float sources on their ARM_NN_ENABLE_F32/F16 macro ([#264](https://github.com/AmbiqAI/ns-cmsis-nn/issues/264)) ([77d66da](https://github.com/AmbiqAI/ns-cmsis-nn/commit/77d66da33568dbafd809f7c62337ca91e77930f7)), closes [#268](https://github.com/AmbiqAI/ns-cmsis-nn/issues/268)
* **basicmath:** move the elementwise and prelu kernels onto the shared broadcast walk ([#342](https://github.com/AmbiqAI/ns-cmsis-nn/issues/342)) ([08502d6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/08502d650cb6f8b3681ca6d61a2a00d58862f9ac))
* **basicmath:** pin arm_rsub_scalar_s8 and stop shifting negative values left ([#355](https://github.com/AmbiqAI/ns-cmsis-nn/issues/355)) ([03c035d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/03c035d204c4487469b640435f7dadf1535847a8))
* **basicmath:** sign-extend the packed halfwords in the s8 add/sub DSP path ([#345](https://github.com/AmbiqAI/ns-cmsis-nn/issues/345)) ([59fd881](https://github.com/AmbiqAI/ns-cmsis-nn/commit/59fd8813027decdfc171edde17d9692a1b1f1e56)), closes [#343](https://github.com/AmbiqAI/ns-cmsis-nn/issues/343)
* **ci:** repair float csolution pack pin and harden the check that guards it ([#242](https://github.com/AmbiqAI/ns-cmsis-nn/issues/242)) ([511b184](https://github.com/AmbiqAI/ns-cmsis-nn/commit/511b184c9c7c0442d47f05f0d2ff709c3e889673))
* **ci:** replace retired vcpkg artifact tooling ([#237](https://github.com/AmbiqAI/ns-cmsis-nn/issues/237)) ([e272422](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e2724229c0257c0f23afc729a99cb01f58dbf88d))
* **cmake:** wire three pdsc-only sources into the SSoT and guard against manifest drift ([#298](https://github.com/AmbiqAI/ns-cmsis-nn/issues/298)) ([f4069c0](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f4069c0d5896694d6ca07364717362471125a6e6)), closes [#268](https://github.com/AmbiqAI/ns-cmsis-nn/issues/268)
* **nnsupportfunctions:** stop relying on signed left-shift overflow in `arm_nn_exp_on_negative_values` and `arm_nn_mult_by_power_of_two` ([#330](https://github.com/AmbiqAI/ns-cmsis-nn/issues/330)) ([6b5b03b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6b5b03bb)). Both are `__STATIC_FORCEINLINE` in a public header, so the change reaches downstream callers on rebuild; verified value-identical over the whole domain the in-tree call sites reach.
* **conv:** backport upstream row-misalignment fix for arm_transpose_conv_s8 ([#260](https://github.com/AmbiqAI/ns-cmsis-nn/issues/260)) ([1a90b8f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1a90b8f97a1089773b41379a8a88f0755a25ac1e))
* **conv:** diagnose NULL weight-sum buffers and publish the 1x1_out scratch sizer ([#302](https://github.com/AmbiqAI/ns-cmsis-nn/issues/302)) ([b0dff51](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b0dff5194f5ef8576d4c329390463afdf2dd9531))
* **conv:** harden arm_transpose_conv_s8 row scheduling, buffer sizing, dilation ([#262](https://github.com/AmbiqAI/ns-cmsis-nn/issues/262)) ([4b05f23](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4b05f23033bd6e58ae34b4105b7d2f150ac2977c))
* **conv:** harden the s4 buffer-size queries against overflow ([#323](https://github.com/AmbiqAI/ns-cmsis-nn/issues/323)) ([b6a52e5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b6a52e545eda40fbb392ff205ab0a6bb04d9c7c0)), closes [#317](https://github.com/AmbiqAI/ns-cmsis-nn/issues/317)
* **conv:** honour packed filters on every float path and clip 1xN pad rows ([#325](https://github.com/AmbiqAI/ns-cmsis-nn/issues/325)) ([4afbd18](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4afbd180ed05bf38866450ad6e6ec872b6ee9b30))
* **conv:** transpose-conv float output shifted by SAME-padding offset ([#253](https://github.com/AmbiqAI/ns-cmsis-nn/issues/253)) ([4fc67f9](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4fc67f9ee7e2bf70afcffe1c74ba11c7d0167668))
* **dwconv:** diagnose NULL weight-sum buffer instead of computing garbage ([#297](https://github.com/AmbiqAI/ns-cmsis-nn/issues/297)) ([4c274ce](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4c274cea2e485fd3caf96014a11359852369ab0e))
* **f16:** eliminate scalar _Float16 selects in prelu and minmax ([#246](https://github.com/AmbiqAI/ns-cmsis-nn/issues/246)) ([#248](https://github.com/AmbiqAI/ns-cmsis-nn/issues/248)) ([323e2cc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/323e2cc02d176ad5766f795967c2940f9a0b2303))
* **fc,svdf:** correct ctx buffer sizing docs and add arm_batch_matmul_s8 sizer ([7f71faa](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7f71faaa09a6ab71dee6ba4847e07d750fa9759a))
* **fc,svdf:** guard s8 buffer-size queries against out-of-range dims ([#296](https://github.com/AmbiqAI/ns-cmsis-nn/issues/296)) ([7d81634](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7d81634a56453f20543dcc4d6dac778058704bd0))
* **fc:** advance packed batch-matmul RHS by its padded footprint ([#322](https://github.com/AmbiqAI/ns-cmsis-nn/issues/322)) ([848014a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/848014a90f0b9be790b97564f2db27b7652c3672))
* **lstm:** reject non-positive float LSTM dimensions before touching state ([#328](https://github.com/AmbiqAI/ns-cmsis-nn/issues/328)) ([2ffe23f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2ffe23f0182762beecdf79c904f642a4480a9a49)), closes [#315](https://github.com/AmbiqAI/ns-cmsis-nn/issues/315)
* **lstm:** tail-predicate the float LSTM step so one tensor takes one tanh ([#324](https://github.com/AmbiqAI/ns-cmsis-nn/issues/324)) ([1a07420](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1a0742071a55ea302c79d603b0dc50486462e2de)), closes [#315](https://github.com/AmbiqAI/ns-cmsis-nn/issues/315)
* **quantize:** clamp before converting and round ties away from zero on MVE ([#326](https://github.com/AmbiqAI/ns-cmsis-nn/issues/326)) ([a1fa1a6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a1fa1a66a0baf5141a278a5f08d3fe4f2a9f5cd9))
* **reduce_sum:** make arm_nn_vec_reduce_add_f32 available in F16-only builds ([#245](https://github.com/AmbiqAI/ns-cmsis-nn/issues/245)) ([7d46624](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7d46624a00e6575ffca9d7bf2699b9ede761e45b))
* **release:** bound tag recovery to customer assets ([#234](https://github.com/AmbiqAI/ns-cmsis-nn/issues/234)) ([feacb68](https://github.com/AmbiqAI/ns-cmsis-nn/commit/feacb68b187e4b3497f31d08f567be9be937808a))
* **release:** fix three runtime defects found in live recovery run 31333176320 ([#230](https://github.com/AmbiqAI/ns-cmsis-nn/issues/230)) ([d300332](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d300332b449b606dd0d5c0bfbc9e9feb20692fc3))
* **release:** isolate current tooling from historical source in recovery checkouts ([#231](https://github.com/AmbiqAI/ns-cmsis-nn/issues/231)) ([6768ba2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6768ba289408f7f695528039a24ebc4d08925001))
* **release:** recover pack/bundle asset publication ([#228](https://github.com/AmbiqAI/ns-cmsis-nn/issues/228)) ([#229](https://github.com/AmbiqAI/ns-cmsis-nn/issues/229)) ([efebc24](https://github.com/AmbiqAI/ns-cmsis-nn/commit/efebc2477653a36284501cb0dada730625ba2b5a))
* **sizers:** carry the dispatcher's dimension gate into the Helium leg variants ([#348](https://github.com/AmbiqAI/ns-cmsis-nn/issues/348)) ([530833f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/530833f76360f9a20ac5a9193e9ee51193b81e0a))
* **zephyr:** make NS_CMSIS_NN_ALL actually enable the float kernels ([#280](https://github.com/AmbiqAI/ns-cmsis-nn/issues/280)) ([07e55b1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/07e55b1c8e8772a1802082c2beeaebfff655e2bc)), closes [#273](https://github.com/AmbiqAI/ns-cmsis-nn/issues/273)


### Refactoring

* **basicmath:** rename arm_abs_f16/f32 to arm_nn_abs_f16/f32 ([#281](https://github.com/AmbiqAI/ns-cmsis-nn/issues/281)) ([1b499d9](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1b499d98c8b3a5ca5e304da5b090735e52c2bbd7))
* **fc:** remove the legacy fp16 fully-connected pair and gate the legacy add ([#329](https://github.com/AmbiqAI/ns-cmsis-nn/issues/329)) ([3040ec8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3040ec84856c24c5bb74a100039602e346e1b0e2))
* **nntables:** drop the table size from the float LUT symbol names ([#313](https://github.com/AmbiqAI/ns-cmsis-nn/issues/313)) ([20ceb7a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/20ceb7af8b41ca91134ee6064fa92c96b1d183ac))

## [7.29.2](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.29.1...v7.29.2) (2026-08-09)


### Bug Fixes

* recover MVE depthwise full-width latency ([#226](https://github.com/AmbiqAI/ns-cmsis-nn/issues/226)) ([f7eb37e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f7eb37e8a86e71d6199ac1e22b40ef35630abc09))

## [7.29.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.29.0...v7.29.1) (2026-07-29)


### Bug Fixes

* Correct broadcast bug for sub, prelu, mul, squared diff ([055e0a5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/055e0a5b2c3759a17b509df9f37727ebcdd68e04))
* Correct missing pointer increment in row-scalar/channel broadcast for mul, squared_difference, prelu ([780d3e2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/780d3e223b79366561ff45a1cda7409e3fb60672))

## [7.29.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.28.0...v7.29.0) (2026-07-28)


### Features

* add float16 unidirectional GRU kernel ([ec23611](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ec23611298e81fe87d4ac8354c685b305dd83893))
* add fp16 split, strided_slice, and elementwise_sub kernels ([cbee573](https://github.com/AmbiqAI/ns-cmsis-nn/commit/cbee573768c6dc53ac62c15520aaa5fe53629b45))
* add streaming hidden-state carry to arm_gru_unidirectional_f16 ([f518244](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f5182442df8457222c4f0b3e4587213138eefa42))
* float16 split, strided_slice, and elementwise_sub kernels ([d7276d1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d7276d124fe48bc857b101f4ce4b0cbe06e74e07))
* float16 unidirectional GRU kernel (rolled GRU support) ([4d82494](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4d82494dd59ecd847a457c81d8f292b42e02cd5c))
* stateful (streaming) support for float LSTM (f16/f32) ([63fe798](https://github.com/AmbiqAI/ns-cmsis-nn/commit/63fe7981f8cc048fe7713cf923dde253c5b347c2))
* stateful (streaming) support for float LSTM (f16/f32) ([63fe798](https://github.com/AmbiqAI/ns-cmsis-nn/commit/63fe7981f8cc048fe7713cf923dde253c5b347c2))
* stateful (streaming) support for float LSTM (f16/f32) ([2f2d666](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2f2d666ff905249fed6dad9999111bf561bbddb6))


### Bug Fixes

* Add an explicit guard that input2 is not height-broadcast (e.g. in2_h &gt;= in1_h) along with hd2 == 0. ([a03e9e8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a03e9e830be4c0ec11b6b0eebf13b296ca04a9f8))
* address latest PR review comments on f16 split/strided_slice ([f535a95](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f535a957b9d97158c7f429f1571981990252bad9))
* correct copyright year to 2026 in s16 PReLU source files ([2bcbf1c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2bcbf1cac80f659faceb27f05e7e47b4b5a6802d))
* correct stale cmsis_nn_gru_gate_f16 doc comment ([2218933](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2218933c52ebde3c31aec4473cb77194ccfe0f05))
* gate arm_strided_slice_f16 behind ARM_NN_ENABLE_F16 ([5eb2993](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5eb2993673fdeee4bc8980946530f5820318c80e))
* Gate the local increment on input1 not being height-broadcast (e.g. in1_h &gt;= in2_h) in addition to hd1 == 0. ([5e9513a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5e9513a195e53ebd0aa8a54d6ba9f50516fea24b))
* Gate this increment on input1 not being height-broadcast (e.g. in1_h &gt;= in2_h) as well as hd1 == 0. ([3ad0350](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3ad035071c6d0696f6f1b06cae2d5cb7c7fe17fe))
* Gate this increment on input2 not being height-broadcast (e.g. `in2_h >= in1_h`) as well as hd2 == 0. ([fc99e04](https://github.com/AmbiqAI/ns-cmsis-nn/commit/fc99e046fb32ebd9fd1e40ad5c8297e39be8937e))
* quantized mixed-broadcast ADD regressions in the vendored NS-CMSIS-NN arm_add_s8 and arm_add_s16 implementations used by the HELIA kernel path. ([85e0db2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/85e0db2001cd00c34233eff26e5cc3b006c11c5f))
* quantized mixed-broadcast ADD regressions in the vendored NS-CMSIS-NN arm_add_s8 and arm_add_s16 implementations used by the HELIA kernel path. ([d7bb316](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d7bb316bb4d6175c234d67b3dc7a413a92f769fc))
* register GRU sources in build manifests; address review ([4119264](https://github.com/AmbiqAI/ns-cmsis-nn/commit/41192643ae1d816549d8990fd6bc77d686ec4880))
* restore stateless batch-major fast path; drop stray unrolled test files ([789ce3d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/789ce3ddfbcfb3707e20b4b19406911ebcee1fff))

## [7.28.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.27.0...v7.28.0) (2026-07-16)


### Features

* add dependency for experimental FP16 kernels on ARMv8.1-M MVEF ([8ad53c4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8ad53c42f3e6bebafa585b174e52e9e759722141))
* add support for experimental FP32 and FP16 kernels in Zephyr and NSX modules ([8980fb3](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8980fb35cabb8ae5ea02ea97c9dd34b65b61874d))
* **ci:** add installation of required CMSIS packs in CI workflow ([b241244](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b241244bac343c703e26fb09a278cba87f2cc2b7))
* **ci:** add verification step for float CMSIS component wiring and update unit test configurations ([43e7ede](https://github.com/AmbiqAI/ns-cmsis-nn/commit/43e7ede85c023ab4bf1f5dcb66d3799678c45781))
* **ci:** export scalar environment entries for Arm vcpkg artifacts to resolve compiler registration ([2d7d9ba](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2d7d9ba6d5040e06cd8dcf2cfbdea35a4c162fc3))
* Merge upstream CMSIS-NN with float16/float32 implementation and testing ([9d48aa0](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9d48aa00cf2140b3ee79d9032ce0e1d51f878928))
* **tests:** add 1D max pooling test cases and update uv.lock configuration ([de16c6f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/de16c6ff7419d4d2e15c0e6ce31b1625c94169e3))
* **tests:** enhance coverage reporting for cortex-m4 and cortex-m55 float fallback tests ([c25796e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c25796e5ef5035e2001c09360b873a2e7ffa72df))


### Bug Fixes

* address critical/high severity bugs flagged in PR [#199](https://github.com/AmbiqAI/ns-cmsis-nn/issues/199) review ([6e002c1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6e002c14bb3f564a404f7d6b21da6e12f2e0797d))
* **ci:** add armclang license env and fix symlink probe in fetch_tool… ([f585a2c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f585a2c3ecf7e61d9061983175bdf79e6c57ba2f))
* **ci:** add armclang license env and fix symlink probe in fetch_toolchain ([5080478](https://github.com/AmbiqAI/ns-cmsis-nn/commit/50804784adc889eb11f4ddc9f9a6b78dc651e4d3))
* **ci:** update operator-matrix-tests to use cortex-fvp-test-matrix workflow ([28871e9](https://github.com/AmbiqAI/ns-cmsis-nn/commit/28871e9ee3d9cd635def56798e13239b546c1974))
* correct expected counts for basic math functions in SSoT contract test ([91ce5f4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/91ce5f4df6a271c2a45c6d4b0b7c88ecd28b061b))
* guard Arm intrinsics for C++ consumers ([#194](https://github.com/AmbiqAI/ns-cmsis-nn/issues/194)) ([2779793](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2779793e26b75b7f8f6d93143449e81c9c55c6ae))
* make MVE convolution tails memory safe ([#206](https://github.com/AmbiqAI/ns-cmsis-nn/issues/206)) ([13a7397](https://github.com/AmbiqAI/ns-cmsis-nn/commit/13a73977b829e00b961f2a1380261e8127293b3e))
* **tests:** fix float precision for cortex-m4 and cortex-m55 in helia-core-tester ([85d3dee](https://github.com/AmbiqAI/ns-cmsis-nn/commit/85d3dee78eb4e7a4f298dc773487bc58af74623e))
* update subproject commit reference in helia-core-tester ([7796416](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7796416498359bd70d5305193581d8dd007e0727))


### Refactoring

* **ci:** enhance vcpkg initialization in CI workflow to ensure proper environment setup ([b7ae5c8](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b7ae5c8a3debe8ae0eba4fea92d43205bc97409f))
* **ci:** remove legacy tests and update helia-core-tester commands for suite execution ([4eaf50e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4eaf50ed4d3c5d77df2b319f0fde62c868433fec))
* **ci:** update project components to use Machine Learning:NN Lib:heliaCORE ([ab77280](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ab77280a0dec695499200978d1704909cc050393))
* **docs:** enhance Sphinx API generation and normalize softmax helper directives ([2e21e0a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2e21e0a6aad8aa8c7101b1ce98a05cc663015607))
* **softmax:** update softmax helper function signatures to use pointer parameters ([99bb416](https://github.com/AmbiqAI/ns-cmsis-nn/commit/99bb4160ad8783e31f31d75f3ec1f3b81a5e825d))
* **tests:** update project components to use Ambiq::Machine Learning:NN Lib:heliaCORE and enhance test configurations ([1b28667](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1b28667ced20faa532afefeeb084c79b7e8240dd))

## [7.27.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.26.0...v7.27.0) (2026-06-22)


### Features

* add arm_where_s16 kernel + unit test ([634aa2d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/634aa2d458698beee7f163a0383223131ca782ed))
* add tensor shaping kernels (tile, broadcast_to, scatter_nd, mirror_pad, select_v2, where, reverse_sequence, dynamic_update_slice) ([8335274](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8335274b2ed1a9b9476b24b4cd34b4f2e2704b8b))
* add tensor shaping kernels (tile, broadcast_to, scatter_nd, mirror_pad, select_v2, where, reverse_sequence, dynamic_update_slice) ([8335274](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8335274b2ed1a9b9476b24b4cd34b4f2e2704b8b))
* add tensor shaping kernels (tile, broadcast_to, scatter_nd, mirror_pad, select_v2, where, reverse_sequence, dynamic_update_slice) ([dd04ea4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/dd04ea4ced273861dc8674b50c60e7c2c4a0a115))
* Update docs with MVE vs DSP vs Scalar C kernel-benchmarks.md ([8246c60](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8246c607b37e8f44f1bd553e6b899b42f7dd95b0))
* Update docs with MVE vs DSP vs Scalar C kernel-benchmarks.md ([f33a188](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f33a188c851938ff8c557e6947e0acf45f647e4e))


### Bug Fixes

* add new operator groups to CMake build options ([3a3c1d7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3a3c1d703ba2ef05069b2cf22b5d344196a22c5d))
* avoid single-rounding requantize overflow ([#197](https://github.com/AmbiqAI/ns-cmsis-nn/issues/197)) ([d6735fd](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d6735fd06049574e1cec2821a3cff8ff33738636))
* **broadcast_to:** decouple stride computation from broadcast mask ([0b14668](https://github.com/AmbiqAI/ns-cmsis-nn/commit/0b1466805044ce62ef9bab803aea4a012c9ab856))
* Correct formatting in arm_tile_s8.c ([6266e9e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6266e9e9005ac99660c363366f2bdaee65a574e1))
* Correct kernel-benchmarks.md cycle counts ([9e75bea](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9e75beafe109bbfd5d0f4505aab6ca6b022bc359))
* pass CI contracts (formatting, PDSC, SSoT, Zephyr/NSX wiring) ([1cd2050](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1cd20502d6cfa7fe17b1ae78300fe567654c6631))
* Update benchmark with LP mode results ([8c1eebc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8c1eebc23a370e781390b06a8fc7c80aedce7bea))
* Update conv benchmark paragraph and add extra prj.conf setting to Zephyr doc ([c2fa2c5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c2fa2c5a0a6a47af88a544c883507d50c28c7e4a))
* **zephyr:** align Kconfig with renamed-knob contract ([e2b1a61](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e2b1a61c78e4039fde039c77fab816c1060f5038))


### Refactoring

* **nsx:** make ns-cmsis-nn SoC compatibility wildcard ([#200](https://github.com/AmbiqAI/ns-cmsis-nn/issues/200)) ([3dc5bf2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3dc5bf2fba329674c3c4e9d2b527169be6e6a5d2))
* use arm_memcpy_s8/s16 instead of raw memcpy ([ea005a6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/ea005a631b7b908f90721602636cfaccd8aaa5a7))

## [7.26.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.25.0...v7.26.0) (2026-05-19)


### Features

* **ci:** publish multi-toolchain staticlibs ([0c33b87](https://github.com/AmbiqAI/ns-cmsis-nn/commit/0c33b879c57388a2102b38ccc1b35768b1bde910))


### Bug Fixes

* Add missing endif to zephyr/Kconfig ([#192](https://github.com/AmbiqAI/ns-cmsis-nn/issues/192)) ([46b6b39](https://github.com/AmbiqAI/ns-cmsis-nn/commit/46b6b39d4ab5f73da2a220d72c212f6368943237))
* **release:** harden pack changelog and CI image tagging ([#183](https://github.com/AmbiqAI/ns-cmsis-nn/issues/183)) ([fa8e5ea](https://github.com/AmbiqAI/ns-cmsis-nn/commit/fa8e5ea828f45e4095e3bbdd00f60ce4be41bcf9))

## [7.25.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.24.1...v7.25.0) (2026-05-15)


### Features

* **release:** complete static releases — SDK tarball, find_package, Zephyr & CMSIS-Pack prebuilt ([#182](https://github.com/AmbiqAI/ns-cmsis-nn/issues/182)) ([aa304cb](https://github.com/AmbiqAI/ns-cmsis-nn/commit/aa304cbb8540aaa6ac68d3bcef072270d288917c))


### Bug Fixes

* repair devcontainer build failures ([#136](https://github.com/AmbiqAI/ns-cmsis-nn/issues/136)) ([47a075a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/47a075a755f84f062f4cd3e878b477cc2ce6ee5f))
* **toolchain:** propagate NS_CMSIS_NN_TARGET_CPU to try_compile ([#180](https://github.com/AmbiqAI/ns-cmsis-nn/issues/180)) ([c46b443](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c46b4437a93a7ceb23bb881e54cad93c801f67d3))

## [7.24.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.24.0...v7.24.1) (2026-05-08)


### Bug Fixes

* Change vld1q_s32() to vldrwq_s32() in arm_rsqrt_s16.c ([45e120e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/45e120e506a80ec085cb7053e2a83473987e7ba9))
* Change vld1q_s32() to vldrwq_s32() in arm_rsqrt_s16.c ([45e120e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/45e120e506a80ec085cb7053e2a83473987e7ba9))
* Change vld1q_s32() to vldrwq_s32() in arm_rsqrt_s16.c ([95ffa0d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/95ffa0dbcc6b94083850757676a8fed432871096))
* correct pointer increment in per-row scalar ([0c94945](https://github.com/AmbiqAI/ns-cmsis-nn/commit/0c949456e546c73b29bd0e56a433cab68c5dce1d))
* correct pointer increment in per-row scalar broadcast path for arm_squared_difference_s16 and s8 ([055edf9](https://github.com/AmbiqAI/ns-cmsis-nn/commit/055edf945688008103f25a2c66707afeeec61288))
* correct pointer increments in elementwise functions to ensure proper data handling ([70d893d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/70d893d91fa74c3f5606dc7180884ca88b119022))
* Ensure helia-core-tester.yml fetches submodule tag ([996f0f4](https://github.com/AmbiqAI/ns-cmsis-nn/commit/996f0f42457f15dc2c9683769bfbff1ead367772))
* force submodule tag fetch in coverage-merge-summary job ([817b9d2](https://github.com/AmbiqAI/ns-cmsis-nn/commit/817b9d234635dd071fa9361d605d6581ed3302d5))
* update helia tag retrieval to use abbrev=0 and handle missing tags ([853fa42](https://github.com/AmbiqAI/ns-cmsis-nn/commit/853fa42b632ec053f1cc078cffc3aa00b9bede72))
* update subproject commit reference in helia-core-tester ([9951017](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9951017b04816706fe3f01e99802835e4c7559f0))

## [7.24.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.23.0...v7.24.0) (2026-04-24)


### Features

* add NSX module support (source + prebuilt modes) ([#128](https://github.com/AmbiqAI/ns-cmsis-nn/issues/128)) ([9d8badc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9d8badc6825e0ca0788d9043f308cabbede4ef33))
* add pattern to dependabot to group bot PRs ([#127](https://github.com/AmbiqAI/ns-cmsis-nn/issues/127)) ([56722a1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/56722a1df32974af81bf748577f72fbd2c2bc4d4))
* route ATfE/Clang to ACLE intrinsics path ([#131](https://github.com/AmbiqAI/ns-cmsis-nn/issues/131)) ([99d4435](https://github.com/AmbiqAI/ns-cmsis-nn/commit/99d4435c645b8a3e7523ce61405e839fe381e778))

## [7.23.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.22.0...v7.23.0) (2026-04-10)


### Features

* add arm_sqrt_s16 kernel with MVE-optimized path ([af1429c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/af1429c92c2979b1480496f91b85fb0eb955e12a))
* add arm_sqrt_s16 kernel with MVE-optimized path ([af1429c](https://github.com/AmbiqAI/ns-cmsis-nn/commit/af1429c92c2979b1480496f91b85fb0eb955e12a))
* add arm_sqrt_s16 kernel with MVE-optimized path ([3c97bcd](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3c97bcd08658216aecd238568a704b1e9272c806))
* add depthwise fast path to arm_convolve_wrapper_s16 ([45d68a3](https://github.com/AmbiqAI/ns-cmsis-nn/commit/45d68a31872ebe318e99c9817dc848b4b8663697))
* add int16 rsqrt kernels and generated tests ([5b4e8ac](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5b4e8ac4504c02605cb6960dae9aef4b372925eb))


### Bug Fixes

* add arm_convolve_s16_depthwise.c to PDSC ([c78ce6b](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c78ce6bb8b453b86c5a3283c7428656ff75f0594))
* add arm_sqrt_s16.c to PDSC source file listing ([2e87b7e](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2e87b7e9e207cf1a918f9f40ce5012e8e8afb688))
* depthwise scalar path uses arm_nn_requantize for int32 bias, add uint16 offset overflow guard ([932650a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/932650a3840b90ace258ba378e9b5b27339461d5))
* remove unnecessary casts discarding const from LUT pointers ([576da80](https://github.com/AmbiqAI/ns-cmsis-nn/commit/576da80b6ec3ba5a3cf2aa5b89e53389273afe1c))


### Refactoring

* remove duplicate static helper, call arm_convolve_s16_group_ch_mult_1 from wrapper ([73679b3](https://github.com/AmbiqAI/ns-cmsis-nn/commit/73679b39fb3da7b8166b73778e722b1921184327))
* rename arm_convolve_s16_depthwise to arm_convolve_s16_group_ch_mult_1 ([03b2f86](https://github.com/AmbiqAI/ns-cmsis-nn/commit/03b2f868de6df0a2eeb686d10647563ac2139f83))

## [7.22.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.21.0...v7.22.0) (2026-03-24)


### Features

* Add int8 SQRT kernel. ([2aa4bc5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2aa4bc5b5fa48b818dc34fdc7f500246c71de194))
* Add int8 SQRT kernel. ([2aa4bc5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/2aa4bc5b5fa48b818dc34fdc7f500246c71de194))
* Add int8 SQRT kernel. Update requirements.txt to tensorflow 2.21 to support quantizing SQRT. Use modern Keras for compatibility with modern Tensorflow ([5f43a09](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5f43a09cf79f292ce681a2c5670b5752573e6b37))
* Add int8/int16 squared difference ([13199ba](https://github.com/AmbiqAI/ns-cmsis-nn/commit/13199baca247421639269d662a0ac07a72d9f473))
* Add int8/int16 Squared Difference ([fa6ba21](https://github.com/AmbiqAI/ns-cmsis-nn/commit/fa6ba212b72f6797e582cccf8f590cabe34bd9d5))
* Add MVE path to squared difference, add int16 tests ([75e7d06](https://github.com/AmbiqAI/ns-cmsis-nn/commit/75e7d065bb7de8a6d105a96ab69b7595034fe4eb))
* Update ARM.CMSIS-NN.pdsc with squared_differnece ([f69896a](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f69896abaf3105233518958094a07d254f8c0638))
* Vectorize arm_sqrt_s8.c and place LUT into TCM ([6d38e45](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6d38e458087a0aa9fbc12710b43adce9e7382900))


### Bug Fixes

* Default RefactoredTestGen to legacy Keras and fall back to modern Keras only when tf_keras is unavailable ([9344acf](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9344acf216046a24c27d692d8f247dff7b386c49))
* Scope KEras/Tensorflow upgrade requirements to SQRT test generation only by restoring baseline UnitTest deps and reverting non-SQRT generators to tf_keras ([010a198](https://github.com/AmbiqAI/ns-cmsis-nn/commit/010a198fcd3549c27e6df5d565bc61921a5c1db7))

## [7.21.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.20.0...v7.21.0) (2026-02-18)


### Features

* Add s32 variant of concatenation ([7e95d01](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7e95d01a604cba15d8157399f8da54d4892be8e7))
* Add s32 variant of concatenation ([7e95d01](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7e95d01a604cba15d8157399f8da54d4892be8e7))
* Add s32 variant of concatenation ([825d406](https://github.com/AmbiqAI/ns-cmsis-nn/commit/825d4069a717555a1d5724542e05bb7f79d56249))
* Add support for s32 strided slice ([1df6b34](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1df6b3446c4e68cd94960f456020cc58951b6183))
* Add support for s32 strided slice. Add int32 io support to test.py ([4ba775d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4ba775dc9696a221501aa524cac44b6408d32afa))
* Changes arm_strided_slice_s32() to use arm_memcpy_s32() ([5afc9df](https://github.com/AmbiqAI/ns-cmsis-nn/commit/5afc9df96eb62b728be6dd43341a6ea3b13564ec))


### Bug Fixes

* Add shape checks, correct loop counter type to prevent overflow, move copy size out of loop, and add unit tests ([02217c5](https://github.com/AmbiqAI/ns-cmsis-nn/commit/02217c54cd5c4baeb983907db1fd50e8b2f911bb))
* Move validate_s32() to Utils/validate.h and update zephyr/CMakeLists.txt to include s32 variant of strided slice ([049714d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/049714d2e72b42ddde32a966459e1a58214a9a50))
* Remove duplicate output_tensor.h test data ([aa9f026](https://github.com/AmbiqAI/ns-cmsis-nn/commit/aa9f026ae83c15ec3fd42a6d0c5e566e21adf4b5))
* Update ARM&gt;CMSIS-NN.pdsc file with arm_concatenation_s32.c ([46dccd6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/46dccd6624a5a6b4067e183ca74460181afa6316))

## [7.20.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.19.0...v7.20.0) (2026-02-06)


### Features

* Add int8/int16 absolute value ([09e1b8d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/09e1b8de996be41e156677d9a7291b1e35a8ba9e))

## [7.19.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.18.0...v7.19.0) (2026-01-14)


### Features

* Add resize nearest neighbor operator ([c35f844](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c35f844e7e2372a7b2c03dacce5bf52e7d4e9397), [3c49c3f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/3c49c3f41b522c29532c768be58e6e68527ee607))
* Move nearest neighbor coordinate mapping into precomputed x/y arrays stored in ctx-&gt;buf ([feeb063](https://github.com/AmbiqAI/ns-cmsis-nn/commit/feeb06317f37d2c1b71452c322183940f37787bf))
* Move scale and offset computation out of GetNearestNeighbor ([b37d6e1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b37d6e182f67f91141bec44a6f755d091b843e1c))


### Bug Fixes

* Add tflite-micro back to requirements.txt ([16b2195](https://github.com/AmbiqAI/ns-cmsis-nn/commit/16b2195b09264962b033305beb2762d07a98f7d8))
* Correct resize functions to pass in correct size to arm_memcpy invocation. ([8723c80](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8723c804f42b26d372aae6f2401afcf1601a6474))
* Correct whitespace inconsistencies ([d6861ec](https://github.com/AmbiqAI/ns-cmsis-nn/commit/d6861ecffb19b3892a9b9a2600c31aaccf561dec))
* Include ARM_CMSIS_NN_ARG_ERROR as a possible return code ([51d77d1](https://github.com/AmbiqAI/ns-cmsis-nn/commit/51d77d1e03cce80a8cb119b47ef35dbe2292c8c3))
* Update pdsc file ([04c8839](https://github.com/AmbiqAI/ns-cmsis-nn/commit/04c8839ed066dfa573c29074e8c02c5bca130055))
* Update repository URL for Ethos-U core platform in test setup script ([c160efe](https://github.com/AmbiqAI/ns-cmsis-nn/commit/c160efe2ca4d5f6ac58df42f556be6f6163a1f21))
* Update URL for Ethos-U core platform ([7e0fd73](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7e0fd731ef43ef77798f19e8acefac89b2aa9cfe))

## [7.18.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.17.0...v7.18.0) (2025-11-18)


### Features

* Add PReLU operator for s8 ([de8c1dd](https://github.com/AmbiqAI/ns-cmsis-nn/commit/de8c1dd1d67adce6b1c1a0d249a0dc6f11d37e60))
* Add scalar and broadcastable implementation to s8 prelu ([71a6a11](https://github.com/AmbiqAI/ns-cmsis-nn/commit/71a6a115c3c806496e88ce9725e2671f226c7391))


### Bug Fixes

* Correct arm_elementwise_prelu_s8.c Title ([9e38e55](https://github.com/AmbiqAI/ns-cmsis-nn/commit/9e38e55e2c63b33a365326d830ad89b0623f4d18))
* Correct prelu function signature to match leaky relu ([07dd810](https://github.com/AmbiqAI/ns-cmsis-nn/commit/07dd810da4dbaa54e23e41b854e69abebab1ffdc))
* Correct prelu shift type to int32_t ([540f159](https://github.com/AmbiqAI/ns-cmsis-nn/commit/540f159992c49f92ab9389d7152bb1750743f323))
* Remove accidental commit to gitignore ([77f2554](https://github.com/AmbiqAI/ns-cmsis-nn/commit/77f2554d2b4c9701cdd58be2b2b8be42c9d76b2d))

## [7.17.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.16.0...v7.17.0) (2025-11-10)


### Features

* Add GATHER and GATHER_ND operators for s8 and s16. ([#86](https://github.com/AmbiqAI/ns-cmsis-nn/issues/86)) ([f95d70d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/f95d70d235ac4611897857295bcbf36614bd893a))


### Bug Fixes

* Correct arm_convolve_s16 w/ groups &gt; 1 ([#88](https://github.com/AmbiqAI/ns-cmsis-nn/issues/88)) ([#75](https://github.com/AmbiqAI/ns-cmsis-nn/issues/75)) ([1d4356f](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1d4356ff4db7efc558338d10a9cbcf19a945344e))

## [7.16.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.15.0...v7.16.0) (2025-11-04)


### Features

* Add baseline implementations for argmin and argmax. ([#83](https://github.com/AmbiqAI/ns-cmsis-nn/issues/83)) ([e65f8ca](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e65f8caa3f3f6265e1f91b47b1f268f5310c767c))

## [7.15.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.14.0...v7.15.0) (2025-11-04)


### Features

* Add SUB operator for s8 and s16. ([#81](https://github.com/AmbiqAI/ns-cmsis-nn/issues/81)) ([6c0b213](https://github.com/AmbiqAI/ns-cmsis-nn/commit/6c0b213ddee6df7a6c8df6d01ebd233cedc55c5e))

## [7.14.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.13.1...v7.14.0) (2025-11-03)


### Features

* Add comparison functions and unit tests for int8 and int16 tensors ([#79](https://github.com/AmbiqAI/ns-cmsis-nn/issues/79)) ([4f7b2dc](https://github.com/AmbiqAI/ns-cmsis-nn/commit/4f7b2dc8e4c1f03c76a519d04804f16950133932))

## [7.13.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.13.0...v7.13.1) (2025-10-28)


### Bug Fixes

* Correctly adjust quantization multiplier for arm_fully_connected_per_channel_s16  ([#76](https://github.com/AmbiqAI/ns-cmsis-nn/issues/76)) (Closes [#77](https://github.com/AmbiqAI/ns-cmsis-nn/issues/77)) ([1876ec6](https://github.com/AmbiqAI/ns-cmsis-nn/commit/1876ec66bc7cb753ba6b813a507614c4934e43d6))

## [7.13.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.12.0...v7.13.0) (2025-10-08)


### Features

* Update ARM.CMSIS-NN.pdsc ([#72](https://github.com/AmbiqAI/ns-cmsis-nn/issues/72)) ([e61a443](https://github.com/AmbiqAI/ns-cmsis-nn/commit/e61a443820a95e497ea492f1a02263a5b041c346))

## [7.12.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.11.0...v7.12.0) (2025-10-08)


### Features

* Add batch/space/depth transforms. ([#68](https://github.com/AmbiqAI/ns-cmsis-nn/issues/68)) ([0f08e53](https://github.com/AmbiqAI/ns-cmsis-nn/commit/0f08e536e76aab9082109a333422110a50009f8c))

## [7.11.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.10.2...v7.11.0) (2025-10-03)


### Features

* Add REDUCE_MIN operator. ([58ee9ee](https://github.com/AmbiqAI/ns-cmsis-nn/commit/58ee9ee53a9637c0c6f9f795454ba1302a16202e))

## [7.10.2](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.10.1...v7.10.2) (2025-10-03)


### Bug Fixes

* Correct pack build. ([#63](https://github.com/AmbiqAI/ns-cmsis-nn/issues/63)) ([bbb76c9](https://github.com/AmbiqAI/ns-cmsis-nn/commit/bbb76c9cdac669efd9b3eee2f3ba644d3a065e20))

## [7.10.1](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.10.0...v7.10.1) (2025-10-03)


### Bug Fixes

* Correct pack build. ([#61](https://github.com/AmbiqAI/ns-cmsis-nn/issues/61)) ([a2eebdf](https://github.com/AmbiqAI/ns-cmsis-nn/commit/a2eebdfd1a556b98344c2fbfd6887f4077d9eb28))

## [7.10.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.9.0...v7.10.0) (2025-10-03)


### Features

* Streamline releases. ([#59](https://github.com/AmbiqAI/ns-cmsis-nn/issues/59)) ([b2ab7cf](https://github.com/AmbiqAI/ns-cmsis-nn/commit/b2ab7cfce80bed7c90dba92894a32c45068b0336))

## [7.9.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/v7.8.0...v7.9.0) (2025-10-03)


### Features

* Add additional activation support for S16 ([#50](https://github.com/AmbiqAI/ns-cmsis-nn/issues/50)) ([7f81aa7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7f81aa7c26c3869d2b2f63d32da0db11da2168cd))
* REDUCE_MIN Operator ([#52](https://github.com/AmbiqAI/ns-cmsis-nn/issues/52)) ([31153c7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/31153c70938f1baa2e5a286973dd886db17d0d75))
* Streamline releases. ([#57](https://github.com/AmbiqAI/ns-cmsis-nn/issues/57)) ([8aa0f1d](https://github.com/AmbiqAI/ns-cmsis-nn/commit/8aa0f1d8cc0bf3e323419cd193abfa2eaa194d7e))

## [7.8.0](https://github.com/AmbiqAI/ns-cmsis-nn/compare/ns-cmsis-nn-v7.7.0...ns-cmsis-nn-v7.8.0) (2025-10-03)


### Features

* Add additional activation support for S16 ([#50](https://github.com/AmbiqAI/ns-cmsis-nn/issues/50)) ([7f81aa7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/7f81aa7c26c3869d2b2f63d32da0db11da2168cd))
* REDUCE_MIN Operator ([#52](https://github.com/AmbiqAI/ns-cmsis-nn/issues/52)) ([31153c7](https://github.com/AmbiqAI/ns-cmsis-nn/commit/31153c70938f1baa2e5a286973dd886db17d0d75))
