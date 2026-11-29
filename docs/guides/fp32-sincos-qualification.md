# FP32 sine and cosine prototype measurements on Apollo EVBs

This experiment compared ways to compute sine and cosine of the same FP32 tensor in radians. The tested polynomial processes four FP32 angles per vector on Cortex-M55 and one at a time on Cortex-M4. Both outputs share the quadrant calculation and the reduced angle squared. Chebyshev-node interpolation supplies short coefficients over the reduced interval. A three-part π/2 constant and fused multiply-adds keep the remainder accurate near quadrant boundaries. Inputs beyond ±256 radians use firmware libm. This threshold covers the entire encoder grid and is an implementation choice.

## Encoder workload

The MediaPipe Universal Sentence Encoder float32 v1 uses the same 192 integer positions and 50 FP32 frequencies in both timing-signal branches. Each branch computes 9,600 FP32 angles in [0,191] radians, then concatenates 50 sines followed by 50 cosines per row. The FlatBuffer SHA-256 is `89ad3c74175dd8caa398cc22b657296d94302d20c525c12b58b29420f7249749`. [Model](https://storage.googleapis.com/mediapipe-models/text_embedder/universal_sentence_encoder/float32/1/universal_sentence_encoder.tflite)

The original timing-signal operators ending at nodes 23 and 321 were run as isolated LiteRT builtin-reference graphs. At batch one the result is [192,100]. At batch two the result is [384,100] and repeats the same 192 rows bit-for-bit. All-zero and alternating masks produce identical bytes since only their shape reaches the phase calculation. AOT could share one 76,800-byte read-only FP32 table across both branches and all batches, provided the consuming layout can use or index that table. This establishes the opportunity at the operator level. End-to-end inference and a table-backed AOT lowering were outside the measurement.

## Timing and flash

Both boards ran at 96 MHz with caches enabled. The grid time is the median of nine warm passes, each summing 192 calls of 50 elements, with angles and outputs in SRAM. Measurement order rotated across implementations. Timings include the kernel call and timer barriers. Input copies, validation and output concatenation are outside the timed section. The separate-call baseline follows upstream Micro’s separate elementwise SIN and COS operators. Kernel objects were built with Arm GNU 15.3, `-O3 -ffp-contract=fast -fno-math-errno` and explicit FP32 FMA for the polynomial. The firmware linked its ATfE 22.1 newlib. [Micro elementwise implementation](https://github.com/tensorflow/tflite-micro/blob/8efacb0447638d7a29bae947526d27535a4bd1e2/tensorflow/lite/micro/kernels/elementwise.cc#L325-L332)

| Method on the 9,600-angle grid | Apollo510 cycles | Apollo4 Blue Plus cycles | Added linked flash, Apollo510 / Apollo4 | Largest observed absolute error |
|---|---:|---:|---:|---:|
| Separate firmware sinf and cosf | 4,244,772 | 2,441,451 | 1,680 / 4,120 B | 5.96e-8 |
| Firmware sincosf | 3,558,867 | 2,631,976 | 1,280 / 4,144 B | 5.96e-8 |
| DSP sine and cosine, linear interpolation | 1,016,257 | 1,137,368 | 4,080 / 6,504 B | 2.15e-5 |
| DSP paired cubic, including radians-to-degrees conversion | 958,273 | 1,279,892 | 4,056 / 6,496 B | 1.53e-5 |
| Paired polynomial, explicit MVE / scalar | **323,328** | **887,249** | **2,040 / 4,448 B** | **5.96e-8** |

Each flash delta is relative to the same minimal firmware image on that board. The DSP candidates include their 2,052-byte shared table and use library calls outside the fast range. The polynomial uses zero caller scratch. Its observed stack watermark on the encoder grid was 96 B on Apollo510 and 48 B on Apollo4. With very large inputs and the library fallback, those watermarks reached 192 B and 608 B respectively. Watermarks measure touched stack on the exercised paths. [DSP single-output implementation](https://github.com/AmbiqAI/helia-dsp/blob/e165ad6905f5999b488c9720ca883e00dd39f189/Source/FastMathFunctions/arm_sin_f32.c) · [DSP paired implementation](https://github.com/AmbiqAI/helia-dsp/blob/e165ad6905f5999b488c9720ca883e00dd39f189/Source/ControllerFunctions/arm_sin_cos_f32.c)

## Accuracy and range

On both boards the polynomial stayed within one FP32 ULP of FP64 sine and cosine rounded to FP32 on the full grid and the tested edge vectors. The latter included FP32 neighbors of multiples of π/2, the fast-path cutoff, very large finite angles, tiny values and partial vectors. Separate checks covered signed zero, NaN, infinity and output guards. Host tests also sampled one million angles in the fast range and 996,128 finite random FP32 bit patterns. One ULP is an observed maximum on these tests.

- A mixed 50-element row with four large angles took 4,084 vs 23,205 cycles on Apollo510 and 26,027 vs 33,624 on Apollo4 for the polynomial vs separate library calls.
- With all 50 angles large, Apollo510 took 25,228 cycles for the polynomial wrapper vs 24,084 for direct firmware sincosf. On Apollo4 the wrapper took 251,345 vs 249,503 for the separate calls. The model-grid speedups apply to the bounded fast path.
- Using separate fallback calls instead of sincosf and inlining the MVE exceptional path measured 319,680 grid cycles and 2,888 B linked flash on Apollo510. The selected variant saves 848 B there at a 1.1% grid-cycle cost and handles mixed rows faster.

Both EVBs were restored, read back byte-for-byte against their original application backups, reset, and released after each pass.

## Production kernel and AOT integration

CORE merged the paired FP32 entry with the portable fallback, independent tester fixtures and production-flag runs on both EVBs. The final encoder-grid timings were 330,432 cycles on Apollo510 and 942,956 cycles on Apollo4 Blue Plus. [Production API and qualification](https://github.com/AmbiqAI/ns-cmsis-nn/pull/932) · [Independent fixtures](https://github.com/AmbiqAI/helia-core-tester/pull/552)

AOT can select the pair when both nodes consume the identical input and both outputs are live. For this encoder, a shared 75 KiB table is a separate flash-for-latency choice when the converter proves the grid constant. [AOT integration](https://github.com/AmbiqAI/helia-aot/issues/1079)
