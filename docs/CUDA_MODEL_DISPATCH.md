# CUDA kernel selection by model

This is a source audit of the CUDA build at `69332f62e` with the optional changes on this branch.
A profile selects settings. Only a separate kernel or template specialization counts as a dedicated implementation.
Each row covers the named operation. Other operations in the same model can take different paths.

| Model and operation | SM86 | SM89 | SM120 | Fallback and source |
|---|---|---|---|---|
| Qwen4 GGUF and Flash-Next, dense verify | A4000 table, optional 3090 Ti profile or new 3090 table on 80+ SMs | Ada table for 1?4 columns, optional new 4070 table for 5?8 | Separate 80+ SM table for 2?4, Blackwell table for 5?8 | These are schedules for shared kernels. A zero cell selects plain MMVQ. See [verify](../engine/src/core/verify.cpp) and [table selection](MMVQ_IL_TABLE.md). |
| Qwen4 GGUF and Flash-Next, GDN verify | RTX 30 profile can select the split-8 kernel | Shared verify kernels, no Ada-only split-8 default in this selector | The wide build checks the desktop profile, compiled image and window before selecting split-8 | See `gdn_step_split8_kernel` and its minimum window in [verify kernels](../engine/src/kernels/cuda/verify_kernels.cu). The SM120 kernel already existed here. |
| Qwen4 Lite .strata, prompt attention | SKU profiles include A6000 and 3090. Portable E4M3 conversion | Ada profile and optional native E4M3 | Blackwell profile, GQA-16 tensor-core path and optional native E4M3 | [Q4 Lite attention](../engine/src/q4lite/q4_attn.cu) tries the specialized prompt kernel, shared prompt attention, then batched decode. See the gates below. |
| Qwen3.6 and Ornith, expert prefill | Shared fused tile rule | Same rule as SM86 | Separate card class using the same size thresholds | [Layer selection](../engine/src/qwen35/q36_engine.cu) checks geometry and quantization first. [Fused tile rules](../engine/include/strata/prefill/fused_tile_rule.hpp) allow covered pairs on 80+ SMs, or staged gate/up with supported down on 40?79 SMs. Other layers use the available integer or grouped routes. |
| NemoChonk Nano, NCX experts | Ampere profile, DP4A decode and grouped INT8 prefill | Ada profile with different tuning, same integer kernel family | BW-small or BW-big at 160 SMs. Block-scaled MXFP4 prefill needs the SM120a image | [Profiles](../engine/src/nemochonk/ncx/ncx_arch.hpp) and [kernel selection](../engine/src/nemochonk/ncx/ncx_kernels.cu). Grouped INT8 remains available. GB10 has a separate profile. |
| Inkling 2 Mini, MoE | Shared tensor-core path | Shared tensor-core path | Dedicated [FP4 kernels](../engine/src/inkling2/cuda/ink_moe_fp4_sm120.cu) when built and available | [MoE selection](../engine/src/inkling2/cuda/ink_moe_cuda.cuh) checks the row count and exact mode. The large batch fallback tries FP16 tensor cores then WMMA. Small batches have separate decode paths. |
| Ling 3.2 Air, S_K trunk | Shared one or two stage specialization | Same | Same | [Ling kernels](../engine/src/ling32/ling32_kernels.cu) use `prefer_one_stage` per device. Occupancy and shared memory choose the stage count. |
| Hy4-Flash, native and GGUF | Shared SM80+ path | Same | Same | The [GGUF prompt selector](../engine/src/hy4flash_gguf/pgemm/prompt_gemm.cu) checks CC ? 80 and the forced path before MMA. The [native backend](../engine/src/hy4flash/run/skwmma.hip.h) also has a Volta-specific branch. No separate 86/89/120 kernel was found in these selectors. |

## Other NVIDIA targets

| Compute capability | Selected paths and limits |
|---|---|
| 6.0 and 6.1 | Native MMVQ has separate Pascal tables for P100 and P40. NCX has a Pascal profile. The SM80+ Q8_0 option is skipped. |
| 7.0 and 7.2 | Xavier uses the Volta MMVQ table. The optional unrolled Q8_0 path checks for 7.0 specifically. [Volta QSA](../engine/src/kernels/cuda/qsa_prompt_attn.cu) needs a build with the Volta kernels. |
| 7.5 | The Turing table has its own gate. QSA can split a 16-wide FP16 operation into two 8-wide steps. The SM80 asynchronous copy path is unavailable. |
| 8.0 and 8.7 | SM80 has a separate MMVQ table. SM87 shares the NCX Ampere profile but falls outside the 8.0/8.6/8.9 prefill rule. |
| 9.0 | Hopper has an optional Qwen profile and its own NCX classification. Its NCX expert tuning is borrowed, with no Hopper measurement in the source. |
| 10.0 and 10.3 | The Qwen defaults use the datacenter Blackwell profile. NCX groups these cards by SM count. That classification does not guarantee an SM120a kernel can run. |
| 12.1 | Spark has its own NCX and Qwen settings. It is excluded from the desktop Q4 Lite SKU selector. |

See [the MMVQ gates](../engine/src/kernels/cuda/native_mmvq.cu), [Qwen profiles](../engine/src/core/nv_defaults.cpp) and [NCX profiles](../engine/src/nemochonk/ncx/ncx_arch.hpp).
These are source checks. An executable still needs a compatible CUDA image for the card.

## Which switches can reach a kernel

1. Choose the engine and weight format. The [standalone Q4 Lite build](../engine/src/q4lite/q4_mixer_sources.cmake) includes shared QSA and GDN sources. It does **not** include `native_mmvq.cu`. The new MMVQ switches have no effect on that target.
2. Check the compiled architecture. `STRATA_KV_FP8_HW=ON` is a CMake option for non-default geometries. Native conversion requires an SM89+ image and FP8 KV. SM86 keeps the portable conversion. The default Flash-Next geometry does not enable FP8 KV.
3. Check the per-card profile and operation. For the extra GQA-16 path, build with `Q4LITE_BW_Q4=ON`. The [device profile](../engine/src/q4lite/q4_bw.hpp) must accept the card and fast mode. `STRATA_BW_Q4_QSA_TC=1` also needs prompt tensor cores and at least eight rows. The ordinary QSA paths can use the new FP8 conversion independently.
4. For [native MMVQ](../engine/src/kernels/cuda/native_mmvq.cu), interleaved selection applies to Q3_K, Q4_K, Q5_K, Q6_K and IQ4_XS. The selector can skip the table if dense tensor cores already cover the shape. Q8_0 takes a different path. A successful dense tensor-core or packed-weight launch returns before the new Q8_0 multi-row kernel. Its parity test disables the dense tensor-core shortcut. Exact multi-column mode and the [shape limits](MMVQ_IL_TABLE.md) still apply.
5. SM counts and architecture numbers are different. SM86 with 80 or more multiprocessors can select the new 3090 schedule. SM80 and SM89 also share the fused prefill rule with SM86. SM90 and SM121 do not inherit that rule. The [device defaults](../engine/src/core/nv_defaults.cpp) are separate from these kernel checks.

## Fork coverage

The 11 branches of alesha-pro/Strata were compared against their merge bases. The Qwen4 variants (`main`, `qwen4-opt`, `qwen4-sm86`, `qwen4-max-sm86`, `qwen4-ultimate-sm86`) overlap the current RTX 30 switches, GDN and DFlash2 work. The selected additions and their sources are in [the table guide](MMVQ_IL_TABLE.md).
The existing NCX implementation already has an [attribution note](../engine/src/nemochonk/NOTICE.md) for ideas from `mistral5-nano-sm86`.
The separate Muse Glimmer engine, Flash-Next-S trellis format (`flash-next-s` and `qns-flash-next-s`), experimental loop changes and the old release branch were not merged. A model loader or a new weight format needs its own integration and model tests.
