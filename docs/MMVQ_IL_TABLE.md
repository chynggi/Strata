# The interleaved small-batch matvec (STRATA_MMVQ_IL): how to measure a table for your card

The decode and verify windows run their dense projections (2 to 8 tokens at a time) through `native_mmvq_il`, which reads an
interleaved copy of the q8_1 activations. Every choice it makes gives the same bits as the plain kernels
(`STRATA_MMVQ_IL=0` turns the whole path off); only the speed differs. How many matrix rows one warp takes
(1, 2 or 4, or 0 = use the plain kernel) is a table in `engine/src/kernels/cuda/native_mmvq.cu`, indexed by the
quantisation type (IQ4_XS, Q4_K, Q5_K, Q6_K, Q3_K), the token count (2-4) and the matrix's row count (five classes).
Windows of 5 to 8 tokens have a second table (`kIlRows58_<cc>`). Cards without one keep the plain kernels.
`STRATA_MMVQ_IL_WIDE=0` turns the 5-8 token path off. `--emit-table` prints both tables.

## Optional CUDA paths

Check the [model and architecture table](CUDA_MODEL_DISPATCH.md) first. The standalone Q4 Lite engine uses QSA but does not link native MMVQ.

- On sm_86 with at least 80 SMs, `STRATA_MMVQ_IL_3090=1` selects the RTX 3090 tables for 2 to 8 columns.
  This takes precedence over the RTX 3090 Ti table. Leave it unset to keep the existing selection.
- On sm_89, `STRATA_MMVQ_IL_89_WIDE=1` adds the RTX 4070 table for 5 to 8 columns when the Ada tables are enabled.
  Check it on your card. The 4080 table varied between runs.
- On CUDA sm_80 or newer, `STRATA_Q8_HOIST=1` lets exact Q8_0 projections with 3 to 8 columns load two or four
  weight rows together. It applies below 2048 output rows, from 8192 output rows, or below 1024 input values.
  Run `mmvq_multi_parity` with the switch on to compare with single-column calls.
- For Qwen4 builds, configure CMake with `-DSTRATA_KV_FP8_HW=ON` and include the target architecture in the build.
  With `--kv fp8`, code compiled for sm_89 or newer uses CUDA E4M3 conversion in prompt and decode attention,
  including the Blackwell Q4 Lite prompt path. Older targets keep the portable conversion.

The RTX 3090 table and Q8_0 schedule come from [RubenTorney?s change in alesha-pro/Strata](https://github.com/alesha-pro/Strata/commit/86253c2c2fe4a12b0499da4aee56cb093a6fd8ff).
The [RTX 4070 table](https://github.com/g0083/Strata/commit/dee5c5e21a5abbb51ef952fa54fe54c584dff89c)
and [FP8 conversion](https://github.com/g0083/Strata/commit/b041676f97ed982ece99bcad9b658ab83608518a)
come from g0083, with [Zachary Blasczyk?s integration](https://github.com/zacharyblasczyk/Strata/commit/350c59a3b).

## Default tables

Which table a card gets:

| card | table |
|---|---|
| sm_86 | `kIlRows_86` for 2 to 4 columns. The RTX 30 profile can select the RTX 3090 Ti tables. |
| sm_120 cards with fewer than 80 SMs (RTX 5070 and smaller) | `kIlRowsShared`, measured on an RTX 3060 and an RTX 5070 together (a cell is non-zero only if the worse of the two cards still gains 3%) |
| sm_120 cards with 80 or more SMs (RTX PRO 5000 / 6000 Blackwell, RTX 5080 / 5090) | `kIlRows_120`, measured on an RTX PRO 5000 Blackwell (110 SMs); `STRATA_MMVQ_IL_120=0` gives them the shared table |
| sm_89 (Ada) | `kIlRows_89`, ON by default on compute capability 8.9 cards only (0.2.7): the cells where an RTX 4070 (46 SMs) and an RTX 4080 (48 SMs) community run gave the same rows count, else 0 (the plain kernel); one column: Q3_K only. `STRATA_MMVQ_IL_89=0` or `STRATA_DEFAULTS=026` gives the shared table (`kIlRowsShared`) again, as in 0.2.6; an explicit `STRATA_MMVQ_IL_89=1` wins over the master switch. The output is bitwise the same either way (a table only changes how many rows a warp takes). Not measured on an Ada card by us: no sm_89 card has run `mmvq_il_parity` on this code, and the issue saw no end-to-end decode change on a 4090 or a 4080 (issue 3453), so the gain may be a microbenchmark one. The reporter tests 0.2.7 and reports back. No 5-8 column table by default because the 4080's changed in 10-14 of 20 entries between runs of the same card. To check a card: run `mmvq_il_parity` on it (it must end with `OK`) and an interleaved decode A/B with the variable at 1 and 0. |
| sm_80 (A100, A30, CMP 170HX) | `kIlRows_80`, `kIlRows58_80` and `kIl1Rows_80`, read off `--emit-table` by the author of PR #3779 on one CMP 170HX (not an A100: re-measure there); `STRATA_MMVQ_IL_SM80=0` or `STRATA_DEFAULTS=026` gives the card the shared table again |
| every other sm_80+ card | `kIlRowsShared` |
| sm_60, sm_61, sm_70, sm_72 and sm_75 | Separate tables when enabled by the architecture gates. SM72 uses the SM70 table. |
| a card listed in `kIlArch` | its own table |

## Measuring a card that has no table yet

1. Build with tests: `cmake -S engine -B build -DSTRATA_BUILD_TESTS=ON` and `cmake --build build --target mmvq_il_parity`.
2. Close everything else on the GPU, then run `build/mmvq_il_parity --bench --emit-table` (a few minutes).
   It first checks bit-for-bit parity of every shape and every rows choice (it must end with `mmvq_il_parity: OK`),
   prints a `BENCH` line per shape and token count, and last a ready-to-paste block, one line per type.
3. Post the whole output on the issue. A maintainer pastes the block as `kIlRows_<cc>[]` and adds
   `{<cc>, kIlRows_<cc>, sizeof(kIlRows_<cc>) / sizeof(IlRows)}` to `kIlArch`.
4. To try a table without rebuilding, set `STRATA_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..."`, for example
   `STRATA_MMVQ_IL_ROWS="23:3:0,0,2,4,4;12:2:0,1,1,1,1"` (the five numbers are the row classes below 2048, 4096, 8192,
   12288 and above; each is 0, 1, 2 or 4). Then A/B the decode: same flags, `STRATA_MMVQ_IL_ROWS` set or unset, 10
   interleaved pairs, medians.

The emit rule: per cell, the fastest rows count if it takes at least 3% off the plain kernel's time, else 0; shapes of one
class that disagree give 0; a class with no measured shape copies its neighbour below.

## The hoisted-load kernels (STRATA_MMVQ_IL_PF, sm_80 only so far)

`STRATA_MMVQ_IL_PF=1` lets a second table pick, per cell, a variant of `native_mmvq_il` that issues every weight load of a
group before its dots and forms the dots as exact integers (`kIlPf_80` for 2-4 tokens and `kIlPf58_80` for 5-8, in
`engine/src/kernels/cuda/native_mmvq.cu`; a cell is `variant << 4 | rows`, 0 = the rows table above with the plain kernel). Every
variant gives the same bits as the plain kernels. Only Q6_K has cells so far: on the CMP 170HX the variants tie the plain
kernel for Q4_K / Q5_K / IQ4_XS within the run-to-run noise. Unset or 0 keeps today's kernels; `=2` to `=6` run one variant
for every type and shape (A/B only).

To measure a card: `build/mmvq_il_parity --bench --emit-table --pf 0,3,4` (`--emit-table` must come right after `--bench`).
Every listed variant is bit-checked against native_mmvq first, then timed interleaved per case (`--rounds N` rounds of 100
calls, default 5; the median per variant on the `PFBENCH` lines). The last block (`variant << 4 | rows over --pf`) is in the
source form of `kIlPf_<cc>`. `il_pf_table` reads only sm_80's table today, so a new card's block also needs its lookup
there. Post the whole output on the issue.
