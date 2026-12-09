# Handoff: KV Cache SSD-Streaming (`--kv-ssd`) — remaining work

**Written:** 2026-12-09
**Repo:** `C:\Users\chynggi\Strata`, branch `main`
**Plan:** [2026-12-09-kv-cache-ssd-streaming.md](2026-12-09-kv-cache-ssd-streaming.md) (9 tasks, all implemented)
**Spec:** [../specs/2026-12-09-kv-cache-ssd-streaming-design.md](../specs/2026-12-09-kv-cache-ssd-streaming-design.md)

## Why this exists

Tasks 1–9 are implemented and reviewed. A final whole-branch review raised three
Critical/Important findings. Two were fixed and committed. The third turned out
to be a real out-of-bounds write, and its fix is **written but not yet verified**
— that is the one thing left.

## What is done (committed)

| Commit | Scope |
|---|---|
| `664c1e47b` | `strata-q4-lite` `--kv-ssd`: tier in `AttnState`, staged prompt path, CLI, parity binary |
| `ea288520d` | q4-lite parity pass 2 (multi-row resolve, window/tree windows), staging pool and pinned RAM in the budget, radix arena off under `--kv-ssd`, SYCL CUDA-only message |
| `bd3d1aa6e` | write-ring backpressure (spec §4.5), sync before the ring is copied, `kv_ssd=1` only when a tier exists |

Verification at `bd3d1aa6e`: `kv_ssd_tier_parity` PASS, `kv_stream_parity` PASS,
`kv_q8_parity` OK, `q4_kv_ssd_parity` PASS (143.5 M values, 0 divergent),
`strata` and `strata-q4-lite` build, 8 CLI tests pass.

## The miss-list fix (committed `7a809d63b`, verified)

`engine/src/kernels/cuda/kv_stream.cu` and `engine/src/kernels/cuda/kv_ssd_tier.cu`:

```c
m.miss_block[atomicAdd(&s_nmiss, 1)] = b;       // before: no bound
```

`miss_block` / `miss_slot` hold `n_slots` entries, but a selection whose cells
all fall in different pages has one miss per cell (up to
`idx_top_k + idx_block - 1` = 2051), which can exceed the 1024-page window floor.
The write ran past `miss_block` into `miss_slot` and the control words, silently
corrupting the residency map. The fix bounds the claim and clamps `need`:

```c
const int idx = atomicAdd(&s_nmiss, 1);
if (idx < n) m.miss_block[idx] = b;
else m.page_table[b] = -1;                      // left unmapped: attention masks it
...
const int need = s_nmiss < n ? s_nmiss : n;
```

`engine/src/kernels/kv_ssd_tier_parity.cpp` gains a regression test: 1024 slots,
1100 pages selected one cell each, and a guard array allocated immediately after
`miss_block`. Any write past the end lands in the guard and fails the test.

`engine/src/q4lite/q4_attn.cu` comment corrected to describe what the code
actually does (blocks past the last claimable slot stay unmapped and are masked).

## Next steps

1. The fix is committed and both binaries pass. Nothing is outstanding on it.
2. `python tools/check` is left to CI (user decision, 2026-12-09). If CI is red,
   the usual suspects are the terminal CLI tests and the config snapshot.
3. Optional, and the only thing not measured: a live `strata --kv int8 --kv-ssd`
   run on a model and GPU with a context longer than the resident window. No such
   model was on this machine, so every result here is from the parity harness.
4. Delete the git-ignored scratch directory
   `.superpowers/sdd/2026-12-09-kv-cache-ssd-streaming/` once its ledger is no
   longer needed. It is not part of the repository.

## Constraints that still apply

- `--kv-ssd` is strictly opt-in: with it off, every path must be byte-identical.
  The `kv_stream.cu` change touches the **always-on** streaming path, so it is the
  one change in this branch that is not behind the flag. It is a bounds check
  that only fires when the selection is wider than the window, but it deserves a
  careful look on a real long-context run.
- INT8 only; CUDA only; HIP/SYCL compile via the stub and fail fast with
  `--kv-ssd is currently supported on CUDA only`.
- Commit titles start with `[Engine]` / `[TUI]` / `[Docs]`.
- Never claim a measurement or a test result that was not run.
