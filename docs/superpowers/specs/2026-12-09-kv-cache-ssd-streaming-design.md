# KV Cache SSD-Streaming Design (`--kv-ssd`)

- **Date:** 2026-12-09
- **Status:** Draft (Pending User Review)
- **Targets:** `strata` main engine (QSA family: `flash_next`, `q4_lite`, `q4_mid`, `q4_big`, `q4_deep`), `strata-q4-lite` (`.strata` Qwen4 host), and `terminal/` CLI/server integration
- **References:**
  - MiniMax MFlashKV (`https://github.com/MiniMax-AI/MFlashKV`) — 4 KiB NVMe page alignment, shared RAM L2 pool with CLOCK eviction (§6.1–6.2), prefill cache warmup (§6.3), sparse-attention-co-designed SSD streaming
  - Basalt PR #1820 (`jesdga95/basalt#1820`) — 3-tier INT8 QSA KV cache (`VRAM -> shared pinned RAM L2 -> NVMe SSD`), Windows 11 `IoRing` + POSIX `O_DIRECT`, CUDA-graph-capturable zero-PCIe fast path & doorbell protocol, 4-shard shared I/O worker, Lazy Spill-Over

---

## 1. Purpose & Non-Goals

### 1.1 Problem
Long-context single sessions (256K–1M tokens) and multi-slot concurrent agent workloads (e.g., 6 × 160K–256K tokens) on consumer GPUs (8–16 GB VRAM, 16–32 GB RAM) currently hit a memory wall even with Strata's existing 2-tier `--kv-resident` (VRAM + full-context pinned host RAM):
- Full-context pinned RAM for INT8 KV still consumes ~2.6 GiB per 256K slot (or ~10.5 GiB at 1M context), competing directly with MoE experts in host RAM and forcing experts onto slower tiers or failing allocation.
- In `strata-q4-lite`, `KvElastic` maps VMM chunks strictly in VRAM, capping context to available GPU memory.

### 1.2 Goals
1. Provide a **strictly opt-in** (`--kv-ssd`, OFF by default) lossless **3-tier sparse KV cache (`VRAM -> Shared Pinned RAM L2 -> NVMe SSD`)** for INT8 QSA layers.
2. Keep the default path (and existing 2-tier `--kv-resident` / `KvElastic` paths) **byte-identical** when `--kv-ssd` is off.
3. Preserve **CUDA graph capture and indefinite replay** without graph breaks, with **zero PCIe overhead** when all selected blocks hit VRAM.
4. Support **solo decode**, **multi-slot `--serve` batches**, **prefill**, and **conversation snapshots** (save/restore/prefix-restore/swap) across both `strata` and `strata-q4-lite`, plus `terminal/` CLI & status integration.
5. Minimize SSD write amplification (~0.99×) via a compact pinned write-ring, batched 64 KiB flushes, and Lazy Spill-Over.

### 1.3 Non-Goals
- Dense full-attention engines (`strata-q36`, `strata-hy4`, `strata-ling32`, `strata-poly`) are out of scope; `strata-inkling` already has its own `ink_elastic_kv_ssd.cuh`.
- Non-INT8 KV formats (`fp16`, `fp8`, `q4_0`, `k8v4`, `seal4`, `seal2`) are out of scope for v1. Passing `--kv-ssd` with any format other than `--kv int8` fails fast with an explicit error.
- Full GPU kernel implementations for HIP and SYCL are out of scope for v1; HIP and SYCL must compile cleanly via stub linkage and reject `--kv-ssd` at runtime with a clear message.
- Raw block-device / kernel-module (`mflashkv_target.ko`) access is out of scope; storage uses regular OS temporary files only.

---

## 2. Supported Models & Alignment Invariant

All QSA geometries in `engine/include/strata/core/geometries/` (`flash_next` / Qwen3.8-Flash-Next, `q4_lite` / Qwen4-35B-A3B, `q4_mid`, `q4_big`, `q4_deep`) and `strata-q4-lite` share:
- `page_size = 4` cells per indexer block
- `n_head_kv = 2`, `head_dim = 256`
- INT8 KV codes per block: `2 (K + V) * 4 * 2 * 256 = 4,096 B` (**exact 4 KiB NVMe page**)
- FP16 scales per block (`KV_Q8_GROUP = 64`): `2 (K + V) * 4 * 2 * (256 / 64) * 2 B = 128 B`

### Invariant
`KvSsdTier` computes `block_code_bytes = 2 * page_size * n_head_kv * head_dim` at initialization and requires `block_code_bytes >= 4096 && (block_code_bytes % 4096) == 0`. Scales (`k_scale`, `v_scale`) remain in pinned host memory (32 MiB/layer at 1M context = 262,144 blocks), keeping SSD payload strictly 4 KiB-aligned.

---

## 3. Architecture Overview

The implementation is decomposed into four cleanly bounded layers shared by both `strata` and `strata-q4-lite`:

```
┌─────────────────────────────────────────────────────────────────────────┐
│  Tier 0 (L1): GPU VRAM Residency Pool (KvStreamMap, n_slots pages)      │
│  - Existing qsa_decode_attn_* / kv_gather_* readers UNCHANGED           │
│  - Zero-PCIe fast path (dev_ctl) when 100% VRAM hit                     │
└───────────────────────────────▲─────────────────────────────────────────┘
                                │ CUDA-graph-capturable 2-stage resolver
                                │ (kv_ssd_resolve / kv_ssd_resolve_groups)
┌───────────────────────────────┴─────────────────────────────────────────┐
│  Tier 1 (L2): Shared Pinned RAM Pool (KvSsdSharedL2, --kv-ram-mib)      │
│  - Shared across all QSA layers & concurrent slots                      │
│  - CLOCK eviction + dirty bit (Lazy Spill-Over) + prefill warmup        │
│  - Per-layer pinned Scales (128 B/blk) + 4,096-blk Write-Ring (~16 MiB) │
└───────────────────────────────▲─────────────────────────────────────────┘
                                │ 4-Shard CPU I/O Worker (KvSsdSharedWorker)
                                │ Sorted run-length coalescing (up to 64 KiB)
┌───────────────────────────────┴─────────────────────────────────────────┐
│  Tier 2 (L3): Platform NVMe Backing Store (KvSsdStore)                  │
│  - Windows: Win11 IoRing (dynamic kernelbase.dll) -> IOCP fallback      │
│  - Linux/POSIX: O_DIRECT pread/pwrite -> buffered + DONTNEED fallback   │
│  - Temporary auto-cleaned files (DELETE_ON_CLOSE / unlinked fd)         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Component Design

### 4.1 Platform NVMe Backing Store (`KvSsdStore`)
- **Files:**
  - `engine/include/strata/platform/kv_ssd_store.hpp`
  - `engine/src/platform/kv_ssd_store.cpp`
- **Responsibilities:**
  - Create and own a temporary 4 KiB-aligned backing file in `--kv-ssd-dir` (or OS temp dir if unset).
  - Pre-check available disk space against `max_blocks * block_code_bytes` (with a safety margin) and fail cleanly if insufficient.
  - **Windows path:**
    - `CreateFileW` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE`.
    - Dynamically resolve Win11 `IoRing` APIs (`CreateIoRing`, `CloseIoRing`, `IoRingRegisterFileHandles`, `IoRingRegisterBuffers`, `BuildIoRingReadFile`, `BuildIoRingWriteFile`, `SubmitIoRing`, `PopIoRingCompletion`) from `kernelbase.dll`.
    - Pre-register file handles and pinned staging buffers once per store/worker to eliminate per-I/O kernel registration overhead.
    - Automatic fallback to overlapped **IOCP** (`CreateIoCompletionPort` + `ReadFile`/`WriteFile`) on Windows builds without `IoRing`.
  - **Linux / POSIX path:**
    - Open temporary file with `O_RDWR | O_CREAT | O_EXCL | O_DIRECT` and immediately `unlink()` so the kernel reclaims disk space even on SIGKILL.
    - If `O_DIRECT` fails (`EINVAL` on `tmpfs`/`overlayfs`), reopen without `O_DIRECT` and issue `posix_fadvise(..., POSIX_FADV_DONTNEED)` after reads/writes to keep page cache bounded.
    - Use `pread`/`pwrite` (or `io_uring` if available; `pread`/`pwrite` baseline is mandatory and portable).
  - **Batch API:**
    - `struct KvSsdReadReq { uint64_t file_offset; void* dst_aligned; uint32_t bytes; uint32_t tag; };`
    - `submit_read_batch(const KvSsdReadReq* reqs, int count, BatchHandle& h)` / `wait_read_batch(BatchHandle& h)` so multi-slot resolves overlap all NVMe reads in a single `IoRing` wave.
    - `write_blocks(const KvSsdWriteReq* reqs, int count)` for batched 64 KiB Lazy Spill-Over writes.
  - **Coalescing:** Before submission, requests are sorted by `(file_offset)` and adjacent runs up to **64 KiB (16 blocks)** are coalesced into single NVMe commands when destination staging is contiguous (or via bounce staging buffer).

### 4.2 Shared Pinned RAM L2 Pool (`KvSsdSharedL2`)
- **Files:**
  - `engine/include/strata/kernels/kv_ssd_tier.hpp`
  - `engine/src/kernels/cuda/kv_ssd_tier.cu`
- **Responsibilities:**
  - Allocates one process-wide pinned, device-mapped host arena sized to `--kv-ram-mib` (default `2048` MiB), subdivided into `L2_cap` 4 KiB block slots (`2048 MiB -> 524,288` shared blocks across all QSA layers and slots).
  - Maintains per-slot metadata on host: `owner_tier_id`, `block_id`, `ref_bit` (CLOCK), `dirty` (needs SSD write on eviction), `pin_count` (in-flight GPU copy protection).
  - Maintains per-tier device-readable `int32_t* l2_table` (`[n_blocks]`: `l2_slot >= 0`, or `-1` if only on SSD/unwritten).
  - **Lazy Spill-Over:** Newly written blocks enter L2 with `dirty = 1` without touching SSD. Only when the CLOCK hand evicts a `dirty == 1` slot does the worker batch-flush it (along with up to 15 adjacent/dirty blocks, max 64 KiB) to `KvSsdStore`, then update `l2_table[old_block] = -1` before reassigning the slot.

### 4.3 CUDA-Graph-Capturable 3-Tier Resolver (`KvSsdTier`)
- **Per-layer/slot state (`KvSsdTier`):**
  - References `KvSsdSharedL2*`, `KvSsdSharedWorker*`, `KvSsdStore*`, `KvStreamMap*` (Tier 0 VRAM residency map).
  - Device-resident fast-path control block `dev_ctl` (in VRAM): `{ ram_hit_count, ssd_miss_count, pending_promote, ring_base_block }`.
  - Host-mapped pinned doorbell block `pinned_ctl`: `{ req_seq, done_seq, ack_seq, promote_seq, ssd_miss_count, status }`.
  - Compact pinned **Write-Ring**: `4,096` blocks (`16 MiB` codes + metadata; `ring_mask = 4095`).
  - Pinned **Staging Buffer** per tier (or per worker shard): sized for worst-case single-step misses (`max_misses * 4096 B`, e.g., 512 blocks = 2 MiB) registered with `IoRing`.
- **Execution Flow (inside captured CUDA graphs):**
  1. **`kv_ssd_resolve_plan_kernel` (1 block, 1024 threads per group):**
     - Walks `ids[0..width)` from `topk_512` (identical inputs to `kv_stream_resolve`).
     - VRAM hits: update `slot_stamp` & `slot_ref`.
     - VRAM misses: claim victim VRAM slot via CLOCK sweep; classify the source in priority order:
       - If `block >= dev_ctl->ring_base_block` (unflushed write-ring tail, e.g., newly appended block on the current step): append `(ring_slot = block & ring_mask, vram_slot, block)` to `ram_hit_list` with a `from_ring` flag (**zero SSD I/O, zero doorbell**).
       - Else if `l2_table[block] >= 0`: append `(l2_slot, vram_slot, block)` to `ram_hit_list`.
       - Else: append `(block, vram_slot)` to `ssd_miss_list`.
     - Write `ram_hit_count` and `ssd_miss_count` to `dev_ctl` (VRAM).
  2. **Zero-PCIe Fast Path:**
     - If `ssd_miss_count == 0` in `dev_ctl`:
       - If `ram_hit_count == 0`: return immediately (**zero PCIe reads, zero `__threadfence_system()`**).
       - If `ram_hit_count > 0`: skip doorbell completely; `kv_ssd_copy_kernel` copies missed blocks directly from the pinned write-ring (`from_ring`) or `KvSsdSharedL2` pinned RAM (UVA) + pinned scales into VRAM slots.
  3. **SSD Miss Doorbell (`ssd_miss_count > 0`):**
     - GPU writes `ssd_miss_list` to pinned buffer, increments `pinned_ctl->req_seq`, executes `__threadfence_system()`, and spins with `__nanosleep` until `pinned_ctl->done_seq == req_seq`.
     - CPU worker (`KvSsdSharedWorker`) wakes, sorts & coalesces `ssd_miss_list`, issues `KvSsdStore::submit_read_batch` into the registered staging buffer, waits for completion, and stores `done_seq = req_seq` (release).
     - GPU runs `kv_ssd_copy_kernel` copying both `ram_hit_list` (from L2) and `ssd_miss_list` (from staging) + pinned `k_scale`/`v_scale` into VRAM slots, then stores `ack_seq = req_seq` (`__threadfence_system()`).
  4. **Non-Blocking 2-Phase Promotion (`promote_seq`):**
     - Once `ack_seq == req_seq` is observed (VRAM copy finished), the worker asynchronously promotes fetched staging blocks into `KvSsdSharedL2` without holding any cross-slot I/O lock during GPU wait (preventing AB-BA deadlock in multi-slot batches), then updates `l2_table` and advances `promote_seq`.
- **Multi-Slot Grouped Resolve (`kv_ssd_resolve_groups`):**
  - Accepts `KvResolveGroups` (extended with `KvSsdTier* ssd[kKvResolveMaxGroups]`).
  - Launches plan across `ng` groups in one kernel grid (`grid = ng`), posts a single multi-group doorbell batch so the worker submits **one unified `IoRing` wave** across all `ng` slots, then copies all resolved blocks in one copy kernel grid.

### 4.4 4-Shard Shared I/O Worker (`KvSsdSharedWorker`)
- Process-wide singleton started lazily on first `KvSsdTier` registration and joined cleanly on shutdown.
- Fixed **4 worker threads** (pinned to aux/home CPUs where configured, sharded by `tier_id % 4`).
- Adaptive polling: brief active spin (`_mm_pause` / `cpu_relax`) during active decode bursts for minimum tail latency, backing off to sleep/yield when idle so background CPU usage is near 0%.
- Handles both synchronous doorbell reads and background write-ring drains / Lazy Spill-Over evictions.

### 4.5 Write Path, Prefill Warmup & Ring Flushes
- **`kv_append_q8` extension (`engine/src/kernels/cuda/kv_q8.cu`):**
  - Add optional `uint32_t host_ring_mask = 0` to `KvHostPools` (0 preserves existing identity addressing byte-for-byte).
  - When `host_ring_mask != 0`, INT8 codes (`k_q`, `v_q`) write to `(block & host_ring_mask)` in the 4,096-block write-ring, while scales (`k_scale`, `v_scale`) write to full identity `block` offset in pinned scale memory.
- **Decode Flush:**
  - After step commit (solo `generate.cpp` / `verify.cpp` / `q4_attn.cu`), completed blocks in `[flushed_block, committed_block)` are drained in **64 KiB (16-block) batches** into `KvSsdSharedL2` (`dirty = 1`).
  - Backpressure guard: if `committed_block - flushed_block` approaches `ring_size - 256`, force synchronous drain so the write-ring never wraps over unflushed data.
- **Prefill Cache Warmup (MFlashKV §6.3):**
  - `kv_stage_from_host` (when `ssd_tier != nullptr`): reads existing prefix blocks `[0, prefix_blocks)` from L2 (hit) or `KvSsdStore` (batched 64 KiB reads) into the prefill staging pool.
  - `kv_unstage_to_host` (when `ssd_tier != nullptr`): copies newly prefilled blocks `[b0, b1)` from the staging pool into `KvSsdSharedL2` (`dirty = 1`), spilling only evicted older blocks sequentially in 64 KiB chunks to SSD. The most recent prefilled context remains warm in L2 immediately for decode.

---

## 5. Engine, Snapshot & CLI Integration

### 5.1 `strata` Main Engine
- **`engine/include/strata/core/layer.hpp` & `engine/src/core/layer.cpp`:**
  - Add `strata::kernels::KvSsdTier* ssd_tier = nullptr;` to `QsaState`.
  - Add `qsa_set_kv_ssd(bool enabled, uint64_t ram_mib, const std::string& dir)` and getters.
  - In `qsa_state_init`: when `kv_mode == 1 && qsa_kv_ssd()`, allocate pinned `k_scale`/`v_scale` + 4,096-block write-ring instead of full-context `k_q`/`v_q`, and initialize `st.ssd_tier`. Update `g_kv_host_bytes` accurately so RAM budgeting keeps MoE experts off SSD.
  - In `qsa_layer_step`: route to `kv_ssd_resolve` when `st.ssd_tier != nullptr`.
- **`engine/src/core/verify.cpp`:**
  - Populate `rg.ssd[i]` in `KvResolveGroups`; call `kv_ssd_resolve_groups` when any group uses `ssd_tier`.
  - Trigger write-ring batch flush on token commit; handle draft rollback cleanly (uncommitted tail blocks in write-ring are simply overwritten, never marked committed).
- **`engine/src/prefill/prefill.cpp`:**
  - Route `kv_stage_from_host` / `kv_unstage_to_host` through `st.ssd_tier` when non-null.
- **`engine/src/core/conversation_snapshot.cpp` & `conversation_state.cpp`:**
  - **Save:** Flush pending write-ring blocks to L2, then stream `[0, n_blocks)` via `KvSsdTier::read_block_range()` (serving L2 hits from RAM and misses from SSD in 64 KiB batches) + pinned scales.
  - **Restore / Prefix-Restore / Swap:** Write restored blocks into `KvSsdTier::write_block_range()` (populating L2 + spilling overflow to SSD), restore pinned scales, reset VRAM `KvStreamMap` (`kv_stream_reset`). Existing INT8 snapshot binary format remains compatible.
- **`engine/src/program/generate.cpp`:**
  - CLI options:
    - `--kv-ssd` (bool, default `false`)
    - `--kv-ram-mib N` (uint64, default `2048`, min `64`)
    - `--kv-ssd-dir DIR` (string, default empty -> OS temp dir)
  - Validation:
    - If `--kv-ssd` and `--kv` is not `int8`: print clear error and exit non-zero.
    - If `--kv-ssd` and `--kv-resident` is unset (`0`): default `kv_resident = 20480`.
    - Log 10-second / end-of-request telemetry: VRAM hit %, RAM L2 hit %, SSD miss count, SSD wait ms, SSD written MiB.

### 5.2 `strata-q4-lite` Dedicated Binary
- **`engine/src/q4lite/q4_attn.hpp` & `q4_attn.cu`:**
  - Add optional `strata::kernels::KvStreamMap kv_map`, `strata::kernels::KvHostPools kv_host`, `strata::kernels::KvSsdTier* ssd_tier = nullptr`, `int kv_resident_pages = 0` to `AttnState`.
  - When `--kv-ssd` is enabled (`--kv int8` required, `--kv-resident` default `20480`): allocate fixed `kv_resident_pages` VRAM slots (bypassing full-context `KvElastic` VMM pool for K/V codes) and attach `KvSsdTier` to the shared `KvSsdSharedL2` + `KvSsdSharedWorker`.
  - Call `kv_ssd_resolve` after indexer selection in `attn_decode_dev`, `attn_window_dev`, and `attn_window_tree_dev`, and `kv_ssd_resolve_groups` in `attn_decode_batch_slots`.
  - Pass `st.kv_host` (with `host_ring_mask`) to `kv_append_q8_step` / `kv_append_q8_steps` and flush on commit; route `attn_run` prefill staging/unstaging through `st.ssd_tier`.
- **`engine/src/q4lite/q4_main.cpp`, `q4_serve.hpp`, `q4_serve_batch.hpp`:**
  - Add `--kv-ssd`, `--kv-ram-mib`, `--kv-ssd-dir`, `--kv-resident` CLI flags and validation.
  - Wire multi-slot session snapshot save/restore (`q4_radix_arena.hpp` / `q4_serve.hpp`) to flush/read/write via `st.ssd_tier`.

### 5.3 `terminal/` CLI & Server Integration
- `terminal/strata_cli/launch/params.py`, `cmd.py`, `runner.py`, `settings.py`: add opt-in `--kv-ssd`, `--kv-ram-mib`, `--kv-ssd-dir` passthrough and validation (requiring `--kv int8` when `--kv-ssd` is set).
- `terminal/serve/server_parts/engines.py` & `terminal/serve/web/app.js`: expose `kv_ssd` and `kv_ram_mib` in engine status JSON and web UI summary.
- `terminal/data/settings-register.json`: register the new flags so `tools/check` config snapshot checks pass.
- Default launch plans and golden snapshots remain completely unchanged.

### 5.4 Non-CUDA Backend Guards (HIP & SYCL)
- `engine/src/kernels/kv_ssd_tier_stub.cpp`: linked on HIP (`engine/cmake/backends/hip.cmake`) and SYCL (`engine/cmake/backends/sycl.cmake`, `engine/src/q4lite/sycl/port/`).
- Provides stub symbols returning `false` / exiting cleanly with `"--kv-ssd is currently supported on CUDA only"` if invoked, ensuring zero compile regressions on HIP/SYCL.

---

## 6. Error Handling & Safety Guarantees

1. **Invalid flags / format mismatch:** Fail fast before model allocation with explicit diagnostic messages (`--kv-ssd requires --kv int8`, `--kv-ram-mib must be >= 64`, unaligned `block_code_bytes`).
2. **Disk full / I/O error:** Pre-flight free-space check at initialization; runtime `KvSsdStore` I/O failures set `pinned_ctl->status = error_code` and wake the GPU spin-wait cleanly (no infinite GPU hang), propagating an error out of the request/server.
3. **Temp file cleanup:** `FILE_FLAG_DELETE_ON_CLOSE` (Windows) and immediate `unlink()` (Linux) guarantee zero leaked multi-GB temp files even on crash/kill.
4. **Write-ring safety:** Explicit watermark check forces synchronous drain before wrap-around; draft rollback resets `committed_block` without corrupting flushed blocks.
5. **Memory safety:** `KvSsdSharedL2` enforces a strict hard ceiling (`--kv-ram-mib`) across all layers and slots so host RAM never spills into OS swap or evicts MoE experts.

---

## 7. Phased Implementation & Verification Plan

Implementation will be sequenced into three verifiable phases:
- **Phase 1 — Shared Core (`KvSsdStore` + `KvSsdSharedL2` + `KvSsdSharedWorker` + `KvSsdTier` + stubs):**
  - Build and pass `kv_ssd_store_test` (Win11 `IoRing`, `IOCP` fallback, POSIX `O_DIRECT`, 64 KiB coalescing, cleanup) and `kv_ssd_tier_parity` (150+ CUDA graph replays, solo + multi-slot `kv_ssd_resolve_groups`, 0 bitwise mismatches vs VRAM reference, Zero-PCIe fast-path counter check, Lazy Spill-Over write-amp check).
- **Phase 2 — `strata` Main Engine + `terminal/` Integration:**
  - Wire `layer.cpp`, `verify.cpp`, `prefill.cpp`, `conversation_snapshot.cpp`, `generate.cpp`, and `terminal/`.
  - Verify existing `kv_stream_parity`, `kv_q8_parity`, `conversation_snapshot_test`, and `python tools/check` all pass.
  - Run live greedy parity test (`--kv int8 --kv-ssd` vs `--kv int8 --kv-resident`, temperature 0) and `/v1/chat/completions` HTTP 200 check.
- **Phase 3 — `strata-q4-lite` Dedicated Binary Integration:**
  - Wire `q4_attn.hpp/.cu`, `q4_main.cpp`, `q4_serve.hpp`, `q4_serve_batch.hpp`, and SYCL stub.
  - Verify `strata-q4-lite` CUDA build, greedy output parity (`--kv int8 --kv-ssd` vs baseline `--kv int8`), multi-slot batch decode, and snapshot round-trip.

---

## 8. License & Attribution

All referenced repositories and Strata itself use the **MIT License**:
- **Strata:** MIT License — `Copyright (c) 2026 Niko1221 and the Strata contributors`
- **MiniMax MFlashKV (`https://github.com/MiniMax-AI/MFlashKV`):** MIT License — `Copyright (c) 2026 MiniMax-AI`
- **Basalt (`https://github.com/jesdga95/basalt`, PR #1820 / `polackangry/CONTEXT_FROM_SSD-basalt`):** MIT License — `Copyright (c) 2026 Jesús Gulfo`

### Attribution Policy
- This implementation is written cleanly for Strata's own QSA / `q4lite` codebase (no MFlashKV RDMA/kernel-module source files are copied).
- All newly created core files (`kv_ssd_store.*`, `kv_ssd_tier.*`, `kv_ssd_tier_stub.cpp`) will carry Strata's MIT header plus an explicit attribution note referencing MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI) and Basalt PR #1820 (MIT, Copyright (c) 2026 Jesús Gulfo / `polackangry`).
- If any substantial code portions are directly adapted from an MIT-licensed reference, the original copyright and permission notice must be preserved verbatim per the MIT License.

