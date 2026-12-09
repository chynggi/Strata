# KV Cache SSD-Streaming (`--kv-ssd`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement an opt-in, lossless 3-tier NVMe SSD KV cache (`VRAM -> Shared Pinned RAM L2 -> NVMe SSD`) for INT8 QSA layers across the `strata` main engine, `strata-q4-lite`, and `terminal/` CLI/server, preserving CUDA graph capture and byte-identical default paths.

**Architecture:** A shared core (`KvSsdStore` for 4 KiB-aligned Win11 `IoRing`/IOCP & POSIX `O_DIRECT` temp-file I/O, `KvSsdSharedL2` for process-wide CLOCK-managed pinned RAM with Lazy Spill-Over, `KvSsdSharedWorker` 4-shard CPU pool, and `KvSsdTier` CUDA-graph-capturable zero-PCIe fast-path + doorbell resolver) is built once and wired into both `strata` (layer/verify/prefill/snapshots/CLI) and `strata-q4-lite` (`AttnState`/batch/prefill/CLI), with compile-safe runtime-guard stubs for HIP and SYCL.

**Tech Stack:** C++20, CUDA (SM70–SM120), Windows 11 `IoRing` (dynamic `kernelbase.dll`) + IOCP fallback, POSIX `O_DIRECT` + `pread`/`pwrite`, CMake/Ninja/CTest, Python 3 (`terminal/`).

## Global Constraints

- **Strictly opt-in:** `--kv-ssd` is OFF by default. When OFF, existing full-VRAM, 2-tier `--kv-resident`, and `KvElastic` paths stay byte-identical; default launch plans and golden snapshots must not change.
- **INT8-only v1:** `--kv-ssd` requires `--kv int8` (with or without `kv_rot`) and `block_code_bytes >= 4096 && (block_code_bytes % 4096) == 0`. Passing `--kv-ssd` with any other KV format fails fast before model allocation.
- **Defaults:** `--kv-ram-mib` defaults to `2048` (min `64`), `--kv-ssd-dir` defaults to OS temp dir, and `--kv-resident` defaults to `20480` when unset under `--kv-ssd`.
- **Non-CUDA backends:** HIP and SYCL must compile cleanly via `kv_ssd_tier_stub.cpp` and fail fast at runtime with `"--kv-ssd is currently supported on CUDA only"` if requested.
- **No raw block devices:** Temporary OS files only (`FILE_FLAG_DELETE_ON_CLOSE` on Windows, immediate `unlink()` on POSIX).
- **License & Attribution:** All new core files carry Strata's MIT header plus attribution to MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI) and Basalt PR #1820 (MIT, Copyright (c) 2026 Jesús Gulfo / `polackangry`).
- **Verification:** Run CTest unit/parity targets (`kv_ssd_store_test`, `kv_ssd_tier_parity`, `kv_stream_parity`, `kv_q8_parity`, `conversation_snapshot_test`) and `python tools/check` before completion.

---

## File Map

| Path | Action | Responsibility |
|---|---|---|
| `engine/include/strata/platform/kv_ssd_store.hpp` | Create | Platform-agnostic 4 KiB-aligned async NVMe temp-file store interface |
| `engine/src/platform/kv_ssd_store.cpp` | Create | Win11 `IoRing` (dynamic `kernelbase.dll`) + IOCP fallback; POSIX `O_DIRECT` + `pread`/`pwrite` fallback; 64 KiB run-length coalescing; free-space check |
| `engine/tests/platform/kv_ssd_store_test.cpp` | Create | CPU-only unit test for `KvSsdStore` (4 KiB alignment, batch read/write, coalescing, auto-cleanup) |
| `engine/include/strata/kernels/kv_stream.hpp` | Modify | Add `uint32_t host_ring_mask = 0` to `KvHostPools` and `KvSsdTier* ssd[kKvResolveMaxGroups]` to `KvResolveGroups` |
| `engine/src/kernels/cuda/kv_q8.cu` | Modify | Apply `host.host_ring_mask` to `k_q`/`v_q` block index while keeping `k_scale`/`v_scale` at identity `block` |
| `engine/include/strata/kernels/kv_ssd_tier.hpp` | Create | `KvSsdSharedL2`, `KvSsdSharedWorker`, `KvSsdTier`, `KvSsdCounters`, `kv_ssd_resolve`, `kv_ssd_resolve_groups` |
| `engine/src/kernels/cuda/kv_ssd_tier.cu` | Create | CUDA-graph-capturable plan/copy kernels, Zero-PCIe `dev_ctl` fast path, Write-Ring hit path, doorbell handshake, 2-phase promotion, Lazy Spill-Over |
| `engine/src/kernels/kv_ssd_tier_stub.cpp` | Create | HIP/SYCL/CPU compile-safe stub rejecting `--kv-ssd` at runtime |
| `engine/src/kernels/kv_ssd_tier_parity.cpp` | Create | CUDA graph 150-replay solo & multi-slot parity + Zero-PCIe + Lazy Spill-Over test |
| `engine/include/strata/core/layer.hpp` & `engine/src/core/layer.cpp` | Modify | `QsaState::ssd_tier`, `qsa_set_kv_ssd()`, compact scale + write-ring allocation, `kv_ssd_resolve` dispatch |
| `engine/src/core/verify.cpp` | Modify | Populate `KvResolveGroups::ssd[]`, dispatch `kv_ssd_resolve_groups`, commit-time 64 KiB write-ring flush |
| `engine/src/prefill/prefill.cpp` | Modify | Route `kv_stage_from_host` / `kv_unstage_to_host` through `KvSsdTier` (L2 warmup + Lazy Spill-Over) |
| `engine/src/core/conversation_snapshot.cpp` & `conversation_state.cpp` | Modify | Flush/read/write blocks via `KvSsdTier` for save, restore, prefix-restore, and swap |
| `engine/src/program/generate.cpp` | Modify | `--kv-ssd`, `--kv-ram-mib`, `--kv-ssd-dir` CLI parsing, fail-fast validation, RAM budget, 10 s telemetry |
| `terminal/strata_cli/launch/{params,cmd,settings,runner}.py` | Modify | Opt-in `--kv-ssd`, `--kv-ram-mib`, `--kv-ssd-dir` passthrough and validation |
| `terminal/serve/server_parts/engines.py`, `terminal/serve/web/app.js`, `terminal/data/settings-register.json` | Modify | Engine status fields, UI display, settings registration |
| `engine/src/q4lite/{q4_attn.hpp,q4_attn.cu,q4_main.cpp,q4_serve.hpp,q4_serve_batch.hpp}` | Modify | Wire shared `KvSsdTier` into `strata-q4-lite` decode, batch, prefill, snapshots, and CLI |

---

## Phase 1: Shared Core

### Task 1: Platform NVMe Backing Store (`KvSsdStore`)

**Files:**
- Create: `engine/include/strata/platform/kv_ssd_store.hpp`
- Create: `engine/src/platform/kv_ssd_store.cpp`
- Test: `engine/tests/platform/kv_ssd_store_test.cpp`
- Modify: `engine/cmake/backends/cpu.cmake` (near `direct_file_async_test`, ~line 660)
- Modify: `engine/cmake/strata_gpu_engine.cmake` (near `src/platform/direct_file.cpp`, ~line 110)
- Modify: `engine/src/q4lite/CMakeLists.txt` (near `src/platform/direct_file.cpp`, ~line 68)

**Interfaces:**
- Consumes: OS file/I/O APIs (`CreateFileW`, dynamic `kernelbase.dll` `IoRing`, `CreateIoCompletionPort`; POSIX `open`/`unlink`/`pread`/`pwrite`/`posix_fadvise`/`statvfs`).
- Produces:
  ```cpp
  namespace strata::platform {
  struct KvSsdReadReq  { uint64_t block_idx; void* dst_aligned; uint32_t bytes; uint32_t tag; };
  struct KvSsdWriteReq { uint64_t block_idx; const void* src_aligned; uint32_t bytes; };
  struct KvSsdStoreStats { uint64_t read_ops, read_bytes, write_ops, write_bytes, coalesced_ops; bool using_ioring; };
  class KvSsdStore {
  public:
      bool open(const std::string& dir, uint64_t max_blocks, uint32_t block_bytes, std::string& err);
      void close();
      bool register_buffer(void* aligned_buf, size_t bytes, uint32_t& buf_id);
      bool read_batch(const KvSsdReadReq* reqs, int count, std::string& err);
      bool write_batch(const KvSsdWriteReq* reqs, int count, std::string& err);
      KvSsdStoreStats stats() const;
      bool is_open() const;
      uint32_t block_bytes() const;
      uint64_t max_blocks() const;
      std::string temp_path() const;
  };
  void* kv_ssd_aligned_alloc(size_t bytes, size_t alignment = 4096);
  void  kv_ssd_aligned_free(void* p);
  }
  ```

- [ ] **Step 1: Write the failing unit test (`engine/tests/platform/kv_ssd_store_test.cpp`)**

```cpp
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/platform/kv_ssd_store.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {
void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}
}  // namespace

int main() {
    using namespace strata::platform;
    std::string err;

    // 1. Reject non-4 KiB aligned block_bytes
    {
        KvSsdStore bad;
        require(!bad.open("", 64, 2048, err), "must reject non-4KiB block_bytes");
    }

    // 2. Write 32 blocks, read back in unsorted + contiguous runs (tests coalescing), verify bit-exact
    std::string created_path;
    {
        KvSsdStore store;
        require(store.open("", 128, 4096, err), err.c_str());
        created_path = store.temp_path();

        constexpr int N = 32;
        auto* wbuf = static_cast<uint8_t*>(kv_ssd_aligned_alloc(N * 4096, 4096));
        auto* rbuf = static_cast<uint8_t*>(kv_ssd_aligned_alloc(N * 4096, 4096));
        require(wbuf && rbuf, "aligned alloc");

        std::vector<KvSsdWriteReq> wreqs(N);
        for (int i = 0; i < N; ++i) {
            std::memset(wbuf + (size_t) i * 4096, (i * 37 + 11) & 0xff, 4096);
            wreqs[i] = {static_cast<uint64_t>(i), wbuf + (size_t) i * 4096, 4096};
        }
        require(store.write_batch(wreqs.data(), N, err), err.c_str());

        // Read back in reverse order to exercise sort + contiguous coalescing
        std::vector<KvSsdReadReq> rreqs(N);
        for (int i = 0; i < N; ++i) {
            const int blk = N - 1 - i;
            rreqs[i] = {static_cast<uint64_t>(blk), rbuf + (size_t) blk * 4096, 4096, static_cast<uint32_t>(i)};
        }
        require(store.read_batch(rreqs.data(), N, err), err.c_str());
        require(std::memcmp(wbuf, rbuf, N * 4096) == 0, "read_batch data mismatch");

        const auto st = store.stats();
        require(st.write_bytes == N * 4096ull, "write_bytes mismatch");
        require(st.read_bytes == N * 4096ull, "read_bytes mismatch");
        require(st.coalesced_ops > 0, "expected run-length coalescing on contiguous blocks");

        kv_ssd_aligned_free(wbuf);
        kv_ssd_aligned_free(rbuf);
        store.close();
    }

    // 3. Verify temporary file is automatically removed on close
    if (!created_path.empty()) {
        require(!std::filesystem::exists(created_path), "temp backing file leaked after close");
    }

    std::printf("kv_ssd_store_test: PASS\n");
    return 0;
}
```

- [ ] **Step 2: Register `kv_ssd_store_test` in `engine/cmake/backends/cpu.cmake` and verify it fails to compile**

Add to `engine/cmake/backends/cpu.cmake` right after `direct_file_ansi_path_win_test`:
```cmake
  add_executable(kv_ssd_store_test tests/platform/kv_ssd_store_test.cpp src/platform/kv_ssd_store.cpp)
  target_include_directories(kv_ssd_store_test PRIVATE include)
  add_test(NAME kv_ssd_store_test COMMAND kv_ssd_store_test)
```
Run: `cmake --preset cpu-check -S engine && cmake --build engine/build/cpu-check --target kv_ssd_store_test`
Expected: FAIL (missing `kv_ssd_store.hpp` / `kv_ssd_store.cpp`).

- [ ] **Step 3: Implement `kv_ssd_store.hpp` and `kv_ssd_store.cpp`**

Create `engine/include/strata/platform/kv_ssd_store.hpp` with the exact interface above (plus MIT header & attribution to MiniMax MFlashKV and Basalt PR #1820).
Create `engine/src/platform/kv_ssd_store.cpp` implementing:
- `kv_ssd_aligned_alloc` / `kv_ssd_aligned_free` (`_aligned_malloc`/`_aligned_free` on Windows, `posix_memalign`/`free` on POSIX).
- Free-space check (`GetDiskFreeSpaceExW` on Windows, `statvfs` on POSIX) rejecting open when `free_bytes < max_blocks * block_bytes + (256ull << 20)`.
- **Windows:** `CreateFileW` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE`; dynamic `GetProcAddress` of `kernelbase.dll` for Win11 `IoRing` (`CreateIoRing`, `CloseIoRing`, `IoRingRegisterFileHandles`, `IoRingRegisterBuffers`, `BuildIoRingReadFile`, `BuildIoRingWriteFile`, `SubmitIoRing`, `PopIoRingCompletion`); automatic overlapped IOCP fallback when `IoRing` is unavailable.
- **POSIX:** `open(path, O_RDWR | O_CREAT | O_EXCL | O_DIRECT, 0600)` + immediate `unlink(path)`; automatic fallback to buffered `O_RDWR | O_CREAT | O_EXCL` + `posix_fadvise(fd, off, len, POSIX_FADV_DONTNEED)` if `O_DIRECT` returns `EINVAL`.
- **Coalescing:** Sort requests by `block_idx`, merge contiguous runs up to 64 KiB (`16 * 4096 B`) using an internal 64 KiB aligned bounce buffer when destination pointers are non-contiguous, increment `coalesced_ops`, and submit in a single `IoRing` / overlapped batch.
- Also add `src/platform/kv_ssd_store.cpp` to `engine/cmake/strata_gpu_engine.cmake` and `engine/src/q4lite/CMakeLists.txt`.

- [ ] **Step 4: Build and run `kv_ssd_store_test`**

Run: `cmake --build engine/build/cpu-check --target kv_ssd_store_test && ctest --test-dir engine/build/cpu-check -R kv_ssd_store_test --output-on-failure`
Expected: `kv_ssd_store_test: PASS` (100% tests passed).

- [ ] **Step 5: Commit**

```bash
git add engine/include/strata/platform/kv_ssd_store.hpp engine/src/platform/kv_ssd_store.cpp engine/tests/platform/kv_ssd_store_test.cpp engine/cmake/backends/cpu.cmake engine/cmake/strata_gpu_engine.cmake engine/src/q4lite/CMakeLists.txt
git commit -m "[Engine] add 4 KiB-aligned KvSsdStore with Win11 IoRing and POSIX O_DIRECT"
```

---

### Task 2: Write-Ring Masking in `KvHostPools` & `kv_append_q8`

**Files:**
- Modify: `engine/include/strata/kernels/kv_stream.hpp:30-45,95-105`
- Modify: `engine/src/kernels/cuda/kv_q8.cu` (CUDA `kv_append_q8_kernel` host write address calculation)
- Test: `engine/src/kernels/kv_q8_parity.cpp` (add write-ring wrap-around test case)

**Interfaces:**
- Consumes: Existing `KvHostPools` and `kv_append_q8_step` / `kv_append_q8_steps`.
- Produces:
  - `KvHostPools::host_ring_mask` (`uint32_t`, default `0`; when non-zero, `k_q`/`v_q` host writes use `host_block = block & host.host_ring_mask` while `k_scale`/`v_scale` host writes remain at identity `block`).
  - `KvResolveGroups::ssd[kKvResolveMaxGroups]` (`struct KvSsdTier*`, default `nullptr`).

- [ ] **Step 1: Add failing write-ring test case in `engine/src/kernels/kv_q8_parity.cpp`**

Add a test function `test_kv_q8_write_ring()` inside `kv_q8_parity.cpp` that sets `host.host_ring_mask = 15` (16-block ring), appends tokens at `pos = 0..80` (wrapping the ring at block 16), and asserts:
- `host.k_q` / `host.v_q` at slot `(block & 15)` match the reference quantized values for block `16..20`,
- `host.k_scale` / `host.v_scale` at identity `block = 0..20` all remain intact without wrap overwrite.

- [ ] **Step 2: Run `kv_q8_parity` to verify failure**

Run: `cmake --build build-strata-cuda --target kv_q8_parity && ./build-strata-cuda/kv_q8_parity`
Expected: FAIL to compile (`host_ring_mask` not a member of `KvHostPools`).

- [ ] **Step 3: Update `kv_stream.hpp` and `kv_q8.cu`**

In `engine/include/strata/kernels/kv_stream.hpp`:
```cpp
struct KvSsdTier;
struct KvHostPools {
    ...
    uint32_t host_ring_mask = 0;  ///< 0: identity block indexing; >0 (power-of-2 - 1): k_q/v_q write-ring mask
    bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr; }
};
```
And in `KvResolveGroups`:
```cpp
    KvSsdTier* ssd[kKvResolveMaxGroups] = {};
```
In `engine/src/kernels/cuda/kv_q8.cu` (CUDA path only; keep `host_ring_mask == 0` branchless via `const int64_t hblk = host.host_ring_mask ? (block & (int64_t) host.host_ring_mask) : block;`):
- Use `hblk` for `host.k_q` and `host.v_q` writes; keep `block` for `host.k_scale` and `host.v_scale` writes.

- [ ] **Step 4: Build and run `kv_q8_parity` and `kv_stream_parity`**

Run: `cmake --build build-strata-cuda --target kv_q8_parity kv_stream_parity && ./build-strata-cuda/kv_q8_parity && ./build-strata-cuda/kv_stream_parity`
Expected: Both PASS with 0 mismatches.

- [ ] **Step 5: Commit**

```bash
git add engine/include/strata/kernels/kv_stream.hpp engine/src/kernels/cuda/kv_q8.cu engine/src/kernels/kv_q8_parity.cpp
git commit -m "[Engine] add write-ring block masking to KvHostPools and kv_append_q8"
```

---

### Task 3: Shared RAM L2, 4-Shard Worker & CUDA-Graph 3-Tier Resolver (`KvSsdTier`)

**Files:**
- Create: `engine/include/strata/kernels/kv_ssd_tier.hpp`
- Create: `engine/src/kernels/cuda/kv_ssd_tier.cu`
- Create: `engine/src/kernels/kv_ssd_tier_stub.cpp`
- Test: `engine/src/kernels/kv_ssd_tier_parity.cpp`
- Modify: `engine/cmake/strata_gpu_engine.cmake` (add `kv_ssd_tier.cu` on CUDA, `kv_ssd_tier_stub.cpp` on HIP/SYCL, and `kv_ssd_tier_parity` test)
- Modify: `engine/src/q4lite/CMakeLists.txt` (add `kv_ssd_tier.cu` on CUDA)
- Modify: `engine/src/q4lite/sycl/port/CMakeLists.txt` (add `kv_ssd_tier_stub.cpp` on SYCL)

**Interfaces:**
- Consumes: `strata::platform::KvSsdStore`, `KvStreamMap`, `KvHostPools`, `QsaAttnPools`, `QsaShapes`, `KvResolveGroups`.
- Produces:
  ```cpp
  namespace strata::kernels {
  inline constexpr uint32_t kKvSsdWriteRingBlocks = 4096;
  inline constexpr uint32_t kKvSsdWriteRingMask   = kKvSsdWriteRingBlocks - 1;

  struct KvSsdCounters {
      uint64_t vram_hits = 0, ring_hits = 0, ram_l2_hits = 0, ssd_misses = 0;
      uint64_t ssd_read_bytes = 0, ssd_write_bytes = 0, ssd_wait_us = 0;
      uint64_t fast_path_skips = 0, io_errors = 0;
  };

  struct KvSsdConfig {
      uint64_t ram_l2_mib = 2048;
      std::string ssd_dir;
  };

  /// Process-wide shared RAM L2 pool + 4-shard worker lifecycle
  bool kv_ssd_global_init(const KvSsdConfig& cfg, std::string& err);
  void kv_ssd_global_shutdown();
  uint64_t kv_ssd_global_ram_bytes();
  KvSsdCounters kv_ssd_global_counters();

  /// Per-layer/slot 3-tier state
  struct KvSsdTier;
  KvSsdTier* kv_ssd_tier_create(int64_t n_blocks, int64_t n_vram_slots, const QsaShapes& s,
                                KvHostPools& out_host_ring_and_scales, std::string& err);
  void kv_ssd_tier_destroy(KvSsdTier* t);
  void kv_ssd_tier_reset(KvSsdTier* t, void* stream);

  /// Capturable 3-tier resolve (solo & multi-slot grouped)
  void kv_ssd_resolve(KvSsdTier* t, const KvStreamMap& m, const QsaAttnPools& slots,
                      const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                      const QsaShapes& s, void* stream);
  void kv_ssd_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps,
                             int64_t cap, const QsaShapes& s, void* stream);

  /// Write-ring flush & prefill staging / unstaging
  bool kv_ssd_flush_committed(KvSsdTier* t, int64_t committed_blocks, std::string& err);
  bool kv_ssd_stage_from_tier(KvSsdTier* t, const QsaAttnPools& stage, int64_t n_blocks,
                              const QsaShapes& s, void* stream, std::string& err);
  bool kv_ssd_unstage_to_tier(KvSsdTier* t, const QsaAttnPools& stage, int64_t b0, int64_t b1,
                              const QsaShapes& s, void* stream, std::string& err);

  /// Snapshot helpers (L2 + SSD transparent read/write)
  bool kv_ssd_read_blocks(KvSsdTier* t, int64_t b0, int64_t b1, void* dst_codes, std::string& err);
  bool kv_ssd_write_blocks(KvSsdTier* t, int64_t b0, int64_t b1, const void* src_codes, std::string& err);
  }
  ```

- [ ] **Step 1: Write the failing CUDA parity test (`engine/src/kernels/kv_ssd_tier_parity.cpp`)**

Create `engine/src/kernels/kv_ssd_tier_parity.cpp` testing:
1. Initialize `kv_ssd_global_init({.ram_l2_mib = 64})` (small L2 to force SSD evictions & reads).
2. Create 2 `KvSsdTier` instances (simulating 2 concurrent slots) with `n_blocks = 8192`, `n_vram_slots = 640`, `QsaShapes{n_head_kv=2, head_dim=256, page_size=4}`.
3. Populate reference full-VRAM INT8 K/V + scales and populate both tiers via `kv_ssd_unstage_to_tier` (warming L2 + spilling tail to SSD).
4. Capture a CUDA graph containing `kv_ssd_resolve` (solo) and a second graph containing `kv_ssd_resolve_groups` (2-slot batch).
5. Replay each graph **150 times** with rotating selection IDs covering:
   - 100% VRAM-hot steps (verify `fast_path_skips > 0`),
   - Unflushed write-ring tail hits (verify `ring_hits > 0`),
   - RAM L2 hits (verify `ram_l2_hits > 0`),
   - Cold SSD fetches (verify `ssd_misses > 0`).
6. After every replay, compare resolved VRAM slot bytes + scales against the full-VRAM reference: assert **0 bitwise mismatches**, `io_errors == 0`, and Lazy Spill-Over `ssd_write_bytes <= total_unique_blocks * 4096`.
7. Test `kv_ssd_read_blocks` / `kv_ssd_write_blocks` round-trip (snapshot path) and assert 0 mismatches.

- [ ] **Step 2: Wire CMake targets and verify test fails to build**

Add `kv_ssd_tier.cu` (CUDA) / `kv_ssd_tier_stub.cpp` (non-CUDA) and `kv_ssd_tier_parity` in `engine/cmake/strata_gpu_engine.cmake`.
Run: `cmake --build build-strata-cuda --target kv_ssd_tier_parity`
Expected: FAIL (missing `kv_ssd_tier.hpp` / `kv_ssd_tier.cu`).

- [ ] **Step 3: Implement `kv_ssd_tier.hpp`, `kv_ssd_tier.cu`, and `kv_ssd_tier_stub.cpp`**

Implement in `engine/src/kernels/cuda/kv_ssd_tier.cu`:
- `KvSsdSharedL2`: single `cudaHostAlloc(..., cudaHostAllocMapped)` arena of `ram_l2_mib << 20` bytes, slot metadata array (`owner_tier`, `block_id`, `ref_bit`, `dirty`, `pin_count`), CLOCK eviction hand, batched 64 KiB Lazy Spill-Over flush to the owning tier's `KvSsdStore`.
- `KvSsdSharedWorker`: 4-thread pool (`shard = tier_id & 3`), adaptive spin-then-sleep polling on registered doorbells, sorted contiguous run-length coalesced `KvSsdStore::read_batch` into registered staging buffer, and non-blocking 2-phase promotion (`ack_seq` -> async L2 insert -> `promote_seq`).
- `kv_ssd_resolve_plan_kernel`: 1 block of 1,024 threads per group; checks `page_table[b]` (Tier 0 VRAM hit), then `b >= dev_ctl->ring_base_block` (`from_ring` write-ring hit), then `l2_table[b] >= 0` (RAM L2 hit), else `ssd_miss_list`. Writes `dev_ctl` counts in VRAM.
- `kv_ssd_doorbell_kernel` + `kv_ssd_copy_kernel`:
  - Zero-PCIe fast path: if `dev_ctl->ssd_miss_count == 0 && dev_ctl->ram_hit_count == 0`, return immediately with zero PCIe reads / zero `__threadfence_system()`.
  - If `ssd_miss_count > 0`, publish `req_seq`, `__threadfence_system()`, spin with `__nanosleep(64)` until `done_seq == req_seq` (or error status).
  - Copy `ram_hit_list` (from pinned write-ring or `KvSsdSharedL2`) and `ssd_miss_list` (from staging) + pinned `k_scale`/`v_scale` into VRAM slots, then publish `ack_seq = req_seq`.
- `kv_ssd_flush_committed`, `kv_ssd_stage_from_tier`, `kv_ssd_unstage_to_tier`, `kv_ssd_read_blocks`, `kv_ssd_write_blocks`.
- Implement `engine/src/kernels/kv_ssd_tier_stub.cpp` returning `false` with `"--kv-ssd is currently supported on CUDA only"` for HIP/SYCL/CPU builds.

- [ ] **Step 4: Build and run `kv_ssd_tier_parity` and CPU check**

Run: `cmake --build build-strata-cuda --target kv_ssd_tier_parity && ./build-strata-cuda/kv_ssd_tier_parity`
Expected: PASS (150 solo + 150 grouped replays, 0 bitwise mismatches, `fast_path_skips > 0`, `ssd_misses > 0`, `io_errors == 0`).

- [ ] **Step 5: Commit**

```bash
git add engine/include/strata/kernels/kv_ssd_tier.hpp engine/src/kernels/cuda/kv_ssd_tier.cu engine/src/kernels/kv_ssd_tier_stub.cpp engine/src/kernels/kv_ssd_tier_parity.cpp engine/cmake/strata_gpu_engine.cmake engine/src/q4lite/CMakeLists.txt engine/src/q4lite/sycl/port/CMakeLists.txt
git commit -m "[Engine] add 3-tier KvSsdTier CUDA-graph resolver, shared RAM L2 and 4-shard worker"
```

---

## Phase 2: `strata` Main Engine & `terminal/` Integration

### Task 4: `QsaState` & Layer Lifecycle Integration

**Files:**
- Modify: `engine/include/strata/core/layer.hpp:235-255,310-335`
- Modify: `engine/src/core/layer.cpp:585-620,885-985,1035-1065`

**Interfaces:**
- Consumes: `strata::kernels::kv_ssd_tier_create`, `kv_ssd_tier_destroy`, `kv_ssd_tier_reset`, `kv_ssd_resolve`, `kv_ssd_global_init`.
- Produces:
  ```cpp
  namespace strata::core {
  void qsa_set_kv_ssd(bool enabled, uint64_t ram_mib, const std::string& dir);
  bool qsa_kv_ssd();
  uint64_t qsa_kv_ssd_ram_mib();
  std::string qsa_kv_ssd_dir();
  }
  ```
  and `QsaState::ssd_tier` (`strata::kernels::KvSsdTier*`, null when `--kv-ssd` is off).

- [ ] **Step 1: Add `qsa_set_kv_ssd` / `QsaState::ssd_tier` declarations in `layer.hpp`**

Add `strata::kernels::KvSsdTier* ssd_tier = nullptr;` right after `st.map` in `QsaState`, and declare `qsa_set_kv_ssd`, `qsa_kv_ssd`, `qsa_kv_ssd_ram_mib`, `qsa_kv_ssd_dir`.

- [ ] **Step 2: Wire `qsa_state_init`, `qsa_state_free`, `qsa_state_reset`, and `qsa_layer_step` in `layer.cpp`**

- In `qsa_state_init`: when `p.mode == 1 && qsa_kv_ssd()`:
  - Require `st.kv_int8 && !st.kv_q4 && !st.kv_hybrid` (fail fast otherwise).
  - Call `kv_ssd_global_init({qsa_kv_ssd_ram_mib(), qsa_kv_ssd_dir()}, err)` once.
  - Call `st.ssd_tier = kv_ssd_tier_create(pages, p.slots, s, st.host, err)`.
  - Account only the per-layer pinned scales + 4,096-block write-ring in `g_kv_host_bytes` (NOT full-context `k_q`/`v_q`).
- In `qsa_state_free`: call `kv_ssd_tier_destroy(st.ssd_tier); st.ssd_tier = nullptr;`.
- In `qsa_state_reset`: if `st.ssd_tier`, call `kv_ssd_tier_reset(st.ssd_tier, stream)`.
- In `qsa_layer_step` (around line 1046):
  ```cpp
  if (st.ssd_tier != nullptr)
      strata::kernels::kv_ssd_resolve(st.ssd_tier, st.map, qsa_attn_pools(st), ids, steps, n_q, cap, s, stream);
  else
      strata::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap, s, stream);
  ```

- [ ] **Step 3: Build `strata` target to verify compilation**

Run: `cmake --build build-strata-cuda --target strata`
Expected: Clean build with 0 errors.

- [ ] **Step 4: Commit**

```bash
git add engine/include/strata/core/layer.hpp engine/src/core/layer.cpp
git commit -m "[Engine] wire KvSsdTier lifecycle and solo resolve into QsaState"
```

---

### Task 5: Multi-Slot `verify.cpp` & Prefill Warmup (`prefill.cpp`)

**Files:**
- Modify: `engine/src/core/verify.cpp:3055-3080` (and commit site where `pos` advances)
- Modify: `engine/src/prefill/prefill.cpp:4900-4915,5745-5805,10215-10265`

**Interfaces:**
- Consumes: `KvResolveGroups::ssd[]`, `kv_ssd_resolve_groups`, `kv_ssd_flush_committed`, `kv_ssd_stage_from_tier`, `kv_ssd_unstage_to_tier`.
- Produces: Multi-slot batched SSD resolve and prefill L2 warmup + Lazy Spill-Over for `strata`.

- [ ] **Step 1: Wire `KvResolveGroups::ssd[]` and commit flush in `verify.cpp`**

- When populating `KvResolveGroups rg`, copy `rg.ssd[rg.ng] = st.ssd_tier;`.
- At line 3068:
  ```cpp
  if (rg.ng > 0) {
      bool any_ssd = false;
      for (int i = 0; i < rg.ng; ++i) any_ssd |= (rg.ssd[i] != nullptr);
      if (any_ssd)
          strata::kernels::kv_ssd_resolve_groups(rg, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_, s, cs);
      else
          strata::kernels::kv_stream_resolve_groups(rg, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, cap_, s, cs);
  }
  ```
- At step commit (after accepted tokens advance `slot.pos`), for every QSA layer with `st.ssd_tier != nullptr`, call `kv_ssd_flush_committed(st.ssd_tier, (slot.pos) / s.page_size, err)`.

- [ ] **Step 2: Wire `kv_ssd_stage_from_tier` / `kv_ssd_unstage_to_tier` in `prefill.cpp`**

At lines 4907, 5750, 5795, 10218, 10256 in `engine/src/prefill/prefill.cpp`:
- Replace direct `kv_stage_from_host` with `if (st.ssd_tier) kv_ssd_stage_from_tier(st.ssd_tier, pools, n_blocks, s, cs, err); else kv_stage_from_host(...)`.
- Replace direct `kv_unstage_to_host` with `if (st.ssd_tier) kv_ssd_unstage_to_tier(st.ssd_tier, pools, b0, b1, s, cs, err); else kv_unstage_to_host(...)`.
- Ensure when `st.ssd_tier != nullptr`, `host_by_dma` is forced `true` so prefill kernels never try to write directly to full-context host pointers (they write to the VRAM staging pool and unstage into L2/SSD).

- [ ] **Step 3: Build `strata` and run `kv_host_dma_parity`**

Run: `cmake --build build-strata-cuda --target strata kv_host_dma_parity && ./build-strata-cuda/kv_host_dma_parity`
Expected: Clean build, `kv_host_dma_parity` PASS.

- [ ] **Step 4: Commit**

```bash
git add engine/src/core/verify.cpp engine/src/prefill/prefill.cpp
git commit -m "[Engine] wire KvSsdTier into multi-slot verify and prefill L2 warmup"
```

---

### Task 6: Conversation Snapshots Integration (`save`, `restore`, `restore_prefix`, `swap`)

**Files:**
- Modify: `engine/src/core/conversation_snapshot.cpp` (host KV read/write helpers around `st.host.k_q` / `st.host.v_q`)
- Modify: `engine/src/core/conversation_state.cpp` (if any direct `st.host` copy paths exist)
- Test: `engine/src/core/conversation_snapshot_test.cpp`

**Interfaces:**
- Consumes: `kv_ssd_flush_committed`, `kv_ssd_read_blocks`, `kv_ssd_write_blocks`, `kv_ssd_tier_reset`.
- Produces: Lossless conversation snapshot save/restore/prefix-restore/swap for `--kv-ssd` sessions, binary-compatible with standard INT8 snapshots.

- [ ] **Step 1: Inspect direct `st.host` accesses in `conversation_snapshot.cpp` and `conversation_state.cpp`**

Run: `rg -n "\.host\.|kv_ring_restore|kv_stream_reset" engine/src/core/conversation_snapshot.cpp engine/src/core/conversation_state.cpp`

- [ ] **Step 2: Route `st.ssd_tier != nullptr` in save/restore/swap**

- **Save:** Call `kv_ssd_flush_committed(st.ssd_tier, active_blocks, err)` first, then read `[0, active_blocks)` codes via `kv_ssd_read_blocks(st.ssd_tier, 0, active_blocks, dst_codes, err)` and copy pinned `st.host.k_scale`/`st.host.v_scale` as before.
- **Restore / Prefix-Restore / Swap:** Write `[0, restore_blocks)` codes via `kv_ssd_write_blocks(st.ssd_tier, 0, restore_blocks, src_codes, err)`, restore pinned scales, and call `kv_stream_reset(st.map, stream)` + `kv_ssd_tier_reset` (preserving newly written L2/SSD blocks, resetting VRAM residency & ring head).

- [ ] **Step 3: Run `conversation_snapshot_test` and `conversation_validation_test`**

Run: `cmake --build engine/build/cpu-check --target conversation_snapshot_test conversation_validation_test && ctest --test-dir engine/build/cpu-check -R "conversation_(snapshot|validation)_test" --output-on-failure`
Expected: 100% PASS.

- [ ] **Step 4: Commit**

```bash
git add engine/src/core/conversation_snapshot.cpp engine/src/core/conversation_state.cpp
git commit -m "[Engine] support conversation snapshots with KvSsdTier"
```

---

### Task 7: `strata` CLI Flags, Fail-Fast Validation, RAM Budget & Telemetry

**Files:**
- Modify: `engine/src/program/generate.cpp` (options struct ~line 850, help ~line 1280, arg parsing ~line 4112, validation ~line 5453, budget ~line 7750/17185, telemetry ~line 25542)

**Interfaces:**
- Consumes: `strata::core::qsa_set_kv_ssd`, `strata::kernels::kv_ssd_global_counters`, `strata::kernels::kv_ssd_global_ram_bytes`, `strata::kernels::kv_ssd_global_shutdown`.
- Produces: CLI flags `--kv-ssd`, `--kv-ram-mib N`, `--kv-ssd-dir DIR` in `strata`.

- [ ] **Step 1: Add CLI options, help text, and strict validation in `generate.cpp`**

- Add to options struct:
  ```cpp
  bool kv_ssd = false;
  uint64_t kv_ram_mib = 2048;
  std::string kv_ssd_dir;
  ```
- Parse `--kv-ssd`, `--kv-ram-mib`, `--kv-ssd-dir`.
- Validation before model/session allocation:
  - If `o.kv_ssd`:
    - Require `o.kv_int8 && !o.kv_q4 && !o.kv_hybrid` (and not fp8/fp16); otherwise print `strata generate: --kv-ssd requires --kv int8\n` and return non-zero.
    - Require `o.kv_ram_mib >= 64`; otherwise print `strata generate: --kv-ram-mib must be >= 64\n` and return non-zero.
    - If `o.kv_resident == 0`, set `o.kv_resident = 20480`.
    - Call `strata::core::qsa_set_kv_ssd(true, o.kv_ram_mib, o.kv_ssd_dir)`.
- Update startup `INFO` line and `M.budget(...)` to report `kv_ssd=1 kv_ram_mib=...`.
- Update 10-second / end-of-request telemetry block (around line 25542) to log `KvSsdCounters` (`vram_hits`, `ring_hits`, `ram_l2_hits`, `ssd_misses`, `ssd_wait_ms`, `ssd_write_mib`).
- Call `strata::kernels::kv_ssd_global_shutdown()` on clean exit.

- [ ] **Step 2: Build `strata` and smoke-test CLI validation**

Run:
```bash
cmake --build build-strata-cuda --target strata
./build-strata-cuda/strata --version
./build-strata-cuda/strata --kv fp16 --kv-ssd --help
```
Expected: `--version` succeeds; invalid `--kv fp16 --kv-ssd` fails fast with `--kv-ssd requires --kv int8`.

- [ ] **Step 3: Commit**

```bash
git add engine/src/program/generate.cpp
git commit -m "[Engine] add --kv-ssd, --kv-ram-mib, and --kv-ssd-dir CLI flags and telemetry"
```

---

### Task 8: `terminal/` CLI, Server Status, Web UI & Settings Register

**Files:**
- Modify: `terminal/strata_cli/launch/params.py` (near `--kv-resident`, line 37)
- Modify: `terminal/strata_cli/launch/cmd.py` (near `--kv`, line 142)
- Modify: `terminal/strata_cli/launch/settings.py`
- Modify: `terminal/strata_cli/launch/runner.py`
- Modify: `terminal/serve/server_parts/engines.py`
- Modify: `terminal/serve/web/app.js` (near line 845)
- Modify: `terminal/data/settings-register.json`
- Test: `terminal/tests/terminal/test_kv_ssd_cli.py` (Create)

**Interfaces:**
- Consumes: `strata` and `strata-q4-lite` flags `--kv-ssd`, `--kv-ram-mib`, `--kv-ssd-dir`.
- Produces: Opt-in `strata launch --kv-ssd [--kv-ram-mib N] [--kv-ssd-dir DIR]` passthrough, status JSON fields, web UI display, and unit test coverage.

- [ ] **Step 1: Write failing unit test (`terminal/tests/terminal/test_kv_ssd_cli.py`)**

```python
import unittest
from strata_cli.launch import cmd as launch_cmd


class TestKvSsdCli(unittest.TestCase):
    def test_kv_ssd_flags_parsed(self):
        parser = launch_cmd.build_parser()
        ns = parser.parse_args(["--kv", "int8", "--kv-ssd", "--kv-ram-mib", "1024", "--kv-ssd-dir", "/tmp/kv"])
        self.assertTrue(ns.kv_ssd)
        self.assertEqual(ns.kv_ram_mib, 1024)
        self.assertEqual(ns.kv_ssd_dir, "/tmp/kv")

    def test_kv_ssd_defaults_off(self):
        parser = launch_cmd.build_parser()
        ns = parser.parse_args([])
        self.assertFalse(ns.kv_ssd)
        self.assertIsNone(ns.kv_ram_mib)
        self.assertIsNone(ns.kv_ssd_dir)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest terminal/tests/terminal/test_kv_ssd_cli.py`
Expected: FAIL (unrecognized arguments `--kv-ssd`).

- [ ] **Step 3: Implement `terminal/` CLI, server status, UI, and settings-register updates**

- Add `--kv-ssd` (`action="store_true"`), `--kv-ram-mib` (`type=int`), `--kv-ssd-dir` (`type=str`) to `cmd.py`, `params.py`, `settings.py`, and passthrough in `runner.py` (strictly when `s.kv_ssd` is True; refuse non-int8 `--kv` cleanly).
- Parse `--kv-ssd` / `--kv-ram-mib` in `terminal/serve/server_parts/engines.py` for status reporting and show in `terminal/serve/web/app.js` alongside KV cache summary.
- Register the 3 new flags in `terminal/data/settings-register.json`.

- [ ] **Step 4: Run `test_kv_ssd_cli.py` and full `python tools/check`**

Run:
```bash
python -m unittest terminal/tests/terminal/test_kv_ssd_cli.py
python tools/check
```
Expected: All checks PASS (no golden snapshot regressions).

- [ ] **Step 5: Commit**

```bash
git add terminal/strata_cli/launch/params.py terminal/strata_cli/launch/cmd.py terminal/strata_cli/launch/settings.py terminal/strata_cli/launch/runner.py terminal/serve/server_parts/engines.py terminal/serve/web/app.js terminal/data/settings-register.json terminal/tests/terminal/test_kv_ssd_cli.py
git commit -m "[TUI] add opt-in --kv-ssd, --kv-ram-mib, and --kv-ssd-dir CLI and status support"
```

---

## Phase 3: `strata-q4-lite` Dedicated Binary Integration

### Task 9: `strata-q4-lite` `AttnState`, Decode/Prefill/Batch, Snapshots & CLI

**Files:**
- Modify: `engine/src/q4lite/q4_attn.hpp` (`AttnState`, `AttnOptions`)
- Modify: `engine/src/q4lite/q4_attn.cu` (allocation, `attn_decode_dev`, `attn_window_dev`, `attn_window_tree_dev`, `attn_decode_batch_slots`, `attn_run` prefill)
- Modify: `engine/src/q4lite/q4_main.cpp` (CLI flags `--kv-ssd`, `--kv-ram-mib`, `--kv-ssd-dir`, `--kv-resident`)
- Modify: `engine/src/q4lite/q4_serve.hpp` & `engine/src/q4lite/q4_serve_batch.hpp` (multi-slot flush & snapshot save/restore via `KvSsdTier`)
- Test: `engine/src/q4lite/q4_kv_ssd_parity.cpp` (Create & register in `engine/src/q4lite/CMakeLists.txt`)

**Interfaces:**
- Consumes: Shared `strata::kernels::KvSsdTier`, `kv_ssd_global_init`, `kv_ssd_tier_create`, `kv_ssd_resolve`, `kv_ssd_resolve_groups`, `kv_ssd_flush_committed`, `kv_ssd_stage_from_tier`, `kv_ssd_unstage_to_tier`, `kv_ssd_read_blocks`, `kv_ssd_write_blocks`.
- Produces: Opt-in `--kv-ssd` support in `strata-q4-lite` with byte-identical default/`KvElastic` paths.

- [ ] **Step 1: Extend `AttnState` and `q4_attn.cu` with optional `KvSsdTier`**

- In `q4_attn.hpp`: add `strata::kernels::KvStreamMap kv_map;`, `strata::kernels::KvHostPools kv_host;`, `strata::kernels::KvSsdTier* ssd_tier = nullptr;`, `int kv_resident_pages = 0;` to `AttnState`.
- Add `attn_set_kv_ssd(bool enabled, int resident_cells, uint64_t ram_mib, const std::string& dir)`.
- In `q4_attn.cu`:
  - When `kv_ssd` is active (`g_kv_fmt == kKvInt8` required): allocate `kv_resident_pages` VRAM slots (instead of full `max_ctx` VMM pools), initialize `st.kv_map`, and create `st.ssd_tier` + `st.kv_host`.
  - Pass `st.ssd_tier ? &st.kv_host : nullptr` into `K::kv_append_q8_step` / `K::kv_append_q8_steps`.
  - After top-K selection in `attn_decode_dev`, `attn_window_dev`, `attn_window_tree_dev`: if `st.ssd_tier`, call `K::kv_ssd_resolve(...)`.
  - In `attn_decode_batch_slots`: build `K::KvResolveGroups` for slots with `ssd_tier != nullptr` and call `K::kv_ssd_resolve_groups(...)`.
  - In `attn_run` (prefill): stage/unstage through `K::kv_ssd_stage_from_tier` / `K::kv_ssd_unstage_to_tier`.

- [ ] **Step 2: Wire CLI flags and multi-slot snapshots in `q4_main.cpp`, `q4_serve.hpp`, `q4_serve_batch.hpp`**

- Parse `--kv-ssd`, `--kv-ram-mib`, `--kv-ssd-dir`, `--kv-resident` in `q4_main.cpp`.
- Fail fast if `--kv-ssd` is set without `--kv int8`.
- Flush committed blocks on decode step commit and route session snapshot save/restore through `kv_ssd_read_blocks` / `kv_ssd_write_blocks`.

- [ ] **Step 3: Write and run `q4_kv_ssd_parity` + build `strata-q4-lite`**

Create `engine/src/q4lite/q4_kv_ssd_parity.cpp` comparing `attn_run` + `attn_decode_dev` + `attn_decode_batch_slots` output tensors with `kv_ssd=true` vs full-VRAM `kv_ssd=false` (`--kv int8`), asserting 0 bitwise divergence.
Run:
```bash
cmake --build build-strata-cuda --target strata-q4-lite q4_kv_ssd_parity
./build-strata-cuda/q4_kv_ssd_parity
./build-strata-cuda/strata-q4-lite --version
```
Expected: Clean build, `q4_kv_ssd_parity` PASS, `--version` succeeds.

- [ ] **Step 4: Run full project check (`python tools/check`) and commit**

```bash
python tools/check
git add engine/src/q4lite/q4_attn.hpp engine/src/q4lite/q4_attn.cu engine/src/q4lite/q4_main.cpp engine/src/q4lite/q4_serve.hpp engine/src/q4lite/q4_serve_batch.hpp engine/src/q4lite/q4_kv_ssd_parity.cpp engine/src/q4lite/CMakeLists.txt
git commit -m "[Engine] add --kv-ssd 3-tier SSD KV cache support to strata-q4-lite"
```
