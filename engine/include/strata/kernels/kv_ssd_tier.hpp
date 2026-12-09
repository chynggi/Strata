// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
// Design informed by:
// - MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI)
// - Basalt PR #1820 (MIT, Copyright (c) 2026 Jesus Gulfo / polackangry)
//
// include/strata/kernels/kv_ssd_tier.hpp - Opt-in 3-tier KV cache (VRAM + Shared RAM L2 + NVMe SSD)
// with CUDA-graph-capturable resolver, 4-shard CPU I/O worker, and Lazy Spill-Over.

#pragma once

#include "strata/kernels/kv_stream.hpp"

#include <cstdint>
#include <string>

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

/// Process-wide shared RAM L2 pool + 4-shard worker lifecycle.
bool kv_ssd_global_init(const KvSsdConfig& cfg, std::string& err);
void kv_ssd_global_shutdown();
uint64_t kv_ssd_global_ram_bytes();
KvSsdCounters kv_ssd_global_counters();

/// Per-layer/slot 3-tier state.
struct KvSsdTier;
KvSsdTier* kv_ssd_tier_create(int64_t n_blocks, int64_t n_vram_slots, const QsaShapes& s,
                              KvHostPools& out_host_ring_and_scales, std::string& err);
void kv_ssd_tier_destroy(KvSsdTier* t);
void kv_ssd_tier_reset(KvSsdTier* t, void* stream);

/// Per-tier host pinned bytes (scales + write-ring, excluding shared L2).
uint64_t kv_ssd_tier_host_bytes(const KvSsdTier* t);

/// Capturable 3-tier resolve (solo & multi-slot grouped).
void kv_ssd_resolve(KvSsdTier* t, const KvStreamMap& m, const QsaAttnPools& slots,
                    const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                    const QsaShapes& s, void* stream);
void kv_ssd_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, void* stream);

/// Write-ring flush & prefill staging / unstaging.
bool kv_ssd_flush_committed(KvSsdTier* t, int64_t committed_blocks, std::string& err);
bool kv_ssd_stage_from_tier(KvSsdTier* t, const QsaAttnPools& stage, int64_t n_blocks,
                            const QsaShapes& s, void* stream, std::string& err);
bool kv_ssd_unstage_to_tier(KvSsdTier* t, const QsaAttnPools& stage, int64_t b0, int64_t b1,
                            const QsaShapes& s, void* stream, std::string& err,
                            bool tail_partial = false);

/// Snapshot helpers (L2 + SSD transparent read/write).
/// dst_codes / src_codes layout: contiguous per-block packed [K_block (half) | V_block (half)] of
/// (b1 - b0) * block_code_bytes.
bool kv_ssd_read_blocks(KvSsdTier* t, int64_t b0, int64_t b1, void* dst_codes, std::string& err);
bool kv_ssd_write_blocks(KvSsdTier* t, int64_t b0, int64_t b1, const void* src_codes, std::string& err);

}  // namespace strata::kernels
