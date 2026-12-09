// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
// Design informed by:
// - MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI)
// - Basalt PR #1820 (MIT, Copyright (c) 2026 Jesus Gulfo / polackangry)
//
// src/kernels/kv_ssd_tier_parity.cpp - 3-tier KvSsdTier (VRAM + Shared RAM L2 + NVMe SSD) parity test
// against a full-VRAM INT8 reference pool, with CUDA graph capture & replay (150 solo + 150 grouped).

#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_ssd_tier.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_ssd_tier_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

struct Int8Pool {
    int8_t* k_q = nullptr;
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;

    void alloc(int64_t pages, const k::QsaShapes& s) {
        const size_t rows = (size_t) pages * (size_t) s.n_head_kv * (size_t) s.page_size;
        const size_t groups = (size_t) (s.head_dim / k::KV_Q8_GROUP);
        k_q = dalloc<int8_t>(rows * (size_t) s.head_dim);
        v_q = dalloc<int8_t>(rows * (size_t) s.head_dim);
        k_scale = dalloc<uint16_t>(rows * groups);
        v_scale = dalloc<uint16_t>(rows * groups);
    }

    void free() {
        if (k_q) cudaFree(k_q);
        if (v_q) cudaFree(v_q);
        if (k_scale) cudaFree(k_scale);
        if (v_scale) cudaFree(v_scale);
        k_q = v_q = nullptr;
        k_scale = v_scale = nullptr;
    }

    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_q = k_q;
        a.v_q = v_q;
        a.k_scale = k_scale;
        a.v_scale = v_scale;
        a.page_table = table;
        return a;
    }
};

k::KvStreamMap alloc_map(int64_t n_blocks, int64_t n_slots) {
    k::KvStreamMap m;
    m.page_table = dalloc<int32_t>((size_t) n_blocks);
    m.slot_block = dalloc<int32_t>((size_t) n_slots);
    m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
    m.slot_ref = dalloc<int32_t>((size_t) n_slots);
    m.miss_block = dalloc<int32_t>((size_t) n_slots);
    m.miss_slot = dalloc<int32_t>((size_t) n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);
    return m;
}

void free_map(k::KvStreamMap& m) {
    if (m.page_table) cudaFree(m.page_table);
    if (m.slot_block) cudaFree(m.slot_block);
    if (m.slot_stamp) cudaFree(m.slot_stamp);
    if (m.slot_ref) cudaFree(m.slot_ref);
    if (m.miss_block) cudaFree(m.miss_block);
    if (m.miss_slot) cudaFree(m.miss_slot);
    if (m.ctl) cudaFree(m.ctl);
    m = {};
}

std::vector<int32_t> make_selection(int64_t b_lo, int64_t b_hi, int64_t max_blocks, int64_t cap, std::mt19937& rng) {
    std::set<int64_t> blks;
    const int64_t avail = b_hi - b_lo;
    const int64_t want = std::min<int64_t>(max_blocks, std::min<int64_t>(avail, cap / 4));
    std::uniform_int_distribution<int64_t> dist(b_lo, b_hi - 1);
    while ((int64_t) blks.size() < want) {
        blks.insert(dist(rng));
    }
    std::vector<int32_t> ids;
    ids.reserve((size_t) (want * 4));
    for (int64_t b : blks) {
        for (int i = 0; i < 4; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    return ids;
}

bool verify_map(const k::KvStreamMap& m) {
    std::vector<int32_t> pt((size_t) m.n_blocks), sb((size_t) m.n_slots);
    ck(cudaMemcpy(pt.data(), m.page_table, (size_t) m.n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
    ck(cudaMemcpy(sb.data(), m.slot_block, (size_t) m.n_slots * 4, cudaMemcpyDeviceToHost), "sb");
    for (int64_t b = 0; b < m.n_blocks; ++b) {
        if (pt[b] < -1 || pt[b] >= m.n_slots || (pt[b] >= 0 && sb[pt[b]] != b)) {
            std::fprintf(stderr, "  map broken at block %lld (pt=%d)\n", (long long) b, pt[b]);
            return false;
        }
    }
    for (int64_t sl = 0; sl < m.n_slots; ++sl) {
        if (sb[sl] >= 0 && pt[sb[sl]] != sl) {
            std::fprintf(stderr, "  slot %lld -> block %d not inverted\n", (long long) sl, sb[sl]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    std::printf("kv_ssd_tier_parity: 3-tier KvSsdTier vs full-VRAM INT8 (CUDA graph replay)\n");

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("  no CUDA device found, skipping\n");
        return 77;
    }

    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const int64_t half_code_bytes = s.n_head_kv * s.page_size * s.head_dim;
    const int64_t block_code_bytes = 2 * half_code_bytes;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    // 2 MiB shared RAM L2 = 512 blocks of 4 KiB -> forces heavy L2 eviction & SSD spills.
    k::KvSsdConfig cfg;
    cfg.ram_l2_mib = 2;
    std::string err;
    if (!k::kv_ssd_global_init(cfg, err)) {
        std::fprintf(stderr, "kv_ssd_global_init failed: %s\n", err.c_str());
        return 1;
    }
    if (k::kv_ssd_global_ram_bytes() != (2ull << 20)) {
        std::fprintf(stderr, "unexpected global_ram_bytes: %llu\n", (unsigned long long) k::kv_ssd_global_ram_bytes());
        k::kv_ssd_global_shutdown();
        return 1;
    }

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "streamCreate");

    std::mt19937 rng(20260417);
    std::normal_distribution<float> nd(0.f, 1.f);

    int failures = 0;
    uint64_t total_unique_blocks = 0;

    // =========================================================================
    // Part 1: Solo 3-tier resolve — 150 CUDA graph replays
    // =========================================================================
    {
        const int64_t n_blocks = 2600;
        const int64_t n_tokens = n_blocks * 4;
        const int64_t flushed_target = 2300;   // [0, 2300) flushed to L2/SSD, [2300, 2600) stays in write-ring
        const int64_t n_slots = 1280;          // >= 1024 (RT), < n_blocks -> VRAM evicts constantly
        const int n_q = 1;
        total_unique_blocks += (uint64_t) n_blocks;

        Int8Pool ref, slots;
        ref.alloc(n_blocks, s);
        slots.alloc(n_slots, s);

        int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
        {
            std::vector<int32_t> t((size_t) n_blocks);
            for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
            ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "ident");
        }

        k::KvStreamMap m = alloc_map(n_blocks, n_slots);
        k::KvHostPools host_ring{};
        k::KvSsdTier* tier = k::kv_ssd_tier_create(n_blocks, n_slots, s, host_ring, err);
        if (!tier) {
            std::fprintf(stderr, "solo kv_ssd_tier_create failed: %s\n", err.c_str());
            return 1;
        }
        if (host_ring.host_ring_mask != k::kKvSsdWriteRingMask || !host_ring.k_q || !host_ring.v_q ||
            !host_ring.k_scale || !host_ring.v_scale || k::kv_ssd_tier_host_bytes(tier) == 0) {
            std::fprintf(stderr, "solo host_ring invalid\n");
            return 1;
        }

        // Populate 2,600 blocks (10,400 tokens) into ref and tier write-ring + VRAM
        float* kc = dalloc<float>((size_t) (H * D));
        float* vc = dalloc<float>((size_t) (H * D));
        int32_t* step = dalloc<int32_t>(k::kStepCount);
        std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D));

        // Batch-append 64 tokens per launch for fast test setup
        const int B = 64;
        float* kc_b = dalloc<float>((size_t) (B * H * D));
        float* vc_b = dalloc<float>((size_t) (B * H * D));
        int32_t* st_b = dalloc<int32_t>((size_t) (B * k::kStepCount));
        std::vector<float> hkb((size_t) (B * H * D)), hvb((size_t) (B * H * D));
        std::vector<int32_t> hstb((size_t) (B * k::kStepCount));

        for (int64_t pos = 0; pos < n_tokens; pos += B) {
            const int cnt = (int) std::min<int64_t>(B, n_tokens - pos);
            for (int j = 0; j < cnt; ++j) {
                const int64_t p = pos + j;
                for (int64_t idx = 0; idx < H * D; ++idx) {
                    hkb[(size_t) (j * H * D + idx)] = nd(rng) * ((p % 17 == 0) ? 20.f : 1.f);
                    hvb[(size_t) (j * H * D + idx)] = nd(rng);
                }
                hstb[(size_t) (j * 4 + 0)] = (int32_t) p;
                hstb[(size_t) (j * 4 + 1)] = (int32_t) (p + 1);
                hstb[(size_t) (j * 4 + 2)] = (int32_t) ((p + 1) / 4);
                hstb[(size_t) (j * 4 + 3)] = 0;
            }
            ck(cudaMemcpyAsync(kc_b, hkb.data(), (size_t) (cnt * H * D) * 4, cudaMemcpyHostToDevice, stream), "kc_b");
            ck(cudaMemcpyAsync(vc_b, hvb.data(), (size_t) (cnt * H * D) * 4, cudaMemcpyHostToDevice, stream), "vc_b");
            ck(cudaMemcpyAsync(st_b, hstb.data(), (size_t) (cnt * 4) * 4, cudaMemcpyHostToDevice, stream), "st_b");
            k::kv_append_q8_steps(ref.k_q, ref.v_q, ref.k_scale, ref.v_scale, ident,
                                  st_b, 4, kc_b, vc_b, (int) (H * D), cnt, s, stream, nullptr);
            k::kv_append_q8_steps(slots.k_q, slots.v_q, slots.k_scale, slots.v_scale, m.page_table,
                                  st_b, 4, kc_b, vc_b, (int) (H * D), cnt, s, stream, &host_ring);
        }
        ck(cudaStreamSynchronize(stream), "populate sync");

        // Flush [0, 2300) into L2 (512 slots -> ~1788 blocks spill to SSD, ~512 stay in L2), [2300, 2600) in ring
        if (!k::kv_ssd_flush_committed(tier, flushed_target, err)) {
            std::fprintf(stderr, "kv_ssd_flush_committed failed: %s\n", err.c_str());
            return 1;
        }

        // The write-ring holds kKvSsdWriteRingBlocks blocks: a span that wide would copy slots a later block already
        // overwrote, so the flush must refuse it instead of serving another block's K/V.  The refusal must also leave the
        // watermark alone, or the blocks still in the ring would be lost.  Its own tier: this test moves thousands of blocks.
        {
            k::KvHostPools hr_r{};
            const int64_t guard_blocks = (int64_t) k::kKvSsdWriteRingBlocks + 512;   // room for a status entry per block
            total_unique_blocks += (uint64_t) ((int64_t) k::kKvSsdWriteRingBlocks - 300);   // its flush writes these blocks once
            k::KvSsdTier* tr = k::kv_ssd_tier_create(guard_blocks, n_slots, s, hr_r, err);
            if (!tr) {
                std::fprintf(stderr, "  write-ring guard kv_ssd_tier_create failed: %s\n", err.c_str());
                return 1;
            }
            std::string berr;   // the refusal test writes nothing: a span below the limit is accepted without spilling
            if (k::kv_ssd_flush_committed(tr, (int64_t) k::kKvSsdWriteRingBlocks - 255, berr)) {
                std::fprintf(stderr, "  flush beyond the write-ring was accepted\n");
                ++failures;
            } else if (berr.find("write-ring") == std::string::npos) {
                std::fprintf(stderr, "  flush beyond the write-ring failed for another reason: %s\n", berr.c_str());
                ++failures;
            } else {
                std::printf("  flush beyond the write-ring refused: %s\n", berr.c_str());
            }
            std::string aerr;   // still below the limit, so the tier keeps flushing after a refusal (these blocks spill to SSD)
            if (!k::kv_ssd_flush_committed(tr, (int64_t) k::kKvSsdWriteRingBlocks - 300, aerr)) {
                std::fprintf(stderr, "  the refused flush left the tier unusable: %s\n", aerr.c_str());
                ++failures;
            }
            k::kv_ssd_tier_destroy(tr);
        }

        // The resolver's miss arrays hold n_slots entries.  A selection whose cells fall in more pages than that used to write
        // past miss_block into miss_slot and the control words; a guard array right behind them catches it.
        {
            k::KvHostPools hr_o{};
            const int64_t tiny_slots = 1024;   // the resolver's own floor; the selection below spans more pages than this
            k::KvSsdTier* to = k::kv_ssd_tier_create(n_blocks, tiny_slots, s, hr_o, err);
            if (!to) {
                std::fprintf(stderr, "  miss-bound kv_ssd_tier_create failed: %s\n", err.c_str());
                return 1;
            }
            k::KvStreamMap mo{};   // miss_block, then its own guard array right behind it: an overflow lands in the guard
            const size_t guard_words = 4096;
            const size_t oob_pages = 1100;
            mo.page_table = dalloc<int32_t>((size_t) n_blocks);
            mo.slot_block = dalloc<int32_t>((size_t) tiny_slots);
            mo.slot_stamp = dalloc<int32_t>((size_t) tiny_slots);
            mo.slot_ref = dalloc<int32_t>((size_t) tiny_slots);
            mo.miss_block = dalloc<int32_t>((size_t) (tiny_slots + guard_words));
            mo.miss_slot = dalloc<int32_t>((size_t) tiny_slots);
            mo.ctl = dalloc<int32_t>(k::kKvCtlInts);
            mo.n_blocks = n_blocks;
            mo.n_slots = tiny_slots;
            k::kv_stream_reset(mo, nullptr);
            ck(cudaMemsetAsync(mo.miss_block, 0x5A, (size_t) (tiny_slots + guard_words) * 4, stream), "guard fill");
            // 1100 pages, one cell each, none resident: more misses than the 1024 entries the array has
            std::vector<int32_t> sel((size_t) (oob_pages * 4));
            for (int b = 0; b < (int) oob_pages; ++b)
                for (int j = 0; j < 4; ++j) sel[(size_t) (b * 4 + j)] = b * 4 + j;
            k::kv_stream_reset(mo, stream);   // page_table starts all -1: nothing is resident
            int32_t* o_ids = dalloc<int32_t>((size_t) (oob_pages * 4));
            int32_t* o_steps = dalloc<int32_t>(k::kStepCount);
            ck(cudaMemcpyAsync(o_ids, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice, stream), "oob ids");
            const int32_t ost[4] = {(int32_t) (oob_pages * 4 - 1), (int32_t) (oob_pages * 4), (int32_t) oob_pages,
                                    (int32_t) oob_pages};
            ck(cudaMemcpyAsync(o_steps, ost, sizeof ost, cudaMemcpyHostToDevice, stream), "oob steps");
            Int8Pool po, qo;
            po.alloc(n_blocks, s);
            qo.alloc(tiny_slots, s);
            k::kv_ssd_resolve(to, mo, qo.attn(mo.page_table), o_ids, o_steps, 1, (int) (oob_pages * 4), s, stream);
            ck(cudaStreamSynchronize(stream), "oob sync");
            std::vector<int32_t> guard(guard_words);
            ck(cudaMemcpy(guard.data(), mo.miss_block + tiny_slots, guard.size() * 4, cudaMemcpyDeviceToHost), "guard read");
            int guard_bad = 0;
            for (const int32_t w : guard) if (w != (int32_t) 0x5A5A5A5A) ++guard_bad;
            if (guard_bad != 0) {
                std::fprintf(stderr, "  the resolver wrote %d word(s) past its miss arrays\n", guard_bad);
                ++failures;
            } else {
                std::printf("  resolver miss list stayed inside its %lld entries (%zu pages selected)\n",
                            (long long) tiny_slots, oob_pages);
            }
            ck(cudaFree(o_ids), "free o_ids");
            ck(cudaFree(o_steps), "free o_steps");
            po.free();
            qo.free();
            ck(cudaFree(mo.miss_slot), "free miss_slot");
            mo.miss_slot = nullptr;   // miss_block is one allocation that holds the guard: free it with the map
            free_map(mo);
            k::kv_ssd_tier_destroy(to);
        }

        // The ring is copied from host memory, so a flush must wait for the kernels that wrote it even when they ran on
        // another stream and the caller did not sync.  This runs on its own tier so the replays below see their own state.
        {
            k::KvHostPools hr_x{};
            k::KvSsdTier* tx = k::kv_ssd_tier_create(n_blocks, n_slots, s, hr_x, err);
            if (!tx) {
                std::fprintf(stderr, "  cross-stream kv_ssd_tier_create failed: %s\n", err.c_str());
                return 1;
            }
            cudaStream_t other = nullptr;
            ck(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking), "other_stream");
            float* kc_o = dalloc<float>((size_t) (H * D));
            float* vc_o = dalloc<float>((size_t) (H * D));
            int32_t* st_o = dalloc<int32_t>((size_t) k::kStepCount);
            std::vector<float> hko((size_t) (H * D), 9.f), hvo((size_t) (H * D), -9.f);
            std::vector<int32_t> hsto((size_t) k::kStepCount, 0);
            const int64_t b = 8;
            hsto[0] = (int32_t) (b * 4); hsto[1] = (int32_t) ((b + 1) * 4); hsto[2] = (int32_t) (b + 1); hsto[3] = 4;
            k::KvStreamMap mx{};   // its own map: the append only needs the page table to reach the ring slot, and the replays
                                   // below must find `m` exactly as this test left it
            int32_t* mx_pt = dalloc<int32_t>((size_t) n_blocks);
            int32_t* mx_sb = dalloc<int32_t>((size_t) n_slots);
            mx.page_table = mx_pt;
            mx.n_blocks = n_blocks;
            mx.n_slots = n_slots;
            ck(cudaMemsetAsync(mx_pt, 0xFF, (size_t) n_blocks * 4, stream), "mx_pt");
            ck(cudaMemsetAsync(mx_sb, 0xFF, (size_t) n_slots * 4, stream), "mx_sb");
            ck(cudaStreamSynchronize(stream), "mx setup");
            // The append runs on `other` behind a long queue.  A flush that copies the ring without waiting for `other`
            // would keep the bytes block `b` held before this append; the two paths are compared below.
            void* delay = nullptr;
            ck(cudaMalloc(&delay, 64u << 20), "delay alloc");
            for (int i = 0; i < 200; ++i) ck(cudaMemsetAsync(delay, i & 0xFF, 64u << 20, other), "delay memset");
            ck(cudaMemcpyAsync(kc_o, hko.data(), (size_t) (H * D) * 4, cudaMemcpyHostToDevice, other), "kc_o");
            ck(cudaMemcpyAsync(vc_o, hvo.data(), (size_t) (H * D) * 4, cudaMemcpyHostToDevice, other), "vc_o");
            ck(cudaMemcpyAsync(st_o, hsto.data(), (size_t) k::kStepCount * 4, cudaMemcpyHostToDevice, other), "st_o");
            k::kv_append_q8_steps(slots.k_q, slots.v_q, slots.k_scale, slots.v_scale, mx.page_table, st_o, 4, kc_o, vc_o,
                                  (int) (H * D), 1, s, other, &hr_x);
            std::string serr;
            std::vector<uint8_t> fresh((size_t) block_code_bytes);
            const bool flushed = k::kv_ssd_flush_committed(tx, b + 1, serr) &&
                                 k::kv_ssd_read_blocks(tx, b, b + 1, fresh.data(), serr);
            ck(cudaStreamSynchronize(other), "other sync");
            ck(cudaFree(delay), "delay free");
            if (!flushed) {
                std::fprintf(stderr, "  cross-stream flush failed: %s\n", serr.c_str());
                ++failures;
            } else {
                std::vector<uint8_t> slot((size_t) block_code_bytes);   // the slot is final now: a flush that ran early holds older bytes
                std::memcpy(slot.data(), hr_x.k_q + (size_t) ((b & (int64_t) k::kKvSsdWriteRingMask) * half_code_bytes),
                            (size_t) half_code_bytes);
                std::memcpy(slot.data() + half_code_bytes,
                            hr_x.v_q + (size_t) ((b & (int64_t) k::kKvSsdWriteRingMask) * half_code_bytes),
                            (size_t) half_code_bytes);
                if (std::memcmp(fresh.data(), slot.data(), slot.size()) != 0) {
                    std::fprintf(stderr, "  a flush read the write-ring before its kernels finished (stale K/V)\n");
                    ++failures;
                } else {
                    std::printf("  cross-stream flush read the finished write-ring\n");
                }
            }
            ck(cudaFree(kc_o), "free kc_o");
            ck(cudaFree(vc_o), "free vc_o");
            ck(cudaFree(st_o), "free st_o");
            ck(cudaStreamDestroy(other), "destroy other");
            k::kv_ssd_tier_destroy(tx);
            ck(cudaFree(mx_pt), "free mx_pt");
            ck(cudaFree(mx_sb), "free mx_sb");
        }

        // Allocate decode buffers
        int32_t* ids = dalloc<int32_t>((size_t) cap);
        int32_t* steps = dalloc<int32_t>(k::kStepCount);
        float* q = dalloc<float>((size_t) (NH * D));
        const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scratch = dalloc<float>((size_t) scr);
        float* out_ref = dalloc<float>((size_t) (NH * D));
        float* out_ssd = dalloc<float>((size_t) (NH * D));

        // Capture CUDA graph for 3-tier resolve + decode attention
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "beginCapture solo");
        k::kv_ssd_resolve(tier, m, slots.attn(m.page_table), ids, steps, n_q, cap, s, stream);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_ssd, n_q, stream);
        ck(cudaStreamEndCapture(stream, &graph), "endCapture solo");
        ck(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate solo");

        std::vector<float> hq((size_t) (NH * D)), a((size_t) (NH * D)), b2((size_t) (NH * D));
        std::vector<int32_t> prev_sel;
        int solo_bad = 0;

        for (int iter = 0; iter < 150; ++iter) {
            std::vector<int32_t> sel;
            if (iter % 5 == 1 && !prev_sel.empty()) {
                // Repeat exact same selection -> 100% VRAM hit -> fast_path_skips!
                sel = prev_sel;
            } else if (iter % 5 == 0) {
                // Mostly early blocks (SSD misses)
                sel = make_selection(0, 1500, 128, cap, rng);
            } else if (iter % 5 == 2) {
                // Recent flushed blocks (RAM L2 hits)
                sel = make_selection(1800, flushed_target, 128, cap, rng);
            } else if (iter % 5 == 3) {
                // Unflushed ring blocks (write-ring hits)
                sel = make_selection(flushed_target, n_blocks, 128, cap, rng);
            } else {
                // Mixed across all 3 tiers
                sel = make_selection(0, n_blocks, 256, cap, rng);
            }
            prev_sel = sel;
            const int32_t width = (int32_t) sel.size();
            const int32_t hst[4] = {(int32_t) (n_tokens - 1), (int32_t) n_tokens, (int32_t) n_blocks, width};
            for (auto& x : hq) x = nd(rng);

            ck(cudaMemcpyAsync(ids, sel.data(), (size_t) width * 4, cudaMemcpyHostToDevice, stream), "ids");
            ck(cudaMemcpyAsync(steps, hst, sizeof(hst), cudaMemcpyHostToDevice, stream), "steps");
            ck(cudaMemcpyAsync(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice, stream), "q");

            k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, stream);
            ck(cudaGraphLaunch(graph_exec, stream), "graphLaunch solo");
            ck(cudaStreamSynchronize(stream), "sync solo");

            ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b2.data(), out_ssd, b2.size() * 4, cudaMemcpyDeviceToHost), "b2");
            if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
                if (solo_bad++ < 5) std::fprintf(stderr, "  solo iter %d: bitwise mismatch!\n", iter);
            }
        }
        if (!verify_map(m)) ++solo_bad;
        const k::KvStreamCounters sc = k::kv_stream_counters(m);
        if (sc.overflow || sc.calls != 150) {
            std::fprintf(stderr, "  solo stream counters invalid: overflow=%d calls=%llu\n",
                         (int) sc.overflow, (unsigned long long) sc.calls);
            ++solo_bad;
        }
        std::printf("  solo (150 graph replays): %d failures\n", solo_bad);
        failures += solo_bad;

        // Snapshot helper round-trip: kv_ssd_read_blocks across SSD + L2 + ring vs ref VRAM
        {
            std::vector<uint8_t> read_buf((size_t) (n_blocks * block_code_bytes));
            if (!k::kv_ssd_read_blocks(tier, 0, n_blocks, read_buf.data(), err)) {
                std::fprintf(stderr, "  kv_ssd_read_blocks failed: %s\n", err.c_str());
                ++failures;
            } else {
                std::vector<int8_t> ref_k((size_t) (n_blocks * half_code_bytes));
                std::vector<int8_t> ref_v((size_t) (n_blocks * half_code_bytes));
                ck(cudaMemcpy(ref_k.data(), ref.k_q, ref_k.size(), cudaMemcpyDeviceToHost), "ref_k");
                ck(cudaMemcpy(ref_v.data(), ref.v_q, ref_v.size(), cudaMemcpyDeviceToHost), "ref_v");
                int snap_bad = 0;
                for (int64_t b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = read_buf.data() + (size_t) (b * block_code_bytes);
                    if (std::memcmp(blk, ref_k.data() + (size_t) (b * half_code_bytes), (size_t) half_code_bytes) != 0 ||
                        std::memcmp(blk + half_code_bytes, ref_v.data() + (size_t) (b * half_code_bytes), (size_t) half_code_bytes) != 0) {
                        if (snap_bad++ < 3) std::fprintf(stderr, "  read_blocks mismatch at block %lld\n", (long long) b);
                    }
                }
                // Write into a second tier via kv_ssd_write_blocks and read back
                k::KvHostPools hr2{};
                k::KvSsdTier* tier2 = k::kv_ssd_tier_create(n_blocks, n_slots, s, hr2, err);
                if (!tier2) {
                    std::fprintf(stderr, "  tier2 create failed: %s\n", err.c_str());
                    ++snap_bad;
                } else {
                    total_unique_blocks += (uint64_t) n_blocks;
                    if (!k::kv_ssd_write_blocks(tier2, 0, n_blocks, read_buf.data(), err)) {
                        std::fprintf(stderr, "  kv_ssd_write_blocks failed: %s\n", err.c_str());
                        ++snap_bad;
                    } else {
                        std::vector<uint8_t> rt_buf((size_t) (n_blocks * block_code_bytes));
                        if (!k::kv_ssd_read_blocks(tier2, 0, n_blocks, rt_buf.data(), err)) {
                            std::fprintf(stderr, "  tier2 kv_ssd_read_blocks failed: %s\n", err.c_str());
                            ++snap_bad;
                        } else if (std::memcmp(read_buf.data(), rt_buf.data(), read_buf.size()) != 0) {
                            std::fprintf(stderr, "  write_blocks/read_blocks round-trip mismatch\n");
                            ++snap_bad;
                        }
                    }
                    k::kv_ssd_tier_destroy(tier2);
                }
                std::printf("  snapshot read_blocks/write_blocks round-trip: %d failures\n", snap_bad);
                failures += snap_bad;
            }
        }

        // Stage / unstage round-trip + write_blocks gap preservation + non-blocking reset counter check
        {
            // Verify kv_ssd_write_blocks with b0 > flushed_block preserves unflushed ring blocks [flushed_target, b0).
            int gap_bad = 0;
            const int64_t gap_b0 = flushed_target + 64;
            const int64_t gap_b1 = gap_b0 + 16;
            std::vector<uint8_t> gap_src((size_t) ((gap_b1 - gap_b0) * block_code_bytes), 0x5Au);
            std::vector<uint8_t> before_gap((size_t) ((gap_b0 - flushed_target) * block_code_bytes));
            std::vector<uint8_t> after_gap((size_t) ((gap_b0 - flushed_target) * block_code_bytes));
            if (!k::kv_ssd_read_blocks(tier, flushed_target, gap_b0, before_gap.data(), err) ||
                !k::kv_ssd_write_blocks(tier, gap_b0, gap_b1, gap_src.data(), err) ||
                !k::kv_ssd_read_blocks(tier, flushed_target, gap_b0, after_gap.data(), err) ||
                std::memcmp(before_gap.data(), after_gap.data(), before_gap.size()) != 0) {
                std::fprintf(stderr, "  write_blocks gap-flush preservation failed: %s\n", err.c_str());
                ++gap_bad;
            }
            // Restore original blocks [gap_b0, gap_b1) so stage_from_tier matches ref.
            {
                std::vector<uint8_t> orig_gap((size_t) ((gap_b1 - gap_b0) * block_code_bytes));
                std::vector<uint8_t> rk((size_t) ((gap_b1 - gap_b0) * half_code_bytes));
                std::vector<uint8_t> rv((size_t) ((gap_b1 - gap_b0) * half_code_bytes));
                ck(cudaMemcpy(rk.data(), ref.k_q + (size_t) (gap_b0 * half_code_bytes), rk.size(), cudaMemcpyDeviceToHost), "rk_gap");
                ck(cudaMemcpy(rv.data(), ref.v_q + (size_t) (gap_b0 * half_code_bytes), rv.size(), cudaMemcpyDeviceToHost), "rv_gap");
                for (int64_t i = 0; i < gap_b1 - gap_b0; ++i) {
                    std::memcpy(orig_gap.data() + (size_t) (i * block_code_bytes), rk.data() + (size_t) (i * half_code_bytes), (size_t) half_code_bytes);
                    std::memcpy(orig_gap.data() + (size_t) (i * block_code_bytes + half_code_bytes), rv.data() + (size_t) (i * half_code_bytes), (size_t) half_code_bytes);
                }
                if (!k::kv_ssd_write_blocks(tier, gap_b0, gap_b1, orig_gap.data(), err)) ++gap_bad;
            }
            std::printf("  write_blocks gap-flush preservation: %d failures\n", gap_bad);
            failures += gap_bad;

            Int8Pool stg_out;
            stg_out.alloc(n_blocks, s);
            int stg_bad = 0;
            if (!k::kv_ssd_stage_from_tier(tier, stg_out.attn(ident), n_blocks, s, stream, err)) {
                std::fprintf(stderr, "  kv_ssd_stage_from_tier failed: %s\n", err.c_str());
                ++stg_bad;
            } else {
                ck(cudaStreamSynchronize(stream), "stage sync");
                std::vector<uint8_t> a_k((size_t) (n_blocks * half_code_bytes)), b_k((size_t) (n_blocks * half_code_bytes));
                ck(cudaMemcpy(a_k.data(), ref.k_q, a_k.size(), cudaMemcpyDeviceToHost), "ref_k_stg");
                ck(cudaMemcpy(b_k.data(), stg_out.k_q, b_k.size(), cudaMemcpyDeviceToHost), "stg_k");
                if (std::memcmp(a_k.data(), b_k.data(), a_k.size()) != 0) {
                    std::fprintf(stderr, "  stage_from_tier K mismatch\n");
                    ++stg_bad;
                }
                // Unstage into a fresh tier and stage back
                k::KvHostPools hr3{};
                k::KvSsdTier* tier3 = k::kv_ssd_tier_create(n_blocks, n_slots, s, hr3, err);
                if (!tier3) {
                    std::fprintf(stderr, "  tier3 create failed: %s\n", err.c_str());
                    ++stg_bad;
                } else {
                    total_unique_blocks += (uint64_t) n_blocks;
                    if (!k::kv_ssd_unstage_to_tier(tier3, ref.attn(ident), 0, n_blocks, s, stream, err)) {
                        std::fprintf(stderr, "  kv_ssd_unstage_to_tier failed: %s\n", err.c_str());
                        ++stg_bad;
                    } else {
                        ck(cudaMemsetAsync(stg_out.k_q, 0, (size_t) (n_blocks * half_code_bytes), stream), "zero stg");
                        if (!k::kv_ssd_stage_from_tier(tier3, stg_out.attn(ident), n_blocks, s, stream, err)) {
                            std::fprintf(stderr, "  tier3 stage_from_tier failed: %s\n", err.c_str());
                            ++stg_bad;
                        } else {
                            ck(cudaStreamSynchronize(stream), "tier3 stage sync");
                            ck(cudaMemcpy(b_k.data(), stg_out.k_q, b_k.size(), cudaMemcpyDeviceToHost), "stg_k3");
                            if (std::memcmp(a_k.data(), b_k.data(), a_k.size()) != 0) {
                                std::fprintf(stderr, "  unstage->stage K mismatch\n");
                                ++stg_bad;
                            }
                        }
                    }
                    k::kv_ssd_tier_destroy(tier3);
                }
            }
            stg_out.free();
            std::printf("  stage/unstage round-trip: %d failures\n", stg_bad);
            failures += stg_bad;

            // Verify kv_ssd_tier_reset on a non-blocking stream does not double-count retired counters.
            cudaStream_t nb_stream = nullptr;
            ck(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking), "nb_stream");
            const k::KvSsdCounters c_before = k::kv_ssd_global_counters();
            k::kv_ssd_tier_reset(tier, nb_stream);
            const k::KvSsdCounters c_after = k::kv_ssd_global_counters();
            cudaStreamDestroy(nb_stream);
            int reset_bad = 0;
            if (c_after.vram_hits != c_before.vram_hits || c_after.ring_hits != c_before.ring_hits ||
                c_after.ram_l2_hits != c_before.ram_l2_hits || c_after.ssd_misses != c_before.ssd_misses ||
                c_after.fast_path_skips != c_before.fast_path_skips) {
                std::fprintf(stderr, "  tier_reset double-counted counters\n");
                ++reset_bad;
            }
            std::printf("  tier_reset non-blocking counter stability: %d failures\n", reset_bad);
            failures += reset_bad;
        }

        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);
        k::kv_ssd_tier_destroy(tier);
        free_map(m);
        ref.free();
        slots.free();
        cudaFree(ident);
        cudaFree(kc);
        cudaFree(vc);
        cudaFree(step);
        cudaFree(kc_b);
        cudaFree(vc_b);
        cudaFree(st_b);
        cudaFree(ids);
        cudaFree(steps);
        cudaFree(q);
        cudaFree(scratch);
        cudaFree(out_ref);
        cudaFree(out_ssd);
    }

    // =========================================================================
    // Part 2: Grouped 3-tier resolve (NG = 4 groups across 4 shards) — 150 CUDA graph replays
    // =========================================================================
    {
        constexpr int NG = 4;
        const int64_t n_blocks = 1200;
        const int64_t n_tokens = n_blocks * 4;
        const int64_t flushed_target = 1000;
        const int64_t n_slots = 1024;
        total_unique_blocks += (uint64_t) (NG * n_blocks);

        Int8Pool ref[NG], slots[NG];
        k::KvStreamMap maps[NG];
        k::KvHostPools rings[NG]{};
        k::KvSsdTier* tiers[NG]{};

        int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
        {
            std::vector<int32_t> t((size_t) n_blocks);
            for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
            ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "ident_g");
        }

        const int B = 64;
        float* kc_b = dalloc<float>((size_t) (B * H * D));
        float* vc_b = dalloc<float>((size_t) (B * H * D));
        int32_t* st_b = dalloc<int32_t>((size_t) (B * k::kStepCount));
        std::vector<float> hkb((size_t) (B * H * D)), hvb((size_t) (B * H * D));
        std::vector<int32_t> hstb((size_t) (B * k::kStepCount));

        for (int g = 0; g < NG; ++g) {
            ref[g].alloc(n_blocks, s);
            slots[g].alloc(n_slots, s);
            maps[g] = alloc_map(n_blocks, n_slots);
            tiers[g] = k::kv_ssd_tier_create(n_blocks, n_slots, s, rings[g], err);
            if (!tiers[g]) {
                std::fprintf(stderr, "grouped kv_ssd_tier_create[%d] failed: %s\n", g, err.c_str());
                return 1;
            }
            for (int64_t pos = 0; pos < n_tokens; pos += B) {
                const int cnt = (int) std::min<int64_t>(B, n_tokens - pos);
                for (int j = 0; j < cnt; ++j) {
                    const int64_t p = pos + j;
                    for (int64_t idx = 0; idx < H * D; ++idx) {
                        hkb[(size_t) (j * H * D + idx)] = nd(rng) * ((p % 13 == 0) ? 15.f : 1.f);
                        hvb[(size_t) (j * H * D + idx)] = nd(rng);
                    }
                    hstb[(size_t) (j * 4 + 0)] = (int32_t) p;
                    hstb[(size_t) (j * 4 + 1)] = (int32_t) (p + 1);
                    hstb[(size_t) (j * 4 + 2)] = (int32_t) ((p + 1) / 4);
                    hstb[(size_t) (j * 4 + 3)] = 0;
                }
                ck(cudaMemcpyAsync(kc_b, hkb.data(), (size_t) (cnt * H * D) * 4, cudaMemcpyHostToDevice, stream), "g_kc");
                ck(cudaMemcpyAsync(vc_b, hvb.data(), (size_t) (cnt * H * D) * 4, cudaMemcpyHostToDevice, stream), "g_vc");
                ck(cudaMemcpyAsync(st_b, hstb.data(), (size_t) (cnt * 4) * 4, cudaMemcpyHostToDevice, stream), "g_st");
                k::kv_append_q8_steps(ref[g].k_q, ref[g].v_q, ref[g].k_scale, ref[g].v_scale, ident,
                                      st_b, 4, kc_b, vc_b, (int) (H * D), cnt, s, stream, nullptr);
                k::kv_append_q8_steps(slots[g].k_q, slots[g].v_q, slots[g].k_scale, slots[g].v_scale, maps[g].page_table,
                                      st_b, 4, kc_b, vc_b, (int) (H * D), cnt, s, stream, &rings[g]);
            }
            ck(cudaStreamSynchronize(stream), "g_pop sync");
            if (!k::kv_ssd_flush_committed(tiers[g], flushed_target, err)) {
                std::fprintf(stderr, "grouped flush[%d] failed: %s\n", g, err.c_str());
                return 1;
            }
        }

        k::KvResolveGroups rg{};
        rg.ng = NG;
        for (int g = 0; g < NG; ++g) {
            rg.map[g] = maps[g];
            rg.slots[g] = slots[g].attn(maps[g].page_table);
            rg.host[g] = rings[g];
            rg.ssd[g] = tiers[g];
            rg.fmt[g] = k::kKvInt8;
            rg.first[g] = g;
            rg.ntok[g] = 1;
        }

        int32_t* ids = dalloc<int32_t>((size_t) (NG * cap));
        int32_t* steps = dalloc<int32_t>((size_t) (NG * k::kStepCount));
        float* q = dalloc<float>((size_t) (NG * NH * D));
        const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scratch = dalloc<float>((size_t) (NG * scr));
        float* out_ref = dalloc<float>((size_t) (NG * NH * D));
        float* out_ssd = dalloc<float>((size_t) (NG * NH * D));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graph_exec = nullptr;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "beginCapture grp");
        k::kv_ssd_resolve_groups(rg, ids, steps, cap, s, stream);
        for (int g = 0; g < NG; ++g) {
            k::qsa_decode_attn_batch(q + (size_t) g * NH * D, slots[g].attn(maps[g].page_table),
                                     ids + (size_t) g * cap, steps + (size_t) g * k::kStepCount,
                                     cap, s, scratch + (size_t) g * scr, out_ssd + (size_t) g * NH * D, 1, stream);
        }
        ck(cudaStreamEndCapture(stream, &graph), "endCapture grp");
        ck(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0), "instantiate grp");

        std::vector<int32_t> hids((size_t) (NG * cap), 0), hst((size_t) (NG * 4), 0);
        std::vector<float> hq((size_t) (NG * NH * D)), a((size_t) (NG * NH * D)), b2((size_t) (NG * NH * D));
        int grp_bad = 0;

        for (int iter = 0; iter < 150; ++iter) {
            for (int g = 0; g < NG; ++g) {
                std::vector<int32_t> sel;
                if ((iter + g) % 4 == 0) {
                    sel = make_selection(0, 800, 96, cap, rng);
                } else if ((iter + g) % 4 == 1) {
                    sel = make_selection(800, flushed_target, 96, cap, rng);
                } else if ((iter + g) % 4 == 2) {
                    sel = make_selection(flushed_target, n_blocks, 96, cap, rng);
                } else {
                    sel = make_selection(0, n_blocks, 160, cap, rng);
                }
                std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) g * cap);
                hst[(size_t) (g * 4 + 0)] = (int32_t) (n_tokens - 1);
                hst[(size_t) (g * 4 + 1)] = (int32_t) n_tokens;
                hst[(size_t) (g * 4 + 2)] = (int32_t) n_blocks;
                hst[(size_t) (g * 4 + 3)] = (int32_t) sel.size();
            }
            for (auto& x : hq) x = nd(rng);
            ck(cudaMemcpyAsync(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice, stream), "g_ids");
            ck(cudaMemcpyAsync(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice, stream), "g_steps");
            ck(cudaMemcpyAsync(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice, stream), "g_q");

            for (int g = 0; g < NG; ++g) {
                k::qsa_decode_attn_batch(q + (size_t) g * NH * D, ref[g].attn(ident),
                                         ids + (size_t) g * cap, steps + (size_t) g * k::kStepCount,
                                         cap, s, scratch + (size_t) g * scr, out_ref + (size_t) g * NH * D, 1, stream);
            }
            ck(cudaGraphLaunch(graph_exec, stream), "graphLaunch grp");
            ck(cudaStreamSynchronize(stream), "sync grp");

            ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "ga");
            ck(cudaMemcpy(b2.data(), out_ssd, b2.size() * 4, cudaMemcpyDeviceToHost), "gb2");
            if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
                if (grp_bad++ < 5) std::fprintf(stderr, "  grouped iter %d: bitwise mismatch!\n", iter);
            }
        }
        for (int g = 0; g < NG; ++g) {
            if (!verify_map(maps[g])) ++grp_bad;
        }
        std::printf("  grouped (NG=%d, 150 graph replays): %d failures\n", NG, grp_bad);
        failures += grp_bad;

        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);
        for (int g = 0; g < NG; ++g) {
            k::kv_ssd_tier_destroy(tiers[g]);
            free_map(maps[g]);
            ref[g].free();
            slots[g].free();
        }
        cudaFree(ident);
        cudaFree(kc_b);
        cudaFree(vc_b);
        cudaFree(st_b);
        cudaFree(ids);
        cudaFree(steps);
        cudaFree(q);
        cudaFree(scratch);
        cudaFree(out_ref);
        cudaFree(out_ssd);
    }

    // Check global counters
    const k::KvSsdCounters c = k::kv_ssd_global_counters();
    std::printf("  counters: vram_hits=%llu ring_hits=%llu ram_l2_hits=%llu ssd_misses=%llu "
                "fast_path_skips=%llu ssd_read_bytes=%llu ssd_write_bytes=%llu ssd_wait_us=%llu io_errors=%llu\n",
                (unsigned long long) c.vram_hits, (unsigned long long) c.ring_hits,
                (unsigned long long) c.ram_l2_hits, (unsigned long long) c.ssd_misses,
                (unsigned long long) c.fast_path_skips, (unsigned long long) c.ssd_read_bytes,
                (unsigned long long) c.ssd_write_bytes, (unsigned long long) c.ssd_wait_us,
                (unsigned long long) c.io_errors);

    if (c.fast_path_skips == 0) { std::fprintf(stderr, "  FAIL: fast_path_skips == 0\n"); ++failures; }
    if (c.ring_hits == 0)       { std::fprintf(stderr, "  FAIL: ring_hits == 0\n"); ++failures; }
    if (c.ram_l2_hits == 0)     { std::fprintf(stderr, "  FAIL: ram_l2_hits == 0\n"); ++failures; }
    if (c.ssd_misses == 0)      { std::fprintf(stderr, "  FAIL: ssd_misses == 0\n"); ++failures; }
    if (c.io_errors != 0)       { std::fprintf(stderr, "  FAIL: io_errors != 0\n"); ++failures; }
    if (c.ssd_write_bytes > total_unique_blocks * (uint64_t) block_code_bytes) {
        std::fprintf(stderr, "  FAIL: Lazy Spill-Over violated (write=%llu > max=%llu)\n",
                     (unsigned long long) c.ssd_write_bytes,
                     (unsigned long long) (total_unique_blocks * (uint64_t) block_code_bytes));
        ++failures;
    }

    cudaStreamDestroy(stream);
    k::kv_ssd_global_shutdown();

    std::printf(failures ? "FAIL (%d failures)\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
