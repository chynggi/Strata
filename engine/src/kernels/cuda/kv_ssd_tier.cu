// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
// Design informed by:
// - MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI)
// - Basalt PR #1820 (MIT, Copyright (c) 2026 Jesus Gulfo / polackangry)
//
// src/kernels/cuda/kv_ssd_tier.cu - Shared RAM L2, 4-shard CPU I/O worker, and CUDA-graph-capturable
// 3-tier KV cache resolver (VRAM + Shared RAM L2 + NVMe SSD) for INT8 QSA layers.

#include "strata/kernels/kv_ssd_tier.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/platform/kv_ssd_store.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::kernels {
namespace {

constexpr int RT = 1024;  // resolve CTA size (matches kv_stream.cu)
constexpr int kNumWorkerShards = 4;
constexpr int kMaxDirtySpillBatch = 16;  // 16 * 4 KiB = 64 KiB coalesced SSD write batch

void ck_fatal(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_ssd_tier: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline uint32_t host_load_acquire(const volatile uint32_t* p) {
    const uint32_t v = *p;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}

inline void host_store_release(volatile uint32_t* p, uint32_t v) {
    std::atomic_thread_fence(std::memory_order_release);
    *p = v;
}

inline void host_store_seq_cst(volatile int32_t* p, int32_t v) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *p = v;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// =============================================================================
// Device & Pinned Control Structures
// =============================================================================

struct alignas(64) KvSsdPinnedCtl {
    volatile uint32_t req_seq;
    volatile uint32_t done_seq;
    volatile uint32_t ack_seq;
    volatile uint32_t promote_seq;
    volatile uint32_t ssd_miss_count;
    volatile uint32_t l2_pin;
    volatile int32_t  status;
    volatile uint32_t _pad;
};

struct KvSsdDevCtl {
    int32_t  ram_hit_count;
    int32_t  ssd_miss_count;
    int32_t  pending_promote;
    int32_t  _pad0;
    int64_t  ring_base_block;
    uint32_t local_req_seq;
    uint32_t copy_done_blocks;
    unsigned long long vram_hits;
    unsigned long long ring_hits;
    unsigned long long ram_l2_hits;
    unsigned long long ssd_misses;
    unsigned long long fast_path_skips;
};

// Device-resident descriptor for one KvSsdTier (keeps grouped kernel args tiny: 1 pointer per group).
struct KvSsdTierDev {
    KvSsdDevCtl* dev_ctl;
    KvSsdPinnedCtl* pinned_ctl;
    const volatile int32_t* l2_table;
    const uint8_t* l2_base;
    const uint8_t* ring_k_q;
    const uint8_t* ring_v_q;
    const uint8_t* k_scale;
    const uint8_t* v_scale;
    const uint8_t* staging;
    int32_t* ram_hit_block;
    int32_t* ram_hit_vram_slot;
    int32_t* ram_hit_src_slot;
    uint8_t* ram_hit_from_ring;
    int32_t* ssd_miss_block;
    int32_t* ssd_miss_vram_slot;
    int64_t* pinned_miss_blocks;
    int32_t  half_code_bytes;
    int32_t  block_code_bytes;
    int32_t  scale_run_bytes;
    int32_t  _pad;
};

// =============================================================================
// Shared RAM L2 & 4-Shard Worker Singleton
// =============================================================================

struct L2SlotMeta {
    KvSsdTier* owner = nullptr;
    int64_t    block_id = -1;
    uint8_t    ref_bit = 0;
    uint8_t    dirty = 0;
};

struct WorkerShard {
    std::mutex mu;
    std::vector<KvSsdTier*> tiers;
    std::thread th;
};

struct KvSsdGlobalState {
    std::mutex init_mu;
    bool initialized = false;
    std::string ssd_dir;

    // Shared pinned mapped RAM L2 arena
    std::mutex l2_mu;
    uint8_t* l2_host = nullptr;
    uint8_t* l2_dev = nullptr;
    uint64_t l2_bytes = 0;
    uint32_t l2_block_bytes = 0;
    uint64_t l2_cap = 0;
    uint64_t clock_hand = 0;
    std::vector<L2SlotMeta> l2_meta;

    // 4-shard CPU worker
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> next_shard{0};
    WorkerShard shards[kNumWorkerShards];

    // Active tiers registry (for global counter aggregation)
    std::mutex tiers_mu;
    std::vector<KvSsdTier*> all_tiers;

    // Global & retired counters
    std::mutex retired_mu;
    uint64_t retired_vram_hits = 0;
    uint64_t retired_ring_hits = 0;
    uint64_t retired_ram_l2_hits = 0;
    uint64_t retired_ssd_misses = 0;
    uint64_t retired_fast_path_skips = 0;

    std::atomic<uint64_t> ssd_read_bytes{0};
    std::atomic<uint64_t> ssd_write_bytes{0};
    std::atomic<uint64_t> ssd_wait_us{0};
    std::atomic<uint64_t> io_errors{0};
};

KvSsdGlobalState& global_state() {
    static KvSsdGlobalState g;
    return g;
}

}  // namespace

struct KvSsdTier {
    int64_t n_blocks = 0;
    int64_t n_vram_slots = 0;
    int32_t half_code_bytes = 0;
    int32_t block_code_bytes = 0;
    int32_t scale_run_bytes = 0;
    uint64_t host_pinned_bytes = 0;
    int shard_id = 0;

    strata::platform::KvSsdStore store;
    uint32_t staging_buf_id = 0;

    // Pinned mapped host allocations (host ptr + device-mapped ptr)
    int8_t* ring_k_host = nullptr;
    int8_t* ring_k_dev = nullptr;
    int8_t* ring_v_host = nullptr;
    int8_t* ring_v_dev = nullptr;
    uint16_t* k_scale_host = nullptr;
    uint16_t* k_scale_dev = nullptr;
    uint16_t* v_scale_host = nullptr;
    uint16_t* v_scale_dev = nullptr;
    int32_t* l2_table_host = nullptr;
    int32_t* l2_table_dev = nullptr;
    uint8_t* staging_host = nullptr;
    uint8_t* staging_dev = nullptr;
    int64_t* pinned_miss_blocks_host = nullptr;
    int64_t* pinned_miss_blocks_dev = nullptr;
    KvSsdPinnedCtl* pinned_ctl_host = nullptr;
    KvSsdPinnedCtl* pinned_ctl_dev = nullptr;

    // VRAM allocations
    KvSsdDevCtl* dev_ctl = nullptr;
    KvSsdTierDev* dev_desc = nullptr;
    int32_t* ram_hit_block = nullptr;
    int32_t* ram_hit_vram_slot = nullptr;
    int32_t* ram_hit_src_slot = nullptr;
    uint8_t* ram_hit_from_ring = nullptr;
    int32_t* ssd_miss_block = nullptr;
    int32_t* ssd_miss_vram_slot = nullptr;

    // Host tracking
    int64_t flushed_block = 0;
    uint32_t last_done_seq = 0;
    uint32_t last_promote_seq = 0;
    uint32_t pending_promote_count = 0;
};

namespace {

// Flush up to kMaxDirtySpillBatch dirty unreferenced L2 slots belonging to `target_owner`.
// Caller holds g.l2_mu.
bool flush_dirty_batch_locked(KvSsdGlobalState& g, KvSsdTier* target_owner, uint64_t start_slot, std::string& err) {
    uint64_t slots[kMaxDirtySpillBatch];
    strata::platform::KvSsdWriteReq reqs[kMaxDirtySpillBatch];
    int count = 0;

    const uint64_t cap = g.l2_cap;
    const uint64_t scan_limit = std::min<uint64_t>(cap, 512);
    for (uint64_t step = 0; step < scan_limit && count < kMaxDirtySpillBatch; ++step) {
        const uint64_t s = (start_slot + step) % cap;
        L2SlotMeta& m = g.l2_meta[s];
        if (m.owner == target_owner && m.dirty && (step == 0 || m.ref_bit == 0)) {
            slots[count] = s;
            reqs[count].block_idx = (uint64_t) m.block_id;
            reqs[count].src_aligned = g.l2_host + s * (uint64_t) g.l2_block_bytes;
            reqs[count].bytes = g.l2_block_bytes;
            ++count;
        }
    }
    if (count == 0) return true;

    const bool ok = target_owner->store.write_batch(reqs, count, err);
    if (!ok) {
        g.io_errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    for (int i = 0; i < count; ++i) {
        g.l2_meta[slots[i]].dirty = 0;
    }
    g.ssd_write_bytes.fetch_add((uint64_t) count * (uint64_t) g.l2_block_bytes, std::memory_order_relaxed);
    return true;
}

// Allocate one free or evicted L2 slot via CLOCK sweep (caller holds g.l2_mu).
// Returns slot index >= 0, or -1 if all slots are currently pinned by GPU readers (or I/O error).
int64_t l2_alloc_slot_locked(KvSsdGlobalState& g, bool allow_skip_pinned, std::string& err) {
    const uint64_t cap = g.l2_cap;
    if (cap == 0) return -1;

    // Up to 3 full sweeps (first clears ref_bits, second evicts clean/flushes dirty, third catches newly clean)
    for (uint64_t scanned = 0; scanned < 3 * cap; ++scanned) {
        const uint64_t s = g.clock_hand % cap;
        g.clock_hand = (s + 1) % cap;
        L2SlotMeta& m = g.l2_meta[s];

        if (m.owner == nullptr) {
            return (int64_t) s;
        }
        // Never evict a slot whose owning tier is currently reading L2 on GPU.
        if (host_load_acquire(&m.owner->pinned_ctl_host->l2_pin) != 0) {
            if (!allow_skip_pinned) {
                cpu_pause();
            }
            continue;
        }
        if (m.ref_bit != 0) {
            m.ref_bit = 0;
            continue;
        }
        // Flush dirty victim (+ up to 15 nearby dirty slots of same owner) BEFORE clearing l2_table!
        if (m.dirty) {
            if (!flush_dirty_batch_locked(g, m.owner, s, err)) {
                return -1;
            }
        }
        // Dekker handshake: clear l2_table[old_block] = -1 (seq_cst), then re-check l2_pin.
        KvSsdTier* old_owner = m.owner;
        const int64_t old_blk = m.block_id;
        host_store_seq_cst(&old_owner->l2_table_host[old_blk], -1);
        if (host_load_acquire(&old_owner->pinned_ctl_host->l2_pin) != 0) {
            // GPU may have read `s` just before we cleared l2_table; slot is clean on SSD, restore & skip!
            host_store_seq_cst(&old_owner->l2_table_host[old_blk], (int32_t) s);
            continue;
        }
        m.owner = nullptr;
        m.block_id = -1;
        m.ref_bit = 0;
        m.dirty = 0;
        return (int64_t) s;
    }
    return -1;
}

// Insert or update block `b` of tier `t` into Shared RAM L2 (caller holds g.l2_mu).
bool l2_put_block_locked(KvSsdGlobalState& g, KvSsdTier* t, int64_t b,
                         const void* src_k, const void* src_v, const void* src_packed,
                         bool dirty, bool allow_skip_pinned, std::string& err) {
    int32_t cur = t->l2_table_host[b];
    if (cur >= 0) {
        L2SlotMeta& m = g.l2_meta[(size_t) cur];
        uint8_t* dst = g.l2_host + (uint64_t) cur * (uint64_t) g.l2_block_bytes;
        if (src_packed) {
            std::memcpy(dst, src_packed, (size_t) g.l2_block_bytes);
        } else {
            std::memcpy(dst, src_k, (size_t) t->half_code_bytes);
            std::memcpy(dst + t->half_code_bytes, src_v, (size_t) t->half_code_bytes);
        }
        m.ref_bit = 1;
        if (dirty) m.dirty = 1;
        return true;
    }
    const int64_t s = l2_alloc_slot_locked(g, allow_skip_pinned, err);
    if (s < 0) {
        // If skipping pinned slots during background promotion, silently skip (data is already clean on SSD).
        return allow_skip_pinned && err.empty();
    }
    uint8_t* dst = g.l2_host + (uint64_t) s * (uint64_t) g.l2_block_bytes;
    if (src_packed) {
        std::memcpy(dst, src_packed, (size_t) g.l2_block_bytes);
    } else {
        std::memcpy(dst, src_k, (size_t) t->half_code_bytes);
        std::memcpy(dst + t->half_code_bytes, src_v, (size_t) t->half_code_bytes);
    }
    L2SlotMeta& m = g.l2_meta[(size_t) s];
    m.owner = t;
    m.block_id = b;
    m.ref_bit = 1;
    m.dirty = dirty ? 1 : 0;
    host_store_seq_cst(&t->l2_table_host[b], (int32_t) s);
    return true;
}

void worker_shard_loop(int shard_id) {
    KvSsdGlobalState& g = global_state();
    WorkerShard& sh = g.shards[shard_id];
    std::vector<strata::platform::KvSsdReadReq> read_reqs;
    std::string io_err;
    int idle_spins = 0;

    while (!g.stop.load(std::memory_order_acquire)) {
        bool did_work = false;
        {
            std::lock_guard<std::mutex> lk(sh.mu);
            for (KvSsdTier* t : sh.tiers) {
                // Phase 1: Service GPU doorbell (SSD -> staging). NEVER acquires l2_mu!
                const uint32_t req = host_load_acquire(&t->pinned_ctl_host->req_seq);
                if (req != t->last_done_seq) {
                    did_work = true;
                    const auto t0 = std::chrono::steady_clock::now();
                    const uint32_t cnt = t->pinned_ctl_host->ssd_miss_count;
                    read_reqs.resize(cnt);
                    for (uint32_t i = 0; i < cnt; ++i) {
                        read_reqs[i].block_idx = (uint64_t) t->pinned_miss_blocks_host[i];
                        read_reqs[i].dst_aligned = t->staging_host + (size_t) i * (size_t) t->block_code_bytes;
                        read_reqs[i].bytes = (uint32_t) t->block_code_bytes;
                        read_reqs[i].tag = i;
                    }
                    io_err.clear();
                    const bool ok = (cnt == 0) ? true : t->store.read_batch(read_reqs.data(), (int) cnt, io_err);
                    const auto t1 = std::chrono::steady_clock::now();
                    const uint64_t dt_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
                    g.ssd_wait_us.fetch_add(dt_us, std::memory_order_relaxed);
                    if (!ok) {
                        t->pinned_ctl_host->status = -1;
                        g.io_errors.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        t->pinned_ctl_host->status = 0;
                        g.ssd_read_bytes.fetch_add((uint64_t) cnt * (uint64_t) t->block_code_bytes, std::memory_order_relaxed);
                    }
                    t->last_done_seq = req;
                    t->pending_promote_count = ok ? cnt : 0;
                    host_store_release(&t->pinned_ctl_host->done_seq, req);
                }

                // Phase 2: Non-blocking 2-phase promotion (staging -> Shared RAM L2 after GPU ack_seq).
                const uint32_t ack = host_load_acquire(&t->pinned_ctl_host->ack_seq);
                if (ack != t->last_promote_seq) {
                    did_work = true;
                    const uint32_t cnt = t->pending_promote_count;
                    if (cnt > 0) {
                        std::lock_guard<std::mutex> l2_lk(g.l2_mu);
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const int64_t b = t->pinned_miss_blocks_host[i];
                            if (b < 0 || b >= t->n_blocks) continue;
                            if (t->l2_table_host[b] >= 0) {
                                g.l2_meta[(size_t) t->l2_table_host[b]].ref_bit = 1;
                                continue;
                            }
                            io_err.clear();
                            const uint8_t* src = t->staging_host + (size_t) i * (size_t) t->block_code_bytes;
                            if (!l2_put_block_locked(g, t, b, nullptr, nullptr, src, /*dirty=*/false,
                                                     /*allow_skip_pinned=*/true, io_err)) {
                                if (!io_err.empty()) break;
                            }
                        }
                    }
                    t->last_promote_seq = ack;
                    host_store_release(&t->pinned_ctl_host->promote_seq, ack);
                }
            }
        }
        if (did_work) {
            idle_spins = 0;
        } else {
            if (++idle_spins < 256) {
                cpu_pause();
            } else if (idle_spins < 512) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }
}

void retire_tier_counters(KvSsdGlobalState& g, KvSsdTier* t) {
    if (!t || !t->dev_ctl) return;
    KvSsdDevCtl snap{};
    if (cudaMemcpy(&snap, t->dev_ctl, sizeof(snap), cudaMemcpyDeviceToHost) == cudaSuccess) {
        std::lock_guard<std::mutex> lk(g.retired_mu);
        g.retired_vram_hits += snap.vram_hits;
        g.retired_ring_hits += snap.ring_hits;
        g.retired_ram_l2_hits += snap.ram_l2_hits;
        g.retired_ssd_misses += snap.ssd_misses;
        g.retired_fast_path_skips += snap.fast_path_skips;
    }
}

// =============================================================================
// CUDA Device Helpers & Kernels
// =============================================================================

__device__ __forceinline__ void gpu_nanosleep() {
#if __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}

__device__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = warp_sums[lane];
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        warp_sums[lane] = t;
    }
    __syncthreads();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    __syncthreads();
    return excl;
}

__device__ __forceinline__ void ssd_resolve_plan_body(KvStreamMap m, const KvSsdTierDev* __restrict__ td,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ steps,
                                                      int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ int s_nram, s_nssd, s_nring, s_nl2;
    __shared__ int warp_sums[32];

    const int epoch = m.ctl[0] + 1;
    if (threadIdx.x == 0) {
        s_nmiss = 0;
        s_lookups = 0;
    }
    __syncthreads();

    // 1. Walk selections & check VRAM page_table (pure VRAM).
    const int n = (int) m.n_slots;
    int lookups = 0;
    for (int q = 0; q < n_q; ++q) {
        const int width = steps[q * kStepCount + kStepWidth];
        const int32_t* qi = ids + (long long) q * cap;
        for (int i = threadIdx.x; i < width; i += RT) {
            const int b = qi[i] / page_size;
            if (i > 0 && qi[i - 1] / page_size == b) continue;
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                // miss_block/miss_slot hold n_slots entries: a slot index past the end would write into the array after it
                // and corrupt the map, so a claim that does not fit is released (attention masks a block still at -1).
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < n) m.miss_block[idx] = b;
                else m.page_table[b] = -1;
            }
        }
    }
    if (lookups > 0) atomicAdd(&s_lookups, lookups);
    __syncthreads();

    // ZERO-PCIe FAST PATH: all selected blocks are already resident in VRAM!
    KvSsdDevCtl* dc = td->dev_ctl;
    if (s_nmiss == 0) {
        if (threadIdx.x == 0) {
            m.ctl[0] = epoch;
            m.ctl[2] = 0;
            unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
            c[1] += (unsigned long long) s_lookups;
            c[2] += 1ull;

            dc->ram_hit_count = 0;
            dc->ssd_miss_count = 0;
            dc->vram_hits += (unsigned long long) s_lookups;
            dc->fast_path_skips += 1ull;
        }
        return;
    }

    // 2. VRAM CLOCK victim eviction (identical to kv_stream.cu).
    const int need = s_nmiss < n ? s_nmiss : n;   // never more than the slots (and the miss arrays) can hold
    int hand = m.ctl[1], got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const bool cand = !mine && (m.slot_block[j] < 0 || m.slot_ref[j] == 0);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        __syncthreads();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;
        __syncthreads();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;
        } else if (threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }

    // 3. Re-point VRAM page_table & slot_block.
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) {
            m.page_table[b] = -1;
            continue;
        }
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }

    if (placed == 0) {
        if (threadIdx.x == 0) {
            dc->ram_hit_count = 0;
            dc->ssd_miss_count = 0;
        }
        return;
    }

    // 4. 3-tier classification: write-ring vs Shared RAM L2 vs NVMe SSD.
    KvSsdPinnedCtl* pc = td->pinned_ctl;
    if (threadIdx.x == 0) {
        // Ensure any prior async 2-phase promotion finished reading staging & updating l2_table.
        if (dc->pending_promote != 0) {
            const uint32_t wait_seq = dc->local_req_seq;
            while (pc->promote_seq != wait_seq) {
                gpu_nanosleep();
            }
            __threadfence_system();
            dc->pending_promote = 0;
        }
        // Pin L2 slots owned by this tier so background promotion cannot evict them mid-copy.
        pc->l2_pin = 1u;
        __threadfence_system();
        s_nram = 0;
        s_nssd = 0;
        s_nring = 0;
        s_nl2 = 0;
    }
    __syncthreads();

    const int64_t ring_base = dc->ring_base_block;
    const volatile int32_t* l2_tab = td->l2_table;
    bool wrote_pinned = false;
    for (int k = threadIdx.x; k < placed; k += RT) {
        const int32_t b = m.miss_block[k];
        const int32_t sl = m.miss_slot[k];
        if ((int64_t) b >= ring_base) {
            const int idx = atomicAdd(&s_nram, 1);
            atomicAdd(&s_nring, 1);
            td->ram_hit_block[idx] = b;
            td->ram_hit_vram_slot[idx] = sl;
            td->ram_hit_src_slot[idx] = b & (int32_t) kKvSsdWriteRingMask;
            td->ram_hit_from_ring[idx] = 1;
        } else {
            const int32_t l2_sl = l2_tab[b];
            if (l2_sl >= 0) {
                const int idx = atomicAdd(&s_nram, 1);
                atomicAdd(&s_nl2, 1);
                td->ram_hit_block[idx] = b;
                td->ram_hit_vram_slot[idx] = sl;
                td->ram_hit_src_slot[idx] = l2_sl;
                td->ram_hit_from_ring[idx] = 0;
            } else {
                const int idx = atomicAdd(&s_nssd, 1);
                td->ssd_miss_block[idx] = b;
                td->ssd_miss_vram_slot[idx] = sl;
                td->pinned_miss_blocks[idx] = (int64_t) b;
                wrote_pinned = true;
            }
        }
    }
    if (wrote_pinned) __threadfence_system();
    __syncthreads();

    // 5. Commit counts & ring doorbell if ssd_miss_count > 0.
    if (threadIdx.x == 0) {
        const int n_ram = s_nram;
        const int n_ssd = s_nssd;
        dc->ram_hit_count = n_ram;
        dc->ssd_miss_count = n_ssd;
        dc->copy_done_blocks = 0u;
        dc->vram_hits += (unsigned long long) (s_lookups - placed);
        dc->ring_hits += (unsigned long long) s_nring;
        dc->ram_l2_hits += (unsigned long long) s_nl2;
        dc->ssd_misses += (unsigned long long) n_ssd;

        if (n_ssd > 0) {
            const uint32_t seq = dc->local_req_seq + 1u;
            dc->local_req_seq = seq;
            dc->pending_promote = 1;
            pc->ssd_miss_count = (uint32_t) n_ssd;
            __threadfence_system();
            pc->req_seq = seq;
            __threadfence_system();
            while (pc->done_seq != seq) {
                gpu_nanosleep();
            }
            __threadfence_system();
        }
    }
}

__device__ __forceinline__ void copy_vec16(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, int bytes) {
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    const int n4 = bytes >> 4;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = s4[i];
    }
}

__device__ __forceinline__ void ssd_copy_body(const KvSsdTierDev* __restrict__ td,
                                              uint8_t* __restrict__ dst_k_q,
                                              uint8_t* __restrict__ dst_v_q,
                                              uint8_t* __restrict__ dst_k_scale,
                                              uint8_t* __restrict__ dst_v_scale) {
    KvSsdDevCtl* dc = td->dev_ctl;
    const int n_ram = dc->ram_hit_count;
    const int n_ssd = dc->ssd_miss_count;
    const int total = n_ram + n_ssd;
    if (total == 0) return;  // ZERO-PCIe FAST PATH

    const int half_b = td->half_code_bytes;
    const int blk_b = td->block_code_bytes;
    const int sc_b = td->scale_run_bytes;

    for (int idx = (int) blockIdx.x; idx < total; idx += (int) gridDim.x) {
        if (idx < n_ram) {
            const int64_t b = (int64_t) td->ram_hit_block[idx];
            const int64_t dst_sl = (int64_t) td->ram_hit_vram_slot[idx];
            const int64_t src_sl = (int64_t) td->ram_hit_src_slot[idx];
            if (td->ram_hit_from_ring[idx]) {
                copy_vec16(dst_k_q + dst_sl * half_b, td->ring_k_q + src_sl * half_b, half_b);
                copy_vec16(dst_v_q + dst_sl * half_b, td->ring_v_q + src_sl * half_b, half_b);
            } else {
                const uint8_t* l2_blk = td->l2_base + src_sl * blk_b;
                copy_vec16(dst_k_q + dst_sl * half_b, l2_blk, half_b);
                copy_vec16(dst_v_q + dst_sl * half_b, l2_blk + half_b, half_b);
            }
            copy_vec16(dst_k_scale + dst_sl * sc_b, td->k_scale + b * sc_b, sc_b);
            copy_vec16(dst_v_scale + dst_sl * sc_b, td->v_scale + b * sc_b, sc_b);
        } else {
            const int j = idx - n_ram;
            const int64_t b = (int64_t) td->ssd_miss_block[j];
            const int64_t dst_sl = (int64_t) td->ssd_miss_vram_slot[j];
            const uint8_t* stg_blk = td->staging + (int64_t) j * blk_b;
            copy_vec16(dst_k_q + dst_sl * half_b, stg_blk, half_b);
            copy_vec16(dst_v_q + dst_sl * half_b, stg_blk + half_b, half_b);
            copy_vec16(dst_k_scale + dst_sl * sc_b, td->k_scale + b * sc_b, sc_b);
            copy_vec16(dst_v_scale + dst_sl * sc_b, td->v_scale + b * sc_b, sc_b);
        }
    }

    // Last CTA signals l2_pin = 0 and (if SSD misses occurred) ack_seq = local_req_seq.
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const uint32_t done = atomicAdd(&dc->copy_done_blocks, 1u) + 1u;
        if (done == gridDim.x) {
            KvSsdPinnedCtl* pc = td->pinned_ctl;
            __threadfence_system();
            pc->l2_pin = 0u;
            if (n_ssd > 0) {
                pc->ack_seq = dc->local_req_seq;
            }
            __threadfence_system();
        }
    }
}

__global__ void __launch_bounds__(RT) kv_ssd_resolve_plan_kernel(KvStreamMap m, const KvSsdTierDev* __restrict__ td,
                                                                 const int32_t* __restrict__ ids,
                                                                 const int32_t* __restrict__ steps,
                                                                 int n_q, int cap, int page_size) {
    ssd_resolve_plan_body(m, td, ids, steps, n_q, cap, page_size);
}

__global__ void kv_ssd_copy_kernel(const KvSsdTierDev* __restrict__ td,
                                   uint8_t* __restrict__ dst_k_q, uint8_t* __restrict__ dst_v_q,
                                   uint8_t* __restrict__ dst_k_scale, uint8_t* __restrict__ dst_v_scale) {
    ssd_copy_body(td, dst_k_q, dst_v_q, dst_k_scale, dst_v_scale);
}

struct KvSsdPlanGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    const KvSsdTierDev* dev[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvSsdPlanGroups) <= 2048, "sm_86 4KB kernel param limit");

struct KvSsdCopyGroups {
    const KvSsdTierDev* dev[kKvResolveMaxGroups];
    uint8_t* dst_k_q[kKvResolveMaxGroups];
    uint8_t* dst_v_q[kKvResolveMaxGroups];
    uint8_t* dst_k_scale[kKvResolveMaxGroups];
    uint8_t* dst_v_scale[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvSsdCopyGroups) <= 2048, "sm_86 4KB kernel param limit");

__global__ void __launch_bounds__(RT) kv_ssd_resolve_plan_groups_kernel(KvSsdPlanGroups pg,
                                                                        const int32_t* __restrict__ ids,
                                                                        const int32_t* __restrict__ steps,
                                                                        int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= pg.ng) return;
    ssd_resolve_plan_body(pg.map[g], pg.dev[g],
                          ids + (long long) pg.first[g] * cap,
                          steps + (long long) pg.first[g] * kStepCount,
                          pg.ntok[g], cap, page_size);
}

__global__ void kv_ssd_copy_groups_kernel(KvSsdCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    ssd_copy_body(cg.dev[g], cg.dst_k_q[g], cg.dst_v_q[g], cg.dst_k_scale[g], cg.dst_v_scale[g]);
}

template <typename T>
bool alloc_pinned_mapped(T*& host_ptr, T*& dev_ptr, size_t count, uint64_t& accounted_bytes, std::string& err,
                         const char* name) {
    const size_t bytes = std::max<size_t>(count * sizeof(T), 64);
    void* h = nullptr;
    void* d = nullptr;
    cudaError_t e = cudaHostAlloc(&h, bytes, cudaHostAllocMapped);
    if (e != cudaSuccess) {
        err = std::string("kv_ssd_tier: cudaHostAlloc(") + name + "): " + cudaGetErrorString(e);
        return false;
    }
    std::memset(h, 0, bytes);
    e = cudaHostGetDevicePointer(&d, h, 0);
    if (e != cudaSuccess) {
        cudaFreeHost(h);
        err = std::string("kv_ssd_tier: cudaHostGetDevicePointer(") + name + "): " + cudaGetErrorString(e);
        return false;
    }
    host_ptr = static_cast<T*>(h);
    dev_ptr = static_cast<T*>(d);
    accounted_bytes += (uint64_t) bytes;
    return true;
}

template <typename T>
bool alloc_device(T*& dev_ptr, size_t count, std::string& err, const char* name) {
    const size_t bytes = std::max<size_t>(count * sizeof(T), 64);
    void* d = nullptr;
    cudaError_t e = cudaMalloc(&d, bytes);
    if (e != cudaSuccess) {
        err = std::string("kv_ssd_tier: cudaMalloc(") + name + "): " + cudaGetErrorString(e);
        return false;
    }
    e = cudaMemset(d, 0, bytes);
    if (e != cudaSuccess) {
        cudaFree(d);
        err = std::string("kv_ssd_tier: cudaMemset(") + name + "): " + cudaGetErrorString(e);
        return false;
    }
    dev_ptr = static_cast<T*>(d);
    return true;
}

}  // namespace

// =============================================================================
// Public API
// =============================================================================

bool kv_ssd_global_init(const KvSsdConfig& cfg, std::string& err) {
    KvSsdGlobalState& g = global_state();
    std::lock_guard<std::mutex> lk(g.init_mu);
    if (g.initialized) return true;

    if (cfg.ram_l2_mib == 0) {
        err = "kv_ssd_global_init: ram_l2_mib must be > 0";
        return false;
    }
    const uint64_t bytes = cfg.ram_l2_mib << 20;
    void* h = nullptr;
    void* d = nullptr;
    cudaError_t e = cudaHostAlloc(&h, (size_t) bytes, cudaHostAllocMapped);
    if (e != cudaSuccess) {
        err = std::string("kv_ssd_global_init: cudaHostAlloc(L2): ") + cudaGetErrorString(e);
        return false;
    }
    e = cudaHostGetDevicePointer(&d, h, 0);
    if (e != cudaSuccess) {
        cudaFreeHost(h);
        err = std::string("kv_ssd_global_init: cudaHostGetDevicePointer(L2): ") + cudaGetErrorString(e);
        return false;
    }

    g.l2_host = static_cast<uint8_t*>(h);
    g.l2_dev = static_cast<uint8_t*>(d);
    g.l2_bytes = bytes;
    g.l2_block_bytes = 0;
    g.l2_cap = 0;
    g.clock_hand = 0;
    g.l2_meta.clear();
    g.ssd_dir = cfg.ssd_dir;

    g.retired_vram_hits = 0;
    g.retired_ring_hits = 0;
    g.retired_ram_l2_hits = 0;
    g.retired_ssd_misses = 0;
    g.retired_fast_path_skips = 0;
    g.ssd_read_bytes.store(0, std::memory_order_relaxed);
    g.ssd_write_bytes.store(0, std::memory_order_relaxed);
    g.ssd_wait_us.store(0, std::memory_order_relaxed);
    g.io_errors.store(0, std::memory_order_relaxed);

    g.stop.store(false, std::memory_order_release);
    for (int i = 0; i < kNumWorkerShards; ++i) {
        g.shards[i].tiers.clear();
        g.shards[i].th = std::thread(worker_shard_loop, i);
    }

    g.initialized = true;
    return true;
}

void kv_ssd_global_shutdown() {
    KvSsdGlobalState& g = global_state();
    std::lock_guard<std::mutex> lk(g.init_mu);
    if (!g.initialized) return;

    g.stop.store(true, std::memory_order_release);
    for (int i = 0; i < kNumWorkerShards; ++i) {
        if (g.shards[i].th.joinable()) g.shards[i].th.join();
        g.shards[i].tiers.clear();
    }
    {
        std::lock_guard<std::mutex> l2_lk(g.l2_mu);
        g.l2_meta.clear();
        g.l2_cap = 0;
        g.l2_block_bytes = 0;
        g.clock_hand = 0;
        if (g.l2_host) {
            cudaFreeHost(g.l2_host);
            g.l2_host = nullptr;
            g.l2_dev = nullptr;
        }
        g.l2_bytes = 0;
    }
    {
        std::lock_guard<std::mutex> t_lk(g.tiers_mu);
        g.all_tiers.clear();
    }
    g.initialized = false;
}

uint64_t kv_ssd_global_ram_bytes() {
    KvSsdGlobalState& g = global_state();
    return g.l2_bytes;
}

KvSsdCounters kv_ssd_global_counters() {
    KvSsdGlobalState& g = global_state();
    KvSsdCounters c{};
    {
        std::lock_guard<std::mutex> lk(g.retired_mu);
        c.vram_hits = g.retired_vram_hits;
        c.ring_hits = g.retired_ring_hits;
        c.ram_l2_hits = g.retired_ram_l2_hits;
        c.ssd_misses = g.retired_ssd_misses;
        c.fast_path_skips = g.retired_fast_path_skips;
    }
    {
        std::lock_guard<std::mutex> lk(g.tiers_mu);
        for (KvSsdTier* t : g.all_tiers) {
            KvSsdDevCtl snap{};
            if (t && t->dev_ctl && cudaMemcpy(&snap, t->dev_ctl, sizeof(snap), cudaMemcpyDeviceToHost) == cudaSuccess) {
                c.vram_hits += snap.vram_hits;
                c.ring_hits += snap.ring_hits;
                c.ram_l2_hits += snap.ram_l2_hits;
                c.ssd_misses += snap.ssd_misses;
                c.fast_path_skips += snap.fast_path_skips;
            }
        }
    }
    c.ssd_read_bytes = g.ssd_read_bytes.load(std::memory_order_relaxed);
    c.ssd_write_bytes = g.ssd_write_bytes.load(std::memory_order_relaxed);
    c.ssd_wait_us = g.ssd_wait_us.load(std::memory_order_relaxed);
    c.io_errors = g.io_errors.load(std::memory_order_relaxed);
    return c;
}

KvSsdTier* kv_ssd_tier_create(int64_t n_blocks, int64_t n_vram_slots, const QsaShapes& s,
                              KvHostPools& out_host_ring_and_scales, std::string& err) {
    KvSsdGlobalState& g = global_state();
    if (!g.initialized) {
        err = "kv_ssd_tier_create: kv_ssd_global_init must be called first";
        return nullptr;
    }
    if (n_blocks <= 0 || n_vram_slots <= 0) {
        err = "kv_ssd_tier_create: n_blocks and n_vram_slots must be > 0";
        return nullptr;
    }
    const int64_t rows = s.n_head_kv * s.page_size;
    const int64_t half_code_bytes = rows * s.head_dim;
    const int64_t block_code_bytes = 2 * half_code_bytes;
    const int64_t scale_run_bytes = rows * (s.head_dim / KV_Q8_GROUP) * 2;
    if (block_code_bytes < 4096 || (block_code_bytes % 4096) != 0) {
        err = "kv_ssd_tier_create: INT8 block_code_bytes must be >= 4096 and a multiple of 4096";
        return nullptr;
    }
    if ((half_code_bytes % 16) != 0 || (scale_run_bytes % 16) != 0) {
        err = "kv_ssd_tier_create: half_code_bytes and scale_run_bytes must be multiples of 16";
        return nullptr;
    }

    // Lazily initialize L2 block geometry on first tier creation.
    {
        std::lock_guard<std::mutex> l2_lk(g.l2_mu);
        if (g.l2_block_bytes == 0) {
            g.l2_block_bytes = (uint32_t) block_code_bytes;
            g.l2_cap = g.l2_bytes / (uint64_t) block_code_bytes;
            if (g.l2_cap == 0) {
                err = "kv_ssd_tier_create: shared RAM L2 too small for even 1 block";
                return nullptr;
            }
            g.l2_meta.assign((size_t) g.l2_cap, L2SlotMeta{});
            g.clock_hand = 0;
        } else if (g.l2_block_bytes != (uint32_t) block_code_bytes) {
            err = "kv_ssd_tier_create: block_code_bytes mismatch across tiers";
            return nullptr;
        }
    }

    KvSsdTier* t = new KvSsdTier();
    t->n_blocks = n_blocks;
    t->n_vram_slots = n_vram_slots;
    t->half_code_bytes = (int32_t) half_code_bytes;
    t->block_code_bytes = (int32_t) block_code_bytes;
    t->scale_run_bytes = (int32_t) scale_run_bytes;

    auto fail_cleanup = [&]() -> KvSsdTier* {
        kv_ssd_tier_destroy(t);
        return nullptr;
    };

    if (!t->store.open(g.ssd_dir, (uint64_t) n_blocks, (uint32_t) block_code_bytes, err)) {
        return fail_cleanup();
    }

    const size_t ring_elems = (size_t) kKvSsdWriteRingBlocks * (size_t) half_code_bytes;
    const size_t scale_elems = (size_t) n_blocks * (size_t) (scale_run_bytes / 2);
    const size_t staging_bytes = (size_t) n_vram_slots * (size_t) block_code_bytes;

    if (!alloc_pinned_mapped(t->ring_k_host, t->ring_k_dev, ring_elems, t->host_pinned_bytes, err, "ring_k") ||
        !alloc_pinned_mapped(t->ring_v_host, t->ring_v_dev, ring_elems, t->host_pinned_bytes, err, "ring_v") ||
        !alloc_pinned_mapped(t->k_scale_host, t->k_scale_dev, scale_elems, t->host_pinned_bytes, err, "k_scale") ||
        !alloc_pinned_mapped(t->v_scale_host, t->v_scale_dev, scale_elems, t->host_pinned_bytes, err, "v_scale") ||
        !alloc_pinned_mapped(t->l2_table_host, t->l2_table_dev, (size_t) n_blocks, t->host_pinned_bytes, err, "l2_table") ||
        !alloc_pinned_mapped(t->staging_host, t->staging_dev, staging_bytes, t->host_pinned_bytes, err, "staging") ||
        !alloc_pinned_mapped(t->pinned_miss_blocks_host, t->pinned_miss_blocks_dev, (size_t) n_vram_slots,
                             t->host_pinned_bytes, err, "pinned_miss_blocks") ||
        !alloc_pinned_mapped(t->pinned_ctl_host, t->pinned_ctl_dev, 1, t->host_pinned_bytes, err, "pinned_ctl")) {
        return fail_cleanup();
    }

    for (int64_t i = 0; i < n_blocks; ++i) t->l2_table_host[i] = -1;
    t->store.register_buffer(t->staging_host, staging_bytes, t->staging_buf_id);

    if (!alloc_device(t->dev_ctl, 1, err, "dev_ctl") ||
        !alloc_device(t->dev_desc, 1, err, "dev_desc") ||
        !alloc_device(t->ram_hit_block, (size_t) n_vram_slots, err, "ram_hit_block") ||
        !alloc_device(t->ram_hit_vram_slot, (size_t) n_vram_slots, err, "ram_hit_vram_slot") ||
        !alloc_device(t->ram_hit_src_slot, (size_t) n_vram_slots, err, "ram_hit_src_slot") ||
        !alloc_device(t->ram_hit_from_ring, (size_t) n_vram_slots, err, "ram_hit_from_ring") ||
        !alloc_device(t->ssd_miss_block, (size_t) n_vram_slots, err, "ssd_miss_block") ||
        !alloc_device(t->ssd_miss_vram_slot, (size_t) n_vram_slots, err, "ssd_miss_vram_slot")) {
        return fail_cleanup();
    }

    KvSsdTierDev desc{};
    desc.dev_ctl = t->dev_ctl;
    desc.pinned_ctl = t->pinned_ctl_dev;
    desc.l2_table = t->l2_table_dev;
    desc.l2_base = g.l2_dev;
    desc.ring_k_q = reinterpret_cast<const uint8_t*>(t->ring_k_dev);
    desc.ring_v_q = reinterpret_cast<const uint8_t*>(t->ring_v_dev);
    desc.k_scale = reinterpret_cast<const uint8_t*>(t->k_scale_dev);
    desc.v_scale = reinterpret_cast<const uint8_t*>(t->v_scale_dev);
    desc.staging = t->staging_dev;
    desc.ram_hit_block = t->ram_hit_block;
    desc.ram_hit_vram_slot = t->ram_hit_vram_slot;
    desc.ram_hit_src_slot = t->ram_hit_src_slot;
    desc.ram_hit_from_ring = t->ram_hit_from_ring;
    desc.ssd_miss_block = t->ssd_miss_block;
    desc.ssd_miss_vram_slot = t->ssd_miss_vram_slot;
    desc.pinned_miss_blocks = t->pinned_miss_blocks_dev;
    desc.half_code_bytes = t->half_code_bytes;
    desc.block_code_bytes = t->block_code_bytes;
    desc.scale_run_bytes = t->scale_run_bytes;

    const cudaError_t ce = cudaMemcpy(t->dev_desc, &desc, sizeof(desc), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        err = std::string("kv_ssd_tier_create: cudaMemcpy(dev_desc): ") + cudaGetErrorString(ce);
        return fail_cleanup();
    }

    // Register with one of the 4 worker shards.
    t->shard_id = (int) (g.next_shard.fetch_add(1, std::memory_order_relaxed) % kNumWorkerShards);
    {
        std::lock_guard<std::mutex> sh_lk(g.shards[t->shard_id].mu);
        g.shards[t->shard_id].tiers.push_back(t);
    }
    {
        std::lock_guard<std::mutex> t_lk(g.tiers_mu);
        g.all_tiers.push_back(t);
    }

    out_host_ring_and_scales = {};
    out_host_ring_and_scales.k_q = t->ring_k_dev;
    out_host_ring_and_scales.v_q = t->ring_v_dev;
    out_host_ring_and_scales.k_scale = t->k_scale_dev;
    out_host_ring_and_scales.v_scale = t->v_scale_dev;
    out_host_ring_and_scales.host_ring_mask = kKvSsdWriteRingMask;
    return t;
}

void kv_ssd_tier_destroy(KvSsdTier* t) {
    if (!t) return;
    KvSsdGlobalState& g = global_state();

    // Unregister from shard first (waits for any in-flight Phase 1/2 on `t`).
    if (t->shard_id >= 0 && t->shard_id < kNumWorkerShards) {
        std::lock_guard<std::mutex> sh_lk(g.shards[t->shard_id].mu);
        auto& vec = g.shards[t->shard_id].tiers;
        vec.erase(std::remove(vec.begin(), vec.end(), t), vec.end());
    }
    // Remove from global tier list & retire its counters.
    {
        std::lock_guard<std::mutex> t_lk(g.tiers_mu);
        auto& vec = g.all_tiers;
        vec.erase(std::remove(vec.begin(), vec.end(), t), vec.end());
    }
    retire_tier_counters(g, t);

    // Purge any shared L2 slots owned by `t`.
    {
        std::lock_guard<std::mutex> l2_lk(g.l2_mu);
        for (L2SlotMeta& m : g.l2_meta) {
            if (m.owner == t) {
                m.owner = nullptr;
                m.block_id = -1;
                m.ref_bit = 0;
                m.dirty = 0;
            }
        }
    }

    t->store.close();

    if (t->dev_ctl) cudaFree(t->dev_ctl);
    if (t->dev_desc) cudaFree(t->dev_desc);
    if (t->ram_hit_block) cudaFree(t->ram_hit_block);
    if (t->ram_hit_vram_slot) cudaFree(t->ram_hit_vram_slot);
    if (t->ram_hit_src_slot) cudaFree(t->ram_hit_src_slot);
    if (t->ram_hit_from_ring) cudaFree(t->ram_hit_from_ring);
    if (t->ssd_miss_block) cudaFree(t->ssd_miss_block);
    if (t->ssd_miss_vram_slot) cudaFree(t->ssd_miss_vram_slot);

    if (t->ring_k_host) cudaFreeHost(t->ring_k_host);
    if (t->ring_v_host) cudaFreeHost(t->ring_v_host);
    if (t->k_scale_host) cudaFreeHost(t->k_scale_host);
    if (t->v_scale_host) cudaFreeHost(t->v_scale_host);
    if (t->l2_table_host) cudaFreeHost(t->l2_table_host);
    if (t->staging_host) cudaFreeHost(t->staging_host);
    if (t->pinned_miss_blocks_host) cudaFreeHost(t->pinned_miss_blocks_host);
    if (t->pinned_ctl_host) cudaFreeHost(t->pinned_ctl_host);

    delete t;
}

void kv_ssd_tier_reset(KvSsdTier* t, void* stream) {
    if (!t) return;
    KvSsdGlobalState& g = global_state();

    if (stream) {
        cudaStreamSynchronize((cudaStream_t) stream);
    } else {
        cudaDeviceSynchronize();
    }

    // Acquire shard lock so worker finishes any in-flight Phase 2 promotion on `t`.
    {
        std::lock_guard<std::mutex> sh_lk(g.shards[t->shard_id].mu);
        retire_tier_counters(g, t);
        {
            std::lock_guard<std::mutex> l2_lk(g.l2_mu);
            for (L2SlotMeta& m : g.l2_meta) {
                if (m.owner == t) {
                    m.owner = nullptr;
                    m.block_id = -1;
                    m.ref_bit = 0;
                    m.dirty = 0;
                }
            }
            for (int64_t i = 0; i < t->n_blocks; ++i) t->l2_table_host[i] = -1;
        }
        t->flushed_block = 0;
        t->last_done_seq = 0;
        t->last_promote_seq = 0;
        t->pending_promote_count = 0;
        std::memset(const_cast<KvSsdPinnedCtl*>(t->pinned_ctl_host), 0, sizeof(KvSsdPinnedCtl));
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        cudaMemsetAsync(t->dev_ctl, 0, sizeof(KvSsdDevCtl), cs);
        cudaStreamSynchronize(cs);
        ck_fatal("tier_reset");
    }
}

uint64_t kv_ssd_tier_host_bytes(const KvSsdTier* t) {
    return t ? t->host_pinned_bytes : 0;
}

void kv_ssd_resolve(KvSsdTier* t, const KvStreamMap& m, const QsaAttnPools& slots,
                    const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                    const QsaShapes& s, void* stream) {
    if (!t || n_q <= 0) return;
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_ssd_resolve: %lld slots is fewer than %d\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    kv_ssd_resolve_plan_kernel<<<1, RT, 0, cs>>>(m, t->dev_desc, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    ck_fatal("resolve_plan");
    kv_ssd_copy_kernel<<<96, 128, 0, cs>>>(t->dev_desc,
                                           (uint8_t*) slots.k_q,
                                           (uint8_t*) slots.v_q,
                                           (uint8_t*) slots.k_scale,
                                           (uint8_t*) slots.v_scale);
    ck_fatal("resolve_copy");
}

void kv_ssd_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_ssd_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    KvSsdPlanGroups pg{};
    KvSsdCopyGroups cg{};
    pg.ng = cg.ng = g.ng;
    for (int i = 0; i < g.ng; ++i) {
        if (!g.ssd[i] || g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl) {
            std::fprintf(stderr, "kv_ssd_resolve_groups: invalid group %d\n", i);
            std::exit(1);
        }
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.ssd[i] == g.ssd[j]) {
                std::fprintf(stderr, "kv_ssd_resolve_groups: duplicate map/tier between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        pg.map[i] = g.map[i];
        pg.dev[i] = g.ssd[i]->dev_desc;
        pg.first[i] = g.first[i];
        pg.ntok[i] = g.ntok[i];
        cg.dev[i] = g.ssd[i]->dev_desc;
        cg.dst_k_q[i] = (uint8_t*) g.slots[i].k_q;
        cg.dst_v_q[i] = (uint8_t*) g.slots[i].v_q;
        cg.dst_k_scale[i] = (uint8_t*) g.slots[i].k_scale;
        cg.dst_v_scale[i] = (uint8_t*) g.slots[i].v_scale;
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    kv_ssd_resolve_plan_groups_kernel<<<(unsigned) g.ng, RT, 0, cs>>>(pg, ids, steps, (int) cap, (int) s.page_size);
    ck_fatal("resolve_plan_groups");
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
    kv_ssd_copy_groups_kernel<<<dim3(copy_x, (unsigned) g.ng), 128, 0, cs>>>(cg);
    ck_fatal("resolve_copy_groups");
}

bool kv_ssd_flush_committed(KvSsdTier* t, int64_t committed_blocks, std::string& err) {
    if (!t) {
        err = "kv_ssd_flush_committed: null tier";
        return false;
    }
    if (committed_blocks > t->n_blocks) {
        err = "kv_ssd_flush_committed: committed_blocks exceeds n_blocks";
        return false;
    }
    if (committed_blocks <= t->flushed_block) return true;
    // Backpressure (spec 4.5): the ring holds kKvSsdWriteRingBlocks blocks, so a span this wide means a block in
    // [flushed_block, committed_blocks) was already overwritten by a later one.  Its bytes are gone, and copying what is
    // there now would serve another block's K/V as valid - fail loudly instead.
    if (committed_blocks - t->flushed_block > (int64_t) (kKvSsdWriteRingBlocks - 256)) {
        err = "kv_ssd_flush_committed: " + std::to_string((long long) (committed_blocks - t->flushed_block)) +
              " blocks to flush exceed the write-ring (" + std::to_string((long long) kKvSsdWriteRingBlocks) +
              "); commit more often or raise the resident window";
        return false;
    }
    // The ring below is copied from pinned HOST memory, which the kernels that wrote it did on some stream.  Sync here
    // rather than in each caller: a caller that forgets would copy bytes the GPU has not written yet and serve them as
    // valid K/V (a wrong answer that changes run to run, never an error).
    {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { err = std::string("kv_ssd_flush_committed: sync: ") + cudaGetErrorString(se); return false; }
    }

    KvSsdGlobalState& g = global_state();
    {
        std::lock_guard<std::mutex> l2_lk(g.l2_mu);
        for (int64_t b = t->flushed_block; b < committed_blocks; ++b) {
            const int64_t r = b & (int64_t) kKvSsdWriteRingMask;
            const uint8_t* src_k = reinterpret_cast<const uint8_t*>(t->ring_k_host) + r * t->half_code_bytes;
            const uint8_t* src_v = reinterpret_cast<const uint8_t*>(t->ring_v_host) + r * t->half_code_bytes;
            if (!l2_put_block_locked(g, t, b, src_k, src_v, nullptr, /*dirty=*/true,
                                     /*allow_skip_pinned=*/false, err)) {
                if (err.empty()) err = "kv_ssd_flush_committed: unable to allocate L2 slot";
                return false;
            }
        }
    }
    t->flushed_block = committed_blocks;
    const cudaError_t ce = cudaMemcpy(&t->dev_ctl->ring_base_block, &committed_blocks, sizeof(int64_t),
                                      cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        err = std::string("kv_ssd_flush_committed: cudaMemcpy(ring_base_block): ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool kv_ssd_read_blocks(KvSsdTier* t, int64_t b0, int64_t b1, void* dst_codes, std::string& err) {
    if (!t) { err = "kv_ssd_read_blocks: null tier"; return false; }
    if (b0 < 0 || b1 < b0 || b1 > t->n_blocks) {
        err = "kv_ssd_read_blocks: block range out of bounds";
        return false;
    }
    if (b1 == b0) return true;
    if (!dst_codes) { err = "kv_ssd_read_blocks: null dst_codes"; return false; }
    {   // blocks at or past flushed_block are copied from the host write-ring: their kernels must have finished
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) { err = std::string("kv_ssd_read_blocks: sync: ") + cudaGetErrorString(se); return false; }
    }

    KvSsdGlobalState& g = global_state();
    uint8_t* dst = static_cast<uint8_t*>(dst_codes);
    const size_t blk_b = (size_t) t->block_code_bytes;
    const size_t half_b = (size_t) t->half_code_bytes;

    struct MissEntry { int64_t block; size_t out_idx; };
    std::vector<MissEntry> misses;

    {
        std::lock_guard<std::mutex> l2_lk(g.l2_mu);
        for (int64_t b = b0; b < b1; ++b) {
            const size_t out_idx = (size_t) (b - b0);
            uint8_t* out_blk = dst + out_idx * blk_b;
            if (b >= t->flushed_block) {
                const int64_t r = b & (int64_t) kKvSsdWriteRingMask;
                std::memcpy(out_blk, reinterpret_cast<const uint8_t*>(t->ring_k_host) + (size_t) r * half_b, half_b);
                std::memcpy(out_blk + half_b, reinterpret_cast<const uint8_t*>(t->ring_v_host) + (size_t) r * half_b, half_b);
            } else {
                const int32_t l2_sl = t->l2_table_host[b];
                if (l2_sl >= 0) {
                    std::memcpy(out_blk, g.l2_host + (size_t) l2_sl * blk_b, blk_b);
                    g.l2_meta[(size_t) l2_sl].ref_bit = 1;
                } else {
                    misses.push_back({b, out_idx});
                }
            }
        }
    }

    if (!misses.empty()) {
        // Use a 4 KiB-aligned bounce buffer in chunks so dst_codes need not be 4 KiB-aligned.
        constexpr size_t kChunk = 256;
        uint8_t* bounce = static_cast<uint8_t*>(strata::platform::kv_ssd_aligned_alloc(kChunk * blk_b, 4096));
        if (!bounce) {
            err = "kv_ssd_read_blocks: aligned_alloc failed";
            return false;
        }
        std::vector<strata::platform::KvSsdReadReq> reqs;
        for (size_t off = 0; off < misses.size(); off += kChunk) {
            const size_t n = std::min<size_t>(kChunk, misses.size() - off);
            reqs.resize(n);
            for (size_t i = 0; i < n; ++i) {
                reqs[i].block_idx = (uint64_t) misses[off + i].block;
                reqs[i].dst_aligned = bounce + i * blk_b;
                reqs[i].bytes = (uint32_t) blk_b;
                reqs[i].tag = (uint32_t) i;
            }
            if (!t->store.read_batch(reqs.data(), (int) n, err)) {
                g.io_errors.fetch_add(1, std::memory_order_relaxed);
                strata::platform::kv_ssd_aligned_free(bounce);
                return false;
            }
            g.ssd_read_bytes.fetch_add((uint64_t) n * (uint64_t) blk_b, std::memory_order_relaxed);
            for (size_t i = 0; i < n; ++i) {
                std::memcpy(dst + misses[off + i].out_idx * blk_b, bounce + i * blk_b, blk_b);
            }
        }
        strata::platform::kv_ssd_aligned_free(bounce);
    }
    return true;
}

bool kv_ssd_write_blocks(KvSsdTier* t, int64_t b0, int64_t b1, const void* src_codes, std::string& err) {
    if (!t) { err = "kv_ssd_write_blocks: null tier"; return false; }
    if (b0 < 0 || b1 < b0 || b1 > t->n_blocks) {
        err = "kv_ssd_write_blocks: block range out of bounds";
        return false;
    }
    if (b1 == b0) return true;
    if (!src_codes) { err = "kv_ssd_write_blocks: null src_codes"; return false; }

    // Preserve any unflushed write-ring blocks in [flushed_block, b0) before advancing flushed_block to b1.
    if (b0 > t->flushed_block) {
        if (!kv_ssd_flush_committed(t, b0, err)) return false;
    }

    KvSsdGlobalState& g = global_state();
    const uint8_t* src = static_cast<const uint8_t*>(src_codes);
    const size_t blk_b = (size_t) t->block_code_bytes;

    {
        std::lock_guard<std::mutex> l2_lk(g.l2_mu);
        for (int64_t b = b0; b < b1; ++b) {
            const uint8_t* blk = src + (size_t) (b - b0) * blk_b;
            if (!l2_put_block_locked(g, t, b, nullptr, nullptr, blk, /*dirty=*/true,
                                     /*allow_skip_pinned=*/false, err)) {
                if (err.empty()) err = "kv_ssd_write_blocks: unable to allocate L2 slot";
                return false;
            }
        }
    }
    if (b1 > t->flushed_block) {
        t->flushed_block = b1;
        const cudaError_t ce = cudaMemcpy(&t->dev_ctl->ring_base_block, &t->flushed_block, sizeof(int64_t),
                                          cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            err = std::string("kv_ssd_write_blocks: cudaMemcpy(ring_base_block): ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool kv_ssd_stage_from_tier(KvSsdTier* t, const QsaAttnPools& stage, int64_t n_blocks,
                            const QsaShapes&, void* stream, std::string& err) {
    if (!t) { err = "kv_ssd_stage_from_tier: null tier"; return false; }
    if (n_blocks <= 0) return true;
    if (n_blocks > t->n_blocks) { err = "kv_ssd_stage_from_tier: n_blocks exceeds tier capacity"; return false; }

    const cudaStream_t cs = (cudaStream_t) stream;
    const size_t sc_bytes = (size_t) n_blocks * (size_t) t->scale_run_bytes;
    cudaError_t ce = cudaMemcpyAsync((void*) stage.k_scale, t->k_scale_host, sc_bytes, cudaMemcpyHostToDevice, cs);
    if (ce == cudaSuccess) ce = cudaMemcpyAsync((void*) stage.v_scale, t->v_scale_host, sc_bytes, cudaMemcpyHostToDevice, cs);
    if (ce != cudaSuccess) {
        err = std::string("kv_ssd_stage_from_tier: scale copy: ") + cudaGetErrorString(ce);
        return false;
    }

    constexpr int64_t kChunk = 256;
    const size_t blk_b = (size_t) t->block_code_bytes;
    const size_t half_b = (size_t) t->half_code_bytes;
    std::vector<uint8_t> packed((size_t) kChunk * blk_b);
    std::vector<uint8_t> k_buf((size_t) kChunk * half_b);
    std::vector<uint8_t> v_buf((size_t) kChunk * half_b);

    for (int64_t b0 = 0; b0 < n_blocks; b0 += kChunk) {
        const int64_t b1 = std::min<int64_t>(n_blocks, b0 + kChunk);
        const int64_t cnt = b1 - b0;
        if (!kv_ssd_read_blocks(t, b0, b1, packed.data(), err)) return false;
        for (int64_t i = 0; i < cnt; ++i) {
            std::memcpy(k_buf.data() + (size_t) i * half_b, packed.data() + (size_t) i * blk_b, half_b);
            std::memcpy(v_buf.data() + (size_t) i * half_b, packed.data() + (size_t) i * blk_b + half_b, half_b);
        }
        ce = cudaMemcpyAsync((uint8_t*) stage.k_q + (size_t) b0 * half_b,
                             k_buf.data(), (size_t) cnt * half_b, cudaMemcpyHostToDevice, cs);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync((uint8_t*) stage.v_q + (size_t) b0 * half_b,
                                 v_buf.data(), (size_t) cnt * half_b, cudaMemcpyHostToDevice, cs);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
        if (ce != cudaSuccess) {
            err = std::string("kv_ssd_stage_from_tier: code copy: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool kv_ssd_unstage_to_tier(KvSsdTier* t, const QsaAttnPools& stage, int64_t b0, int64_t b1,
                            const QsaShapes&, void* stream, std::string& err, bool tail_partial) {
    if (!t) { err = "kv_ssd_unstage_to_tier: null tier"; return false; }
    if (b1 <= b0) return true;
    if (b0 < 0 || b1 > t->n_blocks) { err = "kv_ssd_unstage_to_tier: block range out of bounds"; return false; }

    const cudaStream_t cs = (cudaStream_t) stream;
    const size_t sc_off = (size_t) b0 * (size_t) t->scale_run_bytes;
    const size_t sc_bytes = (size_t) (b1 - b0) * (size_t) t->scale_run_bytes;
    cudaError_t ce = cudaMemcpyAsync(reinterpret_cast<uint8_t*>(t->k_scale_host) + sc_off,
                                     reinterpret_cast<const uint8_t*>(stage.k_scale) + sc_off,
                                     sc_bytes, cudaMemcpyDeviceToHost, cs);
    if (ce == cudaSuccess) {
        ce = cudaMemcpyAsync(reinterpret_cast<uint8_t*>(t->v_scale_host) + sc_off,
                             reinterpret_cast<const uint8_t*>(stage.v_scale) + sc_off,
                             sc_bytes, cudaMemcpyDeviceToHost, cs);
    }
    if (ce != cudaSuccess) {
        err = std::string("kv_ssd_unstage_to_tier: scale copy: ") + cudaGetErrorString(ce);
        return false;
    }

    const int64_t complete_end = tail_partial ? (b1 - 1) : b1;
    constexpr int64_t kChunk = 256;
    const size_t blk_b = (size_t) t->block_code_bytes;
    const size_t half_b = (size_t) t->half_code_bytes;
    if (complete_end > b0) {
        std::vector<uint8_t> k_buf((size_t) kChunk * half_b);
        std::vector<uint8_t> v_buf((size_t) kChunk * half_b);
        std::vector<uint8_t> packed((size_t) kChunk * blk_b);

        for (int64_t cur = b0; cur < complete_end; cur += kChunk) {
            const int64_t end = std::min<int64_t>(complete_end, cur + kChunk);
            const int64_t cnt = end - cur;
            ce = cudaMemcpyAsync(k_buf.data(), reinterpret_cast<const uint8_t*>(stage.k_q) + (size_t) cur * half_b,
                                 (size_t) cnt * half_b, cudaMemcpyDeviceToHost, cs);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(v_buf.data(), reinterpret_cast<const uint8_t*>(stage.v_q) + (size_t) cur * half_b,
                                     (size_t) cnt * half_b, cudaMemcpyDeviceToHost, cs);
            }
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
            if (ce != cudaSuccess) {
                err = std::string("kv_ssd_unstage_to_tier: code copy: ") + cudaGetErrorString(ce);
                return false;
            }
            for (int64_t i = 0; i < cnt; ++i) {
                std::memcpy(packed.data() + (size_t) i * blk_b, k_buf.data() + (size_t) i * half_b, half_b);
                std::memcpy(packed.data() + (size_t) i * blk_b + half_b, v_buf.data() + (size_t) i * half_b, half_b);
            }
            if (!kv_ssd_write_blocks(t, cur, end, packed.data(), err)) return false;
        }
    }

    if (tail_partial) {
        // Keep the partial tail block in the write-ring (and ring_base_block at complete_end)
        // so subsequent decode appends into the same block combine cleanly with prefill cells.
        if (complete_end == b0 && b0 > t->flushed_block) {
            if (!kv_ssd_flush_committed(t, b0, err)) return false;
        }
        const int64_t tail_b = b1 - 1;
        const int64_t r = tail_b & (int64_t) kKvSsdWriteRingMask;
        ce = cudaMemcpyAsync(reinterpret_cast<uint8_t*>(t->ring_k_host) + (size_t) r * half_b,
                             reinterpret_cast<const uint8_t*>(stage.k_q) + (size_t) tail_b * half_b,
                             half_b, cudaMemcpyDeviceToHost, cs);
        if (ce == cudaSuccess) {
            ce = cudaMemcpyAsync(reinterpret_cast<uint8_t*>(t->ring_v_host) + (size_t) r * half_b,
                                 reinterpret_cast<const uint8_t*>(stage.v_q) + (size_t) tail_b * half_b,
                                 half_b, cudaMemcpyDeviceToHost, cs);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
        if (ce != cudaSuccess) {
            err = std::string("kv_ssd_unstage_to_tier: tail ring copy: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

}  // namespace strata::kernels
