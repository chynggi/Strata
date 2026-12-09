// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
// Design informed by:
// - MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI)
// - Basalt PR #1820 (MIT, Copyright (c) 2026 Jesus Gulfo / polackangry)
//
// src/kernels/kv_ssd_tier_stub.cpp - Non-CUDA stub for KvSsdTier (HIP, SYCL, CPU builds).

#include "strata/kernels/kv_ssd_tier.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr const char* kCudaOnlyMsg = "--kv-ssd is currently supported on CUDA only";

}  // namespace

bool kv_ssd_global_init(const KvSsdConfig&, std::string& err) {
    err = kCudaOnlyMsg;
    return false;
}

void kv_ssd_global_shutdown() {}

uint64_t kv_ssd_global_ram_bytes() { return 0; }

KvSsdCounters kv_ssd_global_counters() { return {}; }

KvSsdTier* kv_ssd_tier_create(int64_t, int64_t, const QsaShapes&, KvHostPools&, std::string& err) {
    err = kCudaOnlyMsg;
    return nullptr;
}

void kv_ssd_tier_destroy(KvSsdTier*) {}

void kv_ssd_tier_reset(KvSsdTier*, void*) {}

uint64_t kv_ssd_tier_host_bytes(const KvSsdTier*) { return 0; }

void kv_ssd_resolve(KvSsdTier*, const KvStreamMap&, const QsaAttnPools&,
                    const int32_t*, const int32_t*, int64_t, int64_t,
                    const QsaShapes&, void*) {
    std::fprintf(stderr, "kv_ssd_resolve: %s\n", kCudaOnlyMsg);
    std::exit(1);
}

void kv_ssd_resolve_groups(const KvResolveGroups&, const int32_t*, const int32_t*,
                           int64_t, const QsaShapes&, void*) {
    std::fprintf(stderr, "kv_ssd_resolve_groups: %s\n", kCudaOnlyMsg);
    std::exit(1);
}

bool kv_ssd_flush_committed(KvSsdTier*, int64_t, std::string& err) {
    err = kCudaOnlyMsg;
    return false;
}

bool kv_ssd_stage_from_tier(KvSsdTier*, const QsaAttnPools&, int64_t,
                            const QsaShapes&, void*, std::string& err) {
    err = kCudaOnlyMsg;
    return false;
}

bool kv_ssd_unstage_to_tier(KvSsdTier*, const QsaAttnPools&, int64_t, int64_t,
                            const QsaShapes&, void*, std::string& err, bool) {
    err = kCudaOnlyMsg;
    return false;
}

bool kv_ssd_read_blocks(KvSsdTier*, int64_t, int64_t, void*, std::string& err) {
    err = kCudaOnlyMsg;
    return false;
}

bool kv_ssd_write_blocks(KvSsdTier*, int64_t, int64_t, const void*, std::string& err) {
    err = kCudaOnlyMsg;
    return false;
}

}  // namespace strata::kernels
