// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 VecSzn and the PolyStrata contributors
//
// Design informed by:
// - MiniMax MFlashKV (MIT, Copyright (c) 2026 MiniMax-AI)
// - Basalt PR #1820 (MIT, Copyright (c) 2026 Jesus Gulfo / polackangry)
//
// src/q4lite/q4_kv_ssd_parity.cpp - strata-q4-lite's --kv-ssd attention against the full-VRAM INT8 attention (--kv int8), bit for bit, with
// no model file: synthetic projections and gammas at the q4_lite geometry.  The context is longer than the VRAM window and the shared RAM L2
// is 1 MiB (256 blocks), so the write-ring, the L2 and the SSD files all serve blocks.  Covered: attn_run (prompt chunks through the staging
// pool, a one-row run through the resolve, verify windows + attn_rollback), attn_decode_dev, attn_decode_batch_slots (two slots, grouped resolve).
// Usage: q4_kv_ssd_parity [DIR] (the folder of the tier's temporary files; default: the OS temporary folder).

#include "q4_attn.hpp"

#include "strata/kernels/kv_ssd_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::q4lite;
namespace K = strata::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "q4_kv_ssd_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
void ok(bool b, const std::string& err, const char* w) {
    if (!b) {
        std::fprintf(stderr, "q4_kv_ssd_parity: %s: %s\n", w, err.c_str());
        std::exit(2);
    }
}
void* dalloc(size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes + 256), "cudaMalloc");
    ck(cudaMemset(p, 0, bytes + 256), "cudaMemset");
    return p;
}

constexpr int kMaxCtx = 16384;       // 4096 blocks per layer
constexpr int kResident = 4096;      // the VRAM window: 1024 slots (the least kv_ssd_resolve takes)
constexpr int kMaxN = 1024;          // the largest prompt chunk

struct Side {
    AttnScratch sc;
    AttnDecodeDev dd;
    float* out = nullptr;
};

struct Inputs {
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* ix = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
    std::printf("q4_kv_ssd_parity: strata-q4-lite --kv-ssd attention vs full-VRAM --kv int8\n");
    const std::string ssd_dir = argc > 1 ? argv[1] : "";   // the folder of the tier's files (default: the OS temporary folder)
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("  no CUDA device found, skipping\n");
        return 77;
    }
    std::string err;
    const AttnShape s;
    cudaStream_t cs = nullptr;   // the attention kernels take a real stream
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "cudaStreamCreate");
    ok(attn_set_kv_format(kKvInt8), "", "attn_set_kv_format(int8)");
    ok(attn_global_init(s, kMaxCtx, err), err, "attn_global_init");
    // 1 MiB shared RAM L2 = 256 blocks of 4 KiB for 3 layers of up to 4096 blocks: most blocks live in the SSD files.  The engine's own init
    // (attn_state_assign_ssd) finds the store initialized and keeps it.
    {
        K::KvSsdConfig cfg;
        cfg.ram_l2_mib = 1;
        cfg.ssd_dir = ssd_dir;
        ok(K::kv_ssd_global_init(cfg, err), err, "kv_ssd_global_init");
    }
    attn_set_kv_ssd(true, kResident, 64, ssd_dir);
    ok(attn_kv_ssd(), "", "attn_kv_ssd");

    // three layers' states per side: [0] the single-request layer, [1], [2] two batch slots
    AttnState ref[3], ssd[3];
    const size_t rb = attn_state_bytes(s, kMaxCtx), sb = attn_state_bytes_ssd(s, kMaxCtx);
    std::printf("  state bytes: full VRAM %.2f MiB, --kv-ssd %.2f MiB (window %d cells of %d)\n", rb / 1048576.0, sb / 1048576.0, kResident, kMaxCtx);
    if (sb >= rb) { std::fprintf(stderr, "q4_kv_ssd_parity: the --kv-ssd state is not smaller\n"); return 1; }
    for (int i = 0; i < 3; ++i) {
        ok(attn_state_assign(s, kMaxCtx, dalloc(rb), ref[i]), "", "attn_state_assign");
        ok(attn_state_assign_ssd(s, kMaxCtx, dalloc(sb), ssd[i], err), err, "attn_state_assign_ssd");
        if (!ssd[i].ssd_tier || ssd[i].kv_resident_pages != kResident / 4) { std::fprintf(stderr, "q4_kv_ssd_parity: no tier\n"); return 1; }
        attn_state_reset(s, ref[i], cs);
        attn_state_reset(s, ssd[i], cs);
    }
    ck(cudaDeviceSynchronize(), "init");

    // gammas 1 + w, |w| small
    std::mt19937 rng(20261209u);
    std::uniform_real_distribution<float> uw(-0.2f, 0.2f), ux(-1.0f, 1.0f);
    auto upload = [&](float* d, size_t n, std::uniform_real_distribution<float>& u) {
        std::vector<float> h(n);
        for (float& x : h) x = u(rng);
        ck(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice), "upload");
    };
    float* gam = (float*) dalloc((size_t) (2 * s.hd + 2 * s.ixd) * 4);
    {
        std::vector<float> h((size_t) (2 * s.hd + 2 * s.ixd));
        for (float& x : h) x = 1.0f + uw(rng);
        ck(cudaMemcpy(gam, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "gammas");
    }
    const AttnWeights w{gam, gam + s.hd, gam + 2 * s.hd, gam + 2 * s.hd + s.ixd};

    Side side[2];
    for (Side& x : side) {
        ok(attn_scratch_assign(s, kMaxN, kMaxCtx, dalloc(attn_scratch_bytes(s, kMaxN, kMaxCtx)), x.sc), "", "attn_scratch_assign");
        ok(attn_decode_dev_assign(dalloc(attn_decode_dev_bytes()), x.dd), "", "attn_decode_dev_assign");
        x.out = (float*) dalloc((size_t) kMaxN * s.q_width() * 4);
    }
    Inputs in;
    in.q = (float*) dalloc((size_t) kMaxN * 2 * s.q_width() * 4);
    in.k = (float*) dalloc((size_t) kMaxN * s.kv_width() * 4);
    in.v = (float*) dalloc((size_t) kMaxN * s.kv_width() * 4);
    in.ix = (float*) dalloc((size_t) kMaxN * s.ix_width() * 4);
    auto new_inputs = [&](int n) {
        upload(in.q, (size_t) n * 2 * s.q_width(), ux);
        upload(in.k, (size_t) n * s.kv_width(), ux);
        upload(in.v, (size_t) n * s.kv_width(), ux);
        upload(in.ix, (size_t) n * s.ix_width(), ux);
    };

    long long compared = 0, diverged = 0, calls = 0;
    auto compare = [&](int n, const char* what) {
        ck(cudaDeviceSynchronize(), what);
        const size_t cnt = (size_t) n * s.q_width();
        std::vector<float> a(cnt), b(cnt);
        ck(cudaMemcpy(a.data(), side[0].out, cnt * 4, cudaMemcpyDeviceToHost), "read ref");
        ck(cudaMemcpy(b.data(), side[1].out, cnt * 4, cudaMemcpyDeviceToHost), "read ssd");
        long long d = 0;
        for (size_t i = 0; i < cnt; ++i) d += std::memcmp(&a[i], &b[i], 4) != 0;
        if (d > 0 && diverged == 0) std::fprintf(stderr, "  first divergence: %s (%lld of %zu values)\n", what, d, cnt);
        compared += (long long) cnt;
        diverged += d;
        ++calls;
    };
    auto commit = [&](const AttnState& st, int cells, const char* what) { ok(attn_kv_ssd_commit(st, cells, cs, err), err, what); };

    // ---- 1. attn_run: prompt chunks (the staging path for N > 16, the resolve path for N <= 16), odd lengths so blocks end mid-chunk
    int pos = 0;
    const int chunks[] = {1024, 1024, 7, 1024, 13, 1021, 1024, 1024, 3, 1024, 1024, 517, 16, 1};
    for (const int n : chunks) {
        new_inputs(n);
        ok(attn_run(s, w, ref[0], side[0].sc, in.q, in.k, in.v, in.ix, n, pos, side[0].out, cs, err), err, "attn_run ref");
        commit(ssd[0], pos, "commit (prompt)");
        ok(attn_run(s, w, ssd[0], side[1].sc, in.q, in.k, in.v, in.ix, n, pos, side[1].out, cs, err), err, "attn_run ssd");
        compare(n, "attn_run");
        pos += n;
    }
    std::printf("  attn_run: %d prompt cells in %zu chunks\n", pos, sizeof chunks / sizeof chunks[0]);

    // ---- 2. attn_decode_dev: one token at a time, the committed cells flushed out of the write-ring as the engine does before each graph launch
    const int n_dec = 600;
    for (int t = 0; t < n_dec; ++t, ++pos) {
        new_inputs(1);
        commit(ssd[0], pos, "commit (decode)");
        attn_decode_set_pos(s, side[0].dd, pos, cs);
        attn_decode_set_pos(s, side[1].dd, pos, cs);
        ok(attn_decode_dev(s, w, ref[0], side[0].sc, side[0].dd, in.q, in.k, in.v, in.ix, side[0].out, cs, err), err, "attn_decode_dev ref");
        ok(attn_decode_dev(s, w, ssd[0], side[1].sc, side[1].dd, in.q, in.k, in.v, in.ix, side[1].out, cs, err), err, "attn_decode_dev ssd");
        compare(1, "attn_decode_dev");
    }
    // a prompt chunk after decode: the staged prefix has a flushed part, a ring part and a partial block
    for (const int n : {9, 600}) {
        new_inputs(n);
        commit(ssd[0], pos, "commit (late prompt)");
        ok(attn_run(s, w, ref[0], side[0].sc, in.q, in.k, in.v, in.ix, n, pos, side[0].out, cs, err), err, "attn_run ref (late)");
        ok(attn_run(s, w, ssd[0], side[1].sc, in.q, in.k, in.v, in.ix, n, pos, side[1].out, cs, err), err, "attn_run ssd (late)");
        compare(n, "attn_run (after decode)");
        pos += n;
    }
    for (int t = 0; t < 50; ++t, ++pos) {
        new_inputs(1);
        commit(ssd[0], pos, "commit (decode 2)");
        attn_decode_set_pos(s, side[0].dd, pos, cs);
        attn_decode_set_pos(s, side[1].dd, pos, cs);
        ok(attn_decode_dev(s, w, ref[0], side[0].sc, side[0].dd, in.q, in.k, in.v, in.ix, side[0].out, cs, err), err, "attn_decode_dev ref");
        ok(attn_decode_dev(s, w, ssd[0], side[1].sc, side[1].dd, in.q, in.k, in.v, in.ix, side[1].out, cs, err), err, "attn_decode_dev ssd");
        compare(1, "attn_decode_dev (after late prompt)");
    }
    std::printf("  attn_decode_dev: %d tokens, context %d\n", n_dec + 50, pos);

    // ---- 2b. verify windows through attn_run (vb): more rows than the VRAM window resolves, so they run staged; part of each is kept (attn_rollback)
    AttnVerifyBuf vb[2];
    for (AttnVerifyBuf& x : vb) ok(attn_verify_assign(s, dalloc(attn_verify_bytes(s)), x), "", "attn_verify_assign");
    int n_win = 0;
    for (const int n : {5, 16, 3, 9}) {
        const int keep = n / 2;
        new_inputs(n);
        ok(attn_run(s, w, ref[0], side[0].sc, in.q, in.k, in.v, in.ix, n, pos, side[0].out, cs, err, AttnOptions(), &vb[0]), err, "attn_run ref (window)");
        ok(attn_run(s, w, ssd[0], side[1].sc, in.q, in.k, in.v, in.ix, n, pos, side[1].out, cs, err, AttnOptions(), &vb[1]), err, "attn_run ssd (window)");
        compare(n, "attn_run (verify window)");
        ok(attn_rollback(s, w, ref[0], side[0].sc, vb[0], keep, cs, err), err, "attn_rollback ref");
        ok(attn_rollback(s, w, ssd[0], side[1].sc, vb[1], keep, cs, err), err, "attn_rollback ssd");
        pos += keep;
        ++n_win;
        for (int t = 0; t < 7; ++t, ++pos) {   // decode after the window: the kept cells and the overwritten rejected ones
            new_inputs(1);
            commit(ssd[0], pos, "commit (decode 3)");
            attn_decode_set_pos(s, side[0].dd, pos, cs);
            attn_decode_set_pos(s, side[1].dd, pos, cs);
            ok(attn_decode_dev(s, w, ref[0], side[0].sc, side[0].dd, in.q, in.k, in.v, in.ix, side[0].out, cs, err), err, "attn_decode_dev ref");
            ok(attn_decode_dev(s, w, ssd[0], side[1].sc, side[1].dd, in.q, in.k, in.v, in.ix, side[1].out, cs, err), err, "attn_decode_dev ssd");
            compare(1, "attn_decode_dev (after a window)");
        }
    }
    std::printf("  attn_run verify windows: %d (part kept), context %d\n", n_win, pos);

    // ---- 3. attn_decode_batch_slots: two slots at different positions, after their own prompts
    int bpos[2] = {0, 0};
    const int plen[2] = {6001, 7310};
    for (int k = 0; k < 2; ++k) {
        while (bpos[k] < plen[k]) {
            const int n = std::min(kMaxN, plen[k] - bpos[k]);
            new_inputs(n);
            ok(attn_run(s, w, ref[1 + k], side[0].sc, in.q, in.k, in.v, in.ix, n, bpos[k], side[0].out, cs, err), err, "attn_run ref (slot)");
            ok(attn_run(s, w, ssd[1 + k], side[1].sc, in.q, in.k, in.v, in.ix, n, bpos[k], side[1].out, cs, err), err, "attn_run ssd (slot)");
            compare(n, "attn_run (slot prompt)");
            bpos[k] += n;
        }
    }
    const int n_batch = 300;
    for (int t = 0; t < n_batch; ++t) {
        new_inputs(2);
        for (int k = 0; k < 2; ++k) commit(ssd[1 + k], bpos[k], "commit (batch)");
        const AttnState* rs[2] = {&ref[1], &ref[2]};
        const AttnState* ss[2] = {&ssd[1], &ssd[2]};
        ok(attn_decode_batch_slots(s, w, rs, side[0].sc, in.q, in.k, in.v, in.ix, 2, bpos, side[0].out, cs, err), err, "attn_decode_batch_slots ref");
        ok(attn_decode_batch_slots(s, w, ss, side[1].sc, in.q, in.k, in.v, in.ix, 2, bpos, side[1].out, cs, err), err, "attn_decode_batch_slots ssd");
        compare(2, "attn_decode_batch_slots");
        ++bpos[0];
        ++bpos[1];
    }
    std::printf("  attn_decode_batch_slots: %d steps of 2 slots, contexts %d and %d\n", n_batch, bpos[0], bpos[1]);

    const K::KvSsdCounters c = K::kv_ssd_global_counters();
    std::printf("  tier: vram_hits=%llu ring_hits=%llu ram_l2_hits=%llu ssd_misses=%llu ssd_read_mib=%.2f ssd_write_mib=%.2f io_errors=%llu\n",
                (unsigned long long) c.vram_hits, (unsigned long long) c.ring_hits, (unsigned long long) c.ram_l2_hits,
                (unsigned long long) c.ssd_misses, c.ssd_read_bytes / 1048576.0, c.ssd_write_bytes / 1048576.0, (unsigned long long) c.io_errors);
    std::printf("  compared %lld output values in %lld calls: %lld divergent\n", compared, calls, diverged);
    int failures = 0;
    if (diverged != 0) ++failures;
    if (c.ssd_misses == 0 || c.ram_l2_hits == 0 || c.ring_hits == 0) {
        std::fprintf(stderr, "  the run did not exercise every tier (ring, RAM L2, SSD)\n");
        ++failures;
    }
    if (c.io_errors != 0) ++failures;
    for (AttnState& x : ssd) attn_state_free(x);
    K::kv_ssd_global_shutdown();
    attn_global_release();
    std::printf(failures ? "FAIL (%d failures)\n" : "PASS\n", failures);
    return failures ? 1 : 0;
}
