// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "../ncx/ncx_vision.hpp"
#include "nc_engine.hpp"
#include "nc_gguf.hpp"
#include "nc_tekken.hpp"

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    const int V = (int)logits.size();
    if (temp <= 0.0f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[(size_t)i] > bv) { bv = logits[(size_t)i]; best = i; }
        }
        return best;
    }

    float max_l = logits[0];
    for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
    const float inv_t = 1.0f / temp;

    // Pre-filter candidates using min_p in log-space for fast O(V) sampling over 262k vocab
    float min_logit_cut = -1e30f;
    if (min_p > 0.0f && min_p < 1.0f) {
        min_logit_cut = max_l + temp * std::log(min_p);
    }
    std::vector<std::pair<float, int>> cands;
    cands.reserve(4096);
    for (int i = 0; i < V; ++i) {
        float l = logits[(size_t)i];
        if (l >= min_logit_cut) cands.push_back({l, i});
    }
    if (cands.empty()) {
        int best = 0;
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > logits[(size_t)best]) best = i;
        return best;
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)top_p) { keep = i + 1; break; }
        }
    }
    double kept_sum = 0.0;
    for (size_t i = 0; i < keep; ++i) kept_sum += probs[i];
    std::uniform_real_distribution<double> dist(0.0, kept_sum);
    double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return cands[i].second;
    }
    return cands[keep - 1].second;
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n\n"
        "Options:\n"
        "  --model DIR            HF checkpoint directory (params.json, tekken.json, consolidated-*.safetensors)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --dense-quant MODE     bf16 (default), fp8, q8, head, fp8+q8, fp8+head, q8+head, all, q8all\n"
        "                         Q6 presets: q6gdp, q6trunk, q6all (+ LM head)\n"
        "  --split-fast           Official sm86 split kernels and fixed routing (implies stable)\n"
        "  --split-early-cpu      Publish verified sparse decode batches to the CPU in one pass\n"
        "  --split-pipe           Pipeline fully resident split prefill with --graphs\n"
        "  --stage-min N          Stage cold MXFP4 experts on GPU for batches >= N (N >= 5)\n"
        "  --stage-batch N        Experts per staging slab (1..48, default 48)\n"
        "  --stage-warm N         Experimental frequency warmup from staging, changes placement\n"
        "  --cache-warm N         Live D2D swaps/layer/chunk (requires --stage-min; default 0)\n"
        "  --cache-budget N       Live async swaps per decode step (0..28; default 0)\n"
        "  --freeze-cache         Disable all promotions, including --stage-warm and --promote\n"
        "  --cpu-q8               AVX2 Q8 activations for split CPU experts\n"
        "  --expert-profile FILE  Static counts, one layer prefix and 512 counts per line\n"
        "  --route-trace FILE     Record nonresident layer top-k IDs\n"
        "  --fixed-slots N        Require N expert slots per MoE in paired static tests\n"
        "  --last-slots N         Override last device trunk slots on split-fast\n"
        "  --draft-slots N        Reserve N slots for the draft MoE on split-fast\n"
        "  --mtp-floor F          Stop before a draft with top-1 probability below F (0..1)\n"
        "  --reclaim-prefill      Reuse WY and staging space for decode-only trunk slots\n"
        "  --route-packet         Single D2H of routes and latent for split decode\n"
        "  --split-segments       Capture GDP mixer segments on partial split\n"
        "  --split-profile        Log split allocation details and collect timing counters\n"
        "  --stable               Fixed ordering for MoE and DSA (freeze placement for exact tests)\n"
        "  --placement MODE       auto, split, tp4 (official Nano only)\n"
        "  --tp-replicate-shared  1 or 0 for replicated or sharded shared experts\n"
        "  --mtp-drafts K         TP4 draft count, 1..5 (default 3)\n"
        "  --tp-wire TYPE         fp32 or bf16 collective wire precision\n"
        "  --tp-mx-q8 0|1          Q8 routed decode and verify (auto with q8all and Q6)\n"
        "  --tp-wy 0|1             Chunked GDP prefill for 64+ tokens\n"
        "  --tp-pack 0|1           Pack Q8 at normalization epilogues\n"
        "  --tp-pack-relu 0|1      Also pack Q8 at W1 (experimental)\n"
        "  --tp-parallel 0|1       Pin four parallel launch threads with --graphs\n"
        "  --tp-local 0|1         Fuse shared expert update and next readers\n"
        "  --tp-wide 0|1           Fuse FP32 T=1 butterfly and wide read\n"
        "  --tp-wide-verify 0|1   Also fuse FP32 verification up to 4 rows\n"
        "  --tp-rsag 0|1           Reduce-scatter and all-gather at 256+ prefill rows\n"
        "  --tp-pp-bf16 0|1        BF16 prefill for chunks above 6 rows\n"
        "  --tp-stripes N          Prefill CTAs, 16, 32 or 64\n"
        "  --graphs               Full-resident CUDA graph decode and verify, implies --stable\n"
        "  --gpus N               Number of GPUs (1 to 8, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (keeps all dense/KV on GPU0, MoE tier on ID)\n"
        "  --peer-direct 0|1      Direct PCIe mapped-flag signal for --peer-device (default: env STRATA_PEER_DIRECT_SIGNAL)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: 8192)\n"
        "  --chunk N              Prefill chunk size (default: 256)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 1.25)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --dmtp5 FILE           Use distilled Nano slots with native MTP (split)\n"
        "  --draft-vocab-file FILE  Enable two-bit DMTP5 and LiteTree with draft32k IDs\n"
        "  --mtp-depth K          Alias for --mtp-drafts, split 1..3, DMTP5 1..5\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --cvec FILE            Project wide residual streams using an NCV1 basis\n"
        "  --cvec-scale F         Multiply per-direction strengths (default: 1.0)\n"
        "  --cvec-layers A B      Inclusive block range (default: all blocks)\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --vision-native        Load Nano BF16 vision weights for Terminal image requests\n"
        "  --prefix-cache         Reuse text prefixes in single GPU split-fast serve mode (graphs off)\n"
        "  --terminal-protocol    Emit Strata Terminal T, PP and DONE records with --serve\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    const bool is_gguf = GgufDir::is_gguf_path(model_dir);
    size_t n_shards = 0, n_tensors = 0;
    if (is_gguf) {
        GgufDir gd;
        if (!gd.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        cfg = gd.cfg;
        n_shards = gd.shard_paths.size();
        n_tensors = gd.tensors.size();
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk-Nano-95B-A7B\n");
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f, MXFP4\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    std::printf("%s:        %zu shards, %zu tensors\n", is_gguf ? "gguf" : "safetensors", n_shards, n_tensors);
    return 0;
}

static bool encode_images(NcxVision& vision, const std::vector<std::string>& paths,
                          size_t expected, std::vector<uint16_t>& embeddings, std::string& err) {
    for (const auto& path : paths) {
        int h=0, w=0, gh=0, gw=0;
        std::vector<float> pixels;
        std::vector<uint16_t> rows;
        if (!ncx_load_image_rgb(path, 0, 0, pixels, &h, &w)) { err = "cannot decode image"; return false; }
        if (!vision.encode(pixels.data(), h, w, rows, gh, gw, err)) return false;
        if (rows.size() != size_t(gh)*gw*3072 || embeddings.size()+rows.size() > expected*3072) {
            err = "unexpected image grid"; return false;
        }
        embeddings.insert(embeddings.end(), rows.begin(), rows.end());
    }
    if (embeddings.size() != expected*3072) { err = "image_token_count"; return false; }
    return true;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts, bool terminal, NcxVision* vision, bool cache) {
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    std::printf("INFO engine=%s images=%d arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d vram_experts=%d/%d mtp=%d\n",
                vision ? "nano-sm86" : "strata-nemochonk-serve-0", int(vision != nullptr),
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, opts.max_chunk,
                pl.total_vram_experts, pl.total_moe_experts, (int)pl.mtp_loaded);
    std::printf(terminal ? "READY %d\n" : "READY %d 2\n", opts.max_ctx);
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) == 0) {
            std::istringstream iss(line.substr(4));
            int max_new = 128;
            iss >> max_new;
            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            uint64_t seed = 42;
            std::string tok_csv;
            std::vector<std::string> paths;
            std::string tok;
            while (iss >> tok) {
                if (tok.rfind("temperature=", 0) == 0) temp = std::stof(tok.substr(12));
                else if (tok.rfind("top_p=", 0) == 0) top_p = std::stof(tok.substr(6));
                else if (tok.rfind("min_p=", 0) == 0) min_p = std::stof(tok.substr(6));
                else if (tok.rfind("top_k=", 0) == 0) top_k = std::stoi(tok.substr(6));
                else if (tok.rfind("seed=", 0) == 0) seed = std::stoull(tok.substr(5));
                else if (tok.rfind("image=", 0) == 0) {
                    std::string path;
                    for (size_t i = 6; i < tok.size(); ++i) {
                        if (tok.compare(i, 3, "%20") == 0) { path += ' '; i += 2; }
                        else if (tok.compare(i, 3, "%25") == 0) { path += '%'; i += 2; }
                        else path += tok[i];
                    }
                    paths.push_back(path);
                }
                else tok_csv = tok;
            }
            auto ids = parse_csv_ints(tok_csv);
            if (terminal && (ids.size() >= size_t(opts.max_ctx) || max_new < 0 ||
                             size_t(max_new) > size_t(opts.max_ctx) - ids.size())) {
                std::puts("ERR prompt_exceeds_ctx");
                std::fflush(stdout);
                continue;
            }
            if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }

            eng.reset_stats();
            std::mt19937_64 rng(seed);
            std::vector<float> logits;
            int next_id = 0;
            std::string err;
            std::vector<uint16_t> embeddings;
            auto t0 = std::chrono::steady_clock::now();
            if (!paths.empty() && (!vision || !encode_images(*vision, paths, std::count(ids.begin(), ids.end(), 10), embeddings, err))) {
                std::printf("ERR image_failed %s\n", vision ? err.c_str() : "vision disabled");
                std::fflush(stdout);
                continue;
            }
            int reused = 0;
            auto last_pp = t0;
            auto report = [&](int read, int hit) {
                if (!terminal) return;
                auto now = std::chrono::steady_clock::now();
                if (read==hit) std::printf("RESUME %d\n",hit);
                else if (now-last_pp < std::chrono::milliseconds(250)) return;
                double sec = std::chrono::duration<double>(now-t0).count();
                std::printf("PP %d %zu %.2f %.2f\n",read,ids.size(),sec*1000,(read-hit)/std::max(1e-9,sec));
                std::fflush(stdout);
                last_pp = now;
            };
            if (!eng.prefill_prompt(ids, paths.empty() ? nullptr : &embeddings, cache,
                                    temp>0 ? &logits : nullptr, next_id, reused, report, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            auto t1 = std::chrono::steady_clock::now();
            double pp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (terminal)
                std::fprintf(stderr,"[nc] prompt=%zu reused=%d read=%zu pp_ms=%.2f staged_GiB=%.2f\n",
                             ids.size(),reused,ids.size()-reused,pp_ms,eng.stats().staged_bytes/1073741824.0);
            if (terminal)
                std::printf("PP %zu %zu %.2f %.2f\n", ids.size(), ids.size(), pp_ms,
                            (ids.size()-reused) * 1000.0 / std::max(0.001, pp_ms));
            else std::printf("PP %zu %.2f\n", ids.size(), pp_ms);
            std::fflush(stdout);

            int gen_cnt = 0;
            bool eos = false, failed = false;
            auto emit = [&](int id) {
                std::printf(terminal ? "T %d\n" : "TOK %d\n", id);
                std::fflush(stdout);
                ++gen_cnt;
                eos = id == TekkenTokenizer::ID_EOS;
                return eos || gen_cnt >= max_new;
            };
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                if (emit(next_id)) break;
                if (paths.empty() && opts.load_mtp && (temp <= 0.0f || !opts.dmtp5_file.empty())) {
                    std::vector<int> step_toks;
                    bool ok = temp > 0.0f
                        ? eng.step_mtp_sampled(next_id, std::min(opts.mtp_depth, max_new-gen_cnt-1), step_toks, err,
                            [&](const std::vector<float>& row) { return sample_logits(row,temp,top_p,min_p,top_k,rng); })
                        : eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err);
                    if (!ok) {
                        failed = true;
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        break;
                    }
                    bool stop = false;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        int tid = step_toks[si];
                        if (si + 1 < step_toks.size()) {
                            if (emit(tid)) { stop = true; break; }
                        } else {
                            next_id = tid;
                        }
                    }
                    if (stop) break;
                } else {
                    if (!eng.forward_tokens(&next_id, 1, temp > 0.0f,
                                            temp > 0.0f ? &logits : nullptr, &next_id, err)) {
                        failed = true;
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        break;
                    }
                    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
                }
            }
            auto tg1 = std::chrono::steady_clock::now();
            double tg_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
            if (terminal && failed) continue;
            if (!opts.dmtp5_file.empty() && eng.stats().mtp_steps) {
                const auto& s = eng.stats();
                std::fprintf(stderr, "[nc] DMTP5 temp=%.3f tree_changes=%llu/%llu steps=%llu accepted=%llu/%llu verify_widths=%llu,%llu,%llu,%llu,%llu,%llu\n",
                    temp, (unsigned long long)s.tree_changes, (unsigned long long)s.tree_slots,
                    (unsigned long long)s.mtp_steps, (unsigned long long)s.mtp_accepted, (unsigned long long)s.mtp_drafted,
                    (unsigned long long)s.widths[0], (unsigned long long)s.widths[1], (unsigned long long)s.widths[2],
                    (unsigned long long)s.widths[3], (unsigned long long)s.widths[4], (unsigned long long)s.widths[5]);
            }
            if (terminal)
                std::printf("DONE %d %zu %.2f %.2f %s %llu %llu %d\n", gen_cnt, ids.size(), pp_ms, tg_ms,
                            eos ? "stop" : "length", (unsigned long long)eng.stats().mtp_accepted,
                            (unsigned long long)eng.stats().mtp_drafted, reused);
            else std::printf("DONE %d %.2f\n", gen_cnt, tg_ms);
            std::fflush(stdout);
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv;
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int bench_tg = 128;
    int bench_repeats = 1;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool do_info = false, do_bench = false, do_serve = false;
    bool prefix_cache = false;
    bool terminal_protocol = false, native_vision = false, depth_set = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        auto toggle=[&](auto& field){
            auto v=nx();
            if(v!="0" && v!="1"){ std::fprintf(stderr,"%s expects 0 or 1\n",a.c_str()); std::exit(1); }
            field=v=="1";
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--dense-quant") opts.dense_quant = nx();
        else if (a == "--split-fast") opts.split_fast = true;
        else if (a == "--split-early-cpu") opts.split_early_cpu = true;
        else if (a == "--split-pipe") opts.split_pipe = true;
        else if (a == "--stage-min") opts.stage_min = std::stoi(nx());
        else if (a == "--stage-batch") opts.stage_batch = std::stoi(nx());
        else if (a == "--stage-warm") opts.stage_warm = std::stoi(nx());
        else if (a == "--cache-warm") opts.cache_warm = std::stoi(nx());
        else if (a == "--cache-budget") opts.cache_budget = std::stoi(nx());
        else if (a == "--freeze-cache") opts.freeze_cache = true;
        else if (a == "--cpu-q8") opts.cpu_q8 = true;
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--route-trace") opts.route_trace = nx();
        else if (a == "--fixed-slots") opts.fixed_slots = std::stoi(nx());
        else if (a == "--last-slots") opts.last_slots = std::stoi(nx());
        else if (a == "--draft-slots") opts.draft_slots = std::stoi(nx());
        else if (a == "--mtp-floor") opts.mtp_floor = std::stof(nx());
        else if (a == "--reclaim-prefill") opts.reclaim_prefill = true;
        else if (a == "--route-packet") opts.route_packet = true;
        else if (a == "--split-segments") opts.split_segments = true;
        else if (a == "--split-profile") opts.split_profile = true;
        else if (a == "--stable") opts.stable = true;
        else if (a == "--placement") opts.placement = nx();
        else if (a == "--tp-wire") opts.tp_wire = nx();
        else if (a == "--tp-mx-q8") toggle(opts.tp_mx_q8);
        else if (a == "--tp-wy") toggle(opts.tp_wy);
        else if (a == "--tp-pack") toggle(opts.tp_pack);
        else if (a == "--tp-pack-relu") toggle(opts.tp_pack_relu);
        else if (a == "--tp-parallel") toggle(opts.tp_parallel);
        else if (a == "--tp-wide-verify") toggle(opts.tp_wide_verify);
        else if (a == "--tp-local") toggle(opts.tp_local);
        else if (a == "--tp-wide") toggle(opts.tp_wide);
        else if (a == "--tp-rsag") toggle(opts.tp_rsag);
        else if (a == "--tp-pp-bf16") toggle(opts.tp_pp_bf16);
        else if (a == "--tp-replicate-shared") toggle(opts.tp_replicate_shared);
        else if (a == "--tp-stripes") opts.tp_stripes = std::stoi(nx());
        else if (a == "--graphs") opts.graphs = opts.stable = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--draft-vocab-file") opts.draft_vocab_file = nx();
        else if (a == "--dmtp5") opts.dmtp5_file = nx();
        else if (a == "--vision-native") native_vision = true;
        else if (a == "--prefix-cache") prefix_cache = true;
        else if (a == "--terminal-protocol") terminal_protocol = true;
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") opts.gpu_ids = parse_csv_ints(nx());
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::atoi(nx().c_str());
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") seed = std::stoull(nx().c_str());
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-depth" || a == "--mtp-drafts") { opts.mtp_depth = std::atoi(nx().c_str()); depth_set = true; }
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--cvec") opts.cvec_file = nx();
        else if (a == "--cvec-scale") {
            auto value = nx();
            char* end = nullptr;
            opts.cvec_scale = std::strtof(value.c_str(), &end);
            if (end == value.c_str() || *end || !std::isfinite(opts.cvec_scale)) {
                std::fprintf(stderr, "--cvec-scale expects a finite number\n");
                return 2;
            }
        }
        else if (a == "--cvec-layers") {
            auto index = [](const std::string& v, int& out) {
                auto end = v.data() + v.size();
                auto r = std::from_chars(v.data(), end, out);
                return r.ec == std::errc{} && r.ptr == end && out >= 0;
            };
            if (!index(nx(), opts.cvec_first) || !index(nx(), opts.cvec_last) ||
                opts.cvec_first > opts.cvec_last) {
                std::fprintf(stderr, "--cvec-layers expects 0 <= A <= B\n");
                return 2;
            }
        }
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);
    if (!opts.dmtp5_file.empty()) {
        opts.load_mtp = true;
        if (!depth_set) opts.mtp_depth = 5;
    }

    if (num_gpus_flag > 0) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (do_bench || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        if (GgufDir::is_gguf_path(opts.model_dir)) {
            GgufDir gd;
            if (!gd.open(opts.model_dir, err) || !tok.load_from_gguf(gd.tok_tokens, gd.tok_types, err)) {
                std::fprintf(stderr, "ERROR loading GGUF tokenizer: %s\n", err.c_str());
                return 1;
            }
        } else {
            if (!tok.load(opts.model_dir + "/tekken.json", err)) {
                std::fprintf(stderr, "ERROR loading tekken.json: %s\n", err.c_str());
                return 1;
            }
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    NcxVision vision;
    if (native_vision) {
        if (!do_serve || !terminal_protocol || opts.gpu_ids.size() != 1) {
            std::fprintf(stderr, "--vision-native requires --serve --terminal-protocol and one GPU\n");
            return 2;
        }
        vision.cuda_device = opts.gpu_ids.front();
        vision.fp32_activations = false;
        if (!vision.load(opts.model_dir, true, err)) {
            std::fprintf(stderr, "ERROR loading native vision: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[nc] native Pixtral BF16 loaded (%zu MiB)\n", vision.vram_bytes() >> 20);
    }
    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    if (do_serve) return run_serve(eng, opts, terminal_protocol, native_vision ? &vision : nullptr, prefix_cache);

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;

                eng.reset_stats();
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (opts.load_mtp) {
                        std::vector<int> step_toks;
                        if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)st.vram_expert_hits / (double)st.total_expert_lookups) : 0.0;
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            opts.load_mtp ? "MTP" : "Base",
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        if (opts.load_mtp && (temp <= 0.0f || !opts.dmtp5_file.empty())) {
            std::vector<int> step_toks;
            bool ok = temp > 0.0f
                ? eng.step_mtp_sampled(next_id, std::min(opts.mtp_depth, gen_n-gen_cnt-1), step_toks, err,
                    [&](const std::vector<float>& row) { return sample_logits(row,temp,top_p,min_p,top_k,rng); })
                : eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err);
            if (!ok) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (!eng.forward_tokens(&next_id, 1, temp > 0.0f,
                                    temp > 0.0f ? &logits : nullptr, &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
            if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
        }
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)st.vram_expert_hits / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)st.vram_expert_hits,
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    return 0;
}
