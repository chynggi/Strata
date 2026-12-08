# Qwen4-35B-A3B (`q4_lite` shape engine)

This page documents [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B mixture of experts, 3B active,
256 experts, top-8, 40 layers, 1M native context, vision) in this fork of Strata.

## Architecture and GGUF compatibility

Qwen4-35B-A3B uses the `qwen4exp` GGUF architecture with the `q4_lite` compiled geometry
(`engine/include/strata/core/geometries/q4_lite.hpp`):

- **Trunk**: 40 layers (30 Gated DeltaNet linear-attention layers + 10 sparse full-attention QSA layers at `full_attention_interval = 4`)
- **Dimensions**: `n_embd = 2048`, `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `n_rot = 64`, `ssm_k_heads = 16`, `ssm_v_heads = 32`, `ssm_state_size = 128`
- **Hyper-connections (mHC)**: `hc = 4`, `hc_lr = 256`
- **MoE**: 256 routed experts, top-8, `n_ff = 512`, shared expert `n_ff_shexp = 512`
- **Sparse indexer**: `idx_q_heads = 4`, `idx_key_dim = 128`, `idx_block = 4`, `idx_top_k = 2048`
- **PLE / n-gram table**: `ple.layers = [1]`, 160,003,584 rows (`per_layer_token_embd.weight`)
- **Tokenizer**: `tokenizer.ggml.pre = qwen4` (same vocabulary and split regex as `qwen35`)

Because `llama.cpp` merges several Qwen4 projections on conversion (`#33626`) and may append an in-file MTP block
(`blk.40.*`, `qwen4exp.nextn_predict_layers = 1`), the fork handles:

- Subtracting `qwen4exp.nextn_predict_layers` from `block_count` in `gguf_reader.hpp` / `family_layout.hpp` and accepting `attention.compress_ratios` of length `n_layers` or `block_count`.
- Row-splitting merged tensors (`attn_qkv_gate.weight`, `hc_attn_down_inject.weight`, `hc_ffn_down_inject.weight`, `ssm_beta_alpha.weight`) in `terminal/tools/iq_pack.py` and `engine/src/core/native_dense.cpp`, and skipping in-file MTP blocks past the trunk.

## Building and setup

Build the `q4_lite` shape engine with `update-engines.ps1` / `update-engines.sh` or directly with CMake:

```sh
.\update-engines.ps1 q4-lite          # Windows (deploys to terminal/engine-q4_lite/strata.exe)
./update-engines.sh q4-lite           # Linux (deploys to terminal/engine-q4_lite/strata)
```

Direct CMake build:

```sh
cmake -S engine -B terminal/build-q4-lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build terminal/build-q4-lite --target strata
```

Setup supports `--family qwen4-35b-a3b` (upstream's family; it includes Unsloth's `unsloth/Qwen4-35B-A3B-GGUF` sizes) and local builds via `shape_engine.checkout_cuda_build`.

## Measured performance

> **Measured on:** Windows 11 x64, NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM, `sm_120`, driver 621.24, CUDA 13.5.37,
> PCIe H2D 7.2 GB/s), 8 physical cores / 16 logical processors (7 CPU expert pool workers + 1 host thread), ~13.0 GiB
> available RAM at start.
>
> **Model & engine:** `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF` (`Qwen4-35B-A3B-Heretic-IQ3_M.gguf`, 27.7 GB single file,
> 40 layers, `IQ3_S`/`Q4_K` experts, `Q6_K` head, `Q4_0` PLE table), packed with `iq_pack.py --compat-bf16`, running on
> Strata engine `0.1.73` (`-DSTRATA_GEOMETRY=q4_lite`, `--kv int8 --spec 2 --prefill 512 --max-context 4096 --temperature 0`,
> no MTP drafter, synthetic flat initial expert profile).

| Mode | Expert cache (VRAM) | Complement placement | Prefill (tok/s) | Decode (tok/s) | File reads during decode |
| --- | --- | --- | --- | --- | --- |
| Disk streaming (`--mmap-experts`) | 512 slots (0.71 GiB) | SSD mmap | 11.44 (35 tok, 3059.6 ms) | 1.54 (48 tok) | 514.39 MB/round |
| Disk streaming (`--mmap-experts` fallback) | 2048 slots (2.82 GiB) | SSD mmap (13.01 GiB free RAM < 10.44 + 4 GiB headroom) | 8.13 (46 tok, 5657.2 ms) | 2.46 (128 tok) | 147.32 MB/round |
| Resident RAM (`--resident-experts`, `STRATA_RESIDENT_HEADROOM_GIB=2`) | 2800 slots (3.86 GiB, 27.3%; 728 MiB VRAM free after graph capture) | 9.57 GiB page-locked RAM | 20.20 (46 tok, 2276.9 ms) | **10.10** (128 tok, 12668.6 ms) | **0.00 MB/round** (14,802 RAM blobs) |

### Breakdown of the resident RAM run (`10.10 tok/s`)

- **Decode step**: 123 verify rounds for 128 tokens (`1.04 tok/round`, greedy, no MTP drafter; suffix drafts accepted 5 of 8).
- **Per-round timings**: `wait for rings 18.1 ms`, `pool 57.5 ms` (`run 49.1 ms`, `jobs 0.3 ms`), `host 5.4 ms`, `commit 0.5 ms`; `2.32` distinct / `2.48` routed CPU experts per layer; `2,819` adaptive swaps into VRAM (`5.4 ms/round`).
- **PLE table**: direct unbuffered SSD reads, `104K–108K rows/s` probe, `45.3 ms` during prefill.
- **Not tested yet**: MTP speculative drafting, multi-turn long-context (32K–1M) scaling, vision input (`mmproj`), and higher-VRAM desktop GPUs where a larger share of experts stays in VRAM.
