# This fork vs upstream

This repository is a fork of [Niko1221/Strata](https://github.com/Niko1221/Strata). It tracks upstream
`main` and adds a few things on top. This file lists what the fork changes, so a later upstream merge can
resolve conflicts the same way every time, and so nothing upstream adds is dropped by accident.

## What the fork adds

| Area | Files | What it does |
| --- | --- | --- |
| Uncensored models | `setup.py` (`FAMILIES`: `orca`, `mrad`, `rvn`), `tools/iq_pack.py` | One-click install of community "abliterated" GGUFs. `orca` is gated (a Hugging Face token is asked for); each family carries its own `sizes` dict. |
| Community-GGUF packing | `tools/iq_pack.py` | `--compat-bf16` (the families' `compat_bf16`) makes a quantized PLE key BF16 in the pack, which the engine keeps (#326; verified on OrcaRouter IQ2_M, whose IQ2_S key once needed the shard rewritten by the removed `tools/ple_key_bf16.py`); quantized tensors the engine cannot serve natively (e.g. Q2_K) are dequantized to BF16 (`served_natively` / `dequant_bf16`). Layers split across shards and atomic pack writes are upstream's since 0.1.34 (`native_experts.txt` v4). |
| Dual-boot layout | `setup.py` (`engine_dir(toolkit)`, `build_dir(toolkit)`, `vision_build_dir(toolkit)`, `CFG_PREFIX`), `setup.sh`, `docker-entrypoint.sh`, `.gitignore` | Windows and Linux share one folder: each OS keeps its own engine (`engine/` vs `engine-linux/`, and upstream's `engine-cuda12/` vs `engine-cuda12-linux/`), CMake cache (`build*/` vs `build-linux*/`), Python env (`.venv` vs `.venv-linux/`), run config and log (`strata-*.json` vs `strata-linux-*.json`). Model data stays shared. |
| MCP server | `tools/strata_mcp.py`, `tools/test_fork_mcp.py` | The dual-boot layout (`VENV`, `ENGINE`, `CFG_PREFIX`): this OS's run configs only (not `*.shared-settings.json`), model ids `<tag>-vision|novision` with their `run-<id>` scripts (`<tag>` alone finds the latest), and the uncensored families' own `sizes` (`size_table`; also where upstream's `install_plan` reads `vision`/`experimental`, which it writes as `models[model]`); a gated family's install plan says it needs `HF_TOKEN`. |
| Line endings | `.gitattributes`, `.gitignore` | `* text=auto eol=lf` so a Windows editor cannot turn the tree into CRLF (an earlier commit did, and every later merge conflicted on every line). |
| Desktop app (0.2) | `apps/host/src/lib/native-catalog.ts`, `native-fit.ts`, `native-names.ts`, `strata_control/models.py` (`SUPPORTED_SELECTIONS`), `data/gguf_fingerprints.json`, `tools/strata_inspect.py` (`FORK_KNOWN`), `tools/quantscope.py` | The app's Models page shows `orca`, `mrad`, `rvn` under "Uncensored models" (`FORK_FAMILIES` / `FORK_EDITIONS`; upstream's page keeps only its own family ids and Flash-Next titles). The app bundles setup.py, `strata_mcp.py`, `iq_pack.py` and `data/`, so an app built from this fork installs them as setup does (the gated token: `HF_TOKEN` or `hf auth login`). "Use model files I already have" knows their GGUFs by name and by header (fingerprint rows read from Hugging Face; `quantscope` sends `HF_TOKEN` to huggingface.co for the gated repository). |
| File pins | `setup.py` (`REPO_PINS.update` below upstream's) | Every file the fork's families download has its size and SHA-256 at the `HF_REVISIONS` commit (upstream's 0.2 test: every downloaded file is pinned). |
| PolyStrata models (MIT, [simplexai-labs/PolyStrata](https://github.com/simplexai-labs/PolyStrata), taken in on 2026-11-07 from its `main` at `d021f4bd9`; history not kept until it was merged up to `7a6c09836` (2026-11-16), see the Merge log) | `src/poly/`, `include/strata/poly/`, the `strata-poly` CMake target, `setup.py` (`FAMILIES` with `"engine": "poly"`: `glm`, `lfm25`, `flint`, `kolibri`, `qwen36poly`, `clover`, `ornith`, `ornith122`, `gemma4`, `tiel`, `minicpmv`; `poly_setup`, `--custom-gguf`), `serve/` (`call_format`, `image_marks`, `turn_key`, `eos_ids`, the model switch: `serve/models.py`, `serve/model_gate.py`, `/api/models`, `/v1/load`; the opt-ins `drop_oldest`, `truncate_middle`, `preserve_thinking`, `warm_start`), `serve/web` (the header model picker), `tools/strata_mcp.py`, `strata_cli/launch/catalog.py` (`resolve` finds a family's own sizes), `apps/host/src/lib/native-catalog.ts` (`POLY_FAMILIES`), `native-names.ts`, `docs/BACKENDS.md` and the model pages | Eleven more model families on PolyStrata's second engine, from one GGUF each, one NVIDIA card (GLM 5.3 Flash: Linux only). Not taken: PolyStrata's RX 6600 (gfx1032) and RX 5700 (gfx1010) on upstream's AMD path (owners' reports only, and no ready-made AMD engine covers them: `tests/terminal/test_release_matrix.py`), PolyStrata's DeepSeek V4 Flash (`deepseek`; upstream has since taken DeepSeek out too), its `dsml` parser path, its launcher `polystrata.py`, its bench results and README branding (the Linger links), its Metal strata-poly port (from 2026-11-06: `metal/src/poly`, `metal/src/q36`, `metal/poly_tests`, its changes to the shared Mac engine and `metal/setup_mac.py`, `tools/metal_poly_setup.py`, the Mac pages; upstream's `metal/` stays as it is, and only `#if defined(__APPLE__)` guards in `src/poly/` came along), `Dockerfile.rocm` and its `docker-entrypoint.sh` (upstream removed that file). Upstream's own `qwen36` (`OWN_PATH_FAMILIES`) keeps its name and tag; PolyStrata's Qwen3.6 is `qwen36poly` (tag `qwen36p-`). Every PolyStrata change that touched a default path is gated so upstream's stays as it was: `turn_at=` only on a `strata-poly` engine (`turn_key`), the GGUF's eos/eot/eom stop ids only for its non-ChatML pre-tokenizers (`POLY_PRE_TOKENIZERS`), the picture reader stays elastic only when the config says so, tool-call ids reach the template only for those pre-tokenizers too (`use_template_ids`), and Ctrl+C after a model switch ends the engine that runs now (`running_now`). Kept from upstream instead of PolyStrata's: `find_tool` (#3822), `verify_sha256` (#3777, `.bad`) and the Qwen tool-call parser (PolyStrata's Python `True`/`False` for a boolean parameter is not taken). Taken with upstream's 2022 minimum (#3566): `find_vcvars` also takes a newer Visual Studio alone when it has the 2022 compiler in it, called with `-vcvars_ver` (`vcvars_toolset`). Dual boot: `engine-poly/` vs `engine-poly-linux/` and `strata-<tag>.json` vs `strata-linux-<tag>.json`. Limits: the app has no ready-made `strata-poly` (PolyStrata's release assets are named after its own source hash, which this checkout does not have), so a family installs only where setup can build the engine (CUDA toolkit, and Visual Studio on Windows); `strata_control/models.py` (`SUPPORTED_SELECTIONS`) has no fingerprint rows for them, setup's `--gguf-dir` / `--custom-gguf` recognize their files instead; their files are pinned to a revision (`REVISIONS`) but have no size and SHA-256 in `REPO_PINS` yet (`tools/test_setup_model_pins.py` skips them) |

Fork-only files (upstream has none of these, so they never conflict): `docs/FORK.md`,
`scripts/merge-upstream.sh`, `scripts/merge-upstream.ps1`, `tools/test_fork_mcp.py`,
`tools/test_fork_setup.py`, `apps/host/tests/fork-catalog.test.mjs`, `MoreSimpleStart.*`.

## Strata 0.2.16 and PolyStrata 0.1.45-poly.10

Upstream `58ee32277` moves the app, Terminal and engine to `app/`, `terminal/` and `engine/`.
The default engine and picture reader use Strata’s own kernels. Setup builds `strata-poly` with
`STRATA_BUILD_POLY=ON` and `STRATA_GGML_DIR` pointing to a full llama.cpp checkout. Its optional
image encoder uses mtmd through `STRATA_VISION_POLY=ON` in a separate build directory.

The PolyStrata delta `7a6c09836..3e1642161` adds session files and pinned warm starts, per-model
KV formats, Qwen3.6 scratch reuse, a layer-split VRAM pool, the Linux ROCm mapping wait, and an
updated LFM2.5 pin. The fork retains upstream’s hardware matrix and Metal, and omits the PolyStrata
benchmark submissions, gfx1012 setup opt-in and Clang gather setting.

## Keeping merges small

The fork touches only the files above. Everything else is upstream's; do not edit it locally without a
reason, and keep changes inside existing fork blocks when one exists.

`git rerere` is the main tool. It records how each conflict hunk was resolved and replays that resolution
the next time the same hunk conflicts, so the work of resolving a merge is done once:

```sh
git config rerere.enabled true
git config rerere.autoupdate true      # stage the replayed resolutions automatically
git config merge.conflictStyle zdiff3  # show the common ancestor in conflicts (easier, better rerere)
```

These are local settings. `scripts/merge-upstream.sh` (Linux/macOS) and `scripts/merge-upstream.ps1`
(Windows) set them and do the fetch + merge.

## Merging upstream

```sh
scripts/merge-upstream.sh          # or: scripts/merge-upstream.ps1
```

Then, if there are conflicts:

1. Resolve them, keeping both sides where upstream only added code and the fork only renamed or added
   (the fork's families, `engine_dir()`/`CFG_PREFIX`, and its `iq_pack.py` helpers are the usual places).
2. `git add` the resolved files and `git commit` - rerere records each resolution for next time.
3. Run the Python tests: `python -m unittest discover -s tools -p "test_*.py"`.
4. Do not push unresolved forks of upstream's own files without checking this file.

### Resolving the usual conflicts

- **`setup.py` / `FAMILIES`**: keep upstream's new families and the fork's `orca` / `mrad` / `rvn`; take
  upstream's new fields (multi-GPU, calibration) and keep `engine_dir()`, `build_dir()`, `CFG_PREFIX`.
  The fork's families' Hugging Face revisions are pinned in the `HF_REVISIONS.update` block below upstream's.
- **`setup.py` / engine paths**: upstream writes `ROOT / "engine"` and `ROOT / "build"`; those are the
  fork's `engine_dir()` and `build_dir()` - also in code that merged without a conflict (grep for them).
  They are functions so they follow `ROOT`: the tests point `ROOT` at a temporary folder, and a constant
  kept the real `engine/`, which the tests' fake engines overwrote.  Since v0.1.40 each takes a `toolkit`
  (upstream's experimental CUDA 12 engine lives in `engine-cuda12/`) and the OS suffix goes on top of it
  (`engine-cuda12-linux/`); keep **one** definition - two had merged into the file and Python silently kept
  upstream's, which dropped the dual-boot naming.  `config_toolkit` compares against `engine_dir(12).name`.
- **`setup.py` / model choice**: upstream picks sizes from `MODELS`; the fork uses `fam.get("sizes") or
  {... MODELS ...}` and passes `--compat-bf16` for families that set `compat_bf16`. `names = list(sizes)`; the
  "no such size" check is upstream's #444 message (`has no {model} model file`), with `MODELS.get(model, {})`
  for its "or <family>" hint so a fork-family size (`IQ2_M`, `IQ3_XS`) cannot raise `KeyError`. The budget
  branch is upstream's `budget, q4_split = None, False`, guarded by the fork's `sizes[model].get("budget")`.
- **`setup.py` / config list**: upstream's `model_config_files` (a folder's `strata-*.json` minus the
  `*.shared-settings.json` chat settings the server keeps) is what everything calls; the fork's `run_configs`
  was the same function and was dropped in the v0.1.40.1 merge, so do not bring it back. `installed_configs` is
  the fork's per-OS dual-boot filter over it (`[p for p in model_config_files(ROOT) if model_config(p)]`, then
  the `strata-linux-` test), and the fork's `config_label` is kept.
- **`setup.py` / config names**: `strata-{CFG_PREFIX}{tag}-vision|novision` for the config and log,
  `run-{tag}-vision|novision` for the start script (one of each per images setting).
- **`setup.py` / `MODELS[model]` in `main()`**: upstream's new code reads `MODELS[model]`; in `main()` it is the
  fork's `sizes[model]` (helpers that read it take a `sizes=MODELS` argument: `confirm_paging`, `ctx_ram_need`,
  `ram_ctx`) (the fork's families have sizes MODELS does not, e.g. `IQ2_M`). The low-RAM helpers
  (`low_ram_*`) stay on `MODELS`, and the low-RAM mode is off for families that carry their own `sizes`. The
  v0.1.43 merge's new one was the #967 images warning (`sizes[model].get("vision_untested")`); the ones inside
  `if sizes[model].get("budget")` and `if low_ram` cannot be reached by a fork family and stay on `MODELS`.
- **`setup.py` / HIP engine**: upstream's `build_engine_hip`, `get_prebuilt_hip` and `ensure_engine_for` write
  `ROOT / "engine"`; that is `engine_dir()` (`engine/` on Windows, `engine-linux/` on Linux; the HIP engine is
  never the CUDA 12 one, so it stays on the default toolkit 13).
- **`setup.py` / `download`**: the fork's `token=` is passed only for a gated model, so upstream's tests' fake
  `download(url, dst, what=None)` keeps working. `write_run_script` keeps upstream's three arguments (the
  vision suffix comes from the config's name).
- **`setup.sh`**: the environment is `.venv-linux`, not `.venv` (upstream's NixOS/`STRATA_UV` branch, `UV` and
  `--managed-python`, creates that same `.venv-linux`).
- **`docker-entrypoint.sh`**: the config is the name `setup.py` writes on Linux
  (`strata-linux-<tag>-vision|novision.json`), so the link in `/opt/strata` is `link="/opt/strata/$name"`, not
  upstream's `strata-$tag.json`: the fork's `installed_configs` accepts only `strata-linux-*` on Linux, so
  upstream's name would be ignored and the container would set the model up again at every start. Keep
  upstream's `ln -sfn`, its #1244 comment and its `Config: ...` lines.
- **`tools/iq_pack.py`**: take upstream's file (FORM conversions, `native_experts.txt` v4, the experts.bin
  sidecar), then keep the fork's `served_natively` / `dequant_bf16` and the
  BF16 fallback in `index_standalone`'s loop for a quantized tensor with no FORM entry that the engine cannot
  serve; `NATIVE_TYPES` follows `native_mmvq_supported` in `src/kernels/cuda/native_mmvq.cu`.
- **Tests**: `tools/test_setup_golden.json` has the fork's `-vision|novision` log names (every golden case
  upstream adds needs one too); `tools/test_setup_unsloth.py` reads `strata-unsloth-ud-q4_k_xl-novision.json`
  and takes the Unsloth family's menu number from `setup.FAMILIES` (the fork's families come first, so a
  hard-coded `4)` is wrong); `tools/test_setup_config.py` (upstream's, new in v0.1.40) writes and expects
  `strata-q2_0-novision.json`, or `-vision.json` when the case uses `--vision`; `tools/strata_mcp.py`'s
  `FALLBACK_FAMILIES` lists the fork's families.
- **`docs/DETAILS.md`, `README.md`**: upstream's `Strata-data` text stays; the fork's dual-boot section and
  uncensored table stay.
- **`setup.py` / `download` (0.2)**: upstream's parallel ranged download (`_Source`, `_fetch_run`, `download_single`,
  `range_total`); the fork's `auth` header (the gated token) goes on every request of it, so each takes an `auth=None`.
- **`setup.py` / `home()` (0.2)**: upstream writes configs, logs and run scripts to `home()` (the app's install folder,
  else `ROOT`); the fork's names stay, in `home()`: `home() / f"{stem}.json"`, `model_config_files(home())` in
  `installed_configs`. Engines stay in `engine_dir()` (the app's own engine is a component, not in the checkout).
- **Images on by default (0.2)**: a test that writes an earlier config for a case whose images are now on names it
  `-vision` (`test_setup_config.py`, `test_user_args.py`); the golden logs follow the config (a case's `log` differs
  from upstream's only by the `-vision|novision` suffix).
- **`setup.py` / Hub names (0.2.12)**: upstream's `model_file` formats `{q}` with `model_quant(model)` (a catalog name can
  differ from its Hub name, `UD-IQ4_XS-v31`) and downloads from `model_hf(fam, model)`; the fork's `n=model_shards(...)` and
  gated `token` go on them unchanged. `kv_streaming_need_gb` takes `sizes=MODELS` (step 7 passes the fork's `sizes`).
- **`data/gguf_fingerprints.json`**: both sides keep this file as CRLF bytes, but `git add` turns it LF under the fork's
  `eol=lf`, and an LF copy would conflict on every line next time. Stage the resolved file with CRLF bytes
  (`git hash-object -w --no-filters` + `git update-index --cacheinfo`); `git diff --cached --numstat upstream/main` on it
  then shows only the fork's own entries. `_roles` keeps the fork's extra types.
- **Orca IQ3_XXS**: upstream's `docs/ORCA.md` is the manual workflow the fork's `orca` family runs; its docs and the
  translated READMEs say the installer and the app do it here.

## Merge log

Where each upstream `main` was folded into the fork (the fork's own merges in `git log --merges main`):

| Upstream | Fork merge commit | What it brought / the `setup.py` conflicts resolved |
| --- | --- | --- |
| engine 0.1.3-0.1.6 | `e7db7b1` | IQ3_S, KV streaming, conversation cache |
| v0.1.22 | `c2f423b` | |
| v0.1.30 | `469ee40` | |
| v0.1.34 | `f68c1c6` | `tools/iq_pack.py` (FORM conversions, `native_experts.txt` v4) and `setup.py` (budget mode, `gguf_dir_shards`, the engine/build dir functions) |
| v0.1.38 | `69aa0e4` | engine 0.1.35-0.1.38; `setup.py` only (the config helpers, the #444 model check, `budget, q4_split`), see the bullets above |
| v0.1.40.1 | `9558fea` | engine 0.1.39-0.1.40.1: the experimental CUDA 12 engine, `model_file`/`model_shards` (#621), `model_config_files` (#346), the `low_ram_wanted` / KV-streaming refactors (#608 #642), the engine rollback (#670), `SECURITY.md`, seven translated READMEs. Upstream had force-pushed a rewritten history, so the base was re-anchored first - see below. `setup.py`: one `engine_dir(toolkit)`/`build_dir(toolkit)`/`vision_build_dir(toolkit)` for both the CUDA 12 engine and the dual-boot folders, `sizes[model]` for upstream's new `MODELS[model]` in `main()`, `model_config_files` for the dropped `run_configs`, the fork's config names for upstream's new `old_cfg`; `tools/strata_mcp.py`'s `install_plan` reads the family's size dict |
| v0.1.43 | `5f0852c7` | engine 0.1.41-0.1.43: the HIP layer split, the route-resident swap, the canonical Q2_0 pack, the #1892 NaN guard, the #1244 Docker config link, 2307 files. `setup.py` (2 conflicts): upstream's four-part hotfix version (`[:4]`) with the fork's `sizes[model]` for `need_engine`, and `sizes[model]` for the new #967 `vision_untested` read in `main()` (no conflict, but `MODELS[model]` there would raise `KeyError` for a fork family); `setup.sh`: the fork's `.venv-linux` with upstream's uv/NixOS branch in one place; `docker-entrypoint.sh`: the fork's config name for the `/opt/strata` link (`link="/opt/strata/$name"`) with upstream's `ln -sfn` and `Config: ...` lines; `README.md` and `docs/DETAILS.md`: both sides kept (the dual-boot text and the uncensored table, upstream's `BENCH.bat` line and its several-keys text). The other files the fork touches merged cleanly and were checked one by one |
| v0.1.45 | `4ccc2fbc` | engine 0.1.44-0.1.45: Unsloth's five files and the RAM-resident mode (`unsloth_budget`), the NVFP4 ready-made packs (`ready`), Qwen3.6 (`OWN_PATH_FAMILIES`), the macOS standalone Python in `setup.sh`, 579 commits. `setup.py` (11 conflicts): `engine_dir()`/`build_dir()`/`CFG_PREFIX` kept beside upstream's `KQ_LIB`; `choices_from_config` strips the fork's `-vision|novision` and then runs upstream's Qwen3.6 branch; `--family`/`--model` choices list the fork's families and the Qwen3.6 sizes; the size menu uses upstream's `size_tag` / `recommended_size`, but a family with its own `sizes` keeps the fork's pick (`recommended_size` reads `MODELS[m]`, which has no `IQ2_M`); `sizes[model]` for upstream's `MODELS[model].get("budget")` (budget block, `need_engine`) and for the new `license` read (no `KeyError` for a fork family); the fork's gated `token=` and `compat_bf16` kept inside upstream's `ready` / `check_shards` changes; `cfg_path` is the fork's `{stem}.json`, with upstream's `a.images` write kept. `tools/strata_mcp.py`: upstream's "slow here" verdict with the fork's `"sizes" not in fd`, and `sz.get("budget")` with upstream's `unsloth_budget` check. Tests: golden `-iq3_s-novision.log` and `-vision.log` for the Unsloth cases that now turn images on, `test_setup_menu.py` lists `orca`, `mrad`, `rvn` after `swift`, `test_fork_setup.py` skips upstream's ready-made families (no `file` pattern). Known gap: Qwen3.6's config is `strata-qwen36-*.json` without `CFG_PREFIX`, so on Linux `installed_configs` does not list it |
| v0.2.1.1 | `fdceb4ec` | app 0.2.1 (the Tauri desktop app, Strata Control, the Terminal), engine 0.1.46 as a signed component package, parallel downloads, Gyro, 890 commits. `setup.py` (19 conflicts): the fork's token through upstream's parallel download, `home()` with the fork's config names, `engine_dir()` with upstream's `acquisition.require`, `sizes[model]` for the new `mem_total` / `ready` / `gyro` / `--ple-io` reads; `tools/strata_mcp.py` (11): upstream's Qwen3.6 `own_size` before the fork's `size_table`; `docker-entrypoint.sh` removed (upstream's `docker/entrypoint.sh` globs `strata-*.json`, which the fork's names match). The fork's files got `REPO_PINS`. Tests: 8 failures and 5 errors, all also on pristine upstream on this PC. The engine package `strata-engine-0.1.46-windows-x86_64-cuda-cuda13.tar.gz` (SHA-256 checked against the release's `SHA256SUMS.txt` and its manifest) went into `engine/` with `setup.install_unpacked` (0.1.45 in `engine/.previous`): the checkout's `--update-engine` looks for `strata-windows-x64.zip`, which the 0.2 releases no longer carry |
| v0.2.4.2 | `70b2fe06` | app 0.2.3, Terminal 0.2.4.2, Control 0.1.49.2: DeepSeek-V4.1-Flash (`MULTI_FILE_FAMILIES`, its own engine package), the download repair (`repair_download`), Unsloth UD-Q5/Q6_K_XL and Q8_0, Swift IQ3_S, the restyled READMEs, 654 commits. `setup.py` (10 conflicts): the fork's `auth` through upstream's new `_repair_piece` / `repair_download` and the stricter `download_single`; `hip_probe_path` and the DeepSeek engine folder are `engine_dir()`, not `ROOT / "engine"` (no conflict for the second); `choices_from_config` strips `-vision|novision` before upstream's DeepSeek branch; `--family`/`--model` choices list the fork's sizes and DeepSeek's; the new disk-space check with the fork's gated `token` after it; the fork's config name for `saved_draft_vocab` inside upstream's `experts.bin` check; the fork's `sys.executable` hint in `ensure_build_tools`. `strata_control/models.py` and `data/gguf_fingerprints.json`: both sides' new sizes. README: the fork's uncensored table is its own section (upstream dropped the bullet list it sat in); the translations keep the fork's Orca line as a paragraph before the DeepSeek section. Tests: `tools` 1232 run, every failure also on pristine upstream on this PC or a timing failure that passes alone; `tests/terminal` needs `textual` (11 modules not collected here). Known gap: DeepSeek's config is `strata-<tag>.json` without `CFG_PREFIX` (as Qwen3.6's) |
| v0.2.9 | `5dfbf8ac` | app 0.2.9, engine 0.1.55: DeepSeek on several AMD cards, Unsloth's DeepSeek sets, the stall note (#3567), the CUDA 12 driver warning (#4247), the restyled README with `<details>` per model, `docs/SOURCE_INSTALL.md`, 896 commits. `setup.py` (4 conflicts): upstream's `cuda12_driver_warning` without its second `engine_dir` (the fork's dual-boot one stays), the fork's `auth` on `parallel_download` (beside the new `StallNote`) and on `range_total` (beside the new ModelScope size), `sizes[model]` with upstream's `KV_WORDS`; `dsv41_auto_cards(amd, ROOT / "engine")` (no conflict, twice) is `engine_dir()`. `tools/strata_bench.py`: upstream's #2792 UTF-8 read, the fork's row dropped. `native-catalog.ts`: upstream's DeepSeek group with the fork's `FORK_FAMILIES`. Docs: upstream's files with the fork's lines put back: the uncensored table is a `<details>` after DeepSeek's, the dual-boot paragraph under the build-from-source links, the translations' Orca paragraph before `the-other-sizes`; `docs/DETAILS.md`'s Linux section has the fork's script names, `.venv-linux` and the dual-boot subsection (its Windows text moved upstream to `docs/SOURCE_INSTALL.md`, which got one fork sentence). Tests: `tools` 1429 run, 9 failures and 6 errors, all also on pristine upstream on this PC; app `npm test` 1257, 2 fail in the full run and pass alone; `tests/terminal` 25 fail (23 also on pristine upstream; `CatalogRules.test_one_source_of_truth_and_fit_numbers` and `Launchers.test_start_here_setup_and_update_use_it` fail on the fork before this merge too: the fork's own sizes are not in `MODELS`, and `setup.sh` uses `.venv-linux`), 12 modules need `textual` |
| v0.2.12 | `13124490` | app/Terminal 0.2.12, engine 0.1.58: Unsloth's v3.1 sets (`UD-IQ1_M` ... `UD-IQ4_XS-v31`, `REV_PINS`, `model_quant` / `model_hf`), DFlash2 drafter packs, the tool-call parser fixes, the Strix Halo Q4 stall note, the new KV-streaming RAM rule (`kv_streaming_need_gb`), a wrong-SHA download kept as `.bad`, 1011 commits, 1056 files. `setup.py` (10 conflicts): the fork's `REPO_PINS.update` beside upstream's new `REV_PINS`; `model_file` with `model_quant` and the fork's `n`; `--model` with upstream's `type=model_alias` and the fork's sizes; the Strix note before the fork's `sizes[model]` license read; the fork's gated `token` on `model_hf`; `sizes[model]` for `bench_tips` (plus upstream's new `gpu` and `apu_hides_chunk_tip`); upstream's `kv_streaming_need_gb` messages, with `sizes` passed in (it read `MODELS[model]` on every run: `KeyError` for a fork size); upstream's `copy_gb = MODELS[model]` kept (only under `low_ram`, and `test_setup_disk_room` reads that text). `uma_holds_experts` / `uma_cache_guard` stay on `MODELS` (Unsloth only / budget-mode configs only, inside a `try`). `strata_control/models.py`, `native-catalog.ts`, `data/gguf_fingerprints.json`: both sides (upstream's DeepSeek `images`, the fork's `FORK_FAMILIES`; the fingerprints file restaged as CRLF, see above). Tests: `tools` 1621 run, every failure and error also on pristine upstream on this PC (1603 run there), except two `test_setup_download` cases that fail on both when run alone (timing); app `npm test` 1615, 6 fail in the full run: 4 pass alone, `timeskip-real` passes alone, `markdown-crlf` fails on pristine upstream too; `tests/terminal` 45 fail and 14 errors (43 and 14 on pristine upstream): the two extra are the known fork ones (`CatalogRules.test_one_source_of_truth_and_fit_numbers`, `Launchers.test_start_here_setup_and_update_use_it`), and `test_bench_standard`'s `test_a_round_total_is_null_...` fails on upstream run alone too; the 14 errors are modules that need `textual` |
| v0.2.13.1+ (`dbb2d168`) | (this merge) | app/Terminal 0.2.13, engine 0.1.59.1: the CMake build cut into `cmake/` (`strata_ggml.cmake`, `backends/*.cmake`), the vendored ggml in `third_party/strata-ggml` (`STRATA_GGML_DIR` is the override), the run config moved to `strata_control/setup_config.py` (`config_for`), the fit label (`strata_control/fit_label.py`, `model_fit_label`), the unknown pre-tokenizer refusal (`pre_tokenizer_kind`, `UnknownPreTokenizer`), `parser_for_template`, retried range probes, `tools/chat.py`, 307 commits. `CMakeLists.txt`: upstream's includes after `project()`, with the fork's `/wd4819`; the strata-poly / `strata_gdn_mma` blocks stay in `CMakeLists.txt` and take `${_strata_ggml_root}` for the removed `strata_llamacpp_SOURCE_DIR` (setup builds strata-poly with `-DSTRATA_GGML_DIR=<llama.cpp>`: the vendored ggml has no q4_0/q2_k/mxfp4/... MMQ instances). `setup.py` (7 conflicts): the fork's `auth` on `parallel_download` with upstream's `_probe_ranges`; `--custom-gguf` before upstream's SYCL `CONTROL` branch; `--check` uses `model_fit_label` except `poly_verdict` for strata-poly sizes; the size menu keeps the fork's RAM line for a family with its own `sizes` (`model_fit_label` reads `MODELS`); `config_for` gets `sizes=sizes`. `strata_control/setup_config.py` (no conflict: a new file): `sizes[model]` for its `MODELS[model]` reads, `kv_streaming_need_gb(..., sizes)`, and the fork's `strata-{CFG_PREFIX}<tag>-vision|novision` stem for config, log and old config (`dsv41_config_for` unchanged, as before). `serve/server.py`: both imports, the fork's `_read_tokenizer` with upstream's `parser_for_template`. `tools/strata_tokenizer.py`: upstream's refusal, with `pre_tokenizer_kind` also knowing the fork's `PRE_PATTERNS` / `PRE_SEQUENCES` names; `_split` aliases the fork's `_pieces`; `test_strata_tokenizer.py` drops `joyai-llm` from the unknown list and adds `test_fork_pre_types`. `tools/strata_mcp.py`: upstream's `fit_label` verdicts with the fork's `base_tag(config_tag(...))` installed check. `tools/test_setup_unsloth.py`: the below-every-floor case at 4 GB (the fork's poly sizes fit at upstream's 8). `.gitattributes`, `docs/DETAILS.md`: both sides |
| v0.2.15 (`c7757280`) | `126fd4bf` | app/Terminal 0.2.15, Control 0.1.61, engine 0.1.60 (CMake 0.1.61): upstream's "DeepSeek out" (the DeepSeek engine, its server paths, setup, `strata launch` and app pieces removed; a DeepSeek name, flag or config is answered by `strata_control/retired.py`), llama.cpp vendored in `third_party/strata-llama` (`llama_override()`, `vision_llama()`), the cgroup RAM limit in `ram_gb`, 788 commits. The fork's own commits touched none of the 242 deleted files. `setup.py` (14 conflicts): the fork's pins without the two DeepSeek ones; the fork's `get_llama_cpp(vision=False)` download kept (upstream's is a stub returning the override; only strata-poly and the newer image encoder, `get_llama_cpp(vision=True)`, call it); upstream's `ram_gb` (its cgroup limit) over the fork's `container_ram_gb`; the fork's `-vision|novision` tag strip in `choices_from_config`; `installed_configs` keeps the fork's per-OS filter and adds upstream's `retired.config_file_reason` (with `retired_configs` and the fork's `config_label`); `--family`/`--model` help and choices without DeepSeek; upstream's `--dsv41-package` refusal before the fork's strata-poly size check; `--check` keeps only the fork's `poly_verdict` loop. `serve/server.py` (8): the fork's `closed_with` beside upstream's `HOLD_KEY`; `eos_ids` / `turn_ids` without DeepSeek's `multi`; the `"hold"` finish with `self.eos_ids`; `turn_key` in `GEN` without DeepSeek's `rid`; `on_cpu` beside `elastic_ask_mib`; `svc.set_family(None)` with the fork's `poly_engine` arch; upstream's `begin_drain` before the fork's `running_now`. `strata launch`: `--draft-model` and `poly_fine_tune` beside upstream's retired checks; `catalog.resolve` still adds the fork's own sizes (without the ISTA-DAS spellings). `native-catalog.ts`, `package_terminal.py` (`glm_draft_fetch`), the READMEs (the DeepSeek block out, the fork's uncensored section and Orca line kept), `CMakeLists.txt` (0.1.61 with the fork's `/wd4819`). Tests: below, with the PolyStrata merge |
| PolyStrata `7a6c0983` (2026-11-16) | `c09c46c6` (`-s ours`: records `d021f4bd9` as taken in) and the merge after it | PolyStrata's `main` from the 2026-11-07 snapshot on, 102 commits. The snapshot is `d021f4bd9`: every file `6e4173cb` added matches it wherever it matches any PolyStrata commit near that date, and `0c898b9c` (0.1.45-poly.8) changed 15 of them again; recording it first makes the merge base `d021f4bd9`, so 48 files conflicted instead of 154. Taken: NVFP4 GGUFs in strata-poly (`mmq_nvfp4.cu`, global scales), Q8_0 KV for Flint and LFM2.5, `--batch-mtp`, `--vram-pool`, `--lock-experts` and the automatic RAM budget (`ram_experts_mib` -2 by default; the fork's `--ram-keep-gib` now applies only below -1 and sets -1 when the experts fit, so the default's budget does not hold them back again), the HIP opt-ins `STRATA_HIP_SPLIT_ATTEND`, `STRATA_HIP_PREFILL_FP32`, `STRATA_POLY_STAGED_TILES`, `STRATA_NO_SPILL`, 70% of the CPUs by default, the vision `"max_size"`, no `--vram-elastic` for strata-poly and no on-demand GPU encoder with it, the Gemma list bracket fix, setup's colours and `--max-compatibility` (Windows `STRATA_PORTABLE`; threaded through upstream's `build_engine`, `build_engine_hip` and `build_vision_cpu`, not through `build_engine_hip_win`, which upstream removed). Not taken: see the PolyStrata row above (the Metal port, bench results, Linger, `Dockerfile.rocm`, `README.tr.md`, `docs/FAQ.md`). Kept from upstream: `metal/` whole, `src/core/conversation_memory.cpp` and `src/program/generate.cpp` (their PolyStrata changes are the Metal port's), `include/strata/hip_compat/intrinsics.hpp` (upstream already has gfx1010's SDWA dot, #4855), `vision_start_error` (upstream's covers PolyStrata's issue 162; `serve/test_vision_busy.py` checks upstream's words), `CMakeLists.txt`'s move into `cmake/` (PolyStrata's `dma_batch_parity` guard is not carried: upstream's block has other `tests/` targets without one). Docs: the strata-poly opt-ins that PolyStrata wrote into `AMD_HIP.md`, `BATCHING.md` and `DETAILS.md` (pages the fork keeps as upstream's) went to `docs/BACKENDS.md` § Opt-in switches, without the M5 Ultra row; `"max_size"` to `DETAILS.md`'s pictures section; `GLM.md` has `--ram-experts-mib`'s new default, `--ram-keep-gib` and `--lock-experts`. `tools/test_setup_nvfp4.py`: the fake ready-made engine carries its image encoder (without it upstream's engine step compiles before the NVFP4 check the test is about). Tests (this PC, Linux; `tools/` runs on CI's Windows runner, so `engine_dir()` was patched to the Windows folder names, as the failures without it were all `engine-linux/` paths): every `tools/test_setup_*.py` the merges touched has no failure that the fork before the merges does not have too (`gguf_models` 8, `glm` 12, `golden` 2, `ornith122` 2, `update` 1 on both); `serve/` 1686 run, 4 failures and 7 errors (`test_images`: no `numpy` here; `test_responses` JSON-schema, `test_structured`), the same 11 on the fork before the merges and after the upstream one. Not run: `tests/terminal` (GitHub only), the app's `npm test`, any engine build (CUDA, HIP, SYCL) |
| Fork remote `08c4bd3ca` | (this merge) | Brought in the JSON tool parser fix and PolyStrata's NVFP4 and disk parking notes. The vendored build paths and the current PolyStrata merge history stay. An explicit `--ram-experts-mib -1` or `--lock-experts` takes precedence over `--ram-keep-gib`. |
| v0.2.24 (`03bb4f48b`) | `c53759979` | app/Terminal 0.2.24, engine 0.1.72, 308 commits. Upstream lists Ornith inside Qwen3.6's dropdown: the fork keeps the id `ornith-native` there (`ornith` is PolyStrata's family). `setup.py` keeps the fork's `get_llama_cpp()` for strata-poly and its picture reader (upstream's returns None). `serve/server.py`: `eos_ids` also reads upstream's `_model_eos_ids`; `closed_text()` takes hy4-flash's end of thinking, else the parser's (Gemma). Tests (this PC, Linux): `serve/` 2682 passed, its 15 failures also on the fork before the merge; `npm test` the same 4 failures as pristine upstream |
| PolyStrata `6864a41cb..4106d1a7c` (2026-12-01) | (this commit) | Reviewed 38 commits. Taken: `853cba81d` (`--gguf-dir` takes no catalog shards for a family with sizes of its own; its test uses Tiel Coder, the fork has no `inkling` Poly family) and `7f19930d4`'s `hip_compat` guards (Windows `far`/`near`/`IN`/`OUT`). Not taken: the Metal work, the bench, e2e and research harnesses, and changes built on Poly engine parts the fork does not carry (VRAM budget, cold pool, DXGI guard, keep-alive and binary token IPC, vision SHM, the HIP prebuilt packager) |

`git rerere` replayed the recorded `ROOT / "engine"` -> `engine_dir()` and `ROOT / "build"` -> `build_dir()`
renames onto upstream's new code in the v0.1.38 merge, so those hunks merged without a conflict. The Python
tests run with the fork's `.venv` (470 before the v0.1.43 merge; 467 since v0.1.40.1; 294 before it): 685 now,
673 pass, 10 skip, 0 errors (the two errors of the merge itself were upstream's new `tools/strata_bench.py`
on this PC's cp949 locale; the fork's `utf-8-sig` fix was dropped in the v0.2.9 merge, when upstream's #2792 read the file as UTF-8 too).

### The v0.1.40.1 merge: upstream rewrote its history

Upstream force-pushed a history whose commits are the fork's copies with the Claude attribution trailers
stripped from every message. The trees and the dates are identical, the SHAs are not, so the two histories had
**no commit in common** and `git merge upstream/main` refused to run at all ("unrelated histories"). Nothing
was lost: the fork's v0.1.38 commit (`99f3dbd`) and upstream's (`09817da`) are the same tree, so re-anchoring
one to the other turned the merge back into an ordinary one:

```sh
git replace --graft 09817da 99f3dbd    # upstream's v0.1.38 -> the fork's copy of it (same tree)
scripts/merge-upstream.sh              # or .ps1: a normal merge, base v0.1.38, conflicts per this file
git replace -d 09817da                 # AFTER committing: the merge commit is what joins the histories
```

Drop the replace ref once the merge is committed: kept, it would make the *next* merge use v0.1.38 as its base
again and re-apply every release since. With it gone, `git merge-base main upstream/main` is upstream's tip
(the merge commit's second parent), so later merges are ordinary. If upstream rewrites again, find the
upstream commit matching a fork commit by the tree and the dates, with the message differing only in the
trailers (`git log --format='%T %s' upstream/main` against the fork's).