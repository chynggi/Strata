# Handoff: Upstream Qwen4-35B-A3B PR 후보 정리

> 작성 시점: 2026-12-04 17:55 KST  
> 기준 레포: `origin` (`chynggi/Strata`), `upstream` (`Niko1221/Strata`)

---

## 1. 현재 포크 상태 스냅샷

- **브랜치 / HEAD**: `main` @ `f9d66f7ae7af1dd989ed50fe2e554fa9d50917a8` (`origin/main` 푸시 완료, working tree clean)
- **이미 반영된 사항**:
  - `upstream/main` `v0.2.25` (engine `0.1.73`, Ling-3.2-Air) 머지 (`057357bb8`)
  - 포크 자체 Qwen4-35B-A3B (`q4_lite`) 지원: 인-플레이스 병합 텐서 분할 (`native_dense.cpp`, `iq_pack.py`), `--family qwen4`, `update-engines.ps1/.sh` `q4-lite` 단계 (`d9b4b9e4e`)
  - RTX 5060 Laptop 8 GB 실측 벤치마크 문서화 ([docs/QWEN4.md](QWEN4.md), `463dbea6c`)
  - Upstream PR [#7774](https://github.com/Niko1221/Strata/pull/7774) (`ac85058ca`, 20 commits) 머지 및 충돌 해결 (`f9d66f7ae`)
    - 포함: `q4_lite` 엔진/패커 지원, `mtp_qwen4_rt.py`, `qwen4_split_gguf.py`, `make_profile.py --n-layer`, DFlash2 `--draft-tap block-input`, `qwen4` `ignore_merges = True`, gfx12 prompt attention fix
- **보류 중인 작업 (`rtx4070`)**:
  - `rtx4070:~/work-alt2/Strata`는 `463dbea6c` 기준으로 `q4-lite` (`sm_89`) 빌드 완료 상태 (PR `#7774` 머지 커밋 `f9d66f7ae` 반영 전)
  - `rtx4070:~/work-alt2/Strata/models/qwen4/Qwen4-35B-A3B-Heretic-IQ3_M.gguf`는 `scp` 중단으로 부분 파일만 남아 있음 (재전송 필요)

---

## 2. Upstream Qwen4-35B-A3B PR 후보 목록

### Tier 1 — 최우선 검토 및 반영 추천 (핵심 성능·서빙·드래프팅)

| PR | 제목 / 작성자 | 변경 규모 | 핵심 내용 | 포크(`f9d66f7ae`) 기준 비고 / 충돌 포인트 |
| --- | --- | --- | --- | --- |
| [#7795](https://github.com/Niko1221/Strata/pull/7795) | `[Engine] qsa_pattn: add G=8 warp butterfly reduction for q4_lite` (`@li-yifei`) | +91 / -66 (3 files) | `q4_lite`(16:2 heads, G=8) 전용 `qsa_pattn` warp butterfly reduction 최적화 및 parity 테스트 | `#7774`가 건드린 `q4_lite.hpp`, `qsa_pattn.cu`와 인접 충돌 가능 — **가장 작고 성능 이득이 명확해 1순위 추천** |
| [#7797](https://github.com/Niko1221/Strata/pull/7797) | `[Engine] dflash2: generalize CUDA drafter and serve gating for Qwen4-35B-A3B (q4_lite)` (`@li-yifei`) | +686 / -145 (10 files) | DFlash2 CUDA 드래프터와 서빙 게이팅을 `q4_lite`로 일반화 (`dflash2.cu/cpp`, `dflash2_pack.py`, `drafting.py`, `server.py`) | `#7774`의 `--draft-tap block-input` 및 `drafting.py`와 시너지 크며 `drafting.py`, `generate.cpp`, `server.py` 충돌 검토 필요 |
| [#7782](https://github.com/Niko1221/Strata/pull/7782) | `[Engine] serve: Qwen4 compact think template, effort mapping, and XML tool parsing` (`@zacharyblasczyk`) | +497 / -14 (4 files) | Qwen4 채팅 템플릿의 `reasoning_effort` (`xhigh/high/low/off`) 매핑, compact `<think>` 처리, XML tool call 파싱 및 단위 테스트 | 현재 포크 `serve/frontend.py`, `serve/server.py`에는 Qwen4 전용 `reasoning_effort` 매핑이 없음 — **실제 API 서빙 품질에 직결** |

### Tier 2 — 선별 통합 추천 (NVFP4 / MTP 툴링 / 인테이크 테스트)

| PR | 제목 / 작성자 | 변경 규모 | 핵심 내용 | 포크(`f9d66f7ae`) 기준 비고 / 충돌 포인트 |
| --- | --- | --- | --- | --- |
| [#7798](https://github.com/Niko1221/Strata/pull/7798) | `[Engine] tools: support Qwen4MoeForConditionalGeneration NVFP4 conversion and F32 PLE FP8 scale` (`@li-yifei`) | +144 / -17 (5 files) | `strata-gguf-py`에 `Qwen4MoeForConditionalGeneration` NVFP4 변환 및 `ple_fp8_pack.py` F32 PLE FP8 scale 지원 | 기존 코드와 충돌 거의 없음. Blackwell(`sm_120`) NVFP4 경로에 유용 |
| [#7784](https://github.com/Niko1221/Strata/pull/7784) | `[Engine] qwen4_intake: add q4_lite geometry checks, qwen4 pre-tokenizer, and UD-Q4_K_XL fixture` (`@zacharyblasczyk`) | +330 / -40 (7 files) | `qwen4_intake.py`에 `q4_lite` 검증, `UD-Q4_K_XL` fixture, `test_qwen4_intake.py` / `test_strata_tokenizer.py` 추가 | `family_layout.hpp`, `strata_tokenizer.py`, `test_tool_format.py` 일부 중복 — 인테이크/테스트 부분 선별 통합 |
| [#7786](https://github.com/Niko1221/Strata/pull/7786) | `[Engine] tools: add qwen4_mtp_rt.py to pack Qwen4-35B-A3B GGUF MTP layers (IQ4_NL / native)` (`@phosphorhouse`) | +542 / -0 (2 files) | Qwen4-35B-A3B GGUF MTP 레이어의 IQ4_NL / native 패킹 도구 (`qwen4_mtp_rt.py`) | `#7774`의 `mtp_qwen4_rt.py`와 기능 비교 필요 (IQ4_NL/native MTP 패킹이 필요하면 채택) |
| [#7779](https://github.com/Niko1221/Strata/pull/7779) | `[Engine] mtp_rt.py: take the draft layer's sizes from its tensors (Qwen4-35B-A3B BF16 MTP)` (`@IronicDeGawd`) | +90 / -1 (2 files) | 기존 `mtp_rt.py`가 텐서 형상에서 드래프트 레이어 크기를 자동 추론하도록 일반화 | 충돌 최소, `mtp_rt.py` 재사용성 개선 |

### Tier 3 — 중복 많아 부분 대조만 권장

| PR | 제목 / 작성자 | 변경 규모 | 비고 |
| --- | --- | --- | --- |
| [#7790](https://github.com/Niko1221/Strata/pull/7790) | `[Engine] support Qwen4-35B-A3B: new shape, fused tensors, in-file MTP, qwen4 tokenizer` (`@cdhcrs`) | +624 / -76 (13 files) | Fused tensor 분할(`native_dense.cpp`, `iq_pack.py`), in-file MTP, `qwen4` 토크나이저는 이미 포크(`d9b4b9e4e`) + `#7774`에 반영됨. 다만 `test_effort_levels.py`, `q4geo_synth.py`, `native_dense.cpp` 엣지 케이스만 diff 대조 후 필요한 조각만 선별 권장 |

### 참고 — 커뮤니티 벤치마크 PR (코드 변경 없음)

- [#7802](https://github.com/Niko1221/Strata/pull/7802): RTX 3090 + agent install guide (`@adamjen`)
- [#7800](https://github.com/Niko1221/Strata/pull/7800): Radeon VII 16 GB (`gfx906`) UD-IQ3_XXS (`@Zuzik01`)
- [#7799](https://github.com/Niko1221/Strata/pull/7799): 3× 32 GB Tesla Q8 (`@noahark`)
- [#7789](https://github.com/Niko1221/Strata/pull/7789): RTX 2080 Ti Q4_K_M (`@onkanat`)
- [#7785](https://github.com/Niko1221/Strata/pull/7785): RTX 5090 UD-Q4_K_XL raw + MTP (`@zacharyblasczyk`)
- [#7780](https://github.com/Niko1221/Strata/pull/7780): RTX 3090 UD-Q4_K_XL (`@cxfcxf`)
- [#7778](https://github.com/Niko1221/Strata/pull/7778): RTX 4090 IQ3_XXS (`@rioryugen`)

---

## 3. 다음 세션 추천 진행 순서

1. **Tier 1 PR 선별 머지/이식**: `#7795` → `#7782` → `#7797` 순서로 fetch (`git fetch upstream pull/<N>/head:pr-<N>`) 후 충돌 검토 및 통합.
2. **Tier 2 선택 반영**: 필요에 따라 `#7798` (NVFP4/PLE FP8), `#7784` (intake/tests), `#7786` 또는 `#7779` (MTP 툴링) 반영.
3. **검증 및 빌드**:
   - 로컬 Windows: `.\update-engines.ps1 strata q4-lite` 및 Python 테스트 (`test_iq_pack.py`, `test_tool_format.py`, `test_setup_choices.py`, 신규 Qwen4 테스트) 실행.
   - 원격 `rtx4070`: `git pull` → `./update-engines.sh q4-lite` 재빌드 → `Qwen4-35B-A3B-Heretic-IQ3_M.gguf` 전송 완료 → `iq_pack.py --compat-bf16` + RTX 4070 Ti 12 GB / 22 GiB RAM 추론 및 속도 측정.
