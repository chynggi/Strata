# Handoff: Upstream Qwen4-35B-A3B PR 통합 현황

> 마지막 갱신: 2026-12-04 20:50 KST  
> 기준 레포: `origin` (`chynggi/Strata`), `upstream` (`Niko1221/Strata`)

---

## 1. 현재 포크 상태 스냅샷

- **브랜치 / 기준 커밋**: `main` (2026-12-04 기준 `upstream` Qwen4-35B-A3B 관련 주요·마이너 PR 18건 + `#7774` 통합 완료)
- **반영 완료된 사항**:
  - `upstream/main` `v0.2.25` (engine `0.1.73`, Ling-3.2-Air) 머지 (`057357bb8`)
  - 포크 자체 Qwen4-35B-A3B (`q4_lite`) 지원 및 RTX 5060 Laptop 8 GB 실측 벤치마크 문서화 ([docs/QWEN4.md](QWEN4.md), `d9b4b9e4e`, `463dbea6c`)
  - Upstream PR [#7774](https://github.com/Niko1221/Strata/pull/7774) 머지 (`f9d66f7ae`)
  - **1차/2차 Qwen4 및 CUDA PR 18건 순차 통합 완료** (`4aa127f7f`..`589956afc`):
    - 핵심 CUDA/서빙: `#7795` (`qsa_pattn` G=8 warp butterfly), `#7796` (`gdn_ab_body` n=2048 unroll), `#7812` (batched CUDA 256/8 routing), `#7817` (Q8 HC-down `RPW=2`), `#7782` (Qwen4 compact `<think>`, effort 매핑, XML tool call)
    - DFlash2: `#7797` (`q4_lite` CUDA drafter + serve gating), `#7810` (causal block attention)
    - MTP / 인테이크: `#7779` (`mtp_rt.py` shape 추론), `#7786` (`qwen4_mtp_rt.py` IQ4_NL/native), `#7784` (`qwen4_intake` geometry checks & fixture) + 포크 `native_mmvq.cu`/`joyai-llm` 정합 수정 (`589956afc`)
    - NVFP4 / Blackwell: `#7798` (`Qwen4MoeForConditionalGeneration` NVFP4 변환 + F32 PLE FP8 scale), `#7813` (Blackwell K-quant MXFP8 MoE prefill), `#7816` (NVFP4 512-wide sub-warp)
    - T=16 배치 최적화: `#7815` (wide T=16 grouped batch verification), `#7823` (slot-grouped GDN conv1d), `#7824` (slot-grouped QSA KV+indexer append), `#7827` (single-pass wide `lm_head` + dense TC width gate)
    - Ampere/Ada CUDA decode HC read: `#7709` (opt-in `STRATA_HC_FAST`)
- **검증 상태**:
  - 로컬 Windows (RTX 3060 12 GB, `sm_86`, CUDA 13.3): `q4-lite` (`strata.exe`, `0.1.73`, `q4_lite`) 빌드 및 스모크 체크 통과
  - Python 테스트: `test_qwen4_template.py`, `test_tool_format.py`, `test_drafting_q4_lite.py` (11/11), `test_mtp_rt_shapes.py`, `test_qwen4_mtp_rt.py`, `test_qwen4_intake.py`, `test_strata_tokenizer.py`, `test_iq_pack.py`, `test_setup_choices.py` 통과
- **남은 작업 (`rtx4070` 원격 등)**:
  - `rtx4070:~/work-alt2/Strata`: `git pull` → `./update-engines.sh q4-lite` (`sm_89`) 재빌드
  - `rtx4070:~/work-alt2/Strata/models/qwen4/Qwen4-35B-A3B-Heretic-IQ3_M.gguf` 전송 완료 후 `iq_pack.py --compat-bf16` + RTX 4070 Ti 12 GB / 22 GiB RAM 추론 및 속도 측정
  - 필요 시 로컬 기본 `strata` (`Flash-Next`) / `strata-poly` 등 타 엔진도 `.\update-engines.ps1`로 갱신

---

## 2. 미반영 / 참고 PR 목록 (2026-12-04 20:22 KST 기준)

### 보류 (중복 또는 대형 비-Qwen4 기능)
- [#7790](https://github.com/Niko1221/Strata/pull/7790) (`@cdhcrs`), [#7807](https://github.com/Niko1221/Strata/pull/7807) (`@J-Reed700`): Qwen4-35B-A3B 기본 지원(fused tensor 분할, MTP skip, `qwen4` 토크나이저) — 포크(`d9b4b9e4e` + `#7774`)에 이미 반영되어 대부분 중복.
- [#7707](https://github.com/Niko1221/Strata/pull/7707) (`@darl0510`, +1257/-139): `--kv k8t4` / `--kv turbo4` (4-bit KV 양자화) — 12 GB VRAM(3060 / 4070 Ti) 장문 컨텍스트에 유용하나 변경 규모가 커서 별도 검토 권장.
- [#7180](https://github.com/Niko1221/Strata/pull/7180) (`@purrsec`): 멀티 슬롯 시 expert cache에서 VRAM 동적 대여 — 동시 요청이 필요할 때 별도 검토.

### 커뮤니티 벤치마크 PR (코드 변경 없음)
- [#7818](https://github.com/Niko1221/Strata/pull/7818): RTX 5070 Ti `Q4_K_M` (`@MashXP`)
- [#7814](https://github.com/Niko1221/Strata/pull/7814): Radeon AI PRO R9700 with/without MTP (`@zihaomu`)
- [#7809](https://github.com/Niko1221/Strata/pull/7809): RTX 3090 (+ 5060 Ti) `UD-Q4_K_XL` default vs tuned, 1M ctx (`@IronicDeGawd`)
- [#7802](https://github.com/Niko1221/Strata/pull/7802): RTX 3090 + agent install guide (`@adamjen`)
- [#7800](https://github.com/Niko1221/Strata/pull/7800): Radeon VII 16 GB (`gfx906`) `UD-IQ3_XXS` (`@Zuzik01`)
- [#7799](https://github.com/Niko1221/Strata/pull/7799): 3× 32 GB Tesla Q8 (`@noahark`)
- [#7789](https://github.com/Niko1221/Strata/pull/7789): RTX 2080 Ti `Q4_K_M` (`@onkanat`)
- [#7785](https://github.com/Niko1221/Strata/pull/7785): RTX 5090 `UD-Q4_K_XL` raw + MTP (`@zacharyblasczyk`)
- [#7780](https://github.com/Niko1221/Strata/pull/7780): RTX 3090 `UD-Q4_K_XL` (`@cxfcxf`)
- [#7778](https://github.com/Niko1221/Strata/pull/7778): RTX 4090 `IQ3_XXS` (`@rioryugen`)
