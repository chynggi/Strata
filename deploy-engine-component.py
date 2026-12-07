"""deploy-engine-component.py - deploys a local Strata + Strata-Vision build into the default engine component path.

Called by update-engines.ps1 after building/updating `strata` and/or `vision` in `terminal/engine/`.
Unlike `strata components add-build`, this safely updates an existing local package folder of the same
version (incremental rebuild) as well as installing a new version, then activates it in `.updates/state.json`.

  python deploy-engine-component.py --src terminal/engine --backend cuda
  python deploy-engine-component.py --src terminal/engine --backend cuda --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMINAL = HERE / "terminal"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _detect_hardware(updater, backend: str) -> dict:
    hw = updater.detect_hardware()
    if backend and not hw.get("backend"):
        hw = {**hw, "backend": backend}
    return hw


def deploy(src_dir: Path, *, backend: str = "cuda", components_root: Path | None = None, dry_run: bool = False) -> dict:
    sys.path.insert(0, str(TERMINAL))
    sys.path.insert(0, str(HERE))

    from strata_control import engine_component as ec
    from strata_control import engine_library as lib
    from strata_control import folder_use, local_engine, longpath, updater
    from strata_control.targets import backend_supported, host_platform

    folder = src_dir.expanduser().resolve()
    if not folder.is_dir():
        raise local_engine.AddBuildError(f"소스 엔진 폴더가 없습니다: {folder}", 2)

    exe = local_engine._entrypoint(folder)
    build = local_engine._build_record(folder)
    family = (backend or local_engine.backend_of(build) or "").strip().lower()
    if not family:
        raise local_engine.AddBuildError("백엔드를 판별할 수 없습니다 (--backend 지정 필요)", 2)

    target = host_platform()
    ok, why = backend_supported(family, target)
    if not ok:
        raise local_engine.AddBuildError(f"{family} 엔진은 이 PC에서 실행할 수 없습니다 ({why})", 5)

    version = local_engine._version_of(exe, folder)
    archs = local_engine.archs_of(build, family)
    if not archs and family == "cuda":
        archs = list(ec.cuda_archs_present())
    elif not archs and family == "hip":
        archs = list(ec.hip_archs_present())
    if not archs and family != "cpu":
        raise local_engine.AddBuildError("BUILD.json 에 archs 가 없고 GPU 아키텍처를 감지하지 못했습니다", 2)

    root = Path(components_root).expanduser().resolve() if components_root else ec.components_dir()
    engines = ec.engine_dir(root)
    name = f"{version}-{target}-{family}{local_engine.LOCAL_SUFFIX}"
    final = engines / name
    files = local_engine._files(folder, exe)

    if dry_run:
        return {
            "dry_run": True,
            "action": "replace" if final.exists() else "install",
            "components_dir": str(root),
            "folder": name,
            "path": str(final),
            "version": version,
            "backend": family,
            "archs": archs,
            "files": [p.name for p in files],
        }

    engines.mkdir(parents=True, exist_ok=True)
    with updater.update_lock(root):
        serving = updater.serving_now()
        if serving:
            raise updater.UpdateError(
                "실행 중인 Strata 모델/서버가 있어 기본 실행 경로의 엔진을 교체할 수 없습니다. "
                "서버를 중지한 뒤 다시 실행하세요.",
                7,
            )
        if final.exists() and folder_use.in_use(final):
            raise updater.UpdateError(
                f"기본 실행 경로의 엔진이 사용 중입니다 ({final}). 사용 중인 프로세스를 종료한 뒤 다시 실행하세요.",
                7,
            )

        staging = Path(tempfile.mkdtemp(prefix=".deploy-", dir=engines))
        aside: Path | None = None
        replaced = final.exists()
        try:
            entries = []
            for src in files:
                dst = staging / src.name
                shutil.copy2(src, dst)
                entries.append({"path": src.name, "sha256": _sha256(dst), "bytes": dst.stat().st_size})
            manifest = {
                "schema_version": 2,
                "id": ec.COMPONENT_ID,
                "name": ec.COMPONENT_ID,
                "version": version,
                "platform": target,
                "backend": family,
                "archs": archs,
                "min_driver": {},
                "build_id": "local:" + str(build.get("source") or "local"),
                "min_runtime": None,
                "entrypoint": exe.name,
                "files": entries,
                "signature": None,
                "local": True,
                "notes": "built on this computer (update-engines); not signed by Strata",
            }
            (staging / ec.MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
            component = ec.read_manifest(staging)
            ec.verify(component, full=True)

            if replaced:
                aside = engines / f".replace-{uuid.uuid4().hex[:8]}"
                try:
                    os.replace(longpath.long_path(final), longpath.long_path(aside))
                except OSError as exc:
                    raise updater.UpdateError(
                        f"기존 엔진 폴더를 교체할 수 없습니다 ({final}: {longpath.describe_oserror(exc)}). "
                        "사용 중인 프로세스를 종료한 뒤 다시 실행하세요.",
                        6,
                    ) from None
            try:
                os.replace(longpath.long_path(staging), longpath.long_path(final))
            except OSError as exc:
                if aside is not None and aside.exists() and not final.exists():
                    try:
                        os.replace(longpath.long_path(aside), longpath.long_path(final))
                    except OSError:
                        pass
                raise updater.UpdateError(
                    f"새 엔진 폴더를 배치할 수 없습니다 ({final}: {longpath.describe_oserror(exc)})",
                    6,
                ) from None
            if aside is not None and aside.exists():
                shutil.rmtree(longpath.long_path(aside), ignore_errors=True)
        finally:
            if staging.exists():
                shutil.rmtree(longpath.long_path(staging), ignore_errors=True)

        hw = _detect_hardware(updater, family)
        ctx = updater.Context(components=root, source="", trusted={}, hardware=hw, serving=updater.serving_now)
        state = updater.State(root)
        switch_out = lib.use_qwen_unlocked(ctx, state, name)

        resolved = ec.resolve(root, backend=hw.get("backend") or family, full=True)
        if resolved.root.name != name:
            raise updater.UpdateError(
                f"배포 후 활성화 검증 실패: 기대한 패키지는 {name} 이지만 {resolved.root.name} 이 선택되었습니다.",
                5,
            )

        return {
            "dry_run": False,
            "action": "replaced" if replaced else "installed",
            "components_dir": str(root),
            "folder": name,
            "path": str(final),
            "version": version,
            "backend": family,
            "archs": archs,
            "files": [e["path"] for e in entries],
            "bytes": sum(e["bytes"] for e in entries),
            "switch_status": switch_out.get("status"),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy local Strata + Strata-Vision build into Strata's default engine components directory.")
    ap.add_argument("--src", default="terminal/engine", help="Source engine folder (default: terminal/engine)")
    ap.add_argument("--backend", default="cuda", help="Engine backend (default: cuda)")
    ap.add_argument("--components-dir", default=None, help="Override components directory (default: STRATA_COMPONENTS_DIR or per-user default)")
    ap.add_argument("--dry-run", action="store_true", help="Print planned deployment without modifying files")
    ap.add_argument("--json", action="store_true", help="Output result as JSON")
    args = ap.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = HERE / src

    try:
        result = deploy(src, backend=args.backend, components_root=Path(args.components_dir) if args.components_dir else None, dry_run=args.dry_run)
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "exit_code", 1)
        print(f"  [오류] 기본 실행 경로 배포 실패: {exc}", file=sys.stderr)
        return code if isinstance(code, int) and code > 0 else 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    elif result["dry_run"]:
        print(f"  [dry-run] {result['action']}: {result['path']} ({', '.join(result['files'])})")
    else:
        verb = "갱신" if result["action"] == "replaced" else "신규 설치"
        print(f"  기본 실행 경로 {verb} 완료: {result['path']} (파일 {len(result['files'])}개, 활성화: {result['switch_status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
