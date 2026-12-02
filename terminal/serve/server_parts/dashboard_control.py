"""Local GPU dashboard control. All admission and command state shares Service.status_lock."""
from contextvars import ContextVar
import hmac
import ipaddress
import os
import re
import threading
from pathlib import Path


# The same unload path handles plain engines, each replica and the optional encoder.
# Only the dashboard worker requests QUIT without escalating a timeout to terminate/kill.
graceful_release = ContextVar("dashboard_graceful_release", default=False)


def quit_and_wait(proc, timeout):
    if proc.poll() is not None:
        return
    try:
        if not proc.stdin.closed:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.stdin.close()
    except (OSError, ValueError):
        pass  # a previous QUIT or a process already exiting: wait on the real child handle
    proc.wait(timeout=timeout)


class AdmissionClosed(RuntimeError):
    pass


class DashboardControl:
    def __init__(self, service):
        self.service = service
        self.profile = service.model
        self.config = service.config_path
        self.accepting = False
        self.reason = "Strata가 점검 중입니다"
        self.revision = 0
        self.last_command = None
        self.pending = None
        self.release_id = None
        self.error = None
        self.unload_requests = 0
        self.permit = threading.local()
        self.token_path = Path(os.environ.get("GPU_DASHBOARD_TOKEN_FILE", "C:/ProgramData/AI-Dashboard/control.token"))

    def authorized(self, peer, supplied):
        try:
            if not ipaddress.ip_address(peer).is_loopback:
                return False
            token = self.token_path.read_text(encoding="utf-8-sig").strip()
        except (OSError, ValueError):
            return False
        return bool(re.fullmatch(r"[0-9a-fA-F]{64}", token)) and hmac.compare_digest(
            token.encode(), supplied.encode())

    def check_load(self):
        if not getattr(self.permit, "active", False):
            with self.service.status_lock:
                if not self.accepting:
                    raise AdmissionClosed(self.reason)

    def _counts(self):
        svc = self.service
        # A disconnected client may have returned while the native batch slot is still waiting for BDONE.
        releasing = sum(len(getattr(engine, "slot_releasing", ()))
                        for engine in (getattr(svc.engine, "engines", None) or [svc.engine]))
        running = max(len(svc.live_reqs), int(bool(svc.status.get("busy"))), releasing)
        return running, int(svc.status.get("queued") or 0)

    def _status(self):
        svc = self.service
        running, queued = self._counts()
        return dict(engine="strata", instance_id=svc.instance_id, revision=self.revision,
                    accepting=self.accepting and not svc.draining, reason=self.reason,
                    admitted=svc.admission_reserved, running=running, queued=queued,
                    loaded=svc.loaded(), encoder_loaded=bool(svc.vision and svc.vision.alive()),
                    profile=svc.model, release_id=self.release_id,
                    pending_action=self.pending and self.pending["action"],
                    pending_operation_id=self.pending and self.pending["operation_id"], error=self.error)

    def status(self):
        with self.service.status_lock:
            return self._status()

    def command(self, cmd):
        if (not isinstance(cmd, dict) or cmd.get("action") not in ("close", "prepare", "release", "open")
                or type(cmd.get("revision")) is not int or cmd["revision"] < 1
                or not all(isinstance(cmd.get(k), str) and cmd[k] for k in ("operation_id", "expected_instance_id"))
                or not isinstance(cmd.get("reason"), str)):
            return 400, {"error": {"message": "잘못된 제어 명령입니다"}}
        svc = self.service
        conflict = 409, {"error": {"message": "현재 인스턴스 또는 상태와 맞지 않는 명령입니다"}}
        action = cmd["action"]
        with svc.status_lock:
            if cmd["expected_instance_id"] != svc.instance_id or cmd["revision"] < self.revision:
                return conflict
            if cmd == self.last_command:
                return 200, self._status()
            if cmd["revision"] == self.revision or svc.draining or (self.pending and action != "close"):
                return conflict
            if action in ("prepare", "release") and (self.accepting or svc.admission_reserved or any(self._counts())):
                return conflict
            if action == "open" and (self.error or not self._profile_ready()):
                return conflict
            self.last_command = cmd
            self.revision = cmd["revision"]
            self.accepting = action == "open"
            self.reason = cmd["reason"]
            if action in ("prepare", "release"):
                self.pending = cmd
                self.release_id = self.error = None
                threading.Thread(target=self._run, args=(cmd,), daemon=True, name="gpu-dashboard-control").start()
            return 200, self._status()

    def _profile_ready(self):
        svc = self.service
        return svc.model == self.profile and svc.config_path == self.config and svc.loaded() and not svc._vision_down()

    def _run(self, cmd):
        svc = self.service
        error = None
        self.permit.active = True
        graceful = graceful_release.set(cmd["action"] == "release")
        try:
            if cmd["action"] == "prepare":
                if svc.config_path != self.config:
                    # The launch file can live outside the registry's strata-*.json pattern.
                    svc._switch_to({"id": self.profile, "config": self.config})
                svc.load()
                if not self._profile_ready():
                    raise RuntimeError("profile not ready")
            else:
                result = svc.unload()
                if result not in ("unloaded", "not loaded") or svc.loaded() or (svc.vision and svc.vision.alive()):
                    raise RuntimeError("engine or encoder still resident")
        except (Exception, SystemExit) as exc:
            # The exception may contain private hook output or launch arguments. Only expose the failure class.
            error = f"Strata {'로드' if cmd['action'] == 'prepare' else '해제'} 실패 ({type(exc).__name__})"
        finally:
            graceful_release.reset(graceful)
            self.permit.active = False
            with svc.admission_changed:
                self.pending = None
                self.error = error
                if cmd["action"] == "release" and error is None:
                    self.release_id = cmd["operation_id"]
                svc.admission_changed.notify_all()
