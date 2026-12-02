"""Managed admission and handoff over Strata's actual HTTP endpoints."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import io
import json
import os
import secrets
import tempfile
import subprocess
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from serve import test_lifecycle


class Encoder:
    elastic = False

    def __init__(self):
        self.resident = False

    def alive(self):
        return self.resident

    def restart(self):
        self.resident = True

    def unload(self):
        self.resident = False


class UnmanagedLoad(unittest.TestCase):
    def test_existing_service_caller_can_restart_without_dashboard_state(self):
        from serve.test_crash_loop_restart import DyingEngine, service
        engine = DyingEngine("engine fault", fail_start=True)
        legacy = service(engine)
        with self.assertRaisesRegex(RuntimeError, "the engine did not start"):
            legacy.ensure_loaded()
        self.assertEqual(engine.restarts, 1)


class ManagedServer(unittest.TestCase):
    request = test_lifecycle.Lifecycle.request
    reason = "현재 ComfyUI가 GPU를 사용 중입니다"
    chat = {"messages": [{"role": "user", "content": "Hello"}], "stream": True,
            "max_tokens": 32, "reasoning_effort": "none"}

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.token_file = Path(temp.name) / "control.token"
        token = secrets.token_hex(32)
        self.token_file.write_text(token + "\n", encoding="utf-8")
        self.control_headers = {"X-GPU-Dashboard-Token": token}
        env = mock.patch.dict(os.environ, GPU_DASHBOARD_TOKEN_FILE=str(self.token_file))
        env.start()
        self.addCleanup(env.stop)
        tok = server.ByteTokenizer()
        self.engine = test_lifecycle.ResidentEngine(tok)
        self.vision = Encoder()
        self.svc = server.Service(self.engine, tok, server.ChatTemplate(Path(__file__).with_name("chat_template.jinja")),
                                  model_name="orca-uncensored-iq3_xxs", vision=self.vision)
        self.svc.dashboard_managed = True
        self.svc.api_monitor = True
        self.httpd = httpd = server.serve(self.svc, port=0)
        self.port = httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

    def status(self):
        code, status = self.request("/gpu-dashboard/status", headers=self.control_headers)
        self.assertEqual(code, 200, status)
        return status

    def command(self, action, revision, **overrides):
        command = dict(operation_id="handoff", revision=revision, expected_instance_id=self.svc.instance_id,
                       reason=self.reason, action=action)
        return self.request("/gpu-dashboard/command", {**command, **overrides}, self.control_headers)

    def wait_for(self, **values):
        deadline = time.monotonic() + 5
        while True:
            status = self.status()
            if all(status.get(key) == value for key, value in values.items()):
                return status
            self.assertLess(time.monotonic(), deadline, status)
            time.sleep(0.01)

    def prepare_open(self):
        code, _ = self.command("prepare", 1)
        self.assertEqual(code, 200)
        status = self.wait_for(loaded=True, encoder_loaded=True, pending_action=None)
        self.assertFalse(status["accepting"])
        self.assertEqual(status["profile"], "orca-uncensored-iq3_xxs")
        self.assertTrue(self.command("open", 2)[1]["accepting"])

    def test_closed_routes_do_not_wake_engine(self):
        self.assertFalse(self.status()["accepting"])
        self.svc.api_key = "ordinary-client-key"
        self.assertEqual(self.request("/v1/messages", self.chat)[0], 401)
        self.assertFalse(self.command("close", 1)[1]["accepting"])
        auth = {"Authorization": "Bearer ordinary-client-key"}
        for path in ("/load", "/api/models/load", "/v1/load", "/v1/vram", "/slots/0"):
            code, _ = self.request(path, {}, {**auth, "Origin": "https://foreign.example"})
            self.assertEqual(code, 403, path)
        for path in ["/v1/chat/completions", "/v1/messages", "/v1/v1/messages?beta=true", "/v1/responses",
                     "/load", "/v1/load", "/api/models/load", "/v1/images/generations", "/v1/vram",
                     "/slots/0?action=restore"]:
            with self.subTest(path=path):
                code, payload = self.request(path, self.chat, auth)
                self.assertEqual(code, 503, payload)
                self.assertIn("ComfyUI", payload["error"]["message"])
                if "messages" in path:
                    self.assertEqual(payload["type"], "error")
        self.assertEqual(self.request("/v1/status", headers=auth)[0], 200)
        self.assertEqual(self.request("/api/requests", headers=auth)[0], 200)
        self.assertEqual(self.request("/v1/v1/messages/count_tokens", self.chat, auth)[0], 200)
        self.assertEqual(self.engine.starts, 0)

    def test_close_preserves_admitted_stream(self):
        self.engine.batch = 4
        self.prepare_open()
        starts = self.engine.starts
        raw = json.dumps(self.chat).encode()
        clients = []
        # Send just the headers. All four handlers have reserved admission before their bodies arrive.
        for _ in range(4):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
            self.addCleanup(conn.close)
            conn.putrequest("POST", "/v1/chat/completions")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(len(raw)))
            conn.endheaders()
            clients.append(conn)
        self.wait_for(admitted=4)
        self.assertEqual(self.command("close", 3)[1]["admitted"], 4)
        self.assertEqual(self.request("/v1/chat/completions", self.chat)[0], 503)
        self.assertEqual(self.command("release", 4)[0], 409)
        generating = threading.Event()
        self.addCleanup(generating.set)
        original_generate = self.engine.generate

        def hold_slot(*args, **kwargs):
            generating.wait(5)
            yield from original_generate(*args, **kwargs)

        self.engine.generate = hold_slot
        for conn in clients:
            conn.send(raw)
        try:
            self.wait_for(admitted=4, running=4)
        finally:
            generating.set()
        for conn in clients:
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertIn(b"data: [DONE]", response.read())
        self.wait_for(admitted=0)
        self.assertEqual(self.engine.starts, starts)
        self.assertEqual(self.command("release", 5)[0], 200)
        self.wait_for(release_id="handoff", encoder_loaded=False, loaded=False)
        self.assertEqual(self.request("/api/requests")[0], 200)

    def test_command_fencing_and_private_access(self):
        self.assertEqual(self.request("/gpu-dashboard/status")[0], 403)
        self.assertEqual(self.request("/gpu-dashboard/status", headers={"X-GPU-Dashboard-Token": "bogus"})[0], 403)
        self.assertEqual(self.command("open", 1, expected_instance_id="old-process")[0], 409)
        self.assertEqual(self.command("open", 1)[0], 409)
        self.assertEqual(self.command("prepare", True)[0], 400)
        first = self.command("close", 5)
        self.assertEqual(first[0], 200)
        self.assertEqual(self.command("close", 5), first)
        self.assertEqual(self.command("open", 5)[0], 409)
        self.assertEqual(self.command("close", 4)[0], 409)
        self.assertEqual(self.command("close", 6, reason="점검 중입니다")[1]["reason"], "점검 중입니다")

    def test_idle_or_public_unload_cannot_evict_an_admitted_stream(self):
        self.prepare_open()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(conn.close)
        raw = json.dumps(self.chat).encode()
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Length", str(len(raw)))
        conn.endheaders()
        self.wait_for(admitted=1)
        self.assertEqual(self.request("/v1/unload", {})[0], 409)
        self.assertEqual(self.svc.unload(idle_for=0), "busy")
        self.assertTrue(self.status()["loaded"])
        conn.send(raw)
        self.assertIn(b"[DONE]", conn.getresponse().read())

    def test_concurrent_public_unloads_do_not_wait_for_each_other(self):
        self.prepare_open()
        with ThreadPoolExecutor(max_workers=2) as pool:
            with self.svc.fifo:
                callers = [pool.submit(self.request, "/v1/unload?wait=2", {}) for _ in range(2)]
                self.wait_for(admitted=2)
            results = [call.result(timeout=4) for call in callers]
        self.assertEqual([code for code, _ in results], [200, 200])
        self.assertCountEqual([body["status"] for _, body in results], ["unloaded", "not loaded"])
        self.assertEqual(self.engine.closes, 1)

    def test_startup_from_managed_profile_with_missing_token(self):
        from serve import test_tool_format
        root = self.token_file.parent
        tokenizer = test_tool_format.UnknownPreTokenizerAtStart().pack(root, "qwen35")
        (tokenizer / "merges.json").write_text("[]", encoding="utf-8")
        profile = root / "iq3_xxs-256k.json"
        profile.write_text(json.dumps({
            "dashboard_managed": True, "model_name": "orca-uncensored-iq3_xxs", "parallel": 4,
            "exe": "absent-engine", "args": [], "tokenizer": str(tokenizer),
            "vision": {"exe": "absent-encoder", "model": "absent", "mmproj": "absent"},
        }), encoding="utf-8")
        self.token_file.unlink()
        class ReachedHTTP(Exception):
            pass
        start_http = server.serve
        def check(svc, host, port):
            self.assertFalse(svc.loaded())
            self.assertFalse(svc.vision.alive())
            httpd = start_http(svc, host=host, port=port)
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)
            self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
            self.assertEqual(self.request("/v1/load", {})[0], 503)
            self.assertEqual(self.request("/gpu-dashboard/status", headers=self.control_headers)[0], 403)
            self.assertEqual(self.request("/api/health")[0], 200)
            raise ReachedHTTP
        with mock.patch.object(server, "serve", side_effect=check), \
                mock.patch.object(server.Vision, "work_dir", return_value=root), self.assertRaises(ReachedHTTP):
            server.main(["--engine", "strata", "--config", str(profile), "--port", "0"])

    def test_stuck_process_is_left_alive_and_release_is_unconfirmed(self):
        for kind in ("engine", "encoder"):
            with self.subTest(kind=kind):
                proc = mock.Mock(stdin=io.StringIO(), stdout=io.StringIO())
                proc.poll.return_value = None
                proc.wait.side_effect = subprocess.TimeoutExpired(kind, 1)
                if kind == "engine":
                    native = server.StrataEngine("missing-executable", [], lazy=True)
                    native.proc, native.ended = proc, False
                    self.svc.engine = native
                else:
                    self.svc.engine = self.engine
                    native = object.__new__(server.Vision)
                    native.proc, native.stopped, native.elastic = proc, False, False
                    self.svc.vision = native
                revision = self.status()["revision"] + 1
                self.assertEqual(self.command("release", revision)[0], 200)
                result = self.wait_for(pending_action=None)
                self.assertTrue(result["error"])
                self.assertIsNone(result["release_id"])
                self.assertIs(native.proc, proc)
                proc.terminate.assert_not_called()
                proc.kill.assert_not_called()

    def test_ended_protocol_with_live_native_process_is_not_released(self):
        native = server.StrataEngine("absent-engine", [], lazy=True)
        proc = mock.Mock(stdin=io.StringIO(), stdout=io.StringIO())
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 1)
        native.proc, native.ended = proc, True
        self.svc.engine = native
        self.assertFalse(native.alive())
        self.assertEqual(self.command("release", 1)[0], 200)
        status = self.wait_for(pending_action=None)
        self.assertIsNone(status["release_id"])
        self.assertTrue(status["error"])
        proc.kill.assert_not_called()

    def test_shutdown_drain_waits_for_control_worker_and_cannot_reopen(self):
        started, finish = threading.Event(), threading.Event()
        original = self.engine.restart

        def slow_start():
            started.set()
            finish.wait(5)
            original()

        self.engine.restart = slow_start
        try:
            self.assertEqual(self.command("prepare", 1)[0], 200)
            self.assertTrue(started.wait(2))
            self.assertEqual(self.svc.begin_drain(), 1)
            self.assertEqual(self.svc.wait_for_drain(0.01), 1)
        finally:
            finish.set()
        self.assertEqual(self.svc.wait_for_drain(5), 0)
        self.assertEqual(self.command("open", 2)[0], 409)
        self.assertFalse(self.status()["accepting"])

    def test_non_loopback_peer_with_valid_token_cannot_control(self):
        accept = self.httpd.get_request

        def from_network():
            connection, peer = accept()
            return connection, ("192.0.2.4", peer[1])

        with mock.patch.object(self.httpd, "get_request", side_effect=from_network):
            self.assertEqual(self.request("/gpu-dashboard/status", headers=self.control_headers)[0], 403)
            self.assertEqual(self.command("prepare", 1)[0], 403)
        self.assertEqual(self.engine.starts, 0)

    def test_release_reports_completion_after_encoder_returns(self):
        self.prepare_open()
        self.command("close", 3)
        started, finish = threading.Event(), threading.Event()
        unload = self.vision.unload
        def wait_then_unload():
            started.set()
            finish.wait(5)
            unload()
        self.vision.unload = wait_then_unload
        try:
            code, result = self.command("release", 4)
            self.assertEqual(code, 200)
            self.assertEqual(result["pending_action"], "release")
            self.assertTrue(started.wait(2))
            retry = self.command("release", 4)[1]
            self.assertEqual(retry["pending_operation_id"], "handoff")
            self.assertIsNone(retry["release_id"])
            self.assertEqual(self.command("open", 5)[0], 409)
        finally:
            finish.set()
        self.wait_for(release_id="handoff", pending_action=None, encoder_loaded=False)
        self.assertEqual(self.engine.closes, 1)
