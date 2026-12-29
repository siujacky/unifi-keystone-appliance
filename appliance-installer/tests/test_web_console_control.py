#!/usr/bin/env python3
"""Unit & HTTP integration tests for Unified Web NOC Monitor, 4-Step Wizard & 8-Tab Control Center (:8090)."""

from __future__ import annotations

from http.cookiejar import CookieJar
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

INSTALLER_ROOT = Path(__file__).resolve().parents[1]
FILES_ROOT = INSTALLER_ROOT / "files"
LIB_DIR = FILES_ROOT / "lib"
BIN_DIR = FILES_ROOT / "bin"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import interview_report_lib as iv_lib  # noqa: E402
import keystone_config_lib as cfg_lib  # noqa: E402
import web_console_lib as wc_lib  # noqa: E402


def _load_bin_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


portal_mod = _load_bin_module("keystone_interview_portal_web_test", BIN_DIR / "keystone-interview-portal.py")


class _SandboxRunner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(self, argv: list[str], timeout: float, stdin_text: str | None = None) -> cfg_lib.CmdResult:
        self.calls.append(list(argv))
        return cfg_lib.CmdResult(0, "ok\n", "")


class WebConsoleControlTest(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.ks_dir = self.root / "opt/keystone"
        self.ks_dir.mkdir(parents=True, exist_ok=True)
        for cf in (
            "docker-compose.yml",
            "docker-compose.cuda.yml",
            "docker-compose.ollama.yml",
            "docker-compose.whisper.yml",
            "docker-compose.aiport.yml",
            "config.default.yaml",
        ):
            shutil.copy2(FILES_ROOT / "compose" / cf, self.ks_dir / cf)
        shutil.copy2(FILES_ROOT / "compose/config.default.yaml", self.ks_dir / "config.yaml")
        (self.ks_dir / "state/aiport").mkdir(parents=True, exist_ok=True)
        (self.ks_dir / "state/models/yolox").mkdir(parents=True, exist_ok=True)
        (self.ks_dir / "state/models/yolox/dfine_x.onnx").write_bytes(b"X" * 4096)
        (self.ks_dir / "state-aiport-2").mkdir(parents=True, exist_ok=True)
        (self.ks_dir / "pgdata").mkdir(parents=True, exist_ok=True)

        self.appliance_json = self.root / "etc/keystone-appliance/appliance.json"
        self.rootfs = self.root / "rootfs"
        self.rootfs.mkdir(parents=True, exist_ok=True)
        self.cfg_runner = _SandboxRunner()
        self.app_paths = cfg_lib.AppliancePaths(
            keystone_dir=self.ks_dir,
            appliance_state_path=self.appliance_json,
            root_prefix=self.rootfs,
            runner=self.cfg_runner,
        )
        cfg_lib.ensure_initial_env(self.app_paths, controller_ip="192.168.50.1", advertise_ip="192.168.50.10")

        base_iv = iv_lib.resolve_interview_paths(keystone_dir=self.ks_dir)
        self.iv_paths = iv_lib.InterviewPaths(
            keystone_dir=base_iv.keystone_dir,
            state_dir=base_iv.state_dir,
            interview_dir=base_iv.interview_dir,
            db_path=base_iv.db_path,
            reports_dir=base_iv.reports_dir,
            appliance_state_path=self.appliance_json,
        )
        self.store = iv_lib.InterviewStore(self.iv_paths)
        self.cmd_calls: list[list[str]] = []

        def _fake_cmd(argv: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
            self.cmd_calls.append(list(argv))
            if argv and "docker" in argv[0] and "logs" in argv:
                return subprocess.CompletedProcess(argv, 0, "2026-12-28 INFO keystone ready\n", "")
            if argv and "journalctl" in argv[0]:
                return subprocess.CompletedProcess(argv, 0, "kernel: nvidia_rs: loaded GPU0\n", "")
            if argv and "smartctl" in argv[0]:
                smart_json = {
                    "model_name": "TEST-NVME-1TB",
                    "firmware_version": "1.0",
                    "smart_status": {"passed": True},
                    "nvme_smart_health_information_log": {
                        "percentage_used": 0,
                        "available_spare": 100,
                        "temperature": 36,
                        "power_on_hours": 110,
                        "media_errors": 0,
                        "data_units_written": 2000000,
                    },
                }
                return subprocess.CompletedProcess(argv, 0, json.dumps(smart_json), "")
            return subprocess.CompletedProcess(argv, 0, "step ok\n", "")

        self.httpd, self.portal = portal_mod.build_server(
            self.store,
            bind_host="127.0.0.1",
            port=0,
            start_scheduler=False,
            llm_fn=lambda *a, **kw: None,
            app_paths=self.app_paths,
            cmd_runner=_fake_cmd,
            synchronous_jobs=True,
        )
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thr = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thr.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.portal.stop_scheduler()
        self.httpd.server_close()
        self._thr.join(timeout=3.0)
        self._td.cleanup()

    def _login_and_get_csrf(self, pin: str = "4321") -> tuple[urllib.request.OpenerDirector, str]:
        jar = CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        if not self.portal.store.has_portal_secret():
            body = urllib.parse.urlencode({"pin": pin, "pin_confirm": pin}).encode("utf-8")
            with opener.open(urllib.request.Request(f"{self.base}/setup-pin", data=body, method="POST"), timeout=5) as r:
                html_doc = r.read().decode("utf-8")
        else:
            body = urllib.parse.urlencode({"pin": pin}).encode("utf-8")
            with opener.open(urllib.request.Request(f"{self.base}/login", data=body, method="POST"), timeout=5) as r:
                html_doc = r.read().decode("utf-8")
        m = re.search(r'name="csrf-token" content="([^"]+)"', html_doc)
        self.assertIsNotNone(m)
        return opener, m.group(1)

    def _post_json(
        self,
        opener: urllib.request.OpenerDirector,
        route: str,
        payload: dict,
        csrf: str = "",
    ) -> tuple[int, dict]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if csrf:
            headers["X-CSRF-Token"] = csrf
        req = urllib.request.Request(
            f"{self.base}{route}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with opener.open(req, timeout=5) as r:
                return r.status, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8")
            exc.close()
            return exc.code, json.loads(raw)

    def test_01_auth_and_csrf_enforced_across_all_console_endpoints(self) -> None:
        # Unauthenticated API GET/POST must return 401 JSON without leaking data
        for get_ep in ("/api/monitor/status", "/api/config/state", "/api/backup/download", "/api/logs"):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"{self.base}{get_ep}", timeout=5)
            self.assertEqual(ctx.exception.code, 401, get_ep)
            ctx.exception.close()

        opener, csrf = self._login_and_get_csrf()

        # Authenticated POST without CSRF token must return 403 JSON
        for post_ep in (
            "/api/config/save",
            "/api/wizard/finish",
            "/api/control/reload",
            "/api/control/reboot",
            "/api/control/shutdown",
            "/api/control/reset-adoption",
            "/api/control/factory-reset",
            "/api/security/tty1-pin",
        ):
            code, res = self._post_json(opener, post_ep, {"confirm": "RESET"}, csrf="")
            self.assertEqual(code, 403, post_ep)
            self.assertFalse(res["ok"])

        # Authenticated with valid CSRF works
        code, res = self._post_json(opener, "/api/security/tty1-pin", {"action": "set", "pin": "1357"}, csrf=csrf)
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])
        self.assertTrue(res["pin_enabled"])
        self.assertTrue(cfg_lib.verify_admin_pin(cfg_lib.load_appliance_meta(self.app_paths), "1357"))

    def test_02_monitor_snapshot_multi_gpu_x1_warning_and_multi_aiport_cameras(self) -> None:
        opener, _csrf = self._login_and_get_csrf()
        fake_gpus = [
            {
                "index": "0",
                "name": "RTX 5070",
                "uuid": "GPU-5070",
                "bus": "01:00.0",
                "gen_cur": "4",
                "gen_max": "5",
                "width_cur": "16",
                "width_max": "16",
                "pstate": "P8",
                "temp_c": 42.0,
                "fan_pct": 0.0,
                "pwr_w": 18.0,
                "pwr_cap_w": 250.0,
                "sm_pct": 6.0,
                "mem_util_pct": 3.0,
                "enc_pct": 0.0,
                "dec_pct": 0.0,
                "vram_used_mib": 11200.0,
                "vram_total_mib": 12288.0,
                "vram_free_mib": 1088.0,
                "vram_pct": 91.1,
                "role": "VLM+WHISPER",
                "slot_warning": False,
                "processes": [{"name": "ollama", "count": 1, "mem_mib": 7800}],
                "process_summary": "ollama: 7800 MiB, whisper: 3200 MiB",
            },
            {
                "index": "1",
                "name": "RTX 4060",
                "uuid": "GPU-4060",
                "bus": "04:00.0",
                "gen_cur": "3",
                "gen_max": "4",
                "width_cur": "1",
                "width_max": "8",
                "pstate": "P0",
                "temp_c": 47.0,
                "fan_pct": 30.0,
                "pwr_w": 36.0,
                "pwr_cap_w": 115.0,
                "sm_pct": 14.0,
                "mem_util_pct": 9.0,
                "enc_pct": 0.0,
                "dec_pct": 13.0,
                "vram_used_mib": 5100.0,
                "vram_total_mib": 8188.0,
                "vram_free_mib": 3088.0,
                "vram_pct": 62.3,
                "role": "KEYSTONE",
                "slot_warning": True,
                "processes": [{"name": "keystone", "count": 1, "mem_mib": 5100}],
                "process_summary": "keystone: 5100 MiB",
            },
        ]
        fake_ks = {
            "advertiseIp": "192.168.50.10",
            "control": {"connected": True, "consoleName": "OfficeNVR", "protectVersion": "7.4.119"},
            "searchDb": {"state": "connected"},
            "aiport": {
                "enabled": True,
                "connected": True,
                "_portTotal": 2,
                "_portConnected": 2,
                "totalSmartEvents": 420,
                "packageDetection": {"quantization": "x_fp16", "scansRun": 80, "totalPackages": 5},
                "audioVad": {"framesInferred": 1200},
                "audioClassifier": {"windowsInferred": 300},
                "pairedCameras": [
                    {
                        "name": "Front Lobby",
                        "deviceId": "AABBCCDDEEFF",
                        "width": 1920,
                        "height": 1080,
                        "fps": 30,
                        "framesAnalyzed": 9800,
                        "detectorFrames": 1200,
                        "eventsEmitted": 42,
                        "enabledTypes": ["person", "vehicle", "face", "licensePlate", "package"],
                        "audioVadRunning": True,
                        "analyzerLagMs": 74,
                        "framesDropped": 0,
                    }
                ],
            },
            "acceleration": {"hardware": {"videoDecode": {"backend": "cuda"}}},
            "inference": {
                "aiport:dfine_x": {"provider": "CUDAExecutionProvider", "runs": 15000, "failures": 0, "lastSuccessAt": 1700000000000},
                "clip:vision": {"provider": "CUDAExecutionProvider", "runs": 3200, "failures": 0},
            },
            "stt": {"backend": "openai", "model": "Systran/faster-whisper-large-v3", "transcriptions": 64, "lastElapsedMs": 1450},
            "vision": {"provider": "ollama", "model": "qwen3.5:9b"},
            "worker": {"captionCount": 29, "retroactiveCompleted": 500},
            "embeddings": {"retroactiveProcessing": True},
        }
        with (
            mock.patch.object(wc_lib, "query_gpus_structured", return_value=fake_gpus),
            mock.patch.object(wc_lib, "fetch_json", side_effect=lambda url, **kw: fake_ks if "8088" in url else {"models": [{"name": "qwen3.5:9b", "size": 6100000000}]}),
            mock.patch.object(wc_lib, "tcp_alive", return_value=True),
        ):
            with opener.open(f"{self.base}/api/monitor/status", timeout=5) as r:
                snap = json.loads(r.read().decode("utf-8"))
            self.assertEqual(snap["protect"]["console_name"], "OfficeNVR")
            self.assertEqual(snap["protect"]["aiport_badge"], "2/2 OK")
            self.assertEqual(snap["totals"]["video_decode"], "GPU NVDEC")
            self.assertEqual(snap["totals"]["gpu_runs"], 18200)
            self.assertEqual(snap["totals"]["cpu_runs"], 0)
            self.assertEqual(len(snap["gpus"]), 2)
            self.assertTrue(snap["gpus"][1]["slot_warning"])
            self.assertEqual(snap["cameras"][0]["name"], "Front Lobby")

            with opener.open(f"{self.base}/monitor", timeout=5) as r:
                mon_html = r.read().decode("utf-8")
            self.assertIn("UniFi Protect AI Topology", mon_html)
            self.assertIn("Paired Cameras &amp; Rooms", mon_html)
            self.assertIn("triggerReload", mon_html)
            self.assertIn("triggerReboot", mon_html)
            self.assertIn("triggerShutdown", mon_html)

            with opener.open(f"{self.base}/system", timeout=5) as r:
                sys_html = r.read().decode("utf-8")
            self.assertIn("AI Model Pipelines &amp; VRAM Residency", sys_html)
            self.assertIn("Offline AI Model Cache", sys_html)
            self.assertIn("Live Container, Kernel &amp; NVMe SMART Logs", sys_html)

    def test_03_wizard_finish_and_config_secret_redaction_roundtrip(self) -> None:
        opener, csrf = self._login_and_get_csrf()

        # Pre-seed secret API keys in .env and verify /api/config/state NEVER leaks their values
        cfg_lib.update_env_file(self.app_paths.env_path, {
            "KEYSTONE_CONTROLLER_API_KEY": "SUPER-SECRET-PROTECT-KEY-999",
            "KEYSTONE_VISION_API_KEY": "SUPER-SECRET-VISION-KEY-888",
        })

        with opener.open(f"{self.base}/api/config/state", timeout=5) as r:
            raw_state = r.read().decode("utf-8")
        self.assertNotIn("SUPER-SECRET-PROTECT-KEY-999", raw_state)
        self.assertNotIn("SUPER-SECRET-VISION-KEY-888", raw_state)
        st = json.loads(raw_state)
        self.assertTrue(st["secrets_configured"]["controller_api_key"])
        self.assertTrue(st["secrets_configured"]["vision_api_key"])
        self.assertEqual(st["settings"]["controller_api_key"], "")

        # Finish 4-Step Setup Wizard leaving API keys blank -> existing keys MUST be preserved & setup_completed=True
        code, res = self._post_json(
            opener,
            "/api/wizard/finish",
            {
                "system_hostname": "office-ai-box",
                "controller_ip": "192.168.50.1",
                "detector_variant": "dfine_x",
                "stt_profile": "openai_large_v3",
                "vision_provider": "ollama",
                "vision_model": "qwen3.5:9b",
                "wizard_tty1_pin": "2468",
            },
            csrf=csrf,
        )
        self.assertEqual(code, 200, res)
        self.assertTrue(res["ok"])
        self.assertEqual(res["job"]["status"], "done")
        self.assertTrue(cfg_lib.load_appliance_meta(self.app_paths).setup_completed)
        self.assertTrue(cfg_lib.verify_admin_pin(cfg_lib.load_appliance_meta(self.app_paths), "2468"))
        env_after = cfg_lib.read_env_map(self.app_paths.env_path)
        self.assertEqual(env_after["KEYSTONE_CONTROLLER_API_KEY"], "SUPER-SECRET-PROTECT-KEY-999")
        self.assertEqual(env_after["KEYSTONE_VISION_API_KEY"], "SUPER-SECRET-VISION-KEY-888")

        # Root '/' now lands on '/monitor' since setup_completed is True
        with opener.open(f"{self.base}/", timeout=5) as r:
            self.assertIn("UniFi Protect AI Topology", r.read().decode("utf-8"))

        # Explicitly clearing controller_api_key via /api/config/save clears only that key
        code, res = self._post_json(
            opener,
            "/api/config/save",
            {
                "controller_ip": "192.168.50.2",
                "detect_fps": 2.5,
                "clear_controller_api_key": True,
            },
            csrf=csrf,
        )
        self.assertEqual(code, 200, res)
        env_after2 = cfg_lib.read_env_map(self.app_paths.env_path)
        self.assertEqual(env_after2["KEYSTONE_CONTROLLER_IP"], "192.168.50.2")
        self.assertEqual(env_after2.get("KEYSTONE_CONTROLLER_API_KEY", ""), "")
        self.assertEqual(env_after2["KEYSTONE_VISION_API_KEY"], "SUPER-SECRET-VISION-KEY-888")

    def test_04_browser_identity_download_upload_inspect_and_restore(self) -> None:
        opener, csrf = self._login_and_get_csrf()

        # Seed fake Protect adoption identity files
        (self.ks_dir / "state/device.crt").write_text("-----BEGIN CERTIFICATE-----\nTESTCERT\n-----END CERTIFICATE-----\n")
        (self.ks_dir / "state/device.key").write_text("-----BEGIN PRIVATE KEY-----\nTESTKEY\n-----END PRIVATE KEY-----\n")
        (self.ks_dir / "state/device-state.json").write_text('{"adopted": true}\n')
        cfg_lib.update_env_file(self.app_paths.env_path, {"KEYSTONE_CONTROLLER_IP": "192.168.77.1"})

        # Download .tar.zst backup via browser endpoint
        with opener.open(f"{self.base}/api/backup/download", timeout=5) as r:
            self.assertEqual(r.status, 200)
            archive_bytes = r.read()
        self.assertGreater(len(archive_bytes), 100)

        # Modify local state to verify restore brings 192.168.77.1 + device-state.json back
        (self.ks_dir / "state/device-state.json").write_text('{"adopted": false}\n')
        cfg_lib.update_env_file(self.app_paths.env_path, {"KEYSTONE_CONTROLLER_IP": "192.168.1.1"})

        # Upload & inspect raw .tar.zst bytes (no cgi module required — works on Python 3.13/3.14)
        up_req = urllib.request.Request(
            f"{self.base}/api/backup/inspect-upload?filename=test-backup.tar.zst",
            data=archive_bytes,
            headers={
                "Content-Type": "application/octet-stream",
                "X-CSRF-Token": csrf,
            },
            method="POST",
        )
        with opener.open(up_req, timeout=5) as r:
            insp = json.loads(r.read().decode("utf-8"))
        self.assertTrue(insp["ok"])
        self.assertEqual(insp["staged"]["controller_ip"], "192.168.77.1")
        tok = insp["staged"]["restore_token"]

        # Confirm restore
        code, res = self._post_json(opener, "/api/backup/apply-restore", {"restore_token": tok, "confirm": True}, csrf=csrf)
        self.assertEqual(code, 200, res)
        self.assertEqual(res["job"]["status"], "done")
        self.assertEqual(cfg_lib.read_env_map(self.app_paths.env_path)["KEYSTONE_CONTROLLER_IP"], "192.168.77.1")
        self.assertIn('"adopted": true', (self.ks_dir / "state/device-state.json").read_text())

    def test_05_power_controls_logs_models_and_in_portal_factory_reset(self) -> None:
        opener, csrf = self._login_and_get_csrf()

        # Logs viewer
        with opener.open(f"{self.base}/api/logs?source=keystone&lines=50", timeout=5) as r:
            lg = json.loads(r.read().decode("utf-8"))
        self.assertTrue(lg["ok"])
        self.assertTrue(any("keystone ready" in ln for ln in lg["lines"]))

        # Model action job + /api/jobs/<id> polling
        code, mres = self._post_json(opener, "/api/models/action", {"action": "onnx"}, csrf=csrf)
        self.assertEqual(code, 200)
        jid = mres["job"]["job_id"]
        with opener.open(f"{self.base}/api/jobs/{jid}", timeout=5) as r:
            polled = json.loads(r.read().decode("utf-8"))
        self.assertEqual(polled["job"]["status"], "done")

        # Reboot & Shutdown require exact confirmation words
        code, _ = self._post_json(opener, "/api/control/reboot", {"confirm": "wrong"}, csrf=csrf)
        self.assertEqual(code, 400)
        with mock.patch.object(wc_lib.time, "sleep"):
            code, rboot = self._post_json(opener, "/api/control/reboot", {"confirm": "REBOOT"}, csrf=csrf)
            self.assertEqual(code, 200)
            self.assertTrue(rboot["ok"])
            code, sdown = self._post_json(opener, "/api/control/shutdown", {"confirm": "SHUTDOWN"}, csrf=csrf)
            self.assertEqual(code, 200)
            self.assertTrue(sdown["ok"])
        self.assertTrue(any("reboot" in c for c in self.cmd_calls))
        self.assertTrue(any("poweroff" in c for c in self.cmd_calls))

        # Seed deployment artifacts (certs, transcripts, PIN, setup_completed=True) and run Full Factory Default Reset
        (self.ks_dir / "state/device.key").write_text("OLD-KEY")
        self.portal.store.add_transcript_segments("CAM1", [{"start_ms": 1700000000000, "text": "Confidential interview"}])
        meta = cfg_lib.load_appliance_meta(self.app_paths)
        meta.setup_completed = True
        cfg_lib.set_admin_pin(meta, "9999")
        cfg_lib.save_appliance_meta(self.app_paths, meta)

        code, fres = self._post_json(
            opener,
            "/api/control/factory-reset",
            {"confirm": "RESET", "keep_network": True},
            csrf=csrf,
        )
        self.assertEqual(code, 200, fres)
        self.assertEqual(fres["job"]["status"], "done")
        self.assertEqual(fres["job"]["extra"]["redirect"], "/setup-pin")

        # Verify deployment state wiped, AI models preserved, and portal still alive & ready for /setup-pin!
        self.assertFalse((self.ks_dir / "state/device.key").exists())
        self.assertTrue((self.ks_dir / "state/models/yolox/dfine_x.onnx").is_file())
        meta_after = cfg_lib.load_appliance_meta(self.app_paths)
        self.assertFalse(meta_after.setup_completed)
        self.assertFalse(meta_after.pin_enabled)

        with urllib.request.urlopen(f"{self.base}/api/health", timeout=5) as r:
            h = json.loads(r.read().decode("utf-8"))
        self.assertTrue(h["ok"])
        self.assertFalse(h["pinConfigured"])
        self.assertFalse(h["setupCompleted"])

    def test_06_viewer_vs_admin_role_separation_and_spotlight_search(self) -> None:
        admin_opener, admin_csrf = self._login_and_get_csrf("4321")

        # Enable Staff / Viewer passcode
        code, vres = self._post_json(
            admin_opener,
            "/api/security/viewer-pin",
            {"action": "set", "pin": "8888"},
            csrf=admin_csrf,
        )
        self.assertEqual(code, 200, vres)
        self.assertTrue(vres["viewer_pin_enabled"])

        # Seed a room + speech segment for Spotlight Search
        self.portal.store.upsert_room("CAM01", room_name="Mediation Suite A", enabled=True)
        self.portal.store.add_transcript_segments(
            "CAM01",
            [{"start_ms": 1700000010000, "end_ms": 1700000020000, "language": "en", "text": "Reviewing escrow milestone and delivery schedule."}],
        )

        # Sign in as Staff Viewer
        v_opener, v_csrf = self._login_and_get_csrf("8888")
        with v_opener.open(f"{self.base}/monitor", timeout=5) as r:
            v_mon = r.read().decode("utf-8")
        self.assertIn('name="portal-role" content="viewer"', v_mon)

        # Viewer can search multi-token queries and tag participants / notes inline
        with v_opener.open(f"{self.base}/api/search?q=escrow+schedule", timeout=5) as r:
            s_res = json.loads(r.read().decode("utf-8"))
        self.assertTrue(s_res["ok"])
        self.assertGreaterEqual(s_res["count"], 1)
        self.assertEqual(s_res["results"][0]["room_name"], "Mediation Suite A")

        # Verify 60 speech hits AND 60 newer action events never starve Consent / Note matches in kind=all or kind=people
        self.portal.store.add_timeline_event(
            camera_id="CAM01",
            start_ms=1700000005000,
            kind="note",
            summary_text="Note: All parties confirmed recording consent.",
        )
        added_sp = self.portal.store.add_transcript_segments(
            "CAM01",
            [
                {"start_ms": 1700000100000 + i * 5000, "end_ms": 1700000102000 + i * 5000, "language": "en", "text": f"Consent discussion segment {i}"}
                for i in range(60)
            ],
        )
        self.assertEqual(added_sp, 60)
        for i in range(60):
            self.portal.store.add_timeline_event(
                camera_id="CAM01",
                start_ms=1700000500000 + i * 5000,
                kind="action_caption",
                summary_text=f"Room consent posture check {i}",
            )
        with v_opener.open(f"{self.base}/api/search?q=consent&kind=all&limit=50", timeout=5) as r:
            all_res = json.loads(r.read().decode("utf-8"))
        self.assertEqual(all_res["count"], 50)
        self.assertTrue(any(it["kind"] == "note" for it in all_res["results"]))
        with v_opener.open(f"{self.base}/api/search?q=consent&kind=people&limit=50", timeout=5) as r:
            ppl_res = json.loads(r.read().decode("utf-8"))
        self.assertEqual(ppl_res["kind"], "people")
        self.assertEqual(ppl_res["count"], 50)
        self.assertTrue(any(it["kind"] == "note" for it in ppl_res["results"]))
        self.assertTrue(all(it["kind"] in ("note", "action", "party") for it in ppl_res["results"]))

        code, t_res = self._post_json(
            v_opener,
            "/api/timeline/tag-party",
            {"camera": "CAM01", "date": "2026-12-28", "display_name": "Ms. Lee", "role_note": "Mediator"},
            csrf=v_csrf,
        )
        self.assertEqual(code, 200, t_res)
        code, n_res = self._post_json(
            v_opener,
            "/api/timeline/add-note",
            {"camera": "CAM01", "date": "2026-12-28", "clock_time": "10:00", "note_text": "Consent confirmed"},
            csrf=v_csrf,
        )
        self.assertEqual(code, 200, n_res)

        # Viewer is strictly blocked (403) from Admin API GETs & POSTs
        for admin_get in ("/api/config/state", "/api/backup/download", "/api/logs"):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                v_opener.open(f"{self.base}{admin_get}", timeout=5)
            self.assertEqual(ctx.exception.code, 403, admin_get)
            ctx.exception.close()

        for admin_post in (
            "/api/config/save",
            "/api/settings/workspace",
            "/api/settings/room",
            "/api/control/reload",
            "/api/control/reboot",
            "/api/control/factory-reset",
            "/api/reports/delete",
            "/api/reports/pin",
        ):
            code, b_res = self._post_json(v_opener, admin_post, {"confirm": "RESET"}, csrf=v_csrf)
            self.assertEqual(code, 403, admin_post)
            self.assertFalse(b_res["ok"])

        # Viewer attempting POST /live/delete-alias is redirected away without deleting the alias
        aliases_before = self.portal.store.list_party_aliases()
        self.assertEqual(len(aliases_before), 1)
        del_form = urllib.parse.urlencode({"csrf_token": v_csrf, "alias_id": str(aliases_before[0]["id"])}).encode("utf-8")
        v_opener.open(urllib.request.Request(f"{self.base}/live/delete-alias", data=del_form, method="POST"), timeout=5).read()
        self.assertEqual(len(self.portal.store.list_party_aliases()), 1)

    def test_07_inspector_rename_preserves_scope_batch_workspace_and_legal_hold(self) -> None:
        opener, csrf = self._login_and_get_csrf("4321")

        # Exclude driveway camera from Daily Digest, then rename via Inspector (omitting enabled) -> must stay enabled=False!
        self.portal.store.upsert_room("DRV01", room_name="Driveway Raw", enabled=False)
        code, r_res = self._post_json(
            opener,
            "/api/settings/room",
            {"camera_id": "DRV01", "room_name": "Main Driveway LPR"},
            csrf=csrf,
        )
        self.assertEqual(code, 200, r_res)
        drv_after = self.portal.store.get_room("DRV01")
        self.assertEqual(drv_after["room_name"], "Main Driveway LPR")
        self.assertEqual(int(drv_after["enabled"]), 0)

        # Batch workspace & rooms save (0ms no-reload endpoint)
        code, w_res = self._post_json(
            opener,
            "/api/settings/workspace",
            {
                "org_name": "Lin & Partners LLP",
                "retention_days": "0",
                "rooms": [
                    {"camera_id": "DRV01", "room_name": "North Driveway LPR", "enabled": False},
                    {"camera_id": "MED01", "room_name": "Mediation Suite 1", "enabled": True},
                ],
            },
            csrf=csrf,
        )
        self.assertEqual(code, 200, w_res)
        self.assertEqual(self.portal.store.get_setting("org_name"), "Lin & Partners LLP")
        self.assertEqual(self.portal.store.get_room("MED01")["room_name"], "Mediation Suite 1")
        self.assertEqual(int(self.portal.store.get_room("DRV01")["enabled"]), 0)

        # Generate two historical adhoc reports (120 days ago), place Legal Hold on rep_hold, and run 30-day retention pruning
        old_start = iv_lib.now_ms() - (120 * 86_400_000)
        old_end = old_start + 3_600_000
        self.portal.store.add_transcript_segments(
            "MED01",
            [{"start_ms": old_start + 5000, "end_ms": old_start + 12000, "language": "en", "text": "Signed settlement terms."}],
        )
        iv_lib.run_periodic_rollups(self.portal.store, lookback_hours=24 * 125, up_to_ms=old_end + 3_600_000, llm_fn=lambda *a, **k: None)
        rep_hold = iv_lib.generate_adhoc_report(
            self.portal.store, camera_id="MED01", start_ms=old_start, end_ms=old_end, title="Held Settlement", llm_fn=lambda *a, **k: None
        )
        rep_temp = iv_lib.generate_adhoc_report(
            self.portal.store, camera_id="MED01", start_ms=old_start, end_ms=old_end + 60_000, title="Expired Draft", llm_fn=lambda *a, **k: None
        )

        # Verify .ZIP contains SHA256SUMS.txt & Interview-Record.json
        import zipfile
        zip_path = self.portal.store.paths.interview_dir / rep_hold["zip_rel_path"]
        with zipfile.ZipFile(zip_path) as zf:
            self.assertIn("SHA256SUMS.txt", zf.namelist())
            self.assertIn("Interview-Record.json", zf.namelist())

        # Pin rep_hold under Legal Hold -> deletion must fail with 400 and 30-day retention prune must preserve rep_hold while pruning rep_temp
        code, p_res = self._post_json(opener, "/api/reports/pin", {"report_id": rep_hold["report_id"], "pinned": True}, csrf=csrf)
        self.assertEqual(code, 200, p_res)
        code, d_res = self._post_json(opener, "/api/reports/delete", {"report_id": rep_hold["report_id"]}, csrf=csrf)
        self.assertEqual(code, 400, d_res)

        pruned = self.portal.store.prune_expired_records(retention_days=30)
        self.assertEqual(pruned["reports"], 1)
        self.assertIsNotNone(self.portal.store.get_report(rep_hold["report_id"]))
        self.assertIsNone(self.portal.store.get_report(rep_temp["report_id"]))


if __name__ == "__main__":
    unittest.main()
