#!/usr/bin/env python3
"""Unit & Integration Tests for MediaMTX Video Stream Hub (`mediamtx_hub_lib`, `sitecustomize`, `:8090` Web UI)."""

from __future__ import annotations

import http.cookiejar
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import types
from typing import Any
import unittest
from urllib.error import HTTPError
from urllib.parse import unquote, urlencode, urlsplit
import urllib.request

TESTS_DIR = Path(__file__).resolve().parent
INSTALLER_ROOT = TESTS_DIR.parent
FILES_ROOT = INSTALLER_ROOT / "files"
LIB_DIR = FILES_ROOT / "lib"
BIN_DIR = FILES_ROOT / "bin"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import interview_report_lib as iv_lib  # noqa: E402
import keystone_config_lib as cfg_lib  # noqa: E402
import mediamtx_hub_lib as mtx_lib  # noqa: E402


def _load_portal_module() -> Any:
    spec = importlib.util.spec_from_file_location("keystone_interview_portal_mtx_test", BIN_DIR / "keystone-interview-portal.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MockMediaMtxServer:
    """In-memory MediaMTX v3 Control API + dummy RTSP TCP socket for end-to-end tests."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.config_paths: dict[str, dict[str, Any]] = {"all_others": {"name": "all_others", "source": "publisher"}}
        self.calls: list[tuple[str, str]] = []

        self.rtsp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.rtsp_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.rtsp_sock.bind(("127.0.0.1", 0))
        self.rtsp_sock.listen(8)
        self.rtsp_port = int(self.rtsp_sock.getsockname()[1])

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _reply(self, code: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                path = urlsplit(self.path).path
                with parent.lock:
                    parent.calls.append(("GET", path))
                    if path == "/v3/config/paths/list":
                        self._reply(200, {"itemCount": len(parent.config_paths), "pageCount": 1, "items": list(parent.config_paths.values())})
                        return
                    if path == "/v3/paths/list":
                        rt_items = []
                        for name, spec in parent.config_paths.items():
                            if name == "all_others":
                                continue
                            rt_items.append({
                                "name": name,
                                "online": True,
                                "ready": True,
                                "tracks": ["H264", "MPEG4-GENERIC"],
                                "readerCount": 2,
                                "inboundBytes": 1048576,
                                "outboundBytes": 2097152,
                                "forwardDestCount": len(spec.get("forward") or []),
                            })
                        self._reply(200, {"itemCount": len(rt_items), "pageCount": 1, "items": rt_items})
                        return
                self._reply(404, {"error": "not found"})

            def do_POST(self) -> None:
                path = urlsplit(self.path).path
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                with parent.lock:
                    parent.calls.append(("POST", path))
                    if path.startswith("/v3/config/paths/add/"):
                        name = unquote(path[len("/v3/config/paths/add/"):])
                        parent.config_paths[name] = {"name": name, **payload}
                        self._reply(200, {})
                        return
                self._reply(404, {"error": "not found"})

            def do_PATCH(self) -> None:
                path = urlsplit(self.path).path
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                with parent.lock:
                    parent.calls.append(("PATCH", path))
                    if path.startswith("/v3/config/paths/patch/"):
                        name = unquote(path[len("/v3/config/paths/patch/"):])
                        if name not in parent.config_paths:
                            self._reply(404, {"error": "missing"})
                            return
                        parent.config_paths[name].update(payload)
                        self._reply(200, {})
                        return
                self._reply(404, {"error": "not found"})

            def do_DELETE(self) -> None:
                path = urlsplit(self.path).path
                with parent.lock:
                    parent.calls.append(("DELETE", path))
                    if path.startswith("/v3/config/paths/delete/"):
                        name = unquote(path[len("/v3/config/paths/delete/"):])
                        parent.config_paths.pop(name, None)
                        self._reply(200, {})
                        return
                self._reply(404, {"error": "not found"})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.api_port = int(self.httpd.server_address[1])
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.rtsp_sock.close()


class MediaMtxHubLibraryTests(unittest.TestCase):
    def test_slug_sanitization_and_validation(self) -> None:
        self.assertEqual(mtx_lib.slugify_stream_name("[P2] Mediation Suite A!", "AA:BB:CC"), "mediation-suite-a")
        self.assertEqual(mtx_lib.slugify_stream_name("all_others", "AABBCCDDEE01"), "cam-aabbccddee01")
        self.assertEqual(mtx_lib.validate_custom_slug("front-lobby_01"), "front-lobby_01")
        for bad in ("all", "all_others", "_ks_internal", "../escape", "bad/slash"):
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                mtx_lib.validate_custom_slug(bad)

    def test_forward_url_validation_self_loop_and_secret_preservation(self) -> None:
        self.assertEqual(
            mtx_lib.validate_forward_url("rtsp://192.168.1.50:8554/live/{stream}", allow_template=True),
            "rtsp://192.168.1.50:8554/live/{stream}",
        )
        self.assertEqual(mtx_lib.validate_forward_url("srt://192.168.1.50:9000?streamid=publish:cam1"), "srt://192.168.1.50:9000?streamid=publish:cam1")
        self.assertEqual(mtx_lib.validate_forward_url("off"), "off")

        for bad in (
            "file:///etc/passwd",
            "http://192.168.1.50:8080/not-a-push-proto",
            "rtsp://192.168.1.50:8554/bad;rm -rf",
            "rtsp://192.168.1.50:8554/{unknown_var}",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                mtx_lib.validate_forward_url(bad, allow_template=True)

        # Block feedback loop back onto appliance's own MediaMTX port
        with self.assertRaises(ValueError):
            mtx_lib.validate_forward_url(
                "rtsp://192.168.1.50:8554/loop",
                local_ports={8554, 1935},
                local_hosts={"192.168.1.50"},
            )

        # Secret redaction & round-trip preservation when re-saving masked URL
        secret_url = "rtmp://broadcaster:SuperSecret99@192.168.1.50:1935/live/{stream}"
        masked = mtx_lib.redact_url_secrets(secret_url)
        self.assertNotIn("SuperSecret99", masked)
        self.assertIn("***@", masked)

        cfg1 = mtx_lib.normalize_mediamtx_config({"global_push_template": secret_url})
        self.assertEqual(cfg1["global_push_template"], secret_url)
        cfg2 = mtx_lib.normalize_mediamtx_config({"global_push_template": masked}, existing=cfg1)
        self.assertEqual(cfg2["global_push_template"], secret_url, "Re-submitting masked URL must preserve saved secret")

    def test_mediamtx_yml_loopback_api_and_internal_path_isolation(self) -> None:
        yml = mtx_lib.render_mediamtx_yml({
            "auth_user": "viewer1",
            "auth_password": "secret-password",
            "hls_port": 8892,
        })
        self.assertIn('apiAddress: "127.0.0.1:9997"', yml)
        self.assertIn("moq: false", yml)
        self.assertIn('hlsAddress: ":8892"', yml)
        self.assertIn('ips: ["127.0.0.1", "::1"]', yml)
        self.assertIn('user: "viewer1"', yml)
        self.assertIn('path: "~^[a-z0-9][a-z0-9_-]*$"', yml)

        # Duplicate custom slug across two cameras must fail validation cleanly
        with self.assertRaises(ValueError):
            mtx_lib.normalize_mediamtx_config({
                "cameras": [
                    {"camera_id": "CAM1", "slug": "same-slug"},
                    {"camera_id": "CAM2", "slug": "same-slug"},
                ]
            })

    def test_control_api_v3_reconcile_and_status_redaction(self) -> None:
        mock = _MockMediaMtxServer()
        self.addCleanup(mock.close)

        with TemporaryDirectory() as td:
            kdir = Path(td)
            cfg, restarted = mtx_lib.save_mediamtx_config(
                kdir,
                {
                    "api_port": mock.api_port,
                    "rtsp_port": mock.rtsp_port,
                    "global_push_template": "rtsp://pub:TopSecret@192.168.1.50:9554/out/{stream}",
                    "cameras": {
                        "CAM01": {"republish_enabled": True, "slug": "lobby-east", "push_url": ""},
                        "CAM02": {"republish_enabled": False, "slug": "vault-cam", "push_url": ""},
                    },
                },
            )
            self.assertTrue(restarted)

            client = mtx_lib.MediaMtxClient(api_port=mock.api_port, rtsp_port=mock.rtsp_port)
            self.assertTrue(client.tcp_ready())

            cams = [
                {"device_id": "CAM01", "name": "Lobby East", "online": True, "stream": "192.168.1.1:7447"},
                {"device_id": "CAM02", "name": "Vault Cam", "online": True, "stream": "192.168.1.1:7447"},
            ]
            plan = mtx_lib.resolve_camera_plan(cfg, cams)
            self.assertEqual(plan["CAM01"]["path_name"], "lobby-east")
            self.assertEqual(plan["CAM02"]["path_name"], "_ks_cam02")
            self.assertEqual(plan["CAM02"]["forward_dest"], "", "Disabled republish must not inherit global push template")

            for cid, pinfo in plan.items():
                spec = client.build_path_spec(
                    source_url=f"rtsps://192.168.1.1:7441/privateProtectToken_{cid}",
                    source_fingerprint="a" * 64,
                    forward_dest=pinfo["forward_dest"],
                )
                self.assertTrue(client.upsert_path(pinfo["path_name"], spec))

            # Second identical upsert must be a no-op (zero PATCH calls), even when MediaMTX masks both username & password as <redacted>
            mock.config_paths["onvif-gate"] = {
                "name": "onvif-gate",
                "source": "rtsp://<redacted>:<redacted>@192.168.1.50:554/stream1",
                "rtspTransport": "tcp",
                "sourceFingerprint": "",
                "sourceOnDemand": False,
                "forward": [{"dest": "rtsp://<redacted>:<redacted>@192.168.1.50:9554/out/onvif-gate"}],
            }
            calls_before = len(mock.calls)
            existing_map = client.list_config_paths()
            assert existing_map is not None
            self.assertTrue(
                client.upsert_path(
                    "onvif-gate",
                    client.build_path_spec(
                        source_url="rtsp://admin:RealOnvifPass@192.168.1.50:554/stream1",
                        forward_dest="rtsp://pub:TopSecret@192.168.1.50:9554/out/onvif-gate",
                    ),
                    existing_map=existing_map,
                )
            )
            self.assertTrue(
                client.upsert_path(
                    "lobby-east",
                    client.build_path_spec(
                        source_url="rtsps://192.168.1.1:7441/privateProtectToken_CAM01",
                        source_fingerprint="a" * 64,
                        forward_dest=plan["CAM01"]["forward_dest"],
                    ),
                    existing_map=existing_map,
                )
            )
            self.assertEqual([c[0] for c in mock.calls[calls_before:]], ["GET"])

            # Status summary must redact upstream Protect token & push password and subtract loopback reader
            summary = mtx_lib.build_mediamtx_status_summary(
                kdir,
                cameras=cams,
                advertise_ip="192.168.1.50",
                include_admin_fields=True,
            )
            dumped = json.dumps(summary)
            self.assertNotIn("privateProtectToken", dumped)
            self.assertNotIn("TopSecret", dumped)
            self.assertTrue(summary["healthy"])
            c1 = next(c for c in summary["cameras"] if c["camera_id"] == "CAM01")
            c2 = next(c for c in summary["cameras"] if c["camera_id"] == "CAM02")
            self.assertEqual(c1["external_readers"], 1)  # 2 total - 1 loopback GPU reader
            self.assertEqual(c1["urls"]["rtsp"], f"rtsp://192.168.1.50:{mock.rtsp_port}/lobby-east")
            self.assertEqual(c2["urls"], {}, "Internal-only camera must expose zero LAN playback URLs")

            # Hot reconcile rename: lobby-east -> main-entrance without restarting Keystone
            prev_cfg = mtx_lib.load_mediamtx_config(kdir)
            _, needs_restart2 = mtx_lib.save_mediamtx_config(
                kdir,
                {"cameras": {"CAM01": {"republish_enabled": True, "slug": "main-entrance", "push_url": ""}}},
            )
            self.assertFalse(needs_restart2, "Slug/push change must require zero container restart")
            rec = mtx_lib.hot_reconcile_mediamtx_from_existing(kdir, cameras=cams, prev_cfg=prev_cfg)
            self.assertGreaterEqual(rec["updated"], 1)
            self.assertEqual(rec["deleted"], 1)
            self.assertIn("main-entrance", mock.config_paths)
            self.assertNotIn("lobby-east", mock.config_paths)


class SitecustomizeMediaMtxHookTests(unittest.TestCase):
    def test_create_camera_relay_routes_via_mediamtx_and_falls_back_when_offline(self) -> None:
        mock = _MockMediaMtxServer()
        self.addCleanup(mock.close)

        with TemporaryDirectory() as td:
            state_dir = Path(td) / "state"
            state_dir.mkdir(parents=True)
            mtx_lib.save_mediamtx_config(
                Path(td),
                {
                    "enabled": True,
                    "ingest_via_mediamtx": True,
                    "api_port": mock.api_port,
                    "rtsp_port": mock.rtsp_port,
                },
            )

            # Build lightweight fake keystone.aiport and keystone.app modules to test _register_mediamtx_stream_hub
            fake_ks = types.ModuleType("keystone")
            fake_aiport = types.ModuleType("keystone.aiport")
            fake_app = types.ModuleType("keystone.app")

            class FakeRelay:
                def __init__(self, rtsp_url: str) -> None:
                    self.rtsp_url = rtsp_url
                    self._proc = None
                    self._stopped = False

            class FakeCam:
                def __init__(self, device_id: str, stream_url: str) -> None:
                    self.device_id = device_id
                    self.stream_url = stream_url
                    self.relay: FakeRelay | None = None

            class FakeAiPortService:
                def __init__(self, sdir: Path) -> None:
                    self.config = types.SimpleNamespace(state_dir=sdir)
                    self.expected_fingerprint = "b" * 64
                    self._cameras: dict[str, FakeCam] = {}

                def _camera_name(self, cid: str) -> str:
                    return "Conference Room 1"

                def _create_camera_relay(self, cam: FakeCam) -> FakeRelay:
                    return FakeRelay(rtsp_url=cam.stream_url)

            class FakeRuntime:
                def __init__(self, sdir: Path, port: FakeAiPortService) -> None:
                    self.config = types.SimpleNamespace(state_dir=sdir)
                    self.aiport = port
                    self._extra_aiports: list[Any] = []

                async def start(self) -> None:
                    return

                async def stop(self) -> None:
                    return

                def get_status(self) -> dict[str, Any]:
                    return {"ok": True}

            fake_aiport.AiPortService = FakeAiPortService  # type: ignore[attr-defined]
            fake_app.KeystoneRuntime = FakeRuntime  # type: ignore[attr-defined]
            fake_ks.aiport = fake_aiport  # type: ignore[attr-defined]
            fake_ks.app = fake_app  # type: ignore[attr-defined]

            saved_mods = {k: sys.modules.get(k) for k in ("keystone", "keystone.aiport", "keystone.app")}
            sys.modules["keystone"] = fake_ks
            sys.modules["keystone.aiport"] = fake_aiport
            sys.modules["keystone.app"] = fake_app
            try:
                spec = importlib.util.spec_from_file_location(
                    "sitecustomize_mtx_unit",
                    FILES_ROOT / "gpu_all" / "sitecustomize.py",
                )
                assert spec and spec.loader
                sc_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(sc_mod)

                port = FakeAiPortService(state_dir)
                orig_protect_url = "rtsps://192.168.1.1:7441/superSecretProtectRestreamToken"
                cam = FakeCam("AABBCCDDEE01", orig_protect_url)
                port._cameras[cam.device_id] = cam
                rt = FakeRuntime(state_dir, port)

                relay = port._create_camera_relay(cam)
                self.assertEqual(
                    relay.rtsp_url,
                    f"rtsp://127.0.0.1:{mock.rtsp_port}/conference-room-1",
                    "FlvStreamRelay must pull from local MediaMTX hub",
                )
                self.assertEqual(
                    cam.stream_url,
                    orig_protect_url,
                    "cam.stream_url MUST remain untouched for Protect RPC & ONVIF",
                )
                self.assertIn("conference-room-1", mock.config_paths)
                self.assertEqual(mock.config_paths["conference-room-1"]["source"], orig_protect_url)
                self.assertEqual(mock.config_paths["conference-room-1"]["sourceFingerprint"], "b" * 64)

                status = rt.get_status()
                self.assertEqual(status["mediamtx"]["routedCount"], 1)
                self.assertNotIn("superSecretProtectRestreamToken", json.dumps(status))

                # Disable MediaMTX -> next relay creation falls back directly to cam.stream_url
                mtx_lib.save_mediamtx_config(Path(td), {"enabled": False})
                relay_fallback = port._create_camera_relay(cam)
                self.assertEqual(relay_fallback.rtsp_url, orig_protect_url)
            finally:
                for k, old in saved_mods.items():
                    if old is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = old


class PortalMediaMtxApiTests(unittest.TestCase):
    def test_portal_mediamtx_rbac_csrf_and_save(self) -> None:
        portal_mod = _load_portal_module()
        mock_mtx = _MockMediaMtxServer()
        self.addCleanup(mock_mtx.close)

        with TemporaryDirectory() as td:
            root = Path(td)
            kdir = root / "keystone"
            (kdir / "state" / "interview").mkdir(parents=True)
            (kdir / "docker-compose.mediamtx.yml").write_text("services:\n  mediamtx:\n    image: bluenviron/mediamtx:1-ffmpeg\n", encoding="utf-8")
            (kdir / "config.default.yaml").write_text((FILES_ROOT / "compose/config.default.yaml").read_text(encoding="utf-8"), encoding="utf-8")
            (kdir / "config.yaml").write_text((FILES_ROOT / "compose/config.default.yaml").read_text(encoding="utf-8"), encoding="utf-8")
            (kdir / ".env").write_text("KEYSTONE_CONTROLLER_IP=192.168.1.1\nKEYSTONE_DEVICE_ADVERTISE_IP=192.168.1.50\nKEYSTONE_PG_ADMIN_PASSWORD=testpw\n", encoding="utf-8")

            mtx_lib.save_mediamtx_config(
                kdir,
                {"api_port": mock_mtx.api_port, "rtsp_port": mock_mtx.rtsp_port},
            )

            etc = root / "etc"
            etc.mkdir(parents=True)
            app_paths = cfg_lib.AppliancePaths(keystone_dir=kdir, appliance_state_path=etc / "appliance.json", root_prefix=root)
            meta = cfg_lib.load_appliance_meta(app_paths)
            meta.setup_completed = True
            cfg_lib.save_appliance_meta(app_paths, meta)

            iv_paths = iv_lib.InterviewPaths(
                keystone_dir=kdir,
                state_dir=kdir / "state",
                interview_dir=kdir / "state" / "interview",
                db_path=kdir / "state" / "interview" / "interview_room.sqlite3",
                reports_dir=kdir / "state" / "interview" / "reports",
                appliance_state_path=etc / "appliance.json",
            )
            store = iv_lib.InterviewStore(iv_paths)
            store.set_portal_secret("admin-pass-123")
            store.set_viewer_secret("viewer-pass-456")
            store.upsert_room("AABBCCDDEE01", room_name="Mediation Suite A", enabled=True)

            ran_cmds: list[list[str]] = []

            def fake_cmd(argv: list[str], timeout: int) -> subprocess.CompletedProcess[str]:
                ran_cmds.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, '{"ok": true}\n', "")

            httpd, portal = portal_mod.build_server(
                store,
                bind_host="127.0.0.1",
                port=0,
                start_scheduler=False,
                app_paths=app_paths,
                cmd_runner=fake_cmd,
                synchronous_jobs=True,
            )
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close(), portal.stop_scheduler()))
            base_url = f"http://127.0.0.1:{httpd.server_address[1]}"

            def make_client(pin: str) -> tuple[urllib.request.OpenerDirector, str]:
                cj = http.cookiejar.CookieJar()
                op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
                req = urllib.request.Request(
                    f"{base_url}/login",
                    data=urlencode({"pin": pin}).encode("utf-8"),
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                    method="POST",
                )
                with op.open(req, timeout=5) as resp:
                    html_txt = resp.read().decode("utf-8")
                import re as _re
                m = _re.search(r'name="csrf-token"\s+content="([^"]+)"', html_txt)
                assert m, "Expected csrf-token meta tag"
                return op, m.group(1)

            # 1. Viewer can read redacted summary (no admin `settings` block) but gets 403 on POST /api/mediamtx/save
            v_op, v_csrf = make_client("viewer-pass-456")
            with v_op.open(f"{base_url}/api/mediamtx/state", timeout=5) as resp:
                v_state = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(v_state["ok"])
            self.assertNotIn("settings", v_state["mediamtx"])

            v_save_req = urllib.request.Request(
                f"{base_url}/api/mediamtx/save",
                data=json.dumps({"enabled": False}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-CSRF-Token": v_csrf},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx_v:
                v_op.open(v_save_req, timeout=5)
            self.assertEqual(ctx_v.exception.code, 403)
            ctx_v.exception.close()

            # 2. Admin without CSRF gets 403; Admin with CSRF saves cleanly & redacts secrets
            a_op, a_csrf = make_client("admin-pass-123")
            bad_csrf_req = urllib.request.Request(
                f"{base_url}/api/mediamtx/save",
                data=json.dumps({"enabled": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx_c:
                a_op.open(bad_csrf_req, timeout=5)
            self.assertEqual(ctx_c.exception.code, 403)
            ctx_c.exception.close()

            save_payload = {
                "enabled": True,
                "ingest_via_mediamtx": True,
                "lan_read_enabled": True,
                "auth_user": "lanviewer",
                "auth_password": "HiddenViewerPassword!",
                "api_port": mock_mtx.api_port,
                "rtsp_port": mock_mtx.rtsp_port,
                "global_push_template": "rtsp://pushuser:PushSecret88@192.168.1.50:9554/relay/{stream}",
                "cameras": [
                    {
                        "camera_id": "AABBCCDDEE01",
                        "republish_enabled": True,
                        "slug": "mediation-suite-a",
                        "push_url": "",
                    }
                ],
            }
            good_req = urllib.request.Request(
                f"{base_url}/api/mediamtx/save",
                data=json.dumps(save_payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-CSRF-Token": a_csrf},
                method="POST",
            )
            with a_op.open(good_req, timeout=5) as resp:
                saved_resp = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(saved_resp["ok"])
            dumped_resp = json.dumps(saved_resp)
            self.assertNotIn("HiddenViewerPassword!", dumped_resp)
            self.assertNotIn("PushSecret88", dumped_resp)
            self.assertTrue(saved_resp["mediamtx"]["settings"]["auth_password_configured"])

            # Verify /config?tab=mediamtx renders the Video Relay pane cleanly
            with a_op.open(f"{base_url}/config?tab=mediamtx", timeout=5) as resp:
                cfg_html = resp.read().decode("utf-8")
            self.assertIn('data-pane="mediamtx"', cfg_html)
            self.assertIn("Video Relay (MediaMTX)", cfg_html)
            self.assertNotIn("HiddenViewerPassword!", cfg_html)
            self.assertNotIn("PushSecret88", cfg_html)


if __name__ == "__main__":
    unittest.main()
