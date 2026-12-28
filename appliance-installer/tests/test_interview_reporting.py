#!/usr/bin/env python3
"""Unit & integration tests for Consented Interview Room Recording, 15m/1h Daily Reports & Participant Copies."""

from __future__ import annotations

import hashlib
from http.cookiejar import CookieJar
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
import zipfile

TESTS_DIR = Path(__file__).resolve().parent
INSTALLER_ROOT = TESTS_DIR.parent
FILES_ROOT = INSTALLER_ROOT / "files"
LIB_DIR = FILES_ROOT / "lib"
BIN_DIR = FILES_ROOT / "bin"

for _p in (str(LIB_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import interview_report_lib as iv_lib  # noqa: E402
from test_appliance_installer import load_module_from_path  # noqa: E402

portal_mod = load_module_from_path("keystone_interview_portal_test", BIN_DIR / "keystone-interview-portal.py")
ctl_mod = load_module_from_path("keystone_interview_ctl_test", BIN_DIR / "keystone-interview-ctl.py")


class InterviewStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.paths = iv_lib.resolve_interview_paths(keystone_dir=self.root / "keystone")
        self.store = iv_lib.InterviewStore(self.paths)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_room_opt_in_and_untruncated_transcript_dedup(self) -> None:
        room = self.store.upsert_room(
            "aa:bb:cc:11:22:33",
            room_name="Interview Room A",
            enabled=True,
            summary_lang="bilingual",
            retention_days=21,
        )
        self.assertEqual(room["camera_id"], "AABBCC112233")
        self.assertEqual(room["enabled"], 1)
        self.assertEqual(room["retention_days"], 21)

        # Prove >500-char speech transcripts are stored completely untruncated (fixing worker.py [:500])
        long_speech = "We agree to all terms discussed in clause seven regarding project delivery milestones. " * 14
        self.assertGreater(len(long_speech), 1000)

        added = self.store.add_transcript_segments(
            "AABBCC112233",
            [
                {"start_ms": 1_700_000_000_000, "end_ms": 1_700_000_025_000, "text": long_speech, "language": "en"},
                {"start_ms": 1_700_000_026_000, "end_ms": 1_700_000_030_000, "text": "[BLANK_AUDIO]"},
                {"start_ms": 1_700_000_031_000, "end_ms": 1_700_000_033_000, "text": "..."},
                {"start_ms": 1_700_000_035_000, "end_ms": 1_700_000_042_000, "text": "多謝晒，我哋確認收到合約副本。", "language": "yue"},
            ],
            source="continuous",
        )
        self.assertEqual(added, 2)

        # Overlapping Protect STT callback within +-4.5s with identical text must deduplicate cleanly
        dup_added = self.store.add_transcript_segments(
            "AABBCC112233",
            [
                {"start_ms": 1_700_000_001_200, "end_ms": 1_700_000_024_500, "text": long_speech},
            ],
            source="protect_stt",
            event_id="evt-1",
        )
        self.assertEqual(dup_added, 0)

        _, trans, _, _ = self.store.query_window("AABBCC112233", 1_700_000_000_000, 1_700_000_050_000)
        self.assertEqual(len(trans), 2)
        self.assertEqual(len(trans[0]["text"]), len(long_speech.strip()))
        self.assertIn("多謝晒", trans[1]["text"])

    def test_appliance_hex_pin_fallback_and_portal_override(self) -> None:
        app_json = self.root / "appliance.json"
        salt = secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac("sha256", b"2580", salt, 200_000)
        app_json.write_text(
            json.dumps({
                "pin_enabled": True,
                "pin_salt_hex": salt.hex(),
                "pin_hash_hex": digest.hex(),
                "pin_iterations": 200_000,
            }),
            encoding="utf-8",
        )
        paths2 = iv_lib.InterviewPaths(
            keystone_dir=self.paths.keystone_dir,
            state_dir=self.paths.state_dir,
            interview_dir=self.paths.interview_dir,
            db_path=self.paths.db_path,
            recordings_dir=self.paths.recordings_dir,
            reports_dir=self.paths.reports_dir,
            appliance_state_path=app_json,
        )
        store2 = iv_lib.InterviewStore(paths2)
        self.assertTrue(store2.has_portal_secret())
        self.assertTrue(store2.verify_portal_secret("2580"))
        self.assertFalse(store2.verify_portal_secret("9999"))

        store2.set_portal_secret("RoomAdmin#2026")
        self.assertTrue(store2.verify_portal_secret("RoomAdmin#2026"))


class ReportSynthesisAndMp4ExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.paths = iv_lib.resolve_interview_paths(keystone_dir=self.root / "keystone")
        self.store = iv_lib.InterviewStore(self.paths)
        self.store.upsert_room("CAM01", room_name="Interview Room 1", enabled=True, summary_lang="bilingual", retention_days=7)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_daily_15m_and_60m_reports_with_llm_and_offline_fallback(self) -> None:
        day = "2026-12-27"
        t_1402 = iv_lib.parse_user_datetime(f"{day} 14:02:10")
        t_1408 = iv_lib.parse_user_datetime(f"{day} 14:08:30")
        t_1420 = iv_lib.parse_user_datetime(f"{day} 14:20:05")

        self.store.add_party_alias(
            camera_id="CAM01",
            display_name="Mr. Chan",
            role_note="Client",
            start_ms=iv_lib.parse_user_datetime(f"{day} 14:00:00"),
            end_ms=iv_lib.parse_user_datetime(f"{day} 15:00:00"),
        )
        self.store.add_timeline_event(
            camera_id="CAM01",
            camera_name="Interview Room 1",
            start_ms=t_1402,
            kind="enter",
            tags=["person"],
            summary_text="Entered room: person",
        )
        self.store.add_timeline_event(
            camera_id="CAM01",
            camera_name="Interview Room 1",
            start_ms=t_1402 + 5000,
            kind="action_caption",
            party_names=["Ms. Lee"],
            tags=["person", "document"],
            summary_text="Two attendees seated at the table reviewing a printed contract folder.",
            event_id="ev-cap-1",
        )
        self.store.add_transcript_segments(
            "CAM01",
            [
                {"start_ms": t_1408, "end_ms": t_1408 + 9000, "language": "en", "text": "Let us confirm the Q1 supply schedule and payment milestones."},
                {"start_ms": t_1420, "end_ms": t_1420 + 8000, "language": "yue", "text": "第二階段交付日期定喺三月十五號，雙方同意簽署確認。"},
            ],
        )

        def fake_llm(prompt: str, *, system_prompt: str, base_url: str, model: str) -> str:
            if "Respond ONLY with valid JSON" in system_prompt:
                return json.dumps({
                    "actions_summary": "Parties entered and reviewed contract folder / 雙方進入會談室並審閱合約文件",
                    "topics": [
                        "Q1 supply schedule & payment milestones / 第一季供貨時間表及付款里程碑",
                        "Phase 2 delivery fixed on March 15 / 第二階段交付定於3月15日",
                    ],
                }, ensure_ascii=False)
            return "Mr. Chan (Client) and Ms. Lee met in Interview Room 1 (14:00–15:00) and agreed on Q1 supply and March 15 delivery. / 陳先生與李小姐於一號會談室達成供貨及3月15日交付協議。"

        rep_15 = iv_lib.generate_daily_report(self.store, date_str=day, bucket_minutes=15, camera_id="CAM01", llm_fn=fake_llm)
        rep_60 = iv_lib.generate_daily_report(self.store, date_str=day, bucket_minutes=60, camera_id="ALL", llm_fn=fake_llm)

        # 14:02/14:08 fall in 14:00-14:15; 14:20 falls in 14:15-14:30 -> exactly 2 active 15-min slots (idle hours skipped!)
        self.assertEqual(len(rep_15["buckets"]), 2)
        # In 1-hour mode, both fall into 14:00-15:00 -> 1 active 1-hour slot!
        self.assertEqual(len(rep_60["buckets"]), 1)
        self.assertIn("Mr. Chan (Client)", rep_15["parties"])
        self.assertIn("Ms. Lee", rep_15["parties"])
        self.assertTrue((self.paths.interview_dir / rep_15["html_rel_path"]).is_file())

        # Deterministic offline fallback when Ollama is unreachable (returns None)
        rep_offline = iv_lib.generate_daily_report(
            self.store, date_str=day, bucket_minutes=60, camera_id="CAM01", llm_fn=lambda *a, **kw: None
        )
        self.assertEqual(len(rep_offline["buckets"]), 1)
        self.assertTrue(rep_offline["buckets"][0]["topics"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required for lossless MP4 slicing test")
    def test_adhoc_participant_copy_mp4_srt_html_and_zip(self) -> None:
        day = "2026-12-27"
        seg1_start = iv_lib.parse_user_datetime(f"{day} 10:00:00")
        seg2_start = seg1_start + 3000
        rec_dir = self.paths.recordings_dir / "CAM01" / day
        rec_dir.mkdir(parents=True, exist_ok=True)

        for idx, s_ms in enumerate((seg1_start, seg2_start), start=1):
            mp4 = rec_dir / f"seg{idx}.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=navy:s=320x240:r=10:d=3",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=3",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "64k", str(mp4),
                ],
                check=True,
                timeout=30,
            )
            self.store.register_recording_segment(
                camera_id="CAM01",
                start_ms=s_ms,
                end_ms=s_ms + 3000,
                file_path=mp4,
                has_audio=True,
            )

        self.store.add_transcript_segments(
            "CAM01",
            [
                {"start_ms": seg1_start + 500, "end_ms": seg1_start + 2500, "language": "en", "text": "Both parties agree to this recorded interview."},
                {"start_ms": seg2_start + 400, "end_ms": seg2_start + 2600, "language": "yue", "text": "大家確認今日會議紀錄無誤，會後發放副本。"},
            ],
        )

        rep = iv_lib.generate_adhoc_report(
            self.store,
            camera_id="CAM01",
            start_ms=seg1_start,
            end_ms=seg2_start + 3000,
            bucket_minutes=0,
            title="Case #2026-88 Consented Record",
            explicit_parties=["Mr. Wong (Applicant)", "Ms. Ho (Officer)"],
            include_participant_mp4=True,
            llm_fn=lambda *a, **kw: None,
        )
        self.assertTrue(rep["mp4_available"], rep.get("mp4_note"))
        mp4_out = self.paths.interview_dir / rep["mp4_rel_path"]
        srt_out = self.paths.interview_dir / rep["srt_rel_path"]
        html_out = self.paths.interview_dir / rep["html_rel_path"]
        zip_out = self.paths.interview_dir / rep["zip_rel_path"]

        self.assertTrue(mp4_out.is_file() and mp4_out.stat().st_size > 1024)
        self.assertIn("00:00:00,500 --> 00:00:02,500", srt_out.read_text(encoding="utf-8"))
        self.assertIn("Participant Copy &amp; Recording Acknowledgement", html_out.read_text(encoding="utf-8"))

        with zipfile.ZipFile(zip_out, "r") as zf:
            names = set(zf.namelist())
        self.assertEqual(
            names,
            {"Interview-Record.html", "Interview-Record.md", "Transcript.txt", "Subtitles.srt", "Interview-Recording.mp4"},
        )

        # Verify retention pruner removes expired recording segments
        import contextlib
        self.store.upsert_room("CAM01", retention_days=1)
        with contextlib.closing(self.store._connect()) as conn, conn:
            conn.execute("UPDATE recording_segments SET start_ms = 1000, end_ms = 4000")
        pruned = self.store.enforce_retention()
        self.assertEqual(pruned["pruned_age"], 2)


class PortalHttpAndCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.ks_dir = self.root / "keystone"
        self.paths = iv_lib.resolve_interview_paths(keystone_dir=self.ks_dir)
        self.store = iv_lib.InterviewStore(self.paths)
        self.httpd, self.portal = portal_mod.build_server(
            self.store,
            bind_host="127.0.0.1",
            port=0,
            start_scheduler=False,
            llm_fn=lambda *a, **kw: None,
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

    def test_portal_auth_lockout_csrf_reports_and_range_streaming(self) -> None:
        # 1. Health endpoint works unauthenticated without leaking room data
        with urllib.request.urlopen(f"{self.base}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        self.assertTrue(health["ok"])
        self.assertFalse(health["pinConfigured"])

        jar = CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

        # 2. First visit redirects to /setup-pin; configuring PIN sets session cookie
        with opener.open(f"{self.base}/daily", timeout=5) as r:
            self.assertIn("First-Time Security Setup", r.read().decode("utf-8"))

        setup_data = urllib.parse.urlencode({"pin": "4321", "pin_confirm": "4321"}).encode("utf-8")
        with opener.open(urllib.request.Request(f"{self.base}/setup-pin", data=setup_data, method="POST"), timeout=5) as r:
            settings_page = r.read().decode("utf-8")
        self.assertIn("Consented Interview Room Cameras", settings_page)
        m_csrf = re.search(r'name="csrf_token" value="([^"]+)"', settings_page)
        self.assertIsNotNone(m_csrf)
        csrf = m_csrf.group(1)

        # 3. Missing CSRF token on POST is rejected with 403
        bad_post = urllib.parse.urlencode({"camera_id": "CAM99", "enabled": "1"}).encode("utf-8")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            opener.open(urllib.request.Request(f"{self.base}/settings/room", data=bad_post, method="POST"), timeout=5)
        self.assertEqual(ctx.exception.code, 403)
        ctx.exception.close()

        # 4. Valid CSRF enables room, generates daily & adhoc reports, and streams downloadable artifacts
        room_post = urllib.parse.urlencode({
            "csrf_token": csrf,
            "camera_id": "CAM99",
            "room_name": "Board Interview Room",
            "enabled": "1",
            "continuous_record": "1",
            "continuous_stt": "1",
            "summary_lang": "bilingual",
            "retention_days": "14",
        }).encode("utf-8")
        opener.open(urllib.request.Request(f"{self.base}/settings/room", data=room_post, method="POST"), timeout=5).read()

        # Seed a dummy recording file to test HTTP 206 Range streaming
        rec_dir = self.paths.recordings_dir / "CAM99" / "2026-12-27"
        rec_dir.mkdir(parents=True, exist_ok=True)
        fake_zip_or_html_check = urllib.parse.urlencode({
            "csrf_token": csrf,
            "date": "2026-12-27",
            "camera": "CAM99",
            "bucket": "15",
            "lang": "bilingual",
        }).encode("utf-8")
        with opener.open(urllib.request.Request(f"{self.base}/daily/generate", data=fake_zip_or_html_check, method="POST"), timeout=5) as r:
            daily_html = r.read().decode("utf-8")
        self.assertIn("daily-2026-12-27-cam99-15m", daily_html)

        # Verify Range header returns 206 Partial Content on downloadable report artifacts
        req_range = urllib.request.Request(
            f"{self.base}/report/daily-2026-12-27-cam99-15m/download/html",
            headers={"Range": "bytes=0-31"},
        )
        with opener.open(req_range, timeout=5) as r:
            self.assertEqual(r.status, 206)
            self.assertEqual(len(r.read()), 32)

        # 5. Brute-force PIN lockout on fresh client session
        jar2 = CookieJar()
        opener2 = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar2))
        for _ in range(5):
            wrong = urllib.parse.urlencode({"pin": "0000"}).encode("utf-8")
            opener2.open(urllib.request.Request(f"{self.base}/login", data=wrong, method="POST"), timeout=5).read()
        self.assertGreater(self.portal.sessions.check_lockout("127.0.0.1"), 0)

    def test_cli_commands_and_published_copy_parity(self) -> None:
        base_args = ["--keystone-dir", str(self.ks_dir)]
        self.assertEqual(ctl_mod.main([*base_args, "enable-room", "CAM77", "--name", "Room 77", "--lang", "zh-HK"]), 0)
        self.assertEqual(ctl_mod.main([*base_args, "tag-party", "--camera", "CAM77", "--name", "陳大文", "--role", "訪客"]), 0)
        self.assertEqual(ctl_mod.main([*base_args, "daily", "--date", "2026-12-27", "--bucket", "both", "--camera", "CAM77"]), 0)
        exp_dir = self.root / "exported"
        self.assertEqual(
            ctl_mod.main([
                *base_args, "adhoc", "--camera", "CAM77",
                "--start", "2026-12-27 09:00", "--end", "2026-12-27 10:00",
                "--no-mp4", "--export-dir", str(exp_dir),
            ]),
            0,
        )
        self.assertTrue((exp_dir / "Interview-Record.html").is_file())
        self.assertEqual(ctl_mod.main([*base_args, "prune"]), 0)

        # Verify byte-for-byte parity across appliance-installer, host-overlay/scripts, and keystone/scripts
        pairs = [
            (LIB_DIR / "interview_report_lib.py", "interview_report_lib.py"),
            (BIN_DIR / "keystone-interview-portal.py", "keystone-interview-portal.py"),
            (BIN_DIR / "keystone-interview-ctl.py", "keystone-interview-ctl.py"),
        ]
        for canonical, fname in pairs:
            raw = canonical.read_bytes()
            for folder in ("host-overlay/scripts", "keystone/scripts"):
                other = INSTALLER_ROOT.parent / folder / fname
                if other.is_file():
                    self.assertEqual(raw, other.read_bytes(), f"{other} drifted from {canonical}")

        installed_checks = [
            (LIB_DIR / "interview_report_lib.py", Path("/usr/local/lib/keystone-appliance/interview_report_lib.py")),
            (BIN_DIR / "keystone-interview-portal.py", Path("/usr/local/bin/keystone-interview-portal")),
            (BIN_DIR / "keystone-interview-ctl.py", Path("/usr/local/bin/keystone-interview-ctl")),
        ]
        for canonical, installed in installed_checks:
            if installed.is_file():
                self.assertEqual(canonical.read_bytes(), installed.read_bytes(), f"{installed} drifted from {canonical}")


if __name__ == "__main__":
    unittest.main()
