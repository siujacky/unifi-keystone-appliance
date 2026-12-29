#!/usr/bin/env python3
"""Unit & integration tests for Passive Per-Camera Transcript DB Copy & Hierarchical 15m -> 1h Rollups."""

from __future__ import annotations

import contextlib
import hashlib
from http.cookiejar import CookieJar
import json
from pathlib import Path
import re
import secrets
import sqlite3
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

    def test_passive_untruncated_transcript_copy_dedup_and_id_merge(self) -> None:
        room = self.store.upsert_room(
            "aa:bb:cc:11:22:33",
            room_name="Interview Room A",
            enabled=True,
            protect_camera_id="0123456789abcdef01234567",
        )
        self.assertEqual(room["camera_id"], "AABBCC112233")
        self.assertEqual(room["summary_lang"], "en")
        self.assertEqual(room["protect_camera_id"], "0123456789ABCDEF01234567")

        # Prove >500-char speech transcripts are stored completely untruncated (fixing worker.py [:500])
        # AND Protect 24-hex camera IDs automatically merge into the canonical MAC when linked!
        long_speech = "We agree to all terms discussed in clause seven regarding project delivery milestones. " * 14
        self.assertGreater(len(long_speech), 1000)

        added = self.store.add_transcript_segments(
            "0123456789abcdef01234567",
            [
                {"start_ms": 1_700_000_000_000, "end_ms": 1_700_000_025_000, "text": long_speech, "language": "en"},
                {"start_ms": 1_700_000_026_000, "end_ms": 1_700_000_030_000, "text": "[BLANK_AUDIO]"},
                {"start_ms": 1_700_000_031_000, "end_ms": 1_700_000_033_000, "text": "Speech: (none)"},
                {"start_ms": 1_700_000_035_000, "end_ms": 1_700_000_042_000, "text": "多謝晒，我哋確認收到合約副本。", "language": "yue"},
            ],
            source="protect_stt",
        )
        self.assertEqual(added, 2)

        # Duplicate within +-4.5s must be ignored cleanly
        dup_added = self.store.add_transcript_segments(
            "AABBCC112233",
            [{"start_ms": 1_700_000_001_200, "end_ms": 1_700_000_024_500, "text": long_speech}],
            source="protect_stt",
            event_id="evt-1",
        )
        self.assertEqual(dup_added, 0)

        _, trans, _ = self.store.query_window("AABBCC112233", 1_700_000_000_000, 1_700_000_050_000)
        self.assertEqual(len(trans), 2)
        self.assertEqual(len(trans[0]["text"]), len(long_speech.strip()))
        self.assertIn("多謝晒", trans[1]["text"])

    def test_backfill_from_keystone_activity_db(self) -> None:
        act_db = self.paths.state_dir / "activity.sqlite3"
        act_db.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(sqlite3.connect(str(act_db))) as conn, conn:
            conn.execute(
                "CREATE TABLE activity (id INTEGER PRIMARY KEY, timestamp INTEGER, camera_id TEXT, kind TEXT, payload TEXT)"
            )
            conn.execute(
                "INSERT INTO activity (timestamp, camera_id, kind, payload) VALUES (?, ?, ?, ?)",
                (
                    1_700_000_100_000,
                    "CAM01",
                    "stt",
                    json.dumps({"eventId": "e1", "transcript": "Hello welcome to the meeting room.", "audioSeconds": 4.2}),
                ),
            )
            conn.execute(
                "INSERT INTO activity (timestamp, camera_id, kind, payload) VALUES (?, ?, ?, ?)",
                (
                    1_700_000_100_500,
                    "CAM01",
                    "stt",
                    json.dumps({"eventId": "e2", "description": "Speech: (none)", "transcript": ""}),
                ),
            )
            conn.execute(
                "INSERT INTO activity (timestamp, camera_id, kind, payload) VALUES (?, ?, ?, ?)",
                (
                    1_700_000_105_000,
                    "CAM01",
                    "caption",
                    json.dumps({"eventId": "e3", "description": "Two visitors sit at conference table.", "identities": [{"name": "Alice"}]}),
                ),
            )

        imported = self.store.backfill_from_activity_db(act_db)
        self.assertEqual(imported["transcripts"], 1)
        self.assertEqual(imported["events"], 1)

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
            reports_dir=self.paths.reports_dir,
            appliance_state_path=app_json,
        )
        store2 = iv_lib.InterviewStore(paths2)
        self.assertTrue(store2.has_portal_secret())
        self.assertTrue(store2.verify_portal_secret("2580"))
        self.assertFalse(store2.verify_portal_secret("9999"))
        store2.set_portal_secret("RoomAdmin#2026")
        self.assertTrue(store2.verify_portal_secret("RoomAdmin#2026"))


class Hierarchical15mTo1hRollupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.paths = iv_lib.resolve_interview_paths(keystone_dir=self.root / "keystone")
        self.store = iv_lib.InterviewStore(self.paths)
        self.store.upsert_room("CAM01", room_name="Interview Room 1", enabled=True)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_1h_summary_is_built_strictly_from_15m_summaries_and_cached(self) -> None:
        day = "2026-12-27"
        t_1405 = iv_lib.parse_user_datetime(f"{day} 14:05:10")
        t_1422 = iv_lib.parse_user_datetime(f"{day} 14:22:05")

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
            start_ms=t_1405,
            kind="action_caption",
            party_names=["Ms. Lee"],
            tags=["person"],
            summary_text="Two attendees seated at the table reviewing contract terms.",
            event_id="ev-cap-1",
        )
        raw_sent_1 = "UNIQUE_RAW_SENTENCE_SLOT1_Q1_SUPPLY_SCHEDULE"
        raw_sent_2 = "UNIQUE_RAW_SENTENCE_SLOT2_MARCH_15_DELIVERY"
        self.store.add_transcript_segments(
            "CAM01",
            [
                {"start_ms": t_1405 + 2000, "end_ms": t_1405 + 9000, "language": "en", "text": raw_sent_1},
                {"start_ms": t_1422, "end_ms": t_1422 + 8000, "language": "yue", "text": raw_sent_2},
            ],
        )

        prompts_seen: list[tuple[str, str]] = []

        def tracking_llm(prompt: str, *, system_prompt: str, base_url: str, model: str) -> str:
            prompts_seen.append((system_prompt, prompt))
            if "summarizing a 15-minute window" in system_prompt:
                if raw_sent_1 in prompt:
                    return json.dumps({
                        "actions_summary": "Attendees seated reviewing contract / 與會者就座審閱合約",
                        "topics": ["15M_TOPIC_A: Q1 supply schedule / 第一季供貨時間表"],
                    }, ensure_ascii=False)
                return json.dumps({
                    "actions_summary": "Continued discussion / 繼續會談",
                    "topics": ["15M_TOPIC_B: March 15 delivery date / 3月15日交付日期"],
                }, ensure_ascii=False)
            if "1-Hour Management Summary strictly by rolling up the provided 15-Minute Summaries" in system_prompt:
                # CRITICAL CONTRACT: 1-Hour rollup prompt receives the 15-Minute Summaries, NOT the raw transcript!
                self.assertIn("15M_TOPIC_A", prompt)
                self.assertIn("15M_TOPIC_B", prompt)
                self.assertNotIn(raw_sent_1, prompt)
                self.assertNotIn(raw_sent_2, prompt)
                return json.dumps({
                    "actions_summary": "Full hour contract review session / 一小時合約審閱會談",
                    "topics": ["1H_ROLLED_TOPIC: Agreed Q1 supply & March 15 delivery / 達成第一季供貨及3月15日交付協議"],
                }, ensure_ascii=False)
            return "Executive Daily Rollup from 1-hour summary."

        rep_60 = iv_lib.generate_daily_report(self.store, date_str=day, bucket_minutes=60, camera_id="CAM01", llm_fn=tracking_llm)
        self.assertEqual(len(rep_60["buckets"]), 1)
        self.assertEqual(rep_60["buckets"][0]["active_15m_slots"], 2)
        self.assertIn("1H_ROLLED_TOPIC", rep_60["buckets"][0]["topics"][0])
        self.assertEqual(len(prompts_seen), 4)  # 2 x 15m slots + 1 x 1h rollup + 1 x daily executive summary

        # Now generating the 15-minute daily report hits the persisted 15m & 1h SQLite cache (only 1 executive summary call!)
        prompts_seen.clear()
        rep_15 = iv_lib.generate_daily_report(self.store, date_str=day, bucket_minutes=15, camera_id="CAM01", llm_fn=tracking_llm)
        self.assertEqual(len(rep_15["buckets"]), 2)
        self.assertEqual(len(prompts_seen), 1)

        # Ad-hoc Participant Transcript Copy exports HTML/PDF + TXT + SRT + ZIP with ZERO MP4 files
        adhoc = iv_lib.generate_adhoc_report(
            self.store,
            camera_id="CAM01",
            start_ms=iv_lib.parse_user_datetime(f"{day} 14:00:00"),
            end_ms=iv_lib.parse_user_datetime(f"{day} 15:00:00"),
            bucket_minutes=60,
            title="Consultation #88",
            llm_fn=tracking_llm,
        )
        self.assertEqual(adhoc["summary_lang"], "en")
        zip_out = self.paths.interview_dir / adhoc["zip_rel_path"]
        with zipfile.ZipFile(zip_out, "r") as zf:
            self.assertEqual(
                set(zf.namelist()),
                {
                    "Interview-Record.html",
                    "Interview-Record.md",
                    "Interview-Record.json",
                    "Transcript.txt",
                    "Subtitles.srt",
                    "SHA256SUMS.txt",
                },
            )

        # Per-camera 3-tier semantic zoom payload: Level 1 Hourly -> Level 2 15-Min -> Level 3 Raw Script
        tl = iv_lib.build_day_timeline_payload(self.store, date_str=day, camera_id="CAM01")
        self.assertEqual(tl["summary_lang"], "en")
        self.assertEqual(len(tl["cameras"]), 1)
        cam_tl = tl["cameras"][0]
        self.assertEqual(len(cam_tl["hourly"]), 1)
        self.assertEqual(len(cam_tl["slots_15m"]), 2)
        self.assertEqual(len(cam_tl["raw_script"]), 3)  # 1 action + 2 raw speech lines (en + yue preserved)
        raw_texts = [x["text"] for x in cam_tl["raw_script"] if x["entry_type"] == "speech"]
        self.assertIn(raw_sent_1, raw_texts)
        self.assertIn(raw_sent_2, raw_texts)


class PortalHttpAndCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.ks_dir = self.root / "keystone"
        base_paths = iv_lib.resolve_interview_paths(keystone_dir=self.ks_dir)
        self.paths = iv_lib.InterviewPaths(
            keystone_dir=base_paths.keystone_dir,
            state_dir=base_paths.state_dir,
            interview_dir=base_paths.interview_dir,
            db_path=base_paths.db_path,
            reports_dir=base_paths.reports_dir,
            appliance_state_path=self.root / "appliance.json",
        )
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

    def test_portal_auth_lockout_csrf_and_reports(self) -> None:
        with urllib.request.urlopen(f"{self.base}/api/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        self.assertTrue(health["ok"])
        self.assertFalse(health["pinConfigured"])

        jar = CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

        with opener.open(f"{self.base}/daily", timeout=5) as r:
            self.assertIn("First-Time Security Setup", r.read().decode("utf-8"))

        setup_data = urllib.parse.urlencode({"pin": "4321", "pin_confirm": "4321"}).encode("utf-8")
        with opener.open(urllib.request.Request(f"{self.base}/setup-pin", data=setup_data, method="POST"), timeout=5) as r:
            landing_page = r.read().decode("utf-8")
        # Brand-new appliance (setup_completed=False) lands on the 4-Step Guided Setup Wizard (or NOC Monitor once setup_completed=True)
        self.assertIn("4-Step Guided Appliance Setup Wizard", landing_page)
        m_csrf = re.search(r'name="csrf-token" content="([^"]+)"', landing_page) or re.search(r'name="csrf_token" value="([^"]+)"', landing_page)
        self.assertIsNotNone(m_csrf)
        csrf = m_csrf.group(1)

        with opener.open(f"{self.base}/timeline", timeout=5) as r:
            tl_page = r.read().decode("utf-8")
        self.assertIn("1 · Hourly (Default)", tl_page)
        self.assertIn("2 · 15-Min", tl_page)
        self.assertIn("3 · Raw Script", tl_page)

        with opener.open(f"{self.base}/api/timeline", timeout=5) as r:
            api_tl = json.loads(r.read().decode("utf-8"))
        self.assertEqual(api_tl["summary_lang"], "en")
        self.assertIn("cameras", api_tl)

        bad_post = urllib.parse.urlencode({"camera_id": "CAM99", "enabled": "1"}).encode("utf-8")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            opener.open(urllib.request.Request(f"{self.base}/settings/room", data=bad_post, method="POST"), timeout=5)
        self.assertEqual(ctx.exception.code, 403)
        ctx.exception.close()

        gen_post = urllib.parse.urlencode({
            "csrf_token": csrf,
            "date": "2026-12-27",
            "camera": "ALL",
            "bucket": "60",
        }).encode("utf-8")
        with opener.open(urllib.request.Request(f"{self.base}/daily/generate", data=gen_post, method="POST"), timeout=5) as r:
            daily_html = r.read().decode("utf-8")
        self.assertIn("daily-2026-12-27-all-60m", daily_html)

        jar2 = CookieJar()
        opener2 = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar2))
        for _ in range(5):
            wrong = urllib.parse.urlencode({"pin": "0000"}).encode("utf-8")
            opener2.open(urllib.request.Request(f"{self.base}/login", data=wrong, method="POST"), timeout=5).read()
        self.assertGreater(self.portal.sessions.check_lockout("127.0.0.1"), 0)

    def test_cli_commands_and_published_copy_parity(self) -> None:
        base_args = ["--keystone-dir", str(self.ks_dir)]
        self.assertEqual(ctl_mod.main([*base_args, "label-room", "CAM77", "--name", "Room 77", "--lang", "zh-HK"]), 0)
        self.assertEqual(ctl_mod.main([*base_args, "tag-party", "--camera", "CAM77", "--name", "陳大文", "--role", "訪客"]), 0)
        self.assertEqual(ctl_mod.main([*base_args, "rollup", "--hours", "24"]), 0)
        self.assertEqual(ctl_mod.main([*base_args, "daily", "--date", "2026-12-27", "--bucket", "both", "--camera", "CAM77"]), 0)
        exp_dir = self.root / "exported"
        self.assertEqual(
            ctl_mod.main([
                *base_args, "adhoc", "--camera", "CAM77",
                "--start", "2026-12-27 09:00", "--end", "2026-12-27 10:00",
                "--export-dir", str(exp_dir),
            ]),
            0,
        )
        self.assertTrue((exp_dir / "Interview-Record.html").is_file())

        pairs = [
            (LIB_DIR / "interview_report_lib.py", "interview_report_lib.py"),
            (LIB_DIR / "mediamtx_hub_lib.py", "mediamtx_hub_lib.py"),
            (LIB_DIR / "web_console_lib.py", "web_console_lib.py"),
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
            (LIB_DIR / "mediamtx_hub_lib.py", Path("/usr/local/lib/keystone-appliance/mediamtx_hub_lib.py")),
            (LIB_DIR / "web_console_lib.py", Path("/usr/local/lib/keystone-appliance/web_console_lib.py")),
            (BIN_DIR / "keystone-interview-portal.py", Path("/usr/local/bin/keystone-interview-portal")),
            (BIN_DIR / "keystone-interview-ctl.py", Path("/usr/local/bin/keystone-interview-ctl")),
        ]
        for canonical, installed in installed_checks:
            if installed.is_file():
                self.assertEqual(canonical.read_bytes(), installed.read_bytes(), f"{installed} drifted from {canonical}")


if __name__ == "__main__":
    unittest.main()
