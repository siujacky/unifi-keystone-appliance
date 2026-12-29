#!/usr/bin/env python3
"""Consented Interview Room Per-Camera Action/Transcript DB & Hierarchical 15m -> 1h Report Engine.

Architecture (Zero Duplicate Video Storage, Zero Extra Video/Audio Processes):
  1. UniFi Protect NVR (DVR) handles all video recording.
  2. Whenever Keystone produces a speech transcript or visual action/face detection for any camera,
     sitecustomize.py passively writes an untruncated copy into state/interview/interview_room.sqlite3.
  3. Every 15 minutes (:00, :15, :30, :45), active camera windows are summarized into `summaries_15m`.
  4. Every 1 hour (:00), `summaries_1h` is synthesized directly from that hour's `summaries_15m` records
     (zero duplicate raw-transcript re-processing).
  5. Daily Management Reports (15-min & 1-hour views) and Ad-Hoc Time-Range / Participant Written Copies
     (printable HTML/Save-as-PDF + Verbatim TXT + SRT + Markdown + JSON) assemble directly from those
     hierarchical 15m & 1h summaries.
"""

from __future__ import annotations

import base64
import contextlib
from dataclasses import dataclass, field
import datetime as dt
from difflib import SequenceMatcher
import hashlib
import hmac
import html
import json
import logging
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
from tempfile import NamedTemporaryFile
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import zipfile

LOG = logging.getLogger("keystone.interview")

KEYSTONE_UID = 10001
KEYSTONE_GID = 10001
PBKDF2_ITERATIONS = 200_000

SLOT_15M_MS = 15 * 60_000
SLOT_1H_MS = 60 * 60_000

SUMMARY_LANGUAGES = ("en", "bilingual", "zh-HK")
VALID_BUCKETS = (15, 60, 0)  # 15 = 15-min summaries, 60 = 1-hour (from 15m), 0 = single ad-hoc window

DEFAULT_CONSENT_NOTICE = (
    "CONSENTED RECORDING NOTICE: All parties entering this interview room have agreed to recording "
    "for official record and participant copy purposes (video retained on UniFi Protect DVR)."
)

_HALLUCINATION_PHRASES = frozenset({
    "",
    ".",
    "..",
    "...",
    "(none)",
    "speech: (none)",
    "[blank_audio]",
    "(blank audio)",
    "[silence]",
    "(silence)",
    "thank you for watching",
    "thanks for watching",
    "thank you for watching.",
    "subtitles by the amara.org community",
    "請不吝點讚 訂閱 轉發 打賞支持明鏡與點點欄目",
    "字幕由amara.org社群提供",
})

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def normalize_camera_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", (raw or "").strip())
    return cleaned.upper() if cleaned else "UNKNOWN"


def safe_slug(raw: str, fallback: str = "report") -> str:
    cleaned = _SAFE_ID_RE.sub("-", (raw or "").strip()).strip("-.")
    return cleaned[:72] if cleaned else fallback


def now_ms() -> int:
    return int(time.time() * 1000)


def floor_slot_ms(ts_ms: int, slot_ms: int) -> int:
    """Align a timestamp down to a local-clock 15-minute or 1-hour boundary."""
    d = dt.datetime.fromtimestamp(ts_ms / 1000.0).astimezone()
    if slot_ms == SLOT_15M_MS:
        aligned = d.replace(minute=(d.minute // 15) * 15, second=0, microsecond=0)
    elif slot_ms == SLOT_1H_MS:
        aligned = d.replace(minute=0, second=0, microsecond=0)
    else:
        return (int(ts_ms) // slot_ms) * slot_ms
    return int(aligned.timestamp() * 1000)


def ensure_shared_permissions(path: Path, *, is_dir: bool = False) -> None:
    """Keep state/interview files writable by both container uid 10001 and host services."""
    try:
        if os.geteuid() == 0:
            with contextlib.suppress(OSError):
                os.chown(path, KEYSTONE_UID, KEYSTONE_GID)
        mode = (stat.S_ISGID | 0o770) if is_dir else 0o660
        with contextlib.suppress(OSError):
            os.chmod(path, mode)
    except AttributeError:
        pass


@dataclass(frozen=True)
class InterviewPaths:
    keystone_dir: Path
    state_dir: Path
    interview_dir: Path
    db_path: Path
    reports_dir: Path
    appliance_state_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("KEYSTONE_APPLIANCE_STATE", "/etc/keystone-appliance/appliance.json")
        )
    )

    def ensure_dirs(self) -> None:
        for d in (
            self.interview_dir,
            self.reports_dir,
            self.reports_dir / "daily",
            self.reports_dir / "adhoc",
        ):
            d.mkdir(parents=True, exist_ok=True)
            ensure_shared_permissions(d, is_dir=True)


def resolve_interview_paths(
    keystone_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
) -> InterviewPaths:
    if state_dir is not None:
        st = Path(state_dir).resolve()
        ks = Path(keystone_dir).resolve() if keystone_dir is not None else st.parent
    elif keystone_dir is not None:
        ks = Path(keystone_dir).resolve()
        st = ks / "state"
    elif os.environ.get("KEYSTONE_STATE_DIR"):
        st = Path(os.environ["KEYSTONE_STATE_DIR"]).resolve()
        ks = st.parent
    else:
        env_ks = os.environ.get("KEYSTONE_DIR", "").strip()
        if env_ks:
            ks = Path(env_ks).resolve()
        else:
            candidate = Path(__file__).resolve().parent.parent
            ks = candidate if (candidate / "state").is_dir() else Path("/opt/keystone")
        st = ks / "state"

    iv = st / "interview"
    rep = iv / "reports"
    return InterviewPaths(
        keystone_dir=ks,
        state_dir=st,
        interview_dir=iv,
        db_path=iv / "interview_room.sqlite3",
        reports_dir=rep,
    )


def _normalize_speech_text(text: str) -> str:
    return " ".join((text or "").strip().split())


def is_meaningful_speech(text: str) -> bool:
    norm = _normalize_speech_text(text)
    if not norm:
        return False
    low = norm.lower().strip(" .!?,;:-_~")
    if not low or norm.lower() in _HALLUCINATION_PHRASES or low in _HALLUCINATION_PHRASES:
        return False
    return True


def _texts_are_duplicate(a: str, b: str) -> bool:
    na = re.sub(r"\W+", "", a.lower())
    nb = re.sub(r"\W+", "", b.lower())
    if not na or not nb:
        return False
    if na == nb:
        return True
    if min(len(na), len(nb)) >= 10 and (na in nb or nb in na):
        return True
    return SequenceMatcher(None, na, nb).ratio() >= 0.86


class InterviewStore:
    """Thread-safe SQLite WAL store for per-camera transcripts, actions, 15m summaries, 1h rollups & reports."""

    def __init__(self, paths: InterviewPaths) -> None:
        self.paths = paths
        self.paths.ensure_dirs()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.paths.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _touch_db_perms(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            p = Path(f"{self.paths.db_path}{suffix}")
            if p.exists():
                ensure_shared_permissions(p, is_dir=False)

    def _init_schema(self) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS portal_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS interview_rooms (
                    camera_id TEXT PRIMARY KEY,
                    room_name TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    summary_lang TEXT NOT NULL DEFAULT 'en',
                    consent_notice TEXT NOT NULL DEFAULT '',
                    protect_camera_id TEXT NOT NULL DEFAULT '',
                    updated_ms INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS timeline_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    camera_name TEXT NOT NULL DEFAULT '',
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    event_id TEXT NOT NULL DEFAULT '',
                    party_names_json TEXT NOT NULL DEFAULT '[]',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    summary_text TEXT NOT NULL DEFAULT '',
                    raw_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_timeline_cam_start
                    ON timeline_events (camera_id, start_ms);
                CREATE INDEX IF NOT EXISTS idx_timeline_event_id
                    ON timeline_events (camera_id, kind, event_id);

                CREATE TABLE IF NOT EXISTS transcript_segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    speaker_label TEXT NOT NULL DEFAULT '',
                    language TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'protect_stt',
                    event_id TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_transcript_cam_start
                    ON transcript_segments (camera_id, start_ms);

                CREATE TABLE IF NOT EXISTS party_aliases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    start_ms INTEGER NOT NULL DEFAULT 0,
                    end_ms INTEGER NOT NULL DEFAULT 0,
                    face_or_tag TEXT NOT NULL DEFAULT '',
                    display_name TEXT NOT NULL,
                    role_note TEXT NOT NULL DEFAULT '',
                    created_ms INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_party_cam_window
                    ON party_aliases (camera_id, start_ms, end_ms);

                CREATE TABLE IF NOT EXISTS summaries_15m (
                    camera_id TEXT NOT NULL,
                    slot_start_ms INTEGER NOT NULL,
                    slot_end_ms INTEGER NOT NULL,
                    summary_lang TEXT NOT NULL,
                    room_name TEXT NOT NULL DEFAULT '',
                    parties_json TEXT NOT NULL DEFAULT '[]',
                    actions_summary TEXT NOT NULL DEFAULT '',
                    topics_json TEXT NOT NULL DEFAULT '[]',
                    action_events_json TEXT NOT NULL DEFAULT '[]',
                    transcript_count INTEGER NOT NULL DEFAULT 0,
                    event_count INTEGER NOT NULL DEFAULT 0,
                    source_hash TEXT NOT NULL DEFAULT '',
                    updated_ms INTEGER NOT NULL,
                    PRIMARY KEY (camera_id, slot_start_ms, summary_lang)
                );
                CREATE INDEX IF NOT EXISTS idx_sum15_window
                    ON summaries_15m (slot_start_ms, camera_id);

                CREATE TABLE IF NOT EXISTS summaries_1h (
                    camera_id TEXT NOT NULL,
                    hour_start_ms INTEGER NOT NULL,
                    hour_end_ms INTEGER NOT NULL,
                    summary_lang TEXT NOT NULL,
                    room_name TEXT NOT NULL DEFAULT '',
                    parties_json TEXT NOT NULL DEFAULT '[]',
                    actions_summary TEXT NOT NULL DEFAULT '',
                    topics_json TEXT NOT NULL DEFAULT '[]',
                    active_15m_slots INTEGER NOT NULL DEFAULT 0,
                    transcript_count INTEGER NOT NULL DEFAULT 0,
                    source_15m_hash TEXT NOT NULL DEFAULT '',
                    updated_ms INTEGER NOT NULL,
                    PRIMARY KEY (camera_id, hour_start_ms, summary_lang)
                );
                CREATE INDEX IF NOT EXISTS idx_sum1h_window
                    ON summaries_1h (hour_start_ms, camera_id);

                CREATE TABLE IF NOT EXISTS generated_reports (
                    report_id TEXT PRIMARY KEY,
                    report_kind TEXT NOT NULL,
                    report_date TEXT NOT NULL DEFAULT '',
                    camera_id TEXT NOT NULL,
                    room_name TEXT NOT NULL DEFAULT '',
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    bucket_minutes INTEGER NOT NULL,
                    summary_lang TEXT NOT NULL,
                    title TEXT NOT NULL,
                    parties_json TEXT NOT NULL DEFAULT '[]',
                    executive_summary TEXT NOT NULL DEFAULT '',
                    buckets_json TEXT NOT NULL DEFAULT '[]',
                    html_rel_path TEXT NOT NULL DEFAULT '',
                    md_rel_path TEXT NOT NULL DEFAULT '',
                    json_rel_path TEXT NOT NULL DEFAULT '',
                    srt_rel_path TEXT NOT NULL DEFAULT '',
                    txt_rel_path TEXT NOT NULL DEFAULT '',
                    zip_rel_path TEXT NOT NULL DEFAULT '',
                    created_ms INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reports_kind_date
                    ON generated_reports (report_kind, report_date, created_ms DESC);
                """
            )
            # Add protect_camera_id and pinned (Legal Hold) columns safely if upgrading an earlier schema
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(interview_rooms)").fetchall()}
            if "protect_camera_id" not in cols:
                conn.execute("ALTER TABLE interview_rooms ADD COLUMN protect_camera_id TEXT NOT NULL DEFAULT ''")
            rep_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(generated_reports)").fetchall()}
            if "pinned" not in rep_cols:
                conn.execute("ALTER TABLE generated_reports ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            defaults = {
                "daily_report_time": "23:55",
                "daily_auto_enabled": "1",
                "rollup_auto_enabled": "1",
                "default_summary_lang": "en",
                "default_consent_notice": DEFAULT_CONSENT_NOTICE,
                "portal_lan_enabled": "1",
                "org_name": "",
                "retention_days": "0",
            }
            for k, v in defaults.items():
                conn.execute(
                    "INSERT OR IGNORE INTO portal_settings (key, value) VALUES (?, ?)",
                    (k, v),
                )
        self._touch_db_perms()

    # ------------------------------------------------------------------
    # Portal Settings & PBKDF2 PIN/Password Authentication
    # ------------------------------------------------------------------

    def get_settings(self) -> dict[str, str]:
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute("SELECT key, value FROM portal_settings").fetchall()
        return {str(r["key"]): str(r["value"]) for r in rows}

    def get_setting(self, key: str, default: str = "") -> str:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute("SELECT value FROM portal_settings WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def set_settings(self, updates: dict[str, str]) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            for k, v in updates.items():
                conn.execute(
                    "INSERT INTO portal_settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(k), str(v)),
                )
        self._touch_db_perms()

    def set_portal_secret(self, secret: str) -> None:
        cleaned = (secret or "").strip()
        if len(cleaned) < 4 or len(cleaned) > 64:
            raise ValueError("Portal PIN/password must be between 4 and 64 characters")
        salt = secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac("sha256", cleaned.encode("utf-8"), salt, PBKDF2_ITERATIONS)
        self.set_settings({
            "pin_salt_b64": base64.b64encode(salt).decode("ascii"),
            "pin_hash_b64": base64.b64encode(digest).decode("ascii"),
            "pin_iterations": str(PBKDF2_ITERATIONS),
        })

    def has_portal_secret(self) -> bool:
        st = self.get_settings()
        if st.get("pin_salt_b64") and st.get("pin_hash_b64"):
            return True
        return self._appliance_pin_material() is not None

    def _appliance_pin_material(self) -> tuple[bytes, bytes, int] | None:
        p = self.paths.appliance_state_path
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict) or not raw.get("pin_enabled"):
            return None
        try:
            if raw.get("pin_salt_hex") and raw.get("pin_hash_hex"):
                salt = bytes.fromhex(str(raw["pin_salt_hex"]))
                digest = bytes.fromhex(str(raw["pin_hash_hex"]))
            else:
                salt = base64.b64decode(str(raw.get("pin_salt_b64") or ""))
                digest = base64.b64decode(str(raw.get("pin_hash_b64") or ""))
            iters = int(raw.get("pin_iterations") or PBKDF2_ITERATIONS)
            if salt and digest and iters >= 10_000:
                return salt, digest, iters
        except (ValueError, TypeError):
            return None
        return None

    def verify_portal_secret(self, candidate: str) -> bool:
        cand = (candidate or "").strip()
        if not cand:
            return False
        st = self.get_settings()
        if st.get("pin_salt_b64") and st.get("pin_hash_b64"):
            try:
                salt = base64.b64decode(st["pin_salt_b64"])
                expected = base64.b64decode(st["pin_hash_b64"])
                iters = max(10_000, int(st.get("pin_iterations") or PBKDF2_ITERATIONS))
                got = hashlib.pbkdf2_hmac("sha256", cand.encode("utf-8"), salt, iters)
                if hmac.compare_digest(got, expected):
                    return True
            except (ValueError, TypeError):
                pass
        app_mat = self._appliance_pin_material()
        if app_mat is not None:
            salt, expected, iters = app_mat
            got = hashlib.pbkdf2_hmac("sha256", cand.encode("utf-8"), salt, iters)
            if hmac.compare_digest(got, expected):
                return True
        return False

    def has_viewer_secret(self) -> bool:
        st = self.get_settings()
        return bool(st.get("viewer_pin_salt_b64") and st.get("viewer_pin_hash_b64"))

    def set_viewer_secret(self, secret: str) -> None:
        cleaned = (secret or "").strip()
        if len(cleaned) < 4 or len(cleaned) > 64:
            raise ValueError("Viewer PIN/password must be between 4 and 64 characters")
        if self.verify_portal_secret(cleaned):
            raise ValueError("Viewer PIN/password must be different from the Admin PIN/password")
        salt = secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac("sha256", cleaned.encode("utf-8"), salt, PBKDF2_ITERATIONS)
        self.set_settings({
            "viewer_pin_salt_b64": base64.b64encode(salt).decode("ascii"),
            "viewer_pin_hash_b64": base64.b64encode(digest).decode("ascii"),
            "viewer_pin_iterations": str(PBKDF2_ITERATIONS),
        })

    def clear_viewer_secret(self) -> None:
        self.set_settings({
            "viewer_pin_salt_b64": "",
            "viewer_pin_hash_b64": "",
            "viewer_pin_iterations": "",
        })

    def verify_portal_role(self, candidate: str) -> str | None:
        """Return 'admin' if candidate matches Admin/tty1 PIN, 'viewer' if it matches Viewer PIN, else None."""
        cand = (candidate or "").strip()
        if not cand:
            return None
        if self.verify_portal_secret(cand):
            return "admin"
        st = self.get_settings()
        if st.get("viewer_pin_salt_b64") and st.get("viewer_pin_hash_b64"):
            try:
                salt = base64.b64decode(st["viewer_pin_salt_b64"])
                expected = base64.b64decode(st["viewer_pin_hash_b64"])
                iters = max(10_000, int(st.get("viewer_pin_iterations") or PBKDF2_ITERATIONS))
                got = hashlib.pbkdf2_hmac("sha256", cand.encode("utf-8"), salt, iters)
                if hmac.compare_digest(got, expected):
                    return "viewer"
            except (ValueError, TypeError):
                pass
        return None

    # ------------------------------------------------------------------
    # Camera / Room Labels & Daily-Report Inclusion
    # ------------------------------------------------------------------

    def list_rooms(self, *, enabled_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM interview_rooms"
        if enabled_only:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY enabled DESC, room_name ASC, camera_id ASC"
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def get_room(self, camera_id: str) -> dict[str, Any] | None:
        cid = normalize_camera_id(camera_id)
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM interview_rooms WHERE camera_id = ? OR protect_camera_id = ? LIMIT 1",
                (cid, cid),
            ).fetchone()
        return dict(row) if row is not None else None

    def resolve_canonical_camera_id(self, raw_id: str) -> str:
        cid = normalize_camera_id(raw_id)
        if not cid or cid == "UNKNOWN":
            return cid
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT camera_id FROM interview_rooms WHERE protect_camera_id = ? LIMIT 1",
                (cid,),
            ).fetchone()
        return str(row["camera_id"]) if row is not None else cid

    def upsert_room(
        self,
        camera_id: str,
        *,
        room_name: str | None = None,
        enabled: bool | None = None,
        summary_lang: str | None = None,
        consent_notice: str | None = None,
        protect_camera_id: str | None = None,
    ) -> dict[str, Any]:
        cid = normalize_camera_id(camera_id)
        existing = self.get_room(cid) or {}
        if existing.get("camera_id"):
            cid = str(existing["camera_id"])
        st = self.get_settings()
        eff_name = (room_name if room_name is not None else existing.get("room_name") or f"Camera {cid}").strip() or f"Camera {cid}"
        if enabled is not None:
            eff_enabled = int(bool(enabled))
        elif "enabled" in existing:
            eff_enabled = int(existing["enabled"])
        else:
            with contextlib.closing(self._connect()) as conn:
                has_tr = conn.execute(
                    "SELECT 1 FROM transcript_segments WHERE camera_id = ? LIMIT 1", (cid,)
                ).fetchone() is not None
            eff_enabled = 1 if has_tr else 0
        lang = (summary_lang if summary_lang is not None else existing.get("summary_lang") or st.get("default_summary_lang") or "en")
        if lang not in SUMMARY_LANGUAGES:
            lang = "en"
        notice = consent_notice if consent_notice is not None else str(existing.get("consent_notice") or "")
        pid = normalize_camera_id(protect_camera_id) if protect_camera_id else str(existing.get("protect_camera_id") or "")
        if pid == "UNKNOWN":
            pid = ""
        ts = now_ms()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO interview_rooms (
                    camera_id, room_name, enabled, summary_lang, consent_notice, protect_camera_id, updated_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    room_name = excluded.room_name,
                    enabled = excluded.enabled,
                    summary_lang = excluded.summary_lang,
                    consent_notice = excluded.consent_notice,
                    protect_camera_id = CASE WHEN excluded.protect_camera_id != '' THEN excluded.protect_camera_id ELSE interview_rooms.protect_camera_id END,
                    updated_ms = excluded.updated_ms
                """,
                (cid, eff_name, eff_enabled, lang, notice, pid, ts),
            )
        self._touch_db_perms()
        return self.get_room(cid) or {}

    # ------------------------------------------------------------------
    # Passive Per-Camera Transcript & Action Copy Storage
    # ------------------------------------------------------------------

    def add_timeline_event(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int | None = None,
        kind: str,
        summary_text: str = "",
        camera_name: str = "",
        event_id: str = "",
        party_names: list[str] | None = None,
        tags: list[str] | None = None,
        raw: dict[str, Any] | None = None,
    ) -> int:
        cid = self.resolve_canonical_camera_id(camera_id)
        s_ms = int(start_ms)
        e_ms = max(s_ms, int(end_ms if end_ms is not None else s_ms))
        ev_id = (event_id or "").strip()
        summary = " ".join((summary_text or "").strip().split())
        parties_clean = sorted({p.strip() for p in (party_names or []) if p and p.strip()})
        tags_clean = [t.strip() for t in (tags or []) if t and t.strip()]

        with contextlib.closing(self._connect()) as conn, conn:
            if ev_id:
                dup = conn.execute(
                    "SELECT id FROM timeline_events WHERE camera_id = ? AND kind = ? AND event_id = ? LIMIT 1",
                    (cid, kind, ev_id),
                ).fetchone()
                if dup is not None:
                    return int(dup["id"])
            elif summary:
                dup = conn.execute(
                    "SELECT id FROM timeline_events WHERE camera_id = ? AND kind = ? "
                    "AND ABS(start_ms - ?) <= 3000 AND summary_text = ? LIMIT 1",
                    (cid, kind, s_ms, summary),
                ).fetchone()
                if dup is not None:
                    return int(dup["id"])

            cur = conn.execute(
                """
                INSERT INTO timeline_events (
                    camera_id, camera_name, start_ms, end_ms, kind, event_id,
                    party_names_json, tags_json, summary_text, raw_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    (camera_name or "").strip(),
                    s_ms,
                    e_ms,
                    kind,
                    ev_id,
                    json.dumps(parties_clean, ensure_ascii=False),
                    json.dumps(tags_clean, ensure_ascii=False),
                    summary,
                    json.dumps(raw or {}, ensure_ascii=False, default=str),
                ),
            )
            return int(cur.lastrowid or 0)

    def add_transcript_segments(
        self,
        camera_id: str,
        segments: list[dict[str, Any]],
        *,
        source: str = "protect_stt",
        default_language: str = "",
        event_id: str = "",
    ) -> int:
        cid = self.resolve_canonical_camera_id(camera_id)
        if not segments:
            return 0
        inserted = 0
        ev_id = (event_id or "").strip()
        with contextlib.closing(self._connect()) as conn, conn:
            for seg in segments:
                txt = _normalize_speech_text(str(seg.get("text") or ""))
                if txt.lower().startswith("speech:"):
                    txt = _normalize_speech_text(txt[7:])
                if not is_meaningful_speech(txt):
                    continue
                s_ms = int(seg.get("start_ms") if "start_ms" in seg else seg.get("start") or 0)
                e_ms = int(seg.get("end_ms") if "end_ms" in seg else seg.get("end") or s_ms)
                if e_ms < s_ms:
                    e_ms = s_ms
                lang = str(seg.get("language") or default_language or "").strip()
                speaker = str(seg.get("speaker_label") or seg.get("speaker") or "").strip()
                conf = float(seg.get("confidence") or 0.0)

                nearby = conn.execute(
                    "SELECT text FROM transcript_segments "
                    "WHERE camera_id = ? AND start_ms BETWEEN ? AND ?",
                    (cid, s_ms - 4500, s_ms + 4500),
                ).fetchall()
                if any(_texts_are_duplicate(txt, str(r["text"])) for r in nearby):
                    continue

                conn.execute(
                    """
                    INSERT INTO transcript_segments (
                        camera_id, start_ms, end_ms, speaker_label, language,
                        text, source, event_id, confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (cid, s_ms, e_ms, speaker, lang, txt, source, ev_id, conf),
                )
                inserted += 1
        return inserted

    def backfill_from_activity_db(self, activity_db_path: Path | None = None, *, limit: int = 5000) -> dict[str, int]:
        """Import historical transcripts and captions/faces from Keystone's existing state/activity.sqlite3."""
        act_path = activity_db_path or (self.paths.state_dir / "activity.sqlite3")
        if not act_path.is_file():
            return {"transcripts": 0, "events": 0}
        tr_added = 0
        ev_added = 0
        try:
            uri = f"file:{act_path}?mode=ro"
            with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=10.0)) as aconn:
                aconn.row_factory = sqlite3.Row
                rows = aconn.execute(
                    "SELECT timestamp, camera_id, kind, payload FROM activity "
                    "WHERE kind IN ('stt', 'caption', 'face', 'package') "
                    "ORDER BY timestamp DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        except sqlite3.Error as exc:
            LOG.warning("Could not read activity.sqlite3 for backfill: %s", exc)
            return {"transcripts": 0, "events": 0}

        for r in reversed(rows):
            raw_cid = str(r["camera_id"] or "").strip()
            if not raw_cid:
                continue
            ts = int(r["timestamp"] or 0)
            kind = str(r["kind"] or "")
            try:
                payload = json.loads(str(r["payload"] or "{}"))
            except ValueError:
                payload = {}
            if not isinstance(payload, dict):
                continue
            ev_id = str(payload.get("eventId") or "").strip()
            cam_name = str(payload.get("cameraName") or "").strip()

            if kind == "stt":
                txt = str(payload.get("transcript") or "").strip()
                if not txt:
                    desc = str(payload.get("description") or "").strip()
                    if desc.lower().startswith("speech:"):
                        txt = desc[7:].strip()
                if is_meaningful_speech(txt):
                    dur_ms = max(1500, int(float(payload.get("audioSeconds") or 3.0) * 1000))
                    tr_added += self.add_transcript_segments(
                        raw_cid,
                        [{"start_ms": ts, "end_ms": ts + dur_ms, "text": txt}],
                        source="activity_backfill",
                        event_id=ev_id,
                    )
            elif kind in {"caption", "face", "package"}:
                desc = str(payload.get("description") or "").strip()
                idents = [
                    str(i.get("name") or "").strip()
                    for i in (payload.get("identities") or [])
                    if isinstance(i, dict) and str(i.get("name") or "").strip()
                ]
                tags = [str(t) for t in (payload.get("tags") or []) if t]
                mapped = "action_caption" if kind == "caption" else ("face_match" if kind == "face" else "package")
                if desc or idents:
                    before = ev_added
                    row_id = self.add_timeline_event(
                        camera_id=raw_cid,
                        camera_name=cam_name,
                        start_ms=ts,
                        end_ms=ts,
                        kind=mapped,
                        event_id=ev_id,
                        party_names=idents,
                        tags=tags,
                        summary_text=desc or f"Identified: {', '.join(idents)}",
                    )
                    if row_id > 0:
                        ev_added = before + 1
        return {"transcripts": tr_added, "events": ev_added}

    # ------------------------------------------------------------------
    # Party Aliases & Queries
    # ------------------------------------------------------------------

    def add_party_alias(
        self,
        *,
        camera_id: str,
        display_name: str,
        start_ms: int = 0,
        end_ms: int = 0,
        face_or_tag: str = "",
        role_note: str = "",
    ) -> int:
        cid = "*" if (camera_id or "").strip() == "*" else self.resolve_canonical_camera_id(camera_id)
        name = (display_name or "").strip()
        if not name:
            raise ValueError("display_name cannot be empty")
        with contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO party_aliases (
                    camera_id, start_ms, end_ms, face_or_tag, display_name, role_note, created_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, int(start_ms), int(end_ms), (face_or_tag or "").strip(), name, (role_note or "").strip(), now_ms()),
            )
            row_id = int(cur.lastrowid or 0)
        self._touch_db_perms()
        return row_id

    def list_party_aliases(self, camera_id: str | None = None) -> list[dict[str, Any]]:
        with contextlib.closing(self._connect()) as conn:
            if camera_id and camera_id != "ALL":
                cid = self.resolve_canonical_camera_id(camera_id)
                rows = conn.execute(
                    "SELECT * FROM party_aliases WHERE camera_id IN (?, '*') ORDER BY created_ms DESC LIMIT 200",
                    (cid,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM party_aliases ORDER BY created_ms DESC LIMIT 200").fetchall()
        return [dict(r) for r in rows]

    def delete_party_alias(self, alias_id: int) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM party_aliases WHERE id = ?", (int(alias_id),))

    def query_window(
        self,
        camera_id: str,
        start_ms: int,
        end_ms: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        cid = self.resolve_canonical_camera_id(camera_id)
        s_ms, e_ms = int(start_ms), int(end_ms)
        with contextlib.closing(self._connect()) as conn:
            events = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM timeline_events WHERE camera_id = ? AND end_ms >= ? AND start_ms <= ? ORDER BY start_ms ASC",
                    (cid, s_ms, e_ms),
                ).fetchall()
            ]
            transcripts = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM transcript_segments WHERE camera_id = ? AND end_ms >= ? AND start_ms <= ? ORDER BY start_ms ASC",
                    (cid, s_ms, e_ms),
                ).fetchall()
            ]
            aliases = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM party_aliases WHERE camera_id IN (?, '*') "
                    "AND (end_ms = 0 OR end_ms >= ?) AND (start_ms = 0 OR start_ms <= ?) ORDER BY start_ms ASC",
                    (cid, s_ms, e_ms),
                ).fetchall()
            ]
        return events, transcripts, aliases

    # ------------------------------------------------------------------
    # Persistent 15-Minute Summaries & 1-Hour (from 15m) Rollups
    # ------------------------------------------------------------------

    def get_15m_summary(self, camera_id: str, slot_start_ms: int, summary_lang: str) -> dict[str, Any] | None:
        cid = self.resolve_canonical_camera_id(camera_id)
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM summaries_15m WHERE camera_id = ? AND slot_start_ms = ? AND summary_lang = ?",
                (cid, int(slot_start_ms), summary_lang),
            ).fetchone()
        return dict(row) if row is not None else None

    def save_15m_summary(self, rec: dict[str, Any]) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO summaries_15m (
                    camera_id, slot_start_ms, slot_end_ms, summary_lang, room_name,
                    parties_json, actions_summary, topics_json, action_events_json,
                    transcript_count, event_count, source_hash, updated_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id, slot_start_ms, summary_lang) DO UPDATE SET
                    room_name = excluded.room_name,
                    parties_json = excluded.parties_json,
                    actions_summary = excluded.actions_summary,
                    topics_json = excluded.topics_json,
                    action_events_json = excluded.action_events_json,
                    transcript_count = excluded.transcript_count,
                    event_count = excluded.event_count,
                    source_hash = excluded.source_hash,
                    updated_ms = excluded.updated_ms
                """,
                (
                    rec["camera_id"],
                    int(rec["slot_start_ms"]),
                    int(rec["slot_end_ms"]),
                    rec["summary_lang"],
                    rec.get("room_name", ""),
                    json.dumps(rec.get("parties", []), ensure_ascii=False),
                    rec.get("actions_summary", ""),
                    json.dumps(rec.get("topics", []), ensure_ascii=False),
                    json.dumps(rec.get("action_events", []), ensure_ascii=False),
                    int(rec.get("transcript_count", 0)),
                    int(rec.get("event_count", 0)),
                    rec.get("source_hash", ""),
                    int(rec.get("updated_ms") or now_ms()),
                ),
            )
        self._touch_db_perms()

    def list_15m_summaries(
        self,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        summary_lang: str,
    ) -> list[dict[str, Any]]:
        cid = self.resolve_canonical_camera_id(camera_id)
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM summaries_15m "
                "WHERE camera_id = ? AND summary_lang = ? AND slot_end_ms >= ? AND slot_start_ms <= ? "
                "ORDER BY slot_start_ms ASC",
                (cid, summary_lang, int(start_ms), int(end_ms)),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_1h_summary(self, camera_id: str, hour_start_ms: int, summary_lang: str) -> dict[str, Any] | None:
        cid = self.resolve_canonical_camera_id(camera_id)
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM summaries_1h WHERE camera_id = ? AND hour_start_ms = ? AND summary_lang = ?",
                (cid, int(hour_start_ms), summary_lang),
            ).fetchone()
        return dict(row) if row is not None else None

    def save_1h_summary(self, rec: dict[str, Any]) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO summaries_1h (
                    camera_id, hour_start_ms, hour_end_ms, summary_lang, room_name,
                    parties_json, actions_summary, topics_json,
                    active_15m_slots, transcript_count, source_15m_hash, updated_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id, hour_start_ms, summary_lang) DO UPDATE SET
                    room_name = excluded.room_name,
                    parties_json = excluded.parties_json,
                    actions_summary = excluded.actions_summary,
                    topics_json = excluded.topics_json,
                    active_15m_slots = excluded.active_15m_slots,
                    transcript_count = excluded.transcript_count,
                    source_15m_hash = excluded.source_15m_hash,
                    updated_ms = excluded.updated_ms
                """,
                (
                    rec["camera_id"],
                    int(rec["hour_start_ms"]),
                    int(rec["hour_end_ms"]),
                    rec["summary_lang"],
                    rec.get("room_name", ""),
                    json.dumps(rec.get("parties", []), ensure_ascii=False),
                    rec.get("actions_summary", ""),
                    json.dumps(rec.get("topics", []), ensure_ascii=False),
                    int(rec.get("active_15m_slots", 0)),
                    int(rec.get("transcript_count", 0)),
                    rec.get("source_15m_hash", ""),
                    int(rec.get("updated_ms") or now_ms()),
                ),
            )
        self._touch_db_perms()

    def active_cameras_in_window(self, start_ms: int, end_ms: int) -> list[str]:
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT DISTINCT camera_id FROM transcript_segments WHERE end_ms >= ? AND start_ms <= ? "
                "UNION "
                "SELECT DISTINCT camera_id FROM timeline_events WHERE end_ms >= ? AND start_ms <= ?",
                (int(start_ms), int(end_ms), int(start_ms), int(end_ms)),
            ).fetchall()
        return sorted({str(r["camera_id"]) for r in rows if r["camera_id"]})

    # ------------------------------------------------------------------
    # Generated Reports Registry
    # ------------------------------------------------------------------

    def list_reports(self, *, kind: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with contextlib.closing(self._connect()) as conn:
            if kind:
                rows = conn.execute(
                    "SELECT * FROM generated_reports WHERE report_kind = ? ORDER BY created_ms DESC LIMIT ?",
                    (kind, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM generated_reports ORDER BY created_ms DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        with contextlib.closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM generated_reports WHERE report_id = ?", (report_id,)).fetchone()
        return dict(row) if row is not None else None

    def save_report(self, record: dict[str, Any]) -> None:
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO generated_reports (
                    report_id, report_kind, report_date, camera_id, room_name,
                    start_ms, end_ms, bucket_minutes, summary_lang, title,
                    parties_json, executive_summary, buckets_json,
                    html_rel_path, md_rel_path, json_rel_path,
                    srt_rel_path, txt_rel_path, zip_rel_path, created_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(report_id) DO UPDATE SET
                    title = excluded.title,
                    parties_json = excluded.parties_json,
                    executive_summary = excluded.executive_summary,
                    buckets_json = excluded.buckets_json,
                    html_rel_path = excluded.html_rel_path,
                    md_rel_path = excluded.md_rel_path,
                    json_rel_path = excluded.json_rel_path,
                    srt_rel_path = excluded.srt_rel_path,
                    txt_rel_path = excluded.txt_rel_path,
                    zip_rel_path = excluded.zip_rel_path,
                    created_ms = excluded.created_ms
                """,
                (
                    record["report_id"],
                    record["report_kind"],
                    record.get("report_date", ""),
                    record["camera_id"],
                    record.get("room_name", ""),
                    int(record["start_ms"]),
                    int(record["end_ms"]),
                    int(record["bucket_minutes"]),
                    record["summary_lang"],
                    record["title"],
                    json.dumps(record.get("parties", []), ensure_ascii=False),
                    record.get("executive_summary", ""),
                    json.dumps(record.get("buckets", []), ensure_ascii=False),
                    record.get("html_rel_path", ""),
                    record.get("md_rel_path", ""),
                    record.get("json_rel_path", ""),
                    record.get("srt_rel_path", ""),
                    record.get("txt_rel_path", ""),
                    record.get("zip_rel_path", ""),
                    int(record.get("created_ms") or now_ms()),
                ),
            )
        self._touch_db_perms()

    def set_report_pinned(self, report_id: str, pinned: bool) -> bool:
        with contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE generated_reports SET pinned = ? WHERE report_id = ?",
                (1 if pinned else 0, report_id),
            )
            changed = int(cur.rowcount or 0) > 0
        if changed:
            self._touch_db_perms()
        return changed

    def delete_report(self, report_id: str) -> bool:
        rep = self.get_report(report_id)
        if rep is None:
            return False
        if int(rep.get("pinned") or 0) == 1:
            raise ValueError("Report is protected by Legal Hold; remove Legal Hold before deleting.")
        iv_root = self.paths.interview_dir.resolve()
        for col in ("html_rel_path", "md_rel_path", "json_rel_path", "srt_rel_path", "txt_rel_path", "zip_rel_path"):
            rel = str(rep.get(col) or "").strip()
            if not rel:
                continue
            cand = (iv_root / rel).resolve()
            if cand != iv_root and cand.is_relative_to(iv_root) and cand.is_file():
                with contextlib.suppress(OSError):
                    cand.unlink()
                    parent = cand.parent
                    if parent != iv_root and parent.is_relative_to(iv_root) and parent.name == report_id:
                        with contextlib.suppress(OSError):
                            parent.rmdir()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM generated_reports WHERE report_id = ?", (report_id,))
        self._touch_db_perms()
        return True

    def prune_expired_records(self, retention_days: int | None = None) -> dict[str, int]:
        days = retention_days if retention_days is not None else int(self.get_setting("retention_days", "0") or 0)
        if days <= 0:
            return {"retention_days": 0, "transcripts": 0, "events": 0, "summaries": 0, "reports": 0}
        cutoff_ms = now_ms() - (int(days) * 86_400_000)
        old_rep_ids: list[str] = []
        with contextlib.closing(self._connect()) as conn:
            old_rep_ids = [
                str(r["report_id"])
                for r in conn.execute(
                    "SELECT report_id FROM generated_reports WHERE end_ms < ? AND COALESCE(pinned, 0) = 0",
                    (cutoff_ms,),
                ).fetchall()
            ]
        rep_deleted = sum(1 for rid in old_rep_ids if self.delete_report(rid))
        with contextlib.closing(self._connect()) as conn, conn:
            c1 = conn.execute("DELETE FROM transcript_segments WHERE start_ms < ?", (cutoff_ms,)).rowcount
            c2 = conn.execute("DELETE FROM timeline_events WHERE start_ms < ?", (cutoff_ms,)).rowcount
            c3 = conn.execute("DELETE FROM summaries_15m WHERE slot_end_ms < ?", (cutoff_ms,)).rowcount
            c4 = conn.execute("DELETE FROM summaries_1h WHERE hour_end_ms < ?", (cutoff_ms,)).rowcount
            conn.execute("DELETE FROM party_aliases WHERE end_ms > 0 AND end_ms < ?", (cutoff_ms,))
        self._touch_db_perms()
        return {
            "retention_days": int(days),
            "transcripts": max(0, int(c1 or 0)),
            "events": max(0, int(c2 or 0)),
            "summaries": max(0, int(c3 or 0)) + max(0, int(c4 or 0)),
            "reports": rep_deleted,
        }

    def search_all(
        self,
        query: str,
        *,
        camera_id: str = "ALL",
        date_from: str = "",
        date_to: str = "",
        kind: str = "all",
        limit: int = 60,
    ) -> dict[str, Any]:
        """Full-text multi-token search across transcripts, 15m English topics, participants, and room notes."""
        raw_q = " ".join((query or "").strip().split())
        tokens = [t.lower() for t in raw_q.split(" ") if t]
        max_items = max(1, min(200, int(limit)))
        k_filter = (kind or "all").strip().lower()
        if k_filter not in {"all", "speech", "summary", "people"}:
            k_filter = "all"
        if not tokens:
            return {"ok": True, "query": "", "kind": k_filter, "count": 0, "results": []}

        def _esc_like(tok: str) -> str:
            return "%" + tok.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"

        like_patterns = [_esc_like(t) for t in tokens[:6]]
        cam_norm = self.resolve_canonical_camera_id(camera_id) if (camera_id and camera_id.upper() != "ALL") else ""
        min_ms = day_bounds_ms(date_from)[0] if date_from.strip() else 0
        max_ms = day_bounds_ms(date_to)[1] if date_to.strip() else 0

        room_map = {r["camera_id"]: r["room_name"] for r in self.list_rooms()}
        speech_items: list[dict[str, Any]] = []
        summary_items: list[dict[str, Any]] = []
        people_items: list[dict[str, Any]] = []

        def _anchor_fields(cid: str, ts_ms: int) -> dict[str, Any]:
            d_loc = _local_dt(ts_ms)
            d_str = d_loc.strftime("%Y-%m-%d")
            h_idx = d_loc.hour
            q_idx = h_idx * 4 + (d_loc.minute // 15)
            rname = room_map.get(cid) or f"Camera {cid}"
            return {
                "camera_id": cid,
                "room_name": rname,
                "timestamp_ms": ts_ms,
                "date": d_str,
                "clock": d_loc.strftime("%H:%M:%S"),
                "hour_index": h_idx,
                "quarter_index": q_idx,
            }

        with contextlib.closing(self._connect()) as conn:
            # 1) Verbatim Speech Transcripts
            if k_filter in {"all", "speech"}:
                wh_tr = ["LOWER(text || ' ' || speaker_label) LIKE ? ESCAPE '\\'" for _ in like_patterns]
                args_tr: list[Any] = list(like_patterns)
                if cam_norm:
                    wh_tr.append("camera_id = ?")
                    args_tr.append(cam_norm)
                if min_ms:
                    wh_tr.append("start_ms >= ?")
                    args_tr.append(min_ms)
                if max_ms:
                    wh_tr.append("start_ms < ?")
                    args_tr.append(max_ms)
                for r in conn.execute(
                    f"SELECT id, camera_id, start_ms, language, speaker_label, text FROM transcript_segments "
                    f"WHERE {' AND '.join(wh_tr)} ORDER BY start_ms DESC LIMIT ?",
                    (*args_tr, max_items),
                ).fetchall():
                    anc = _anchor_fields(str(r["camera_id"]), int(r["start_ms"]))
                    speech_items.append({
                        **anc,
                        "kind": "speech",
                        "badge": str(r["language"] or "Speech"),
                        "speaker": str(r["speaker_label"] or ""),
                        "snippet": str(r["text"])[:280],
                        "zoom": 3,
                    })

            # 2) 15-Minute English Summaries & Topics
            if k_filter in {"all", "summary"}:
                wh_s = ["LOWER(topics_json || ' ' || parties_json || ' ' || actions_summary) LIKE ? ESCAPE '\\'" for _ in like_patterns]
                args_s: list[Any] = list(like_patterns)
                if cam_norm:
                    wh_s.append("camera_id = ?")
                    args_s.append(cam_norm)
                if min_ms:
                    wh_s.append("slot_start_ms >= ?")
                    args_s.append(min_ms)
                if max_ms:
                    wh_s.append("slot_start_ms < ?")
                    args_s.append(max_ms)
                for r in conn.execute(
                    f"SELECT camera_id, slot_start_ms, topics_json, parties_json FROM summaries_15m "
                    f"WHERE {' AND '.join(wh_s)} ORDER BY slot_start_ms DESC LIMIT ?",
                    (*args_s, max_items if k_filter == "summary" else max(15, max_items // 2)),
                ).fetchall():
                    anc = _anchor_fields(str(r["camera_id"]), int(r["slot_start_ms"]))
                    topics = json.loads(str(r["topics_json"] or "[]"))
                    parties = json.loads(str(r["parties_json"] or "[]"))
                    summary_items.append({
                        **anc,
                        "kind": "summary",
                        "badge": "15m Summary",
                        "speaker": ", ".join(str(p) for p in parties[:3]),
                        "snippet": " · ".join(str(t) for t in topics)[:280],
                        "zoom": 2,
                    })

            # 3) Room Notes & Smart Action Events + 4) Tagged Participants
            if k_filter in {"all", "people"}:
                wh_e = ["LOWER(summary_text || ' ' || party_names_json) LIKE ? ESCAPE '\\'" for _ in like_patterns]
                args_e: list[Any] = list(like_patterns)
                if cam_norm:
                    wh_e.append("camera_id = ?")
                    args_e.append(cam_norm)
                if min_ms:
                    wh_e.append("start_ms >= ?")
                    args_e.append(min_ms)
                if max_ms:
                    wh_e.append("start_ms < ?")
                    args_e.append(max_ms)
                for r in conn.execute(
                    f"SELECT camera_id, start_ms, kind, summary_text FROM timeline_events "
                    f"WHERE {' AND '.join(wh_e)} ORDER BY (CASE WHEN kind = 'note' THEN 0 ELSE 1 END), start_ms DESC LIMIT ?",
                    (*args_e, max_items if k_filter == "people" else max(15, max_items // 2)),
                ).fetchall():
                    anc = _anchor_fields(str(r["camera_id"]), int(r["start_ms"]))
                    ev_kind = str(r["kind"] or "event")
                    people_items.append({
                        **anc,
                        "kind": "note" if ev_kind == "note" else "action",
                        "badge": "Consent / Note" if ev_kind == "note" else ev_kind.capitalize(),
                        "speaker": "",
                        "snippet": str(r["summary_text"] or "")[:280],
                        "zoom": 3,
                    })

                wh_p = ["LOWER(display_name || ' ' || role_note) LIKE ? ESCAPE '\\'" for _ in like_patterns]
                args_p: list[Any] = list(like_patterns)
                if cam_norm:
                    wh_p.append("(camera_id = ? OR camera_id = '*')")
                    args_p.append(cam_norm)
                for r in conn.execute(
                    f"SELECT camera_id, start_ms, created_ms, display_name, role_note FROM party_aliases "
                    f"WHERE {' AND '.join(wh_p)} ORDER BY created_ms DESC LIMIT ?",
                    (*args_p, max_items if k_filter == "people" else 20),
                ).fetchall():
                    ts_ref = int(r["start_ms"]) if int(r["start_ms"] or 0) > 0 else int(r["created_ms"] or now_ms())
                    if (min_ms and ts_ref < min_ms) or (max_ms and ts_ref >= max_ms):
                        continue
                    cid_val = str(r["camera_id"] or "")
                    anc = _anchor_fields(cid_val if cid_val != "*" else (cam_norm or "ALL"), ts_ref)
                    role = f" ({r['role_note']})" if r["role_note"] else ""
                    people_items.append({
                        **anc,
                        "kind": "party",
                        "badge": "Participant",
                        "speaker": str(r["display_name"]),
                        "snippet": f"Tagged participant: {r['display_name']}{role}",
                        "zoom": 2,
                    })

        people_items.sort(key=lambda x: (x["kind"] not in {"note", "party"}, -int(x["timestamp_ms"])))
        if k_filter == "speech":
            trimmed = speech_items[:max_items]
        elif k_filter == "summary":
            trimmed = summary_items[:max_items]
        elif k_filter == "people":
            trimmed = people_items[:max_items]
        else:
            # Reserve balanced slots so heavy speech activity never starves consent notes, participants, or summaries
            p_quota = min(len(people_items), max(8, max_items // 4))
            s_quota = min(len(summary_items), max(8, max_items // 4))
            sp_quota = max(0, max_items - p_quota - s_quota)
            chosen = speech_items[:sp_quota] + summary_items[:s_quota] + people_items[:p_quota]
            if len(chosen) < max_items:
                rem = max_items - len(chosen)
                extras = speech_items[sp_quota:] + summary_items[s_quota:] + people_items[p_quota:]
                chosen.extend(extras[:rem])
            chosen.sort(key=lambda x: (x["kind"] != "speech", -int(x["timestamp_ms"])))
            trimmed = chosen[:max_items]
        return {"ok": True, "query": raw_q, "kind": k_filter, "count": len(trimmed), "results": trimmed}


# ---------------------------------------------------------------------------
# Camera Discovery (Live Keystone Status + Cameras with Transcripts/Actions)
# ---------------------------------------------------------------------------

def _friendly_camera_fallback(cid: str, raw_name: str = "") -> str:
    cleaned = re.sub(r"^\[P\d+\]\s*", "", (raw_name or "").strip())
    if cleaned and cleaned.upper() != cid.upper() and cleaned.upper() != f"CAMERA {cid.upper()}":
        return cleaned
    if re.fullmatch(r"[0-9A-F]{12}", cid.upper()):
        mac = ":".join(cid.upper()[i : i + 2] for i in range(0, 12, 2))
        return f"Camera {mac}"
    return f"Camera {cid}"


def discover_cameras(
    store: InterviewStore,
    *,
    status_url: str = "http://127.0.0.1:8088/api/status",
    timeout: float = 2.5,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    default_lang = store.get_setting("default_summary_lang", "en")

    with contextlib.closing(store._connect()) as conn:
        tr_counts = {
            str(r["camera_id"]): int(r["cnt"])
            for r in conn.execute("SELECT camera_id, COUNT(*) AS cnt FROM transcript_segments GROUP BY camera_id").fetchall()
        }
        ev_counts = {
            str(r["camera_id"]): int(r["cnt"])
            for r in conn.execute("SELECT camera_id, COUNT(*) AS cnt FROM timeline_events GROUP BY camera_id").fetchall()
        }
        seen_names = {
            str(r["camera_id"]): str(r["camera_name"] or "")
            for r in conn.execute(
                "SELECT camera_id, MAX(camera_name) AS camera_name FROM timeline_events GROUP BY camera_id"
            ).fetchall()
        }

    for room in store.list_rooms():
        cid = room["camera_id"]
        clean_rname = _friendly_camera_fallback(cid, room["room_name"])
        by_id[cid] = {
            "camera_id": cid,
            "protect_camera_id": str(room.get("protect_camera_id") or ""),
            "live_name": clean_rname,
            "room_name": clean_rname,
            "enabled": bool(room["enabled"]),
            "summary_lang": room["summary_lang"],
            "consent_notice": room["consent_notice"],
            "online": False,
            "transcript_count": tr_counts.get(cid, 0),
            "event_count": ev_counts.get(cid, 0),
        }

    try:
        req = urllib.request.Request(status_url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        cams = (payload.get("aiport") or {}).get("pairedCameras") or []
        name_map = payload.get("cameraNames") if isinstance(payload.get("cameraNames"), dict) else {}
        for cam in cams:
            if not isinstance(cam, dict):
                continue
            cid = store.resolve_canonical_camera_id(str(cam.get("deviceId") or cam.get("id") or ""))
            if not cid or cid == "UNKNOWN":
                continue
            raw_live = str(cam.get("name") or "").strip() or str(name_map.get(cid) or "").strip()
            live_name = _friendly_camera_fallback(cid, raw_live)
            frames = int(cam.get("framesAnalyzed") or 0)
            online = bool(cam.get("relayRunning") or frames > 0)
            if cid in by_id:
                by_id[cid]["live_name"] = live_name
                by_id[cid]["online"] = online
            else:
                by_id[cid] = {
                    "camera_id": cid,
                    "protect_camera_id": "",
                    "live_name": live_name,
                    "room_name": live_name,
                    "enabled": tr_counts.get(cid, 0) > 0,
                    "summary_lang": default_lang,
                    "consent_notice": "",
                    "online": online,
                    "transcript_count": tr_counts.get(cid, 0),
                    "event_count": ev_counts.get(cid, 0),
                }
    except Exception:
        pass

    for cid in sorted(set(tr_counts) | set(ev_counts)):
        if cid and cid != "UNKNOWN" and cid not in by_id:
            nm = _friendly_camera_fallback(cid, seen_names.get(cid, ""))
            by_id[cid] = {
                "camera_id": cid,
                "protect_camera_id": "",
                "live_name": nm,
                "room_name": nm,
                "enabled": tr_counts.get(cid, 0) > 0,
                "summary_lang": default_lang,
                "consent_notice": "",
                "online": True,
                "transcript_count": tr_counts.get(cid, 0),
                "event_count": ev_counts.get(cid, 0),
            }

    return sorted(
        by_id.values(),
        key=lambda x: (not x["enabled"], -int(x["transcript_count"]), -int(x["event_count"]), x["room_name"], x["camera_id"]),
    )


def lookup_room_name(store: InterviewStore, camera_id: str, cams_cache: list[dict[str, Any]] | None = None) -> str:
    cid = store.resolve_canonical_camera_id(camera_id)
    room = store.get_room(cid)
    if room and room.get("room_name"):
        return str(room["room_name"])
    for c in (cams_cache or []):
        if c["camera_id"] == cid:
            return str(c["room_name"])
    return f"Camera {cid}"


# ---------------------------------------------------------------------------
# Time Helpers & Local Ollama Qwen3.5 Client
# ---------------------------------------------------------------------------

def _local_dt(ms: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(ms / 1000.0).astimezone()


def fmt_clock(ms: int, *, with_seconds: bool = False) -> str:
    return _local_dt(ms).strftime("%H:%M:%S" if with_seconds else "%H:%M")


def fmt_datetime(ms: int) -> str:
    return _local_dt(ms).strftime("%Y-%m-%d %H:%M:%S %Z")


def parse_user_datetime(value: str, *, default_date: str = "") -> int:
    s = (value or "").strip()
    if not s:
        raise ValueError("Timestamp cannot be empty")
    if s.isdigit() and len(s) >= 10:
        iv = int(s)
        return iv if iv > 10_000_000_000 else iv * 1000
    if default_date and re.match(r"^\d{1,2}:\d{2}(?::\d{2})?$", s):
        s = f"{default_date} {s}"
    s_norm = s.replace("T", " ")
    local_tz = dt.datetime.now().astimezone().tzinfo
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            parsed = dt.datetime.strptime(s_norm, fmt).replace(tzinfo=local_tz)
            return int(parsed.timestamp() * 1000)
        except ValueError:
            continue
    parsed_iso = dt.datetime.fromisoformat(s)
    if parsed_iso.tzinfo is None:
        parsed_iso = parsed_iso.replace(tzinfo=local_tz)
    return int(parsed_iso.timestamp() * 1000)


def day_bounds_ms(date_str: str) -> tuple[int, int]:
    local_tz = dt.datetime.now().astimezone().tzinfo
    day = dt.datetime.strptime(date_str.strip(), "%Y-%m-%d").replace(tzinfo=local_tz)
    start = int(day.timestamp() * 1000)
    end = int((day + dt.timedelta(days=1)).timestamp() * 1000) - 1
    return start, end


def build_aligned_slots(start_ms: int, end_ms: int, slot_minutes: int) -> list[tuple[int, int]]:
    if end_ms <= start_ms:
        return [(start_ms, start_ms + 1000)]
    if slot_minutes <= 0:
        return [(start_ms, end_ms)]
    step_ms = slot_minutes * 60_000
    cursor_ms = floor_slot_ms(start_ms, step_ms)
    out: list[tuple[int, int]] = []
    while cursor_ms <= end_ms:
        out.append((cursor_ms, cursor_ms + step_ms - 1))
        cursor_ms += step_ms
    return out


def detect_ollama_settings(keystone_dir: Path) -> tuple[str, str]:
    base_url = os.environ.get("KEYSTONE_INTERVIEW_OLLAMA_URL", "").strip() or "http://127.0.0.1:11434"
    model = os.environ.get("KEYSTONE_INTERVIEW_OLLAMA_MODEL", "").strip() or "qwen3.5:9b"
    cfg_path = keystone_dir / "config.yaml"
    if cfg_path.is_file():
        try:
            in_vision = False
            for raw in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = raw.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if not raw.startswith((" ", "\t")):
                    in_vision = stripped.startswith("vision:")
                    continue
                if in_vision:
                    k, sep, val = stripped.partition(":")
                    if not sep:
                        continue
                    v_clean = val.split("#", 1)[0].strip().strip("'\"")
                    if k.strip() == "base_url" and v_clean.startswith("http"):
                        base_url = v_clean.rstrip("/")
                    elif k.strip() in {"ollama_model", "model"} and v_clean:
                        model = v_clean
        except OSError:
            pass
    return base_url, model


def _language_instruction(summary_lang: str) -> str:
    if summary_lang == "zh-HK":
        return "Write every summary field in clear, professional Traditional Chinese."
    if summary_lang == "bilingual":
        return (
            "Write every summary field BILINGUALLY in both English AND Traditional Chinese "
            "separated by ' / ' (format: '<English summary> / <Traditional Chinese summary>')."
        )
    return (
        "Regardless of which spoken language(s) appear in the raw transcript (auto-detected across 100+ languages), "
        "translate and write every 15-minute, 1-hour, and executive summary field in clear, professional English."
    )


def default_ollama_chat(
    prompt: str,
    *,
    system_prompt: str,
    base_url: str,
    model: str,
    timeout: float = 45.0,
) -> str | None:
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "options": {
            "temperature": 0.15,
            "num_predict": 800,
        },
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = (body.get("message") or {}).get("content")
        if isinstance(msg, str) and msg.strip():
            cleaned = re.sub(r"<think>.*?</think>", "", msg, flags=re.DOTALL).strip()
            return cleaned or None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        LOG.debug("Ollama summary call unavailable (%s); using deterministic fallback", exc)
    return None


def _extract_json_object(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def _resolve_parties_for_slot(
    events: list[dict[str, Any]],
    aliases: list[dict[str, Any]],
    explicit_parties: list[str],
    b_start: int,
    b_end: int,
) -> list[str]:
    alias_map: dict[str, str] = {}
    session_parties: list[str] = list(explicit_parties)
    for al in aliases:
        al_s = int(al.get("start_ms") or 0)
        al_e = int(al.get("end_ms") or 0)
        overlaps = (al_s == 0 or al_s <= b_end) and (al_e == 0 or al_e >= b_start)
        if not overlaps:
            continue
        disp = str(al.get("display_name") or "").strip()
        role = str(al.get("role_note") or "").strip()
        full = f"{disp} ({role})" if (disp and role and role not in disp) else disp
        tag = str(al.get("face_or_tag") or "").strip()
        if tag:
            alias_map[tag.lower()] = full
        elif full and full not in session_parties:
            session_parties.append(full)

    found: list[str] = list(session_parties)
    saw_person = False
    for ev in events:
        try:
            pnames = json.loads(str(ev.get("party_names_json") or "[]"))
        except ValueError:
            pnames = []
        for p in pnames:
            ps = str(p).strip()
            if not ps:
                continue
            mapped = alias_map.get(ps.lower(), ps)
            if mapped not in found:
                found.append(mapped)
        try:
            tags = json.loads(str(ev.get("tags_json") or "[]"))
        except ValueError:
            tags = []
        if "person" in tags or ev.get("kind") in {"enter", "leave", "action_caption", "face_match"}:
            saw_person = True

    if not found and saw_person:
        found.append("Unidentified Party (Person Present)")
    return found


def _deterministic_slot_summary(
    actions: list[str],
    transcripts: list[dict[str, Any]],
    summary_lang: str,
) -> tuple[str, list[str]]:
    if not transcripts and not actions:
        return ("No activity recorded.", [])
    action_summary = "; ".join(actions[:4]) if actions else "Active room session"
    if not transcripts:
        return action_summary, ["Visual room occupancy recorded (no audible conversation)."]

    topics: list[str] = []
    for t in transcripts[:4]:
        lang_code = str(t.get("language") or "").strip().upper()
        prefix = f"[{lang_code}] " if lang_code and lang_code != "EN" else ""
        for sent in re.split(r"(?<=[.!?。！？])\s+", str(t["text"]).strip()):
            clean = sent.strip()
            if clean:
                topics.append(f"{prefix}{clean[:200]}")
            if len(topics) >= 4:
                break
        if len(topics) >= 4:
            break
    if not topics:
        topics = [str(transcripts[0]["text"])[:200]]
    return action_summary, topics


# ---------------------------------------------------------------------------
# Hierarchical Tier 1 (15-Minute Summary) & Tier 2 (1-Hour from 15-Minute)
# ---------------------------------------------------------------------------

def ensure_15m_summary(
    store: InterviewStore,
    *,
    camera_id: str,
    slot_start_ms: int,
    summary_lang: str,
    room_name: str = "",
    explicit_parties: list[str] | None = None,
    force: bool = False,
    llm_fn: Callable[..., str | None] | None = None,
) -> dict[str, Any] | None:
    """Compute (or return cached) 15-minute summary for one camera if the slot has transcripts or actions."""
    cid = store.resolve_canonical_camera_id(camera_id)
    aligned_start = floor_slot_ms(slot_start_ms, SLOT_15M_MS)
    aligned_end = aligned_start + SLOT_15M_MS - 1
    rname = room_name or lookup_room_name(store, cid)

    events, transcripts, aliases = store.query_window(cid, aligned_start, aligned_end)
    if not events and not transcripts:
        return None

    exp_parties = [p.strip() for p in (explicit_parties or []) if p and p.strip()]
    parties = _resolve_parties_for_slot(events, aliases, exp_parties, aligned_start, aligned_end)

    sig_payload = json.dumps({
        "tr": [(int(t["id"]), int(t["start_ms"]), str(t["text"])) for t in transcripts],
        "ev": [(int(e["id"]), int(e["start_ms"]), str(e["summary_text"])) for e in events],
        "parties": parties,
    }, ensure_ascii=False, sort_keys=True)
    source_hash = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:24]

    if not force and not exp_parties:
        cached = store.get_15m_summary(cid, aligned_start, summary_lang)
        if cached is not None and cached.get("source_hash") == source_hash:
            return {
                "camera_id": cid,
                "room_name": rname,
                "start_ms": aligned_start,
                "end_ms": aligned_end,
                "slot_label": f"{fmt_clock(aligned_start)} – {fmt_clock(aligned_end + 1)}",
                "parties": json.loads(str(cached.get("parties_json") or "[]")),
                "action_events": json.loads(str(cached.get("action_events_json") or "[]")),
                "actions_summary": str(cached.get("actions_summary") or ""),
                "topics": json.loads(str(cached.get("topics_json") or "[]")),
                "transcript_count": len(transcripts),
                "source_hash": source_hash,
                "transcripts": _format_transcript_rows(transcripts),
            }

    action_lines: list[str] = []
    for e in events:
        stamp = fmt_clock(int(e["start_ms"]), with_seconds=True)
        desc = str(e.get("summary_text") or e.get("kind") or "").strip()
        if desc:
            line = f"[{stamp}] {desc}"
            if line not in action_lines:
                action_lines.append(line)

    actions_summary, topics = _deterministic_slot_summary(action_lines, transcripts, summary_lang)
    chat_fn = llm_fn if llm_fn is not None else default_ollama_chat
    base_url, model = detect_ollama_settings(store.paths.keystone_dir)

    if transcripts:
        sys_prompt = (
            "You are an accurate, objective interview-room compliance & management analyst summarizing a 15-minute window. "
            "NEVER invent dialogue, names, or topics not present in the observations and verbatim transcript below. "
            "If the transcript is empty, explicitly state that no audible conversation was recorded. "
            f"{_language_instruction(summary_lang)} "
            'Respond ONLY with valid JSON matching: {"actions_summary": "...", "topics": ["...", "..."]}'
        )
        trans_lines = [
            f"[{fmt_clock(int(t['start_ms']), with_seconds=True)}] "
            f"{'(' + str(t['language']) + ') ' if t.get('language') else ''}"
            f"{str(t['speaker_label']) + ': ' if t.get('speaker_label') else ''}{t['text']}"
            for t in transcripts
        ]
        slot_prompt = (
            f"Room: {rname} ({cid})\n"
            f"15-Minute Window: {fmt_datetime(aligned_start)} to {fmt_datetime(aligned_end)}\n"
            f"Parties Present: {', '.join(parties) if parties else 'None identified'}\n"
            f"Observed Actions ({len(action_lines)}):\n"
            + ("\n".join(action_lines[:30]) if action_lines else "(none)")
            + f"\n\nVerbatim Transcript ({len(trans_lines)} segments):\n"
            + ("\n".join(trans_lines)[:6000] if trans_lines else "(no audible speech recorded)")
        )
        parsed = _extract_json_object(
            chat_fn(slot_prompt, system_prompt=sys_prompt, base_url=base_url, model=model)
        )
        if parsed:
            if isinstance(parsed.get("actions_summary"), str) and parsed["actions_summary"].strip():
                actions_summary = parsed["actions_summary"].strip()
            if isinstance(parsed.get("topics"), list):
                clean_t = [str(x).strip() for x in parsed["topics"] if str(x).strip()]
                if clean_t:
                    topics = clean_t

    if not exp_parties:
        store.save_15m_summary({
            "camera_id": cid,
            "slot_start_ms": aligned_start,
            "slot_end_ms": aligned_end,
            "summary_lang": summary_lang,
            "room_name": rname,
            "parties": parties,
            "actions_summary": actions_summary,
            "topics": topics,
            "action_events": action_lines,
            "transcript_count": len(transcripts),
            "event_count": len(events),
            "source_hash": source_hash,
            "updated_ms": now_ms(),
        })

    return {
        "camera_id": cid,
        "room_name": rname,
        "start_ms": aligned_start,
        "end_ms": aligned_end,
        "slot_label": f"{fmt_clock(aligned_start)} – {fmt_clock(aligned_end + 1)}",
        "parties": parties,
        "action_events": action_lines,
        "actions_summary": actions_summary,
        "topics": topics,
        "transcript_count": len(transcripts),
        "source_hash": source_hash,
        "transcripts": _format_transcript_rows(transcripts),
    }


def ensure_1h_summary_from_15m(
    store: InterviewStore,
    *,
    camera_id: str,
    hour_start_ms: int,
    summary_lang: str,
    room_name: str = "",
    explicit_parties: list[str] | None = None,
    force: bool = False,
    llm_fn: Callable[..., str | None] | None = None,
) -> dict[str, Any] | None:
    """Synthesize (or return cached) 1-hour summary DIRECTLY from that hour's four 15-minute summaries."""
    cid = store.resolve_canonical_camera_id(camera_id)
    h_start = floor_slot_ms(hour_start_ms, SLOT_1H_MS)
    h_end = h_start + SLOT_1H_MS - 1
    rname = room_name or lookup_room_name(store, cid)
    exp_parties = [p.strip() for p in (explicit_parties or []) if p and p.strip()]

    # Step 1: Ensure each of the four 15-minute sub-slots in this hour is up to date
    sub_15m: list[dict[str, Any]] = []
    for sub_idx in range(4):
        s15_start = h_start + sub_idx * SLOT_15M_MS
        res_15 = ensure_15m_summary(
            store,
            camera_id=cid,
            slot_start_ms=s15_start,
            summary_lang=summary_lang,
            room_name=rname,
            explicit_parties=exp_parties,
            force=force,
            llm_fn=llm_fn,
        )
        if res_15 is not None:
            sub_15m.append(res_15)

    if not sub_15m:
        return None

    combined_parties: list[str] = []
    combined_actions: list[str] = []
    combined_transcripts: list[dict[str, Any]] = []
    combined_topics_fallback: list[str] = []
    for s15 in sub_15m:
        for p in s15["parties"]:
            if p not in combined_parties:
                combined_parties.append(p)
        for act in s15["action_events"]:
            if act not in combined_actions:
                combined_actions.append(act)
        combined_transcripts.extend(s15["transcripts"])
        for top in s15["topics"]:
            tagged = f"[{s15['slot_label']}] {top}"
            if tagged not in combined_topics_fallback:
                combined_topics_fallback.append(tagged)

    hash_input = "|".join(f"{s['start_ms']}:{s['source_hash']}" for s in sub_15m)
    source_15m_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:24]

    if not force and not exp_parties:
        cached_1h = store.get_1h_summary(cid, h_start, summary_lang)
        if cached_1h is not None and cached_1h.get("source_15m_hash") == source_15m_hash:
            return {
                "camera_id": cid,
                "room_name": rname,
                "start_ms": h_start,
                "end_ms": h_end,
                "slot_label": f"{fmt_clock(h_start)} – {fmt_clock(h_end + 1)}",
                "parties": json.loads(str(cached_1h.get("parties_json") or "[]")),
                "action_events": combined_actions,
                "actions_summary": str(cached_1h.get("actions_summary") or ""),
                "topics": json.loads(str(cached_1h.get("topics_json") or "[]")),
                "active_15m_slots": len(sub_15m),
                "sub_15m_summaries": [
                    {"slot_label": s["slot_label"], "actions_summary": s["actions_summary"], "topics": s["topics"]}
                    for s in sub_15m
                ],
                "transcript_count": len(combined_transcripts),
                "transcripts": combined_transcripts,
            }

    # Step 2: Synthesize the 1-Hour Summary ONLY from the 15-Minute Summaries (never re-reading raw transcripts!)
    actions_summary = " | ".join(f"[{s['slot_label']}] {s['actions_summary']}" for s in sub_15m if s.get("actions_summary"))
    topics = combined_topics_fallback

    if len(sub_15m) == 1:
        # Single active 15m slot inside the hour: inherit its already-synthesized summary directly (0 extra LLM calls!)
        actions_summary = sub_15m[0]["actions_summary"]
        topics = list(sub_15m[0]["topics"])
    elif combined_transcripts:
        chat_fn = llm_fn if llm_fn is not None else default_ollama_chat
        base_url, model = detect_ollama_settings(store.paths.keystone_dir)
        sys_prompt = (
            "You synthesize a 1-Hour Management Summary strictly by rolling up the provided 15-Minute Summaries "
            "from that hour. Merge repeated points, preserve who attended and what topics/decisions were discussed, "
            "and NEVER invent facts outside the 15-minute summaries. "
            f"{_language_instruction(summary_lang)} "
            'Respond ONLY with valid JSON matching: {"actions_summary": "...", "topics": ["...", "..."]}'
        )
        blocks_text = "\n\n".join(
            f"15-Min Slot [{s['slot_label']}]:\n"
            f"  Parties: {', '.join(s['parties']) or 'None'}\n"
            f"  Actions: {s['actions_summary']}\n"
            f"  Topics: {'; '.join(s['topics'])}"
            for s in sub_15m
        )
        prompt_1h = (
            f"Room: {rname} ({cid})\n"
            f"1-Hour Window: {fmt_datetime(h_start)} to {fmt_datetime(h_end)}\n"
            f"Active 15-Minute Summaries ({len(sub_15m)}/4):\n{blocks_text}"
        )
        parsed = _extract_json_object(
            chat_fn(prompt_1h, system_prompt=sys_prompt, base_url=base_url, model=model)
        )
        if parsed:
            if isinstance(parsed.get("actions_summary"), str) and parsed["actions_summary"].strip():
                actions_summary = parsed["actions_summary"].strip()
            if isinstance(parsed.get("topics"), list):
                clean_t = [str(x).strip() for x in parsed["topics"] if str(x).strip()]
                if clean_t:
                    topics = clean_t

    if not exp_parties:
        store.save_1h_summary({
            "camera_id": cid,
            "hour_start_ms": h_start,
            "hour_end_ms": h_end,
            "summary_lang": summary_lang,
            "room_name": rname,
            "parties": combined_parties,
            "actions_summary": actions_summary,
            "topics": topics,
            "active_15m_slots": len(sub_15m),
            "transcript_count": len(combined_transcripts),
            "source_15m_hash": source_15m_hash,
            "updated_ms": now_ms(),
        })

    return {
        "camera_id": cid,
        "room_name": rname,
        "start_ms": h_start,
        "end_ms": h_end,
        "slot_label": f"{fmt_clock(h_start)} – {fmt_clock(h_end + 1)}",
        "parties": combined_parties,
        "action_events": combined_actions,
        "actions_summary": actions_summary,
        "topics": topics,
        "active_15m_slots": len(sub_15m),
        "sub_15m_summaries": [
            {"slot_label": s["slot_label"], "actions_summary": s["actions_summary"], "topics": s["topics"]}
            for s in sub_15m
        ],
        "transcript_count": len(combined_transcripts),
        "transcripts": combined_transcripts,
    }


def _format_transcript_rows(transcripts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "start_ms": int(t["start_ms"]),
            "end_ms": int(t["end_ms"]),
            "clock": fmt_clock(int(t["start_ms"]), with_seconds=True),
            "speaker": str(t.get("speaker_label") or ""),
            "language": str(t.get("language") or ""),
            "text": str(t["text"]),
        }
        for t in transcripts
    ]


def run_periodic_rollups(
    store: InterviewStore,
    *,
    lookback_hours: int = 24,
    up_to_ms: int | None = None,
    summary_lang: str | None = None,
    llm_fn: Callable[..., str | None] | None = None,
) -> dict[str, int]:
    """Process all completed 15-minute summaries and completed 1-hour (from 15m) summaries."""
    cur_ms = int(up_to_ms if up_to_ms is not None else now_ms())
    lang = summary_lang or store.get_setting("default_summary_lang", "en")
    if lang not in SUMMARY_LANGUAGES:
        lang = "en"

    last_closed_15m_start = floor_slot_ms(cur_ms, SLOT_15M_MS) - SLOT_15M_MS
    window_start = floor_slot_ms(cur_ms - max(1, lookback_hours) * SLOT_1H_MS, SLOT_1H_MS)
    cams_info = discover_cameras(store)
    active_cids = store.active_cameras_in_window(window_start, cur_ms)

    built_15m = 0
    built_1h = 0

    for cid in active_cids:
        rname = lookup_room_name(store, cid, cams_info)
        room = store.get_room(cid)
        cam_lang = (room or {}).get("summary_lang") or lang
        if cam_lang not in SUMMARY_LANGUAGES:
            cam_lang = lang

        # 1. Summarize every completed 15-minute window that had activity
        cursor_15 = window_start
        while cursor_15 <= last_closed_15m_start:
            res15 = ensure_15m_summary(
                store,
                camera_id=cid,
                slot_start_ms=cursor_15,
                summary_lang=cam_lang,
                room_name=rname,
                llm_fn=llm_fn,
            )
            if res15 is not None:
                built_15m += 1
            cursor_15 += SLOT_15M_MS

        # 2. Summarize every completed 1-hour window directly from its 15-minute summaries
        last_closed_1h_start = floor_slot_ms(cur_ms, SLOT_1H_MS) - SLOT_1H_MS
        cursor_1h = window_start
        while cursor_1h <= last_closed_1h_start:
            res1h = ensure_1h_summary_from_15m(
                store,
                camera_id=cid,
                hour_start_ms=cursor_1h,
                summary_lang=cam_lang,
                room_name=rname,
                llm_fn=llm_fn,
            )
            if res1h is not None:
                built_1h += 1
            cursor_1h += SLOT_1H_MS

    return {"cameras": len(active_cids), "slots_15m": built_15m, "slots_1h": built_1h}


def synthesize_camera_buckets(
    store: InterviewStore,
    *,
    camera_id: str,
    room_name: str,
    start_ms: int,
    end_ms: int,
    bucket_minutes: int,
    summary_lang: str,
    explicit_parties: list[str] | None = None,
    llm_fn: Callable[..., str | None] | None = None,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Assemble 15-min, 1-hour (built from 15m!), or single-session report buckets for one camera."""
    cid = store.resolve_canonical_camera_id(camera_id)
    exp_parties = [p.strip() for p in (explicit_parties or []) if p and p.strip()]
    buckets: list[dict[str, Any]] = []
    all_parties: list[str] = list(exp_parties)

    if bucket_minutes == 15:
        for s_start, _ in build_aligned_slots(start_ms, end_ms, 15):
            b = ensure_15m_summary(
                store,
                camera_id=cid,
                slot_start_ms=s_start,
                summary_lang=summary_lang,
                room_name=room_name,
                explicit_parties=exp_parties,
                llm_fn=llm_fn,
            )
            if b is not None:
                buckets.append(b)
    elif bucket_minutes == 60:
        for h_start, _ in build_aligned_slots(start_ms, end_ms, 60):
            b = ensure_1h_summary_from_15m(
                store,
                camera_id=cid,
                hour_start_ms=h_start,
                summary_lang=summary_lang,
                room_name=room_name,
                explicit_parties=exp_parties,
                llm_fn=llm_fn,
            )
            if b is not None:
                buckets.append(b)
    else:
        # bucket_minutes == 0 (Unified ad-hoc session rolled up from the overlapping 15-minute summaries!)
        sub_15m: list[dict[str, Any]] = []
        for s_start, _ in build_aligned_slots(start_ms, end_ms, 15):
            b15 = ensure_15m_summary(
                store,
                camera_id=cid,
                slot_start_ms=s_start,
                summary_lang=summary_lang,
                room_name=room_name,
                explicit_parties=exp_parties,
                llm_fn=llm_fn,
            )
            if b15 is not None:
                sub_15m.append(b15)
        if sub_15m:
            events, transcripts, aliases = store.query_window(cid, start_ms, end_ms)
            parties = _resolve_parties_for_slot(events, aliases, exp_parties, start_ms, end_ms)
            actions = [a for s in sub_15m for a in s["action_events"]]
            topics = [f"[{s['slot_label']}] {t}" for s in sub_15m for t in s["topics"]]
            buckets.append({
                "camera_id": cid,
                "room_name": room_name,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "slot_label": f"{fmt_clock(start_ms)} – {fmt_clock(end_ms)}",
                "parties": parties,
                "action_events": actions,
                "actions_summary": " | ".join(s["actions_summary"] for s in sub_15m if s.get("actions_summary")),
                "topics": topics,
                "transcript_count": len(transcripts),
                "transcripts": _format_transcript_rows(transcripts),
            })

    for b in buckets:
        for p in b.get("parties") or []:
            if p not in all_parties:
                all_parties.append(p)

    if not buckets:
        exec_sum = f"No room occupancy, physical actions, or conversations were recorded in {room_name} during this period."
        return [], all_parties, exec_sum

    # Executive summary rolls up from the 1-hour summaries (built from 15m summaries)
    hourly_for_exec: list[dict[str, Any]] = (
        buckets if bucket_minutes == 60 else [
            h for h_s, _ in build_aligned_slots(start_ms, end_ms, 60)
            if (h := ensure_1h_summary_from_15m(
                store, camera_id=cid, hour_start_ms=h_s, summary_lang=summary_lang,
                room_name=room_name, explicit_parties=exp_parties, llm_fn=llm_fn
            )) is not None
        ]
    )
    rollup_source = hourly_for_exec or buckets
    total_segs = sum(int(b["transcript_count"]) for b in buckets)
    bullet_lines: list[str] = []
    for b in rollup_source[:6]:
        for raw_t in (b.get("topics") or [])[:3]:
            stripped = re.sub(r"^\[[0-9]{2}:[0-9]{2}\s*[–-]\s*[0-9]{2}:[0-9]{2}\]\s*", "", str(raw_t)).strip()
            entry = f"• {b['slot_label']} — {stripped}"
            if entry not in bullet_lines:
                bullet_lines.append(entry)
    det_exec = (
        f"{room_name} · {len(buckets)} active window{'s' if len(buckets) != 1 else ''} · "
        f"{total_segs} speech segment{'s' if total_segs != 1 else ''} · "
        f"Participants: {', '.join(all_parties) if all_parties else 'None tagged'}\n"
        + "\n".join(bullet_lines[:8])
    ).strip()
    chat_fn = llm_fn if llm_fn is not None else default_ollama_chat
    base_url, model = detect_ollama_settings(store.paths.keystone_dir)
    exec_sys = (
        "You write concise executive management summaries for consented interview rooms by rolling up the hourly summaries. "
        "State clearly: (1) which parties visited and during which time windows, "
        "(2) main topics discussed and key outcomes, and (3) notable physical actions. "
        "Stay 100% faithful to the summaries below. "
        f"{_language_instruction(summary_lang)}"
    )
    rollup_input = "\n".join(
        f"- {b['slot_label']} | Parties: {', '.join(b['parties']) or 'N/A'} | "
        f"Actions: {b['actions_summary']} | Topics: {'; '.join(b['topics'])}"
        for b in rollup_source
    )
    llm_exec = chat_fn(
        f"Room: {room_name} ({cid})\nPeriod: {fmt_datetime(start_ms)} to {fmt_datetime(end_ms)}\nHourly Rollups:\n{rollup_input[:6000]}",
        system_prompt=exec_sys,
        base_url=base_url,
        model=model,
    )
    exec_summary = llm_exec.strip() if llm_exec and llm_exec.strip() else det_exec
    return buckets, all_parties, exec_summary


# ---------------------------------------------------------------------------
# Exporters: SRT, Verbatim TXT, Markdown & Printable HTML / Save-as-PDF
# ---------------------------------------------------------------------------

def _fmt_srt_ts(offset_ms: int) -> str:
    clamped = max(0, int(offset_ms))
    hrs, rem = divmod(clamped, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def render_srt(transcripts: list[dict[str, Any]], *, clip_origin_ms: int) -> str:
    lines: list[str] = []
    idx = 1
    for seg in transcripts:
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        s_rel = max(0, int(seg["start_ms"]) - clip_origin_ms)
        e_rel = max(s_rel + 1200, int(seg["end_ms"]) - clip_origin_ms)
        spk = str(seg.get("speaker") or seg.get("speaker_label") or "").strip()
        prefix = f"[{spk}] " if spk else ""
        lines.append(f"{idx}\n{_fmt_srt_ts(s_rel)} --> {_fmt_srt_ts(e_rel)}\n{prefix}{txt}\n")
        idx += 1
    return "\n".join(lines)


def render_transcript_txt(
    *,
    title: str,
    room_name: str,
    consent_notice: str,
    start_ms: int,
    end_ms: int,
    parties: list[str],
    buckets: list[dict[str, Any]],
) -> str:
    out = [
        "=" * 78,
        title,
        f"Room: {room_name}",
        f"Period: {fmt_datetime(start_ms)} -> {fmt_datetime(end_ms)}",
        f"Parties: {', '.join(parties) if parties else 'N/A'}",
        "-" * 78,
        consent_notice or DEFAULT_CONSENT_NOTICE,
        "=" * 78,
        "",
    ]
    for b in buckets:
        out.append(f"### [{b['slot_label']}] ({b['room_name']})")
        if b.get("parties"):
            out.append(f"Parties: {', '.join(b['parties'])}")
        if b.get("actions_summary"):
            out.append(f"Actions: {b['actions_summary']}")
        for top in b.get("topics") or []:
            out.append(f"  * {top}")
        out.append("")
        for seg in b.get("transcripts") or []:
            lang = f" ({seg['language']})" if seg.get("language") else ""
            spk = f" {seg['speaker']}:" if seg.get("speaker") else ""
            out.append(f"  [{seg['clock']}]{lang}{spk} {seg['text']}")
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def render_report_markdown(report: dict[str, Any], *, consent_notice: str) -> str:
    b_min = int(report["bucket_minutes"])
    gran = (
        "15-Minute Summaries" if b_min == 15
        else "1-Hour Summaries (Rolled Up from 15-Minute Summaries)" if b_min == 60
        else "Unified Session Window (Rolled Up from 15-Minute Summaries)"
    )
    lines = [
        f"# {report['title']}",
        "",
        f"> {consent_notice or DEFAULT_CONSENT_NOTICE}",
        "",
        f"- **Room / Camera:** {report.get('room_name') or report['camera_id']} (`{report['camera_id']}`)",
        f"- **Time Range:** {fmt_datetime(int(report['start_ms']))} → {fmt_datetime(int(report['end_ms']))}",
        f"- **Granularity:** {gran}",
        f"- **Parties Observed / Tagged:** {', '.join(report.get('parties') or []) or 'None recorded'}",
        "",
        "## Executive Summary",
        "",
        report.get("executive_summary") or "(none)",
        "",
        "## Timeline Breakdown & Verbatim Transcript",
        "",
    ]
    for b in report.get("buckets") or []:
        lines.append(f"### {b['slot_label']} — {b.get('room_name') or b['camera_id']}")
        lines.append(f"- **Parties Present:** {', '.join(b.get('parties') or []) or 'N/A'}")
        lines.append(f"- **Physical Actions:** {b.get('actions_summary') or 'None'}")
        lines.append("- **Topics Discussed:**")
        for top in b.get("topics") or []:
            lines.append(f"  - {top}")
        if b.get("sub_15m_summaries"):
            lines.append("- **Underlying 15-Minute Summaries:**")
            for s15 in b["sub_15m_summaries"]:
                lines.append(f"  - `{s15['slot_label']}`: {'; '.join(s15.get('topics') or [])}")
        if b.get("transcripts"):
            lines.append("")
            lines.append("#### Verbatim Transcript")
            for seg in b["transcripts"]:
                lang = f" `[{seg['language']}]`" if seg.get("language") else ""
                spk = f" **{seg['speaker']}**:" if seg.get("speaker") else ""
                lines.append(f"- `{seg['clock']}`{lang}{spk} {seg['text']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_report_html(
    report: dict[str, Any],
    *,
    consent_notice: str,
    participant_copy: bool = False,
    org_name: str = "",
) -> str:
    esc = html.escape
    b_min = int(report["bucket_minutes"])
    gran = "15-Minute Detail" if b_min == 15 else (
        "Hourly Overview (Synthesized from 15-Minute Summaries)" if b_min == 60
        else "Unified Session Record"
    )
    parties = report.get("parties") or []
    buckets = report.get("buckets") or []
    total_segs = sum(int(b.get("transcript_count") or 0) for b in buckets)
    canonical_transcript = [
        (str(s.get("clock") or ""), str(s.get("language") or ""), str(s.get("speaker") or ""), str(s.get("text") or ""))
        for b in buckets for s in (b.get("transcripts") or [])
    ]
    rec_digest = hashlib.sha256(
        json.dumps(
            {
                "id": report.get("report_id"),
                "start": report.get("start_ms"),
                "end": report.get("end_ms"),
                "parties": parties,
                "consent": consent_notice or DEFAULT_CONSENT_NOTICE,
                "transcript": canonical_transcript,
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:20].upper()
    compiled_ts = fmt_datetime(int(report.get("created_ms") or now_ms()))
    room_display = str(report.get("room_name") or report["camera_id"]).strip()
    cam_code = str(report["camera_id"]).strip()
    show_cam_code = (not room_display) or (room_display.upper() == f"CAMERA {cam_code.upper()}")

    slot_rows_html: list[str] = []
    cards_html: list[str] = []
    for idx, b in enumerate(buckets, start=1):
        p_badges = "".join(f'<span class="badge party">{esc(str(p))}</span>' for p in (b.get("parties") or [])) or '<span class="muted">—</span>'
        t_items = "".join(f"<li>{esc(str(t))}</li>" for t in (b.get("topics") or [])) or "<li>—</li>"
        a_items = "".join(
            f'<li class="{"sec-notes" if "Note:" in str(a) else ""}">{esc(str(a))}</li>'
            for a in (b.get("action_events") or [])
        )
        sub15_html = ""
        if b.get("sub_15m_summaries"):
            s15_items = "".join(
                f"<li><strong>{esc(str(s['slot_label']))}:</strong> {esc('; '.join(str(x) for x in (s.get('topics') or [])))}</li>"
                for s in b["sub_15m_summaries"]
            )
            sub15_html = f'<div class="sec-summaries" style="margin-bottom:10px"><h4>15-Minute Breakdown</h4><ul>{s15_items}</ul></div>'

        tr_rows = "".join(
            f'<div class="tr-line"><span class="tr-ts">{esc(str(s["clock"]))}</span>'
            + (f'<span class="tr-lang">{esc(str(s["language"]))}</span>' if s.get("language") else "")
            + (f'<strong class="tr-spk">{esc(str(s["speaker"]))}:</strong> ' if s.get("speaker") else "")
            + f'<span class="tr-txt">{esc(str(s["text"]))}</span></div>'
            for s in (b.get("transcripts") or [])
        )
        b_rname = str(b.get("room_name") or b["camera_id"])
        raw_act_sum = str(b.get("actions_summary") or "—")
        no_note_parts = [
            p.strip() for p in re.split(r"\s*[;|]\s*", raw_act_sum)
            if p.strip() and "Note:" not in p
        ]
        clean_act_sum = "; ".join(no_note_parts) if no_note_parts else "Active room session"
        slot_rows_html.append(
            f'<tr><td><a href="#slot-{idx}">{esc(str(b["slot_label"]))}</a></td>'
            f'<td>{esc(b_rname)}</td>'
            f"<td>{p_badges}</td>"
            f"<td><ul>{t_items}</ul></td>"
            f'<td class="num">{int(b.get("transcript_count") or 0)}</td></tr>'
        )
        cards_html.append(
            f'<section class="slot-card" id="slot-{idx}">'
            f'<div class="slot-head"><div><h3>{esc(str(b["slot_label"]))} · {esc(b_rname)}</h3>'
            f'<div class="slot-sub sec-actions">Room Activity: <span class="notes-shown">{esc(raw_act_sum)}</span><span class="notes-hidden">{esc(clean_act_sum)}</span></div></div>'
            f'<div class="slot-parties">{p_badges}</div></div>'
            f'<div class="slot-grid"><div class="sec-summaries"><h4>Key Points &amp; Topics Discussed (English)</h4><ul>{t_items}</ul></div>'
            + (f'<div class="sec-actions"><h4>Observed Room Activity</h4><ul class="act-list">{a_items}</ul></div>' if a_items else "")
            + "</div>"
            + sub15_html
            + (
                f'<details open class="tr-box sec-verbatim"><summary>Verbatim Speech Transcript ({int(b.get("transcript_count") or 0)} segments)</summary>'
                f'<div class="tr-body">{tr_rows}</div></details>'
                if tr_rows
                else '<div class="muted no-tr sec-verbatim">No audible conversation recorded in this window.</div>'
            )
            + "</section>"
        )

    sign_display = "block" if participant_copy else "none"
    sign_entries = list(parties) if parties else ["Party A — Name", "Party B — Name"]
    sign_cells = "".join(
        f'<div><div class="sign-line"></div><span>{esc(str(p))} · Signature &amp; Date</span></div>'
        for p in sign_entries
    )
    sign_html = f"""
    <section class="sign-box" id="sec-signatures" style="display:{sign_display}">
      <h3>Participant Copy &amp; Recording Acknowledgement</h3>
      <p class="muted">All attendees confirmed prior consent to recording upon entering the room. Video remains stored locally on the on-premises UniFi Protect NVR.</p>
      <div class="sign-grid">
        {sign_cells}
      </div>
    </section>
    """

    empty_html = (
        '<div class="empty-box">No occupied sessions or speech segments were recorded in this window.</div>'
        if not buckets else ""
    )
    masthead_html = f'<div class="masthead">{esc(org_name.strip())}</div>' if org_name.strip() else ""
    room_meta_val = f'{esc(room_display)} (<code>{esc(cam_code)}</code>)' if show_cam_code else esc(room_display)
    back_href = "/adhoc" if participant_copy else "/daily"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{esc(str(report["title"]))}</title>
<style>
  :root {{
    --ink: #1d1d1f; --muted: #5c5c61; --line: #d2d2d7; --bg: #f5f5f7;
    --card: #ffffff; --brand: #0062e0; --accent: #f2f6fc; --party-bg: #e5f0ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--ink);
    font: 14px/1.58 -apple-system, BlinkMacSystemFont, "SF Pro Text", "Noto Sans CJK HK", "PingFang HK", "Segoe UI", sans-serif;
  }}
  .preview-studio {{
    max-width: 1060px; margin: 0 auto 14px; background: rgba(255,255,255,0.86); backdrop-filter: saturate(180%) blur(18px);
    border: 1px solid var(--line); border-radius: 12px; padding: 12px 18px;
    display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
    box-shadow: 0 4px 16px rgba(0,0,0,0.05);
  }}
  .studio-toggles {{ display: flex; gap: 14px; flex-wrap: wrap; align-items: center; font-size: 13px; font-weight: 500; }}
  .studio-toggles label {{ display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }}
  .page {{
    max-width: 1060px; margin: 0 auto; background: var(--card); border: 1px solid var(--line);
    border-radius: 14px; padding: 34px 40px; box-shadow: 0 2px 12px rgba(0,0,0,0.04);
  }}
  .btn {{
    background: var(--brand); color: #fff; border: 0; border-radius: 8px; padding: 9px 16px;
    font-weight: 600; cursor: pointer; text-decoration: none; font-size: 13px;
  }}
  .btn:hover {{ filter: brightness(0.94); }}
  .masthead {{ font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--brand); margin-bottom: 4px; }}
  .consent {{ background: #fffbeb; border: 1px solid #fde68a; border-left: 4px solid #d97706; padding: 10px 14px; border-radius: 8px; font-size: 12.5px; margin-bottom: 20px; }}
  h1 {{ font-size: 23px; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 10px; color: var(--ink); }}
  h2 {{ font-size: 16.5px; font-weight: 600; margin: 22px 0 10px; color: var(--ink); }}
  .meta-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px;
    background: var(--accent); border: 1px solid #cfe0fc; border-radius: 10px; padding: 13px 16px; margin-bottom: 20px; font-size: 13px;
  }}
  .exec-box {{ border: 1px solid var(--line); border-radius: 10px; padding: 16px 20px; margin-bottom: 22px; background: #fff; white-space: pre-wrap; }}
  .exec-box h2 {{ margin: 0 0 8px; font-size: 15.5px; color: var(--brand); }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; font-size: 13px; }}
  th, td {{ border: 1px solid var(--line); padding: 9px 11px; vertical-align: top; text-align: left; }}
  th {{ background: #f5f5f7; font-weight: 600; }}
  td ul {{ margin: 0; padding-left: 18px; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{ display: inline-block; padding: 3px 9px; border-radius: 7px; font-size: 12px; font-weight: 600; margin: 2px 4px 2px 0; line-height: 1.35; }}
  .badge.party {{ background: var(--party-bg); color: #004bb5; }}
  td a {{ color: var(--brand); text-decoration: none; font-weight: 600; }}
  td a:hover {{ text-decoration: underline; }}
  .slot-card {{ border: 1px solid var(--line); border-radius: 10px; padding: 16px 20px; margin-bottom: 16px; break-inside: avoid; page-break-inside: avoid; }}
  .slot-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; border-bottom: 1px solid #ebebf0; padding-bottom: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
  .slot-head h3 {{ margin: 0; font-size: 16px; font-weight: 600; color: var(--ink); }}
  .slot-sub {{ color: var(--muted); font-size: 13px; margin-top: 3px; }}
  .slot-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin-bottom: 10px; }}
  .slot-grid h4 {{ margin: 0 0 6px; font-size: 13px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }}
  .slot-grid ul {{ margin: 0; padding-left: 18px; }}
  .act-list li {{ font-size: 13px; color: #3a3a3c; margin-bottom: 3px; }}
  .tr-box {{ background: #f9f9fb; border: 1px solid #e5e5ea; border-radius: 8px; padding: 9px 13px; }}
  .tr-box summary {{ cursor: pointer; font-weight: 600; font-size: 13px; color: var(--ink); }}
  .tr-body {{ margin-top: 9px; display: flex; flex-direction: column; gap: 6px; }}
  .tr-line {{ font-size: 13.5px; line-height: 1.52; }}
  .tr-ts {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); margin-right: 8px; font-variant-numeric: tabular-nums; }}
  .tr-lang {{ background: #e8f0fe; color: #004bb5; border-radius: 4px; padding: 1px 6px; font-size: 11px; font-weight: 600; margin-right: 6px; }}
  .tr-spk {{ color: var(--brand); }}
  .muted {{ color: var(--muted); }}
  .no-tr, .empty-box {{ padding: 10px; font-size: 13px; background: #f9f9fb; border-radius: 8px; }}
  .sign-box {{ margin-top: 30px; border-top: 1.5px solid var(--ink); padding-top: 18px; break-inside: avoid; page-break-inside: avoid; }}
  .sign-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 40px; margin-top: 36px; }}
  .sign-line {{ border-bottom: 1px solid var(--ink); height: 30px; margin-bottom: 6px; }}
  .prov-foot {{
    margin-top: 26px; padding-top: 12px; border-top: 1px solid #e5e5ea;
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-size: 11.5px; color: var(--muted);
  }}
  .notes-hidden {{ display: none; }}
  body.hide-summaries .sec-summaries {{ display: none !important; }}
  body.hide-verbatim .sec-verbatim {{ display: none !important; }}
  body.hide-actions .sec-actions {{ display: none !important; }}
  body.hide-notes .sec-notes, body.hide-notes .notes-shown {{ display: none !important; }}
  body.hide-notes .notes-hidden {{ display: inline !important; }}
  .extract-notice {{
    display: none; background: #eff6ff; border: 1px solid #bfdbfe; color: #1e40af;
    border-radius: 8px; padding: 8px 12px; font-size: 12.5px; font-weight: 600; margin-bottom: 14px;
  }}
  body.hide-verbatim .extract-notice, body.hide-summaries .extract-notice, body.hide-notes .extract-notice {{ display: block; }}
  @media print {{
    @page {{ size: A4; margin: 12mm; }}
    body {{ background: #fff; padding: 0; }}
    .page {{ border: 0; padding: 0; max-width: none; box-shadow: none; }}
    .no-print {{ display: none !important; }}
    td a {{ color: inherit; text-decoration: none; }}
  }}
</style>
</head>
<body>
<div class="preview-studio no-print">
  <div style="display:flex;align-items:center;gap:12px">
    <a href="{back_href}" class="btn" style="background:#e8ecf3;color:#1d1d1f">← Reports</a>
    <div>
      <strong>{esc("Participant Transcript Copy · Print Preview" if participant_copy else "Official Room Report · Print Preview")}</strong>
      <div class="muted" style="font-size:12px">Choose sections to include before printing or saving as PDF</div>
    </div>
  </div>
  <div class="studio-toggles">
    <label><input type="checkbox" id="tog-sum" checked/> Summaries</label>
    <label><input type="checkbox" id="tog-ver" checked/> Verbatim Transcript</label>
    <label><input type="checkbox" id="tog-act" checked/> Room Activity</label>
    <label><input type="checkbox" id="tog-not" checked/> Staff Notes</label>
    <label><input type="checkbox" id="tog-sig"{" checked" if participant_copy else ""}/> Signature Block</label>
    <button class="btn" type="button" onclick="window.print()">Print / Save PDF</button>
  </div>
</div>

<div class="page">
  <div class="consent">{esc(consent_notice or DEFAULT_CONSENT_NOTICE)}</div>
  <div class="extract-notice" id="extract-notice">Partial Extract — Selected sections omitted at print time.</div>
  {masthead_html}
  <h1>{esc(str(report["title"]))}</h1>
  <div class="meta-grid">
    <div><strong>Room:</strong><br/>{room_meta_val}</div>
    <div><strong>Session Window:</strong><br/>{esc(fmt_datetime(int(report["start_ms"])))}<br/>→ {esc(fmt_datetime(int(report["end_ms"])))}</div>
    <div><strong>Summary Mode:</strong><br/>{esc(gran)} ({len(buckets)} active slots, {total_segs} speech segments)</div>
    <div><strong>Participants:</strong><br/>{"".join(f'<span class="badge party">{esc(str(p))}</span>' for p in parties) or '<span class="muted">None tagged</span>'}</div>
  </div>

  <div class="exec-box sec-summaries"><h2>Executive Summary</h2>{esc(str(report.get("executive_summary") or ""))}</div>

  {('<div class="sec-summaries"><h2>Schedule Overview</h2><table><thead><tr><th>Time</th><th>Room</th><th>Participants</th><th>Topics Discussed</th><th>Speech</th></tr></thead><tbody>' + "".join(slot_rows_html) + "</tbody></table></div>") if slot_rows_html else ""}

  <h2>Session Details &amp; Verbatim Transcript</h2>
  {empty_html}
  {"".join(cards_html)}
  {sign_html}
  <footer class="prov-foot">
    <span>Generated 100% On-Premises by Keystone Local AI · Video Retained on Local UniFi Protect NVR</span>
    <span>Compiled: {esc(compiled_ts)} · ID: {esc(str(report.get("report_id") or ""))} · Content SHA-256: {rec_digest}</span>
  </footer>
</div>
<script>
(function() {{
  const map = [
    ["tog-sum", "hide-summaries"],
    ["tog-ver", "hide-verbatim"],
    ["tog-act", "hide-actions"],
    ["tog-not", "hide-notes"]
  ];
  for (const [id, cls] of map) {{
    const el = document.getElementById(id);
    if (el) el.addEventListener("change", () => document.body.classList.toggle(cls, !el.checked));
  }}
  const sigChk = document.getElementById("tog-sig");
  const sigBox = document.getElementById("sec-signatures");
  if (sigChk && sigBox) {{
    sigChk.addEventListener("change", () => {{ sigBox.style.display = sigChk.checked ? "block" : "none"; }});
  }}
  // Expand all <details class="tr-box"> automatically before printing so collapsed verbatim transcripts are never omitted in PDFs
  let closedBeforePrint = [];
  window.addEventListener("beforeprint", () => {{
    closedBeforePrint = [];
    if (document.body.classList.contains("hide-verbatim")) return;
    document.querySelectorAll("details.tr-box").forEach(d => {{
      if (!d.open) {{ closedBeforePrint.push(d); d.open = true; }}
    }});
  }});
  window.addEventListener("afterprint", () => {{
    closedBeforePrint.forEach(d => {{ d.open = false; }});
    closedBeforePrint = [];
  }});
  if (new URLSearchParams(window.location.search).get("print") === "1") {{
    window.addEventListener("load", () => setTimeout(() => window.print(), 250));
  }}
}})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# High-Level Daily & Ad-Hoc Report Orchestrators (Zero MP4 Duplication)
# ---------------------------------------------------------------------------

def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp_p = Path(tmp.name)
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
    tmp_p.replace(path)
    ensure_shared_permissions(path, is_dir=False)


def generate_daily_report(
    store: InterviewStore,
    *,
    date_str: str | None = None,
    bucket_minutes: int = 60,
    camera_id: str = "ALL",
    summary_lang: str | None = None,
    llm_fn: Callable[..., str | None] | None = None,
) -> dict[str, Any]:
    """Generate Daily Management Report (15-min summaries or 1-hour rollups built from 15-min summaries)."""
    if bucket_minutes not in (15, 60):
        raise ValueError("Daily report bucket_minutes must be 15 or 60")
    target_date = (date_str or dt.datetime.now().astimezone().strftime("%Y-%m-%d")).strip()
    start_ms, end_ms = day_bounds_ms(target_date)
    lang = summary_lang or store.get_setting("default_summary_lang", "en")
    if lang not in SUMMARY_LANGUAGES:
        lang = "en"

    cams = discover_cameras(store)
    if camera_id and camera_id.upper() != "ALL":
        cid = store.resolve_canonical_camera_id(camera_id)
        room = store.get_room(cid)
        rname = lookup_room_name(store, cid, cams)
        selected = [(cid, rname, (room or {}).get("consent_notice") or "")]
        scope_id, scope_name = cid, rname
    else:
        enabled_cams = [c for c in cams if c["enabled"]]
        pool = enabled_cams if enabled_cams else cams
        selected = [(c["camera_id"], c["room_name"], c.get("consent_notice") or "") for c in pool]
        scope_id, scope_name = "ALL", "All Cameras"

    combined_buckets: list[dict[str, Any]] = []
    combined_parties: list[str] = []
    exec_parts: list[str] = []
    notice_text = store.get_setting("default_consent_notice", DEFAULT_CONSENT_NOTICE)

    for cid, rname, c_notice in selected:
        if c_notice:
            notice_text = c_notice
        b_list, parties, exec_sum = synthesize_camera_buckets(
            store,
            camera_id=cid,
            room_name=rname,
            start_ms=start_ms,
            end_ms=end_ms,
            bucket_minutes=bucket_minutes,
            summary_lang=lang,
            llm_fn=llm_fn,
        )
        combined_buckets.extend(b_list)
        for p in parties:
            if p not in combined_parties:
                combined_parties.append(p)
        if b_list or len(selected) == 1:
            exec_parts.append(f"[{rname}] {exec_sum}")

    combined_buckets.sort(key=lambda b: (int(b["start_ms"]), str(b["room_name"])))
    exec_summary = (
        "\n\n".join(exec_parts)
        if exec_parts
        else f"No active interview sessions or transcripts recorded across {len(selected)} camera(s) on {target_date}."
    )

    report_id = f"daily-{target_date}-{safe_slug(scope_id.lower())}-{bucket_minutes}m"
    out_dir = store.paths.reports_dir / "daily" / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_shared_permissions(out_dir, is_dir=True)

    title = f"Daily Interview & Transcript Report ({target_date} · {bucket_minutes}-Min) — {scope_name}"
    record: dict[str, Any] = {
        "report_id": report_id,
        "report_kind": "daily",
        "report_date": target_date,
        "camera_id": scope_id,
        "room_name": scope_name,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "bucket_minutes": bucket_minutes,
        "summary_lang": lang,
        "title": title,
        "parties": combined_parties,
        "executive_summary": exec_summary,
        "buckets": combined_buckets,
        "created_ms": now_ms(),
    }

    html_p = out_dir / f"{report_id}.html"
    md_p = out_dir / f"{report_id}.md"
    json_p = out_dir / f"{report_id}.json"
    org_name = store.get_setting("org_name", "")
    _atomic_write(html_p, render_report_html(record, consent_notice=notice_text, participant_copy=False, org_name=org_name))
    _atomic_write(md_p, render_report_markdown(record, consent_notice=notice_text))
    _atomic_write(json_p, json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    iv_root = store.paths.interview_dir.resolve()
    record["html_rel_path"] = str(html_p.resolve().relative_to(iv_root))
    record["md_rel_path"] = str(md_p.resolve().relative_to(iv_root))
    record["json_rel_path"] = str(json_p.resolve().relative_to(iv_root))
    store.save_report(record)
    return record


def generate_adhoc_report(
    store: InterviewStore,
    *,
    camera_id: str,
    start_ms: int,
    end_ms: int,
    bucket_minutes: int = 15,
    summary_lang: str | None = None,
    title: str = "",
    explicit_parties: list[str] | None = None,
    llm_fn: Callable[..., str | None] | None = None,
) -> dict[str, Any]:
    """Generate Ad-Hoc Time-Range Report + Printable Participant Transcript Copy (HTML/PDF + TXT + SRT + ZIP)."""
    if end_ms <= start_ms:
        raise ValueError("End time must be after start time")
    if bucket_minutes not in VALID_BUCKETS:
        raise ValueError("bucket_minutes must be 15, 60, or 0 (single session)")
    cid = store.resolve_canonical_camera_id(camera_id)
    room = store.get_room(cid)
    cams = discover_cameras(store)
    rname = lookup_room_name(store, cid, cams)
    lang = summary_lang or (room or {}).get("summary_lang") or store.get_setting("default_summary_lang", "en")
    if lang not in SUMMARY_LANGUAGES:
        lang = "en"
    notice_text = (room or {}).get("consent_notice") or store.get_setting("default_consent_notice", DEFAULT_CONSENT_NOTICE)

    buckets, parties, exec_summary = synthesize_camera_buckets(
        store,
        camera_id=cid,
        room_name=rname,
        start_ms=start_ms,
        end_ms=end_ms,
        bucket_minutes=bucket_minutes,
        summary_lang=lang,
        explicit_parties=explicit_parties,
        llm_fn=llm_fn,
    )

    stamp_slug = _local_dt(start_ms).strftime("%Y%m%d-%H%M")
    report_id = f"adhoc-{safe_slug(cid.lower())}-{stamp_slug}-{secrets.token_hex(3)}"
    out_dir = store.paths.reports_dir / "adhoc" / report_id
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_shared_permissions(out_dir, is_dir=True)

    eff_title = (title or "").strip() or f"Interview Transcript & Action Record — {rname} ({_local_dt(start_ms).strftime('%Y-%m-%d %H:%M')}–{fmt_clock(end_ms)})"
    record: dict[str, Any] = {
        "report_id": report_id,
        "report_kind": "adhoc",
        "report_date": _local_dt(start_ms).strftime("%Y-%m-%d"),
        "camera_id": cid,
        "room_name": rname,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "bucket_minutes": bucket_minutes,
        "summary_lang": lang,
        "title": eff_title,
        "parties": parties,
        "executive_summary": exec_summary,
        "buckets": buckets,
        "created_ms": now_ms(),
    }

    _, all_trans, _ = store.query_window(cid, start_ms, end_ms)
    html_p = out_dir / "Interview-Record.html"
    md_p = out_dir / "Interview-Record.md"
    json_p = out_dir / "Interview-Record.json"
    txt_p = out_dir / "Transcript.txt"
    srt_p = out_dir / "Subtitles.srt"
    zip_p = out_dir / f"Participant-Transcript-Copy-{stamp_slug}.zip"

    org_name = store.get_setting("org_name", "")
    _atomic_write(html_p, render_report_html(record, consent_notice=notice_text, participant_copy=True, org_name=org_name))
    _atomic_write(md_p, render_report_markdown(record, consent_notice=notice_text))
    _atomic_write(
        txt_p,
        render_transcript_txt(
            title=eff_title,
            room_name=rname,
            consent_notice=notice_text,
            start_ms=start_ms,
            end_ms=end_ms,
            parties=parties,
            buckets=buckets,
        ),
    )
    _atomic_write(srt_p, render_srt(all_trans, clip_origin_ms=start_ms))
    _atomic_write(json_p, json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(html_p, arcname="Interview-Record.html")
        zf.write(txt_p, arcname="Transcript.txt")
        zf.write(srt_p, arcname="Subtitles.srt")
        zf.write(md_p, arcname="Interview-Record.md")
        zf.write(json_p, arcname="Interview-Record.json")
        sums_lines = []
        for fp, arc_nm in (
            (html_p, "Interview-Record.html"),
            (txt_p, "Transcript.txt"),
            (srt_p, "Subtitles.srt"),
            (md_p, "Interview-Record.md"),
            (json_p, "Interview-Record.json"),
        ):
            dg = hashlib.sha256(fp.read_bytes()).hexdigest()
            sums_lines.append(f"{dg}  {arc_nm}")
        zf.writestr("SHA256SUMS.txt", "\n".join(sums_lines) + "\n")
    ensure_shared_permissions(zip_p, is_dir=False)

    iv_root = store.paths.interview_dir.resolve()
    record["html_rel_path"] = str(html_p.resolve().relative_to(iv_root))
    record["md_rel_path"] = str(md_p.resolve().relative_to(iv_root))
    record["json_rel_path"] = str(json_p.resolve().relative_to(iv_root))
    record["txt_rel_path"] = str(txt_p.resolve().relative_to(iv_root))
    record["srt_rel_path"] = str(srt_p.resolve().relative_to(iv_root))
    record["zip_rel_path"] = str(zip_p.resolve().relative_to(iv_root))
    store.save_report(record)
    return record


# ---------------------------------------------------------------------------
# Per-Camera 3-Level Semantic Zoom Timeline (1h Default -> 15m -> Raw Script)
# ---------------------------------------------------------------------------

def list_available_dates(store: InterviewStore, *, limit: int = 14) -> list[dict[str, Any]]:
    """Return recent local calendar dates that have transcripts or timeline actions."""
    today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
    by_day: dict[str, dict[str, int]] = {today: {"speech": 0, "actions": 0}}
    with contextlib.closing(store._connect()) as conn:
        for r in conn.execute("SELECT start_ms FROM transcript_segments ORDER BY start_ms DESC LIMIT 5000").fetchall():
            d = _local_dt(int(r["start_ms"])).strftime("%Y-%m-%d")
            rec = by_day.setdefault(d, {"speech": 0, "actions": 0})
            rec["speech"] += 1
        for r in conn.execute("SELECT start_ms FROM timeline_events ORDER BY start_ms DESC LIMIT 5000").fetchall():
            d = _local_dt(int(r["start_ms"])).strftime("%Y-%m-%d")
            rec = by_day.setdefault(d, {"speech": 0, "actions": 0})
            rec["actions"] += 1

    ordered = sorted(by_day.items(), key=lambda kv: kv[0], reverse=True)[: max(1, int(limit))]
    return [{"date": d, "speech_count": v["speech"], "action_count": v["actions"]} for d, v in ordered]


def build_day_timeline_payload(
    store: InterviewStore,
    *,
    date_str: str | None = None,
    camera_id: str = "ALL",
    summary_lang: str | None = None,
    refresh_llm: bool = False,
    llm_fn: Callable[..., str | None] | None = None,
) -> dict[str, Any]:
    """Return 3-tier per-camera timeline data (1h summaries, 15m summaries, and raw script) for one day."""
    target_date = (date_str or dt.datetime.now().astimezone().strftime("%Y-%m-%d")).strip()
    day_start_ms, day_end_ms = day_bounds_ms(target_date)
    lang = summary_lang or store.get_setting("default_summary_lang", "en")
    if lang not in SUMMARY_LANGUAGES:
        lang = "en"

    cams = discover_cameras(store)
    if camera_id and camera_id.upper() != "ALL":
        cid_target = store.resolve_canonical_camera_id(camera_id)
        selected_cams = [c for c in cams if c["camera_id"] == cid_target]
        if not selected_cams:
            selected_cams = [{
                "camera_id": cid_target,
                "room_name": lookup_room_name(store, cid_target, cams),
                "enabled": True,
                "summary_lang": lang,
            }]
    else:
        selected_cams = [c for c in cams if c["enabled"]] or cams

    cameras_out: list[dict[str, Any]] = []
    for c in selected_cams:
        cid = str(c["camera_id"])
        rname = str(c["room_name"])
        cam_lang = lang
        events, transcripts, aliases = store.query_window(cid, day_start_ms, day_end_ms)

        if refresh_llm and (events or transcripts):
            for h_start, _ in build_aligned_slots(day_start_ms, day_end_ms, 60):
                ensure_1h_summary_from_15m(
                    store,
                    camera_id=cid,
                    hour_start_ms=h_start,
                    summary_lang=cam_lang,
                    room_name=rname,
                    llm_fn=llm_fn,
                )

        cached_15m = {
            int(r["slot_start_ms"]): r
            for r in store.list_15m_summaries(cid, day_start_ms, day_end_ms, cam_lang)
        }
        with contextlib.closing(store._connect()) as conn:
            cached_1h = {
                int(r["hour_start_ms"]): dict(r)
                for r in conn.execute(
                    "SELECT * FROM summaries_1h "
                    "WHERE camera_id = ? AND summary_lang = ? AND hour_end_ms >= ? AND hour_start_ms <= ? "
                    "ORDER BY hour_start_ms ASC",
                    (cid, cam_lang, day_start_ms, day_end_ms),
                ).fetchall()
            }

        def _quarter_idx(ts_ms: int) -> int:
            d = _local_dt(ts_ms)
            return max(0, min(95, d.hour * 4 + (d.minute // 15)))

        # Build Level 2: 15-Minute Summary Slots (using cached summaries_15m, plus instant live fallback for open slots)
        slots_15m_out: list[dict[str, Any]] = []
        slots_15m_by_hour: dict[int, list[dict[str, Any]]] = {}
        for q_idx, (s_start, s_end) in enumerate(build_aligned_slots(day_start_ms, day_end_ms, 15)):
            s_ev = [e for e in events if int(e["end_ms"]) >= s_start and int(e["start_ms"]) <= s_end]
            s_tr = [t for t in transcripts if int(t["end_ms"]) >= s_start and int(t["start_ms"]) <= s_end]
            c15 = cached_15m.get(s_start)
            if c15 is None and not s_ev and not s_tr:
                continue
            h_idx = q_idx // 4
            label = f"{fmt_clock(s_start)} – {fmt_clock(s_end + 1)}"
            if c15 is not None:
                parties = json.loads(str(c15.get("parties_json") or "[]"))
                actions_sum = str(c15.get("actions_summary") or "")
                topics = json.loads(str(c15.get("topics_json") or "[]"))
            else:
                parties = _resolve_parties_for_slot(s_ev, aliases, [], s_start, s_end)
                act_lines = [
                    f"[{fmt_clock(int(e['start_ms']), with_seconds=True)}] {str(e.get('summary_text') or e.get('kind') or '').strip()}"
                    for e in s_ev if str(e.get("summary_text") or e.get("kind") or "").strip()
                ]
                actions_sum, topics = _deterministic_slot_summary(act_lines, s_tr, cam_lang)

            item_15 = {
                "quarter_index": q_idx,
                "hour_index": h_idx,
                "start_ms": s_start,
                "end_ms": s_end,
                "slot_label": label,
                "parties": parties,
                "actions_summary": actions_sum,
                "topics": topics,
                "transcript_count": len(s_tr),
                "event_count": len(s_ev),
                "cached_ai": c15 is not None,
            }
            slots_15m_out.append(item_15)
            slots_15m_by_hour.setdefault(h_idx, []).append(item_15)

        # Build Level 1 (Default): 1-Hour Summary Slots (rolled up from 15-minute summaries!)
        hourly_out: list[dict[str, Any]] = []
        for h_idx, (h_start, h_end) in enumerate(build_aligned_slots(day_start_ms, day_end_ms, 60)):
            sub_15 = slots_15m_by_hour.get(h_idx, [])
            c1h = cached_1h.get(h_start)
            if c1h is None and not sub_15:
                continue
            label = f"{fmt_clock(h_start)} – {fmt_clock(h_end + 1)}"
            tr_cnt = sum(int(s["transcript_count"]) for s in sub_15)
            ev_cnt = sum(int(s["event_count"]) for s in sub_15)
            if c1h is not None:
                parties = json.loads(str(c1h.get("parties_json") or "[]"))
                actions_sum = str(c1h.get("actions_summary") or "")
                topics = json.loads(str(c1h.get("topics_json") or "[]"))
                active_q = int(c1h.get("active_15m_slots") or len(sub_15))
            else:
                parties = []
                for s in sub_15:
                    for p in s["parties"]:
                        if p not in parties:
                            parties.append(p)
                actions_sum = " | ".join(f"[{s['slot_label']}] {s['actions_summary']}" for s in sub_15 if s.get("actions_summary"))
                topics = [f"[{s['slot_label']}] {t}" for s in sub_15 for t in s["topics"]]
                active_q = len(sub_15)

            hourly_out.append({
                "hour_index": h_idx,
                "start_ms": h_start,
                "end_ms": h_end,
                "slot_label": label,
                "parties": parties,
                "actions_summary": actions_sum,
                "topics": topics,
                "active_15m_slots": active_q,
                "active_quarters": [int(s["quarter_index"]) for s in sub_15],
                "transcript_count": tr_cnt,
                "event_count": ev_cnt,
                "cached_ai": c1h is not None,
            })

        # Build Level 3 (Max Zoom): Chronological Raw Verbatim Script & Action Markers
        raw_script: list[dict[str, Any]] = []
        for t in transcripts:
            ts = int(t["start_ms"])
            q_i = _quarter_idx(ts)
            raw_script.append({
                "entry_type": "speech",
                "start_ms": ts,
                "end_ms": int(t["end_ms"]),
                "clock": fmt_clock(ts, with_seconds=True),
                "hour_index": q_i // 4,
                "quarter_index": q_i,
                "language": str(t.get("language") or ""),
                "speaker": str(t.get("speaker_label") or ""),
                "source": str(t.get("source") or ""),
                "text": str(t["text"]),
            })
        for e in events:
            ts = int(e["start_ms"])
            q_i = _quarter_idx(ts)
            try:
                pnames = json.loads(str(e.get("party_names_json") or "[]"))
            except ValueError:
                pnames = []
            raw_script.append({
                "entry_type": "action",
                "start_ms": ts,
                "end_ms": int(e["end_ms"]),
                "clock": fmt_clock(ts, with_seconds=True),
                "hour_index": q_i // 4,
                "quarter_index": q_i,
                "kind": str(e.get("kind") or "action"),
                "parties": pnames,
                "text": str(e.get("summary_text") or e.get("kind") or ""),
            })
        raw_script.sort(key=lambda x: (int(x["start_ms"]), 0 if x["entry_type"] == "action" else 1))

        cameras_out.append({
            "camera_id": cid,
            "room_name": rname,
            "day_speech_count": len(transcripts),
            "day_action_count": len(events),
            "hourly": hourly_out,
            "slots_15m": slots_15m_out,
            "raw_script": raw_script,
        })

    # Sort cameras so rooms with speech transcripts on this date appear right at the top, followed by action-active rooms
    cameras_out.sort(
        key=lambda x: (-int(x["day_speech_count"]), -int(x["day_action_count"]), str(x["room_name"]), str(x["camera_id"]))
    )

    return {
        "date": target_date,
        "day_start_ms": day_start_ms,
        "day_end_ms": day_end_ms,
        "summary_lang": lang,
        "available_dates": list_available_dates(store),
        "cameras": cameras_out,
    }
