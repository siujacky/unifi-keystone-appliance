#!/usr/bin/env python3
"""Consented Interview Room Recording, Per-Camera Action/Transcript DB & Report Engine.

Shared pure-Python 3.11+ library (zero third-party pip packages required) used by:
  - sitecustomize.py inside the keystone container (untruncated STT/action tap + lossless FLV->MP4 & 60s STT)
  - keystone-interview-portal (:8090 PIN-protected LAN Web Portal + daily 15m/1h scheduler + retention pruner)
  - keystone-interview-ctl    (headless CLI for daily/ad-hoc reports, participant copies, and room configuration)
"""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
from difflib import SequenceMatcher
import hashlib
import hmac
import html
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
import stat
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Callable

LOG = logging.getLogger("keystone.interview")

KEYSTONE_UID = 10001
KEYSTONE_GID = 10001
PBKDF2_ITERATIONS = 200_000

SUMMARY_LANGUAGES = ("bilingual", "en", "zh-HK")
VALID_BUCKETS = (15, 60, 0)  # 0 = single unified session window

DEFAULT_CONSENT_NOTICE = (
    "CONSENTED RECORDING NOTICE: All parties entering this interview room have agreed to audio and video "
    "recording for official record and participant copy purposes. / "
    "同意錄影錄音聲明：所有進入本會談室之人士均已同意進行錄影及錄音，以作正式紀錄及提供副本之用。"
)

_HALLUCINATION_PHRASES = frozenset({
    "",
    ".",
    "..",
    "...",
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
    recordings_dir: Path
    reports_dir: Path
    appliance_state_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("KEYSTONE_APPLIANCE_STATE", "/etc/keystone-appliance/appliance.json")
        )
    )

    def ensure_dirs(self) -> None:
        for d in (self.interview_dir, self.recordings_dir, self.reports_dir,
                  self.reports_dir / "daily", self.reports_dir / "adhoc"):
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
    # Store generated reports inside state/interview/reports so both container & host see identical paths,
    # and optionally symlink/expose <keystone_dir>/reports on the host.
    rep = iv / "reports"
    return InterviewPaths(
        keystone_dir=ks,
        state_dir=st,
        interview_dir=iv,
        db_path=iv / "interview_room.sqlite3",
        recordings_dir=iv / "recordings",
        reports_dir=rep,
    )


def _normalize_speech_text(text: str) -> str:
    collapsed = " ".join((text or "").strip().split())
    return collapsed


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
    """Thread-safe SQLite WAL store for Interview Room configurations, timelines, transcripts & reports."""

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
                    enabled INTEGER NOT NULL DEFAULT 0,
                    continuous_record INTEGER NOT NULL DEFAULT 1,
                    continuous_stt INTEGER NOT NULL DEFAULT 1,
                    summary_lang TEXT NOT NULL DEFAULT 'bilingual',
                    consent_notice TEXT NOT NULL DEFAULT '',
                    retention_days INTEGER NOT NULL DEFAULT 14,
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
                    source TEXT NOT NULL DEFAULT 'continuous',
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

                CREATE TABLE IF NOT EXISTS recording_segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    rel_path TEXT NOT NULL UNIQUE,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    has_audio INTEGER NOT NULL DEFAULT 1
                );
                CREATE INDEX IF NOT EXISTS idx_rec_cam_window
                    ON recording_segments (camera_id, start_ms, end_ms);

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
                    mp4_rel_path TEXT NOT NULL DEFAULT '',
                    zip_rel_path TEXT NOT NULL DEFAULT '',
                    created_ms INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reports_kind_date
                    ON generated_reports (report_kind, report_date, created_ms DESC);
                """
            )
            defaults = {
                "daily_report_time": "23:55",
                "daily_auto_enabled": "1",
                "default_summary_lang": "bilingual",
                "default_retention_days": "14",
                "min_free_disk_pct": "15",
                "default_consent_notice": DEFAULT_CONSENT_NOTICE,
                "portal_lan_enabled": "1",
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

    # ------------------------------------------------------------------
    # Interview Room Configuration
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
            row = conn.execute("SELECT * FROM interview_rooms WHERE camera_id = ?", (cid,)).fetchone()
        return dict(row) if row is not None else None

    def upsert_room(
        self,
        camera_id: str,
        *,
        room_name: str | None = None,
        enabled: bool | None = None,
        continuous_record: bool | None = None,
        continuous_stt: bool | None = None,
        summary_lang: str | None = None,
        consent_notice: str | None = None,
        retention_days: int | None = None,
    ) -> dict[str, Any]:
        cid = normalize_camera_id(camera_id)
        existing = self.get_room(cid) or {}
        st = self.get_settings()
        eff_name = (room_name if room_name is not None else existing.get("room_name") or f"Room {cid}").strip() or f"Room {cid}"
        eff_enabled = int(bool(enabled)) if enabled is not None else int(existing.get("enabled", 0))
        eff_rec = int(bool(continuous_record)) if continuous_record is not None else int(existing.get("continuous_record", 1))
        eff_stt = int(bool(continuous_stt)) if continuous_stt is not None else int(existing.get("continuous_stt", 1))
        lang = (summary_lang if summary_lang is not None else existing.get("summary_lang") or st.get("default_summary_lang") or "bilingual")
        if lang not in SUMMARY_LANGUAGES:
            lang = "bilingual"
        notice = consent_notice if consent_notice is not None else str(existing.get("consent_notice") or "")
        ret = int(retention_days) if retention_days is not None else int(existing.get("retention_days") or st.get("default_retention_days") or 14)
        ret = max(1, min(3650, ret))
        ts = now_ms()
        with contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO interview_rooms (
                    camera_id, room_name, enabled, continuous_record, continuous_stt,
                    summary_lang, consent_notice, retention_days, updated_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(camera_id) DO UPDATE SET
                    room_name = excluded.room_name,
                    enabled = excluded.enabled,
                    continuous_record = excluded.continuous_record,
                    continuous_stt = excluded.continuous_stt,
                    summary_lang = excluded.summary_lang,
                    consent_notice = excluded.consent_notice,
                    retention_days = excluded.retention_days,
                    updated_ms = excluded.updated_ms
                """,
                (cid, eff_name, eff_enabled, eff_rec, eff_stt, lang, notice, ret, ts),
            )
        self._touch_db_perms()
        return self.get_room(cid) or {}

    # ------------------------------------------------------------------
    # Timeline Actions, Transcripts, Party Aliases & Recording Segments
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
        cid = normalize_camera_id(camera_id)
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
            row_id = int(cur.lastrowid or 0)
        return row_id

    def add_transcript_segments(
        self,
        camera_id: str,
        segments: list[dict[str, Any]],
        *,
        source: str = "continuous",
        default_language: str = "",
        event_id: str = "",
    ) -> int:
        cid = normalize_camera_id(camera_id)
        if not segments:
            return 0
        inserted = 0
        ev_id = (event_id or "").strip()
        with contextlib.closing(self._connect()) as conn, conn:
            for seg in segments:
                txt = _normalize_speech_text(str(seg.get("text") or ""))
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
        cid = "*" if (camera_id or "").strip() == "*" else normalize_camera_id(camera_id)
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
                cid = normalize_camera_id(camera_id)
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

    def register_recording_segment(
        self,
        *,
        camera_id: str,
        start_ms: int,
        end_ms: int,
        file_path: Path,
        has_audio: bool = True,
    ) -> int:
        cid = normalize_camera_id(camera_id)
        resolved = file_path.resolve()
        iv_root = self.paths.interview_dir.resolve()
        rel = str(resolved.relative_to(iv_root))
        sz = resolved.stat().st_size if resolved.is_file() else 0
        ensure_shared_permissions(resolved, is_dir=False)
        with contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                INSERT INTO recording_segments (camera_id, start_ms, end_ms, rel_path, size_bytes, has_audio)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(rel_path) DO UPDATE SET
                    end_ms = excluded.end_ms,
                    size_bytes = excluded.size_bytes,
                    has_audio = excluded.has_audio
                """,
                (cid, int(start_ms), max(int(start_ms), int(end_ms)), rel, int(sz), int(bool(has_audio))),
            )
            return int(cur.lastrowid or 0)

    def query_window(
        self,
        camera_id: str,
        start_ms: int,
        end_ms: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        cid = normalize_camera_id(camera_id)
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
            recordings = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM recording_segments WHERE camera_id = ? AND end_ms >= ? AND start_ms <= ? ORDER BY start_ms ASC",
                    (cid, s_ms, e_ms),
                ).fetchall()
            ]
        return events, transcripts, aliases, recordings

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
                    srt_rel_path, txt_rel_path, mp4_rel_path, zip_rel_path, created_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    mp4_rel_path = excluded.mp4_rel_path,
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
                    record.get("mp4_rel_path", ""),
                    record.get("zip_rel_path", ""),
                    int(record.get("created_ms") or now_ms()),
                ),
            )
        self._touch_db_perms()

    def enforce_retention(self) -> dict[str, int]:
        """Prune expired recording segments by room retention_days and free-disk safety floor."""
        st = self.get_settings()
        default_days = max(1, int(st.get("default_retention_days") or 14))
        min_free_pct = max(2, min(80, int(st.get("min_free_disk_pct") or 15)))
        rooms = {r["camera_id"]: max(1, int(r.get("retention_days") or default_days)) for r in self.list_rooms()}
        current_ms = now_ms()
        pruned_age = 0
        pruned_space = 0

        with contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute("SELECT id, camera_id, end_ms, rel_path FROM recording_segments ORDER BY start_ms ASC").fetchall()
            kept: list[sqlite3.Row] = []
            for r in rows:
                days = rooms.get(str(r["camera_id"]), default_days)
                cutoff_ms = current_ms - days * 86_400_000
                fpath = self.paths.interview_dir / str(r["rel_path"])
                if int(r["end_ms"]) < cutoff_ms or not fpath.is_file():
                    with contextlib.suppress(OSError):
                        fpath.unlink(missing_ok=True)
                    conn.execute("DELETE FROM recording_segments WHERE id = ?", (int(r["id"]),))
                    pruned_age += 1
                else:
                    kept.append(r)

            for r in kept:
                try:
                    usage = shutil.disk_usage(self.paths.recordings_dir)
                    free_pct = (usage.free * 100.0 / usage.total) if usage.total else 100.0
                except OSError:
                    break
                if free_pct >= min_free_pct:
                    break
                fpath = self.paths.interview_dir / str(r["rel_path"])
                with contextlib.suppress(OSError):
                    fpath.unlink(missing_ok=True)
                conn.execute("DELETE FROM recording_segments WHERE id = ?", (int(r["id"]),))
                pruned_space += 1

        return {"pruned_age": pruned_age, "pruned_space": pruned_space}


# ---------------------------------------------------------------------------
# Camera Discovery (Live Keystone Status + Stored Rooms)
# ---------------------------------------------------------------------------

def discover_cameras(
    store: InterviewStore,
    *,
    status_url: str = "http://127.0.0.1:8088/api/status",
    timeout: float = 2.5,
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for room in store.list_rooms():
        cid = room["camera_id"]
        by_id[cid] = {
            "camera_id": cid,
            "live_name": room["room_name"],
            "room_name": room["room_name"],
            "enabled": bool(room["enabled"]),
            "continuous_record": bool(room["continuous_record"]),
            "continuous_stt": bool(room["continuous_stt"]),
            "summary_lang": room["summary_lang"],
            "consent_notice": room["consent_notice"],
            "retention_days": int(room["retention_days"]),
            "online": False,
            "frames_analyzed": 0,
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
            cid = normalize_camera_id(str(cam.get("deviceId") or cam.get("id") or ""))
            if not cid or cid == "UNKNOWN":
                continue
            live_name = (
                str(cam.get("name") or "").strip()
                or str(name_map.get(cid) or "").strip()
                or f"Camera {cid}"
            )
            frames = int(cam.get("framesAnalyzed") or 0)
            online = bool(cam.get("relayRunning") or frames > 0)
            if cid in by_id:
                by_id[cid]["live_name"] = live_name
                by_id[cid]["online"] = online
                by_id[cid]["frames_analyzed"] = frames
            else:
                by_id[cid] = {
                    "camera_id": cid,
                    "live_name": live_name,
                    "room_name": live_name,
                    "enabled": False,
                    "continuous_record": True,
                    "continuous_stt": True,
                    "summary_lang": store.get_setting("default_summary_lang", "bilingual"),
                    "consent_notice": "",
                    "retention_days": int(store.get_setting("default_retention_days", "14") or 14),
                    "online": online,
                    "frames_analyzed": frames,
                }
    except Exception:
        pass

    with contextlib.closing(store._connect()) as conn:
        seen_rows = conn.execute(
            "SELECT DISTINCT camera_id, camera_name FROM timeline_events "
            "UNION SELECT DISTINCT camera_id, '' AS camera_name FROM transcript_segments"
        ).fetchall()
    for r in seen_rows:
        cid = normalize_camera_id(str(r["camera_id"] or ""))
        if cid and cid != "UNKNOWN" and cid not in by_id:
            nm = str(r["camera_name"] or "").strip() or f"Camera {cid}"
            by_id[cid] = {
                "camera_id": cid,
                "live_name": nm,
                "room_name": nm,
                "enabled": False,
                "continuous_record": True,
                "continuous_stt": True,
                "summary_lang": store.get_setting("default_summary_lang", "bilingual"),
                "consent_notice": "",
                "retention_days": int(store.get_setting("default_retention_days", "14") or 14),
                "online": False,
                "frames_analyzed": 0,
            }

    return sorted(by_id.values(), key=lambda x: (not x["enabled"], not x["online"], x["room_name"], x["camera_id"]))


# ---------------------------------------------------------------------------
# Time Formatting, Bucketing & Local Ollama Qwen3.5 Topic Synthesizer
# ---------------------------------------------------------------------------

def _local_dt(ms: int) -> dt.datetime:
    return dt.datetime.fromtimestamp(ms / 1000.0).astimezone()


def fmt_clock(ms: int, *, with_seconds: bool = False) -> str:
    d = _local_dt(ms)
    return d.strftime("%H:%M:%S" if with_seconds else "%H:%M")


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


def build_time_buckets(start_ms: int, end_ms: int, bucket_minutes: int) -> list[tuple[int, int]]:
    if end_ms <= start_ms:
        return [(start_ms, start_ms + 1000)]
    if bucket_minutes <= 0:
        return [(start_ms, end_ms)]
    step_ms = bucket_minutes * 60_000
    local_tz = dt.datetime.now().astimezone().tzinfo
    d0 = _local_dt(start_ms)
    aligned_minute = (d0.minute // bucket_minutes) * bucket_minutes if bucket_minutes < 60 else 0
    cursor_dt = d0.replace(minute=aligned_minute, second=0, microsecond=0, tzinfo=local_tz)
    cursor_ms = int(cursor_dt.timestamp() * 1000)
    out: list[tuple[int, int]] = []
    while cursor_ms < end_ms:
        b_start = max(start_ms, cursor_ms)
        b_end = min(end_ms, cursor_ms + step_ms - 1)
        if b_end >= b_start:
            out.append((b_start, b_end))
        cursor_ms += step_ms
    return out


def detect_ollama_settings(keystone_dir: Path) -> tuple[str, str]:
    """Read Ollama base_url & model from Keystone config.yaml when available."""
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
    if summary_lang == "en":
        return "Write every summary field in clear, professional English."
    if summary_lang == "zh-HK":
        return "請使用清晰專業的繁體中文（香港／商務書面語）撰寫所有摘要內容。"
    return (
        "Write every summary field BILINGUALLY in both English AND Traditional Chinese (繁體中文) "
        "separated by ' / ' (format: '<English summary> / <繁體中文摘要>')."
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
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        msg = (body.get("message") or {}).get("content")
        if isinstance(msg, str) and msg.strip():
            # Strip any residual <think>...</think> blocks if an older Ollama version ignored think=False
            cleaned = re.sub(r"<think>.*?</think>", "", msg, flags=re.DOTALL).strip()
            return cleaned or None
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        LOG.debug("Ollama summary call unavailable (%s); using deterministic summary fallback", exc)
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
        found.append("Unidentified Party (Person Present / 在場訪客)")
    return found


def _deterministic_slot_summary(
    parties: list[str],
    actions: list[str],
    transcripts: list[dict[str, Any]],
    summary_lang: str,
) -> tuple[str, list[str]]:
    if not transcripts and not actions:
        return ("No activity recorded.", [])
    action_summary = "; ".join(actions[:4]) if actions else (
        "會議進行中" if summary_lang == "zh-HK"
        else "Active room session" if summary_lang == "en"
        else "Active room session / 會談進行中"
    )
    if not transcripts:
        if summary_lang == "zh-HK":
            topics = ["未錄得清晰語音對話（僅偵測到人員在場／動作）。"]
        elif summary_lang == "en":
            topics = ["No audible speech recorded during this slot (visual occupancy/actions only)."]
        else:
            topics = ["No audible speech recorded (visual occupancy only) / 未錄得語音對話（僅有畫面動作紀錄）。"]
        return action_summary, topics

    langs = sorted({str(t.get("language") or "auto") for t in transcripts if t.get("language")})
    full_text = " ".join(str(t["text"]) for t in transcripts)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?。！？])\s+", full_text) if s.strip()]
    excerpts = sentences[:3] if sentences else [full_text[:220]]
    lang_badge = f" [{', '.join(langs)}]" if langs else ""
    if summary_lang == "zh-HK":
        topics = [f"錄得 {len(transcripts)} 段對話{lang_badge}：{ex[:180]}" for ex in excerpts]
    elif summary_lang == "en":
        topics = [f"Recorded {len(transcripts)} speech segment(s){lang_badge}: {ex[:180]}" for ex in excerpts]
    else:
        topics = [f"Speech ({len(transcripts)} segs{lang_badge}) / 對話摘要: {ex[:180]}" for ex in excerpts]
    return action_summary, topics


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
    """Build 15-min, 1-hour, or single-session buckets + executive summary for one camera."""
    cid = normalize_camera_id(camera_id)
    events, transcripts, aliases, _ = store.query_window(cid, start_ms, end_ms)
    base_url, model = detect_ollama_settings(store.paths.keystone_dir)
    chat_fn = llm_fn if llm_fn is not None else default_ollama_chat
    exp_parties = [p.strip() for p in (explicit_parties or []) if p and p.strip()]

    raw_slots = build_time_buckets(start_ms, end_ms, bucket_minutes)
    buckets: list[dict[str, Any]] = []
    all_parties: list[str] = list(exp_parties)

    sys_prompt = (
        "You are an accurate, objective executive interview-room compliance & management analyst. "
        "NEVER invent dialogue, names, or topics that do not appear in the provided observations and verbatim transcript. "
        "If the transcript is empty, explicitly state that no audible conversation was recorded. "
        f"{_language_instruction(summary_lang)} "
        'Respond ONLY with valid JSON matching: {"actions_summary": "...", "topics": ["...", "..."]}'
    )

    for b_start, b_end in raw_slots:
        b_events = [e for e in events if int(e["end_ms"]) >= b_start and int(e["start_ms"]) <= b_end]
        b_trans = [t for t in transcripts if int(t["end_ms"]) >= b_start and int(t["start_ms"]) <= b_end]
        if not b_events and not b_trans and bucket_minutes > 0:
            continue  # Skip completely empty idle slots in daily/bucketed schedules

        parties = _resolve_parties_for_slot(b_events, aliases, exp_parties, b_start, b_end)
        for p in parties:
            if p not in all_parties:
                all_parties.append(p)

        action_lines: list[str] = []
        for e in b_events:
            stamp = fmt_clock(int(e["start_ms"]), with_seconds=True)
            desc = str(e.get("summary_text") or e.get("kind") or "").strip()
            if desc:
                line = f"[{stamp}] {desc}"
                if line not in action_lines:
                    action_lines.append(line)

        det_action, det_topics = _deterministic_slot_summary(parties, action_lines, b_trans, summary_lang)
        actions_summary = det_action
        topics = det_topics

        if b_trans or len(action_lines) >= 2:
            trans_lines = [
                f"[{fmt_clock(int(t['start_ms']), with_seconds=True)}] "
                f"{'(' + str(t['language']) + ') ' if t.get('language') else ''}"
                f"{str(t['speaker_label']) + ': ' if t.get('speaker_label') else ''}{t['text']}"
                for t in b_trans
            ]
            slot_prompt = (
                f"Room: {room_name} ({cid})\n"
                f"Window: {fmt_datetime(b_start)} to {fmt_datetime(b_end)}\n"
                f"Parties Present: {', '.join(parties) if parties else 'None identified'}\n"
                f"Visual / Physical Actions ({len(action_lines)}):\n"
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
                raw_topics = parsed.get("topics")
                if isinstance(raw_topics, list):
                    clean_t = [str(x).strip() for x in raw_topics if str(x).strip()]
                    if clean_t:
                        topics = clean_t

        buckets.append({
            "camera_id": cid,
            "room_name": room_name,
            "start_ms": b_start,
            "end_ms": b_end,
            "slot_label": f"{fmt_clock(b_start)} – {fmt_clock(b_end)}",
            "parties": parties,
            "action_events": action_lines,
            "actions_summary": actions_summary,
            "topics": topics,
            "transcript_count": len(b_trans),
            "transcripts": [
                {
                    "start_ms": int(t["start_ms"]),
                    "end_ms": int(t["end_ms"]),
                    "clock": fmt_clock(int(t["start_ms"]), with_seconds=True),
                    "speaker": str(t.get("speaker_label") or ""),
                    "language": str(t.get("language") or ""),
                    "text": str(t["text"]),
                }
                for t in b_trans
            ],
        })

    if not buckets:
        if summary_lang == "zh-HK":
            exec_sum = f"{room_name} 於指定時段內未有訪客進入或對話紀錄。"
        elif summary_lang == "en":
            exec_sum = f"No room occupancy, physical actions, or conversations were recorded in {room_name} during this period."
        else:
            exec_sum = (
                f"No occupancy or conversations recorded in {room_name} during this period. / "
                f"{room_name} 於此段時間內未有訪客進入或對話紀錄。"
            )
        return [], all_parties, exec_sum

    total_segs = sum(int(b["transcript_count"]) for b in buckets)
    det_exec = (
        f"{room_name}: {len(buckets)} active slot(s), {total_segs} transcript segment(s). "
        f"Parties: {', '.join(all_parties) if all_parties else 'Unidentified'}. "
        + " | ".join(f"[{b['slot_label']}] {'; '.join(b['topics'][:2])}" for b in buckets[:6])
    )
    exec_sys = (
        "You write concise executive management summaries for consented interview rooms. "
        "State clearly: (1) which parties visited and during which time windows, "
        "(2) main topics discussed and key decisions/outcomes, and (3) notable physical actions. "
        "Stay 100% faithful to the slot summaries below. "
        f"{_language_instruction(summary_lang)}"
    )
    rollup_input = "\n".join(
        f"- {b['slot_label']} | Parties: {', '.join(b['parties']) or 'N/A'} | "
        f"Actions: {b['actions_summary']} | Topics: {'; '.join(b['topics'])}"
        for b in buckets
    )
    llm_exec = chat_fn(
        f"Room: {room_name} ({cid})\nPeriod: {fmt_datetime(start_ms)} to {fmt_datetime(end_ms)}\nSlots:\n{rollup_input[:6000]}",
        system_prompt=exec_sys,
        base_url=base_url,
        model=model,
    )
    exec_summary = llm_exec.strip() if llm_exec and llm_exec.strip() else det_exec
    return buckets, all_parties, exec_summary


# ---------------------------------------------------------------------------
# SRT, Plain-Text Transcript, Printable HTML/PDF, Markdown & Lossless MP4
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
        f"Room / 會談室: {room_name}",
        f"Period / 時段: {fmt_datetime(start_ms)} -> {fmt_datetime(end_ms)}",
        f"Parties / 參與方: {', '.join(parties) if parties else 'N/A'}",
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
    gran = (
        f"{report['bucket_minutes']}-Minute Slots"
        if int(report["bucket_minutes"]) > 0
        else "Unified Session Window"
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
        "## Executive Summary / 管理層總結",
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
        if b.get("action_events"):
            lines.append("- **Observed Event Log:**")
            for act in b["action_events"]:
                lines.append(f"  - `{act}`")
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
) -> str:
    esc = html.escape
    b_min = int(report["bucket_minutes"])
    gran = "15-Minute Breakdown / 每15分鐘報告" if b_min == 15 else (
        "1-Hour Breakdown / 每1小時報告" if b_min == 60 else "Session Record / 單次會談完整紀錄"
    )
    parties = report.get("parties") or []
    buckets = report.get("buckets") or []
    total_segs = sum(int(b.get("transcript_count") or 0) for b in buckets)

    slot_rows_html: list[str] = []
    cards_html: list[str] = []
    for idx, b in enumerate(buckets, start=1):
        p_badges = "".join(f'<span class="badge party">{esc(str(p))}</span>' for p in (b.get("parties") or [])) or '<span class="muted">—</span>'
        t_items = "".join(f"<li>{esc(str(t))}</li>" for t in (b.get("topics") or [])) or "<li>—</li>"
        a_items = "".join(f"<li><code>{esc(str(a))}</code></li>" for a in (b.get("action_events") or []))
        tr_rows = "".join(
            f'<div class="tr-line"><span class="tr-ts">{esc(str(s["clock"]))}</span>'
            + (f'<span class="tr-lang">{esc(str(s["language"]))}</span>' if s.get("language") else "")
            + (f'<strong class="tr-spk">{esc(str(s["speaker"]))}:</strong> ' if s.get("speaker") else "")
            + f'<span class="tr-txt">{esc(str(s["text"]))}</span></div>'
            for s in (b.get("transcripts") or [])
        )
        slot_rows_html.append(
            f'<tr><td><a href="#slot-{idx}">{esc(str(b["slot_label"]))}</a></td>'
            f'<td>{esc(str(b.get("room_name") or b["camera_id"]))}</td>'
            f"<td>{p_badges}</td>"
            f"<td><ul>{t_items}</ul></td>"
            f'<td class="num">{int(b.get("transcript_count") or 0)}</td></tr>'
        )
        cards_html.append(
            f'<section class="slot-card" id="slot-{idx}">'
            f'<div class="slot-head"><div><h3>{esc(str(b["slot_label"]))} · {esc(str(b.get("room_name") or b["camera_id"]))}</h3>'
            f'<div class="slot-sub">Actions / 動作觀察: {esc(str(b.get("actions_summary") or "—"))}</div></div>'
            f'<div class="slot-parties">{p_badges}</div></div>'
            f'<div class="slot-grid"><div><h4>Topics &amp; Key Points / 討論主題與重點</h4><ul>{t_items}</ul></div>'
            + (f'<div><h4>Observed Action Log / 現場動作時間軸</h4><ul class="act-list">{a_items}</ul></div>' if a_items else "")
            + "</div>"
            + (
                f'<details open class="tr-box"><summary>Verbatim Transcript / 逐字對話紀錄 ({int(b.get("transcript_count") or 0)} segments)</summary>'
                f'<div class="tr-body">{tr_rows}</div></details>'
                if tr_rows
                else '<div class="muted no-tr">No audible conversation recorded in this slot / 此時段未錄得語音對話。</div>'
            )
            + "</section>"
        )

    sign_html = ""
    if participant_copy:
        sign_html = """
        <section class="sign-box">
          <h3>Participant Copy &amp; Recording Acknowledgement / 會談紀錄副本確認欄</h3>
          <p class="muted">All attendees confirmed prior consent to audio/video recording upon entering the interview room. / 與會各方於進入會談室時均已知悉並同意錄影及錄音。</p>
          <div class="sign-grid">
            <div><div class="sign-line"></div><span>Party A Name &amp; Signature / 甲方簽署及日期</span></div>
            <div><div class="sign-line"></div><span>Party B Name &amp; Signature / 乙方簽署及日期</span></div>
          </div>
        </section>
        """

    empty_html = (
        '<div class="empty-box">No occupied interview sessions or speech segments were recorded in this window. / 指定時段內未有會談或對話紀錄。</div>'
        if not buckets else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{esc(str(report["title"]))}</title>
<style>
  :root {{
    --ink: #0f172a; --muted: #475569; --line: #cbd5e1; --bg: #f8fafc;
    --card: #ffffff; --brand: #1e3a8a; --accent: #eff6ff; --party-bg: #dbeafe;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--ink);
    font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Noto Sans CJK HK", "PingFang HK", "Microsoft JhengHei", "Segoe UI", sans-serif;
  }}
  .page {{ max-width: 1060px; margin: 0 auto; background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 28px 32px; }}
  .toolbar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; gap: 12px; }}
  .btn {{ background: var(--brand); color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; font-weight: 600; cursor: pointer; text-decoration: none; font-size: 13px; }}
  .consent {{ background: #fefce8; border: 1px solid #fde047; border-left: 4px solid #ca8a04; padding: 10px 14px; border-radius: 6px; font-size: 12.5px; margin-bottom: 18px; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; color: var(--brand); }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; background: var(--accent); border: 1px solid #bfdbfe; border-radius: 8px; padding: 12px 16px; margin-bottom: 18px; font-size: 13px; }}
  .exec-box {{ border: 1px solid var(--line); border-radius: 8px; padding: 14px 18px; margin-bottom: 22px; background: #fff; white-space: pre-wrap; }}
  .exec-box h2 {{ margin: 0 0 8px; font-size: 16px; color: var(--brand); }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 24px; font-size: 13px; }}
  th, td {{ border: 1px solid var(--line); padding: 8px 10px; vertical-align: top; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; }}
  td ul {{ margin: 0; padding-left: 18px; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; margin: 1px 4px 1px 0; }}
  .badge.party {{ background: var(--party-bg); color: #1e40af; }}
  .slot-card {{ border: 1px solid var(--line); border-radius: 8px; padding: 16px 18px; margin-bottom: 16px; page-break-inside: avoid; }}
  .slot-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; border-bottom: 1px solid #e2e8f0; padding-bottom: 10px; margin-bottom: 12px; flex-wrap: wrap; }}
  .slot-head h3 {{ margin: 0; font-size: 16px; color: var(--brand); }}
  .slot-sub {{ color: var(--muted); font-size: 13px; margin-top: 3px; }}
  .slot-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-bottom: 10px; }}
  .slot-grid h4 {{ margin: 0 0 6px; font-size: 13.5px; color: #334155; }}
  .slot-grid ul {{ margin: 0; padding-left: 18px; }}
  .act-list code {{ font-size: 12px; color: #334155; }}
  .tr-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 8px 12px; }}
  .tr-box summary {{ cursor: pointer; font-weight: 600; font-size: 13px; color: #1e293b; }}
  .tr-body {{ margin-top: 8px; display: flex; flex-direction: column; gap: 5px; }}
  .tr-line {{ font-size: 13px; line-height: 1.5; }}
  .tr-ts {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); margin-right: 8px; }}
  .tr-lang {{ background: #e2e8f0; color: #334155; border-radius: 4px; padding: 0 5px; font-size: 11px; margin-right: 6px; }}
  .tr-spk {{ color: var(--brand); }}
  .muted {{ color: var(--muted); }}
  .no-tr, .empty-box {{ padding: 10px; font-size: 13px; background: #f8fafc; border-radius: 6px; }}
  .sign-box {{ margin-top: 28px; border-top: 2px solid var(--ink); padding-top: 16px; page-break-inside: avoid; }}
  .sign-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 36px; margin-top: 34px; }}
  .sign-line {{ border-bottom: 1px solid var(--ink); height: 28px; margin-bottom: 6px; }}
  @media print {{
    @page {{ size: A4; margin: 12mm; }}
    body {{ background: #fff; padding: 0; }}
    .page {{ border: 0; padding: 0; max-width: none; }}
    .no-print {{ display: none !important; }}
    details.tr-box {{ open: true; }}
  }}
</style>
</head>
<body>
<div class="page">
  <div class="toolbar no-print">
    <span class="muted">{esc("Participant Official Copy / 與會者正式副本" if participant_copy else "Management Compliance Report / 管理層會談報告")}</span>
    <button class="btn" onclick="window.print()">Print / Save as PDF (列印 / 儲存 PDF)</button>
  </div>
  <div class="consent">{esc(consent_notice or DEFAULT_CONSENT_NOTICE)}</div>
  <h1>{esc(str(report["title"]))}</h1>
  <div class="meta-grid">
    <div><strong>Room / 會談室:</strong><br/>{esc(str(report.get("room_name") or report["camera_id"]))} (<code>{esc(str(report["camera_id"]))}</code>)</div>
    <div><strong>Time Range / 時段:</strong><br/>{esc(fmt_datetime(int(report["start_ms"])))}<br/>→ {esc(fmt_datetime(int(report["end_ms"])))}</div>
    <div><strong>Granularity / 時間單位:</strong><br/>{esc(gran)} ({len(buckets)} active slots, {total_segs} speech segs)</div>
    <div><strong>Parties / 參與方:</strong><br/>{"".join(f'<span class="badge party">{esc(str(p))}</span>' for p in parties) or '<span class="muted">None tagged</span>'}</div>
  </div>

  <div class="exec-box"><h2>Executive Summary / 管理層重點總結</h2>{esc(str(report.get("executive_summary") or ""))}</div>

  {('<h2>Schedule Overview / 時段總覽</h2><table><thead><tr><th>Slot</th><th>Room</th><th>Parties</th><th>Topics Discussed</th><th>Speech</th></tr></thead><tbody>' + "".join(slot_rows_html) + "</tbody></table>") if slot_rows_html else ""}

  <h2>Detailed Slot Actions &amp; Verbatim Transcript / 詳細動作與逐字稿</h2>
  {empty_html}
  {"".join(cards_html)}
  {sign_html}
</div>
<script>
  if (new URLSearchParams(window.location.search).get("print") === "1") {{
    window.addEventListener("load", () => setTimeout(() => window.print(), 250));
  }}
</script>
</body>
</html>
"""


def export_clip_mp4(
    store: InterviewStore,
    *,
    camera_id: str,
    start_ms: int,
    end_ms: int,
    output_mp4: Path,
    srt_text: str = "",
    ffmpeg_path: str = "ffmpeg",
) -> tuple[bool, int, str]:
    """Losslessly slice recorded 5-minute MP4 segments into a single faststart Participant Copy MP4."""
    _, _, _, segs = store.query_window(camera_id, start_ms, end_ms)
    valid_files: list[tuple[int, int, Path]] = []
    for r in segs:
        fp = store.paths.interview_dir / str(r["rel_path"])
        if fp.is_file() and fp.stat().st_size > 0:
            valid_files.append((int(r["start_ms"]), int(r["end_ms"]), fp))
    if not valid_files:
        return False, start_ms, "No recorded MP4 video segments exist on disk for this camera and time window."

    clip_origin_ms = max(start_ms, valid_files[0][0])
    seek_offset_s = max(0.0, (start_ms - valid_files[0][0]) / 1000.0)
    duration_s = max(1.0, (min(end_ms, valid_files[-1][1]) - clip_origin_ms) / 1000.0)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix="ks-clip-") as td:
        tmp_dir = Path(td)
        concat_file = tmp_dir / "concat.txt"
        concat_lines = []
        for _, _, fp in valid_files:
            escaped = str(fp).replace("'", "'\\''")
            concat_lines.append(f"file '{escaped}'")
        concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        srt_file = tmp_dir / "subs.srt"
        has_subs = bool(srt_text and srt_text.strip())
        if has_subs:
            srt_file.write_text(srt_text, encoding="utf-8")

        def _run_ffmpeg(with_subs: bool) -> subprocess.CompletedProcess[str]:
            cmd = [
                ffmpeg_path, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0",
            ]
            if seek_offset_s > 0.25:
                cmd += ["-ss", f"{seek_offset_s:.3f}"]
            cmd += ["-i", str(concat_file)]
            if with_subs:
                cmd += ["-i", str(srt_file)]
            cmd += ["-t", f"{duration_s:.3f}"]
            if with_subs:
                cmd += [
                    "-map", "0:v:0", "-map", "0:a?", "-map", "1:0",
                    "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
                ]
            else:
                cmd += ["-map", "0:v:0", "-map", "0:a?", "-c:v", "copy", "-c:a", "copy"]
            cmd += ["-movflags", "+faststart", str(output_mp4)]
            return subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)

        res = _run_ffmpeg(with_subs=has_subs)
        if res.returncode != 0 and has_subs:
            res = _run_ffmpeg(with_subs=False)
        if res.returncode != 0 or not output_mp4.is_file() or output_mp4.stat().st_size == 0:
            output_mp4.unlink(missing_ok=True)
            return False, clip_origin_ms, (res.stderr or "ffmpeg concat copy failed").strip()

    ensure_shared_permissions(output_mp4, is_dir=False)
    return True, clip_origin_ms, ""


# ---------------------------------------------------------------------------
# High-Level Daily & Ad-Hoc Report Orchestrators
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
    """Generate and persist a Daily Management Report (15-min or 1-hour breakdown) for one or all rooms."""
    if bucket_minutes not in (15, 60):
        raise ValueError("Daily report bucket_minutes must be 15 or 60")
    target_date = (date_str or dt.datetime.now().astimezone().strftime("%Y-%m-%d")).strip()
    start_ms, end_ms = day_bounds_ms(target_date)
    lang = summary_lang or store.get_setting("default_summary_lang", "bilingual")
    if lang not in SUMMARY_LANGUAGES:
        lang = "bilingual"

    cams = discover_cameras(store)
    if camera_id and camera_id.upper() != "ALL":
        cid = normalize_camera_id(camera_id)
        room = store.get_room(cid)
        rname = room["room_name"] if room else next((c["room_name"] for c in cams if c["camera_id"] == cid), f"Room {cid}")
        selected = [(cid, rname, (room or {}).get("consent_notice") or "")]
        scope_id, scope_name = cid, rname
    else:
        enabled_rooms = [c for c in cams if c["enabled"]]
        pool = enabled_rooms if enabled_rooms else cams
        selected = [(c["camera_id"], c["room_name"], c.get("consent_notice") or "") for c in pool]
        scope_id, scope_name = "ALL", "All Interview Rooms / 全部會談室"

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
    if not exec_parts:
        exec_summary = (
            f"No active interview sessions recorded across {len(selected)} room(s) on {target_date}. / "
            f"{target_date} 全日未錄得會談活動。"
        )
    else:
        exec_summary = "\n\n".join(exec_parts)

    report_id = f"daily-{target_date}-{safe_slug(scope_id.lower())}-{bucket_minutes}m"
    out_dir = store.paths.reports_dir / "daily" / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_shared_permissions(out_dir, is_dir=True)

    title = f"Daily Interview Room Management Report ({target_date} · {bucket_minutes}-Min) — {scope_name}"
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
    _atomic_write(html_p, render_report_html(record, consent_notice=notice_text, participant_copy=False))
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
    include_participant_mp4: bool = True,
    ffmpeg_path: str = "ffmpeg",
    llm_fn: Callable[..., str | None] | None = None,
) -> dict[str, Any]:
    """Generate an Ad-Hoc Time-Range Report + Printable Participant Copy HTML/SRT/TXT (+ MP4 & ZIP)."""
    if end_ms <= start_ms:
        raise ValueError("End time must be after start time")
    if bucket_minutes not in VALID_BUCKETS:
        raise ValueError("bucket_minutes must be 15, 60, or 0 (single session)")
    cid = normalize_camera_id(camera_id)
    room = store.get_room(cid)
    cams = discover_cameras(store)
    rname = (
        room["room_name"]
        if room
        else next((c["room_name"] for c in cams if c["camera_id"] == cid), f"Room {cid}")
    )
    lang = summary_lang or (room or {}).get("summary_lang") or store.get_setting("default_summary_lang", "bilingual")
    if lang not in SUMMARY_LANGUAGES:
        lang = "bilingual"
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

    eff_title = (title or "").strip() or f"Interview Record — {rname} ({_local_dt(start_ms).strftime('%Y-%m-%d %H:%M')}–{fmt_clock(end_ms)})"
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

    _, all_trans, _, _ = store.query_window(cid, start_ms, end_ms)
    html_p = out_dir / "Interview-Record.html"
    md_p = out_dir / "Interview-Record.md"
    json_p = out_dir / "Interview-Record.json"
    txt_p = out_dir / "Transcript.txt"
    srt_p = out_dir / "Subtitles.srt"
    mp4_p = out_dir / "Interview-Recording.mp4"
    zip_p = out_dir / f"Participant-Copy-{stamp_slug}.zip"

    _atomic_write(html_p, render_report_html(record, consent_notice=notice_text, participant_copy=True))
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

    clip_origin = start_ms
    mp4_ok = False
    mp4_note = ""
    if include_participant_mp4:
        prelim_srt = render_srt(all_trans, clip_origin_ms=start_ms)
        mp4_ok, clip_origin, mp4_note = export_clip_mp4(
            store,
            camera_id=cid,
            start_ms=start_ms,
            end_ms=end_ms,
            output_mp4=mp4_p,
            srt_text=prelim_srt,
            ffmpeg_path=ffmpeg_path,
        )

    final_srt = render_srt(all_trans, clip_origin_ms=clip_origin)
    _atomic_write(srt_p, final_srt)
    record["mp4_available"] = mp4_ok
    record["mp4_note"] = mp4_note
    _atomic_write(json_p, json.dumps(record, indent=2, ensure_ascii=False) + "\n")

    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(html_p, arcname="Interview-Record.html")
        zf.write(txt_p, arcname="Transcript.txt")
        zf.write(srt_p, arcname="Subtitles.srt")
        zf.write(md_p, arcname="Interview-Record.md")
        if mp4_ok and mp4_p.is_file():
            # MP4 is already H.264/AAC compressed; store without re-deflating for instant packaging
            zf.write(mp4_p, arcname="Interview-Recording.mp4", compress_type=zipfile.ZIP_STORED)
    ensure_shared_permissions(zip_p, is_dir=False)

    iv_root = store.paths.interview_dir.resolve()
    record["html_rel_path"] = str(html_p.resolve().relative_to(iv_root))
    record["md_rel_path"] = str(md_p.resolve().relative_to(iv_root))
    record["json_rel_path"] = str(json_p.resolve().relative_to(iv_root))
    record["txt_rel_path"] = str(txt_p.resolve().relative_to(iv_root))
    record["srt_rel_path"] = str(srt_p.resolve().relative_to(iv_root))
    record["mp4_rel_path"] = str(mp4_p.resolve().relative_to(iv_root)) if mp4_ok else ""
    record["zip_rel_path"] = str(zip_p.resolve().relative_to(iv_root))
    store.save_report(record)
    return record
