#!/usr/bin/env python3
"""Consented Interview Room LAN Web Portal (:8090) & Hierarchical 15m -> 1h Summary Scheduler.

Video remains on the UniFi Protect DVR (zero duplicate MP4 storage on this server).
Every 15 minutes active camera transcripts/actions are summarized into `summaries_15m`,
and every hour `summaries_1h` is synthesized directly from that hour's 15-minute summaries.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import html
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urlsplit

for _cand in (
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parent.parent / "lib",
    Path("/usr/local/lib/keystone-appliance"),
):
    if (_cand / "interview_report_lib.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import interview_report_lib as iv_lib  # noqa: E402

LOG = logging.getLogger("keystone.interview.portal")

SESSION_COOKIE = "ks_iv_sess"
SESSION_TTL_SECONDS = 8 * 3600
LOCKOUT_THRESHOLD = 5
LOCKOUT_SECONDS = 60.0


class SessionManager:
    """In-memory HttpOnly session & CSRF token manager with per-IP brute-force lockout."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[float, str]] = {}
        self._failures: dict[str, tuple[int, float]] = {}

    def check_lockout(self, client_ip: str) -> int:
        now = time.monotonic()
        with self._lock:
            rec = self._failures.get(client_ip)
            if rec is None:
                return 0
            count, until = rec
            if count >= LOCKOUT_THRESHOLD and now < until:
                return max(1, int(until - now) + 1)
            if now >= until and count >= LOCKOUT_THRESHOLD:
                self._failures.pop(client_ip, None)
            return 0

    def record_failure(self, client_ip: str) -> int:
        now = time.monotonic()
        with self._lock:
            count, _ = self._failures.get(client_ip, (0, 0.0))
            count += 1
            until = (now + LOCKOUT_SECONDS) if count >= LOCKOUT_THRESHOLD else 0.0
            self._failures[client_ip] = (count, until)
            return max(0, int(until - now)) if until else 0

    def clear_failures(self, client_ip: str) -> None:
        with self._lock:
            self._failures.pop(client_ip, None)

    def create_session(self) -> tuple[str, str]:
        tok = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(24)
        with self._lock:
            now = time.monotonic()
            for k in [k for k, (exp, _) in self._sessions.items() if exp <= now]:
                self._sessions.pop(k, None)
            self._sessions[tok] = (now + SESSION_TTL_SECONDS, csrf)
        return tok, csrf

    def validate(self, token: str) -> str | None:
        if not token:
            return None
        now = time.monotonic()
        with self._lock:
            rec = self._sessions.get(token)
            if rec is None:
                return None
            exp, csrf = rec
            if now >= exp:
                self._sessions.pop(token, None)
                return None
            self._sessions[token] = (now + SESSION_TTL_SECONDS, csrf)
            return csrf

    def destroy(self, token: str) -> None:
        if token:
            with self._lock:
                self._sessions.pop(token, None)


def _portal_shell_html(
    *,
    title: str,
    active_nav: str,
    body_html: str,
    csrf_token: str = "",
    flash_msg: str = "",
    flash_err: str = "",
    authenticated: bool = True,
) -> str:
    esc = html.escape
    nav_html = ""
    if authenticated:
        tabs = [
            ("daily", "/daily", "Daily Reports (15m → 1h) · 每日管理報告"),
            ("adhoc", "/adhoc", "Ad-Hoc & Transcript Copy · 自訂時段及副本"),
            ("live", "/live", "Live Transcripts & Parties · 即時對話與訪客"),
            ("settings", "/settings", "Cameras & Schedule · 鏡頭與排程設定"),
        ]
        links = "".join(
            f'<a class="nav-link{" active" if key == active_nav else ""}" href="{href}">{esc(label)}</a>'
            for key, href, label in tabs
        )
        nav_html = f"""
        <nav class="topbar">
          <div class="brand">Keystone Transcript &amp; Action Report Portal <span>每15分鐘摘要 → 每小時匯總報告系統</span></div>
          <div class="nav-links">{links}</div>
          <form method="post" action="/logout" style="margin:0">
            <input type="hidden" name="csrf_token" value="{esc(csrf_token)}"/>
            <button type="submit" class="btn-ghost">Lock / 登出</button>
          </form>
        </nav>
        """

    banners = ""
    if flash_msg:
        banners += f'<div class="alert ok">{esc(flash_msg)}</div>'
    if flash_err:
        banners += f'<div class="alert err">{esc(flash_err)}</div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{esc(title)} — Keystone Report Portal</title>
<style>
  :root {{
    --bg: #f1f5f9; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --line: #cbd5e1; --brand: #1e3a8a; --brand-hover: #1d4ed8;
    --ok-bg: #dcfce7; --ok-ink: #166534; --err-bg: #fee2e2; --err-ink: #991b1b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--ink);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Noto Sans CJK HK", "PingFang HK", "Microsoft JhengHei", "Segoe UI", sans-serif;
  }}
  .topbar {{
    background: #0f172a; color: #fff; padding: 12px 22px;
    display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
  }}
  .brand {{ font-weight: 700; font-size: 16px; }}
  .brand span {{ color: #93c5fd; font-weight: 500; font-size: 13px; margin-left: 6px; }}
  .nav-links {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .nav-link {{
    color: #cbd5e1; text-decoration: none; padding: 7px 12px; border-radius: 6px; font-weight: 600; font-size: 13px;
  }}
  .nav-link:hover {{ background: #1e293b; color: #fff; }}
  .nav-link.active {{ background: #2563eb; color: #fff; }}
  .wrap {{ max-width: 1220px; margin: 20px auto; padding: 0 18px 40px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px; margin-bottom: 18px; }}
  .card h2 {{ margin: 0 0 12px; font-size: 17px; color: var(--brand); }}
  .card h3 {{ margin: 0 0 8px; font-size: 15px; }}
  .alert {{ padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; font-weight: 600; }}
  .alert.ok {{ background: var(--ok-bg); color: var(--ok-ink); border: 1px solid #86efac; }}
  .alert.err {{ background: var(--err-bg); color: var(--err-ink); border: 1px solid #fca5a5; }}
  .row {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: flex-end; }}
  .field {{ display: flex; flex-direction: column; gap: 4px; min-width: 170px; flex: 1; }}
  .field label {{ font-size: 12.5px; font-weight: 600; color: #334155; }}
  input[type=text], input[type=password], input[type=date], input[type=time], input[type=datetime-local], input[type=number], select, textarea {{
    padding: 8px 10px; border: 1px solid var(--line); border-radius: 6px; font: inherit; background: #fff; color: var(--ink);
  }}
  .btn {{
    background: var(--brand); color: #fff; border: 0; border-radius: 6px; padding: 8px 14px;
    font-weight: 600; cursor: pointer; text-decoration: none; display: inline-block; font-size: 13px;
  }}
  .btn:hover {{ background: var(--brand-hover); }}
  .btn.sec {{ background: #e2e8f0; color: #0f172a; }}
  .btn.sec:hover {{ background: #cbd5e1; }}
  .btn.green {{ background: #15803d; }}
  .btn-ghost {{ background: transparent; border: 1px solid #475569; color: #e2e8f0; border-radius: 6px; padding: 6px 11px; cursor: pointer; font-size: 12.5px; }}
  .pills {{ display: inline-flex; border: 1px solid var(--line); border-radius: 7px; overflow: hidden; }}
  .pill {{ padding: 7px 13px; text-decoration: none; color: var(--ink); background: #fff; font-weight: 600; font-size: 13px; }}
  .pill.active {{ background: var(--brand); color: #fff; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 9px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 700; color: #334155; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; margin: 1px 4px 1px 0; }}
  .tag.on {{ background: #dcfce7; color: #166534; }}
  .tag.off {{ background: #f1f5f9; color: #64748b; }}
  .tag.party {{ background: #dbeafe; color: #1e40af; }}
  .muted {{ color: var(--muted); font-size: 12.5px; }}
  .exec-pre {{ white-space: pre-wrap; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .login-box {{ max-width: 440px; margin: 64px auto; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
{nav_html}
<main class="wrap">
  {banners}
  {body_html}
</main>
</body>
</html>
"""


class InterviewPortalApp:
    def __init__(
        self,
        store: iv_lib.InterviewStore,
        *,
        llm_fn: Callable[..., str | None] | None = None,
    ) -> None:
        self.store = store
        self.sessions = SessionManager()
        self.llm_fn = llm_fn
        self._stop_event = threading.Event()
        self._scheduler_thread: threading.Thread | None = None

    def start_scheduler(self) -> None:
        if self._scheduler_thread is not None:
            return
        self._scheduler_thread = threading.Thread(
            target=self._scheduler_loop,
            name="interview-15m-1h-scheduler",
            daemon=True,
        )
        self._scheduler_thread.start()

    def stop_scheduler(self) -> None:
        self._stop_event.set()
        if self._scheduler_thread is not None:
            self._scheduler_thread.join(timeout=3.0)
            self._scheduler_thread = None

    def _scheduler_loop(self) -> None:
        # One-time initial sync from Keystone's activity.sqlite3 if transcript DB is brand new
        try:
            with contextlib.closing(self.store._connect()) as conn:
                cnt = int(conn.execute("SELECT COUNT(*) FROM transcript_segments").fetchone()[0])
            if cnt == 0:
                imported = self.store.backfill_from_activity_db()
                if imported["transcripts"] or imported["events"]:
                    LOG.info("Initial backfill imported %d transcripts and %d events from activity.sqlite3",
                             imported["transcripts"], imported["events"])
        except Exception as exc:
            LOG.debug("Initial activity backfill skipped: %s", exc)

        last_checked_15m_slot = -1
        while not self._stop_event.wait(30.0):
            try:
                st = self.store.get_settings()
                cur_ms = iv_lib.now_ms()
                cur_15m_boundary = iv_lib.floor_slot_ms(cur_ms, iv_lib.SLOT_15M_MS)

                # 1. Every 15-minute boundary (:00, :15, :30, :45): compute 15-min summaries,
                #    and at every :00 hour boundary roll up the 1-hour summary from those 15-min summaries!
                if st.get("rollup_auto_enabled", "1") == "1" and cur_15m_boundary != last_checked_15m_slot:
                    stats = iv_lib.run_periodic_rollups(self.store, lookback_hours=6, up_to_ms=cur_ms, llm_fn=self.llm_fn)
                    last_checked_15m_slot = cur_15m_boundary
                    if stats["slots_15m"] or stats["slots_1h"]:
                        LOG.info("Periodic summary rollup active: %d x 15m slots, %d x 1h rollups",
                                 stats["slots_15m"], stats["slots_1h"])

                # 2. Daily report assembly at configured daily_report_time (default 23:55)
                if st.get("daily_auto_enabled", "1") != "1":
                    continue
                target_hhmm = st.get("daily_report_time", "23:55").strip() or "23:55"
                now_local = dt.datetime.now().astimezone()
                today = now_local.strftime("%Y-%m-%d")
                if now_local.strftime("%H:%M") >= target_hhmm and st.get("last_daily_run_date") != today:
                    LOG.info("Generating scheduled daily 15-min & 1-hour management reports for %s", today)
                    for bucket in (60, 15):
                        iv_lib.generate_daily_report(
                            self.store, date_str=today, bucket_minutes=bucket, camera_id="ALL", llm_fn=self.llm_fn
                        )
                        for cam in iv_lib.discover_cameras(self.store):
                            if cam["enabled"] and (cam["transcript_count"] > 0 or cam["event_count"] > 0):
                                iv_lib.generate_daily_report(
                                    self.store,
                                    date_str=today,
                                    bucket_minutes=bucket,
                                    camera_id=str(cam["camera_id"]),
                                    llm_fn=self.llm_fn,
                                )
                    self.store.set_settings({"last_daily_run_date": today})
            except Exception as exc:
                LOG.warning("Interview scheduler tick error: %s", exc)


def make_handler_class(portal: InterviewPortalApp) -> type[BaseHTTPRequestHandler]:
    esc = html.escape

    class PortalHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            LOG.debug("%s - %s", self.address_string(), fmt % args)

        def _client_ip(self) -> str:
            return str(self.client_address[0]) if self.client_address else "unknown"

        def _session_token(self) -> str:
            raw = self.headers.get("Cookie", "")
            if not raw:
                return ""
            jar = SimpleCookie()
            with contextlib.suppress(Exception):
                jar.load(raw)
            morsel = jar.get(SESSION_COOKIE)
            return morsel.value if morsel is not None else ""

        def _require_auth(self) -> str | None:
            if not portal.store.has_portal_secret():
                self._redirect("/setup-pin")
                return None
            csrf = portal.sessions.validate(self._session_token())
            if not csrf:
                self._redirect("/login")
                return None
            return csrf

        def _send_bytes(
            self,
            status: int,
            data: bytes,
            content_type: str,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_html(self, status: int, doc: str, *, extra_headers: dict[str, str] | None = None) -> None:
            self._send_bytes(status, doc.encode("utf-8"), "text/html; charset=utf-8", extra_headers=extra_headers)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            self._send_bytes(status, (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"), "application/json; charset=utf-8")

        def _redirect(self, location: str, *, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()

        def _read_form(self) -> dict[str, str]:
            length = min(1_048_576, max(0, int(self.headers.get("Content-Length") or 0)))
            raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else ""
            parsed = parse_qs(raw, keep_blank_values=True)
            return {k: (vals[-1] if vals else "") for k, vals in parsed.items()}

        def _verify_csrf(self, form: dict[str, str], expected_csrf: str) -> bool:
            got = form.get("csrf_token", "")
            return bool(got and expected_csrf and secrets.compare_digest(got, expected_csrf))

        def _serve_file_download(self, file_path: Path, *, inline: bool = False, download_name: str = "") -> None:
            if not file_path.is_file():
                self._send_html(404, "<h1>404 File Not Found</h1>")
                return
            total = file_path.stat().st_size
            ctype = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
            if file_path.suffix == ".srt":
                ctype = "text/plain; charset=utf-8"
            disp_type = "inline" if inline else "attachment"
            fname = download_name or file_path.name

            range_hdr = self.headers.get("Range", "")
            start, end = 0, total - 1
            status = 200
            if range_hdr.startswith("bytes=") and total > 0:
                m = re.match(r"^bytes=(\d*)-(\d*)$", range_hdr.strip())
                if m:
                    s_part, e_part = m.group(1), m.group(2)
                    if s_part:
                        start = min(total - 1, int(s_part))
                    if e_part:
                        end = min(total - 1, int(e_part))
                    if start <= end:
                        status = 206

            chunk_len = max(0, end - start + 1) if total > 0 else 0
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(chunk_len))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Disposition", f'{disp_type}; filename="{fname}"')
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()

            if chunk_len > 0:
                with file_path.open("rb") as f:
                    f.seek(start)
                    rem = chunk_len
                    while rem > 0:
                        buf = f.read(min(65536, rem))
                        if not buf:
                            break
                        self.wfile.write(buf)
                        rem -= len(buf)

        # --------------------------------------------------------------
        # HTTP GET Routes
        # --------------------------------------------------------------

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            route = parsed.path.rstrip("/") or "/"
            qs = {k: v[-1] for k, v in parse_qs(parsed.query).items() if v}
            msg = qs.get("msg", "")
            err = qs.get("err", "")

            if route == "/api/health":
                with contextlib.closing(portal.store._connect()) as conn:
                    s15 = int(conn.execute("SELECT COUNT(*) FROM summaries_15m").fetchone()[0])
                    s1h = int(conn.execute("SELECT COUNT(*) FROM summaries_1h").fetchone()[0])
                self._send_json(200, {
                    "ok": True,
                    "service": "keystone-interview-portal",
                    "pinConfigured": portal.store.has_portal_secret(),
                    "summaries15m": s15,
                    "summaries1h": s1h,
                })
                return

            if route == "/setup-pin":
                if portal.store.has_portal_secret():
                    self._redirect("/login")
                    return
                body = """
                <div class="card login-box">
                  <h2>First-Time Security Setup · 設定管理密碼 / PIN</h2>
                  <p class="muted">Set a 4–64 character PIN or password to protect camera transcripts and management reports on your LAN.</p>
                  <form method="post" action="/setup-pin">
                    <div class="field" style="margin-bottom:12px">
                      <label>New Portal PIN / Password (4–64 chars)</label>
                      <input type="password" name="pin" minlength="4" maxlength="64" required autofocus/>
                    </div>
                    <div class="field" style="margin-bottom:16px">
                      <label>Confirm PIN / Password · 確認密碼</label>
                      <input type="password" name="pin_confirm" minlength="4" maxlength="64" required/>
                    </div>
                    <button type="submit" class="btn" style="width:100%">Save PIN &amp; Open Portal · 儲存並進入系統</button>
                  </form>
                </div>
                """
                self._send_html(200, _portal_shell_html(
                    title="Setup PIN", active_nav="", body_html=body, flash_msg=msg, flash_err=err, authenticated=False
                ))
                return

            if route == "/login":
                if not portal.store.has_portal_secret():
                    self._redirect("/setup-pin")
                    return
                if portal.sessions.validate(self._session_token()):
                    self._redirect("/daily")
                    return
                wait_s = portal.sessions.check_lockout(self._client_ip())
                lock_err = f"Too many failed attempts. Please wait {wait_s}s." if wait_s else err
                body = """
                <div class="card login-box">
                  <h2>Transcript &amp; Action Report Login · 報告系統登入</h2>
                  <p class="muted">Enter your Portal password or Appliance Admin PIN.</p>
                  <form method="post" action="/login">
                    <div class="field" style="margin-bottom:16px">
                      <label>PIN / Password · 管理密碼</label>
                      <input type="password" name="pin" required autofocus/>
                    </div>
                    <button type="submit" class="btn" style="width:100%">Sign In · 登入</button>
                  </form>
                </div>
                """
                self._send_html(200, _portal_shell_html(
                    title="Sign In", active_nav="", body_html=body, flash_msg=msg, flash_err=lock_err, authenticated=False
                ))
                return

            csrf = self._require_auth()
            if csrf is None:
                return

            if route in ("/", "/daily"):
                self._render_daily(csrf, qs, msg, err)
                return
            if route == "/adhoc":
                self._render_adhoc(csrf, qs, msg, err)
                return
            if route == "/live":
                self._render_live(csrf, qs, msg, err)
                return
            if route == "/settings":
                self._render_settings(csrf, msg, err)
                return

            m_rep = re.match(r"^/report/([A-Za-z0-9_.-]+)/(view|download/(html|md|json|srt|txt|zip))$", route)
            if m_rep:
                rep_id, action, fmt = m_rep.group(1), m_rep.group(2), m_rep.group(3)
                rep = portal.store.get_report(rep_id)
                if rep is None:
                    self._send_html(404, "<h1>404 Report Not Found</h1>")
                    return
                iv_root = portal.store.paths.interview_dir
                if action == "view":
                    hp = iv_root / str(rep.get("html_rel_path") or "")
                    self._serve_file_download(hp, inline=True)
                    return
                col_map = {
                    "html": "html_rel_path",
                    "md": "md_rel_path",
                    "json": "json_rel_path",
                    "srt": "srt_rel_path",
                    "txt": "txt_rel_path",
                    "zip": "zip_rel_path",
                }
                rel = str(rep.get(col_map[fmt]) or "")
                if not rel:
                    self._send_html(404, f"<h1>404 {esc(fmt.upper())} artifact not available</h1>")
                    return
                fp = iv_root / rel
                self._serve_file_download(fp, inline=False, download_name=f"{rep_id}.{fmt}" if fmt != "zip" else fp.name)
                return

            self._send_html(404, "<h1>404 Not Found</h1>")

        def _render_daily(self, csrf: str, qs: dict[str, str], msg: str, err: str) -> None:
            today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
            date_str = qs.get("date", today)
            bucket = 15 if qs.get("bucket") == "15" else 60
            cam_filter = (qs.get("camera") or "ALL").strip() or "ALL"
            lang = qs.get("lang") or portal.store.get_setting("default_summary_lang", "bilingual")

            cams = iv_lib.discover_cameras(portal.store)
            scope_slug = iv_lib.safe_slug(cam_filter.lower())
            report_id = f"daily-{date_str}-{scope_slug}-{bucket}m"
            rep = portal.store.get_report(report_id)

            cam_opts = ['<option value="ALL">All Cameras / 全部鏡頭</option>']
            for c in cams:
                sel = " selected" if c["camera_id"] == cam_filter.upper() else ""
                stats_badge = f" [{c['transcript_count']} stt / {c['event_count']} act]" if (c["transcript_count"] or c["event_count"]) else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])} ({esc(c["camera_id"])}){esc(stats_badge)}</option>')

            q15 = urlencode({"date": date_str, "camera": cam_filter, "bucket": "15", "lang": lang})
            q60 = urlencode({"date": date_str, "camera": cam_filter, "bucket": "60", "lang": lang})

            rep_html = ""
            if rep is not None:
                parties = json.loads(str(rep.get("parties_json") or "[]"))
                buckets = json.loads(str(rep.get("buckets_json") or "[]"))
                rows = []
                for b in buckets:
                    p_tags = "".join(f'<span class="tag party">{esc(str(p))}</span>' for p in (b.get("parties") or [])) or "—"
                    t_list = "<br/>".join(f"• {esc(str(t))}" for t in (b.get("topics") or [])) or "—"
                    sub_note = f'<div class="muted">Rolled up from {int(b["active_15m_slots"])}× 15m summaries</div>' if b.get("active_15m_slots") else ""
                    rows.append(
                        f'<tr><td><strong>{esc(str(b.get("slot_label") or ""))}</strong>{sub_note}</td>'
                        f'<td>{esc(str(b.get("room_name") or b.get("camera_id") or ""))}</td>'
                        f"<td>{p_tags}</td>"
                        f'<td>{esc(str(b.get("actions_summary") or "—"))}</td>'
                        f"<td>{t_list}</td>"
                        f'<td>{int(b.get("transcript_count") or 0)} segs</td></tr>'
                    )
                table_block = (
                    "<table><thead><tr><th>Time Slot</th><th>Room / Camera</th><th>Parties Present</th>"
                    "<th>Observed Actions</th><th>Topics Discussed</th><th>Transcript</th></tr></thead>"
                    f"<tbody>{''.join(rows)}</tbody></table>"
                    if rows
                    else '<p class="muted">No active visitors or transcripts were recorded on this date/scope.</p>'
                )
                rid = esc(str(rep["report_id"]))
                heading = "15-Minute Summaries · 每15分鐘摘要明細" if bucket == 15 else "1-Hour Summaries (Synthesized from 15-Minute Summaries) · 每小時匯總（由15分鐘摘要合成）"
                rep_html = f"""
                <div class="card">
                  <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px">
                    <div>
                      <h2 style="margin:0">{esc(str(rep["title"]))}</h2>
                      <div class="muted">Parties: {"".join(f'<span class="tag party">{esc(str(p))}</span>' for p in parties) or "None"}</div>
                    </div>
                    <div class="row">
                      <a class="btn green" target="_blank" href="/report/{rid}/view?print=1">Print / Save PDF · 列印 PDF</a>
                      <a class="btn sec" target="_blank" href="/report/{rid}/view">Full Verbatim View</a>
                      <a class="btn sec" href="/report/{rid}/download/html">HTML</a>
                      <a class="btn sec" href="/report/{rid}/download/md">Markdown</a>
                      <a class="btn sec" href="/report/{rid}/download/json">JSON</a>
                    </div>
                  </div>
                  <h3>Executive Summary · 管理層總結</h3>
                  <div class="exec-pre" style="margin-bottom:16px">{esc(str(rep.get("executive_summary") or ""))}</div>
                  <h3>{heading}</h3>
                  {table_block}
                </div>
                """
            else:
                rep_html = f"""
                <div class="card">
                  <p class="muted">No saved {bucket}-minute daily report yet for <strong>{esc(date_str)}</strong> ({esc(cam_filter)}). Click <strong>Generate / Refresh Report Now</strong> above to build 15m → 1h summaries and assemble it.</p>
                </div>
                """

            recent_daily = portal.store.list_reports(kind="daily", limit=12)
            rec_rows = "".join(
                f'<tr><td>{esc(str(r.get("report_date") or ""))}</td>'
                f'<td>{esc(str(r.get("room_name") or r["camera_id"]))}</td>'
                f'<td>{int(r["bucket_minutes"])} min</td>'
                f'<td><a class="btn sec" target="_blank" href="/report/{esc(str(r["report_id"]))}/view">Open</a> '
                f'<a class="btn sec" target="_blank" href="/report/{esc(str(r["report_id"]))}/view?print=1">Print PDF</a></td></tr>'
                for r in recent_daily
            )

            body = f"""
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:14px">
                <div>
                  <h2 style="margin:0">Daily Management Reports · 每日管理層報告</h2>
                  <div class="muted">Passive DB copy on every transcript → 15-min summaries → 1-hour summaries built from 15-min summaries (0 extra video processes; DVR stores video).</div>
                </div>
                <div class="pills">
                  <a class="pill{" active" if bucket == 15 else ""}" href="/daily?{q15}">15-Minute Summaries (每15分鐘)</a>
                  <a class="pill{" active" if bucket == 60 else ""}" href="/daily?{q60}">1-Hour Rollups (每1小時)</a>
                </div>
              </div>
              <form method="post" action="/daily/generate" class="row">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="field">
                  <label>Report Date · 日期</label>
                  <input type="date" name="date" value="{esc(date_str)}" required/>
                </div>
                <div class="field">
                  <label>Room / Camera · 會談室／鏡頭</label>
                  <select name="camera">{"".join(cam_opts)}</select>
                </div>
                <div class="field">
                  <label>Granularity · 時間單位</label>
                  <select name="bucket">
                    <option value="15"{" selected" if bucket == 15 else ""}>15-Minute Summaries (每15分鐘)</option>
                    <option value="60"{" selected" if bucket == 60 else ""}>1-Hour Rollup from 15m (每1小時匯總)</option>
                  </select>
                </div>
                <div class="field">
                  <label>Summary Language · 摘要語言</label>
                  <select name="lang">
                    <option value="bilingual"{" selected" if lang == "bilingual" else ""}>Bilingual (English + 繁體中文)</option>
                    <option value="en"{" selected" if lang == "en" else ""}>English</option>
                    <option value="zh-HK"{" selected" if lang == "zh-HK" else ""}>繁體中文 (Traditional Chinese)</option>
                  </select>
                </div>
                <button type="submit" class="btn">Generate / Refresh Report Now · 立即生成</button>
              </form>
            </div>
            {rep_html}
            <div class="card">
              <h3>Recent Daily Reports · 最近生成的每日報告</h3>
              {("<table><thead><tr><th>Date</th><th>Scope</th><th>Slot Size</th><th>Actions</th></tr></thead><tbody>" + rec_rows + "</tbody></table>") if rec_rows else '<p class="muted">None generated yet.</p>'}
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Daily Management Reports", active_nav="daily", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        def _render_adhoc(self, csrf: str, qs: dict[str, str], msg: str, err: str) -> None:
            now_dt = dt.datetime.now().astimezone()
            start_default = (now_dt - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")
            end_default = now_dt.strftime("%Y-%m-%dT%H:%M")
            lang = portal.store.get_setting("default_summary_lang", "bilingual")
            cams = iv_lib.discover_cameras(portal.store)

            cam_opts = []
            for c in cams:
                stats_badge = f" [{c['transcript_count']} stt / {c['event_count']} act]" if (c["transcript_count"] or c["event_count"]) else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}">{esc(c["room_name"])} ({esc(c["camera_id"])}){esc(stats_badge)}</option>')
            if not cam_opts:
                cam_opts.append('<option value="ROOM1">ROOM1</option>')

            focus_id = qs.get("report_id", "")
            focus_html = ""
            if focus_id:
                rep = portal.store.get_report(focus_id)
                if rep is not None:
                    rid = esc(str(rep["report_id"]))
                    focus_html = f"""
                    <div class="card" style="border-color:#2563eb;border-width:2px">
                      <h2>Ad-Hoc Report &amp; Participant Written Copy Ready · 報告與對話紀錄副本已備妥</h2>
                      <p><strong>{esc(str(rep["title"]))}</strong> <span class="muted">(Video recording retained on UniFi Protect DVR)</span></p>
                      <div class="row" style="margin-bottom:12px">
                        <a class="btn green" target="_blank" href="/report/{rid}/view?print=1">Print / Save PDF Copy · 列印副本 PDF</a>
                        <a class="btn sec" target="_blank" href="/report/{rid}/view">View Report</a>
                        <a class="btn sec" href="/report/{rid}/download/txt">Verbatim (.TXT)</a>
                        <a class="btn sec" href="/report/{rid}/download/srt">Subtitles (.SRT)</a>
                        <a class="btn" href="/report/{rid}/download/zip">Participant Transcript Bundle (.ZIP)</a>
                      </div>
                      <div class="exec-pre">{esc(str(rep.get("executive_summary") or ""))}</div>
                    </div>
                    """

            adhoc_list = portal.store.list_reports(kind="adhoc", limit=25)
            rows = []
            for r in adhoc_list:
                rid = esc(str(r["report_id"]))
                b_m = int(r["bucket_minutes"])
                gran = f"{b_m}m" if b_m > 0 else "Session"
                rows.append(
                    f'<tr><td><strong>{esc(str(r["title"]))}</strong><div class="muted">{esc(iv_lib.fmt_datetime(int(r["start_ms"])))} → {esc(iv_lib.fmt_clock(int(r["end_ms"])))}</div></td>'
                    f'<td>{esc(str(r.get("room_name") or r["camera_id"]))}</td>'
                    f"<td>{esc(gran)}</td>"
                    f'<td><a class="btn sec" target="_blank" href="/report/{rid}/view?print=1">Print PDF</a> '
                    f'<a class="btn sec" href="/report/{rid}/download/zip">Transcript .ZIP</a> '
                    f'<a class="btn sec" href="/adhoc?report_id={rid}">Details</a></td></tr>'
                )

            body = f"""
            {focus_html}
            <div class="card">
              <h2>Create Ad-Hoc Time-Range Report &amp; Participant Transcript Copy · 建立自訂時段報告及與會者書面紀錄副本</h2>
              <p class="muted">Assembles cached 15-minute &amp; 1-hour summaries plus the full verbatim transcript (printable HTML/PDF + TXT + SRT) for any camera and time window. Video recordings remain directly on your UniFi Protect DVR.</p>
              <form method="post" action="/adhoc/generate">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="row" style="margin-bottom:12px">
                  <div class="field">
                    <label>Room / Camera · 會談室鏡頭</label>
                    <select name="camera" required>{"".join(cam_opts)}</select>
                  </div>
                  <div class="field">
                    <label>Start Date &amp; Time · 開始時間</label>
                    <input type="datetime-local" name="start_dt" value="{esc(start_default)}" required/>
                  </div>
                  <div class="field">
                    <label>End Date &amp; Time · 結束時間</label>
                    <input type="datetime-local" name="end_dt" value="{esc(end_default)}" required/>
                  </div>
                </div>
                <div class="row" style="margin-bottom:12px">
                  <div class="field">
                    <label>Breakdown Granularity · 時間分段</label>
                    <select name="bucket">
                      <option value="15">15-Minute Summaries (每15分鐘分段)</option>
                      <option value="60">1-Hour Rollups from 15m (每1小時分段)</option>
                      <option value="0">Single Unified Session (單次完整會談)</option>
                    </select>
                  </div>
                  <div class="field">
                    <label>Summary Language · 報告語言</label>
                    <select name="lang">
                      <option value="bilingual"{" selected" if lang == "bilingual" else ""}>Bilingual (English + 繁體中文)</option>
                      <option value="en"{" selected" if lang == "en" else ""}>English</option>
                      <option value="zh-HK"{" selected" if lang == "zh-HK" else ""}>繁體中文 (Traditional Chinese)</option>
                    </select>
                  </div>
                  <div class="field">
                    <label>Meeting / Case Title (Optional) · 會談標題／檔案編號</label>
                    <input type="text" name="title" placeholder="e.g. Client Consultation #2026-108"/>
                  </div>
                </div>
                <div class="row">
                  <div class="field" style="flex:2">
                    <label>Attending Parties (Optional CSV) · 參與方姓名／代表</label>
                    <input type="text" name="parties" placeholder="e.g. Mr. Chan (Client), Ms. Lee (Manager)"/>
                  </div>
                  <button type="submit" class="btn">Generate Report &amp; Transcript Copy · 生成報告及書面副本</button>
                </div>
              </form>
            </div>
            <div class="card">
              <h3>Saved Ad-Hoc Reports &amp; Transcript Copies · 已儲存之自訂報告與副本</h3>
              {("<table><thead><tr><th>Title &amp; Window</th><th>Room / Camera</th><th>Mode</th><th>Downloads</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>") if rows else '<p class="muted">No ad-hoc reports generated yet.</p>'}
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Ad-Hoc & Transcript Copy", active_nav="adhoc", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        def _render_live(self, csrf: str, qs: dict[str, str], msg: str, err: str) -> None:
            cams = iv_lib.discover_cameras(portal.store)
            sel_cam = (qs.get("camera") or (cams[0]["camera_id"] if cams else "ALL")).strip()
            today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
            s_ms, e_ms = iv_lib.day_bounds_ms(today)

            cam_opts = []
            for c in cams:
                sel = " selected" if c["camera_id"] == sel_cam else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])} ({esc(c["camera_id"])}) [{c["transcript_count"]} stt]</option>')

            events, trans, aliases = ([], [], portal.store.list_party_aliases())
            if sel_cam and sel_cam != "ALL":
                events, trans, aliases = portal.store.query_window(sel_cam, s_ms, e_ms)

            with contextlib.closing(portal.store._connect()) as conn:
                s15_cnt = int(conn.execute("SELECT COUNT(*) FROM summaries_15m").fetchone()[0])
                s1h_cnt = int(conn.execute("SELECT COUNT(*) FROM summaries_1h").fetchone()[0])

            tr_html = "".join(
                f'<tr><td><code>{esc(iv_lib.fmt_clock(int(t["start_ms"]), with_seconds=True))}</code></td>'
                f'<td>{esc(str(t.get("source") or ""))}</td>'
                f'<td>{esc(str(t["text"]))}</td></tr>'
                for t in reversed(trans[-80:])
            )
            ev_html = "".join(
                f'<tr><td><code>{esc(iv_lib.fmt_clock(int(e["start_ms"]), with_seconds=True))}</code></td>'
                f'<td><span class="tag on">{esc(str(e["kind"]))}</span></td>'
                f'<td>{esc(str(e.get("summary_text") or ""))}</td></tr>'
                for e in reversed(events[-50:])
            )
            al_html = "".join(
                f'<tr><td>{esc(str(a["camera_id"]))}</td>'
                f'<td><strong>{esc(str(a["display_name"]))}</strong> {esc("(" + str(a["role_note"]) + ")" if a.get("role_note") else "")}</td>'
                f'<td>{esc(str(a.get("face_or_tag") or "Session Window"))}</td>'
                f'<td><form method="post" action="/live/delete-alias" style="margin:0">'
                f'<input type="hidden" name="csrf_token" value="{esc(csrf)}"/>'
                f'<input type="hidden" name="alias_id" value="{int(a["id"])}"/>'
                f'<button type="submit" class="btn sec">Remove</button></form></td></tr>'
                for a in aliases[:30]
            )

            body = f"""
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center">
                <div>
                  <h2 style="margin:0">Live Transcript Copies, 15m→1h Rollups &amp; Party Tagging ({esc(today)})</h2>
                  <div class="muted">Today on selected camera: <strong>{len(trans)}</strong> speech segments · <strong>{len(events)}</strong> actions · Total cached summaries: <strong>{s15_cnt}</strong> × 15m, <strong>{s1h_cnt}</strong> × 1h</div>
                </div>
                <div class="row">
                  <form method="get" action="/live" class="row">
                    <select name="camera" onchange="this.form.submit()">{"".join(cam_opts)}</select>
                    <button type="submit" class="btn sec">Refresh</button>
                  </form>
                  <form method="post" action="/live/rollup" style="margin:0">
                    <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                    <input type="hidden" name="camera" value="{esc(sel_cam)}"/>
                    <button type="submit" class="btn">Run 15m → 1h Summary Rollup Now</button>
                  </form>
                </div>
              </div>
            </div>

            <div class="row" style="align-items:stretch">
              <div class="card" style="flex:1;min-width:320px">
                <h3>Tag Attending Party / Face Alias · 登記訪客／與會者名稱</h3>
                <form method="post" action="/live/tag-party">
                  <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                  <input type="hidden" name="camera" value="{esc(sel_cam)}"/>
                  <div class="row" style="margin-bottom:10px">
                    <div class="field"><label>Party / Visitor Name</label><input type="text" name="display_name" placeholder="e.g. Mr. Wong" required/></div>
                    <div class="field"><label>Role / Company</label><input type="text" name="role_note" placeholder="e.g. Vendor Rep"/></div>
                  </div>
                  <div class="row" style="margin-bottom:10px">
                    <div class="field"><label>Start Time (blank=all day)</label><input type="time" name="start_time"/></div>
                    <div class="field"><label>End Time (blank=all day)</label><input type="time" name="end_time"/></div>
                    <div class="field"><label>Face ID Match (optional)</label><input type="text" name="face_or_tag" placeholder="Optional Face name"/></div>
                  </div>
                  <button type="submit" class="btn">Save Party Tag · 儲存訪客標記</button>
                </form>
                {('<table style="margin-top:12px"><thead><tr><th>Cam</th><th>Party</th><th>Scope</th><th></th></tr></thead><tbody>' + al_html + "</tbody></table>") if al_html else ""}
              </div>

              <div class="card" style="flex:1;min-width:320px">
                <h3>Log Room Consent / Action Note · 新增現場備註</h3>
                <form method="post" action="/live/add-note">
                  <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                  <input type="hidden" name="camera" value="{esc(sel_cam)}"/>
                  <div class="field" style="margin-bottom:10px">
                    <label>Note / Consent Record (logged at current timestamp)</label>
                    <input type="text" name="note_text" placeholder="e.g. All parties entered room and confirmed recording consent" required/>
                  </div>
                  <button type="submit" class="btn sec">Add Timestamped Note · 加入時間軸備註</button>
                </form>
              </div>
            </div>

            <div class="row" style="align-items:flex-start">
              <div class="card" style="flex:3;min-width:340px">
                <h3>Copied Verbatim Speech Transcripts · 語音逐字稿紀錄</h3>
                {("<table><thead><tr><th>Time</th><th>Source</th><th>Verbatim Speech</th></tr></thead><tbody>" + tr_html + "</tbody></table>") if tr_html else '<p class="muted">No speech segments recorded today for this camera yet.</p>'}
              </div>
              <div class="card" style="flex:2;min-width:300px">
                <h3>Copied Room Actions &amp; Detections · 畫面動作紀錄</h3>
                {("<table><thead><tr><th>Time</th><th>Type</th><th>Observation</th></tr></thead><tbody>" + ev_html + "</tbody></table>") if ev_html else '<p class="muted">No action events recorded today for this camera yet.</p>'}
              </div>
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Live Transcripts & Parties", active_nav="live", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        def _render_settings(self, csrf: str, msg: str, err: str) -> None:
            cams = iv_lib.discover_cameras(portal.store)
            st = portal.store.get_settings()

            cam_rows = []
            for c in cams:
                cid = esc(c["camera_id"])
                lg = c["summary_lang"]
                cam_rows.append(f"""
                <tr>
                  <td><strong><code>{cid}</code></strong><br/><span class="muted">{int(c["transcript_count"])} transcripts · {int(c["event_count"])} actions</span></td>
                  <td colspan="4">
                    <form method="post" action="/settings/room" class="row" style="align-items:center">
                      <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                      <input type="hidden" name="camera_id" value="{cid}"/>
                      <label><input type="checkbox" name="enabled" value="1"{" checked" if c["enabled"] else ""}/> Include in Daily Report</label>
                      <input type="text" name="room_name" value="{esc(c["room_name"])}" placeholder="Room Name (e.g. Interview Room 1)" style="width:220px"/>
                      <input type="text" name="protect_camera_id" value="{esc(c.get("protect_camera_id") or "")}" placeholder="Optional Protect 24-hex ID" style="width:210px"/>
                      <select name="summary_lang">
                        <option value="bilingual"{" selected" if lg == "bilingual" else ""}>Bilingual</option>
                        <option value="en"{" selected" if lg == "en" else ""}>English</option>
                        <option value="zh-HK"{" selected" if lg == "zh-HK" else ""}>繁體中文</option>
                      </select>
                      <button type="submit" class="btn">Save</button>
                    </form>
                  </td>
                </tr>
                """)

            def_lang = st.get("default_summary_lang", "bilingual")
            body = f"""
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
                <div>
                  <h2 style="margin:0">Camera Room Labels &amp; Daily Report Scope · 鏡頭房間名稱與報告範圍</h2>
                  <div class="muted">Every camera's speech transcripts &amp; actions are copied passively into SQLite (0 extra video processes, 0 MP4 duplication). Assign friendly room names below.</div>
                </div>
                <form method="post" action="/settings/backfill" style="margin:0">
                  <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                  <button type="submit" class="btn sec">Import Historical Transcripts from Keystone DB</button>
                </form>
              </div>
              <table>
                <thead><tr><th>Camera ID &amp; Records</th><th colspan="4">Room Display Name &amp; Language</th></tr></thead>
                <tbody>{"".join(cam_rows) or '<tr><td colspan="5" class="muted">No cameras discovered yet.</td></tr>'}</tbody>
              </table>
            </div>

            <div class="card">
              <h2>15m → 1h Automatic Rollup &amp; Daily Schedule · 自動每15分鐘／每小時摘要排程</h2>
              <form method="post" action="/settings/global">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="row" style="margin-bottom:12px">
                  <div class="field">
                    <label>Auto 15-Min &amp; 1-Hour Summary Rollups</label>
                    <select name="rollup_auto_enabled">
                      <option value="1"{" selected" if st.get("rollup_auto_enabled", "1") == "1" else ""}>Enabled (:00/:15/:30/:45 → hourly)</option>
                      <option value="0"{" selected" if st.get("rollup_auto_enabled") == "0" else ""}>Manual Only</option>
                    </select>
                  </div>
                  <div class="field">
                    <label>Auto-Assemble Daily Report</label>
                    <select name="daily_auto_enabled">
                      <option value="1"{" selected" if st.get("daily_auto_enabled", "1") == "1" else ""}>Enabled (自動生成)</option>
                      <option value="0"{" selected" if st.get("daily_auto_enabled") == "0" else ""}>Disabled (手動)</option>
                    </select>
                  </div>
                  <div class="field">
                    <label>Daily Report Time (HH:MM)</label>
                    <input type="time" name="daily_report_time" value="{esc(st.get("daily_report_time", "23:55"))}" required/>
                  </div>
                  <div class="field">
                    <label>Default Summary Language</label>
                    <select name="default_summary_lang">
                      <option value="bilingual"{" selected" if def_lang == "bilingual" else ""}>Bilingual (EN + 繁體中文)</option>
                      <option value="en"{" selected" if def_lang == "en" else ""}>English</option>
                      <option value="zh-HK"{" selected" if def_lang == "zh-HK" else ""}>繁體中文</option>
                    </select>
                  </div>
                </div>
                <div class="field" style="margin-bottom:12px">
                  <label>Official Room Consent Banner (printed on Management &amp; Participant Transcript Copies)</label>
                  <textarea name="default_consent_notice" rows="2">{esc(st.get("default_consent_notice", iv_lib.DEFAULT_CONSENT_NOTICE))}</textarea>
                </div>
                <button type="submit" class="btn">Save Schedule &amp; Policy · 儲存設定</button>
              </form>
            </div>

            <div class="card">
              <h2>Change Portal PIN / Password · 更改登入密碼</h2>
              <form method="post" action="/settings/pin" class="row">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="field"><label>New PIN / Password (4–64 chars)</label><input type="password" name="new_pin" minlength="4" maxlength="64" required/></div>
                <div class="field"><label>Confirm New PIN / Password</label><input type="password" name="confirm_pin" minlength="4" maxlength="64" required/></div>
                <button type="submit" class="btn sec">Update PIN · 更新密碼</button>
              </form>
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Cameras & Schedule", active_nav="settings", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        # --------------------------------------------------------------
        # HTTP POST Routes
        # --------------------------------------------------------------

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            route = parsed.path.rstrip("/") or "/"
            form = self._read_form()

            if route == "/setup-pin":
                if portal.store.has_portal_secret():
                    self._redirect("/login")
                    return
                p1 = form.get("pin", "").strip()
                p2 = form.get("pin_confirm", "").strip()
                if p1 != p2:
                    self._redirect("/setup-pin?" + urlencode({"err": "PIN confirmation did not match."}))
                    return
                try:
                    portal.store.set_portal_secret(p1)
                except ValueError as exc:
                    self._redirect("/setup-pin?" + urlencode({"err": str(exc)}))
                    return
                tok, _ = portal.sessions.create_session()
                cookie = f"{SESSION_COOKIE}={tok}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_TTL_SECONDS}"
                self._redirect("/daily?" + urlencode({"msg": "Portal PIN configured."}), extra_headers={"Set-Cookie": cookie})
                return

            if route == "/login":
                ip = self._client_ip()
                wait_s = portal.sessions.check_lockout(ip)
                if wait_s:
                    self._redirect("/login?" + urlencode({"err": f"Locked out for {wait_s}s after repeated failed attempts."}))
                    return
                if portal.store.verify_portal_secret(form.get("pin", "")):
                    portal.sessions.clear_failures(ip)
                    tok, _ = portal.sessions.create_session()
                    cookie = f"{SESSION_COOKIE}={tok}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_TTL_SECONDS}"
                    self._redirect("/daily", extra_headers={"Set-Cookie": cookie})
                else:
                    lock_s = portal.sessions.record_failure(ip)
                    msg = f"Invalid PIN. Locked for {lock_s}s." if lock_s else "Invalid PIN or password."
                    self._redirect("/login?" + urlencode({"err": msg}))
                return

            csrf = self._require_auth()
            if csrf is None:
                return
            if not self._verify_csrf(form, csrf):
                self._send_html(403, "<h1>403 Invalid CSRF Token</h1>")
                return

            if route == "/logout":
                portal.sessions.destroy(self._session_token())
                cookie = f"{SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0"
                self._redirect("/login?" + urlencode({"msg": "Signed out."}), extra_headers={"Set-Cookie": cookie})
                return

            if route == "/daily/generate":
                date_str = form.get("date", "").strip() or dt.datetime.now().astimezone().strftime("%Y-%m-%d")
                bucket = 15 if form.get("bucket") == "15" else 60
                cam = form.get("camera", "ALL").strip() or "ALL"
                lang = form.get("lang", "bilingual").strip()
                try:
                    iv_lib.generate_daily_report(
                        portal.store,
                        date_str=date_str,
                        bucket_minutes=bucket,
                        camera_id=cam,
                        summary_lang=lang,
                        llm_fn=portal.llm_fn,
                    )
                    self._redirect("/daily?" + urlencode({
                        "date": date_str, "camera": cam, "bucket": str(bucket), "lang": lang,
                        "msg": f"Generated {bucket}-minute daily report for {date_str}.",
                    }))
                except Exception as exc:
                    self._redirect("/daily?" + urlencode({"date": date_str, "err": str(exc)}))
                return

            if route == "/adhoc/generate":
                cam = form.get("camera", "").strip()
                try:
                    s_ms = iv_lib.parse_user_datetime(form.get("start_dt", ""))
                    e_ms = iv_lib.parse_user_datetime(form.get("end_dt", ""))
                    b_raw = int(form.get("bucket") or 15)
                    bucket = b_raw if b_raw in (15, 60, 0) else 15
                    parties = [p.strip() for p in (form.get("parties") or "").split(",") if p.strip()]
                    rep = iv_lib.generate_adhoc_report(
                        portal.store,
                        camera_id=cam,
                        start_ms=s_ms,
                        end_ms=e_ms,
                        bucket_minutes=bucket,
                        summary_lang=form.get("lang", "bilingual"),
                        title=form.get("title", ""),
                        explicit_parties=parties,
                        llm_fn=portal.llm_fn,
                    )
                    self._redirect("/adhoc?" + urlencode({
                        "report_id": rep["report_id"],
                        "msg": "Report & Participant Transcript Copy generated.",
                    }))
                except Exception as exc:
                    self._redirect("/adhoc?" + urlencode({"err": str(exc)}))
                return

            if route == "/live/rollup":
                cam = form.get("camera", "ALL").strip()
                stats = iv_lib.run_periodic_rollups(portal.store, lookback_hours=24, llm_fn=portal.llm_fn)
                self._redirect("/live?" + urlencode({
                    "camera": cam,
                    "msg": f"Completed rollup across {stats['cameras']} active camera(s): {stats['slots_15m']} x 15m summaries -> {stats['slots_1h']} x 1h rollups.",
                }))
                return

            if route == "/live/tag-party":
                cam = form.get("camera", "*").strip() or "*"
                today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
                try:
                    s_ms = iv_lib.parse_user_datetime(form["start_time"], default_date=today) if form.get("start_time") else 0
                    e_ms = iv_lib.parse_user_datetime(form["end_time"], default_date=today) if form.get("end_time") else 0
                    portal.store.add_party_alias(
                        camera_id=cam,
                        display_name=form.get("display_name", ""),
                        role_note=form.get("role_note", ""),
                        face_or_tag=form.get("face_or_tag", ""),
                        start_ms=s_ms,
                        end_ms=e_ms,
                    )
                    self._redirect("/live?" + urlencode({"camera": cam, "msg": "Party tag saved."}))
                except Exception as exc:
                    self._redirect("/live?" + urlencode({"camera": cam, "err": str(exc)}))
                return

            if route == "/live/delete-alias":
                with contextlib.suppress(ValueError):
                    portal.store.delete_party_alias(int(form.get("alias_id") or 0))
                self._redirect("/live?" + urlencode({"msg": "Party tag removed."}))
                return

            if route == "/live/add-note":
                cam = form.get("camera", "").strip()
                txt = form.get("note_text", "").strip()
                if cam and txt:
                    ts = iv_lib.now_ms()
                    portal.store.add_timeline_event(
                        camera_id=cam, start_ms=ts, end_ms=ts, kind="note", summary_text=f"Note: {txt}"
                    )
                self._redirect("/live?" + urlencode({"camera": cam, "msg": "Room note recorded."}))
                return

            if route == "/settings/room":
                cid = form.get("camera_id", "").strip()
                if cid:
                    portal.store.upsert_room(
                        cid,
                        room_name=form.get("room_name", "").strip() or None,
                        enabled=(form.get("enabled") == "1"),
                        summary_lang=form.get("summary_lang", "bilingual"),
                        protect_camera_id=form.get("protect_camera_id", "").strip() or None,
                    )
                self._redirect("/settings?" + urlencode({"msg": f"Saved camera settings for {cid}."}))
                return

            if route == "/settings/backfill":
                imported = portal.store.backfill_from_activity_db()
                self._redirect("/settings?" + urlencode({
                    "msg": f"Imported {imported['transcripts']} transcripts and {imported['events']} actions from Keystone activity DB.",
                }))
                return

            if route == "/settings/global":
                portal.store.set_settings({
                    "rollup_auto_enabled": "1" if form.get("rollup_auto_enabled") == "1" else "0",
                    "daily_auto_enabled": "1" if form.get("daily_auto_enabled") == "1" else "0",
                    "daily_report_time": form.get("daily_report_time", "23:55").strip() or "23:55",
                    "default_summary_lang": form.get("default_summary_lang", "bilingual"),
                    "default_consent_notice": form.get("default_consent_notice", "").strip() or iv_lib.DEFAULT_CONSENT_NOTICE,
                })
                self._redirect("/settings?" + urlencode({"msg": "Saved 15m->1h rollup & daily report schedule."}))
                return

            if route == "/settings/pin":
                p1 = form.get("new_pin", "").strip()
                p2 = form.get("confirm_pin", "").strip()
                if p1 != p2:
                    self._redirect("/settings?" + urlencode({"err": "New PIN confirmation did not match."}))
                    return
                try:
                    portal.store.set_portal_secret(p1)
                    self._redirect("/settings?" + urlencode({"msg": "Portal PIN updated."}))
                except ValueError as exc:
                    self._redirect("/settings?" + urlencode({"err": str(exc)}))
                return

            self._send_html(404, "<h1>404 Not Found</h1>")

    return PortalHandler


def build_server(
    store: iv_lib.InterviewStore,
    *,
    bind_host: str = "0.0.0.0",
    port: int = 8090,
    start_scheduler: bool = True,
    llm_fn: Callable[..., str | None] | None = None,
) -> tuple[ThreadingHTTPServer, InterviewPortalApp]:
    portal = InterviewPortalApp(store, llm_fn=llm_fn)
    if start_scheduler:
        portal.start_scheduler()
    httpd = ThreadingHTTPServer((bind_host, port), make_handler_class(portal))
    return httpd, portal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Keystone Per-Camera Transcript & 15m->1h Report Web Portal")
    parser.add_argument("--keystone-dir", default="", help="Keystone root directory (default: $KEYSTONE_DIR or /opt/keystone)")
    parser.add_argument("--bind", default=os.environ.get("KEYSTONE_INTERVIEW_BIND", "0.0.0.0"), help="Listen address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("KEYSTONE_INTERVIEW_PORT", "8090")), help="TCP port (default: 8090)")
    parser.add_argument("--no-scheduler", action="store_true", help="Disable background 15m->1h & daily report scheduler")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    paths = iv_lib.resolve_interview_paths(keystone_dir=args.keystone_dir or None)
    store = iv_lib.InterviewStore(paths)
    host_reports = paths.keystone_dir / "reports"
    if not host_reports.exists() and paths.keystone_dir.is_dir():
        with contextlib.suppress(OSError):
            host_reports.symlink_to(paths.reports_dir)

    httpd, portal = build_server(
        store,
        bind_host=args.bind,
        port=args.port,
        start_scheduler=not args.no_scheduler,
    )
    LOG.info(
        "Keystone Transcript & Action Report Portal listening on http://%s:%d (DB: %s)",
        args.bind,
        args.port,
        paths.db_path,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        portal.stop_scheduler()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
