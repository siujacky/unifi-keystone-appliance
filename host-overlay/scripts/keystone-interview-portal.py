#!/usr/bin/env python3
"""Per-Camera Interactive Zoom Timeline (Hourly -> 15-Min -> Raw Script) & Report Web Portal (:8090).

- Raw speech transcripts preserve whatever language is spoken (auto-detected across 100+ languages by Whisper Large-v3).
- Every 15-minute summary and 1-hour rollup (synthesized from the 15-minute summaries) is generated in English.
- Video remains on the UniFi Protect DVR (zero duplicate MP4 storage or extra video processes).
"""

from __future__ import annotations

import argparse
import base64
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
import subprocess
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
import keystone_config_lib as cfg_lib  # noqa: E402
import web_console_lib as wc_lib  # noqa: E402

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

    def clear_all(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._failures.clear()


def _portal_shell_html(
    *,
    title: str,
    active_nav: str,
    body_html: str,
    csrf_token: str = "",
    flash_msg: str = "",
    flash_err: str = "",
    authenticated: bool = True,
    wide_wrap: bool = False,
) -> str:
    esc = html.escape
    nav_html = ""
    csrf_meta = f'<meta name="csrf-token" content="{esc(csrf_token)}"/>' if (authenticated and csrf_token) else ""
    if authenticated:
        tabs = [
            ("monitor", "/monitor", "NOC Monitor"),
            ("config", "/config", "Appliance Config"),
            ("wizard", "/wizard", "Setup Wizard"),
            ("timeline", "/timeline", "Camera Timeline"),
            ("daily", "/daily", "Daily Reports"),
            ("adhoc", "/adhoc", "Ad-Hoc Copy"),
            ("live", "/live", "Parties & Notes"),
            ("settings", "/settings", "Rooms & Schedule"),
        ]
        links = "".join(
            f'<a class="nav-link{" active" if key == active_nav else ""}" href="{href}">{esc(label)}</a>'
            for key, href, label in tabs
        )
        nav_html = f"""
        <nav class="topbar">
          <div class="brand">Keystone Appliance Console &amp; Report Portal <span>NOC Monitor · 8-Tab Config · English 15m → 1h Reports</span></div>
          <div class="nav-links">{links}</div>
          <form method="post" action="/logout" style="margin:0">
            <input type="hidden" name="csrf_token" value="{esc(csrf_token)}"/>
            <button type="submit" class="btn-ghost">Sign Out</button>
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
{csrf_meta}
<title>{esc(title)} — Keystone Appliance Portal</title>
<style>
  :root {{
    --bg: #f1f5f9; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --line: #cbd5e1; --brand: #1e3a8a; --brand-hover: #1d4ed8;
    --ok-bg: #dcfce7; --ok-ink: #166534; --err-bg: #fee2e2; --err-ink: #991b1b;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--ink);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans", sans-serif;
  }}
  .topbar {{
    background: #0f172a; color: #fff; padding: 12px 22px;
    display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap;
  }}
  .brand {{ font-weight: 700; font-size: 16px; }}
  .brand span {{ color: #93c5fd; font-weight: 500; font-size: 12.5px; margin-left: 8px; }}
  .nav-links {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .nav-link {{
    color: #cbd5e1; text-decoration: none; padding: 7px 12px; border-radius: 6px; font-weight: 600; font-size: 13px;
  }}
  .nav-link:hover {{ background: #1e293b; color: #fff; }}
  .nav-link.active {{ background: #2563eb; color: #fff; }}
  .wrap {{ max-width: 1260px; margin: 18px auto; padding: 0 18px 44px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 20px; margin-bottom: 16px; }}
  .card h2 {{ margin: 0 0 10px; font-size: 17px; color: var(--brand); }}
  .card h3 {{ margin: 0 0 8px; font-size: 15px; }}
  .alert {{ padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; font-weight: 600; }}
  .alert.ok {{ background: var(--ok-bg); color: var(--ok-ink); border: 1px solid #86efac; }}
  .alert.err {{ background: var(--err-bg); color: var(--err-ink); border: 1px solid #fca5a5; }}
  .row {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: flex-end; }}
  .field {{ display: flex; flex-direction: column; gap: 4px; min-width: 160px; flex: 1; }}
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
  .btn.sm {{ padding: 5px 10px; font-size: 12px; }}
  .btn-ghost {{ background: transparent; border: 1px solid #475569; color: #e2e8f0; border-radius: 6px; padding: 6px 11px; cursor: pointer; font-size: 12.5px; }}
  .pills {{ display: inline-flex; border: 1px solid var(--line); border-radius: 7px; overflow: hidden; background: #fff; }}
  .pill {{ padding: 7px 13px; text-decoration: none; color: var(--ink); background: #fff; font-weight: 600; font-size: 13px; border: 0; cursor: pointer; }}
  .pill:hover {{ background: #f1f5f9; }}
  .pill.active {{ background: var(--brand); color: #fff; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 9px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; font-weight: 700; color: #334155; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; margin: 1px 4px 1px 0; }}
  .tag.on {{ background: #dcfce7; color: #166534; }}
  .tag.off {{ background: #f1f5f9; color: #64748b; }}
  .tag.party {{ background: #dbeafe; color: #1e40af; }}
  .tag.speech {{ background: #d1fae5; color: #065f46; }}
  .muted {{ color: var(--muted); font-size: 12.5px; }}
  .exec-pre {{ white-space: pre-wrap; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .login-box {{ max-width: 440px; margin: 64px auto; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}

  /* Interactive 3-Level Zoom Timeline Styles */
  .sticky-zoom {{
    position: sticky; top: 0; z-index: 20;
    background: rgba(255, 255, 255, 0.96); backdrop-filter: blur(6px);
    border: 1px solid var(--line); border-radius: 10px; padding: 12px 16px; margin-bottom: 16px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
  }}
  .date-chips {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }}
  .date-chip {{
    font-size: 12px; padding: 3px 9px; border-radius: 999px; border: 1px solid var(--line);
    background: #f8fafc; color: #334155; text-decoration: none; font-weight: 600;
  }}
  .date-chip.active {{ background: #dbeafe; border-color: #2563eb; color: #1e40af; }}
  .cam-lane {{ border: 1px solid var(--line); border-radius: 10px; background: #fff; padding: 14px 18px; margin-bottom: 16px; }}
  .cam-head {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }}
  .cam-title {{ font-size: 16px; font-weight: 700; color: var(--brand); }}
  .ruler-wrap {{
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px 6px;
    margin-bottom: 12px; user-select: none;
  }}
  .ruler-track {{
    display: grid; grid-template-columns: repeat(96, 1fr); gap: 1px; height: 24px;
    border-radius: 4px; overflow: hidden; background: #e2e8f0; cursor: zoom-in;
  }}
  .q-cell {{ background: #f1f5f9; transition: transform 0.08s ease, background 0.12s; position: relative; }}
  .q-cell.has-action {{ background: #93c5fd; }}
  .q-cell.has-speech {{ background: #059669; }}
  .q-cell.in-focus {{ box-shadow: inset 0 0 0 2px #1e3a8a; }}
  .q-cell:hover {{ filter: brightness(0.88); }}
  .ruler-hours {{
    display: grid; grid-template-columns: repeat(24, 1fr); font-size: 10.5px; color: #64748b;
    margin-top: 4px; font-variant-numeric: tabular-nums;
  }}
  .tl-spine {{ position: relative; padding-left: 18px; border-left: 2px solid #cbd5e1; margin-left: 6px; display: flex; flex-direction: column; gap: 10px; }}
  .tl-node {{
    position: relative; border: 1px solid #e2e8f0; border-radius: 8px; padding: 11px 14px; background: #fff;
    transition: border-color 0.12s, box-shadow 0.12s;
  }}
  .tl-node.clickable {{ cursor: zoom-in; }}
  .tl-node.clickable:hover {{ border-color: #2563eb; box-shadow: 0 2px 6px rgba(37, 99, 235, 0.1); }}
  .tl-node::before {{
    content: ""; position: absolute; left: -24px; top: 15px; width: 10px; height: 10px;
    border-radius: 50%; background: #2563eb; border: 2px solid #fff; box-shadow: 0 0 0 1px #2563eb;
  }}
  .tl-node.has-speech::before {{ background: #059669; box-shadow: 0 0 0 1px #059669; }}
  .tl-node-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 5px; }}
  .tl-time {{ font-weight: 700; font-size: 14px; color: #0f172a; font-variant-numeric: tabular-nums; }}
  .tl-topics {{ margin: 4px 0 0; padding-left: 18px; }}
  .tl-topics li {{ margin-bottom: 2px; }}
  .tl-hint {{ font-size: 11.5px; color: #2563eb; font-weight: 600; }}
  .raw-line {{
    display: flex; gap: 10px; align-items: baseline; padding: 6px 10px; border-radius: 6px;
    font-size: 13.5px; border-left: 3px solid #cbd5e1; background: #f8fafc;
  }}
  .raw-line.speech {{ background: #ecfdf5; border-left-color: #059669; }}
  .raw-line.action {{ background: #f8fafc; border-left-color: #64748b; color: #334155; font-size: 12.5px; }}
  .raw-ts {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #475569; flex-shrink: 0; }}
  .focus-bar {{
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 6px; padding: 6px 10px; margin-bottom: 10px; font-size: 12.5px;
  }}
{wc_lib.CONSOLE_EXTRA_CSS}
</style>
</head>
<body>
{nav_html}
<main class="wrap{" wide" if wide_wrap else ""}">
  {banners}
  {body_html}
</main>
{wc_lib.CONSOLE_GLOBAL_MODAL_AND_JS if authenticated else ""}
</body>
</html>
"""


class InterviewPortalApp:
    def __init__(
        self,
        store: iv_lib.InterviewStore,
        *,
        llm_fn: Callable[..., str | None] | None = None,
        app_paths: cfg_lib.AppliancePaths | None = None,
        cmd_runner: Callable[[list[str], int], subprocess.CompletedProcess[str]] | None = None,
        synchronous_jobs: bool = False,
    ) -> None:
        self.store = store
        self.sessions = SessionManager()
        self.llm_fn = llm_fn
        self._store_lock = threading.RLock()
        if app_paths is None:
            app_paths = cfg_lib.AppliancePaths(
                keystone_dir=store.paths.keystone_dir,
                appliance_state_path=store.paths.appliance_state_path,
            )
        self.console = wc_lib.WebConsoleBackend(
            app_paths,
            cmd_runner=cmd_runner,
            synchronous_jobs=synchronous_jobs,
        )
        self._stop_event = threading.Event()
        self._scheduler_thread: threading.Thread | None = None

    def default_landing_route(self) -> str:
        with contextlib.suppress(Exception):
            if not cfg_lib.load_appliance_meta(self.console.paths).setup_completed:
                return "/wizard"
        return "/monitor"

    def reinit_store_after_factory_reset(self) -> None:
        with self._store_lock:
            self.store.paths.ensure_dirs()
            self.store = iv_lib.InterviewStore(self.store.paths)
            self.sessions.clear_all()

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

                if st.get("rollup_auto_enabled", "1") == "1" and cur_15m_boundary != last_checked_15m_slot:
                    stats = iv_lib.run_periodic_rollups(
                        self.store, lookback_hours=6, up_to_ms=cur_ms, summary_lang="en", llm_fn=self.llm_fn
                    )
                    last_checked_15m_slot = cur_15m_boundary
                    if stats["slots_15m"] or stats["slots_1h"]:
                        LOG.info("Periodic English summary rollup: %d x 15m slots -> %d x 1h rollups",
                                 stats["slots_15m"], stats["slots_1h"])

                if st.get("daily_auto_enabled", "1") != "1":
                    continue
                target_hhmm = st.get("daily_report_time", "23:55").strip() or "23:55"
                now_local = dt.datetime.now().astimezone()
                today = now_local.strftime("%Y-%m-%d")
                if now_local.strftime("%H:%M") >= target_hhmm and st.get("last_daily_run_date") != today:
                    LOG.info("Generating scheduled daily 15-min & 1-hour English management reports for %s", today)
                    for bucket in (60, 15):
                        iv_lib.generate_daily_report(
                            self.store, date_str=today, bucket_minutes=bucket, camera_id="ALL",
                            summary_lang="en", llm_fn=self.llm_fn,
                        )
                        for cam in iv_lib.discover_cameras(self.store):
                            if cam["enabled"] and (cam["transcript_count"] > 0 or cam["event_count"] > 0):
                                iv_lib.generate_daily_report(
                                    self.store,
                                    date_str=today,
                                    bucket_minutes=bucket,
                                    camera_id=str(cam["camera_id"]),
                                    summary_lang="en",
                                    llm_fn=self.llm_fn,
                                )
                    self.store.set_settings({"last_daily_run_date": today})
            except Exception as exc:
                LOG.warning("Interview scheduler tick error: %s", exc)


_TIMELINE_JS = r"""
(function() {
  const rawEl = document.getElementById("timeline-payload");
  if (!rawEl) return;
  const DATA = JSON.parse(rawEl.textContent);
  const container = document.getElementById("camera-lanes");
  const globalSlider = document.getElementById("global-zoom-slider");
  const globalPills = document.querySelectorAll("[data-global-zoom]");
  const hideIdleChk = document.getElementById("hide-idle-cams");
  const rawSpeechOnlyChk = document.getElementById("raw-speech-only");

  const LEVEL_NAMES = {1: "Hourly", 2: "15-Min", 3: "Raw Script"};
  // Per-camera state: { zoom: 1|2|3, focusHour: null|0..23, focusQuarter: null|0..95 }
  const camState = {};
  let globalZoom = 1;

  for (const cam of DATA.cameras) {
    camState[cam.camera_id] = { zoom: 1, focusHour: null, focusQuarter: null };
  }

  function esc(s) {
    const d = document.createElement("div");
    d.textContent = s == null ? "" : String(s);
    return d.innerHTML;
  }

  function pad2(n) { return String(n).padStart(2, "0"); }

  function quarterRangeLabel(q) {
    const h = Math.floor(q / 4), m = (q % 4) * 15;
    const endMin = m + 15;
    const eh = endMin === 60 ? h + 1 : h;
    const em = endMin === 60 ? 0 : endMin;
    return pad2(h) + ":" + pad2(m) + " – " + pad2(eh) + ":" + pad2(em);
  }

  function hourRangeLabel(h) {
    return pad2(h) + ":00 – " + pad2(h + 1) + ":00";
  }

  function adhocUrlFor(cam, st) {
    let startHHMM = "00:00", endHHMM = "23:59";
    if (st.focusQuarter !== null) {
      const h = Math.floor(st.focusQuarter / 4), m = (st.focusQuarter % 4) * 15;
      const endTotal = h * 60 + m + 15;
      startHHMM = pad2(h) + ":" + pad2(m);
      endHHMM = endTotal >= 1440 ? "23:59" : (pad2(Math.floor(endTotal / 60)) + ":" + pad2(endTotal % 60));
    } else if (st.focusHour !== null) {
      startHHMM = pad2(st.focusHour) + ":00";
      endHHMM = st.focusHour >= 23 ? "23:59" : (pad2(st.focusHour + 1) + ":00");
    }
    const params = new URLSearchParams({
      camera: cam.camera_id,
      start_dt: DATA.date + "T" + startHHMM,
      end_dt: DATA.date + "T" + endHHMM,
      bucket: st.zoom === 1 ? "60" : (st.zoom === 2 ? "15" : "0")
    });
    return "/adhoc?" + params.toString();
  }

  function setGlobalZoom(z) {
    globalZoom = Math.max(1, Math.min(3, Number(z) || 1));
    if (globalSlider) globalSlider.value = String(globalZoom);
    globalPills.forEach(btn => {
      btn.classList.toggle("active", Number(btn.dataset.globalZoom) === globalZoom);
    });
    for (const cid of Object.keys(camState)) {
      camState[cid].zoom = globalZoom;
      if (globalZoom === 1) {
        camState[cid].focusHour = null;
        camState[cid].focusQuarter = null;
      } else if (globalZoom === 2) {
        camState[cid].focusQuarter = null;
      }
    }
    renderAll();
  }

  function zoomCamera(cid, newZoom, anchorHour, anchorQuarter) {
    const st = camState[cid];
    if (!st) return;
    const clamped = Math.max(1, Math.min(3, newZoom));
    st.zoom = clamped;
    if (clamped === 1) {
      st.focusHour = null;
      st.focusQuarter = null;
    } else if (clamped === 2) {
      if (anchorHour !== undefined && anchorHour !== null) st.focusHour = anchorHour;
      st.focusQuarter = null;
    } else if (clamped === 3) {
      if (anchorQuarter !== undefined && anchorQuarter !== null) {
        st.focusQuarter = anchorQuarter;
        st.focusHour = Math.floor(anchorQuarter / 4);
      } else if (anchorHour !== undefined && anchorHour !== null) {
        st.focusHour = anchorHour;
      }
    }
    renderAll();
  }

  function renderCameraLane(cam) {
    const st = camState[cam.camera_id];
    const qMap = {};
    for (const s15 of cam.slots_15m) {
      qMap[s15.quarter_index] = s15;
    }

    // 1. 96-quarter (24h) visual ruler
    let cellsHtml = "";
    for (let q = 0; q < 96; q++) {
      const slot = qMap[q];
      const h = Math.floor(q / 4);
      let cls = "q-cell";
      if (slot) {
        cls += slot.transcript_count > 0 ? " has-speech" : " has-action";
      }
      const inFocus = (st.focusQuarter !== null && st.focusQuarter === q) ||
                      (st.focusQuarter === null && st.focusHour !== null && st.focusHour === h);
      if (inFocus) cls += " in-focus";
      const tip = quarterRangeLabel(q) + (slot ? (" · " + slot.transcript_count + " speech, " + slot.event_count + " actions") : " · idle");
      cellsHtml += '<div class="' + cls + '" data-q="' + q + '" title="' + esc(tip) + '"></div>';
    }
    let hoursLabels = "";
    for (let h = 0; h < 24; h++) {
      hoursLabels += "<span>" + (h % 2 === 0 ? pad2(h) : "") + "</span>";
    }

    // 2. Focus breadcrumb bar when zoomed or filtered
    let focusHtml = "";
    if (st.zoom > 1 || st.focusHour !== null || st.focusQuarter !== null) {
      let scopeTxt = "Full 24h Day";
      if (st.focusQuarter !== null) scopeTxt = quarterRangeLabel(st.focusQuarter) + " (15-Min Window)";
      else if (st.focusHour !== null) scopeTxt = hourRangeLabel(st.focusHour) + " (1-Hour Window)";
      focusHtml = '<div class="focus-bar">' +
        '<strong>View: ' + esc(LEVEL_NAMES[st.zoom]) + '</strong> · <span>Scope: ' + esc(scopeTxt) + '</span>' +
        '<span style="flex:1"></span>' +
        (st.zoom > 1 ? '<button type="button" class="btn sec sm" data-act="zoom-out">← Zoom Out (' + esc(LEVEL_NAMES[st.zoom - 1]) + ')</button>' : '') +
        ((st.focusHour !== null || st.focusQuarter !== null) ? '<button type="button" class="btn sec sm" data-act="clear-focus">Show All 24h</button>' : '') +
        '<a class="btn sm" href="' + esc(adhocUrlFor(cam, st)) + '">Export Copy for Window</a>' +
        '</div>';
    }

    // 3. Render content according to semantic zoom level (1 = Hourly, 2 = 15-Min, 3 = Raw Script)
    let bodyHtml = "";
    if (st.zoom === 1) {
      if (!cam.hourly.length) {
        bodyHtml = '<div class="muted">No conversations or room actions recorded on this date.</div>';
      } else {
        bodyHtml = '<div class="tl-spine">' + cam.hourly.map(h => {
          const parties = (h.parties || []).map(p => '<span class="tag party">' + esc(p) + '</span>').join("");
          const topics = (h.topics || []).map(t => "<li>" + esc(t) + "</li>").join("");
          const spBadge = h.transcript_count > 0
            ? '<span class="tag speech">' + h.transcript_count + ' speech</span>'
            : '<span class="tag off">' + h.event_count + ' actions</span>';
          return '<div class="tl-node clickable' + (h.transcript_count > 0 ? ' has-speech' : '') + '" data-drill-hour="' + h.hour_index + '">' +
            '<div class="tl-node-head">' +
              '<div><span class="tl-time">' + esc(h.slot_label) + '</span> ' + spBadge +
              ' <span class="muted">(' + h.active_15m_slots + '/4 active 15m slots)</span> ' + parties + '</div>' +
              '<span class="tl-hint">Click or Zoom In (+) for 15-Min →</span>' +
            '</div>' +
            '<div class="muted">Actions: ' + esc(h.actions_summary || "—") + '</div>' +
            (topics ? '<ul class="tl-topics">' + topics + '</ul>' : '') +
          '</div>';
        }).join("") + '</div>';
      }
    } else if (st.zoom === 2) {
      const list15 = cam.slots_15m.filter(s => st.focusHour === null || s.hour_index === st.focusHour);
      if (!list15.length) {
        bodyHtml = '<div class="muted">No 15-minute activity in this window. Click "Show All 24h" or another green/blue bar on the ruler above.</div>';
      } else {
        bodyHtml = '<div class="tl-spine">' + list15.map(s => {
          const parties = (s.parties || []).map(p => '<span class="tag party">' + esc(p) + '</span>').join("");
          const topics = (s.topics || []).map(t => "<li>" + esc(t) + "</li>").join("");
          const spBadge = s.transcript_count > 0
            ? '<span class="tag speech">' + s.transcript_count + ' speech</span>'
            : '<span class="tag off">' + s.event_count + ' actions</span>';
          return '<div class="tl-node clickable' + (s.transcript_count > 0 ? ' has-speech' : '') + '" data-drill-quarter="' + s.quarter_index + '">' +
            '<div class="tl-node-head">' +
              '<div><span class="tl-time">' + esc(s.slot_label) + '</span> ' + spBadge + ' ' + parties + '</div>' +
              '<span class="tl-hint">Click or Zoom In (+) for Raw Script →</span>' +
            '</div>' +
            '<div class="muted">Actions: ' + esc(s.actions_summary || "—") + '</div>' +
            (topics ? '<ul class="tl-topics">' + topics + '</ul>' : '') +
          '</div>';
        }).join("") + '</div>';
      }
    } else {
      const speechOnly = rawSpeechOnlyChk && rawSpeechOnlyChk.checked;
      const lines = cam.raw_script.filter(item => {
        if (speechOnly && item.entry_type !== "speech") return false;
        if (st.focusQuarter !== null) return item.quarter_index === st.focusQuarter;
        if (st.focusHour !== null) return item.hour_index === st.focusHour;
        return true;
      });
      if (!lines.length) {
        bodyHtml = '<div class="muted">No raw ' + (speechOnly ? 'speech transcripts' : 'script entries') + ' in this zoomed window.</div>';
      } else {
        bodyHtml = '<div style="display:flex;flex-direction:column;gap:6px;max-height:520px;overflow-y:auto;padding-right:4px">' +
          lines.map(item => {
            if (item.entry_type === "speech") {
              const langBadge = item.language ? '<span class="tag speech">' + esc(item.language) + '</span> ' : '<span class="tag speech">Speech</span> ';
              const spk = item.speaker ? '<strong>' + esc(item.speaker) + ':</strong> ' : '';
              return '<div class="raw-line speech"><span class="raw-ts">' + esc(item.clock) + '</span><div>' + langBadge + spk + esc(item.text) + '</div></div>';
            }
            const ptags = (item.parties || []).map(p => '<span class="tag party">' + esc(p) + '</span>').join("");
            return '<div class="raw-line action"><span class="raw-ts">' + esc(item.clock) + '</span><div><span class="tag off">' + esc(item.kind) + '</span> ' + ptags + ' ' + esc(item.text) + '</div></div>';
          }).join("") + '</div>';
      }
    }

    const lane = document.createElement("section");
    lane.className = "cam-lane";
    lane.dataset.cid = cam.camera_id;
    lane.innerHTML =
      '<div class="cam-head">' +
        '<div>' +
          '<span class="cam-title">' + esc(cam.room_name) + '</span> ' +
          '<code>' + esc(cam.camera_id) + '</code> ' +
          (cam.day_speech_count > 0 ? '<span class="tag speech">' + cam.day_speech_count + ' speech</span>' : '') +
          (cam.day_action_count > 0 ? '<span class="tag off">' + cam.day_action_count + ' actions</span>' : '') +
        '</div>' +
        '<div class="row" style="align-items:center">' +
          '<div class="pills">' +
            '<button type="button" class="pill' + (st.zoom === 1 ? ' active' : '') + '" data-cam-zoom="1">1 · Hourly</button>' +
            '<button type="button" class="pill' + (st.zoom === 2 ? ' active' : '') + '" data-cam-zoom="2">2 · 15-Min</button>' +
            '<button type="button" class="pill' + (st.zoom === 3 ? ' active' : '') + '" data-cam-zoom="3">3 · Raw Script</button>' +
          '</div>' +
          '<a class="btn sec sm" href="' + esc(adhocUrlFor(cam, st)) + '">Ad-Hoc Report</a>' +
        '</div>' +
      '</div>' +
      '<div class="ruler-wrap" title="Scroll mouse wheel over this 24h bar (or click any slot) to zoom: Hourly → 15-Min → Raw Script">' +
        '<div class="ruler-track">' + cellsHtml + '</div>' +
        '<div class="ruler-hours">' + hoursLabels + '</div>' +
      '</div>' +
      focusHtml +
      bodyHtml;

    // Bind per-lane events
    lane.querySelectorAll("[data-cam-zoom]").forEach(btn => {
      btn.addEventListener("click", () => zoomCamera(cam.camera_id, Number(btn.dataset.camZoom), st.focusHour, st.focusQuarter));
    });
    const btnOut = lane.querySelector("[data-act='zoom-out']");
    if (btnOut) btnOut.addEventListener("click", () => zoomCamera(cam.camera_id, st.zoom - 1, st.focusHour, null));
    const btnClear = lane.querySelector("[data-act='clear-focus']");
    if (btnClear) btnClear.addEventListener("click", () => { st.focusHour = null; st.focusQuarter = null; renderAll(); });

    lane.querySelectorAll("[data-drill-hour]").forEach(el => {
      el.addEventListener("click", () => zoomCamera(cam.camera_id, 2, Number(el.dataset.drillHour), null));
    });
    lane.querySelectorAll("[data-drill-quarter]").forEach(el => {
      el.addEventListener("click", () => zoomCamera(cam.camera_id, 3, Math.floor(Number(el.dataset.drillQuarter) / 4), Number(el.dataset.drillQuarter)));
    });

    const ruler = lane.querySelector(".ruler-wrap");
    ruler.querySelectorAll(".q-cell").forEach(cell => {
      cell.addEventListener("click", () => {
        const q = Number(cell.dataset.q);
        const h = Math.floor(q / 4);
        const nextZ = st.zoom === 1 ? 2 : 3;
        zoomCamera(cam.camera_id, nextZ, h, nextZ === 3 ? q : null);
      });
    });

    // Smooth Mouse-Wheel Semantic Zoom directly on the 24h timeline bar (or Ctrl+Wheel anywhere on the card)
    let lastWheel = 0;
    const handleWheel = (ev, fromRuler) => {
      if (!fromRuler && !ev.ctrlKey) return;
      ev.preventDefault();
      const now = Date.now();
      if (now - lastWheel < 140) return;
      lastWheel = now;
      const targetCell = ev.target && ev.target.dataset && ev.target.dataset.q !== undefined ? Number(ev.target.dataset.q) : null;
      const anchorQ = targetCell !== null ? targetCell : st.focusQuarter;
      const anchorH = anchorQ !== null ? Math.floor(anchorQ / 4) : st.focusHour;
      if (ev.deltaY < 0) {
        const nz = Math.min(3, st.zoom + 1);
        zoomCamera(cam.camera_id, nz, anchorH, nz === 3 ? anchorQ : null);
      } else if (ev.deltaY > 0) {
        const nz = Math.max(1, st.zoom - 1);
        zoomCamera(cam.camera_id, nz, nz === 2 ? anchorH : null, null);
      }
    };
    ruler.addEventListener("wheel", ev => handleWheel(ev, true), { passive: false });
    lane.addEventListener("wheel", ev => handleWheel(ev, false), { passive: false });

    return lane;
  }

  function renderAll() {
    container.innerHTML = "";
    const hasAnyActive = DATA.cameras.some(c => c.day_speech_count > 0 || c.day_action_count > 0);
    const hideIdle = hideIdleChk && hideIdleChk.checked && hasAnyActive;
    let shown = 0;
    for (const cam of DATA.cameras) {
      if (hideIdle && cam.day_speech_count === 0 && cam.day_action_count === 0) continue;
      container.appendChild(renderCameraLane(cam));
      shown++;
    }
    if (shown === 0) {
      container.innerHTML = '<div class="card"><p class="muted">No cameras matched the current filter on ' + esc(DATA.date) + '.</p></div>';
    }
  }

  if (globalSlider) {
    globalSlider.addEventListener("input", () => setGlobalZoom(Number(globalSlider.value)));
  }
  globalPills.forEach(btn => {
    btn.addEventListener("click", () => setGlobalZoom(Number(btn.dataset.globalZoom)));
  });
  const btnMinus = document.getElementById("zoom-minus");
  const btnPlus = document.getElementById("zoom-plus");
  if (btnMinus) btnMinus.addEventListener("click", () => setGlobalZoom(globalZoom - 1));
  if (btnPlus) btnPlus.addEventListener("click", () => setGlobalZoom(globalZoom + 1));
  if (hideIdleChk) hideIdleChk.addEventListener("change", renderAll);
  if (rawSpeechOnlyChk) rawSpeechOnlyChk.addEventListener("change", renderAll);

  renderAll();
})();
"""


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

        def _require_api_auth(
            self,
            *,
            check_csrf: bool = False,
            payload: dict[str, Any] | None = None,
        ) -> str | None:
            if not portal.store.has_portal_secret():
                self._send_json(401, {
                    "ok": False,
                    "error": "First-time PIN setup required",
                    "login_url": "/setup-pin",
                    "setup_pin_required": True,
                })
                return None
            csrf = portal.sessions.validate(self._session_token())
            if not csrf:
                self._send_json(401, {"ok": False, "error": "Authentication required", "login_url": "/login"})
                return None
            if check_csrf:
                hdr_tok = self.headers.get("X-CSRF-Token", "").strip()
                body_tok = str((payload or {}).get("csrf_token") or "").strip()
                cand = hdr_tok or body_tok
                if not (cand and secrets.compare_digest(cand, csrf)):
                    self._send_json(403, {"ok": False, "error": "Invalid CSRF token"})
                    return None
            return csrf

        def _read_json(self) -> dict[str, Any]:
            length = min(1_048_576, max(0, int(self.headers.get("Content-Length") or 0)))
            raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
            if not raw.strip():
                return {}
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError("Expected JSON object")
            return obj

        def _read_raw_bytes(self, max_bytes: int) -> bytes:
            length = max(0, int(self.headers.get("Content-Length") or 0))
            if length > max_bytes:
                # Drain up to max_bytes + 1 so caller raises size error cleanly without huge allocation
                data = self.rfile.read(min(length, max_bytes + 1))
                return data
            return self.rfile.read(length) if length else b""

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
                setup_done = False
                with contextlib.suppress(Exception):
                    setup_done = bool(cfg_lib.load_appliance_meta(portal.console.paths).setup_completed)
                self._send_json(200, {
                    "ok": True,
                    "service": "keystone-interview-portal",
                    "pinConfigured": portal.store.has_portal_secret(),
                    "setupCompleted": setup_done,
                    "busy": portal.console.jobs.active_job() is not None,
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
                  <h2>First-Time Security Setup</h2>
                  <p class="muted">Set a 4–64 character PIN or password to protect the Keystone NOC Monitor, Appliance Configuration Center, Camera Timelines, and Transcript Reports on your LAN.</p>
                  <form method="post" action="/setup-pin">
                    <div class="field" style="margin-bottom:12px">
                      <label>New Portal PIN / Password (4–64 chars)</label>
                      <input type="password" name="pin" minlength="4" maxlength="64" required autofocus/>
                    </div>
                    <div class="field" style="margin-bottom:16px">
                      <label>Confirm PIN / Password</label>
                      <input type="password" name="pin_confirm" minlength="4" maxlength="64" required/>
                    </div>
                    <button type="submit" class="btn" style="width:100%">Save PIN &amp; Open Appliance Console</button>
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
                    self._redirect(portal.default_landing_route())
                    return
                wait_s = portal.sessions.check_lockout(self._client_ip())
                lock_err = f"Too many failed attempts. Please wait {wait_s}s." if wait_s else err
                body = """
                <div class="card login-box">
                  <h2>Keystone Appliance Console Sign In</h2>
                  <p class="muted">Enter your Portal password or Appliance Admin PIN.</p>
                  <form method="post" action="/login">
                    <div class="field" style="margin-bottom:16px">
                      <label>PIN / Password</label>
                      <input type="password" name="pin" required autofocus/>
                    </div>
                    <button type="submit" class="btn" style="width:100%">Sign In</button>
                  </form>
                </div>
                """
                self._send_html(200, _portal_shell_html(
                    title="Sign In", active_nav="", body_html=body, flash_msg=msg, flash_err=lock_err, authenticated=False
                ))
                return

            # JSON / Binary API GET endpoints return 401 JSON when unauthenticated
            if route.startswith("/api/"):
                if self._require_api_auth() is None:
                    return
                if route == "/api/timeline":
                    payload = iv_lib.build_day_timeline_payload(
                        portal.store,
                        date_str=qs.get("date") or None,
                        camera_id=qs.get("camera", "ALL"),
                        summary_lang="en",
                        refresh_llm=(qs.get("refresh") == "1"),
                        llm_fn=portal.llm_fn,
                    )
                    self._send_json(200, payload)
                    return
                if route == "/api/monitor/status":
                    self._send_json(200, portal.console.collect_monitor_snapshot())
                    return
                if route == "/api/config/state":
                    self._send_json(200, portal.console.get_config_payload())
                    return
                if route == "/api/backup/download":
                    try:
                        fname, raw_arc, warns = portal.console.export_identity_backup_bytes()
                    except Exception as exc:
                        self._send_json(400, {"ok": False, "error": wc_lib.plain_text(exc)})
                        return
                    hdrs = {"Content-Disposition": f'attachment; filename="{fname}"'}
                    if warns:
                        hdrs["X-Keystone-Backup-Warnings"] = "; ".join(warns)[:240]
                    self._send_bytes(200, raw_arc, "application/zstd", extra_headers=hdrs)
                    return
                if route == "/api/logs":
                    try:
                        lines_n = int(qs.get("lines") or 120)
                        self._send_json(200, portal.console.collect_logs(qs.get("source", "keystone"), lines=lines_n))
                    except Exception as exc:
                        self._send_json(400, {"ok": False, "error": wc_lib.plain_text(exc)})
                    return
                m_job = re.match(r"^/api/jobs/([A-Za-z0-9_.-]+)$", route)
                if m_job:
                    job = portal.console.jobs.get_job(m_job.group(1))
                    if job is None:
                        self._send_json(404, {"ok": False, "error": "Job not found"})
                    else:
                        self._send_json(200, {"ok": True, "job": job})
                    return
                self._send_json(404, {"ok": False, "error": "Unknown API endpoint"})
                return

            csrf = self._require_auth()
            if csrf is None:
                return

            if route == "/":
                self._redirect(portal.default_landing_route())
                return
            if route == "/monitor":
                self._render_monitor(csrf, msg, err)
                return
            if route == "/wizard":
                self._render_wizard(csrf, msg, err)
                return
            if route == "/config":
                self._render_config(csrf, qs, msg, err)
                return
            if route == "/timeline":
                self._render_timeline(csrf, qs, msg, err)
                return
            if route == "/daily":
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

        def _render_monitor(self, csrf: str, msg: str, err: str) -> None:
            snap = portal.console.collect_monitor_snapshot()
            body = wc_lib.render_monitor_body(snap)
            self._send_html(200, _portal_shell_html(
                title="Live NOC Monitor",
                active_nav="monitor",
                body_html=body,
                csrf_token=csrf,
                flash_msg=msg,
                flash_err=err,
                wide_wrap=True,
            ))

        def _render_wizard(self, csrf: str, msg: str, err: str) -> None:
            cfg = portal.console.get_config_payload()
            body = wc_lib.render_wizard_body(cfg)
            self._send_html(200, _portal_shell_html(
                title="4-Step Setup Wizard",
                active_nav="wizard",
                body_html=body,
                csrf_token=csrf,
                flash_msg=msg,
                flash_err=err,
                wide_wrap=True,
            ))

        def _render_config(self, csrf: str, qs: dict[str, str], msg: str, err: str) -> None:
            cfg = portal.console.get_config_payload()
            body = wc_lib.render_config_body(cfg, active_tab=qs.get("tab", "protect"))
            self._send_html(200, _portal_shell_html(
                title="Appliance Configuration",
                active_nav="config",
                body_html=body,
                csrf_token=csrf,
                flash_msg=msg,
                flash_err=err,
                wide_wrap=True,
            ))

        def _render_timeline(self, csrf: str, qs: dict[str, str], msg: str, err: str) -> None:
            avail_dates = iv_lib.list_available_dates(portal.store, limit=10)
            today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
            # Default to requested date, or most recent date with speech transcripts if today has none yet
            if qs.get("date"):
                date_str = qs["date"]
            else:
                speech_day = next((d["date"] for d in avail_dates if d["speech_count"] > 0), "")
                date_str = speech_day or today

            cam_filter = (qs.get("camera") or "ALL").strip() or "ALL"
            payload = iv_lib.build_day_timeline_payload(
                portal.store,
                date_str=date_str,
                camera_id=cam_filter,
                summary_lang="en",
                refresh_llm=(qs.get("refresh") == "1"),
                llm_fn=portal.llm_fn,
            )

            all_cams = iv_lib.discover_cameras(portal.store)
            cam_opts = ['<option value="ALL">All Active Cameras</option>']
            for c in all_cams:
                sel = " selected" if c["camera_id"] == cam_filter.upper() else ""
                badge = f" ({c['transcript_count']} speech / {c['event_count']} actions)" if (c["transcript_count"] or c["event_count"]) else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])} [{esc(c["camera_id"])}]{esc(badge)}</option>')

            chips_html = "".join(
                f'<a class="date-chip{" active" if d["date"] == date_str else ""}" '
                f'href="/timeline?{urlencode({"date": d["date"], "camera": cam_filter})}">'
                f'{esc(d["date"])} ({int(d["speech_count"])} speech · {int(d["action_count"])} act)</a>'
                for d in avail_dates
            )

            # Safe JSON embedding inside HTML <script>
            safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

            body = f"""
            <div class="sticky-zoom">
              <div class="row" style="justify-content:space-between;align-items:center">
                <form method="get" action="/timeline" class="row" style="align-items:center;margin:0">
                  <div class="field" style="min-width:145px;flex:0">
                    <label>Date</label>
                    <input type="date" name="date" value="{esc(date_str)}" onchange="this.form.submit()"/>
                  </div>
                  <div class="field" style="min-width:250px;flex:0">
                    <label>Camera</label>
                    <select name="camera" onchange="this.form.submit()">{"".join(cam_opts)}</select>
                  </div>
                  <label style="font-size:12.5px;font-weight:600;margin-top:16px;display:flex;align-items:center;gap:5px">
                    <input type="checkbox" id="hide-idle-cams" checked/> Hide Idle Cameras
                  </label>
                  <label style="font-size:12.5px;font-weight:600;margin-top:16px;display:flex;align-items:center;gap:5px">
                    <input type="checkbox" id="raw-speech-only"/> Speech Only (in Raw Zoom)
                  </label>
                </form>

                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
                  <span style="font-size:12.5px;font-weight:700;color:#334155">Timeline Zoom:</span>
                  <button type="button" class="btn sec sm" id="zoom-minus" title="Zoom Out">−</button>
                  <input type="range" id="global-zoom-slider" min="1" max="3" step="1" value="1" style="width:90px;cursor:pointer"/>
                  <button type="button" class="btn sec sm" id="zoom-plus" title="Zoom In">+</button>
                  <div class="pills">
                    <button type="button" class="pill active" data-global-zoom="1">1 · Hourly (Default)</button>
                    <button type="button" class="pill" data-global-zoom="2">2 · 15-Min</button>
                    <button type="button" class="pill" data-global-zoom="3">3 · Raw Script</button>
                  </div>
                </div>
              </div>
              <div class="date-chips">
                <span class="muted" style="align-self:center;margin-right:4px">Recent Activity:</span>
                {chips_html}
              </div>
              <div class="muted" style="margin-top:6px">
                Tip: Default view shows <strong>Hourly English Summaries</strong> (rolled up from 15-min summaries). Scroll your mouse wheel over any camera's 24h bar, click any summary block, or drag the zoom slider to drill into <strong>15-Min Summaries</strong> and the <strong>Raw Verbatim Script</strong> (auto-detected spoken language).
              </div>
            </div>

            <div id="camera-lanes"></div>
            <script id="timeline-payload" type="application/json">{safe_json}</script>
            <script>{_TIMELINE_JS}</script>
            """
            self._send_html(200, _portal_shell_html(
                title="Camera Timeline", active_nav="timeline", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        def _render_daily(self, csrf: str, qs: dict[str, str], msg: str, err: str) -> None:
            today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
            date_str = qs.get("date", today)
            bucket = 15 if qs.get("bucket") == "15" else 60
            cam_filter = (qs.get("camera") or "ALL").strip() or "ALL"

            cams = iv_lib.discover_cameras(portal.store)
            scope_slug = iv_lib.safe_slug(cam_filter.lower())
            report_id = f"daily-{date_str}-{scope_slug}-{bucket}m"
            rep = portal.store.get_report(report_id)

            cam_opts = ['<option value="ALL">All Cameras</option>']
            for c in cams:
                sel = " selected" if c["camera_id"] == cam_filter.upper() else ""
                stats_badge = f" [{c['transcript_count']} speech / {c['event_count']} actions]" if (c["transcript_count"] or c["event_count"]) else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])} ({esc(c["camera_id"])}){esc(stats_badge)}</option>')

            q15 = urlencode({"date": date_str, "camera": cam_filter, "bucket": "15"})
            q60 = urlencode({"date": date_str, "camera": cam_filter, "bucket": "60"})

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
                    "<th>Observed Actions</th><th>Topics Discussed (English)</th><th>Raw Speech</th></tr></thead>"
                    f"<tbody>{''.join(rows)}</tbody></table>"
                    if rows
                    else '<p class="muted">No active visitors or transcripts were recorded on this date/scope.</p>'
                )
                rid = esc(str(rep["report_id"]))
                heading = "15-Minute English Summaries" if bucket == 15 else "1-Hour English Summaries (Synthesized from 15-Minute Summaries)"
                rep_html = f"""
                <div class="card">
                  <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px">
                    <div>
                      <h2 style="margin:0">{esc(str(rep["title"]))}</h2>
                      <div class="muted">Parties: {"".join(f'<span class="tag party">{esc(str(p))}</span>' for p in parties) or "None"}</div>
                    </div>
                    <div class="row">
                      <a class="btn green" target="_blank" href="/report/{rid}/view?print=1">Print / Save PDF</a>
                      <a class="btn sec" target="_blank" href="/report/{rid}/view">Full Verbatim View</a>
                      <a class="btn sec" href="/report/{rid}/download/html">HTML</a>
                      <a class="btn sec" href="/report/{rid}/download/md">Markdown</a>
                      <a class="btn sec" href="/report/{rid}/download/json">JSON</a>
                    </div>
                  </div>
                  <h3>Executive Summary</h3>
                  <div class="exec-pre" style="margin-bottom:16px">{esc(str(rep.get("executive_summary") or ""))}</div>
                  <h3>{heading}</h3>
                  {table_block}
                </div>
                """
            else:
                rep_html = f"""
                <div class="card">
                  <p class="muted">No saved {bucket}-minute daily report yet for <strong>{esc(date_str)}</strong> ({esc(cam_filter)}). Click <strong>Generate / Refresh Report Now</strong> above to build it.</p>
                </div>
                """

            recent_daily = portal.store.list_reports(kind="daily", limit=12)
            rec_rows = "".join(
                f'<tr><td>{esc(str(r.get("report_date") or ""))}</td>'
                f'<td>{esc(str(r.get("room_name") or r["camera_id"]))}</td>'
                f'<td>{int(r["bucket_minutes"])} min</td>'
                f'<td><a class="btn sec sm" target="_blank" href="/report/{esc(str(r["report_id"]))}/view">Open</a> '
                f'<a class="btn sec sm" target="_blank" href="/report/{esc(str(r["report_id"]))}/view?print=1">Print PDF</a></td></tr>'
                for r in recent_daily
            )

            body = f"""
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:14px">
                <div>
                  <h2 style="margin:0">Daily Management Reports (English)</h2>
                  <div class="muted">Auto-language speech recognition → English 15-minute summaries → English 1-hour rollups (video stays on UniFi Protect DVR).</div>
                </div>
                <div class="pills">
                  <a class="pill{" active" if bucket == 15 else ""}" href="/daily?{q15}">15-Minute Summaries</a>
                  <a class="pill{" active" if bucket == 60 else ""}" href="/daily?{q60}">1-Hour Rollups</a>
                </div>
              </div>
              <form method="post" action="/daily/generate" class="row">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="field">
                  <label>Report Date</label>
                  <input type="date" name="date" value="{esc(date_str)}" required/>
                </div>
                <div class="field">
                  <label>Room / Camera</label>
                  <select name="camera">{"".join(cam_opts)}</select>
                </div>
                <div class="field">
                  <label>Granularity</label>
                  <select name="bucket">
                    <option value="15"{" selected" if bucket == 15 else ""}>15-Minute Summaries</option>
                    <option value="60"{" selected" if bucket == 60 else ""}>1-Hour Rollup (from 15m)</option>
                  </select>
                </div>
                <button type="submit" class="btn">Generate / Refresh Report Now</button>
              </form>
            </div>
            {rep_html}
            <div class="card">
              <h3>Recent Daily Reports</h3>
              {("<table><thead><tr><th>Date</th><th>Scope</th><th>Slot Size</th><th>Actions</th></tr></thead><tbody>" + rec_rows + "</tbody></table>") if rec_rows else '<p class="muted">None generated yet.</p>'}
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Daily Management Reports", active_nav="daily", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        def _render_adhoc(self, csrf: str, qs: dict[str, str], msg: str, err: str) -> None:
            now_dt = dt.datetime.now().astimezone()
            start_default = qs.get("start_dt") or (now_dt - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")
            end_default = qs.get("end_dt") or now_dt.strftime("%Y-%m-%dT%H:%M")
            sel_cam_q = (qs.get("camera") or "").strip().upper()
            sel_bucket_q = qs.get("bucket", "15")
            cams = iv_lib.discover_cameras(portal.store)

            cam_opts = []
            for c in cams:
                sel = " selected" if c["camera_id"] == sel_cam_q else ""
                stats_badge = f" [{c['transcript_count']} speech / {c['event_count']} actions]" if (c["transcript_count"] or c["event_count"]) else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])} ({esc(c["camera_id"])}){esc(stats_badge)}</option>')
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
                      <h2>Ad-Hoc Report &amp; Participant Written Copy Ready</h2>
                      <p><strong>{esc(str(rep["title"]))}</strong> <span class="muted">(Video recording retained on UniFi Protect DVR)</span></p>
                      <div class="row" style="margin-bottom:12px">
                        <a class="btn green" target="_blank" href="/report/{rid}/view?print=1">Print / Save PDF Copy</a>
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
                    f'<td><a class="btn sec sm" target="_blank" href="/report/{rid}/view?print=1">Print PDF</a> '
                    f'<a class="btn sec sm" href="/report/{rid}/download/zip">Transcript .ZIP</a> '
                    f'<a class="btn sec sm" href="/adhoc?report_id={rid}">Details</a></td></tr>'
                )

            body = f"""
            {focus_html}
            <div class="card">
              <h2>Create Ad-Hoc Time-Range Report &amp; Participant Transcript Copy</h2>
              <p class="muted">Assembles English 15-minute / 1-hour summaries plus the full verbatim transcript (in the original spoken language) for any camera and time range. Video recordings remain on your UniFi Protect DVR.</p>
              <form method="post" action="/adhoc/generate">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="row" style="margin-bottom:12px">
                  <div class="field">
                    <label>Room / Camera</label>
                    <select name="camera" required>{"".join(cam_opts)}</select>
                  </div>
                  <div class="field">
                    <label>Start Date &amp; Time</label>
                    <input type="datetime-local" name="start_dt" value="{esc(start_default)}" required/>
                  </div>
                  <div class="field">
                    <label>End Date &amp; Time</label>
                    <input type="datetime-local" name="end_dt" value="{esc(end_default)}" required/>
                  </div>
                </div>
                <div class="row" style="margin-bottom:12px">
                  <div class="field">
                    <label>Breakdown Granularity</label>
                    <select name="bucket">
                      <option value="15"{" selected" if sel_bucket_q == "15" else ""}>15-Minute Summaries</option>
                      <option value="60"{" selected" if sel_bucket_q == "60" else ""}>1-Hour Rollups (from 15m)</option>
                      <option value="0"{" selected" if sel_bucket_q == "0" else ""}>Single Unified Session</option>
                    </select>
                  </div>
                  <div class="field">
                    <label>Meeting / Case Title (Optional)</label>
                    <input type="text" name="title" placeholder="e.g. Client Consultation #2026-108"/>
                  </div>
                  <div class="field" style="flex:2">
                    <label>Attending Parties (Optional CSV)</label>
                    <input type="text" name="parties" placeholder="e.g. Mr. Chan (Client), Ms. Lee (Manager)"/>
                  </div>
                </div>
                <button type="submit" class="btn">Generate Report &amp; Transcript Copy</button>
              </form>
            </div>
            <div class="card">
              <h3>Saved Ad-Hoc Reports &amp; Transcript Copies</h3>
              {("<table><thead><tr><th>Title &amp; Window</th><th>Room / Camera</th><th>Mode</th><th>Downloads</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>") if rows else '<p class="muted">No ad-hoc reports generated yet.</p>'}
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Ad-Hoc & Participant Copy", active_nav="adhoc", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        def _render_live(self, csrf: str, qs: dict[str, str], msg: str, err: str) -> None:
            cams = iv_lib.discover_cameras(portal.store)
            sel_cam = (qs.get("camera") or (cams[0]["camera_id"] if cams else "ALL")).strip()
            today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
            s_ms, e_ms = iv_lib.day_bounds_ms(today)

            cam_opts = []
            for c in cams:
                sel = " selected" if c["camera_id"] == sel_cam else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])} ({esc(c["camera_id"])}) [{c["transcript_count"]} speech]</option>')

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
                f'<button type="submit" class="btn sec sm">Remove</button></form></td></tr>'
                for a in aliases[:30]
            )

            body = f"""
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center">
                <div>
                  <h2 style="margin:0">Party Tagging, Room Notes &amp; Today's Raw Feed ({esc(today)})</h2>
                  <div class="muted">Today on selected camera: <strong>{len(trans)}</strong> speech segments · <strong>{len(events)}</strong> actions · Cached English summaries: <strong>{s15_cnt}</strong> × 15m, <strong>{s1h_cnt}</strong> × 1h</div>
                </div>
                <div class="row">
                  <form method="get" action="/live" class="row">
                    <select name="camera" onchange="this.form.submit()">{"".join(cam_opts)}</select>
                    <button type="submit" class="btn sec">Refresh</button>
                  </form>
                  <form method="post" action="/live/rollup" style="margin:0">
                    <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                    <input type="hidden" name="camera" value="{esc(sel_cam)}"/>
                    <button type="submit" class="btn">Run 15m → 1h English Rollup Now</button>
                  </form>
                </div>
              </div>
            </div>

            <div class="row" style="align-items:stretch">
              <div class="card" style="flex:1;min-width:320px">
                <h3>Tag Attending Party / Face Alias</h3>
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
                  <button type="submit" class="btn">Save Party Tag</button>
                </form>
                {('<table style="margin-top:12px"><thead><tr><th>Cam</th><th>Party</th><th>Scope</th><th></th></tr></thead><tbody>' + al_html + "</tbody></table>") if al_html else ""}
              </div>

              <div class="card" style="flex:1;min-width:320px">
                <h3>Log Room Consent / Action Note</h3>
                <form method="post" action="/live/add-note">
                  <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                  <input type="hidden" name="camera" value="{esc(sel_cam)}"/>
                  <div class="field" style="margin-bottom:10px">
                    <label>Note / Consent Record (logged at current timestamp)</label>
                    <input type="text" name="note_text" placeholder="e.g. All parties entered room and confirmed recording consent" required/>
                  </div>
                  <button type="submit" class="btn sec">Add Timestamped Note</button>
                </form>
              </div>
            </div>

            <div class="row" style="align-items:flex-start">
              <div class="card" style="flex:3;min-width:340px">
                <h3>Today's Raw Speech Transcripts (Auto-Detected Spoken Language)</h3>
                {("<table><thead><tr><th>Time</th><th>Source</th><th>Verbatim Speech</th></tr></thead><tbody>" + tr_html + "</tbody></table>") if tr_html else '<p class="muted">No speech segments recorded today for this camera yet.</p>'}
              </div>
              <div class="card" style="flex:2;min-width:300px">
                <h3>Today's Observed Room Actions</h3>
                {("<table><thead><tr><th>Time</th><th>Type</th><th>Observation</th></tr></thead><tbody>" + ev_html + "</tbody></table>") if ev_html else '<p class="muted">No action events recorded today for this camera yet.</p>'}
              </div>
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Parties & Notes", active_nav="live", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        def _render_settings(self, csrf: str, msg: str, err: str) -> None:
            cams = iv_lib.discover_cameras(portal.store)
            st = portal.store.get_settings()

            cam_rows = []
            for c in cams:
                cid = esc(c["camera_id"])
                cam_rows.append(f"""
                <tr>
                  <td><strong><code>{cid}</code></strong><br/><span class="muted">{int(c["transcript_count"])} speech · {int(c["event_count"])} actions</span></td>
                  <td colspan="3">
                    <form method="post" action="/settings/room" class="row" style="align-items:center">
                      <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                      <input type="hidden" name="camera_id" value="{cid}"/>
                      <label><input type="checkbox" name="enabled" value="1"{" checked" if c["enabled"] else ""}/> Include in Daily Report</label>
                      <input type="text" name="room_name" value="{esc(c["room_name"])}" placeholder="Room Name (e.g. Interview Room 1)" style="width:240px"/>
                      <input type="text" name="protect_camera_id" value="{esc(c.get("protect_camera_id") or "")}" placeholder="Optional Protect 24-hex Camera ID" style="width:240px"/>
                      <button type="submit" class="btn sm">Save</button>
                    </form>
                  </td>
                </tr>
                """)

            body = f"""
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
                <div>
                  <h2 style="margin:0">Camera Room Labels &amp; Daily Report Scope</h2>
                  <div class="muted">Whisper Large-v3 automatically detects whatever language is spoken (100+ languages) for raw transcripts; all 15-minute and 1-hour reports are generated in English.</div>
                </div>
                <form method="post" action="/settings/backfill" style="margin:0">
                  <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                  <button type="submit" class="btn sec">Import Historical Transcripts from Keystone DB</button>
                </form>
              </div>
              <table>
                <thead><tr><th>Camera ID &amp; Records</th><th colspan="3">Room Display Name &amp; Optional Protect ID Link</th></tr></thead>
                <tbody>{"".join(cam_rows) or '<tr><td colspan="4" class="muted">No cameras discovered yet.</td></tr>'}</tbody>
              </table>
            </div>

            <div class="card">
              <h2>Automatic 15m → 1h English Rollup &amp; Daily Schedule</h2>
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
                      <option value="1"{" selected" if st.get("daily_auto_enabled", "1") == "1" else ""}>Enabled</option>
                      <option value="0"{" selected" if st.get("daily_auto_enabled") == "0" else ""}>Disabled</option>
                    </select>
                  </div>
                  <div class="field">
                    <label>Daily Report Time (HH:MM)</label>
                    <input type="time" name="daily_report_time" value="{esc(st.get("daily_report_time", "23:55"))}" required/>
                  </div>
                </div>
                <div class="field" style="margin-bottom:12px">
                  <label>Official Room Consent Banner (printed on Management &amp; Participant Transcript Copies)</label>
                  <textarea name="default_consent_notice" rows="2">{esc(st.get("default_consent_notice", iv_lib.DEFAULT_CONSENT_NOTICE))}</textarea>
                </div>
                <button type="submit" class="btn">Save Schedule &amp; Policy</button>
              </form>
            </div>

            <div class="card">
              <h2>Change Portal PIN / Password</h2>
              <form method="post" action="/settings/pin" class="row">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="field"><label>New PIN / Password (4–64 chars)</label><input type="password" name="new_pin" minlength="4" maxlength="64" required/></div>
                <div class="field"><label>Confirm New PIN / Password</label><input type="password" name="confirm_pin" minlength="4" maxlength="64" required/></div>
                <button type="submit" class="btn sec">Update PIN</button>
              </form>
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Cameras & Schedule", active_nav="settings", body_html=body, csrf_token=csrf, flash_msg=msg, flash_err=err
            ))

        # --------------------------------------------------------------
        # HTTP POST Routes
        # --------------------------------------------------------------

        def _handle_api_post(self, route: str, qs: dict[str, str]) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if route == "/api/backup/inspect-upload" and ctype == "application/octet-stream":
                raw = self._read_raw_bytes(wc_lib.MAX_IDENTITY_UPLOAD_BYTES)
                if self._require_api_auth(check_csrf=True) is None:
                    return
                try:
                    staged = portal.console.stage_uploaded_identity_archive(qs.get("filename", "identity.tar.zst"), raw)
                    self._send_json(200, {"ok": True, "staged": staged})
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": wc_lib.plain_text(exc)})
                return

            try:
                data = self._read_json()
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": f"Malformed JSON payload: {wc_lib.plain_text(exc)}"})
                return

            if self._require_api_auth(check_csrf=True, payload=data) is None:
                return

            try:
                if route == "/api/config/save":
                    res = portal.console.save_settings_and_reload(
                        data,
                        network_action=bool(data.get("network_action")),
                        wizard_finish=False,
                        allow_address_in_use=bool(data.get("allow_address_in_use")),
                    )
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

                if route == "/api/wizard/finish":
                    res = portal.console.save_settings_and_reload(
                        data,
                        network_action=True,
                        wizard_finish=True,
                        allow_address_in_use=bool(data.get("allow_address_in_use")),
                    )
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

                if route == "/api/config/probe-protect":
                    self._send_json(200, portal.console.probe_protect(str(data.get("controller_ip") or "")))
                    return

                if route == "/api/config/network-revert":
                    job = portal.console.start_network_revert_job()
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if route == "/api/config/gpu-autoconfig":
                    job = portal.console.start_gpu_autoconfig_job()
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if route == "/api/models/action":
                    act = str(data.get("action") or "").strip()
                    if act == "refresh":
                        self._send_json(200, {"ok": True, "models_cache": portal.console.get_config_payload()["hardware"]["models_cache"]})
                        return
                    job = portal.console.start_model_action_job(act)
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if route == "/api/backup/inspect-upload":
                    raw_b64 = str(data.get("data_b64") or "")
                    raw = base64.b64decode(raw_b64) if raw_b64 else b""
                    staged = portal.console.stage_uploaded_identity_archive(str(data.get("filename") or "identity.tar.zst"), raw)
                    self._send_json(200, {"ok": True, "staged": staged})
                    return

                if route == "/api/backup/usb-backup":
                    res = portal.console.backup_identity_to_server_usb(str(data.get("usb_path") or ""))
                    self._send_json(200, res)
                    return

                if route == "/api/backup/usb-inspect":
                    staged = portal.console.stage_usb_latest_identity(str(data.get("usb_path") or ""))
                    self._send_json(200, {"ok": True, "staged": staged})
                    return

                if route == "/api/backup/apply-restore":
                    if not data.get("confirm"):
                        self._send_json(400, {"ok": False, "error": "Explicit restore confirmation required."})
                        return
                    job = portal.console.start_apply_staged_restore_job(str(data.get("restore_token") or ""))
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if route == "/api/backup/cancel-restore":
                    portal.console.cancel_staged_restore(str(data.get("restore_token") or ""))
                    self._send_json(200, {"ok": True})
                    return

                if route == "/api/control/reload":
                    if not data.get("confirm"):
                        self._send_json(400, {"ok": False, "error": "Reload confirmation required."})
                        return
                    job = portal.console.start_reload_job()
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if route == "/api/control/reboot":
                    if str(data.get("confirm") or "").strip() != "REBOOT":
                        self._send_json(400, {"ok": False, "error": 'Confirmation token "REBOOT" required.'})
                        return
                    res = portal.console.schedule_power_action("reboot")
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

                if route == "/api/control/shutdown":
                    if str(data.get("confirm") or "").strip() != "SHUTDOWN":
                        self._send_json(400, {"ok": False, "error": 'Confirmation token "SHUTDOWN" required.'})
                        return
                    res = portal.console.schedule_power_action("shutdown")
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

                if route == "/api/control/test-audio":
                    job = portal.console.start_test_audio_job()
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if route == "/api/control/reset-adoption":
                    if str(data.get("confirm") or "").strip() not in ("RESET_ADOPTION", "RESET"):
                        self._send_json(400, {"ok": False, "error": "Adoption reset confirmation required."})
                        return
                    job = portal.console.start_reset_adoption_job()
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if route == "/api/control/factory-reset":
                    if str(data.get("confirm") or "").strip() != "RESET":
                        self._send_json(400, {"ok": False, "error": 'Confirmation token "RESET" required.'})
                        return
                    job = portal.console.execute_in_portal_factory_reset(
                        on_interview_store_wiped=portal.reinit_store_after_factory_reset,
                        keep_network=bool(data.get("keep_network")),
                    )
                    self._send_json(200, {"ok": True, "job": job})
                    return

                if route == "/api/security/tty1-pin":
                    res = portal.console.set_or_clear_tty1_pin(
                        str(data.get("action") or "").strip(),
                        str(data.get("pin") or ""),
                    )
                    self._send_json(200, res)
                    return

                if route == "/api/security/portal-pin":
                    p1 = str(data.get("new_pin") or "").strip()
                    p2 = str(data.get("confirm_pin") or "").strip()
                    if p1 != p2:
                        self._send_json(400, {"ok": False, "error": "New PIN confirmation did not match."})
                        return
                    portal.store.set_portal_secret(p1)
                    self._send_json(200, {"ok": True, "message": "Web Portal PIN updated."})
                    return

                self._send_json(404, {"ok": False, "error": "Unknown API endpoint"})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": wc_lib.plain_text(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": wc_lib.plain_text(exc)})

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            route = parsed.path.rstrip("/") or "/"
            qs = {k: v[-1] for k, v in parse_qs(parsed.query).items() if v}

            if route.startswith("/api/"):
                self._handle_api_post(route, qs)
                return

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
                landing = portal.default_landing_route()
                self._redirect(landing + "?" + urlencode({"msg": "Portal PIN configured."}), extra_headers={"Set-Cookie": cookie})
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
                    self._redirect(portal.default_landing_route(), extra_headers={"Set-Cookie": cookie})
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
                try:
                    iv_lib.generate_daily_report(
                        portal.store,
                        date_str=date_str,
                        bucket_minutes=bucket,
                        camera_id=cam,
                        summary_lang="en",
                        llm_fn=portal.llm_fn,
                    )
                    self._redirect("/daily?" + urlencode({
                        "date": date_str, "camera": cam, "bucket": str(bucket),
                        "msg": f"Generated {bucket}-minute English daily report for {date_str}.",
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
                        summary_lang="en",
                        title=form.get("title", ""),
                        explicit_parties=parties,
                        llm_fn=portal.llm_fn,
                    )
                    self._redirect("/adhoc?" + urlencode({
                        "report_id": rep["report_id"],
                        "msg": "English Report & Verbatim Transcript Copy generated.",
                    }))
                except Exception as exc:
                    self._redirect("/adhoc?" + urlencode({"err": str(exc)}))
                return

            if route == "/live/rollup":
                cam = form.get("camera", "ALL").strip()
                stats = iv_lib.run_periodic_rollups(portal.store, lookback_hours=24, summary_lang="en", llm_fn=portal.llm_fn)
                self._redirect("/live?" + urlencode({
                    "camera": cam,
                    "msg": f"Completed English rollup across {stats['cameras']} active camera(s): {stats['slots_15m']} x 15m summaries -> {stats['slots_1h']} x 1h rollups.",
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
                        summary_lang="en",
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
                    "default_summary_lang": "en",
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
    app_paths: cfg_lib.AppliancePaths | None = None,
    cmd_runner: Callable[[list[str], int], subprocess.CompletedProcess[str]] | None = None,
    synchronous_jobs: bool = False,
) -> tuple[ThreadingHTTPServer, InterviewPortalApp]:
    portal = InterviewPortalApp(
        store,
        llm_fn=llm_fn,
        app_paths=app_paths,
        cmd_runner=cmd_runner,
        synchronous_jobs=synchronous_jobs,
    )
    if start_scheduler:
        portal.start_scheduler()
    httpd = ThreadingHTTPServer((bind_host, port), make_handler_class(portal))
    return httpd, portal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Keystone Per-Camera Zoom Timeline & English 15m->1h Report Web Portal")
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
        "Keystone Camera Timeline & Report Portal listening on http://%s:%d (DB: %s)",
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
