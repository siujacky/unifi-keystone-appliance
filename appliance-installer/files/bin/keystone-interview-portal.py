#!/usr/bin/env python3
"""Keystone Local AI Appliance Web Console, Conversation Browser & Report Studio (:8090).

Apple HIG x Ubiquiti UniFi OS Architecture:
  - 5-Destination UniFi OS Left Icon Rail (Overview, Cameras, Reports, System, Settings; iOS bottom tab bar on <768px)
  - Adaptive Apple Light & UniFi OS Dark glassmorphic design tokens (zero external CDNs, 100% offline LAN)
  - ⌘K Global Spotlight Search across all multilingual transcripts, English summaries, participants, and room notes
  - Role-aware PBKDF2 authentication (Admin full control + optional Staff/Viewer read/tag/export role) + CSRF + lockout
  - Raw speech preserves 100+ auto-detected spoken languages; 15m -> 1h rollups summarize in English (or configured lang)
  - Video remains on the UniFi Protect NVR (zero duplicate MP4 storage or extra video processes)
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
    """In-memory HttpOnly session, role ('admin' | 'viewer') & CSRF manager with per-IP brute-force lockout."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[float, str, str]] = {}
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

    def create_session(self, role: str = "admin") -> tuple[str, str]:
        tok = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(24)
        eff_role = "viewer" if role == "viewer" else "admin"
        with self._lock:
            now = time.monotonic()
            for k in [k for k, (exp, _, _) in self._sessions.items() if exp <= now]:
                self._sessions.pop(k, None)
            self._sessions[tok] = (now + SESSION_TTL_SECONDS, csrf, eff_role)
        return tok, csrf

    def validate_with_role(self, token: str) -> tuple[str, str] | None:
        if not token:
            return None
        now = time.monotonic()
        with self._lock:
            rec = self._sessions.get(token)
            if rec is None:
                return None
            exp, csrf, role = rec
            if now >= exp:
                self._sessions.pop(token, None)
                return None
            self._sessions[token] = (now + SESSION_TTL_SECONDS, csrf, role)
            return csrf, role

    def validate(self, token: str) -> str | None:
        hit = self.validate_with_role(token)
        return hit[0] if hit is not None else None

    def destroy(self, token: str) -> None:
        if token:
            with self._lock:
                self._sessions.pop(token, None)

    def clear_all(self) -> None:
        with self._lock:
            self._sessions.clear()
            self._failures.clear()


_BASE_LAYOUT_CSS = """
  * { box-sizing: border-box; }
  body { margin: 0; }
  .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: flex-end; }
  .field { display: flex; flex-direction: column; gap: 4px; min-width: 160px; flex: 1; }
  .exec-pre { white-space: pre-wrap; border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }

  /* Interactive 3-Level Zoom Timeline Styles */
  .sticky-zoom {
    position: sticky; top: 64px; z-index: 20;
    backdrop-filter: saturate(180%) blur(18px); -webkit-backdrop-filter: saturate(180%) blur(18px);
    border: 1px solid var(--line); border-radius: 14px; padding: 14px 16px; margin-bottom: 16px;
    box-shadow: var(--shadow-1);
  }
  .date-chips { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .date-chip {
    font-size: 12px; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--line);
    text-decoration: none; font-weight: 600;
  }
  .cam-lane { border: 1px solid var(--line); border-radius: 14px; padding: 16px 18px; margin-bottom: 16px; box-shadow: var(--shadow-1); }
  .cam-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
  .cam-title { font-size: 16.5px; font-weight: 600; }
  .ruler-wrap { border: 1px solid var(--line); border-radius: 10px; margin-bottom: 12px; user-select: none; }
  .ruler-track {
    display: grid; grid-template-columns: repeat(96, 1fr); gap: 1px;
    overflow: hidden; cursor: pointer;
  }
  .q-cell { transition: filter 0.12s; position: relative; }
  .q-cell:hover { filter: brightness(0.86); }
  .ruler-hours {
    display: grid; grid-template-columns: repeat(24, 1fr); font-size: 10.5px; color: var(--text-2);
    margin-top: 5px; font-variant-numeric: tabular-nums;
  }
  .tl-spine { position: relative; padding-left: 18px; border-left: 2px solid var(--line-strong); margin-left: 6px; display: flex; flex-direction: column; gap: 10px; }
  .tl-node {
    position: relative; border: 1px solid var(--line); border-radius: 11px; padding: 12px 15px;
    transition: border-color 0.14s, box-shadow 0.14s;
  }
  .tl-node.clickable { cursor: pointer; }
  .tl-node.clickable:hover { border-color: var(--accent); }
  .tl-node::before {
    content: ""; position: absolute; left: -24px; top: 16px; width: 10px; height: 10px;
    border-radius: 50%; background: var(--accent); border: 2px solid var(--surface); box-shadow: 0 0 0 1px var(--accent);
  }
  .tl-node.has-speech::before { background: var(--dot-ok); box-shadow: 0 0 0 1px var(--dot-ok); }
  .tl-node-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px; }
  .tl-time { font-weight: 600; font-size: 14px; font-variant-numeric: tabular-nums; }
  .tl-topics { margin: 5px 0 0; padding-left: 18px; }
  .tl-topics li { margin-bottom: 3px; }
  .tl-hint { font-size: 11.5px; color: var(--accent); font-weight: 600; }
  .raw-line {
    display: flex; gap: 10px; align-items: baseline; padding: 7px 11px; border-radius: 8px;
    font-size: 13.5px; border-left: 3px solid var(--line-strong);
  }
  .raw-ts { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--text-2); flex-shrink: 0; font-variant-numeric: tabular-nums; }
  .focus-bar {
    display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
    border: 1px solid var(--line); border-radius: 9px; padding: 7px 11px; margin-bottom: 10px; font-size: 12.5px;
  }
"""


def _portal_shell_html(
    *,
    title: str,
    active_nav: str,
    body_html: str,
    csrf_token: str = "",
    role: str = "admin",
    org_name: str = "",
    local_privacy_ok: bool = True,
    flash_msg: str = "",
    flash_err: str = "",
    authenticated: bool = True,
    onboarding_mode: bool = False,
    narrow_onboard: bool = False,
    wide_wrap: bool = False,
) -> str:
    esc = html.escape
    csrf_meta = f'<meta name="csrf-token" content="{esc(csrf_token)}"/>' if (authenticated and csrf_token) else ""
    role_meta = f'<meta name="portal-role" content="{esc(role)}"/>' if authenticated else ""

    banners = ""
    if flash_msg:
        banners += f'<div class="alert ok">{esc(flash_msg)}</div>'
    if flash_err:
        banners += f'<div class="alert err">{esc(flash_err)}</div>'

    theme_switcher = """
    <div class="theme-seg" role="group" aria-label="Color theme">
      <button type="button" class="theme-btn" data-set-theme="auto">Auto</button>
      <button type="button" class="theme-btn" data-set-theme="light">Light</button>
      <button type="button" class="theme-btn" data-set-theme="dark">Dark</button>
    </div>
    """

    if not authenticated or onboarding_mode:
        wrap_cls = "onboard-wrap narrow" if narrow_onboard else "onboard-wrap"
        shell_body = f"""
        <div class="onboard-bg">
          <div style="position:fixed;top:16px;right:20px;z-index:20">{theme_switcher}</div>
          <main class="{wrap_cls}">
            {banners}
            {body_html}
          </main>
        </div>
        """
    else:
        # 5-Destination UniFi OS Left Icon Rail (Viewer sees Overview, Cameras, Reports)
        nav_group = {
            "monitor": "monitor",
            "timeline": "timeline",
            "live": "daily",
            "daily": "daily",
            "adhoc": "daily",
            "system": "system",
            "config": "config",
            "settings": "config",
            "wizard": "config",
        }.get(active_nav, active_nav)

        rail_items = [
            ("monitor", "/monitor", "ico-home", "Overview"),
            ("timeline", "/timeline", "ico-cameras", "Cameras"),
            ("daily", "/daily", "ico-reports", "Reports"),
        ]
        if role == "admin":
            rail_items.extend([
                ("system", "/system", "ico-system", "System"),
                ("config", "/config", "ico-settings", "Settings"),
            ])

        rail_links = "".join(
            f'<a class="rail-item{" active" if key == nav_group else ""}"'
            f'{" aria-current=\"page\"" if key == nav_group else ""} href="{href}" title="{esc(lbl)}">'
            f'<svg class="ico"><use href="#{ico}"/></svg><span>{esc(lbl)}</span></a>'
            for key, href, ico, lbl in rail_items
        )

        org_badge = f'<span class="badge muted desktop-only">{esc(org_name)}</span>' if org_name.strip() else ""
        priv_cls = "trust-pill desktop-only" if local_privacy_ok else "trust-pill warn desktop-only"
        priv_txt = "100% On-Premises · Zero Cloud" if local_privacy_ok else "External Vision URL Active"
        mob_priv = (
            '<span class="badge ok mobile-only" title="100% On-Premises · Zero Cloud"><svg class="ico sm"><use href="#ico-shield"/></svg>Local</span>'
            if local_privacy_ok
            else '<span class="badge warn mobile-only" title="External Vision URL Active"><svg class="ico sm"><use href="#ico-alert"/></svg>Ext</span>'
        )
        role_badge = '<span class="badge info">Viewer</span>' if role == "viewer" else ""
        maint_btn = (
            '<button type="button" class="btn-ghost desktop-only" data-open-maint title="System Maintenance">'
            '<svg class="ico sm"><use href="#ico-power"/></svg><span>Maintenance</span></button>'
            if role == "admin" else ""
        )

        shell_body = f"""
        <div class="unifi-app">
          <aside class="unifi-rail" aria-label="Primary navigation">
            <div class="rail-group">
              <a class="rail-brand" href="/monitor" title="Keystone Local AI">KS</a>
              {rail_links}
            </div>
            <div class="rail-group rail-bottom-only">
              <form method="post" action="/logout" style="margin:0;width:100%;display:flex;justify-content:center">
                <input type="hidden" name="csrf_token" value="{esc(csrf_token)}"/>
                <button type="submit" class="rail-item" title="Sign Out">
                  <svg class="ico"><use href="#ico-logout"/></svg><span>Sign Out</span>
                </button>
              </form>
            </div>
          </aside>

          <div class="unifi-stage">
            <header class="unifi-topbar">
              <div class="topbar-left">
                <h1 class="page-heading">{esc(title)}</h1>
                {org_badge}
                <span class="{priv_cls}"><svg class="ico sm"><use href="#ico-shield"/></svg>{esc(priv_txt)}</span>
                {mob_priv}
              </div>
              <div class="topbar-right">
                <button type="button" class="search-pill" data-open-search aria-label="Search transcripts, topics, and people">
                  <svg class="ico sm"><use href="#ico-search"/></svg>
                  <span class="search-pill-text">Search transcripts, topics, people...</span>
                  <span class="kbd-hint">⌘K</span>
                </button>
                <div class="desktop-only">{theme_switcher}</div>
                {role_badge}
                {maint_btn}
                <button type="button" class="btn-ghost mobile-only" style="width:36px;height:36px;min-height:36px;padding:0;justify-content:center" data-open-mobile-menu aria-label="Workspace menu">
                  <svg class="ico sm"><use href="#ico-more"/></svg>
                </button>
              </div>
            </header>

            <main class="wrap{" wide" if wide_wrap else ""}">
              {banners}
              {body_html}
            </main>
          </div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="auto">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"/>
{csrf_meta}
{role_meta}
<title>{esc(title)} — Keystone Local AI</title>
<script>(function(){{try{{var t=localStorage.getItem("ks_theme")||"auto";document.documentElement.setAttribute("data-theme",t);}}catch(_e){{}}}})();</script>
<style>
{_BASE_LAYOUT_CSS}
{wc_lib.CONSOLE_EXTRA_CSS}
</style>
</head>
<body>
{wc_lib.APPLE_UNIFI_SVG_SPRITE}
{wc_lib.CONSOLE_GLOBAL_MODAL_AND_JS if authenticated else """<script>
(function(){
  function sync(m){document.querySelectorAll("[data-set-theme]").forEach(b=>b.classList.toggle("active",b.getAttribute("data-set-theme")===m));}
  function setTheme(m){localStorage.setItem("ks_theme",m);document.documentElement.setAttribute("data-theme",m);sync(m);}
  document.addEventListener("click",function(e){var b=e.target.closest&&e.target.closest("[data-set-theme]");if(b)setTheme(b.getAttribute("data-set-theme"));});
  document.addEventListener("DOMContentLoaded",function(){setTheme(localStorage.getItem("ks_theme")||"auto");});
})();
</script>"""}
{shell_body}
</body>
</html>
"""


def _reports_subnav_html(active_sub: str) -> str:
    items = [
        ("daily", "/daily", "Daily Digests"),
        ("adhoc", "/adhoc", "Session & Participant Copies"),
        ("live", "/live", "Participants & Room Notes"),
    ]
    pills = "".join(
        f'<a class="pill{" active" if k == active_sub else ""}" href="{href}">{html.escape(lbl)}</a>'
        for k, href, lbl in items
    )
    return f'<div style="margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px"><div class="pills">{pills}</div></div>'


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

    def is_setup_completed(self) -> bool:
        with contextlib.suppress(Exception):
            return bool(cfg_lib.load_appliance_meta(self.console.paths).setup_completed)
        return False

    def default_landing_route(self, role: str = "admin") -> str:
        if role == "admin" and not self.is_setup_completed():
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
                eff_lang = st.get("default_summary_lang", "en")
                if eff_lang not in iv_lib.SUMMARY_LANGUAGES:
                    eff_lang = "en"
                cur_ms = iv_lib.now_ms()
                cur_15m_boundary = iv_lib.floor_slot_ms(cur_ms, iv_lib.SLOT_15M_MS)

                if st.get("rollup_auto_enabled", "1") == "1" and cur_15m_boundary != last_checked_15m_slot:
                    stats = iv_lib.run_periodic_rollups(
                        self.store, lookback_hours=6, up_to_ms=cur_ms, summary_lang=eff_lang, llm_fn=self.llm_fn
                    )
                    last_checked_15m_slot = cur_15m_boundary
                    if stats["slots_15m"] or stats["slots_1h"]:
                        LOG.info("Periodic summary rollup (%s): %d x 15m slots -> %d x 1h rollups",
                                 eff_lang, stats["slots_15m"], stats["slots_1h"])

                if st.get("daily_auto_enabled", "1") != "1":
                    continue
                target_hhmm = st.get("daily_report_time", "23:55").strip() or "23:55"
                now_local = dt.datetime.now().astimezone()
                today = now_local.strftime("%Y-%m-%d")
                if now_local.strftime("%H:%M") >= target_hhmm and st.get("last_daily_run_date") != today:
                    self.store.prune_expired_records()
                    LOG.info("Generating scheduled daily 15-min & 1-hour management reports for %s", today)
                    for bucket in (60, 15):
                        iv_lib.generate_daily_report(
                            self.store, date_str=today, bucket_minutes=bucket, camera_id="ALL",
                            summary_lang=eff_lang, llm_fn=self.llm_fn,
                        )
                        for cam in iv_lib.discover_cameras(self.store):
                            if cam["enabled"] and (cam["transcript_count"] > 0 or cam["event_count"] > 0):
                                iv_lib.generate_daily_report(
                                    self.store,
                                    date_str=today,
                                    bucket_minutes=bucket,
                                    camera_id=str(cam["camera_id"]),
                                    summary_lang=eff_lang,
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
  const sidebarList = document.getElementById("tl-cam-list");
  const sidebarSearch = document.getElementById("tl-cam-search");
  const dayFilterInput = document.getElementById("tl-day-filter");
  const globalPills = document.querySelectorAll("[data-global-zoom]");
  const hideIdleChk = document.getElementById("hide-idle-cams");
  const rawSpeechOnlyChk = document.getElementById("raw-speech-only");

  const LEVEL_NAMES = {1: "Hourly", 2: "15-Min", 3: "Verbatim"};
  const camState = {};
  let globalZoom = 1;
  let activeSidebarCam = "ALL";
  let showQuietInSidebar = false;

  const urlParams = new URLSearchParams(window.location.search);
  const initZoom = Number(urlParams.get("zoom") || 0);
  const initHour = urlParams.get("hour") !== null ? Number(urlParams.get("hour")) : null;
  const initQuarter = urlParams.get("quarter") !== null ? Number(urlParams.get("quarter")) : null;
  const initQuery = urlParams.get("q") || "";
  if (dayFilterInput && initQuery) dayFilterInput.value = initQuery;

  for (const cam of DATA.cameras) {
    camState[cam.camera_id] = {
      zoom: initZoom >= 1 && initZoom <= 3 ? initZoom : 1,
      focusHour: initHour,
      focusQuarter: initZoom === 3 ? initQuarter : null
    };
  }
  if (initZoom >= 1 && initZoom <= 3) {
    globalZoom = initZoom;
    globalPills.forEach(btn => btn.classList.toggle("active", Number(btn.dataset.globalZoom) === globalZoom));
  }

  function esc(s) {
    const d = document.createElement("div");
    d.textContent = s == null ? "" : String(s);
    return d.innerHTML;
  }

  function pad2(n) { return String(n).padStart(2, "0"); }

  function quarterRange(q) {
    const h = Math.floor(q / 4), m = (q % 4) * 15;
    const endMin = m + 15;
    const eh = endMin === 60 ? h + 1 : h;
    const em = endMin === 60 ? 0 : endMin;
    return {
      start: pad2(h) + ":" + pad2(m),
      end: eh >= 24 ? "23:59" : (pad2(eh) + ":" + pad2(em)),
      label: pad2(h) + ":" + pad2(m) + " – " + pad2(eh) + ":" + pad2(em)
    };
  }

  function hourRange(h) {
    return {
      start: pad2(h) + ":00",
      end: h >= 23 ? "23:59" : (pad2(h + 1) + ":00"),
      label: pad2(h) + ":00 – " + pad2(h + 1) + ":00"
    };
  }

  function adhocUrlFor(cam, startHHMM, endHHMM, zoomLvl) {
    const params = new URLSearchParams({
      camera: cam.camera_id,
      start_dt: DATA.date + "T" + startHHMM,
      end_dt: DATA.date + "T" + endHHMM,
      bucket: zoomLvl === 1 ? "60" : (zoomLvl === 2 ? "15" : "0")
    });
    return "/adhoc?" + params.toString();
  }

  // Inline Multi-Date Participant & Consent Note Modals
  function promptTagParty(cam, startHHMM, endHHMM) {
    KSConsole.openConfirm({
      title: "Tag Participant · " + cam.room_name + " (" + DATA.date + ")",
      html:
        '<div class="form-grid" style="margin-bottom:0">' +
          '<div class="field"><label>Participant Name</label><input type="text" id="inl-p-name" placeholder="e.g. Mr. Chan" required/></div>' +
          '<div class="field"><label>Role / Organization (Optional)</label><input type="text" id="inl-p-role" placeholder="e.g. Client"/></div>' +
          '<div class="field"><label>From</label><input type="time" id="inl-p-start" value="' + esc(startHHMM) + '"/></div>' +
          '<div class="field"><label>Until</label><input type="time" id="inl-p-end" value="' + esc(endHHMM) + '"/></div>' +
        '</div>',
      confirmLabel: "Save Participant",
      onConfirm: async (showErr) => {
        const nm = (document.getElementById("inl-p-name").value || "").trim();
        if (!nm) { showErr("Enter a participant name."); return; }
        const r = await KSConsole.apiJson("/api/timeline/tag-party", {
          method: "POST",
          json: {
            camera: cam.camera_id,
            date: DATA.date,
            display_name: nm,
            role_note: document.getElementById("inl-p-role").value.trim(),
            start_time: document.getElementById("inl-p-start").value,
            end_time: document.getElementById("inl-p-end").value
          }
        });
        if (!r.ok) { showErr(r.data.error || "Could not save participant."); return; }
        window.location.reload();
      }
    });
  }

  function promptAddNote(cam, startHHMM) {
    KSConsole.openConfirm({
      title: "Add Room Consent / Session Note · " + cam.room_name,
      html:
        '<div class="field" style="margin-bottom:10px"><label>Time on ' + esc(DATA.date) + '</label><input type="time" id="inl-n-time" value="' + esc(startHHMM) + '"/></div>' +
        '<div class="field"><label>Consent or Session Note</label><input type="text" id="inl-n-text" placeholder="e.g. All parties confirmed recording consent"/></div>',
      confirmLabel: "Save Note",
      onConfirm: async (showErr) => {
        const txt = (document.getElementById("inl-n-text").value || "").trim();
        if (!txt) { showErr("Enter a note."); return; }
        const r = await KSConsole.apiJson("/api/timeline/add-note", {
          method: "POST",
          json: {
            camera: cam.camera_id,
            date: DATA.date,
            clock_time: document.getElementById("inl-n-time").value,
            note_text: txt
          }
        });
        if (!r.ok) { showErr(r.data.error || "Could not save note."); return; }
        window.location.reload();
      }
    });
  }

  function setGlobalZoom(z) {
    globalZoom = Math.max(1, Math.min(3, Number(z) || 1));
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

  function matchesDayFilter(textBlob) {
    const q = (dayFilterInput ? dayFilterInput.value : "").trim().toLowerCase();
    if (!q) return true;
    const hay = String(textBlob || "").toLowerCase();
    const toks = q.split(/\s+/).filter(Boolean);
    return toks.every(t => hay.includes(t));
  }

  function renderSidebar() {
    if (!sidebarList) return;
    const sq = (sidebarSearch ? sidebarSearch.value : "").trim().toLowerCase();
    const hasAnyActive = DATA.cameras.some(c => c.day_speech_count > 0 || c.day_action_count > 0);
    const hideQuiet = Boolean(hideIdleChk && hideIdleChk.checked && hasAnyActive && !sq && !showQuietInSidebar);
    const activeCount = DATA.cameras.filter(c => c.day_speech_count > 0 || c.day_action_count > 0).length;
    const totalSp = DATA.cameras.reduce((s, c) => s + Number(c.day_speech_count || 0), 0);
    let hiddenQuietCount = 0;

    let html = '<button type="button" class="tl-cam-btn' + (activeSidebarCam === "ALL" ? ' active' : '') + '" data-scam="ALL">' +
      '<span>' + (hideQuiet ? ('Active Rooms (' + activeCount + ')') : ('All Rooms (' + DATA.cameras.length + ')')) + '</span>' +
      '<span class="badge ' + (totalSp > 0 ? 'ok' : 'muted') + ' num">' + totalSp + '</span></button>';
    for (const c of DATA.cameras) {
      if (sq && !(c.room_name.toLowerCase().includes(sq) || c.camera_id.toLowerCase().includes(sq))) continue;
      const cnt = Number(c.day_speech_count || 0);
      const actCnt = Number(c.day_action_count || 0);
      if (hideQuiet && cnt === 0 && actCnt === 0 && activeSidebarCam !== c.camera_id) {
        hiddenQuietCount++;
        continue;
      }
      html += '<button type="button" class="tl-cam-btn' + (activeSidebarCam === c.camera_id ? ' active' : '') + '" data-scam="' + esc(c.camera_id) + '">' +
        '<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">' + esc(c.room_name) + '</span>' +
        '<span class="badge ' + (cnt > 0 ? 'ok' : 'muted') + ' num">' + (cnt > 0 ? cnt : actCnt) + '</span></button>';
    }
    if (hiddenQuietCount > 0) {
      html += '<button type="button" class="btn-ghost" id="tl-toggle-quiet" style="width:100%;justify-content:center;margin-top:6px;font-size:12px">' +
        'Show ' + hiddenQuietCount + ' quiet room' + (hiddenQuietCount === 1 ? '' : 's') + '</button>';
    } else if (showQuietInSidebar && hideIdleChk && hideIdleChk.checked && hasAnyActive) {
      html += '<button type="button" class="btn-ghost" id="tl-toggle-quiet" style="width:100%;justify-content:center;margin-top:6px;font-size:12px">' +
        'Hide quiet rooms</button>';
    }
    sidebarList.innerHTML = html;
    sidebarList.querySelectorAll("[data-scam]").forEach(btn => {
      btn.onclick = () => {
        activeSidebarCam = btn.dataset.scam;
        renderSidebar();
        renderAll();
      };
    });
    const tq = document.getElementById("tl-toggle-quiet");
    if (tq) {
      tq.onclick = () => {
        showQuietInSidebar = !showQuietInSidebar;
        renderSidebar();
      };
    }
  }

  function renderCameraLane(cam) {
    const st = camState[cam.camera_id];
    const qMap = {};
    for (const s15 of cam.slots_15m) {
      qMap[s15.quarter_index] = s15;
    }

    // 1. 38px Touch-Friendly 24h Scrubber
    let cellsHtml = "";
    for (let q = 0; q < 96; q++) {
      const slot = qMap[q];
      const h = Math.floor(q / 4);
      let cls = "q-cell";
      if (slot) cls += slot.transcript_count > 0 ? " has-speech" : " has-action";
      const inFocus = (st.focusQuarter !== null && st.focusQuarter === q) ||
                      (st.focusQuarter === null && st.focusHour !== null && st.focusHour === h);
      if (inFocus) cls += " in-focus";
      const qr = quarterRange(q);
      const tip = qr.label + (slot ? (" · " + slot.transcript_count + " speech, " + slot.event_count + " activity") : "");
      cellsHtml += '<div class="' + cls + '" data-q="' + q + '" title="' + esc(tip) + '"></div>';
    }
    let hoursLabels = "";
    for (let h = 0; h < 24; h++) {
      hoursLabels += "<span>" + (h % 2 === 0 ? pad2(h) : "") + "</span>";
    }

    // 2. Focus breadcrumb bar
    let curStart = "00:00", curEnd = "23:59";
    if (st.focusQuarter !== null) { const r = quarterRange(st.focusQuarter); curStart = r.start; curEnd = r.end; }
    else if (st.focusHour !== null) { const r = hourRange(st.focusHour); curStart = r.start; curEnd = r.end; }

    let focusHtml = "";
    if (st.zoom > 1 || st.focusHour !== null || st.focusQuarter !== null) {
      let scopeTxt = "Full 24h Day";
      if (st.focusQuarter !== null) scopeTxt = quarterRange(st.focusQuarter).label + " (15-Min)";
      else if (st.focusHour !== null) scopeTxt = hourRange(st.focusHour).label + " (1-Hour)";
      focusHtml = '<div class="focus-bar">' +
        '<strong>' + esc(LEVEL_NAMES[st.zoom]) + '</strong> · <span>' + esc(scopeTxt) + '</span>' +
        '<span style="flex:1"></span>' +
        (st.zoom > 1 ? '<button type="button" class="btn sec sm" data-act="zoom-out">← ' + esc(LEVEL_NAMES[st.zoom - 1]) + '</button>' : '') +
        ((st.focusHour !== null || st.focusQuarter !== null) ? '<button type="button" class="btn sec sm" data-act="clear-focus">All 24h</button>' : '') +
        '<a class="btn sm" href="' + esc(adhocUrlFor(cam, curStart, curEnd, st.zoom)) + '">Session Copy</a>' +
      '</div>';
    }

    // 3. Semantic Zoom Body (1 = Hourly, 2 = 15-Min, 3 = Verbatim / Raw Script)
    let bodyHtml = "";
    if (st.zoom === 1) {
      const hrs = cam.hourly.filter(h => matchesDayFilter((h.topics || []).join(" ") + " " + (h.parties || []).join(" ") + " " + (h.actions_summary || "")));
      if (!hrs.length) {
        bodyHtml = '<div class="muted">No conversations or room activity recorded for this filter.</div>';
      } else {
        bodyHtml = '<div class="tl-spine">' + hrs.map(h => {
          const hr = hourRange(h.hour_index);
          const parties = (h.parties || []).map(p => '<span class="tag party">' + esc(p) + '</span>').join("");
          const topics = (h.topics || []).map(t => "<li>" + esc(t) + "</li>").join("");
          const spBadge = h.transcript_count > 0
            ? '<span class="tag speech">' + h.transcript_count + ' speech</span>'
            : '<span class="tag off">' + h.event_count + ' activity</span>';
          return '<div class="tl-node clickable' + (h.transcript_count > 0 ? ' has-speech' : '') + '" tabindex="0" role="button" data-drill-hour="' + h.hour_index + '">' +
            '<div class="tl-node-head">' +
              '<div><span class="tl-time">' + esc(h.slot_label) + '</span> ' + spBadge + ' ' + parties + '</div>' +
              '<div class="row" style="gap:6px;align-items:center">' +
                '<button type="button" class="btn-ghost" style="min-height:28px;padding:2px 8px;font-size:11.5px" data-tag-start="' + hr.start + '" data-tag-end="' + hr.end + '">+ Tag</button>' +
                '<a class="btn sec sm" data-no-drill href="' + esc(adhocUrlFor(cam, hr.start, hr.end, 1)) + '">Session Copy</a>' +
                '<span class="tl-hint">15-Min →</span>' +
              '</div>' +
            '</div>' +
            (h.actions_summary ? '<div class="muted">Room activity: ' + esc(h.actions_summary) + '</div>' : '') +
            (topics ? '<ul class="tl-topics">' + topics + '</ul>' : '') +
          '</div>';
        }).join("") + '</div>';
      }
    } else if (st.zoom === 2) {
      const list15 = cam.slots_15m.filter(s =>
        (st.focusHour === null || s.hour_index === st.focusHour) &&
        matchesDayFilter((s.topics || []).join(" ") + " " + (s.parties || []).join(" ") + " " + (s.actions_summary || ""))
      );
      if (!list15.length) {
        bodyHtml = '<div class="muted">No 15-minute activity in this window. Click "All 24h" or another colored slot on the 24h bar above.</div>';
      } else {
        bodyHtml = '<div class="tl-spine">' + list15.map(s => {
          const qr = quarterRange(s.quarter_index);
          const parties = (s.parties || []).map(p => '<span class="tag party">' + esc(p) + '</span>').join("");
          const topics = (s.topics || []).map(t => "<li>" + esc(t) + "</li>").join("");
          const spBadge = s.transcript_count > 0
            ? '<span class="tag speech">' + s.transcript_count + ' speech</span>'
            : '<span class="tag off">' + s.event_count + ' activity</span>';
          return '<div class="tl-node clickable' + (s.transcript_count > 0 ? ' has-speech' : '') + '" tabindex="0" role="button" data-drill-quarter="' + s.quarter_index + '">' +
            '<div class="tl-node-head">' +
              '<div><span class="tl-time">' + esc(s.slot_label) + '</span> ' + spBadge + ' ' + parties + '</div>' +
              '<div class="row" style="gap:6px;align-items:center">' +
                '<button type="button" class="btn-ghost" style="min-height:28px;padding:2px 8px;font-size:11.5px" data-tag-start="' + qr.start + '" data-tag-end="' + qr.end + '">+ Tag</button>' +
                '<a class="btn sec sm" data-no-drill href="' + esc(adhocUrlFor(cam, qr.start, qr.end, 2)) + '">Session Copy</a>' +
                '<span class="tl-hint">Verbatim →</span>' +
              '</div>' +
            '</div>' +
            (s.actions_summary ? '<div class="muted">Room activity: ' + esc(s.actions_summary) + '</div>' : '') +
            (topics ? '<ul class="tl-topics">' + topics + '</ul>' : '') +
          '</div>';
        }).join("") + '</div>';
      }
    } else {
      const speechOnly = rawSpeechOnlyChk && rawSpeechOnlyChk.checked;
      const lines = cam.raw_script.filter(item => {
        if (speechOnly && item.entry_type !== "speech") return false;
        if (st.focusQuarter !== null && item.quarter_index !== st.focusQuarter) return false;
        if (st.focusQuarter === null && st.focusHour !== null && item.hour_index !== st.focusHour) return false;
        return matchesDayFilter((item.text || "") + " " + (item.speaker || "") + " " + (item.parties || []).join(" "));
      });
      if (!lines.length) {
        bodyHtml = '<div class="muted">No ' + (speechOnly ? 'speech segments' : 'verbatim entries') + ' matched in this window.</div>';
      } else {
        bodyHtml = '<div style="display:flex;flex-direction:column;gap:6px;max-height:540px;overflow-y:auto;padding-right:4px">' +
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
        '<div title="Device ID: ' + esc(cam.camera_id) + '">' +
          '<span class="cam-title">' + esc(cam.room_name) + '</span> ' +
          (cam.day_speech_count > 0 ? '<span class="tag speech">' + cam.day_speech_count + ' speech</span>' : '') +
          (cam.day_action_count > 0 ? '<span class="tag off">' + cam.day_action_count + ' activity</span>' : '') +
        '</div>' +
        '<div class="row" style="align-items:center;gap:6px">' +
          '<button type="button" class="btn sec sm" data-lane-party>+ Participants</button>' +
          '<button type="button" class="btn sec sm" data-lane-note>+ Note</button>' +
          '<div class="pills">' +
            '<button type="button" class="pill' + (st.zoom === 1 ? ' active' : '') + '" data-cam-zoom="1">Hourly</button>' +
            '<button type="button" class="pill' + (st.zoom === 2 ? ' active' : '') + '" data-cam-zoom="2">15-Min</button>' +
            '<button type="button" class="pill' + (st.zoom === 3 ? ' active' : '') + '" data-cam-zoom="3">Verbatim</button>' +
          '</div>' +
          '<a class="btn sm" href="' + esc(adhocUrlFor(cam, curStart, curEnd, st.zoom)) + '">Session Copy</a>' +
        '</div>' +
      '</div>' +
      '<div class="ruler-wrap" title="Click any 15-minute slot to drill in (or hold Ctrl / ⌘ + Scroll to zoom)">' +
        '<div class="ruler-track">' + cellsHtml + '</div>' +
        '<div class="ruler-hours">' + hoursLabels + '</div>' +
      '</div>' +
      focusHtml +
      bodyHtml;

    lane.querySelectorAll("[data-cam-zoom]").forEach(btn => {
      btn.addEventListener("click", () => zoomCamera(cam.camera_id, Number(btn.dataset.camZoom), st.focusHour, st.focusQuarter));
    });
    const btnOut = lane.querySelector("[data-act='zoom-out']");
    if (btnOut) btnOut.addEventListener("click", () => zoomCamera(cam.camera_id, st.zoom - 1, st.focusHour, null));
    const btnClear = lane.querySelector("[data-act='clear-focus']");
    if (btnClear) btnClear.addEventListener("click", () => { st.focusHour = null; st.focusQuarter = null; renderAll(); });

    lane.querySelector("[data-lane-party]").onclick = () => promptTagParty(cam, curStart === "00:00" ? "09:00" : curStart, curEnd === "23:59" ? "10:00" : curEnd);
    lane.querySelector("[data-lane-note]").onclick = () => promptAddNote(cam, curStart === "00:00" ? "09:00" : curStart);

    lane.querySelectorAll("[data-tag-start]").forEach(btn => {
      btn.addEventListener("click", ev => {
        ev.stopPropagation();
        promptTagParty(cam, btn.dataset.tagStart, btn.dataset.tagEnd);
      });
    });
    lane.querySelectorAll("[data-note-time]").forEach(btn => {
      btn.addEventListener("click", ev => {
        ev.stopPropagation();
        promptAddNote(cam, btn.dataset.noteTime);
      });
    });
    lane.querySelectorAll("[data-no-drill]").forEach(a => {
      a.addEventListener("click", ev => ev.stopPropagation());
    });

    lane.querySelectorAll("[data-drill-hour]").forEach(el => {
      const go = () => zoomCamera(cam.camera_id, 2, Number(el.dataset.drillHour), null);
      el.addEventListener("click", go);
      el.addEventListener("keydown", ev => {
        if ((ev.key === "Enter" || ev.key === " ") && ev.target === el) { ev.preventDefault(); go(); }
      });
    });
    lane.querySelectorAll("[data-drill-quarter]").forEach(el => {
      const go = () => zoomCamera(cam.camera_id, 3, Math.floor(Number(el.dataset.drillQuarter) / 4), Number(el.dataset.drillQuarter));
      el.addEventListener("click", go);
      el.addEventListener("keydown", ev => {
        if ((ev.key === "Enter" || ev.key === " ") && ev.target === el) { ev.preventDefault(); go(); }
      });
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

    // Trackpad-safe zoom: ONLY zoom on Ctrl/Cmd + Wheel so two-finger vertical page scrolling never hijacks
    let lastWheel = 0;
    lane.addEventListener("wheel", ev => {
      if (!ev.ctrlKey && !ev.metaKey) return;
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
    }, { passive: false });

    return lane;
  }

  function renderAll() {
    container.innerHTML = "";
    const hasAnyActive = DATA.cameras.some(c => c.day_speech_count > 0 || c.day_action_count > 0);
    const hideIdle = hideIdleChk && hideIdleChk.checked && hasAnyActive && activeSidebarCam === "ALL";
    let shown = 0;
    for (const cam of DATA.cameras) {
      if (activeSidebarCam !== "ALL" && cam.camera_id !== activeSidebarCam) continue;
      if (hideIdle && cam.day_speech_count === 0 && cam.day_action_count === 0) continue;
      container.appendChild(renderCameraLane(cam));
      shown++;
    }
    if (shown === 0) {
      container.innerHTML = '<div class="card"><p class="muted">No rooms matched the active filter on ' + esc(DATA.date) + '.</p></div>';
    }
  }

  globalPills.forEach(btn => {
    btn.addEventListener("click", () => setGlobalZoom(Number(btn.dataset.globalZoom)));
  });
  if (hideIdleChk) hideIdleChk.addEventListener("change", () => { showQuietInSidebar = false; renderSidebar(); renderAll(); });
  if (rawSpeechOnlyChk) rawSpeechOnlyChk.addEventListener("change", renderAll);
  if (dayFilterInput) dayFilterInput.addEventListener("input", renderAll);
  if (sidebarSearch) sidebarSearch.addEventListener("input", renderSidebar);

  renderSidebar();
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

        def _shell_context(self) -> tuple[str, bool]:
            org_name = portal.store.get_setting("org_name", "")
            local_priv = True
            with contextlib.suppress(Exception):
                s = cfg_lib.load_all_settings(portal.console.paths)
                if s.vision_provider == "openai-compatible" and s.vision_base_url:
                    low = s.vision_base_url.lower()
                    if not any(t in low for t in ("127.0.0.1", "localhost", "://10.", "://192.168.", "://172.")):
                        local_priv = False
            return org_name, local_priv

        def _require_auth(self, *, require_admin: bool = False) -> tuple[str, str] | None:
            if not portal.store.has_portal_secret():
                self._redirect("/setup-pin")
                return None
            hit = portal.sessions.validate_with_role(self._session_token())
            if hit is None:
                self._redirect("/login")
                return None
            csrf, role = hit
            if require_admin and role != "admin":
                self._redirect("/monitor?" + urlencode({"err": "Administrator access is required for System and Settings."}))
                return None
            return csrf, role

        def _require_api_auth(
            self,
            *,
            check_csrf: bool = False,
            require_admin: bool = False,
            payload: dict[str, Any] | None = None,
        ) -> tuple[str, str] | None:
            if not portal.store.has_portal_secret():
                self._send_json(401, {
                    "ok": False,
                    "error": "First-time PIN setup required",
                    "login_url": "/setup-pin",
                    "setup_pin_required": True,
                })
                return None
            hit = portal.sessions.validate_with_role(self._session_token())
            if hit is None:
                self._send_json(401, {"ok": False, "error": "Authentication required", "login_url": "/login"})
                return None
            csrf, role = hit
            if check_csrf:
                hdr_tok = self.headers.get("X-CSRF-Token", "").strip()
                body_tok = str((payload or {}).get("csrf_token") or "").strip()
                cand = hdr_tok or body_tok
                if not (cand and secrets.compare_digest(cand, csrf)):
                    self._send_json(403, {"ok": False, "error": "Invalid CSRF token"})
                    return None
            if require_admin and role != "admin":
                self._send_json(403, {"ok": False, "error": "Administrator passcode required for this action."})
                return None
            return csrf, role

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
                return self.rfile.read(min(length, max_bytes + 1))
            return self.rfile.read(length) if length else b""

        def _send_bytes(
            self,
            status: int,
            data: bytes,
            content_type: str,
            *,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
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

        def _full_config_payload(self) -> dict[str, Any]:
            base = portal.console.get_config_payload()
            rooms = iv_lib.discover_cameras(portal.store)
            base["portal_settings"] = portal.store.get_settings()
            base["rooms"] = rooms
            base["viewer_pin_enabled"] = portal.store.has_viewer_secret()
            base["mediamtx"] = portal.console.get_mediamtx_state(include_admin_fields=True, fallback_rooms=rooms)
            return base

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
                    "setupCompleted": portal.is_setup_completed(),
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
                <div class="card" style="padding:28px 30px">
                  <div style="display:flex;align-items:center;gap:12px;margin-bottom:16px">
                    <div class="rail-brand" style="margin:0">KS</div>
                    <div>
                      <h2 style="margin:0;font-size:21px">First-Time Security Setup</h2>
                      <div class="muted">Welcome to Keystone Local AI for UniFi Protect</div>
                    </div>
                  </div>

                  <div class="preflight-list">
                    <div class="preflight-item">
                      <span class="preflight-check"><svg class="ico sm"><use href="#ico-check"/></svg></span>
                      <div><strong>100% On-Premises Privacy</strong><div class="muted">Audio, video &amp; transcripts never leave your local network</div></div>
                    </div>
                    <div class="preflight-item">
                      <span class="preflight-check"><svg class="ico sm"><use href="#ico-check"/></svg></span>
                      <div><strong>Private GPU AI Hardware Verified</strong><div class="muted">Local NVIDIA speech, vision &amp; search pipelines ready</div></div>
                    </div>
                    <div class="preflight-item">
                      <span class="preflight-check"><svg class="ico sm"><use href="#ico-check"/></svg></span>
                      <div><strong>Zero Video Duplication</strong><div class="muted">All camera recordings remain on your UniFi Protect NVR</div></div>
                    </div>
                  </div>

                  <form method="post" action="/setup-pin">
                    <div class="field" style="margin-bottom:12px">
                      <label>Create Administrator Passcode / PIN (4–64 characters)</label>
                      <input type="password" name="pin" minlength="4" maxlength="64" placeholder="Enter 4–64 character passcode" required autofocus/>
                    </div>
                    <div class="field" style="margin-bottom:16px">
                      <label>Confirm Passcode / PIN</label>
                      <input type="password" name="pin_confirm" minlength="4" maxlength="64" placeholder="Re-enter passcode" required/>
                    </div>
                    <button type="submit" class="btn" style="width:100%;min-height:42px">Save Passcode &amp; Continue →</button>
                  </form>
                </div>
                """
                self._send_html(200, _portal_shell_html(
                    title="Welcome Setup", active_nav="", body_html=body, flash_msg=msg, flash_err=err,
                    authenticated=False, onboarding_mode=True, narrow_onboard=True,
                ))
                return

            if route == "/login":
                if not portal.store.has_portal_secret():
                    self._redirect("/setup-pin")
                    return
                hit = portal.sessions.validate_with_role(self._session_token())
                if hit is not None:
                    self._redirect(portal.default_landing_route(hit[1]))
                    return
                wait_s = portal.sessions.check_lockout(self._client_ip())
                lock_err = f"Too many failed attempts. Please wait {wait_s}s." if wait_s else err
                org_name = portal.store.get_setting("org_name", "").strip()
                sub_lbl = org_name or "100% On-Premises Local AI & Transcript Console"
                body = f"""
                <div class="card" style="padding:28px 30px">
                  <div style="display:flex;align-items:center;gap:12px;margin-bottom:18px">
                    <div class="rail-brand" style="margin:0">KS</div>
                    <div>
                      <h2 style="margin:0;font-size:20px">Keystone Local AI</h2>
                      <div class="muted">{esc(sub_lbl)}</div>
                    </div>
                  </div>
                  <form method="post" action="/login">
                    <div class="field" style="margin-bottom:16px">
                      <label>Passcode / PIN</label>
                      <input type="password" name="pin" placeholder="Enter Admin or Viewer passcode" required autofocus/>
                    </div>
                    <button type="submit" class="btn" style="width:100%;min-height:42px">Sign In</button>
                  </form>
                </div>
                """
                self._send_html(200, _portal_shell_html(
                    title="Sign In", active_nav="", body_html=body, flash_msg=msg, flash_err=lock_err,
                    authenticated=False, onboarding_mode=True, narrow_onboard=True,
                ))
                return

            # JSON / Binary API GET endpoints return 401/403 JSON
            if route.startswith("/api/"):
                admin_only_gets = {"/api/config/state", "/api/backup/download", "/api/logs"}
                needs_admin = route in admin_only_gets or route.startswith("/api/jobs/")
                auth = self._require_api_auth(require_admin=needs_admin)
                if auth is None:
                    return

                if route == "/api/timeline":
                    eff_lang = portal.store.get_setting("default_summary_lang", "en")
                    payload = iv_lib.build_day_timeline_payload(
                        portal.store,
                        date_str=qs.get("date") or None,
                        camera_id=qs.get("camera", "ALL"),
                        summary_lang=eff_lang,
                        refresh_llm=(qs.get("refresh") == "1"),
                        llm_fn=portal.llm_fn,
                    )
                    self._send_json(200, payload)
                    return

                if route == "/api/search":
                    res = portal.store.search_all(
                        qs.get("q", ""),
                        camera_id=qs.get("camera", "ALL"),
                        date_from=qs.get("from", ""),
                        date_to=qs.get("to", ""),
                        kind=qs.get("kind", "all"),
                        limit=int(qs.get("limit") or 50),
                    )
                    self._send_json(200, res)
                    return

                if route == "/api/monitor/status":
                    self._send_json(200, portal.console.collect_monitor_snapshot())
                    return

                if route == "/api/mediamtx/state":
                    _, req_role = auth
                    rooms = iv_lib.discover_cameras(portal.store)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "mediamtx": portal.console.get_mediamtx_state(
                                include_admin_fields=(req_role == "admin"),
                                fallback_rooms=rooms,
                            ),
                        },
                    )
                    return

                if route == "/api/config/state":
                    self._send_json(200, self._full_config_payload())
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

            admin_pages = {"/system", "/config", "/wizard", "/settings"}
            auth = self._require_auth(require_admin=(route in admin_pages))
            if auth is None:
                return
            csrf, role = auth

            if route == "/":
                self._redirect(portal.default_landing_route(role))
                return
            if route == "/monitor":
                self._render_monitor(csrf, role, msg, err)
                return
            if route == "/system":
                self._render_system(csrf, role, msg, err)
                return
            if route == "/wizard":
                self._render_wizard(csrf, role, msg, err)
                return
            if route == "/config":
                self._render_config(csrf, role, qs.get("tab", "protect"), msg, err)
                return
            if route == "/settings":
                self._render_config(csrf, role, qs.get("tab", "workspace"), msg, err)
                return
            if route == "/timeline":
                self._render_timeline(csrf, role, qs, msg, err)
                return
            if route == "/daily":
                self._render_daily(csrf, role, qs, msg, err)
                return
            if route == "/adhoc":
                self._render_adhoc(csrf, role, qs, msg, err)
                return
            if route == "/live":
                self._render_live(csrf, role, qs, msg, err)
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

        def _render_monitor(self, csrf: str, role: str, msg: str, err: str) -> None:
            snap = portal.console.collect_monitor_snapshot()
            org_name = portal.store.get_setting("org_name", "")
            body = wc_lib.render_monitor_body(snap, is_admin=(role == "admin"))
            self._send_html(200, _portal_shell_html(
                title="Overview",
                active_nav="monitor",
                body_html=body,
                csrf_token=csrf,
                role=role,
                org_name=org_name,
                local_privacy_ok=bool(snap.get("local_privacy_verified", True)),
                flash_msg=msg,
                flash_err=err,
                wide_wrap=True,
            ))

        def _render_system(self, csrf: str, role: str, msg: str, err: str) -> None:
            snap = portal.console.collect_monitor_snapshot()
            cfg = portal.console.get_config_payload()
            org_name = portal.store.get_setting("org_name", "")
            body = wc_lib.render_system_body(snap, cfg)
            self._send_html(200, _portal_shell_html(
                title="System & AI Engines",
                active_nav="system",
                body_html=body,
                csrf_token=csrf,
                role=role,
                org_name=org_name,
                local_privacy_ok=bool(snap.get("local_privacy_verified", True)),
                flash_msg=msg,
                flash_err=err,
                wide_wrap=True,
            ))

        def _render_wizard(self, csrf: str, role: str, msg: str, err: str) -> None:
            cfg = portal.console.get_config_payload()
            ps = portal.store.get_settings()
            is_first_boot = not portal.is_setup_completed()
            body = wc_lib.render_wizard_body(cfg, ps)
            org_name, local_priv = self._shell_context()
            self._send_html(200, _portal_shell_html(
                title="Guided Setup",
                active_nav="wizard",
                body_html=body,
                csrf_token=csrf,
                role=role,
                org_name=org_name,
                local_privacy_ok=local_priv,
                flash_msg=msg,
                flash_err=err,
                onboarding_mode=is_first_boot,
                wide_wrap=not is_first_boot,
            ))

        def _render_config(self, csrf: str, role: str, active_tab: str, msg: str, err: str) -> None:
            full = self._full_config_payload()
            body = wc_lib.render_config_body(
                full,
                portal_settings=full["portal_settings"],
                rooms=full["rooms"],
                viewer_pin_enabled=full["viewer_pin_enabled"],
                active_tab=active_tab,
            )
            org_name, local_priv = self._shell_context()
            self._send_html(200, _portal_shell_html(
                title="Settings",
                active_nav="config",
                body_html=body,
                csrf_token=csrf,
                role=role,
                org_name=org_name,
                local_privacy_ok=local_priv,
                flash_msg=msg,
                flash_err=err,
                wide_wrap=True,
            ))

        def _render_timeline(self, csrf: str, role: str, qs: dict[str, str], msg: str, err: str) -> None:
            avail_dates = iv_lib.list_available_dates(portal.store, limit=10)
            today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
            auto_jumped = False
            if qs.get("date"):
                date_str = qs["date"]
            else:
                speech_day = next((d["date"] for d in avail_dates if d["speech_count"] > 0), "")
                date_str = speech_day or today
                auto_jumped = bool(speech_day and speech_day != today)

            cam_filter = (qs.get("camera") or "ALL").strip() or "ALL"
            eff_lang = portal.store.get_setting("default_summary_lang", "en")
            payload = iv_lib.build_day_timeline_payload(
                portal.store,
                date_str=date_str,
                camera_id=cam_filter,
                summary_lang=eff_lang,
                refresh_llm=(qs.get("refresh") == "1"),
                llm_fn=portal.llm_fn,
            )

            all_cams = iv_lib.discover_cameras(portal.store)
            cam_opts = ['<option value="ALL">All Rooms</option>']
            for c in all_cams:
                sel = " selected" if c["camera_id"] == cam_filter.upper() else ""
                badge = f" ({c['transcript_count']} speech)" if c["transcript_count"] else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])}{esc(badge)}</option>')

            chips_html = "".join(
                f'<a class="date-chip{" active" if d["date"] == date_str else ""}" '
                f'href="/timeline?{urlencode({"date": d["date"], "camera": cam_filter})}">'
                f'{esc(d["date"])} · {int(d["speech_count"])} speech</a>'
                for d in avail_dates
            )

            jump_notice = (
                f'<div class="alert info" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">'
                f'<span>Showing <strong>{esc(date_str)}</strong> — the most recent day with recorded speech.</span>'
                f'<a class="btn sec sm" href="/timeline?{urlencode({"date": today, "camera": cam_filter})}">Switch to Today ({esc(today)})</a></div>'
                if auto_jumped else ""
            )

            safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
            org_name, local_priv = self._shell_context()

            body = f"""
            {jump_notice}
            <div class="sticky-zoom">
              <div class="row" style="justify-content:space-between;align-items:center">
                <form method="get" action="/timeline" class="row" style="align-items:center;margin:0;gap:10px">
                  <div class="field" style="min-width:142px;flex:0">
                    <label>Date</label>
                    <input type="date" name="date" value="{esc(date_str)}" onchange="this.form.submit()"/>
                  </div>
                  <div class="field" style="min-width:200px;flex:0">
                    <label>Room Scope</label>
                    <select name="camera" onchange="this.form.submit()">{"".join(cam_opts)}</select>
                  </div>
                  <div class="field" style="min-width:210px;flex:1">
                    <label>Filter Day</label>
                    <input type="text" id="tl-day-filter" placeholder="Filter topics, speech or people..."/>
                  </div>
                  <label style="font-size:12.5px;font-weight:600;margin-top:18px;display:flex;align-items:center;gap:5px;cursor:pointer">
                    <input type="checkbox" id="hide-idle-cams" checked/> Active Rooms Only
                  </label>
                  <label style="font-size:12.5px;font-weight:600;margin-top:18px;display:flex;align-items:center;gap:5px;cursor:pointer">
                    <input type="checkbox" id="raw-speech-only"/> Speech Only
                  </label>
                </form>

                <div class="pills">
                  <button type="button" class="pill active" data-global-zoom="1">1 · Hourly (Default)</button>
                  <button type="button" class="pill" data-global-zoom="2">2 · 15-Min</button>
                  <button type="button" class="pill" data-global-zoom="3">3 · Raw Script</button>
                </div>
              </div>
              <div class="date-chips">{chips_html}</div>
            </div>

            <div class="tl-layout">
              <aside class="tl-sidebar" aria-label="Room switcher">
                <input type="text" id="tl-cam-search" placeholder="Find room..." style="width:100%;min-height:34px;margin-bottom:8px;font-size:12.5px"/>
                <div id="tl-cam-list" style="display:flex;flex-direction:column;gap:3px"></div>
              </aside>
              <div id="camera-lanes" style="min-width:0"></div>
            </div>

            <script id="timeline-payload" type="application/json">{safe_json}</script>
            <script>{_TIMELINE_JS}</script>
            """
            self._send_html(200, _portal_shell_html(
                title="Cameras & Conversations",
                active_nav="timeline",
                body_html=body,
                csrf_token=csrf,
                role=role,
                org_name=org_name,
                local_privacy_ok=local_priv,
                flash_msg=msg,
                flash_err=err,
                wide_wrap=True,
            ))

        def _render_daily(self, csrf: str, role: str, qs: dict[str, str], msg: str, err: str) -> None:
            today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
            date_str = qs.get("date", today)
            bucket = 15 if qs.get("bucket") == "15" else 60
            cam_filter = (qs.get("camera") or "ALL").strip() or "ALL"

            cams = iv_lib.discover_cameras(portal.store)
            scope_slug = iv_lib.safe_slug(cam_filter.lower())
            report_id = f"daily-{date_str}-{scope_slug}-{bucket}m"
            rep = portal.store.get_report(report_id)

            cam_opts = ['<option value="ALL">All Consented Rooms</option>']
            for c in cams:
                sel = " selected" if c["camera_id"] == cam_filter.upper() else ""
                stats_badge = f" ({c['transcript_count']} speech)" if c["transcript_count"] else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])}{esc(stats_badge)}</option>')

            q15 = urlencode({"date": date_str, "camera": cam_filter, "bucket": "15"})
            q60 = urlencode({"date": date_str, "camera": cam_filter, "bucket": "60"})

            if rep is not None:
                parties = json.loads(str(rep.get("parties_json") or "[]"))
                buckets = json.loads(str(rep.get("buckets_json") or "[]"))
                rows = []
                for b in buckets:
                    p_tags = "".join(f'<span class="tag party">{esc(str(p))}</span>' for p in (b.get("parties") or [])) or "—"
                    t_list = "<br/>".join(f"• {esc(str(t))}" for t in (b.get("topics") or [])) or "—"
                    rows.append(
                        f'<tr><td><strong>{esc(str(b.get("slot_label") or ""))}</strong></td>'
                        f'<td>{esc(str(b.get("room_name") or b.get("camera_id") or ""))}</td>'
                        f"<td>{p_tags}</td>"
                        f'<td>{esc(str(b.get("actions_summary") or "—"))}</td>'
                        f"<td>{t_list}</td>"
                        f'<td class="num">{int(b.get("transcript_count") or 0)}</td></tr>'
                    )
                table_block = (
                    "<table><thead><tr><th>Time</th><th>Room</th><th>Participants</th>"
                    "<th>Room Activity</th><th>Topics Discussed</th><th>Speech</th></tr></thead>"
                    f"<tbody>{''.join(rows)}</tbody></table>"
                    if rows
                    else '<p class="muted">No conversations or room activity recorded on this date.</p>'
                )
                rid = esc(str(rep["report_id"]))
                heading = "15-Minute Detail" if bucket == 15 else "Hourly Overview"
                is_pinned = int(rep.get("pinned") or 0) == 1
                pin_badge = ' <span class="badge warn"><svg class="ico sm"><use href="#ico-lock"/></svg>Legal Hold</span>' if is_pinned else ""
                rep_html = f"""
                <div class="card">
                  <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px">
                    <div>
                      <h2 style="margin:0">{esc(str(rep["title"]))}{pin_badge}</h2>
                      <div class="muted">Record ID: <code>{rid}</code> · Participants: {"".join(f'<span class="tag party">{esc(str(p))}</span>' for p in parties) or "None tagged"}</div>
                    </div>
                    <div class="row" style="align-items:center">
                      <a class="btn" target="_blank" href="/report/{rid}/view">Print Preview / Save PDF</a>
                      <details style="position:relative">
                        <summary class="btn sec" style="list-style:none">More Formats ▾</summary>
                        <div class="card" style="position:absolute;right:0;top:42px;z-index:30;min-width:170px;padding:8px;display:flex;flex-direction:column;gap:6px">
                          <a class="btn sec sm" href="/report/{rid}/download/html">Download HTML</a>
                          <a class="btn sec sm" href="/report/{rid}/download/md">Download Markdown</a>
                          <a class="btn sec sm" href="/report/{rid}/download/json">Download JSON</a>
                        </div>
                      </details>
                    </div>
                  </div>
                  <h3>Executive Summary</h3>
                  <div class="exec-pre" style="margin-bottom:16px">{esc(str(rep.get("executive_summary") or ""))}</div>
                  <h3>{heading}</h3>
                  {table_block}
                </div>
                """
            else:
                # Auto-render Live Rolling Digest immediately so users never hit an empty "Click Generate" wall!
                eff_lang = portal.store.get_setting("default_summary_lang", "en")
                live_tl = iv_lib.build_day_timeline_payload(
                    portal.store, date_str=date_str, camera_id=cam_filter, summary_lang=eff_lang, llm_fn=portal.llm_fn
                )
                live_rows: list[str] = []
                for c in live_tl.get("cameras") or []:
                    slots = c.get("slots_15m") if bucket == 15 else c.get("hourly")
                    for s in slots or []:
                        p_tags = "".join(f'<span class="tag party">{esc(str(p))}</span>' for p in (s.get("parties") or [])) or "—"
                        t_list = "<br/>".join(f"• {esc(str(t))}" for t in (s.get("topics") or [])) or "—"
                        live_rows.append(
                            f'<tr><td><strong>{esc(str(s.get("slot_label") or ""))}</strong></td>'
                            f'<td>{esc(str(c.get("room_name") or ""))}</td>'
                            f"<td>{p_tags}</td>"
                            f'<td>{esc(str(s.get("actions_summary") or "—"))}</td>'
                            f"<td>{t_list}</td>"
                            f'<td class="num">{int(s.get("transcript_count") or 0)}</td></tr>'
                        )
                live_tbl = (
                    "<table><thead><tr><th>Time</th><th>Room</th><th>Participants</th>"
                    "<th>Room Activity</th><th>Topics Discussed</th><th>Speech</th></tr></thead>"
                    f"<tbody>{''.join(live_rows)}</tbody></table>"
                    if live_rows
                    else f'<p class="muted">No conversations or room activity recorded yet for <strong>{esc(date_str)}</strong>.</p>'
                )
                rep_html = f"""
                <div class="card">
                  <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
                    <div>
                      <h2 style="margin:0">Live Digest · {esc(date_str)} ({("15-Minute Detail" if bucket == 15 else "Hourly Overview")})</h2>
                      <div class="muted">Click <strong>Compile Official PDF Snapshot</strong> above to archive a permanent printable PDF &amp; record ID.</div>
                    </div>
                    <span class="badge info">Live Rolling View</span>
                  </div>
                  {live_tbl}
                </div>
                """

            recent_daily = portal.store.list_reports(kind="daily", limit=15)
            del_col = role == "admin"
            rec_rows_list: list[str] = []
            for r in recent_daily:
                rid_s = esc(str(r["report_id"]))
                r_pin = int(r.get("pinned") or 0) == 1
                hold_tag = ' <span class="badge warn"><svg class="ico sm"><use href="#ico-lock"/></svg>Legal Hold</span>' if r_pin else ""
                admin_btns = ""
                if del_col:
                    admin_btns = (
                        f' <button type="button" class="btn sec sm" data-pin-rep="{rid_s}" data-pinned="{"1" if r_pin else "0"}">'
                        f'{"Release Hold" if r_pin else "Legal Hold"}</button>'
                        + ("" if r_pin else f' <button type="button" class="btn sec sm" data-del-rep="{rid_s}">Delete</button>')
                    )
                rec_rows_list.append(
                    f'<tr><td><strong>{esc(str(r.get("report_date") or ""))}</strong>{hold_tag}</td>'
                    f'<td>{esc(str(r.get("room_name") or r["camera_id"]))}</td>'
                    f'<td>{"15-Minute Detail" if int(r["bucket_minutes"]) == 15 else "Hourly Overview"}</td>'
                    f'<td style="text-align:right"><a class="btn sm" target="_blank" href="/report/{rid_s}/view">Print Preview / PDF</a>'
                    + admin_btns
                    + "</td></tr>"
                )
            rec_rows = "".join(rec_rows_list)

            del_js = """
            <script>
            document.querySelectorAll("[data-pin-rep]").forEach(btn => {
              btn.onclick = async () => {
                const rid = btn.getAttribute("data-pin-rep");
                const nextPin = btn.getAttribute("data-pinned") !== "1";
                const r = await KSConsole.apiJson("/api/reports/pin", { method: "POST", json: { report_id: rid, pinned: nextPin } });
                if (r.ok) window.location.reload();
              };
            });
            document.querySelectorAll("[data-del-rep]").forEach(btn => {
              btn.onclick = () => {
                const rid = btn.getAttribute("data-del-rep");
                KSConsole.openConfirm({
                  title: "Delete Saved Report",
                  html: "Permanently remove report <code>" + KSConsole.esc(rid) + "</code> and its exported files?",
                  btnClass: "danger",
                  confirmLabel: "Delete Report",
                  onConfirm: async (showErr) => {
                    const r = await KSConsole.apiJson("/api/reports/delete", { method: "POST", json: { report_id: rid } });
                    if (!r.ok) { showErr(r.data.error || "Delete failed"); return; }
                    window.location.reload();
                  }
                });
              };
            });
            </script>
            """ if del_col else ""

            org_name, local_priv = self._shell_context()
            body = f"""
            {_reports_subnav_html("daily")}
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:14px">
                <div>
                  <h2 style="margin:0">Daily Room Digests</h2>
                  <div class="muted">100-language automatic speech recognition summarized into clean 15-minute and hourly executive digests.</div>
                </div>
                <div class="pills">
                  <a class="pill{" active" if bucket == 60 else ""}" href="/daily?{q60}">Hourly Overview</a>
                  <a class="pill{" active" if bucket == 15 else ""}" href="/daily?{q15}">15-Minute Detail</a>
                </div>
              </div>
              <form method="post" action="/daily/generate" class="row">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="field">
                  <label>Date</label>
                  <input type="date" name="date" value="{esc(date_str)}" required/>
                </div>
                <div class="field">
                  <label>Room</label>
                  <select name="camera">{"".join(cam_opts)}</select>
                </div>
                <div class="field">
                  <label>Summary Detail</label>
                  <select name="bucket">
                    <option value="60"{" selected" if bucket == 60 else ""}>Hourly Overview</option>
                    <option value="15"{" selected" if bucket == 15 else ""}>15-Minute Detail</option>
                  </select>
                </div>
                <button type="submit" class="btn">Compile Official PDF Snapshot</button>
              </form>
            </div>
            {rep_html}
            <div class="card">
              <h3>Archived Daily Snapshots</h3>
              {("<table><thead><tr><th>Date</th><th>Scope</th><th>Detail</th><th></th></tr></thead><tbody>" + rec_rows + "</tbody></table>") if rec_rows else '<p class="muted">No archived snapshots yet.</p>'}
            </div>
            {del_js}
            """
            self._send_html(200, _portal_shell_html(
                title="Reports & Copies",
                active_nav="daily",
                body_html=body,
                csrf_token=csrf,
                role=role,
                org_name=org_name,
                local_privacy_ok=local_priv,
                flash_msg=msg,
                flash_err=err,
            ))

        def _render_adhoc(self, csrf: str, role: str, qs: dict[str, str], msg: str, err: str) -> None:
            now_dt = dt.datetime.now().astimezone()
            amend_rep = portal.store.get_report(qs["amend"]) if qs.get("amend") else None
            if amend_rep is not None:
                s_loc = dt.datetime.fromtimestamp(int(amend_rep["start_ms"]) / 1000.0, tz=now_dt.tzinfo)
                e_loc = dt.datetime.fromtimestamp(int(amend_rep["end_ms"]) / 1000.0, tz=now_dt.tzinfo)
                start_default = s_loc.strftime("%Y-%m-%dT%H:%M")
                end_default = e_loc.strftime("%Y-%m-%dT%H:%M")
                sel_cam_q = str(amend_rep.get("camera_id") or "").strip().upper()
                sel_bucket_q = str(int(amend_rep.get("bucket_minutes") or 0))
                title_default = str(amend_rep.get("title") or "")
                parties_default = ", ".join(str(p) for p in json.loads(str(amend_rep.get("parties_json") or "[]")))
            else:
                start_default = qs.get("start_dt") or (now_dt - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")
                end_default = qs.get("end_dt") or now_dt.strftime("%Y-%m-%dT%H:%M")
                sel_cam_q = (qs.get("camera") or "").strip().upper()
                sel_bucket_q = qs.get("bucket", "15")
                title_default = qs.get("title", "")
                parties_default = qs.get("parties", "")

            cams = iv_lib.discover_cameras(portal.store)
            known_names = sorted({
                (str(a["display_name"]) + (f" ({a['role_note']})" if a.get("role_note") else "")).strip()
                for a in portal.store.list_party_aliases()
                if str(a.get("display_name") or "").strip()
            })
            parties_datalist = (
                '<datalist id="known-parties-list">'
                + "".join(f'<option value="{esc(nm)}"></option>' for nm in known_names[:40])
                + "</datalist>"
            )

            cam_opts = []
            for c in cams:
                sel = " selected" if c["camera_id"] == sel_cam_q else ""
                stats_badge = f" ({c['transcript_count']} speech)" if c["transcript_count"] else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])}{esc(stats_badge)}</option>')
            if not cam_opts:
                cam_opts.append('<option value="ROOM1">Room 1</option>')

            focus_id = qs.get("report_id", "")
            focus_html = ""
            if focus_id:
                rep = portal.store.get_report(focus_id)
                if rep is not None:
                    rid = esc(str(rep["report_id"]))
                    f_pin = int(rep.get("pinned") or 0) == 1
                    hold_badge = ' <span class="badge warn"><svg class="ico sm"><use href="#ico-lock"/></svg>Legal Hold</span>' if f_pin else ""
                    focus_html = f"""
                    <div class="card" style="border-color:var(--accent);border-width:1.5px">
                      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
                        <div>
                          <h2 style="margin:0">Session &amp; Participant Copy Ready{hold_badge}</h2>
                          <div class="muted"><strong>{esc(str(rep["title"]))}</strong> · Video retained on local UniFi Protect NVR</div>
                        </div>
                        <div class="row" style="align-items:center">
                          <a class="btn" target="_blank" href="/report/{rid}/view">Print Preview / Save PDF</a>
                          <a class="btn sec" href="/report/{rid}/download/zip">Participant Package (.ZIP)</a>
                          <a class="btn sec" href="/adhoc?amend={rid}">Amend</a>
                          <details style="position:relative">
                            <summary class="btn-ghost" style="list-style:none">More Formats ▾</summary>
                            <div class="card" style="position:absolute;right:0;top:42px;z-index:30;min-width:175px;padding:8px;display:flex;flex-direction:column;gap:6px">
                              <a class="btn sec sm" href="/report/{rid}/download/txt">Verbatim Text (.TXT)</a>
                              <a class="btn sec sm" href="/report/{rid}/download/srt">Subtitles (.SRT)</a>
                              <a class="btn sec sm" href="/report/{rid}/download/md">Markdown (.MD)</a>
                              <a class="btn sec sm" href="/report/{rid}/download/json">Structured (.JSON)</a>
                            </div>
                          </details>
                        </div>
                      </div>
                      <div class="exec-pre">{esc(str(rep.get("executive_summary") or ""))}</div>
                    </div>
                    """

            adhoc_list = portal.store.list_reports(kind="adhoc", limit=25)
            del_col = role == "admin"
            rows = []
            for r in adhoc_list:
                rid = esc(str(r["report_id"]))
                b_m = int(r["bucket_minutes"])
                gran = f"{b_m}-Min" if b_m > 0 else "Unified Session"
                r_pin = int(r.get("pinned") or 0) == 1
                hold_tag = ' <span class="badge warn"><svg class="ico sm"><use href="#ico-lock"/></svg>Legal Hold</span>' if r_pin else ""
                admin_btns = ""
                if del_col:
                    admin_btns = (
                        f' <button type="button" class="btn sec sm" data-pin-rep="{rid}" data-pinned="{"1" if r_pin else "0"}">'
                        f'{"Release Hold" if r_pin else "Legal Hold"}</button>'
                        + ("" if r_pin else f' <button type="button" class="btn sec sm" data-del-rep="{rid}">Delete</button>')
                    )
                rows.append(
                    f'<tr><td><strong>{esc(str(r["title"]))}</strong>{hold_tag}<div class="muted num">{esc(iv_lib.fmt_datetime(int(r["start_ms"])))} → {esc(iv_lib.fmt_clock(int(r["end_ms"])))}</div></td>'
                    f'<td>{esc(str(r.get("room_name") or r["camera_id"]))}</td>'
                    f"<td>{esc(gran)}</td>"
                    f'<td style="text-align:right">'
                    f'<a class="btn sm" target="_blank" href="/report/{rid}/view">Print / PDF</a> '
                    f'<a class="btn sec sm" href="/report/{rid}/download/zip">Package .ZIP</a> '
                    f'<a class="btn sec sm" href="/adhoc?amend={rid}">Amend</a>'
                    + admin_btns
                    + "</td></tr>"
                )

            preset_js = """
            <script>
            (function() {
              function pad(n){return String(n).padStart(2,"0");}
              function fmtLocal(d){return d.getFullYear()+"-"+pad(d.getMonth()+1)+"-"+pad(d.getDate())+"T"+pad(d.getHours())+":"+pad(d.getMinutes());}
              document.querySelectorAll("[data-win-preset]").forEach(btn => {
                btn.onclick = () => {
                  const now = new Date();
                  const sEl = document.getElementById("adhoc-start");
                  const eEl = document.getElementById("adhoc-end");
                  const k = btn.getAttribute("data-win-preset");
                  if (k === "30m") { sEl.value = fmtLocal(new Date(now.getTime() - 30*60000)); eEl.value = fmtLocal(now); }
                  else if (k === "1h") { sEl.value = fmtLocal(new Date(now.getTime() - 60*60000)); eEl.value = fmtLocal(now); }
                  else if (k === "2h") { sEl.value = fmtLocal(new Date(now.getTime() - 120*60000)); eEl.value = fmtLocal(now); }
                  else if (k === "am") {
                    const d = sEl.value ? sEl.value.slice(0,10) : fmtLocal(now).slice(0,10);
                    sEl.value = d + "T09:00"; eEl.value = d + "T12:30";
                  } else if (k === "pm") {
                    const d = sEl.value ? sEl.value.slice(0,10) : fmtLocal(now).slice(0,10);
                    sEl.value = d + "T14:00"; eEl.value = d + "T17:30";
                  }
                };
              });
              document.querySelectorAll("[data-pin-rep]").forEach(btn => {
                btn.onclick = async () => {
                  const rid = btn.getAttribute("data-pin-rep");
                  const nextPin = btn.getAttribute("data-pinned") !== "1";
                  const r = await KSConsole.apiJson("/api/reports/pin", { method: "POST", json: { report_id: rid, pinned: nextPin } });
                  if (r.ok) window.location.reload();
                };
              });
              document.querySelectorAll("[data-del-rep]").forEach(btn => {
                btn.onclick = () => {
                  const rid = btn.getAttribute("data-del-rep");
                  KSConsole.openConfirm({
                    title: "Delete Session Copy",
                    html: "Permanently delete session record <code>" + KSConsole.esc(rid) + "</code>?",
                    btnClass: "danger",
                    confirmLabel: "Delete",
                    onConfirm: async (showErr) => {
                      const r = await KSConsole.apiJson("/api/reports/delete", { method: "POST", json: { report_id: rid } });
                      if (!r.ok) { showErr(r.data.error || "Delete failed"); return; }
                      window.location.href = "/adhoc";
                    }
                  });
                };
              });
            })();
            </script>
            """

            org_name, local_priv = self._shell_context()
            body = f"""
            {_reports_subnav_html("adhoc")}
            {parties_datalist}
            {focus_html}
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
                <div>
                  <h2 style="margin:0">{"Amend Session &amp; Participant Copy" if amend_rep is not None else "Create Session &amp; Participant Copy"}</h2>
                  <div class="muted">Generates an official printable PDF summary plus the full verbatim transcript in the original spoken language.</div>
                </div>
                <div class="row" style="gap:6px">
                  <button type="button" class="btn sec sm" data-win-preset="30m">Last 30m</button>
                  <button type="button" class="btn sec sm" data-win-preset="1h">Last 1h</button>
                  <button type="button" class="btn sec sm" data-win-preset="2h">Last 2h</button>
                  <button type="button" class="btn sec sm" data-win-preset="am">Morning</button>
                  <button type="button" class="btn sec sm" data-win-preset="pm">Afternoon</button>
                </div>
              </div>
              <form method="post" action="/adhoc/generate">
                <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                <div class="row" style="margin-bottom:12px">
                  <div class="field">
                    <label>Room</label>
                    <select name="camera" required>{"".join(cam_opts)}</select>
                  </div>
                  <div class="field">
                    <label>Start Date &amp; Time</label>
                    <input type="datetime-local" id="adhoc-start" name="start_dt" value="{esc(start_default)}" required/>
                  </div>
                  <div class="field">
                    <label>End Date &amp; Time</label>
                    <input type="datetime-local" id="adhoc-end" name="end_dt" value="{esc(end_default)}" required/>
                  </div>
                </div>
                <div class="row" style="margin-bottom:14px">
                  <div class="field">
                    <label>Summary Detail</label>
                    <select name="bucket">
                      <option value="15"{" selected" if sel_bucket_q == "15" else ""}>15-Minute Detail</option>
                      <option value="60"{" selected" if sel_bucket_q == "60" else ""}>Hourly Overview</option>
                      <option value="0"{" selected" if sel_bucket_q == "0" else ""}>Unified Single Session</option>
                    </select>
                  </div>
                  <div class="field">
                    <label>Session / Matter Title (Optional)</label>
                    <input type="text" name="title" value="{esc(title_default)}" placeholder="e.g. Client Consultation #2026-108"/>
                  </div>
                  <div class="field" style="flex:2">
                    <label>Participants (Comma-Separated, Optional)</label>
                    <input type="text" name="parties" list="known-parties-list" value="{esc(parties_default)}" placeholder="e.g. Mr. Chan (Client), Ms. Lee (Mediator)"/>
                  </div>
                </div>
                <button type="submit" class="btn">{"Re-Compile Amended Copy" if amend_rep is not None else "Create Session Copy"}</button>
              </form>
            </div>
            <div class="card">
              <h3>Saved Session &amp; Participant Copies</h3>
              {("<table><thead><tr><th>Session &amp; Window</th><th>Room</th><th>Detail</th><th></th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>") if rows else '<p class="muted">No session copies created yet.</p>'}
            </div>
            {preset_js}
            """
            self._send_html(200, _portal_shell_html(
                title="Session & Participant Copies",
                active_nav="adhoc",
                body_html=body,
                csrf_token=csrf,
                role=role,
                org_name=org_name,
                local_privacy_ok=local_priv,
                flash_msg=msg,
                flash_err=err,
            ))

        def _render_live(self, csrf: str, role: str, qs: dict[str, str], msg: str, err: str) -> None:
            cams = iv_lib.discover_cameras(portal.store)
            sel_cam = (qs.get("camera") or (cams[0]["camera_id"] if cams else "ALL")).strip()
            today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
            date_str = (qs.get("date") or today).strip() or today
            s_ms, e_ms = iv_lib.day_bounds_ms(date_str)

            cam_opts = []
            for c in cams:
                sel = " selected" if c["camera_id"] == sel_cam else ""
                cam_opts.append(f'<option value="{esc(c["camera_id"])}"{sel}>{esc(c["room_name"])} ({c["transcript_count"]} speech)</option>')

            events, trans, aliases = ([], [], portal.store.list_party_aliases())
            if sel_cam and sel_cam != "ALL":
                events, trans, aliases = portal.store.query_window(sel_cam, s_ms, e_ms)

            tr_html = "".join(
                f'<tr><td class="num"><code>{esc(iv_lib.fmt_clock(int(t["start_ms"]), with_seconds=True))}</code></td>'
                f'<td><span class="tag speech">{esc(str(t.get("language") or "Speech"))}</span></td>'
                f'<td>{esc(str(t["text"]))}</td></tr>'
                for t in reversed(trans[-80:])
            )
            ev_html = "".join(
                f'<tr><td class="num"><code>{esc(iv_lib.fmt_clock(int(e["start_ms"]), with_seconds=True))}</code></td>'
                f'<td><span class="tag off">{esc(str(e["kind"]))}</span></td>'
                f'<td>{esc(str(e.get("summary_text") or ""))}</td></tr>'
                for e in reversed(events[-50:])
            )
            al_html = "".join(
                f'<tr><td>{esc(str(a["camera_id"]))}</td>'
                f'<td><strong>{esc(str(a["display_name"]))}</strong> {esc("(" + str(a["role_note"]) + ")" if a.get("role_note") else "")}</td>'
                f'<td>{esc(str(a.get("face_or_tag") or "Session Window"))}</td>'
                + (
                    f'<td><form method="post" action="/live/delete-alias" style="margin:0">'
                    f'<input type="hidden" name="csrf_token" value="{esc(csrf)}"/>'
                    f'<input type="hidden" name="alias_id" value="{int(a["id"])}"/>'
                    f'<button type="submit" class="btn sec sm">Remove</button></form></td>'
                    if role == "admin" else "<td></td>"
                )
                + "</tr>"
                for a in aliases[:30]
            )

            org_name, local_priv = self._shell_context()
            body = f"""
            {_reports_subnav_html("live")}
            <div class="card">
              <div class="row" style="justify-content:space-between;align-items:center">
                <div>
                  <h2 style="margin:0">Participants, Room Notes &amp; Activity ({esc(date_str)})</h2>
                  <div class="muted">Selected date: <strong>{len(trans)}</strong> speech segments · <strong>{len(events)}</strong> room events</div>
                </div>
                <form method="get" action="/live" class="row" style="margin:0">
                  <input type="date" name="date" value="{esc(date_str)}" onchange="this.form.submit()"/>
                  <select name="camera" onchange="this.form.submit()">{"".join(cam_opts)}</select>
                  <button type="submit" class="btn sec">View</button>
                </form>
              </div>
            </div>

            <div class="two-col" style="margin-bottom:16px">
              <div class="card" style="margin:0">
                <h3>Tag Attending Participant</h3>
                <form method="post" action="/live/tag-party">
                  <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                  <input type="hidden" name="camera" value="{esc(sel_cam)}"/>
                  <input type="hidden" name="date" value="{esc(date_str)}"/>
                  <div class="row" style="margin-bottom:10px">
                    <div class="field"><label>Participant Name</label><input type="text" name="display_name" placeholder="e.g. Mr. Wong" required/></div>
                    <div class="field"><label>Role / Organization</label><input type="text" name="role_note" placeholder="e.g. Client"/></div>
                  </div>
                  <div class="row" style="margin-bottom:10px">
                    <div class="field"><label>From (blank = all day)</label><input type="time" name="start_time"/></div>
                    <div class="field"><label>Until (blank = all day)</label><input type="time" name="end_time"/></div>
                    <div class="field"><label>Face Name Match (Optional)</label><input type="text" name="face_or_tag" placeholder="Optional"/></div>
                  </div>
                  <button type="submit" class="btn">Save Participant</button>
                </form>
                {('<table style="margin-top:12px"><thead><tr><th>Room</th><th>Participant</th><th>Scope</th><th></th></tr></thead><tbody>' + al_html + "</tbody></table>") if al_html else ""}
              </div>

              <div class="card" style="margin:0">
                <h3>Log Room Consent / Session Note</h3>
                <form method="post" action="/live/add-note">
                  <input type="hidden" name="csrf_token" value="{esc(csrf)}"/>
                  <input type="hidden" name="camera" value="{esc(sel_cam)}"/>
                  <input type="hidden" name="date" value="{esc(date_str)}"/>
                  <div class="field" style="margin-bottom:10px">
                    <label>Consent or Session Note</label>
                    <input type="text" name="note_text" placeholder="e.g. All parties confirmed recording consent" required/>
                  </div>
                  <button type="submit" class="btn sec">Save Note</button>
                </form>
              </div>
            </div>

            <div class="two-col">
              <div class="card" style="margin:0">
                <h3>Verbatim Speech ({esc(date_str)})</h3>
                {("<table><thead><tr><th>Time</th><th>Language</th><th>Verbatim Speech</th></tr></thead><tbody>" + tr_html + "</tbody></table>") if tr_html else '<p class="muted">No speech segments recorded on this date.</p>'}
              </div>
              <div class="card" style="margin:0">
                <h3>Observed Room Activity ({esc(date_str)})</h3>
                {("<table><thead><tr><th>Time</th><th>Type</th><th>Observation</th></tr></thead><tbody>" + ev_html + "</tbody></table>") if ev_html else '<p class="muted">No room events recorded on this date.</p>'}
              </div>
            </div>
            """
            self._send_html(200, _portal_shell_html(
                title="Participants & Notes",
                active_nav="live",
                body_html=body,
                csrf_token=csrf,
                role=role,
                org_name=org_name,
                local_privacy_ok=local_priv,
                flash_msg=msg,
                flash_err=err,
            ))

        # --------------------------------------------------------------
        # HTTP POST Routes
        # --------------------------------------------------------------

        def _handle_api_post(self, route: str, qs: dict[str, str]) -> None:
            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if route == "/api/backup/inspect-upload" and ctype == "application/octet-stream":
                raw = self._read_raw_bytes(wc_lib.MAX_IDENTITY_UPLOAD_BYTES)
                if self._require_api_auth(check_csrf=True, require_admin=True) is None:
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

            viewer_allowed = {"/api/timeline/tag-party", "/api/timeline/add-note"}
            auth = self._require_api_auth(
                check_csrf=True,
                require_admin=(route not in viewer_allowed),
                payload=data,
            )
            if auth is None:
                return

            try:
                if route == "/api/timeline/tag-party":
                    cam = str(data.get("camera") or "*").strip() or "*"
                    d_str = str(data.get("date") or dt.datetime.now().astimezone().strftime("%Y-%m-%d")).strip()
                    s_t = str(data.get("start_time") or "").strip()
                    e_t = str(data.get("end_time") or "").strip()
                    s_ms = iv_lib.parse_user_datetime(s_t, default_date=d_str) if s_t else 0
                    e_ms = iv_lib.parse_user_datetime(e_t, default_date=d_str) if e_t else 0
                    portal.store.add_party_alias(
                        camera_id=cam,
                        display_name=str(data.get("display_name") or ""),
                        role_note=str(data.get("role_note") or ""),
                        face_or_tag=str(data.get("face_or_tag") or ""),
                        start_ms=s_ms,
                        end_ms=e_ms,
                    )
                    self._send_json(200, {"ok": True})
                    return

                if route == "/api/timeline/add-note":
                    cam = str(data.get("camera") or "").strip()
                    txt = str(data.get("note_text") or "").strip()
                    if not (cam and txt):
                        self._send_json(400, {"ok": False, "error": "Camera and note_text are required."})
                        return
                    d_str = str(data.get("date") or "").strip()
                    clk = str(data.get("clock_time") or "").strip()
                    ts = iv_lib.parse_user_datetime(clk, default_date=d_str) if (d_str and clk) else iv_lib.now_ms()
                    portal.store.add_timeline_event(
                        camera_id=cam, start_ms=ts, end_ms=ts, kind="note", summary_text=f"Note: {txt}"
                    )
                    self._send_json(200, {"ok": True})
                    return

                if route == "/api/settings/room":
                    cid = str(data.get("camera_id") or "").strip()
                    if not cid:
                        self._send_json(400, {"ok": False, "error": "camera_id is required."})
                        return
                    en_arg = bool(data["enabled"]) if "enabled" in data else None
                    room = portal.store.upsert_room(
                        cid,
                        room_name=str(data.get("room_name") or "").strip() or None,
                        enabled=en_arg,
                        protect_camera_id=str(data.get("protect_camera_id") or "").strip() or None,
                    )
                    self._send_json(200, {"ok": True, "room": room})
                    return

                if route == "/api/settings/workspace":
                    updates: dict[str, str] = {}
                    if "org_name" in data:
                        updates["org_name"] = str(data.get("org_name") or "").strip()[:120]
                    if "default_summary_lang" in data:
                        sl = str(data.get("default_summary_lang") or "en").strip()
                        updates["default_summary_lang"] = sl if sl in iv_lib.SUMMARY_LANGUAGES else "en"
                    if "rollup_auto_enabled" in data:
                        updates["rollup_auto_enabled"] = "0" if str(data.get("rollup_auto_enabled")) in ("0", "false", "False") else "1"
                    if "daily_auto_enabled" in data:
                        updates["daily_auto_enabled"] = "0" if str(data.get("daily_auto_enabled")) in ("0", "false", "False") else "1"
                    if "daily_report_time" in data:
                        updates["daily_report_time"] = str(data.get("daily_report_time") or "23:55").strip() or "23:55"
                    if "retention_days" in data:
                        rd = max(0, min(3650, int(data.get("retention_days") or 0)))
                        updates["retention_days"] = str(rd)
                    if "default_consent_notice" in data:
                        cn = str(data.get("default_consent_notice") or "").strip()
                        if cn:
                            updates["default_consent_notice"] = cn
                    if updates:
                        portal.store.set_settings(updates)
                    rooms_in = data.get("rooms")
                    if isinstance(rooms_in, list):
                        for r_item in rooms_in[:200]:
                            if isinstance(r_item, dict):
                                r_cid = str(r_item.get("camera_id") or "").strip()
                                if r_cid:
                                    portal.store.upsert_room(
                                        r_cid,
                                        room_name=str(r_item.get("room_name") or "").strip() or None,
                                        enabled=bool(r_item.get("enabled", True)),
                                    )
                    if updates.get("retention_days") and int(updates["retention_days"]) > 0:
                        portal.store.prune_expired_records(int(updates["retention_days"]))
                    self._send_json(200, {"ok": True})
                    return

                if route == "/api/reports/pin":
                    rid = str(data.get("report_id") or "").strip()
                    pinned = bool(data.get("pinned", True))
                    if not rid or not portal.store.set_report_pinned(rid, pinned):
                        self._send_json(404, {"ok": False, "error": "Report not found."})
                        return
                    self._send_json(200, {"ok": True, "pinned": pinned})
                    return

                if route == "/api/settings/backfill":
                    imp = portal.store.backfill_from_activity_db()
                    self._send_json(200, {
                        "ok": True,
                        "imported": imp,
                        "message": f"Synced {imp['transcripts']} transcripts and {imp['events']} activity events.",
                    })
                    return

                if route == "/api/reports/delete":
                    rid = str(data.get("report_id") or "").strip()
                    if not rid or not portal.store.delete_report(rid):
                        self._send_json(404, {"ok": False, "error": "Report not found."})
                        return
                    self._send_json(200, {"ok": True})
                    return

                if route == "/api/security/viewer-pin":
                    act = str(data.get("action") or "").strip()
                    if act == "clear":
                        portal.store.clear_viewer_secret()
                        self._send_json(200, {"ok": True, "viewer_pin_enabled": False, "message": "Staff / Viewer Passcode disabled."})
                        return
                    if act == "set":
                        portal.store.set_viewer_secret(str(data.get("pin") or ""))
                        self._send_json(200, {"ok": True, "viewer_pin_enabled": True, "message": "Staff / Viewer Passcode enabled."})
                        return
                    self._send_json(400, {"ok": False, "error": "Unknown viewer PIN action."})
                    return

                if route == "/api/mediamtx/save":
                    rooms = iv_lib.discover_cameras(portal.store)
                    res = portal.console.save_mediamtx_state(data, fallback_rooms=rooms)
                    self._send_json(200 if res.get("ok") else 400, res)
                    return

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
                        self._send_json(400, {"ok": False, "error": "New passcode confirmation did not match."})
                        return
                    portal.store.set_portal_secret(p1)
                    self._send_json(200, {"ok": True, "message": "Administrator Passcode updated."})
                    return

                self._send_json(404, {"ok": False, "error": "Unknown API endpoint"})
            except (BrokenPipeError, ConnectionResetError):
                return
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
                    self._redirect("/setup-pin?" + urlencode({"err": "Passcode confirmation did not match."}))
                    return
                try:
                    portal.store.set_portal_secret(p1)
                except ValueError as exc:
                    self._redirect("/setup-pin?" + urlencode({"err": str(exc)}))
                    return
                tok, _ = portal.sessions.create_session(role="admin")
                cookie = f"{SESSION_COOKIE}={tok}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_TTL_SECONDS}"
                landing = portal.default_landing_route("admin")
                self._redirect(landing + "?" + urlencode({"msg": "Administrator passcode configured."}), extra_headers={"Set-Cookie": cookie})
                return

            if route == "/login":
                ip = self._client_ip()
                wait_s = portal.sessions.check_lockout(ip)
                if wait_s:
                    self._redirect("/login?" + urlencode({"err": f"Locked out for {wait_s}s after repeated failed attempts."}))
                    return
                matched_role = portal.store.verify_portal_role(form.get("pin", ""))
                if matched_role is not None:
                    portal.sessions.clear_failures(ip)
                    tok, _ = portal.sessions.create_session(role=matched_role)
                    cookie = f"{SESSION_COOKIE}={tok}; Path=/; HttpOnly; SameSite=Strict; Max-Age={SESSION_TTL_SECONDS}"
                    self._redirect(portal.default_landing_route(matched_role), extra_headers={"Set-Cookie": cookie})
                else:
                    lock_s = portal.sessions.record_failure(ip)
                    msg = f"Invalid passcode. Locked for {lock_s}s." if lock_s else "Invalid passcode or PIN."
                    self._redirect("/login?" + urlencode({"err": msg}))
                return

            admin_form_routes = {"/settings/room", "/settings/backfill", "/settings/global", "/settings/pin", "/live/delete-alias"}
            auth = self._require_auth(require_admin=(route in admin_form_routes))
            if auth is None:
                return
            csrf, _role = auth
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
                eff_lang = portal.store.get_setting("default_summary_lang", "en")
                try:
                    iv_lib.generate_daily_report(
                        portal.store,
                        date_str=date_str,
                        bucket_minutes=bucket,
                        camera_id=cam,
                        summary_lang=eff_lang,
                        llm_fn=portal.llm_fn,
                    )
                    self._redirect("/daily?" + urlencode({
                        "date": date_str, "camera": cam, "bucket": str(bucket),
                        "msg": f"Compiled official {bucket}-minute snapshot for {date_str}.",
                    }))
                except Exception as exc:
                    self._redirect("/daily?" + urlencode({"date": date_str, "err": str(exc)}))
                return

            if route == "/adhoc/generate":
                cam = form.get("camera", "").strip()
                eff_lang = portal.store.get_setting("default_summary_lang", "en")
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
                        summary_lang=eff_lang,
                        title=form.get("title", ""),
                        explicit_parties=parties,
                        llm_fn=portal.llm_fn,
                    )
                    self._redirect("/adhoc?" + urlencode({
                        "report_id": rep["report_id"],
                        "msg": "Session report & verbatim participant copy ready.",
                    }))
                except Exception as exc:
                    self._redirect("/adhoc?" + urlencode({"err": str(exc)}))
                return

            if route == "/live/rollup":
                cam = form.get("camera", "ALL").strip()
                eff_lang = portal.store.get_setting("default_summary_lang", "en")
                stats = iv_lib.run_periodic_rollups(portal.store, lookback_hours=24, summary_lang=eff_lang, llm_fn=portal.llm_fn)
                self._redirect("/live?" + urlencode({
                    "camera": cam,
                    "msg": f"Refreshed summaries across {stats['cameras']} room(s).",
                }))
                return

            if route == "/live/tag-party":
                cam = form.get("camera", "*").strip() or "*"
                d_str = form.get("date", "").strip() or dt.datetime.now().astimezone().strftime("%Y-%m-%d")
                try:
                    s_ms = iv_lib.parse_user_datetime(form["start_time"], default_date=d_str) if form.get("start_time") else 0
                    e_ms = iv_lib.parse_user_datetime(form["end_time"], default_date=d_str) if form.get("end_time") else 0
                    portal.store.add_party_alias(
                        camera_id=cam,
                        display_name=form.get("display_name", ""),
                        role_note=form.get("role_note", ""),
                        face_or_tag=form.get("face_or_tag", ""),
                        start_ms=s_ms,
                        end_ms=e_ms,
                    )
                    self._redirect("/live?" + urlencode({"camera": cam, "date": d_str, "msg": "Participant tag saved."}))
                except Exception as exc:
                    self._redirect("/live?" + urlencode({"camera": cam, "date": d_str, "err": str(exc)}))
                return

            if route == "/live/delete-alias":
                with contextlib.suppress(ValueError):
                    portal.store.delete_party_alias(int(form.get("alias_id") or 0))
                self._redirect("/live?" + urlencode({"msg": "Participant tag removed."}))
                return

            if route == "/live/add-note":
                cam = form.get("camera", "").strip()
                txt = form.get("note_text", "").strip()
                d_str = form.get("date", "").strip() or dt.datetime.now().astimezone().strftime("%Y-%m-%d")
                if cam and txt:
                    today = dt.datetime.now().astimezone().strftime("%Y-%m-%d")
                    ts = iv_lib.now_ms() if d_str == today else iv_lib.parse_user_datetime("09:00", default_date=d_str)
                    portal.store.add_timeline_event(
                        camera_id=cam, start_ms=ts, end_ms=ts, kind="note", summary_text=f"Note: {txt}"
                    )
                self._redirect("/live?" + urlencode({"camera": cam, "date": d_str, "msg": "Room note recorded."}))
                return

            if route == "/settings/room":
                cid = form.get("camera_id", "").strip()
                if cid:
                    portal.store.upsert_room(
                        cid,
                        room_name=form.get("room_name", "").strip() or None,
                        enabled=(form.get("enabled") == "1"),
                        protect_camera_id=form.get("protect_camera_id", "").strip() or None,
                    )
                self._redirect("/settings?" + urlencode({"msg": f"Saved room settings for {cid}."}))
                return

            if route == "/settings/backfill":
                imported = portal.store.backfill_from_activity_db()
                self._redirect("/settings?" + urlencode({
                    "msg": f"Synced {imported['transcripts']} transcripts and {imported['events']} events.",
                }))
                return

            if route == "/settings/global":
                sl = form.get("default_summary_lang", "en").strip()
                portal.store.set_settings({
                    "rollup_auto_enabled": "1" if form.get("rollup_auto_enabled") == "1" else "0",
                    "daily_auto_enabled": "1" if form.get("daily_auto_enabled") == "1" else "0",
                    "daily_report_time": form.get("daily_report_time", "23:55").strip() or "23:55",
                    "default_summary_lang": sl if sl in iv_lib.SUMMARY_LANGUAGES else "en",
                    "default_consent_notice": form.get("default_consent_notice", "").strip() or iv_lib.DEFAULT_CONSENT_NOTICE,
                })
                self._redirect("/settings?" + urlencode({"msg": "Saved workspace schedule & consent policy."}))
                return

            if route == "/settings/pin":
                p1 = form.get("new_pin", "").strip()
                p2 = form.get("confirm_pin", "").strip()
                if p1 != p2:
                    self._redirect("/settings?" + urlencode({"tab": "system", "err": "Passcode confirmation did not match."}))
                    return
                try:
                    portal.store.set_portal_secret(p1)
                    self._redirect("/settings?" + urlencode({"tab": "system", "msg": "Administrator Passcode updated."}))
                except ValueError as exc:
                    self._redirect("/settings?" + urlencode({"tab": "system", "err": str(exc)}))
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
    parser = argparse.ArgumentParser(description="Keystone Local AI Appliance Web Console & Transcript Portal")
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
        "Keystone Local AI Web Console & Portal listening on http://%s:%d (DB: %s)",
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
