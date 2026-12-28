#!/usr/bin/env python3
"""Headless CLI for Per-Camera Transcript & Action Summaries (15m -> 1h Rollup), Daily & Ad-Hoc Reports."""

from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

for _cand in (
    Path(__file__).resolve().parent,
    Path(__file__).resolve().parent.parent / "lib",
    Path("/usr/local/lib/keystone-appliance"),
):
    if (_cand / "interview_report_lib.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import interview_report_lib as iv_lib  # noqa: E402


def _sync_ufw_port(store: iv_lib.InterviewStore, port: int) -> str:
    ufw = shutil.which("ufw", path="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    if not ufw or os.geteuid() != 0:
        return "ufw skipped (not root or ufw not installed)"
    st = subprocess.run([ufw, "status"], capture_output=True, text=True, timeout=15, check=False)
    if st.returncode != 0 or "Status: active" not in (st.stdout or ""):
        return "ufw inactive"
    enabled = store.get_setting("portal_lan_enabled", "1") == "1"
    cmd = [ufw, "allow", f"{port}/tcp"] if enabled else [ufw, "delete", "allow", f"{port}/tcp"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    return f"ufw {'allowed' if enabled else 'closed'} {port}/tcp (rc={res.returncode})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Keystone Per-Camera Transcript & 15m->1h Report CLI")
    parser.add_argument("--keystone-dir", default="", help="Keystone directory (default: $KEYSTONE_DIR or /opt/keystone)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rooms = sub.add_parser("rooms", help="List cameras with copied transcript & action counts")
    p_rooms.add_argument("--json", action="store_true")

    p_en = sub.add_parser("label-room", aliases=["enable-room"], help="Name a camera/room and include it in daily reports")
    p_en.add_argument("camera_id", help="Camera MAC or Protect ID")
    p_en.add_argument("--name", default="", help="Friendly room name (e.g. 'Interview Room 1')")
    p_en.add_argument("--lang", default="bilingual", choices=iv_lib.SUMMARY_LANGUAGES)
    p_en.add_argument("--protect-id", default="", help="Optional Protect 24-hex camera ID to merge with MAC")

    p_dis = sub.add_parser("exclude-room", aliases=["disable-room"], help="Exclude a camera from ALL-rooms daily reports")
    p_dis.add_argument("camera_id")

    p_bf = sub.add_parser("backfill", help="Import historical transcripts & captions from Keystone state/activity.sqlite3")
    p_bf.add_argument("--limit", type=int, default=5000)

    p_ru = sub.add_parser("rollup", help="Run 15-minute summaries and synthesize 1-hour summaries from 15-minute summaries")
    p_ru.add_argument("--hours", type=int, default=24, help="Lookback hours (default: 24)")
    p_ru.add_argument("--lang", default="", choices=("", *iv_lib.SUMMARY_LANGUAGES))

    p_tag = sub.add_parser("tag-party", help="Tag a visiting party name for a camera/time window or Face ID")
    p_tag.add_argument("--camera", default="*", help="Camera ID or '*' for all rooms")
    p_tag.add_argument("--name", required=True, help="Party display name (e.g. 'Mr. Chan')")
    p_tag.add_argument("--role", default="", help="Optional role or company")
    p_tag.add_argument("--face", default="", help="Optional Face Recognition label to alias")
    p_tag.add_argument("--start", default="", help="Optional start time 'YYYY-MM-DD HH:MM'")
    p_tag.add_argument("--end", default="", help="Optional end time 'YYYY-MM-DD HH:MM'")

    p_daily = sub.add_parser("daily", help="Generate daily management report (15-min, 1-hour from 15m, or both)")
    p_daily.add_argument("--date", default="", help="YYYY-MM-DD (default: today)")
    p_daily.add_argument("--bucket", default="both", choices=("15", "60", "both"))
    p_daily.add_argument("--camera", default="ALL", help="ALL or specific camera ID")
    p_daily.add_argument("--lang", default="", choices=("", *iv_lib.SUMMARY_LANGUAGES))
    p_daily.add_argument("--json", action="store_true")

    p_adhoc = sub.add_parser("adhoc", help="Generate ad-hoc time-range report & printable Participant Transcript Copy")
    p_adhoc.add_argument("--camera", required=True, help="Camera ID")
    p_adhoc.add_argument("--start", required=True, help="Start timestamp 'YYYY-MM-DD HH:MM[:SS]'")
    p_adhoc.add_argument("--end", required=True, help="End timestamp 'YYYY-MM-DD HH:MM[:SS]'")
    p_adhoc.add_argument("--bucket", type=int, default=15, choices=(15, 60, 0), help="15, 60 (from 15m), or 0 (session)")
    p_adhoc.add_argument("--lang", default="", choices=("", *iv_lib.SUMMARY_LANGUAGES))
    p_adhoc.add_argument("--title", default="", help="Optional meeting/case title")
    p_adhoc.add_argument("--parties", default="", help="Comma-separated party names")
    p_adhoc.add_argument("--export-dir", default="", help="Optional directory to copy Participant Transcript artifacts into")
    p_adhoc.add_argument("--json", action="store_true")

    p_pin = sub.add_parser("set-pin", help="Set or update the :8090 Report Web Portal PIN/password")
    p_pin.add_argument("pin", nargs="?", default="", help="4-64 char PIN/password (prompted securely if omitted)")

    p_fw = sub.add_parser("sync-firewall", help="Sync UFW rule for :8090 when UFW is active")
    p_fw.add_argument("--port", type=int, default=8090)

    args = parser.parse_args(argv)
    paths = iv_lib.resolve_interview_paths(keystone_dir=args.keystone_dir or None)
    store = iv_lib.InterviewStore(paths)

    if args.cmd == "rooms":
        cams = iv_lib.discover_cameras(store)
        if args.json:
            print(json.dumps(cams, indent=2, ensure_ascii=False))
        else:
            print(f"{'CAMERA_ID':<26} {'DAILY':<7} {'STT':<6} {'ACT':<7} {'LANG':<10} ROOM_NAME")
            print("-" * 82)
            for c in cams:
                print(
                    f"{c['camera_id']:<26} "
                    f"{('ON' if c['enabled'] else 'off'):<7} "
                    f"{c['transcript_count']:<6} "
                    f"{c['event_count']:<7} "
                    f"{c['summary_lang']:<10} "
                    f"{c['room_name']}"
                )
        return 0

    if args.cmd in ("label-room", "enable-room"):
        room = store.upsert_room(
            args.camera_id,
            room_name=args.name or None,
            enabled=True,
            summary_lang=args.lang,
            protect_camera_id=args.protect_id or None,
        )
        print(f"Configured Room: {room['camera_id']} ({room['room_name']}) [daily=ON, lang={room['summary_lang']}]")
        return 0

    if args.cmd in ("exclude-room", "disable-room"):
        room = store.upsert_room(args.camera_id, enabled=False)
        print(f"Excluded from ALL-rooms daily report: {room['camera_id']} ({room['room_name']})")
        return 0

    if args.cmd == "backfill":
        imported = store.backfill_from_activity_db(limit=args.limit)
        print(json.dumps(imported, indent=2))
        return 0

    if args.cmd == "rollup":
        stats = iv_lib.run_periodic_rollups(store, lookback_hours=args.hours, summary_lang=args.lang or None)
        print(json.dumps(stats, indent=2))
        return 0

    if args.cmd == "tag-party":
        s_ms = iv_lib.parse_user_datetime(args.start) if args.start else 0
        e_ms = iv_lib.parse_user_datetime(args.end) if args.end else 0
        aid = store.add_party_alias(
            camera_id=args.camera,
            display_name=args.name,
            role_note=args.role,
            face_or_tag=args.face,
            start_ms=s_ms,
            end_ms=e_ms,
        )
        print(f"Saved party tag #{aid}: {args.name} (camera={args.camera})")
        return 0

    if args.cmd == "daily":
        buckets = (15, 60) if args.bucket == "both" else (int(args.bucket),)
        results = []
        for b in buckets:
            rep = iv_lib.generate_daily_report(
                store,
                date_str=args.date or None,
                bucket_minutes=b,
                camera_id=args.camera,
                summary_lang=args.lang or None,
            )
            results.append(rep)
        if args.json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            for r in results:
                hp = paths.interview_dir / r["html_rel_path"]
                print(f"[{r['report_id']}] {r['title']}")
                print(f"  HTML/PDF : {hp}")
                print(f"  Markdown : {paths.interview_dir / r['md_rel_path']}")
                print(f"  Summary  : {r['executive_summary'][:240]}")
        return 0

    if args.cmd == "adhoc":
        s_ms = iv_lib.parse_user_datetime(args.start)
        e_ms = iv_lib.parse_user_datetime(args.end)
        parties = [p.strip() for p in args.parties.split(",") if p.strip()]
        rep = iv_lib.generate_adhoc_report(
            store,
            camera_id=args.camera,
            start_ms=s_ms,
            end_ms=e_ms,
            bucket_minutes=args.bucket,
            summary_lang=args.lang or None,
            title=args.title,
            explicit_parties=parties,
        )
        if args.export_dir:
            exp = Path(args.export_dir).resolve()
            exp.mkdir(parents=True, exist_ok=True)
            for key in ("html_rel_path", "md_rel_path", "txt_rel_path", "srt_rel_path", "zip_rel_path"):
                rel = rep.get(key)
                if rel:
                    src = paths.interview_dir / str(rel)
                    if src.is_file():
                        shutil.copy2(src, exp / src.name)
        if args.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            print(f"[{rep['report_id']}] {rep['title']}")
            print(f"  HTML/Print-PDF : {paths.interview_dir / rep['html_rel_path']}")
            print(f"  Verbatim TXT   : {paths.interview_dir / rep['txt_rel_path']}")
            print(f"  Subtitles SRT  : {paths.interview_dir / rep['srt_rel_path']}")
            print(f"  Transcript ZIP : {paths.interview_dir / rep['zip_rel_path']}")
        return 0

    if args.cmd == "set-pin":
        pin = args.pin.strip()
        if not pin:
            p1 = getpass.getpass("New Report Portal PIN/Password (4-64 chars): ").strip()
            p2 = getpass.getpass("Confirm PIN/Password: ").strip()
            if p1 != p2:
                print("Error: PIN confirmation did not match.", file=sys.stderr)
                return 1
            pin = p1
        store.set_portal_secret(pin)
        print("Portal PIN/password updated.")
        return 0

    if args.cmd == "sync-firewall":
        print(_sync_ufw_port(store, args.port))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
