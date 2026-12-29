#!/usr/bin/env python3
"""MediaMTX Video Stream Hub & Configurable Re-Publisher Library for Keystone AI Appliance.

Routes each paired UniFi Protect (:7447 RTSP / :7441 RTSPS) or ONVIF camera stream through a
local `bluenviron/mediamtx` instance so the upstream camera/NVR is pulled once and fanned out
with zero re-encoding to:
  1. Keystone's NVIDIA GPU AI pipeline (`127.0.0.1:<rtsp_port>/<path>` -> FlvStreamRelay -> NVDEC), and
  2. Configurable re-published video feeds:
     - Local multi-protocol endpoints (RTSP, WebRTC/WHEP, Low-Latency HLS, RTMP, SRT)
     - Optional outbound forward/push destinations (`rtsp://`, `rtsps://`, `rtmp://`, `rtmps://`,
       `srt://`, `whip://`, `whips://`, `moqt://`) using MediaMTX native track forwarding.

Zero third-party dependencies (pure Python 3.11+ stdlib).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
import urllib.request

KEYSTONE_UID = 10001
KEYSTONE_GID = 10001

PUBLIC_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}$")
RESERVED_MTX_PATHS = frozenset({"all", "all_others"})
ALLOWED_FORWARD_SCHEMES = frozenset({
    "rtsp",
    "rtsps",
    "rtsp+http",
    "rtsps+http",
    "rtsp+ws",
    "rtsps+ws",
    "rtmp",
    "rtmps",
    "srt",
    "moqt",
    "whip",
    "whips",
})
# Ports reserved by Keystone core services on network_mode: host
RESERVED_APPLIANCE_PORTS = frozenset({22, 80, 443, 5432, 7441, 7442, 7443, 7444, 7447, 7550, 8000, 8080, 8088, 8090, 11434})

_CRED_RE = re.compile(r"((?:[a-z0-9+.-]+)://[^:\s/@]+:)[^@\s/]+(@)", re.IGNORECASE)
_TOKEN_QS_RE = re.compile(r"([?&](?:token|key|pass|password|secret|streamid)=)[^&\s'\"]+", re.IGNORECASE)


DEFAULT_MEDIAMTX_CONFIG: dict[str, Any] = {
    "enabled": True,
    "ingest_via_mediamtx": True,
    "lan_read_enabled": True,
    "webrtc_preview_enabled": True,
    "auth_user": "",
    "auth_password": "",
    "api_port": 9997,
    "rtsp_port": 8554,
    "webrtc_port": 8889,
    "webrtc_udp_port": 8189,
    "hls_port": 8892,
    "rtmp_port": 1935,
    "srt_port": 8890,
    "webrtc_enabled": True,
    "hls_enabled": True,
    "rtmp_enabled": True,
    "srt_enabled": True,
    "default_republish_enabled": True,
    "global_push_template": "",
    "global_push_dest_fingerprint": "",
    "cameras": {},
}


def normalize_camera_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", (raw or "").strip()).upper()
    return cleaned or "UNKNOWN"


def slugify_stream_name(raw: str, fallback_cid: str = "") -> str:
    """Convert a friendly room/camera name into a safe MediaMTX URL path slug (`^[a-z0-9][a-z0-9_-]{0,62}$`)."""
    txt = (raw or "").strip().lower()
    txt = re.sub(r"^\[p\d+\]\s*", "", txt)
    if txt in RESERVED_MTX_PATHS:
        txt = ""
    txt = re.sub(r"[^a-z0-9]+", "-", txt).strip("-_")
    if not txt or txt in RESERVED_MTX_PATHS or not txt[0].isalnum():
        cid_low = re.sub(r"[^a-z0-9]", "", (fallback_cid or "").lower()) or "stream"
        txt = f"cam-{cid_low}"
    txt = txt[:58].rstrip("-_")
    if txt in RESERVED_MTX_PATHS or not PUBLIC_SLUG_RE.fullmatch(txt):
        cid_low = re.sub(r"[^a-z0-9]", "", (fallback_cid or "").lower())[:16] or "1"
        txt = f"cam-{cid_low}"
    return txt


def validate_custom_slug(slug: str) -> str:
    clean = (slug or "").strip().lower()
    if not clean:
        return ""
    if clean in RESERVED_MTX_PATHS or clean.startswith("_ks_") or not PUBLIC_SLUG_RE.fullmatch(clean):
        raise ValueError(
            f"Invalid stream path '{slug}': use 1-63 lowercase letters, digits, '-' or '_', starting with a letter or digit."
        )
    return clean


def redact_url_secrets(url: str) -> str:
    if not url:
        return ""
    masked = _CRED_RE.sub(r"\1***\2", url)
    masked = _TOKEN_QS_RE.sub(r"\1***", masked)
    return masked


def _strip_url_userinfo(url: str) -> tuple[str, str, int | None, str, str, bool]:
    sp = urlsplit((url or "").strip())
    return (
        (sp.scheme or "").lower(),
        (sp.hostname or "").lower(),
        sp.port,
        sp.path,
        sp.query,
        bool(sp.username or sp.password),
    )


def _url_matches_mediamtx(existing_url: str, desired_url: str) -> bool:
    ex = (existing_url or "").strip()
    ds = (desired_url or "").strip()
    if ex == ds:
        return True
    ex_low = ex.lower()
    if "<redacted>" in ex_low or "%3credacted%3e" in ex_low:
        try:
            return _strip_url_userinfo(ex) == _strip_url_userinfo(ds)
        except ValueError:
            return False
    return False


def validate_forward_url(
    raw_url: str,
    *,
    allow_template: bool = False,
    local_ports: set[int] | None = None,
    local_hosts: set[str] | None = None,
) -> str:
    """Validate an outbound MediaMTX `forward[].dest` endpoint URL or global template."""
    val = (raw_url or "").strip()
    if not val:
        return ""
    if val.lower() in {"off", "none", "disabled"} and not allow_template:
        return "off"
    if any(ch in val for ch in ("\r", "\n", "\t", " ", '"', "'", "`", ";", "|", "&", "$")):
        raise ValueError("Re-publish endpoint URL must not contain spaces, quotes, or shell characters.")

    probe_val = val
    if allow_template:
        probe_val = (
            probe_val.replace("{stream}", "sample-cam")
            .replace("{slug}", "sample-cam")
            .replace("{camera_id}", "cam01")
        )
    if "{" in probe_val or "}" in probe_val:
        raise ValueError(
            "Unknown placeholder in endpoint template (supported placeholders: {stream}, {slug}, {camera_id})."
        )

    parsed = urlsplit(probe_val)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_FORWARD_SCHEMES:
        allowed_s = ", ".join(sorted(ALLOWED_FORWARD_SCHEMES))
        raise ValueError(f"Unsupported re-publish URL scheme '{parsed.scheme or ''}'. Supported: {allowed_s}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Re-publish endpoint URL must include a target hostname or IP address.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in re-publish endpoint URL: {exc}") from None

    blocked_hosts = {"127.0.0.1", "::1", "localhost", "0.0.0.0"} | {
        h.strip().lower() for h in (local_hosts or set()) if h and h.strip()
    }
    if host in blocked_hosts and local_ports:
        eff_port = port or {"rtsp": 554, "rtsps": 322, "rtmp": 1935, "rtmps": 1936, "whip": 80, "whips": 443}.get(scheme, 0)
        if eff_port in local_ports:
            raise ValueError(
                f"Re-publish push URL points back to this appliance's own MediaMTX port (:{eff_port}), which would create a loop."
            )
    return val


def validate_fingerprint(raw: str) -> str:
    clean = re.sub(r"[:\s-]", "", (raw or "").strip()).lower()
    if not clean:
        return ""
    if not re.fullmatch(r"[0-9a-f]{64}", clean):
        raise ValueError("TLS certificate fingerprint must be a 64-character SHA-256 hex string.")
    return clean


def mediamtx_state_dir(keystone_or_state_dir: Path) -> Path:
    """Resolve `.../state/mediamtx` from either host `keystone_dir` or container `/state` (`/state/aiport-N`)."""
    p = Path(keystone_or_state_dir)
    if p.name == "mediamtx":
        return p
    if p.name.startswith("aiport-") and p.parent.name == "state":
        return p.parent / "mediamtx"
    if p.name == "state":
        return p / "mediamtx"
    env_state = os.environ.get("KEYSTONE_STATE_DIR", "").strip()
    if env_state and p == Path(env_state):
        return p / "mediamtx"
    if (p / "mediamtx").is_dir() and not (p / "state").exists():
        return p / "mediamtx"
    return p / "state" / "mediamtx"


def mediamtx_config_json_path(keystone_dir: Path) -> Path:
    return mediamtx_state_dir(keystone_dir) / "republish.json"


def mediamtx_yaml_path(keystone_dir: Path) -> Path:
    return mediamtx_state_dir(keystone_dir) / "mediamtx.yml"


def _ensure_perms(path: Path, *, mode: int, keystone_readable: bool = True) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, mode)
    if os.geteuid() == 0:
        with contextlib.suppress(OSError):
            os.chown(path, KEYSTONE_UID if keystone_readable else 0, KEYSTONE_GID if keystone_readable else 0)


def _atomic_write(path: Path, content: str, *, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.geteuid() == 0:
        with contextlib.suppress(OSError):
            os.chown(path.parent, KEYSTONE_UID, KEYSTONE_GID)
            os.chmod(path.parent, 0o755)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp_p = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp_p.unlink(missing_ok=True)
            raise
    _ensure_perms(tmp_p, mode=mode, keystone_readable=True)
    tmp_p.replace(path)


def normalize_mediamtx_config(
    raw: MappingLike,
    *,
    existing: dict[str, Any] | None = None,
    local_hosts: set[str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize MediaMTX global & per-camera settings."""
    base = copy.deepcopy(DEFAULT_MEDIAMTX_CONFIG)
    if isinstance(existing, dict):
        for k in DEFAULT_MEDIAMTX_CONFIG:
            if k in existing and k != "cameras":
                base[k] = copy.deepcopy(existing[k])
        if isinstance(existing.get("cameras"), dict):
            base["cameras"] = copy.deepcopy(existing["cameras"])

    src = dict(raw) if isinstance(raw, dict) else {}

    def _bool(key: str) -> bool:
        if key not in src:
            return bool(base[key])
        v = src[key]
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in {"1", "true", "yes", "on"}

    def _port(key: str) -> int:
        val = int(src.get(key, base[key]))
        if not (1024 <= val <= 65535):
            raise ValueError(f"{key} ({val}) must be between 1024 and 65535.")
        if val in RESERVED_APPLIANCE_PORTS:
            raise ValueError(f"Port {val} ({key}) is reserved by another Keystone service.")
        return val

    for bkey in (
        "enabled",
        "ingest_via_mediamtx",
        "lan_read_enabled",
        "webrtc_preview_enabled",
        "webrtc_enabled",
        "hls_enabled",
        "rtmp_enabled",
        "srt_enabled",
        "default_republish_enabled",
    ):
        base[bkey] = _bool(bkey)

    for pkey in ("api_port", "rtsp_port", "webrtc_port", "webrtc_udp_port", "hls_port", "rtmp_port", "srt_port"):
        base[pkey] = _port(pkey)

    # Check TCP port uniqueness among enabled MediaMTX listeners
    tcp_ports: list[tuple[str, int]] = [
        ("api_port", base["api_port"]),
        ("rtsp_port", base["rtsp_port"]),
    ]
    if base["webrtc_enabled"]:
        tcp_ports.append(("webrtc_port", base["webrtc_port"]))
    if base["hls_enabled"]:
        tcp_ports.append(("hls_port", base["hls_port"]))
    if base["rtmp_enabled"]:
        tcp_ports.append(("rtmp_port", base["rtmp_port"]))
    seen_tcp: dict[int, str] = {}
    for label, pnum in tcp_ports:
        if pnum in seen_tcp:
            raise ValueError(f"MediaMTX TCP port conflict: {label} and {seen_tcp[pnum]} cannot both use :{pnum}.")
        seen_tcp[pnum] = label

    if base["webrtc_enabled"] and base["srt_enabled"] and base["webrtc_udp_port"] == base["srt_port"]:
        raise ValueError(f"MediaMTX UDP port conflict: WebRTC ICE and SRT cannot both use :{base['srt_port']}/udp.")

    if "auth_user" in src:
        au = str(src.get("auth_user") or "").strip()
        if au and (au.lower() == "any" or not re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", au)):
            raise ValueError("Reader username must be 1-48 characters (letters, digits, '_', '.', '-') and not 'any'.")
        base["auth_user"] = au

    if src.get("clear_auth_password"):
        base["auth_password"] = ""
    elif "auth_password" in src and str(src.get("auth_password") or "") != "":
        apw = str(src["auth_password"])
        if any(ch in apw for ch in ("\r", "\n")) or len(apw) > 128:
            raise ValueError("Reader password must be 1-128 single-line characters.")
        base["auth_password"] = apw

    if base["auth_user"] and not base["auth_password"]:
        raise ValueError("Enter a reader password when setting a reader username (or clear the username for open LAN playback).")
    if not base["auth_user"]:
        base["auth_password"] = ""

    own_ports = {base["rtsp_port"], base["webrtc_port"], base["hls_port"], base["rtmp_port"], base["srt_port"]}

    if "global_push_template" in src:
        in_gt = str(src.get("global_push_template") or "").strip()
        prev_gt = str(base.get("global_push_template") or "")
        if prev_gt and in_gt and in_gt == redact_url_secrets(prev_gt):
            base["global_push_template"] = prev_gt
        else:
            base["global_push_template"] = validate_forward_url(
                in_gt,
                allow_template=True,
                local_ports=own_ports,
                local_hosts=local_hosts,
            )
    if "global_push_dest_fingerprint" in src:
        base["global_push_dest_fingerprint"] = validate_fingerprint(str(src.get("global_push_dest_fingerprint") or ""))

    # Normalize per-camera overrides
    cams_out: dict[str, dict[str, Any]] = {}
    existing_cams = base.get("cameras") if isinstance(base.get("cameras"), dict) else {}
    for cid_raw, cobj in existing_cams.items():
        cid = normalize_camera_id(str(cid_raw))
        if cid != "UNKNOWN" and isinstance(cobj, dict):
            cams_out[cid] = {
                "republish_enabled": bool(cobj.get("republish_enabled", base["default_republish_enabled"])),
                "slug": validate_custom_slug(str(cobj.get("slug") or "")),
                "push_url": str(cobj.get("push_url") or "").strip(),
                "push_dest_fingerprint": validate_fingerprint(str(cobj.get("push_dest_fingerprint") or "")),
            }

    in_cams = src.get("cameras")
    if isinstance(in_cams, dict):
        items_iter = [(k, v) for k, v in in_cams.items() if isinstance(v, dict)]
    elif isinstance(in_cams, list):
        items_iter = [
            (str(v.get("camera_id") or ""), v)
            for v in in_cams
            if isinstance(v, dict) and str(v.get("camera_id") or "").strip()
        ]
    else:
        items_iter = []

    for cid_raw, cobj in items_iter:
        cid = normalize_camera_id(str(cid_raw))
        if cid == "UNKNOWN":
            continue
        prev_c = cams_out.get(cid, {})
        rep_en = (
            (cobj["republish_enabled"] if isinstance(cobj["republish_enabled"], bool)
             else str(cobj["republish_enabled"]).strip().lower() in {"1", "true", "yes", "on"})
            if "republish_enabled" in cobj
            else bool(prev_c.get("republish_enabled", base["default_republish_enabled"]))
        )
        slug_val = (
            validate_custom_slug(str(cobj.get("slug") or ""))
            if "slug" in cobj
            else str(prev_c.get("slug") or "")
        )
        prev_push = str(prev_c.get("push_url") or "")
        if "push_url" in cobj:
            in_push = str(cobj.get("push_url") or "").strip()
            if prev_push and in_push and in_push == redact_url_secrets(prev_push):
                push_val = prev_push
            else:
                push_val = validate_forward_url(
                    in_push,
                    allow_template=True,
                    local_ports=own_ports,
                    local_hosts=local_hosts,
                )
        else:
            push_val = prev_push
        fp_val = (
            validate_fingerprint(str(cobj.get("push_dest_fingerprint") or ""))
            if "push_dest_fingerprint" in cobj
            else str(prev_c.get("push_dest_fingerprint") or "")
        )
        cams_out[cid] = {
            "republish_enabled": rep_en,
            "slug": slug_val,
            "push_url": push_val,
            "push_dest_fingerprint": fp_val,
        }

    # Verify custom non-empty slugs do not collide across two different cameras
    seen_slugs: dict[str, str] = {}
    for cid, cobj in cams_out.items():
        sl = cobj.get("slug") or ""
        if sl:
            if sl in seen_slugs:
                raise ValueError(
                    f"Duplicate stream path slug '{sl}' assigned to both {seen_slugs[sl]} and {cid}."
                )
            seen_slugs[sl] = cid

    base["cameras"] = cams_out
    return base


MappingLike = dict[str, Any]


def load_mediamtx_config(keystone_dir: Path) -> dict[str, Any]:
    p = mediamtx_config_json_path(keystone_dir)
    if not p.is_file():
        return copy.deepcopy(DEFAULT_MEDIAMTX_CONFIG)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return copy.deepcopy(DEFAULT_MEDIAMTX_CONFIG)
        return normalize_mediamtx_config(raw)
    except Exception:
        return copy.deepcopy(DEFAULT_MEDIAMTX_CONFIG)


def render_mediamtx_yml(cfg: dict[str, Any]) -> str:
    """Render deterministic MediaMTX v1.23+ configuration YAML."""
    c = normalize_mediamtx_config(cfg)
    q = json.dumps  # JSON strings are valid double-quoted YAML 1.2 scalars

    api_addr = f"127.0.0.1:{int(c['api_port'])}"
    rtsp_addr = f":{int(c['rtsp_port'])}"
    rtmp_addr = f":{int(c['rtmp_port'])}"
    hls_addr = f":{int(c['hls_port'])}"
    webrtc_addr = f":{int(c['webrtc_port'])}"
    webrtc_udp_addr = f":{int(c['webrtc_udp_port'])}"
    srt_addr = f":{int(c['srt_port'])}"

    lines = [
        "# Managed by Keystone Local AI Appliance — MediaMTX Video Stream Hub",
        "logLevel: info",
        "logDestinations: [stdout]",
        "readTimeout: 15s",
        "writeTimeout: 15s",
        "writeQueueSize: 1024",
        "",
        "ui: false",
        "metrics: false",
        "pprof: false",
        "playback: false",
        "moq: false",
        "",
        "api: true",
        f"apiAddress: {q(api_addr)}",
        "",
        "authMethod: internal",
        "authInternalUsers:",
        "  # 1. Loopback (Keystone GPU NVDEC & Local Control Plane): full access",
        "  - user: any",
        '    pass: ""',
        '    ips: ["127.0.0.1", "::1"]',
        "    permissions:",
        "      - action: publish",
        "      - action: read",
        "      - action: playback",
        "      - action: api",
        "      - action: metrics",
    ]

    if c["lan_read_enabled"]:
        r_user = c["auth_user"] if (c["auth_user"] and c["auth_password"]) else "any"
        r_pass = c["auth_password"] if r_user != "any" else ""
        lines.extend([
            "  # 2. LAN Stream Readers: read-only access to public slugs (never _ks_* internal paths or publish)",
            f"  - user: {q(r_user)}",
            f"    pass: {q(r_pass)}",
            "    ips: []",
            "    permissions:",
            "      - action: read",
            '        path: "~^[a-z0-9][a-z0-9_-]*$"',
            "      - action: playback",
            '        path: "~^[a-z0-9][a-z0-9_-]*$"',
        ])

    lines.extend([
        "",
        "rtsp: true",
        "rtspTransports: [tcp, udp]",
        'rtspEncryption: "no"',
        f"rtspAddress: {q(rtsp_addr)}",
        'rtpAddress: ":18000"',
        'rtcpAddress: ":18001"',
        "",
        f"rtmp: {'true' if c['rtmp_enabled'] else 'false'}",
        f"rtmpAddress: {q(rtmp_addr)}",
        "",
        f"hls: {'true' if c['hls_enabled'] else 'false'}",
        f"hlsAddress: {q(hls_addr)}",
        'hlsAllowOrigins: ["*"]',
        "hlsVariant: lowLatency",
        "hlsSegmentCount: 7",
        "hlsSegmentDuration: 2s",
        "hlsPartDuration: 500ms",
        "",
        f"webrtc: {'true' if c['webrtc_enabled'] else 'false'}",
        f"webrtcAddress: {q(webrtc_addr)}",
        'webrtcAllowOrigins: ["*"]',
        f"webrtcLocalUDPAddress: {q(webrtc_udp_addr)}",
        "webrtcIPsFromInterfaces: true",
        "",
        f"srt: {'true' if c['srt_enabled'] else 'false'}",
        f"srtAddress: {q(srt_addr)}",
        "",
        "pathDefaults:",
        "  source: publisher",
        "  sourceOnDemand: false",
        "  rtspTransport: tcp",
        "  record: false",
        "",
        "paths:",
        "  all_others:",
        "",
    ])
    return "\n".join(lines)


def listener_signature(cfg: dict[str, Any]) -> tuple[Any, ...]:
    """Tuple of global MediaMTX fields that require restarting `keystone-mediamtx` when modified."""
    return (
        bool(cfg.get("enabled", True)),
        bool(cfg.get("lan_read_enabled", True)),
        str(cfg.get("auth_user") or ""),
        str(cfg.get("auth_password") or ""),
        int(cfg.get("api_port") or 9997),
        int(cfg.get("rtsp_port") or 8554),
        int(cfg.get("webrtc_port") or 8889),
        int(cfg.get("webrtc_udp_port") or 8189),
        int(cfg.get("hls_port") or 8892),
        int(cfg.get("rtmp_port") or 1935),
        int(cfg.get("srt_port") or 8890),
        bool(cfg.get("webrtc_enabled", True)),
        bool(cfg.get("hls_enabled", True)),
        bool(cfg.get("rtmp_enabled", True)),
        bool(cfg.get("srt_enabled", True)),
    )


def ensure_mediamtx_files(keystone_dir: Path) -> dict[str, Any]:
    """Ensure `state/mediamtx/republish.json` and `state/mediamtx/mediamtx.yml` exist cleanly on disk."""
    cfg = load_mediamtx_config(keystone_dir)
    jpath = mediamtx_config_json_path(keystone_dir)
    ypath = mediamtx_yaml_path(keystone_dir)
    if not jpath.is_file():
        _atomic_write(jpath, json.dumps(cfg, indent=2, sort_keys=True) + "\n", mode=0o640)
    yml_txt = render_mediamtx_yml(cfg)
    if not ypath.is_file() or ypath.read_text(encoding="utf-8", errors="ignore") != yml_txt:
        _atomic_write(ypath, yml_txt, mode=0o644)
    return cfg


def save_mediamtx_config(
    keystone_dir: Path,
    updates: dict[str, Any],
    *,
    local_hosts: set[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Validate and persist MediaMTX config; returns `(new_cfg, needs_container_restart)`."""
    old_cfg = load_mediamtx_config(keystone_dir)
    new_cfg = normalize_mediamtx_config(updates, existing=old_cfg, local_hosts=local_hosts)
    needs_restart = listener_signature(old_cfg) != listener_signature(new_cfg)
    _atomic_write(
        mediamtx_config_json_path(keystone_dir),
        json.dumps(new_cfg, indent=2, sort_keys=True) + "\n",
        mode=0o640,
    )
    ypath = mediamtx_yaml_path(keystone_dir)
    new_yml = render_mediamtx_yml(new_cfg)
    if not ypath.is_file() or ypath.read_text(encoding="utf-8", errors="ignore") != new_yml:
        _atomic_write(ypath, new_yml, mode=0o644)
    return new_cfg, needs_restart


def resolve_camera_plan(
    cfg: dict[str, Any],
    cameras: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Compute `{camera_id: {slug, path_name, republish_enabled, forward_dest, forward_fingerprint}}`."""
    cam_overrides = cfg.get("cameras") if isinstance(cfg.get("cameras"), dict) else {}
    def_repub = bool(cfg.get("default_republish_enabled", True))
    g_tmpl = str(cfg.get("global_push_template") or "").strip()
    g_fp = str(cfg.get("global_push_dest_fingerprint") or "").strip()

    used_slugs: set[str] = set()
    # Reserve explicit custom slugs first
    for c in cameras:
        cid = normalize_camera_id(str(c.get("device_id") or c.get("camera_id") or ""))
        if cid == "UNKNOWN":
            continue
        ov = cam_overrides.get(cid) if isinstance(cam_overrides.get(cid), dict) else {}
        custom = str(ov.get("slug") or "").strip()
        if custom and PUBLIC_SLUG_RE.fullmatch(custom):
            used_slugs.add(custom)

    plan: dict[str, dict[str, Any]] = {}
    for c in cameras:
        cid = normalize_camera_id(str(c.get("device_id") or c.get("camera_id") or ""))
        if cid == "UNKNOWN":
            continue
        ov = cam_overrides.get(cid) if isinstance(cam_overrides.get(cid), dict) else {}
        repub = bool(ov.get("republish_enabled", def_repub))
        custom_slug = str(ov.get("slug") or "").strip()
        if custom_slug and PUBLIC_SLUG_RE.fullmatch(custom_slug):
            slug = custom_slug
        else:
            cand = slugify_stream_name(str(c.get("name") or c.get("room_name") or ""), fallback_cid=cid)
            if cand in used_slugs:
                suffix = re.sub(r"[^a-z0-9]", "", cid.lower())[-4:] or "1"
                cand = f"{cand[:52]}-{suffix}"
            used_slugs.add(cand)
            slug = cand

        path_name = slug if repub else f"_ks_{re.sub(r'[^a-z0-9]', '', cid.lower())}"

        raw_push = str(ov.get("push_url") or "").strip()
        raw_fp = str(ov.get("push_dest_fingerprint") or "").strip()
        if raw_push.lower() == "off":
            eff_push = ""
            eff_fp = ""
        elif raw_push:
            eff_push = raw_push
            eff_fp = raw_fp or g_fp
        elif repub and g_tmpl:
            eff_push = g_tmpl
            eff_fp = g_fp
        else:
            eff_push = ""
            eff_fp = ""

        if eff_push:
            eff_push = (
                eff_push.replace("{stream}", slug)
                .replace("{slug}", slug)
                .replace("{camera_id}", cid.lower())
            )

        plan[cid] = {
            "camera_id": cid,
            "slug": slug,
            "path_name": path_name,
            "republish_enabled": repub,
            "push_url_override": raw_push,
            "forward_dest": eff_push,
            "forward_fingerprint": eff_fp,
        }
    return plan


def build_playback_urls(
    cfg: dict[str, Any],
    *,
    host: str,
    slug: str,
    include_credentials: bool = False,
) -> dict[str, str]:
    """Build copy-ready LAN playback URLs for a public camera slug."""
    clean_host = (host or "").strip() or "127.0.0.1"
    if ":" in clean_host and not clean_host.startswith("["):
        clean_host = f"[{clean_host}]"
    cred = ""
    if include_credentials and cfg.get("auth_user") and cfg.get("auth_password"):
        cred = f"{quote(str(cfg['auth_user']), safe='')}:{quote(str(cfg['auth_password']), safe='')}@"

    urls: dict[str, str] = {
        "rtsp": f"rtsp://{cred}{clean_host}:{int(cfg['rtsp_port'])}/{slug}",
    }
    if cfg.get("webrtc_enabled", True):
        urls["webrtc"] = f"http://{cred}{clean_host}:{int(cfg['webrtc_port'])}/{slug}"
        urls["whep"] = f"http://{cred}{clean_host}:{int(cfg['webrtc_port'])}/{slug}/whep"
    if cfg.get("hls_enabled", True):
        urls["hls"] = f"http://{cred}{clean_host}:{int(cfg['hls_port'])}/{slug}/index.m3u8"
    if cfg.get("rtmp_enabled", True):
        urls["rtmp"] = f"rtmp://{cred}{clean_host}:{int(cfg['rtmp_port'])}/{slug}"
    if cfg.get("srt_enabled", True):
        srt_extra = ""
        if include_credentials and cfg.get("auth_user") and cfg.get("auth_password"):
            srt_extra = f":{quote(str(cfg['auth_user']), safe='')}:{quote(str(cfg['auth_password']), safe='')}"
        urls["srt"] = f"srt://{clean_host}:{int(cfg['srt_port'])}?streamid=read:{slug}{srt_extra}"
    return urls


class MediaMtxClient:
    """Loopback HTTP client for MediaMTX Control API v3 (`127.0.0.1:<api_port>`)."""

    def __init__(self, api_port: int = 9997, rtsp_port: int = 8554, timeout: float = 1.5) -> None:
        self.api_port = int(api_port)
        self.rtsp_port = int(rtsp_port)
        self.timeout = float(timeout)
        self.base_url = f"http://127.0.0.1:{self.api_port}"

    def tcp_ready(self) -> bool:
        for port in (self.api_port, self.rtsp_port):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.45):
                    pass
            except OSError:
                return False
        return True

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{self.base_url}{path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                obj = json.loads(raw) if raw.strip() else {}
                return resp.status, (obj if isinstance(obj, dict) else {})
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            exc.close()
            with contextlib.suppress(ValueError):
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return exc.code, parsed
            return exc.code, {"error": raw[:200]}
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            return 0, {"error": str(exc)}

    def list_config_paths(self) -> dict[str, dict[str, Any]] | None:
        code, data = self._request_json("GET", "/v3/config/paths/list?itemsPerPage=500")
        if code != 200:
            return None
        out: dict[str, dict[str, Any]] = {}
        for item in data.get("items") or []:
            if isinstance(item, dict) and item.get("name"):
                out[str(item["name"])] = item
        return out

    def list_runtime_paths(self) -> dict[str, dict[str, Any]] | None:
        code, data = self._request_json("GET", "/v3/paths/list?itemsPerPage=500")
        if code != 200:
            return None
        out: dict[str, dict[str, Any]] = {}
        for item in data.get("items") or []:
            if isinstance(item, dict) and item.get("name"):
                out[str(item["name"])] = item
        return out

    @staticmethod
    def build_path_spec(
        *,
        source_url: str,
        source_fingerprint: str = "",
        forward_dest: str = "",
        forward_fingerprint: str = "",
    ) -> dict[str, Any]:
        clean_fp = re.sub(r"[:\s-]", "", (source_fingerprint or "")).lower() if source_url.lower().startswith("rtsps://") else ""
        fwd_list: list[dict[str, Any]] = []
        if forward_dest:
            fwd_item: dict[str, Any] = {"dest": forward_dest}
            if forward_fingerprint:
                fwd_item["destFingerprint"] = re.sub(r"[:\s-]", "", forward_fingerprint).lower()
            fwd_list.append(fwd_item)
        return {
            "source": source_url,
            "rtspTransport": "tcp",
            "sourceFingerprint": clean_fp,
            "sourceOnDemand": False,
            "forward": fwd_list,
        }

    @staticmethod
    def _path_matches(existing: dict[str, Any], desired: dict[str, Any]) -> bool:
        if not _url_matches_mediamtx(str(existing.get("source") or ""), str(desired.get("source") or "")):
            return False
        if str(existing.get("rtspTransport") or "") != str(desired.get("rtspTransport") or ""):
            return False
        if str(existing.get("sourceFingerprint") or "").lower() != str(desired.get("sourceFingerprint") or "").lower():
            return False
        if bool(existing.get("sourceOnDemand")) != bool(desired.get("sourceOnDemand")):
            return False
        ex_fwd = [
            (str(f.get("dest") or ""), str(f.get("destFingerprint") or "").lower())
            for f in (existing.get("forward") or [])
            if isinstance(f, dict) and f.get("dest")
        ]
        ds_fwd = [
            (str(f.get("dest") or ""), str(f.get("destFingerprint") or "").lower())
            for f in (desired.get("forward") or [])
            if isinstance(f, dict) and f.get("dest")
        ]
        if len(ex_fwd) != len(ds_fwd):
            return False
        return all(
            _url_matches_mediamtx(ef[0], df[0]) and ef[1] == df[1]
            for ef, df in zip(ex_fwd, ds_fwd)
        )

    def upsert_path(
        self,
        path_name: str,
        spec: dict[str, Any],
        *,
        existing_map: dict[str, dict[str, Any]] | None = None,
    ) -> bool:
        cfg_map = existing_map if existing_map is not None else self.list_config_paths()
        if cfg_map is None:
            return False
        enc_name = quote(path_name, safe="")
        cur = cfg_map.get(path_name)
        if cur is not None:
            if self._path_matches(cur, spec):
                return True
            code, _ = self._request_json("PATCH", f"/v3/config/paths/patch/{enc_name}", spec)
            return 200 <= code < 300
        code, _ = self._request_json("POST", f"/v3/config/paths/add/{enc_name}", spec)
        return 200 <= code < 300

    def delete_path(self, path_name: str) -> bool:
        if not path_name or path_name in RESERVED_MTX_PATHS:
            return False
        enc_name = quote(path_name, safe="")
        code, _ = self._request_json("DELETE", f"/v3/config/paths/delete/{enc_name}")
        return code in {200, 204, 404}


def firewall_ports_for_mediamtx(cfg: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return `[(port_str, proto, comment), ...]` to allow on UFW when MediaMTX LAN playback is enabled."""
    if not (cfg.get("enabled", True) and cfg.get("lan_read_enabled", True)):
        return []
    out: list[tuple[str, str, str]] = [
        (str(int(cfg["rtsp_port"])), "tcp", "Keystone MediaMTX RTSP"),
        ("18000:18001", "udp", "Keystone MediaMTX RTP/RTCP"),
    ]
    if cfg.get("webrtc_enabled", True):
        out.append((str(int(cfg["webrtc_port"])), "tcp", "Keystone MediaMTX WebRTC"))
        out.append((str(int(cfg["webrtc_udp_port"])), "udp", "Keystone MediaMTX WebRTC ICE"))
    if cfg.get("hls_enabled", True):
        out.append((str(int(cfg["hls_port"])), "tcp", "Keystone MediaMTX HLS"))
    if cfg.get("rtmp_enabled", True):
        out.append((str(int(cfg["rtmp_port"])), "tcp", "Keystone MediaMTX RTMP"))
    if cfg.get("srt_enabled", True):
        out.append((str(int(cfg["srt_port"])), "udp", "Keystone MediaMTX SRT"))
    return out


def build_mediamtx_status_summary(
    keystone_dir: Path,
    *,
    cameras: list[dict[str, Any]],
    advertise_ip: str = "",
    ks_mediamtx_info: dict[str, Any] | None = None,
    include_admin_fields: bool = False,
) -> dict[str, Any]:
    """Assemble redacted MediaMTX state + per-camera playback URLs & runtime health for Web UI."""
    cfg = load_mediamtx_config(keystone_dir)
    client = MediaMtxClient(api_port=cfg["api_port"], rtsp_port=cfg["rtsp_port"], timeout=0.65)
    api_up = False
    rtsp_up = False
    runtime_paths: dict[str, dict[str, Any]] = {}
    if cfg["enabled"]:
        rt_map = client.list_runtime_paths()
        if rt_map is not None:
            api_up = True
            runtime_paths = rt_map
        try:
            with socket.create_connection(("127.0.0.1", int(cfg["rtsp_port"])), timeout=0.35):
                rtsp_up = True
        except OSError:
            rtsp_up = False

    plan = resolve_camera_plan(cfg, cameras)
    routed_map = ((ks_mediamtx_info or {}).get("cameras") or {}) if isinstance(ks_mediamtx_info, dict) else {}
    host = (advertise_ip or "").strip()
    if not host or host in {"unconfigured", "0.0.0.0"}:
        host = "127.0.0.1"

    cam_rows: list[dict[str, Any]] = []
    online_paths = 0
    republished_ready = 0
    total_ext_readers = 0
    active_forwards = 0

    for c in cameras:
        cid = normalize_camera_id(str(c.get("device_id") or c.get("camera_id") or ""))
        if cid == "UNKNOWN":
            continue
        pinfo = plan.get(cid) or {
            "camera_id": cid,
            "slug": slugify_stream_name(str(c.get("name") or ""), fallback_cid=cid),
            "path_name": f"_ks_{cid.lower()}",
            "republish_enabled": False,
            "push_url_override": "",
            "forward_dest": "",
            "forward_fingerprint": "",
        }
        pname = pinfo["path_name"]
        rt = runtime_paths.get(pname) or {}
        ks_cam = routed_map.get(cid) if isinstance(routed_map.get(cid), dict) else {}

        is_ready = bool(rt.get("online") or rt.get("available") or rt.get("ready"))
        routed = bool(ks_cam.get("routed_via_mediamtx")) or (bool(cfg["enabled"] and cfg["ingest_via_mediamtx"]) and is_ready)
        raw_readers = int(rt.get("readerCount") if rt.get("readerCount") is not None else len(rt.get("readers") or []))
        # Subtract Keystone's own loopback FlvStreamRelay reader so external viewer count is intuitive
        ext_readers = max(0, raw_readers - (1 if routed and raw_readers > 0 else 0))
        fwd_cnt = int(rt.get("forwardDestCount") or (1 if (is_ready and pinfo["forward_dest"]) else 0))

        if is_ready:
            online_paths += 1
            if pinfo["republish_enabled"] and cfg["lan_read_enabled"]:
                republished_ready += 1
        total_ext_readers += ext_readers
        if pinfo["forward_dest"]:
            active_forwards += 1

        tracks_raw = rt.get("tracks") or []
        tracks: list[str] = [str(t) for t in tracks_raw if isinstance(t, str)]
        if not tracks and isinstance(rt.get("tracks2"), list):
            tracks = [str(t.get("codec") or "") for t in rt["tracks2"] if isinstance(t, dict) and t.get("codec")]

        urls = (
            build_playback_urls(cfg, host=host, slug=pinfo["slug"], include_credentials=False)
            if (cfg["enabled"] and pinfo["republish_enabled"] and cfg["lan_read_enabled"])
            else {}
        )

        row: dict[str, Any] = {
            "camera_id": cid,
            "name": str(c.get("name") or c.get("room_name") or cid),
            "protect_online": bool(c.get("online")),
            "stream": str(c.get("stream") or ""),
            "slug": pinfo["slug"],
            "path_name": pname,
            "republish_enabled": bool(pinfo["republish_enabled"]),
            "routed_via_mediamtx": routed,
            "mtx_ready": is_ready,
            "tracks": tracks,
            "reader_count": raw_readers,
            "external_readers": ext_readers,
            "forward_active": bool(pinfo["forward_dest"]),
            "forward_dest_redacted": redact_url_secrets(pinfo["forward_dest"]),
            "forward_count": fwd_cnt,
            "inbound_bytes": int(rt.get("inboundBytes") or rt.get("bytesReceived") or 0),
            "outbound_bytes": int(rt.get("outboundBytes") or rt.get("bytesSent") or 0),
            "urls": urls,
        }
        if include_admin_fields:
            row["push_url"] = redact_url_secrets(pinfo["push_url_override"]) if ("@" in pinfo["push_url_override"]) else pinfo["push_url_override"]
            row["push_url_has_secret"] = "@" in pinfo["push_url_override"]
            row["push_dest_fingerprint"] = pinfo["forward_fingerprint"]
        cam_rows.append(row)

    summary: dict[str, Any] = {
        "enabled": bool(cfg["enabled"]),
        "ingest_via_mediamtx": bool(cfg["ingest_via_mediamtx"]),
        "lan_read_enabled": bool(cfg["lan_read_enabled"]),
        "webrtc_preview_enabled": bool(cfg["webrtc_preview_enabled"] and cfg["webrtc_enabled"]),
        "auth_required": bool(cfg["auth_user"] and cfg["auth_password"]),
        "auth_user": str(cfg["auth_user"] or ""),
        "api_online": api_up,
        "rtsp_online": rtsp_up,
        "healthy": bool(api_up and rtsp_up) if cfg["enabled"] else False,
        "ports": {
            "api": int(cfg["api_port"]),
            "rtsp": int(cfg["rtsp_port"]),
            "webrtc": int(cfg["webrtc_port"]),
            "webrtc_udp": int(cfg["webrtc_udp_port"]),
            "hls": int(cfg["hls_port"]),
            "rtmp": int(cfg["rtmp_port"]),
            "srt": int(cfg["srt_port"]),
        },
        "protocols": {
            "rtsp": True,
            "webrtc": bool(cfg["webrtc_enabled"]),
            "hls": bool(cfg["hls_enabled"]),
            "rtmp": bool(cfg["rtmp_enabled"]),
            "srt": bool(cfg["srt_enabled"]),
        },
        "counts": {
            "cameras_total": len(cam_rows),
            "streams_online": online_paths,
            "republished_ready": republished_ready,
            "external_readers": total_ext_readers,
            "forward_targets": active_forwards,
        },
        "cameras": cam_rows,
    }
    if include_admin_fields:
        raw_gt = str(cfg.get("global_push_template") or "")
        summary["settings"] = {
            "enabled": bool(cfg["enabled"]),
            "ingest_via_mediamtx": bool(cfg["ingest_via_mediamtx"]),
            "lan_read_enabled": bool(cfg["lan_read_enabled"]),
            "webrtc_preview_enabled": bool(cfg["webrtc_preview_enabled"]),
            "default_republish_enabled": bool(cfg["default_republish_enabled"]),
            "auth_user": str(cfg["auth_user"] or ""),
            "auth_password_configured": bool(cfg["auth_password"]),
            "api_port": int(cfg["api_port"]),
            "rtsp_port": int(cfg["rtsp_port"]),
            "webrtc_port": int(cfg["webrtc_port"]),
            "webrtc_udp_port": int(cfg["webrtc_udp_port"]),
            "hls_port": int(cfg["hls_port"]),
            "rtmp_port": int(cfg["rtmp_port"]),
            "srt_port": int(cfg["srt_port"]),
            "webrtc_enabled": bool(cfg["webrtc_enabled"]),
            "hls_enabled": bool(cfg["hls_enabled"]),
            "rtmp_enabled": bool(cfg["rtmp_enabled"]),
            "srt_enabled": bool(cfg["srt_enabled"]),
            "global_push_template": redact_url_secrets(raw_gt) if ("@" in raw_gt) else raw_gt,
            "global_push_has_secret": "@" in raw_gt,
            "global_push_dest_fingerprint": str(cfg.get("global_push_dest_fingerprint") or ""),
        }
    return summary


def hot_reconcile_mediamtx_from_existing(
    keystone_dir: Path,
    *,
    cameras: list[dict[str, Any]],
    prev_cfg: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Immediately update MediaMTX path slugs & forward targets using existing upstream sources cached in MediaMTX."""
    cfg = load_mediamtx_config(keystone_dir)
    if not cfg.get("enabled", True):
        return {"updated": 0, "deleted": 0}
    client = MediaMtxClient(api_port=int(cfg["api_port"]), rtsp_port=int(cfg["rtsp_port"]), timeout=1.0)
    if not client.tcp_ready():
        return {"updated": 0, "deleted": 0}
    existing_map = client.list_config_paths()
    if existing_map is None:
        return {"updated": 0, "deleted": 0}

    old_plan = resolve_camera_plan(prev_cfg or cfg, cameras)
    new_plan = resolve_camera_plan(cfg, cameras)
    updated = 0
    deleted = 0
    kept_names: set[str] = set()

    for cid, new_p in new_plan.items():
        old_p = old_plan.get(cid) or {}
        old_entry = existing_map.get(str(old_p.get("path_name") or "")) or existing_map.get(new_p["path_name"])
        if not isinstance(old_entry, dict):
            continue
        src_url = str(old_entry.get("source") or "").strip()
        if not src_url.lower().startswith(("rtsp://", "rtsps://")):
            continue
        # MediaMTX v1.23+ masks ONVIF passwords as `<redacted>` in /v3/config/paths/list;
        # let Keystone's in-process 5s reconcile loop (which holds unredacted cam.stream_url) push ONVIF paths.
        if "<redacted>" in src_url.lower() or "%3credacted%3e" in src_url.lower():
            continue
        want_on_mtx = bool(cfg.get("ingest_via_mediamtx", True)) or new_p["republish_enabled"] or bool(new_p["forward_dest"])
        if not want_on_mtx:
            continue
        spec = client.build_path_spec(
            source_url=src_url,
            source_fingerprint=str(old_entry.get("sourceFingerprint") or ""),
            forward_dest=new_p["forward_dest"],
            forward_fingerprint=new_p["forward_fingerprint"],
        )
        if client.upsert_path(new_p["path_name"], spec, existing_map=existing_map):
            updated += 1
        kept_names.add(new_p["path_name"])
        old_name = str(old_p.get("path_name") or "")
        if old_name and old_name != new_p["path_name"] and old_name in existing_map:
            if client.delete_path(old_name):
                deleted += 1

    return {"updated": updated, "deleted": deleted}


def sync_mediamtx_ufw(keystone_dir: Path, *, prev_cfg: dict[str, Any] | None = None) -> str:
    """Sync UFW allow/delete rules for MediaMTX LAN stream listeners when UFW is active."""
    ufw = shutil.which("ufw", path="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    if not ufw or os.geteuid() != 0:
        return "ufw skipped (not root or ufw not installed)"
    st = subprocess.run([ufw, "status"], capture_output=True, text=True, timeout=15, check=False)
    if st.returncode != 0 or "Status: active" not in (st.stdout or ""):
        return "ufw inactive"

    cfg = load_mediamtx_config(keystone_dir)
    wanted = {(p, proto): comment for p, proto, comment in firewall_ports_for_mediamtx(cfg)}

    candidate_old: set[tuple[str, str]] = set()
    for cobj in (prev_cfg, DEFAULT_MEDIAMTX_CONFIG, cfg):
        if isinstance(cobj, dict):
            candidate_old.update({
                (str(int(cobj.get("rtsp_port", 8554))), "tcp"),
                ("18000:18001", "udp"),
                (str(int(cobj.get("webrtc_port", 8889))), "tcp"),
                (str(int(cobj.get("webrtc_udp_port", 8189))), "udp"),
                (str(int(cobj.get("hls_port", 8892))), "tcp"),
                (str(int(cobj.get("rtmp_port", 1935))), "tcp"),
                (str(int(cobj.get("srt_port", 8890))), "udp"),
            })

    # Always ensure loopback-only Control API port is never exposed externally in UFW
    for cobj in (prev_cfg, DEFAULT_MEDIAMTX_CONFIG, cfg):
        if isinstance(cobj, dict) and cobj.get("api_port"):
            subprocess.run([ufw, "delete", "allow", f"{int(cobj['api_port'])}/tcp"], capture_output=True, text=True, timeout=10, check=False)

    removed = 0
    for port_s, proto in sorted(candidate_old):
        if (port_s, proto) not in wanted:
            res = subprocess.run([ufw, "delete", "allow", f"{port_s}/{proto}"], capture_output=True, text=True, timeout=10, check=False)
            if res.returncode == 0 and "Skipping" not in (res.stdout or ""):
                removed += 1

    added = 0
    for (port_s, proto), comment in sorted(wanted.items()):
        res = subprocess.run(
            [ufw, "allow", f"{port_s}/{proto}", "comment", comment],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0:
            added += 1
    return f"ufw synced (allowed={added}, closed={removed})"


def sync_mediamtx_service(
    keystone_dir: Path,
    *,
    force_recreate: bool = False,
    wait_ready_s: float = 4.0,
) -> dict[str, Any]:
    """Ensure config files exist and start, recreate, or stop `keystone-mediamtx` to match `cfg['enabled']`."""
    cfg = ensure_mediamtx_files(keystone_dir)
    compose_file = keystone_dir / "docker-compose.mediamtx.yml"
    if not compose_file.is_file():
        return {"ok": False, "enabled": bool(cfg["enabled"]), "error": f"Missing {compose_file}"}

    docker_bin = shutil.which("docker", path="/usr/local/bin:/usr/bin:/bin") or "/usr/bin/docker"
    base_cmd = [docker_bin, "compose", "-p", "keystone-mediamtx", "--project-directory", str(keystone_dir), "-f", str(compose_file)]

    if not cfg["enabled"]:
        res = subprocess.run([*base_cmd, "stop"], capture_output=True, text=True, timeout=30, check=False)
        return {"ok": res.returncode == 0, "enabled": False, "action": "stopped", "stderr": (res.stderr or "")[-240:]}

    up_args = [*base_cmd, "up", "-d", *(["--force-recreate"] if force_recreate else [])]
    res = subprocess.run(up_args, capture_output=True, text=True, timeout=90, check=False)
    if res.returncode != 0:
        return {"ok": False, "enabled": True, "action": "start_failed", "stderr": (res.stderr or res.stdout or "")[-300:]}

    client = MediaMtxClient(api_port=cfg["api_port"], rtsp_port=cfg["rtsp_port"], timeout=0.6)
    ready = False
    deadline = time.monotonic() + max(0.0, float(wait_ready_s))
    while time.monotonic() <= deadline:
        if client.tcp_ready() and client.list_config_paths() is not None:
            ready = True
            break
        time.sleep(0.2)
    return {
        "ok": True,
        "enabled": True,
        "action": "recreated" if force_recreate else "started",
        "ready": ready,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Keystone MediaMTX Video Stream Hub Control Helper")
    parser.add_argument(
        "--keystone-dir",
        default="",
        help="Keystone directory (default: $KEYSTONE_DIR or /opt/keystone)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ensure", help="Ensure state/mediamtx/republish.json and mediamtx.yml exist")
    p_sync = sub.add_parser("sync-service", help="Start, recreate, or stop keystone-mediamtx container")
    p_sync.add_argument("--force-recreate", action="store_true")
    sub.add_parser("sync-firewall", help="Sync UFW rules for MediaMTX stream ports")
    sub.add_parser("status", help="Print MediaMTX runtime summary JSON")

    args = parser.parse_args(argv)
    kdir = Path(args.keystone_dir or os.environ.get("KEYSTONE_DIR", "/opt/keystone")).resolve()

    if args.cmd == "ensure":
        cfg = ensure_mediamtx_files(kdir)
        print(f"mediamtx-hub: ensured {mediamtx_yaml_path(kdir)} (enabled={cfg['enabled']})")
        return 0
    if args.cmd == "sync-firewall":
        print(f"mediamtx-hub: {sync_mediamtx_ufw(kdir)}")
        return 0
    if args.cmd == "sync-service":
        out = sync_mediamtx_service(kdir, force_recreate=bool(args.force_recreate))
        print(json.dumps(out))
        return 0 if out.get("ok") else 1
    if args.cmd == "status":
        print(json.dumps(build_mediamtx_status_summary(kdir, cameras=[], include_admin_fields=False), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
