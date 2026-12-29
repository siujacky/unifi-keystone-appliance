#!/usr/bin/env python3
"""Atomic Configuration, Network, Firewall, PIN & USB Identity Engine for Keystone AI Appliance.

Used by:
  - /usr/local/bin/keystone-tty1-console (First-Boot Setup Wizard + 8-Tab Configuration Center)
  - /usr/local/bin/keystone-config-ctl   (Headless CLI helper)
  - install-appliance.sh                 (Initial deployment & pre-seeding)

Zero third-party dependencies required (uses Python 3.11+ stdlib; optionally validates YAML with PyYAML).
"""

from __future__ import annotations

import base64
import contextlib
import datetime as dt
import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from typing import Any, NamedTuple

# Installed and in the source tree alike, the network module lies beside this file.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import keystone_network_lib as netlib  # noqa: E402
from keystone_network_lib import NetProbe, NetReport  # noqa: E402

KEYSTONE_UID = 10001
KEYSTONE_GID = 10001
PIN_PBKDF2_ITERATIONS = 200_000

DETECTOR_VARIANTS = ("dfine_x", "yolox_x", "yolox_l", "yolox_m", "yolox_s")
PACKAGE_VARIANTS = ("x_fp16", "fp16", "fp32", "int8")
FACE_DETECTORS = ("scrfd_10g", "scrfd_2.5g", "yunet")
FACE_RECOGNIZERS = ("w600k_r50", "w600k_mbf", "sface")
LPR_DETECTORS = ("yolox_s", "yolox_tiny")  # keys of keystone.lpr.PLATE_DETECTORS; any other value aborts startup
LPR_OCR_MODELS = ("cct_s_v2", "cct_xs_v2")
STT_PROFILES = (
    ("openai_large_v3", "Full Whisper Large-v3 (1.55B CUDA, 100 langs)"),
    ("openai_turbo", "Whisper Large-v3-Turbo (809M CUDA, low VRAM)"),
    ("onnx_base", "Built-in Whisper Base (ONNX local)"),
    ("disabled", "Disabled"),
)
VISION_PROVIDERS = ("disabled", "ollama", "openai-compatible")
SEARCH_LANGUAGES = ("en", "nl", "de", "fr", "ru", "auto")

IDENTITY_FILES = (
    "config.yaml",
    "state/device.crt",
    "state/device.key",
    "state/device-state.json",
    "state/controller-control.pem",
    "state/controller-control.sha256",
    "state/controller-search.pem",
    "state/controller-search.sha256",
    "state/controller-api.pem",  # pinned at the first camera-name lookup with the API key
    "state/controller-api.sha256",
    "state/aiport/device.crt",
    "state/aiport/device.key",
    "state/aiport/device-state.json",
)

# .env keys that belong to the Protect pairing. A backup holds these and nothing else from .env, and a restore
# imports these and nothing else, whatever the archive contains.
PORTABLE_ENV_KEYS = (
    "KEYSTONE_CONTROLLER_IP",
    "KEYSTONE_CONTROLLER_TRUSTED_PEERS",
    "KEYSTONE_CONTROLLER_API_KEY",
    "KEYSTONE_CONTROLLER_API_FINGERPRINT",
    "KEYSTONE_DEVICE_ENABLED",
    "KEYSTONE_VISION_API_KEY",
)
# .env keys bound to this machine, its install, its GPUs or its database: never archived, never imported.
# A key in neither tuple is treated the same way.
HOST_ENV_KEYS = (
    "KEYSTONE_PG_ADMIN_PASSWORD",  # belongs to ./pgdata: the image reads it only while creating an empty data directory
    "COMPOSE_FILE",
    "KEYSTONE_CONFIG_GID",
    "KEYSTONE_IMAGE_TAG",
    "KEYSTONE_DEVICE_ADVERTISE_IP",
    "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO",
    "KEYSTONE_GPU_PIN_MODE",
    "KEYSTONE_VISIBLE_DEVICES",
    "OLLAMA_VISIBLE_DEVICES",
    "WHISPER_VISIBLE_DEVICES",
    "KEYSTONE_AUTOCONFIG_MODE",
    "KEYSTONE_ACCEL_PROVIDER",
    "WHISPER_COMPUTE_TYPE",
    "WHISPER_COMPUTE_PIN",
    "WHISPER_MODEL_TTL",
    # Second AI Port overlay (in-process shared-VRAM mode or separate multi-GPU docker-compose.aiport.yml).
    "KEYSTONE_AIPORT2_ENABLED",
    "KEYSTONE_AIPORT2_INPROC",
    "KEYSTONE_INPROC_AIPORTS",
    "AIPORT2_VISIBLE_DEVICES",
    "KEYSTONE_AIPORT_CONTAINER",
    "KEYSTONE_AIPORT_IP",
    "KEYSTONE_AIPORT_HOSTNAME",
    "KEYSTONE_AIPORT_WEB_ENABLED",
    "KEYSTONE_AIPORT_WEB_BIND_HOST",
    "KEYSTONE_AIPORT_WEB_ALLOWED_CLIENTS",
    "KEYSTONE_AIPORT_PARENT_IFACE",
    "KEYSTONE_AIPORT_SUBNET",
    "KEYSTONE_AIPORT_GATEWAY",
    "KEYSTONE_AIPORT_LOCAL_SUBNET",
    "KEYSTONE_AIPORT_LOCAL_GATEWAY",
    "KEYSTONE_AIPORT_LOCAL_IP",
    "KEYSTONE_AIPORT_DETECTOR_VARIANT",  # model choices follow the GPU of the unit
    "KEYSTONE_AIPORT_PACKAGE_QUANTIZATION",
    "KEYSTONE_EXTRA_AIPORT_URLS",
    "MEDIAMTX_IMAGE_TAG",
    "MEDIAMTX_LOG_LEVEL",
)

ARCHIVE_FORMAT = 2
ARCHIVE_ENV_MEMBER = "identity.env"  # the portable settings; never named .env, so older tooling refuses the archive whole
ARCHIVE_MANIFEST_MEMBER = "manifest.json"
ARCHIVE_LEGACY_ENV_MEMBER = ".env"  # old archives only: read for the portable keys, never installed

# Kept beside appliance.json (/etc/keystone-appliance, root only).
RECONCILE_STATUS_NAME = "reconcile-status.json"
RECONCILE_LOCK_NAME = "reconcile.lock"
IDENTITY_ROLLBACK_DIRNAME = "identity-rollback"


@dataclass
class AppliancePaths:
    keystone_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("KEYSTONE_DIR", "/opt/keystone"))
    )
    appliance_state_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("KEYSTONE_APPLIANCE_STATE", "/etc/keystone-appliance/appliance.json")
        )
    )
    root_prefix: Path = field(default_factory=lambda: Path("/"))
    runner: Any = None  # optional object with run(argv, timeout, stdin_text=None) -> CmdResult; see _run

    @property
    def env_path(self) -> Path:
        return self.keystone_dir / ".env"

    @property
    def config_path(self) -> Path:
        return self.keystone_dir / "config.yaml"

    @property
    def default_config_path(self) -> Path:
        return self.keystone_dir / "config.default.yaml"

    @property
    def state_dir(self) -> Path:
        return self.keystone_dir / "state"

    @property
    def sounds_dir(self) -> Path:
        return self.keystone_dir / "sounds"


def _atomic_write_text(path: Path, content: str, *, mode: int | None = None, preserve_owner: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prev_stat = path.stat() if path.exists() else None
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:  # a full disk: the copy may hold .env and must not stay
            tmp_path.unlink(missing_ok=True)
            raise
    try:
        if prev_stat is not None and preserve_owner:
            try:
                os.chown(tmp_path, prev_stat.st_uid, prev_stat.st_gid)
            except PermissionError:
                pass
        target_mode = mode if mode is not None else ((prev_stat.st_mode & 0o777) if prev_stat else 0o644)
        os.chmod(tmp_path, target_mode)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class CmdResult(NamedTuple):
    rc: int
    out: str
    err: str


def _run(paths: AppliancePaths, argv: list[str], timeout: float, stdin_text: str | None = None) -> CmdResult:
    """Run one host command (docker, psql, systemctl) through paths.runner, or for real only as root on a real root.

    Anywhere else (a sandboxed root_prefix, or an unprivileged user) nothing is executed. A timeout gives rc 124
    and a command that cannot be started rc 127, as run_privileged does in the tty1 console.
    """
    if paths.runner is not None:
        return paths.runner.run(list(argv), timeout, stdin_text)
    if paths.root_prefix != Path("/") or os.geteuid() != 0:
        return CmdResult(127, "", "sandbox: command not run")
    try:
        res = subprocess.run(
            argv,
            input=stdin_text,
            stdin=subprocess.DEVNULL if stdin_text is None else None,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
            start_new_session=True,  # a dropped SSH session hangs up the whole process group, and this must go on
        )
    except subprocess.TimeoutExpired:
        return CmdResult(124, "", f"timed out after {timeout:g}s")
    except OSError as exc:
        return CmdResult(127, "", str(exc))
    return CmdResult(res.returncode, res.stdout or "", res.stderr or "")


# ---------------------------------------------------------------------------
# .env Manager
# ---------------------------------------------------------------------------

def default_compose_chain(keystone_dir: Path) -> str:
    return ":".join(
        str(keystone_dir / name)
        for name in (
            "docker-compose.yml",
            "docker-compose.cuda.yml",
            "docker-compose.ollama.yml",
            "docker-compose.whisper.yml",
        )
    )


def read_env_map(env_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not env_path.is_file():
        return out
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.lstrip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        key = k.strip()
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        out[key] = val
    return out


def update_env_file(env_path: Path, updates: dict[str, str]) -> None:
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else [
        "# Keystone AI Appliance Environment (.env) — Managed by tty1 Configurator & gpu-autoconfig",
    ]
    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        s = line.lstrip()
        if not s or s.startswith("#") or "=" not in s:
            new_lines.append(line)
            continue
        k, _, _ = s.partition("=")
        key = k.strip()
        if key in remaining:
            new_lines.append(f"{key}={remaining.pop(key)}")
        elif key in updates:
            continue  # a later duplicate of a key just rewritten: left in place it would win when the file is read back
        else:
            new_lines.append(line)
    for k, v in remaining.items():
        new_lines.append(f"{k}={v}")
    _atomic_write_text(env_path, "\n".join(new_lines) + "\n", mode=0o600)


def pinned_advertise_ip(env: dict[str, str]) -> str:
    """The advertise address the operator pinned; '' while gpu-autoconfig chooses it (the form shows that as blank)."""
    return "" if env.get("KEYSTONE_DEVICE_ADVERTISE_IP_AUTO") == "1" else env.get("KEYSTONE_DEVICE_ADVERTISE_IP", "")


def ensure_initial_env(paths: AppliancePaths, controller_ip: str = "", advertise_ip: str = "") -> dict[str, str]:
    cur = read_env_map(paths.env_path)
    updates: dict[str, str] = {}
    if not cur.get("COMPOSE_FILE"):
        updates["COMPOSE_FILE"] = default_compose_chain(paths.keystone_dir)
    if not cur.get("KEYSTONE_PG_ADMIN_PASSWORD"):
        updates["KEYSTONE_PG_ADMIN_PASSWORD"] = secrets.token_hex(20)
    if not cur.get("KEYSTONE_CONFIG_GID"):
        updates["KEYSTONE_CONFIG_GID"] = str(KEYSTONE_GID)
    if controller_ip:
        updates["KEYSTONE_CONTROLLER_IP"] = controller_ip
    elif not cur.get("KEYSTONE_CONTROLLER_IP"):
        updates["KEYSTONE_CONTROLLER_IP"] = "192.168.1.1"
    if advertise_ip:
        updates["KEYSTONE_DEVICE_ADVERTISE_IP"] = advertise_ip
        updates["KEYSTONE_DEVICE_ADVERTISE_IP_AUTO"] = "0"  # given by the operator: gpu-autoconfig keeps it
    elif "KEYSTONE_DEVICE_ADVERTISE_IP" not in cur:
        updates["KEYSTONE_DEVICE_ADVERTISE_IP"] = ""
    if "KEYSTONE_DEVICE_ENABLED" not in cur:
        updates["KEYSTONE_DEVICE_ENABLED"] = "true"
    if "KEYSTONE_GPU_PIN_MODE" not in cur:
        updates["KEYSTONE_GPU_PIN_MODE"] = "auto"
    if "KEYSTONE_VISIBLE_DEVICES" not in cur:
        updates["KEYSTONE_VISIBLE_DEVICES"] = "all"
    if "OLLAMA_VISIBLE_DEVICES" not in cur:
        updates["OLLAMA_VISIBLE_DEVICES"] = "all"
    if "WHISPER_VISIBLE_DEVICES" not in cur:
        updates["WHISPER_VISIBLE_DEVICES"] = "all"
    if "WHISPER_COMPUTE_TYPE" not in cur:
        updates["WHISPER_COMPUTE_TYPE"] = "int8_float16"
    if "WHISPER_MODEL_TTL" not in cur:
        updates["WHISPER_MODEL_TTL"] = "300"
    if updates:
        update_env_file(paths.env_path, updates)
        cur.update(updates)
    return cur


# ---------------------------------------------------------------------------
# Comment-Preserving YAML Config Editor
# ---------------------------------------------------------------------------

def _format_yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}" if value != int(value) else f"{value:.1f}"
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        inner = ", ".join(_format_yaml_scalar(x) for x in value)
        return f"[{inner}]"
    s = str(value)
    if s == "":
        return '""'
    # Only identifier-like text stays bare (gpu-autoconfig matches an unquoted "provider: disabled").
    # Numbers, dates, YAML keywords in any case and punctuation are quoted, so PyYAML reads back the same text.
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_./+-]*", s) and s.lower() not in {
        "y", "n", "yes", "no", "on", "off", "true", "false", "null",
    }:
        return s
    return json.dumps(s, ensure_ascii=False)


def _parse_yaml_scalar(raw: str, _in_list: bool = False) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s.startswith("[") and s.endswith("]") and not _in_list:
        inner = s[1:-1].strip()
        if not inner:
            return []
        # One level: an item that is itself in brackets stays text (thousands of them would exhaust the stack).
        return [_parse_yaml_scalar(part, True) for part in inner.split(",")]
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except ValueError:
            return s[1:-1]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if s in {"~", "null", "Null", "NULL"}:
        return ""
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:  # more digits than int() converts (4300 unless changed): text, like any other non-number
            return s
    if re.fullmatch(r"-?\d+\.\d+", s):
        return float(s)
    return s


def _env_flag_on(raw: str) -> bool:
    """An .env flag as Keystone gets it. Compose cuts an inline " # comment" and one pair of quotes and puts true
    in place of an empty value; Keystone then takes 1, true, yes and on as on and everything else as off."""
    val = raw.strip()
    if val[:1] in ("'", '"') and val.find(val[0], 1) > 0:
        val = val[1 : val.find(val[0], 1)]
    else:
        val = val.split(" #", 1)[0]  # a blank and a hash, nothing else: a tab before it or a hash in front is value
    return val.strip().lower() in {"", "1", "true", "yes", "on"}


def _yaml_truthy(value: Any) -> bool:
    """bool() of a parsed scalar, with the unquoted no/off spellings that PyYAML loads as False."""
    if isinstance(value, str) and value in {"no", "No", "NO", "off", "Off", "OFF"}:
        return False
    return bool(value)


def _strip_inline_comment(raw_line_val: str) -> tuple[str, str]:
    """Split 'value   # comment' into ('value', '   # comment') respecting quotes."""
    in_q: str | None = None
    esc = False
    for idx, ch in enumerate(raw_line_val):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_q == '"':
            esc = True
            continue
        if ch in ('"', "'"):
            if in_q is None:
                in_q = ch
            elif in_q == ch:
                in_q = None
        elif ch == "#" and in_q is None and (idx == 0 or raw_line_val[idx - 1].isspace()):
            ws_start = idx
            while ws_start > 0 and raw_line_val[ws_start - 1] in (" ", "\t"):
                ws_start -= 1
            # After an empty value the blanks in front of the comment belong to the key ("key:   # note"). A writer
            # puts the new value in front of this suffix: without blanks the comment would become part of the value.
            return raw_line_val[:ws_start].strip(), raw_line_val[ws_start:] if ws_start else "  " + raw_line_val
    return raw_line_val.strip(), ""


class YamlConfigEditor:
    """Surgical, comment-preserving editor for Keystone's 2-level config.yaml."""

    def __init__(self, config_path: Path, fallback_template: Path | None = None) -> None:
        self.path = config_path
        if config_path.is_file():
            self.text = config_path.read_text(encoding="utf-8")
        elif fallback_template and fallback_template.is_file():
            self.text = fallback_template.read_text(encoding="utf-8")
        else:
            self.text = "state_dir: /state\nlog_level: INFO\n"

    def _section_bounds(self, section: str) -> tuple[int, int] | None:
        lines = self.text.splitlines()
        start = None
        for idx, line in enumerate(lines):
            if re.match(rf"^{re.escape(section)}:[ \t]*(?:#.*)?$", line):
                start = idx
                break
        if start is None:
            return None
        end = len(lines)
        for idx in range(start + 1, len(lines)):
            line = lines[idx]
            if line and not line[0].isspace() and not line.lstrip().startswith("#"):
                end = idx
                break
        return start, end

    def get(self, section: str, key: str, default: Any = None) -> Any:
        bounds = self._section_bounds(section)
        if bounds is None:
            return default
        lines = self.text.splitlines()
        pat = re.compile(rf"^  {re.escape(key)}:[ \t]*(.*)$")
        for idx in range(bounds[0] + 1, bounds[1]):
            m = pat.match(lines[idx])
            if m:
                val_str, _ = _strip_inline_comment(m.group(1))
                return _parse_yaml_scalar(val_str)
        return default

    def set(self, section: str, key: str, value: Any) -> None:
        val_fmt = _format_yaml_scalar(value)
        lines = self.text.splitlines()
        bounds = self._section_bounds(section)
        if bounds is None:
            if lines and lines[-1].strip():
                lines.append("")
            lines.append(f"{section}:")
            lines.append(f"  {key}: {val_fmt}")
            self.text = "\n".join(lines) + "\n"
            return

        pat_active = re.compile(rf"^(  {re.escape(key)}:[ \t]*)(.*)$")
        pat_commented = re.compile(rf"^  #[ \t]*{re.escape(key)}:[ \t]*(.*)$")
        for idx in range(bounds[0] + 1, bounds[1]):
            m = pat_active.match(lines[idx])
            if m:
                _, comment_suffix = _strip_inline_comment(m.group(2))
                lines[idx] = f"  {key}: {val_fmt}{comment_suffix}"
                self.text = "\n".join(lines) + "\n"
                return

        for idx in range(bounds[0] + 1, bounds[1]):
            m2 = pat_commented.match(lines[idx])
            if m2:
                _, comment_suffix = _strip_inline_comment(m2.group(1))
                lines[idx] = f"  {key}: {val_fmt}{comment_suffix}"
                self.text = "\n".join(lines) + "\n"
                return

        # Insert right after section header (before trailing blank lines)
        insert_at = bounds[0] + 1
        lines.insert(insert_at, f"  {key}: {val_fmt}")
        self.text = "\n".join(lines) + "\n"

    def get_search_translation_enabled(self) -> bool:
        bounds = self._section_bounds("search")
        if bounds is None:
            return False
        lines = self.text.splitlines()
        in_trans = False
        for idx in range(bounds[0] + 1, bounds[1]):
            line = lines[idx]
            if re.match(r"^  translation:[ \t]*(?:#.*)?$", line):
                in_trans = True
                continue
            if in_trans:
                if line.startswith("  ") and not line.startswith("    ") and not line.lstrip().startswith("#"):
                    break
                m = re.match(r"^    enabled:[ \t]*(.*)$", line)
                if m:
                    val, _ = _strip_inline_comment(m.group(1))
                    return _yaml_truthy(_parse_yaml_scalar(val))
        return False

    def set_search_translation_enabled(self, enabled: bool) -> None:
        val_fmt = "true" if enabled else "false"
        bounds = self._section_bounds("search")
        lines = self.text.splitlines()
        if bounds is None:
            lines.extend(["", "search:", "  language: en", "  translation:", f"    enabled: {val_fmt}"])
            self.text = "\n".join(lines) + "\n"
            return
        in_trans = False
        for idx in range(bounds[0] + 1, bounds[1]):
            line = lines[idx]
            if re.match(r"^  translation:[ \t]*(?:#.*)?$", line):
                in_trans = True
                continue
            if in_trans:
                if line.startswith("  ") and not line.startswith("    ") and not line.lstrip().startswith("#"):
                    lines.insert(idx, f"    enabled: {val_fmt}")
                    self.text = "\n".join(lines) + "\n"
                    return
                m = re.match(r"^    enabled:[ \t]*(.*)$", line)
                if m:
                    _, comment = _strip_inline_comment(m.group(1))
                    lines[idx] = f"    enabled: {val_fmt}{comment}"
                    self.text = "\n".join(lines) + "\n"
                    return
        lines.insert(bounds[1], f"    enabled: {val_fmt}")
        lines.insert(bounds[1], "  translation:")
        self.text = "\n".join(lines) + "\n"

    def get_vehicles(self) -> dict[str, str]:
        bounds = self._section_bounds("vehicles")
        if bounds is None:
            return {}
        out: dict[str, str] = {}
        lines = self.text.splitlines()
        for idx in range(bounds[0] + 1, bounds[1]):
            line = lines[idx]
            m = re.match(r"^  ([A-Za-z0-9_-]+|\"[^\"]+\"|'[^']+'):[ \t]*(.+)$", line)
            if m:
                raw_key = m.group(1)
                # A bare key is the plate as written: 007, 0123456 and NO are not numbers or booleans here.
                plate = (str(_parse_yaml_scalar(raw_key)) if raw_key[:1] in ('"', "'") else raw_key).strip().upper()
                val_raw, _ = _strip_inline_comment(m.group(2))
                desc = str(_parse_yaml_scalar(val_raw)).strip()
                if plate and desc:
                    out[plate] = desc
        return out

    def set_vehicles(self, vehicles: dict[str, str]) -> None:
        cleaned = {
            re.sub(r"[^A-Z0-9]", "", k.upper()): v.strip()
            for k, v in vehicles.items()
            if re.sub(r"[^A-Z0-9]", "", k.upper()) and v.strip()
        }
        lines = self.text.splitlines()
        bounds = self._section_bounds("vehicles")
        block: list[str] = []
        if cleaned:
            block.append("vehicles:")
            for plate, desc in sorted(cleaned.items()):
                block.append(f"  {json.dumps(plate)}: {json.dumps(desc, ensure_ascii=False)}")
        if bounds is not None:
            end = bounds[1]
            # Keep trailing blank separator clean
            lines[bounds[0] : end] = (block + [""]) if block else []
        elif block:
            if lines and lines[-1].strip():
                lines.append("")
            lines.extend(block)
        self.text = "\n".join(lines).rstrip() + "\n"

    def validate(self) -> None:
        try:
            import yaml  # type: ignore
        except ImportError:
            return
        try:
            parsed = yaml.safe_load(self.text)
        except Exception as exc:  # noqa: BLE001 - YAMLError, or what the parser makes of a number of 5000 digits
            raise ValueError(f"config.yaml is not valid YAML: {' '.join(str(exc).split()) or type(exc).__name__}") from None
        if not isinstance(parsed, dict):
            raise ValueError("Rendered config.yaml did not parse as a YAML mapping")

    def save(self) -> None:
        self.validate()
        _atomic_write_text(self.path, self.text, mode=0o640)


# ---------------------------------------------------------------------------
# Appliance Security & Metadata (/etc/keystone-appliance/appliance.json)
# ---------------------------------------------------------------------------

@dataclass
class ApplianceMeta:
    setup_completed: bool = False
    pin_enabled: bool = False
    pin_salt_hex: str = ""
    pin_hash_hex: str = ""
    pin_iterations: int = PIN_PBKDF2_ITERATIONS
    powerbtn_hold_seconds: float = 1.0
    ssh_enabled: bool = True
    web_lan_enabled: bool = False
    network_mode: str = "dhcp"
    network_iface: str = ""
    static_ip_cidr: str = ""
    static_gateway: str = ""
    static_dns: str = "1.1.1.1, 8.8.8.8"
    interview_portal_enabled: bool = True
    interview_summary_lang: str = "en"


def load_appliance_meta(paths: AppliancePaths) -> ApplianceMeta:
    if not paths.appliance_state_path.is_file():
        return ApplianceMeta()
    try:
        raw = json.loads(paths.appliance_state_path.read_text(encoding="utf-8"))
    except Exception:
        return ApplianceMeta()
    if not isinstance(raw, dict):
        return ApplianceMeta()
    allowed = set(ApplianceMeta.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in allowed}
    return ApplianceMeta(**filtered)


def save_appliance_meta(paths: AppliancePaths, meta: ApplianceMeta) -> None:
    _atomic_write_text(
        paths.appliance_state_path,
        json.dumps(asdict(meta), indent=2, sort_keys=True) + "\n",
        mode=0o600,
        preserve_owner=False,
    )


def set_admin_pin(meta: ApplianceMeta, pin: str) -> None:
    cleaned = pin.strip()
    if not re.fullmatch(r"\d{4,8}", cleaned):
        raise ValueError("Admin PIN must be 4 to 8 digits (0-9).")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", cleaned.encode("utf-8"), salt, PIN_PBKDF2_ITERATIONS)
    meta.pin_enabled = True
    meta.pin_salt_hex = salt.hex()
    meta.pin_hash_hex = digest.hex()
    meta.pin_iterations = PIN_PBKDF2_ITERATIONS


def clear_admin_pin(meta: ApplianceMeta) -> None:
    meta.pin_enabled = False
    meta.pin_salt_hex = ""
    meta.pin_hash_hex = ""


def verify_admin_pin(meta: ApplianceMeta, candidate_pin: str) -> bool:
    if not meta.pin_enabled or not meta.pin_salt_hex or not meta.pin_hash_hex:
        return True
    try:
        salt = bytes.fromhex(meta.pin_salt_hex)
        expected = bytes.fromhex(meta.pin_hash_hex)
    except ValueError:
        return False
    iters = max(50_000, int(meta.pin_iterations or PIN_PBKDF2_ITERATIONS))
    actual = hashlib.pbkdf2_hmac("sha256", candidate_pin.strip().encode("utf-8"), salt, iters)
    return hmac.compare_digest(actual, expected)


# ---------------------------------------------------------------------------
# Unified Appliance Settings Model (All 8 tty1 Configuration Tabs)
# ---------------------------------------------------------------------------

@dataclass
class ApplianceSettings:
    # 1. UniFi Protect & Devices
    controller_ip: str = "192.168.1.1"
    advertise_ip: str = ""
    trusted_peers: str = ""
    controller_api_key: str = ""
    device_enabled: bool = True
    device_hostname: str = "keystone"
    aiport_enabled: bool = True
    aiport_hostname: str = "keystone-aiport"
    aiport_restream_tls: bool = False
    aiport2_enabled: bool = False
    aiport2_ip: str = ""
    aiport2_hostname: str = "keystone-aiport-2"
    aiport2_parent_iface: str = ""
    aiport2_subnet: str = ""
    aiport2_gateway: str = ""

    # 2. Network & Firewall
    system_hostname: str = "keystone-ai"
    network_iface: str = ""
    network_mode: str = "dhcp"  # dhcp | static
    static_ip_cidr: str = ""
    static_gateway: str = ""
    static_dns: str = "1.1.1.1, 8.8.8.8"
    interview_portal_enabled: bool = True
    interview_summary_lang: str = "en"
    ssh_enabled: bool = True
    web_lan_enabled: bool = False

    # 3. GPUs & Acceleration
    gpu_pin_mode: str = "auto"  # auto | manual
    keystone_gpu_uuid: str = "all"
    whisper_gpu_uuid: str = "all"
    ollama_gpu_uuid: str = "all"
    aiport2_gpu_uuid: str = "all"
    ffmpeg_hwaccel: str = "auto"  # auto | none
    restart_on_gpu_loss: bool = True

    # 4. Detection, Faces, Plates & Audio
    detector_variant: str = "dfine_x"
    detect_fps: float = 2.0
    confidence_threshold: float = 0.55
    analyze_max_width: int = 960
    motion_crops: int = 2
    package_enabled: bool = True
    package_quantization: str = "x_fp16"
    package_clip_verify: bool = True
    faces_enabled: bool = True
    face_detector: str = "scrfd_10g"
    face_det_size: int = 1024
    face_recognizer: str = "w600k_r50"
    face_min_similarity: float = 0.45
    enhance_enabled: bool = True
    lpr_enabled: bool = True
    lpr_detector: str = "yolox_s"
    lpr_ocr_model: str = "cct_s_v2"
    lpr_plate_format: str = "us"  # us | de | us,de
    vehicles_spec: str = ""  # comma/semicolon list e.g. ABC1234=Alice Sedan; XYZ999=Delivery Van
    audio_vad_enabled: bool = True
    audio_alarms_enabled: bool = True
    audio_alarms_threshold: float = 0.35

    # 5. Whisper STT, Vision-LLM & Semantic Search
    stt_profile: str = "openai_large_v3"  # openai_large_v3 | openai_turbo | onnx_base | disabled
    stt_language: str = ""  # "" = auto
    whisper_compute_type: str = "auto"  # auto | float16 | int8_float16 (stored as WHISPER_COMPUTE_PIN)
    vision_provider: str = "disabled"  # disabled | ollama | openai-compatible
    vision_model: str = "qwen3.5:9b"
    vision_base_url: str = "http://127.0.0.1:11434"
    vision_api_key: str = ""
    vision_language: str = ""
    clip_quantization: str = "fp16"  # fp16 | fp32
    retroactive_processing: bool = True
    search_language: str = "en"
    interview_portal_enabled: bool = True
    interview_summary_lang: str = "en"

    # 8. Security & Power Button
    setup_completed: bool = False
    pin_enabled: bool = False
    powerbtn_hold_seconds: float = 1.0


def _vehicles_dict_to_spec(vehicles: dict[str, str]) -> str:
    return "; ".join(f"{k}={v}" for k, v in sorted(vehicles.items()))


def _vehicles_spec_to_dict(spec: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not spec.strip():
        return out
    for item in re.split(r"[;\n]+", spec):
        part = item.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Vehicle mapping '{part}' must use PLATE=Description format")
        plate, _, desc = part.partition("=")
        clean_p = re.sub(r"[^A-Z0-9]", "", plate.upper())
        if not clean_p or not desc.strip():
            raise ValueError(f"Invalid vehicle entry '{part}'")
        out[clean_p] = desc.strip()
    return out


def load_all_settings(paths: AppliancePaths) -> ApplianceSettings:
    env = read_env_map(paths.env_path)
    yml = YamlConfigEditor(paths.config_path, fallback_template=paths.default_config_path)
    meta = load_appliance_meta(paths)

    def number(section: str, key: str, default: Any) -> Any:
        # Keystone reads an empty value ("detect_fps:") as its default. Raising here would keep tty1 from starting
        # on a config.yaml that a restore or an editor left with one odd number.
        try:
            value = type(default)(yml.get(section, key, default))
        except (TypeError, ValueError, OverflowError):
            return default
        return value if abs(value) < float("inf") else default  # float() of 5000 digits is inf, and raises nothing

    try:
        hold_seconds = float(meta.powerbtn_hold_seconds or 1.0)
    except (TypeError, ValueError, OverflowError):
        hold_seconds = 1.0  # text in appliance.json: keystone-powerbtn falls back to its default as well

    stt_enabled = _yaml_truthy(yml.get("stt", "enabled", True))
    stt_backend = str(yml.get("stt", "backend", "openai"))
    stt_model = str(yml.get("stt", "model", "Systran/faster-whisper-large-v3"))
    if not stt_enabled:
        stt_prof = "disabled"
    elif stt_backend == "openai" and "turbo" in stt_model:
        stt_prof = "openai_turbo"
    elif stt_backend == "openai":
        stt_prof = "openai_large_v3"
    else:
        stt_prof = "onnx_base"

    p_formats = yml.get("lpr", "plate_formats", ["us"])
    if isinstance(p_formats, list):
        pf_str = ",".join(str(x) for x in p_formats) or "us"
    else:
        pf_str = str(p_formats or "us")

    web_bind = str(yml.get("web", "bind_host", "127.0.0.1"))
    sys_host = "keystone-ai"
    etc_hostname = paths.root_prefix / "etc/hostname"
    if etc_hostname.is_file():
        try:
            # Whatever the file holds: a byte that is no UTF-8 shows as a name the form refuses, and a save replaces it.
            sys_host = etc_hostname.read_text(encoding="utf-8", errors="replace").strip() or socket.gethostname()
        except OSError:
            sys_host = socket.gethostname()
    else:
        sys_host = socket.gethostname()

    ctrl_ip = env.get("KEYSTONE_CONTROLLER_IP") or str(yml.get("controller", "host", "192.168.1.1"))

    whisper_pin = env.get("WHISPER_COMPUTE_PIN") or "auto"
    if "WHISPER_COMPUTE_PIN" not in env and env.get("KEYSTONE_GPU_PIN_MODE", "auto").strip().lower() == "manual":
        # .env from before the pin existed: under manual GPU pins nothing rewrote WHISPER_COMPUTE_TYPE, so it
        # may be the operator's own choice. Show what is in effect, so that the first save keeps it.
        if env.get("WHISPER_COMPUTE_TYPE") in {"float16", "int8_float16"}:
            whisper_pin = env["WHISPER_COMPUTE_TYPE"]

    return ApplianceSettings(
        controller_ip=ctrl_ip,
        advertise_ip=pinned_advertise_ip(env),
        trusted_peers=env.get("KEYSTONE_CONTROLLER_TRUSTED_PEERS", ""),
        controller_api_key=env.get("KEYSTONE_CONTROLLER_API_KEY", ""),
        # As Keystone reads it: on only for 1/true/yes/on. Compose fills a missing or empty value with true.
        device_enabled=_env_flag_on(env.get("KEYSTONE_DEVICE_ENABLED", "")),
        device_hostname=str(yml.get("device", "hostname", "keystone")),
        aiport_enabled=_yaml_truthy(yml.get("aiport", "enabled", True)),
        aiport_hostname=str(yml.get("aiport", "hostname", "keystone-aiport")),
        aiport_restream_tls=_yaml_truthy(yml.get("aiport", "restream_tls", False)),
        aiport2_enabled=env.get("KEYSTONE_AIPORT2_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"},
        aiport2_ip=env.get("KEYSTONE_AIPORT_IP", ""),
        aiport2_hostname=env.get("KEYSTONE_AIPORT_HOSTNAME", "") or "keystone-aiport-2",
        aiport2_parent_iface=env.get("KEYSTONE_AIPORT_PARENT_IFACE", ""),
        aiport2_subnet=env.get("KEYSTONE_AIPORT_SUBNET", ""),
        aiport2_gateway=env.get("KEYSTONE_AIPORT_GATEWAY", ""),
        system_hostname=sys_host,
        # str(): appliance.json edited by hand may hold a number or a list where text belongs
        network_iface=str(meta.network_iface or ""),
        network_mode=str(meta.network_mode or "dhcp"),
        static_ip_cidr=str(meta.static_ip_cidr or ""),
        static_gateway=str(meta.static_gateway or ""),
        static_dns=str(meta.static_dns or "1.1.1.1, 8.8.8.8"),
        ssh_enabled=meta.ssh_enabled,
        web_lan_enabled=(web_bind == "0.0.0.0") or meta.web_lan_enabled,
        # gpu-autoconfig runs every value other than "manual" as auto; show what is in effect.
        gpu_pin_mode="manual" if env.get("KEYSTONE_GPU_PIN_MODE", "auto").strip().lower() == "manual" else "auto",
        keystone_gpu_uuid=env.get("KEYSTONE_VISIBLE_DEVICES", "all"),
        whisper_gpu_uuid=env.get("WHISPER_VISIBLE_DEVICES", "all"),
        ollama_gpu_uuid=env.get("OLLAMA_VISIBLE_DEVICES", "all"),
        aiport2_gpu_uuid=env.get("AIPORT2_VISIBLE_DEVICES", "") or env.get("KEYSTONE_VISIBLE_DEVICES", "all"),
        ffmpeg_hwaccel=str(yml.get("acceleration", "ffmpeg_hwaccel", "auto")),
        restart_on_gpu_loss=_yaml_truthy(yml.get("acceleration", "restart_on_gpu_loss", True)),
        detector_variant=str(yml.get("aiport", "detector_variant", "dfine_x")),
        detect_fps=number("aiport", "detect_fps", 2.0),
        confidence_threshold=number("aiport", "confidence_threshold", 0.55),
        analyze_max_width=number("aiport", "analyze_max_width", 960),
        motion_crops=number("aiport", "motion_crops", 2),
        package_enabled=_yaml_truthy(yml.get("aiport", "package_enabled", True)),
        package_quantization=str(yml.get("aiport", "package_quantization", "x_fp16")),
        package_clip_verify=_yaml_truthy(yml.get("aiport", "package_clip_verify", True)),
        faces_enabled=_yaml_truthy(yml.get("faces", "enabled", True)),
        face_detector=str(yml.get("faces", "detector", "scrfd_10g")),
        face_det_size=number("faces", "det_size", 1024),
        face_recognizer=str(yml.get("faces", "recognizer", "w600k_r50")),
        face_min_similarity=number("faces", "min_similarity", 0.45),
        enhance_enabled=_yaml_truthy(yml.get("enhance", "enabled", True)),
        lpr_enabled=_yaml_truthy(yml.get("lpr", "enabled", True)),
        lpr_detector=str(yml.get("lpr", "detector", "yolox_s")),
        lpr_ocr_model=str(yml.get("lpr", "ocr_model", "cct_s_v2")),
        lpr_plate_format=pf_str,
        vehicles_spec=_vehicles_dict_to_spec(yml.get_vehicles()),
        audio_vad_enabled=_yaml_truthy(yml.get("aiport", "audio_vad_enabled", True)),
        audio_alarms_enabled=_yaml_truthy(yml.get("aiport", "audio_alarms_enabled", True)),
        audio_alarms_threshold=number("aiport", "audio_alarms_threshold", 0.35),
        stt_profile=stt_prof,
        stt_language=str(yml.get("stt", "language", "")),
        whisper_compute_type=whisper_pin,
        vision_provider=str(yml.get("vision", "provider", "disabled")),
        vision_model=str(yml.get("vision", "model", "qwen3.5:9b")),
        vision_base_url=str(yml.get("vision", "base_url", "http://127.0.0.1:11434")),
        vision_api_key=env.get("KEYSTONE_VISION_API_KEY", ""),
        vision_language=str(yml.get("vision", "language", "")),
        clip_quantization=str(yml.get("embeddings", "quantization", "fp16")),
        retroactive_processing=_yaml_truthy(yml.get("embeddings", "retroactive_processing", True)),
        search_language=str(yml.get("search", "language", "en")),
        interview_portal_enabled=bool(meta.interview_portal_enabled),
        interview_summary_lang=(
            str(meta.interview_summary_lang)
            if str(meta.interview_summary_lang) in ("en", "bilingual", "zh-HK")
            else "en"
        ),
        setup_completed=meta.setup_completed,
        pin_enabled=meta.pin_enabled,
        # A value saved under the old 0.3-3.5 range is shown as what keystone-powerbtn really uses (it clamps
        # the same way), so that it does not fail validation before the operator has changed anything.
        powerbtn_hold_seconds=min(2.0, max(0.3, hold_seconds)),
    )


def validate_settings(
    s: ApplianceSettings, *, check_network: bool = True, env: dict[str, str] | None = None
) -> list[str]:
    """Reasons to refuse these settings. check_network=False is for a save that leaves the network alone: what is
    configured there now need not be something this console would set, and must not block the other settings.
    env: what .env holds now. An API key that is still the one there is not judged: a save leaves its line alone."""
    errs: list[str] = []
    try:
        ipaddress.IPv4Address(s.controller_ip.strip())
    except ValueError:
        errs.append(f"Invalid UniFi Protect IPv4 address: '{s.controller_ip}'")

    if s.advertise_ip.strip():
        try:
            ipaddress.IPv4Address(s.advertise_ip.strip())
        except ValueError:
            errs.append(f"Invalid Advertise IPv4 address: '{s.advertise_ip}'")

    if s.trusted_peers.strip():
        for tok in [p.strip() for p in s.trusted_peers.split(",") if p.strip()]:
            # Same rule as keystone.peer_networks, which Keystone and the keystone-postgres entrypoint both
            # enforce at startup: numeric prefix, no zone id, no /0, no IPv4-mapped network of /96 or wider.
            try:
                if not re.fullmatch(r"[0-9a-fA-F:.]+(?:/[0-9]{1,3})?", tok):
                    raise ValueError(tok)
                net = ipaddress.ip_network(tok, strict=False)
                mapped = getattr(ipaddress.ip_address(tok.partition("/")[0]), "ipv4_mapped", None)
                if mapped is not None and net.prefixlen <= 96:
                    raise ValueError(tok)
            except ValueError:
                errs.append(f"Invalid trusted peer IP/CIDR: '{tok}'")
                continue
            if net.prefixlen == 0:
                errs.append(f"Trusted peer '{tok}' must not be a /0 wildcard network")

    if check_network and s.network_mode not in {"dhcp", "static"}:
        errs.append("Network mode must be 'dhcp' or 'static'")
    elif check_network and s.network_mode == "static":
        errs.extend(netlib.validate_request(_network_request(s)))  # the rule the apply step refuses by

    # /etc/hostname may hold a dotted name; Linux limits the whole hostname to 64 characters.
    label = r"[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    if not re.fullmatch(rf"(?=.{{1,64}}$){label}([.]{label})*", s.system_hostname.strip()):
        errs.append(f"Invalid system hostname: '{s.system_hostname}'")

    for label, secret, name in (
        ("Protect API key", s.controller_api_key, "KEYSTONE_CONTROLLER_API_KEY"),
        ("Vision API key", s.vision_api_key, "KEYSTONE_VISION_API_KEY"),
    ):
        if env is not None and secret.strip() == env.get(name):
            continue  # not retyped: its line stays as a hand wrote it, in quotes or with a comment after the key
        # .env holds them unquoted: Compose would expand $NAME, cut at a blank before # and read quotes and
        # backslashes its own way, where read_env_map takes the line as it is.
        if re.search(r"""[\s$'"\\]""", secret.strip()) or not secret.strip().isprintable():
            errs.append(f"{label} must not contain spaces, quotes, $ or \\: .env cannot hold them unchanged")
    if not s.device_enabled and not s.aiport_enabled and not s.aiport2_enabled:
        errs.append("Enable at least one of Virtual AI Key or Virtual AI Port")
    if s.aiport2_enabled:
        ap2_ip_str = s.aiport2_ip.strip()
        ap2_ip_obj: ipaddress.IPv4Address | None = None
        try:
            ap2_ip_obj = ipaddress.IPv4Address(ap2_ip_str)
            if ap2_ip_obj.is_loopback or ap2_ip_obj.is_unspecified or ap2_ip_obj.is_multicast:
                errs.append(f"2nd AI Port IPv4 must be a unicast LAN address (got '{s.aiport2_ip}')")
        except ValueError:
            errs.append(f"2nd Virtual AI Port requires a dedicated LAN IPv4 address (got '{s.aiport2_ip}')")
        if ap2_ip_obj is not None:
            if ap2_ip_str == s.controller_ip.strip():
                errs.append("2nd AI Port IPv4 must differ from the UniFi Protect Console IPv4")
            if s.advertise_ip.strip() and ap2_ip_str == s.advertise_ip.strip():
                errs.append("2nd AI Port IPv4 must differ from the primary Appliance Advertise IPv4")
        ap2_host = s.aiport2_hostname.strip() or "keystone-aiport-2"
        host_label = r"[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
        if not re.fullmatch(rf"(?=.{{1,64}}$){host_label}([.]{host_label})*", ap2_host):
            errs.append(f"Invalid 2nd AI Port hostname: '{s.aiport2_hostname}'")
        if s.aiport2_parent_iface.strip() and not re.fullmatch(r"[A-Za-z0-9_.:-]{1,15}", s.aiport2_parent_iface.strip()):
            errs.append(f"Invalid 2nd AI Port parent NIC: '{s.aiport2_parent_iface}'")
        if s.aiport2_subnet.strip():
            try:
                ap2_net = ipaddress.IPv4Network(s.aiport2_subnet.strip(), strict=False)
                if ap2_net.prefixlen < 8 or ap2_net.prefixlen > 30:
                    errs.append(f"2nd AI Port subnet prefix must be /8../30 (got '{s.aiport2_subnet}')")
                elif ap2_ip_obj is not None and ap2_ip_obj not in ap2_net:
                    errs.append(f"2nd AI Port IPv4 '{ap2_ip_str}' is not inside subnet '{ap2_net}'")
            except ValueError:
                errs.append(f"Invalid 2nd AI Port IPv4 CIDR subnet: '{s.aiport2_subnet}'")
        if s.aiport2_gateway.strip():
            try:
                ipaddress.IPv4Address(s.aiport2_gateway.strip())
            except ValueError:
                errs.append(f"Invalid 2nd AI Port gateway IPv4: '{s.aiport2_gateway}'")
    if s.gpu_pin_mode.strip().lower() not in {"auto", "manual"}:
        errs.append("GPU pin mode must be 'auto' or 'manual'")
    # Keystone lower-cases this value and treats an empty one as auto.
    if (s.ffmpeg_hwaccel or "auto").strip().lower() not in {"none", "auto", "vaapi", "videotoolbox"}:
        errs.append("FFmpeg hwaccel must be one of none, auto, vaapi, videotoolbox")

    if s.detector_variant not in DETECTOR_VARIANTS:
        errs.append(f"Detector variant must be one of {DETECTOR_VARIANTS}")
    if not (0.2 <= float(s.detect_fps) <= 10.0):
        errs.append("Detect FPS must be between 0.2 and 10.0")
    if not (0.20 <= float(s.confidence_threshold) <= 0.95):
        errs.append("Object confidence threshold must be between 0.20 and 0.95")
    if not (320 <= int(s.analyze_max_width) <= 3840):
        errs.append("Analyze max width must be between 320 and 3840")
    if not (0 <= int(s.motion_crops) <= 4):
        errs.append("Motion crops must be 0..4")
    if s.package_quantization not in PACKAGE_VARIANTS:
        errs.append(f"Package model must be one of {PACKAGE_VARIANTS}")
    if s.face_detector not in FACE_DETECTORS:
        errs.append(f"Face detector must be one of {FACE_DETECTORS}")
    if int(s.face_det_size) not in {320, 640, 800, 1024, 1280}:
        errs.append("Face det_size must be one of 320, 640, 800, 1024, 1280")
    if s.face_detector == "yunet" and int(s.face_det_size) != 640:
        errs.append("YuNet face detector requires Face det_size 640")
    if s.face_recognizer not in FACE_RECOGNIZERS:
        errs.append(f"Face recognizer must be one of {FACE_RECOGNIZERS}")
    if not (0.25 <= float(s.face_min_similarity) <= 0.85):
        errs.append("Face min_similarity must be between 0.25 and 0.85")
    # Keystone folds case and '-' to '_' in the LPR model names and uses its default for an empty one.
    if s.lpr_detector and s.lpr_detector.strip().lower().replace("-", "_") not in LPR_DETECTORS:
        errs.append(f"LPR plate detector must be one of {LPR_DETECTORS}")
    if s.lpr_ocr_model and s.lpr_ocr_model.strip().lower().replace("-", "_") not in LPR_OCR_MODELS:
        errs.append(f"LPR OCR model must be one of {LPR_OCR_MODELS}")
    if not (0.10 <= float(s.audio_alarms_threshold) <= 0.90):
        errs.append("Audio alarm threshold must be between 0.10 and 0.90")
    if s.stt_profile not in {k for k, _ in STT_PROFILES}:
        errs.append(f"STT profile must be one of {tuple(k for k, _ in STT_PROFILES)}")
    if s.whisper_compute_type not in {"auto", "float16", "int8_float16"}:
        errs.append("Whisper GPU precision must be auto, float16, or int8_float16")
    if s.vision_provider not in VISION_PROVIDERS:
        errs.append(f"Vision provider must be one of {VISION_PROVIDERS}")
    if s.clip_quantization not in {"fp16", "fp32", "int8"}:
        errs.append("CLIP quantization must be fp16, fp32, or int8")
    if s.search_language not in SEARCH_LANGUAGES:
        errs.append(f"Search language must be one of {SEARCH_LANGUAGES}")
    if not (0.3 <= float(s.powerbtn_hold_seconds) <= 2.0):
        errs.append("Power button hold duration must be between 0.3s and 2.0s")

    try:
        _vehicles_spec_to_dict(s.vehicles_spec)
    except ValueError as exc:
        errs.append(str(exc))

    return errs


_PG_HBA_PROTECT_RULE = re.compile(r"^hostssl\s+unifi-protect\s+unifi-protect\s+\S+\s+scram-sha-256$")
_PG_HBA_REJECT_RULE = re.compile(r"^host\s+all\s+all\s+\S+\s+reject$")


def sync_postgres_protect_access(paths: AppliancePaths, controller_ip: str, trusted_peers: str = "") -> bool:
    """Allow the current Protect console (and trusted peers) into an already-initialized search database.

    The keystone-postgres image renders pgdata/pg_hba.conf from KEYSTONE_CONTROLLER_IP only while it
    initializes an empty data directory. The installer starts the stack on the 192.168.1.1 placeholder
    before the first-boot wizard runs, so without this rewrite a console at any other address is rejected
    on :5432 for good. Returns True when the file was changed.
    """
    hba_path = paths.keystone_dir / "pgdata" / "pg_hba.conf"
    try:
        lines = hba_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return False  # Not initialized yet (initdb will render it from .env) or not readable by this user

    def _networks(spec: str) -> list[str]:
        # Same normalization as the image's init script and keystone.peer_networks: bare address -> /32
        # or /128, IPv4-mapped IPv6 -> IPv4 (pg_hba matches by address family), and never a /0 wildcard.
        found: list[str] = []
        for tok in spec.split(","):
            try:
                net = ipaddress.ip_network(tok.strip(), strict=False)
                typed = ipaddress.ip_address(tok.strip().partition("/")[0])
            except ValueError:
                continue
            mapped = getattr(typed, "ipv4_mapped", None)  # the address as typed: ::ffff:10.0.0.1/64 masks to ::/64
            if mapped is not None:
                if net.prefixlen <= 96:
                    continue
                net = ipaddress.IPv4Network((mapped, net.prefixlen - 96), strict=False)
            if net.prefixlen and str(net) not in found:
                found.append(str(net))
        return found

    controller_sources = _networks(controller_ip)
    if not controller_sources:
        return False  # Never drop the existing console rule without a valid replacement
    sources = controller_sources + [net for net in _networks(trusted_peers) if net not in controller_sources]

    rules = [f"hostssl unifi-protect   unifi-protect   {src:<23} scram-sha-256" for src in sources]
    kept = [ln for ln in lines if not _PG_HBA_PROTECT_RULE.match(ln.strip())]
    # Rules are matched top-down, so the allow lines must stay ahead of the catch-all rejects.
    insert_at = next((idx for idx, ln in enumerate(kept) if _PG_HBA_REJECT_RULE.match(ln.strip())), len(kept))
    updated = kept[:insert_at] + rules + kept[insert_at:]
    if updated == lines:
        return False
    _atomic_write_text(hba_path, "\n".join(updated) + "\n")

    docker_bin = shutil.which("docker")
    if paths.root_prefix == Path("/") and docker_bin:
        # PostgreSQL rereads pg_hba.conf only on SIGHUP or restart. Harmless while the container is down.
        try:
            subprocess.run(
                [docker_bin, "kill", "--signal=HUP", "keystone-postgres"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=15,
                start_new_session=True,  # as in _run
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return True


# ---------------------------------------------------------------------------
# Reconcile: make the search database follow this unit's .env (admin key + Protect access rule)
# ---------------------------------------------------------------------------

_PG_CONTAINER = "keystone-postgres"
_PG_ADMIN_KEY = "KEYSTONE_PG_ADMIN_PASSWORD"
# Characters read identically by read_env_map and by Compose, and that need no SASLprep for SCRAM.
_PG_ADMIN_KEY_OK = re.compile(r"[A-Za-z0-9._~+=@%^,:/-]{1,128}")
_PG_READ_ADMIN_SQL = "SELECT rolname || '|' || coalesce(rolpassword, '') FROM pg_authid WHERE rolname = 'postgres';\n"
_SCRAM_VERIFIER = re.compile(
    r"SCRAM-SHA-256\$(\d{1,7}):([A-Za-z0-9+/]{1,88}={0,2})\$([A-Za-z0-9+/]{43}=):([A-Za-z0-9+/]{43}=)"
)

RECONCILE_CHECKS = ("protect_access", "db_admin")
# ok: nothing to do. repaired: changed just now. waiting: no database yet. deferred: retried at the next start,
# reload or restore. failed: needs the operator.
RECONCILE_STATES = ("ok", "repaired", "waiting", "deferred", "failed")
_RECONCILE_SETTLED_STATES = ("ok", "repaired")  # anything else, also a state this version does not know, is looked at again

_MSG_DB_OK = "Database key matches this unit."
_MSG_DB_WAITING = "Database not created yet. It is created with this unit's key at first start."
_MSG_DB_NOT_RUNNING = "DATABASE IS NOT RUNNING - ITS KEY IS CHECKED AUTOMATICALLY WHEN IT STARTS"
_MSG_DB_STARTING = "DATABASE IS STILL STARTING - ITS KEY IS CHECKED AUTOMATICALLY AT THE NEXT START OR RELOAD"
_MSG_DB_REPAIRED = "DATABASE KEY RE-MATCHED TO THIS UNIT (database came from another unit or .env was edited)"
_MSG_DB_SOCKET = "DATABASE KEY COULD NOT BE CHECKED (local socket refused) - see journalctl -u keystone"
_MSG_DB_NO_ROLE = "DATABASE KEY COULD NOT BE CHECKED (no postgres role) - see journalctl -u keystone"
_MSG_DB_UNREADABLE = "DATABASE KEY COULD NOT BE CHECKED (pgdata not readable) - see journalctl -u keystone"
_MSG_DB_CHARS = (
    "DATABASE KEY IN .env USES CHARACTERS THE APPLIANCE CANNOT APPLY - USE LETTERS AND DIGITS ONLY, THEN RELOAD"
)
_MSG_DB_DUPLICATE = "DATABASE KEY IS SET TWICE IN .env WITH DIFFERENT VALUES - KEEP ONE LINE, THEN RELOAD"
_MSG_DB_REFUSED = "DATABASE REFUSED THE NEW KEY - see journalctl -u keystone"
_MSG_DB_UNCONFIRMED = "DATABASE KEY CHANGE COULD NOT BE CONFIRMED - IT IS CHECKED AGAIN AT THE NEXT START OR RELOAD"
_MSG_HBA_WAITING = "Database not created yet. Its access rule is written from .env at first start."
_MSG_HBA_NOT_RENDERED = "Database access file is not complete yet. It is checked again at the next start or reload."
_MSG_HBA_UNREADABLE = "DATABASE ACCESS RULE COULD NOT BE CHECKED (pg_hba.conf not readable) - see journalctl -u keystone"
_MSG_HBA_UNWRITABLE = "DATABASE ACCESS RULE COULD NOT BE WRITTEN - see journalctl -u keystone"
_MSG_HBA_BAD_CONSOLE = "PROTECT CONSOLE ADDRESS IN .env IS NOT VALID - DATABASE ACCESS RULE LEFT UNCHANGED"
_MSG_LOCKED = "Another database check is running."
_MSG_NEEDS_ROOT = "reconcile needs root and docker; nothing was changed"


def _scram_keys(password: str, salt: bytes, iterations: int) -> tuple[bytes, bytes]:
    """(StoredKey, ServerKey) of RFC 5802 / RFC 7677 for an ASCII password."""
    salted = hashlib.pbkdf2_hmac("sha256", password.encode("ascii"), salt, iterations)
    stored = hashlib.sha256(hmac.digest(salted, b"Client Key", "sha256")).digest()
    return stored, hmac.digest(salted, b"Server Key", "sha256")


def _scram_build_verifier(password: str, salt: bytes | None = None, iterations: int = 4096) -> str:
    """The text PostgreSQL keeps in pg_authid.rolpassword for this password, built here so the clear text stays here."""
    salt = secrets.token_bytes(16) if salt is None else salt
    stored, server = _scram_keys(password, salt, iterations)
    salt_b64, stored_b64, server_b64 = (base64.b64encode(raw).decode("ascii") for raw in (salt, stored, server))
    return f"SCRAM-SHA-256${iterations}:{salt_b64}${stored_b64}:{server_b64}"


def _scram_matches(password: str, verifier: str) -> bool:
    """True when `password` is the one behind a stored SCRAM-SHA-256 verifier. NULL, md5 or odd text never matches."""
    m = _SCRAM_VERIFIER.fullmatch(verifier or "")
    if not m or not password.isascii():
        return False
    try:
        iterations = int(m.group(1))
        salt = base64.b64decode(m.group(2), validate=True)
        want = base64.b64decode(m.group(3), validate=True)
    except ValueError:
        return False
    if iterations < 1:
        return False
    stored, _ = _scram_keys(password, salt, iterations)
    return hmac.compare_digest(stored, want)


def _env_key_values(env_path: Path, key: str) -> list[str]:
    """Every value `key` is given in .env, in file order, parsed as read_env_map parses it."""
    found: list[str] = []
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.lstrip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        if k.strip() != key:
            continue
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        found.append(val)
    return found


def reconcile_status_path(paths: AppliancePaths) -> Path:
    return paths.appliance_state_path.parent / RECONCILE_STATUS_NAME


def load_reconcile_status(paths: AppliancePaths) -> dict[str, Any]:
    """The last recorded reconcile result ({"updated": str, "checks": {name: {"state", "message"}}}), or {}."""
    try:
        raw = json.loads(reconcile_status_path(paths).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or not isinstance(raw.get("checks"), dict):
        return {}
    return raw


def _reconcile_is_pending(status: dict[str, Any]) -> bool:
    checks = status.get("checks")
    if not isinstance(checks, dict) or any(name not in checks for name in RECONCILE_CHECKS):
        return True  # never ran, or not readable: find out
    return any(
        not isinstance(chk, dict) or chk.get("state") not in _RECONCILE_SETTLED_STATES for chk in checks.values()
    )


def _reconcile_report(checks: dict[str, tuple[str, str]], *, ran: bool) -> dict[str, Any]:
    return {
        "updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "checks": {name: {"state": state, "message": message} for name, (state, message) in checks.items()},
        "ran": ran,
    }


def _record_reconcile_status(paths: AppliancePaths, report: dict[str, Any]) -> dict[str, Any]:
    """Write reconcile-status.json (0600, no secrets) for tty1 and --if-pending; hand the report back."""
    status = {"updated": report["updated"], "checks": report["checks"]}
    try:
        _atomic_write_text(
            reconcile_status_path(paths), json.dumps(status, indent=2, sort_keys=True) + "\n", mode=0o600, preserve_owner=False
        )
    except OSError:
        pass  # the caller still gets the result; the next run records it
    return report


def _psql_local(paths: AppliancePaths, sql: str) -> CmdResult:
    """Run SQL as the postgres superuser over the database container's password-free local socket."""
    return _run(
        paths,
        ["docker", "exec", "-i", "-u", "postgres", _PG_CONTAINER, "psql", "-X", "-At", "-v", "ON_ERROR_STOP=1",
         "-U", "postgres", "-d", "postgres"],
        20,
        sql,
    )


def _stored_admin_verifier(psql_out: str) -> str | None:
    for line in psql_out.splitlines():
        name, sep, value = line.partition("|")
        if sep and name == "postgres":
            return value.strip()
    return None


def _reconcile_protect_access(paths: AppliancePaths, env: dict[str, str]) -> tuple[str, str]:
    controller_ip = env.get("KEYSTONE_CONTROLLER_IP", "")
    hba_path = paths.keystone_dir / "pgdata" / "pg_hba.conf"
    try:
        hba_lines = hba_path.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, NotADirectoryError):
        return "waiting", _MSG_HBA_WAITING
    except (OSError, UnicodeDecodeError):
        return "failed", _MSG_HBA_UNREADABLE
    if not any(_PG_HBA_REJECT_RULE.match(ln.strip()) for ln in hba_lines):
        # The image writes its two reject lines last. Until they are there the file is initdb's own, about to be
        # replaced; a rewrite landing after the image's would leave that wide-open default in place.
        return "waiting", _MSG_HBA_NOT_RENDERED
    console_ok = False
    for tok in controller_ip.split(","):
        try:
            net = ipaddress.ip_network(tok.strip(), strict=False)
            typed = ipaddress.ip_address(tok.strip().partition("/")[0])
        except ValueError:
            continue
        # As sync_postgres_protect_access judges it: an IPv4-mapped address with a prefix of 96 or less gives no rule.
        console_ok = console_ok or net.prefixlen > (96 if getattr(typed, "ipv4_mapped", None) is not None else 0)
    if not console_ok:
        return "failed", _MSG_HBA_BAD_CONSOLE
    try:
        changed = sync_postgres_protect_access(paths, controller_ip, env.get("KEYSTONE_CONTROLLER_TRUSTED_PEERS", ""))
    except OSError:
        return "failed", _MSG_HBA_UNWRITABLE
    shown = re.sub(r"[^0-9A-Fa-f.:/, ]", "", controller_ip)[:64]
    if changed:
        return "repaired", f"DATABASE ACCESS RULE UPDATED FOR PROTECT CONSOLE {shown}"
    return "ok", f"Database access rule matches Protect console {shown}."


def _reconcile_db_admin(paths: AppliancePaths, wait_seconds: float) -> tuple[str, str]:
    try:
        initialised = (paths.keystone_dir / "pgdata" / "PG_VERSION").stat().st_size > 0
    except (FileNotFoundError, NotADirectoryError):
        initialised = False
    except OSError:
        return "failed", _MSG_DB_UNREADABLE
    if not initialised:
        return "waiting", _MSG_DB_WAITING  # the image creates the database with exactly the key in .env

    running = _run(paths, ["docker", "inspect", "-f", "{{.State.Running}}", _PG_CONTAINER], 10)
    if running.rc != 0 or running.out.strip() != "true":
        return "deferred", _MSG_DB_NOT_RUNNING
    # TCP on purpose: the image's first-start temporary server listens on the socket only.
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    while _run(paths, ["docker", "exec", _PG_CONTAINER, "pg_isready", "-q", "-h", "127.0.0.1", "-p", "5432"], 10).rc != 0:
        left = deadline - time.monotonic()
        if left <= 0:
            return "deferred", _MSG_DB_STARTING
        time.sleep(min(2.0, left))

    values = _env_key_values(paths.env_path, _PG_ADMIN_KEY)
    if len(set(values)) > 1:
        return "failed", _MSG_DB_DUPLICATE  # which line Compose takes is not something to guess at
    key = values[-1] if values else ""
    if not _PG_ADMIN_KEY_OK.fullmatch(key):
        return "failed", _MSG_DB_CHARS

    read = _psql_local(paths, _PG_READ_ADMIN_SQL)
    if read.rc != 0:
        return "failed", _MSG_DB_SOCKET
    stored = _stored_admin_verifier(read.out)
    if stored is None:
        return "failed", _MSG_DB_NO_ROLE
    if _scram_matches(key, stored):
        return "ok", _MSG_DB_OK
    # Only the verifier travels: the clear key is never in an argv, in SQL or in the server log.
    verifier = _scram_build_verifier(key)
    wrote = _psql_local(paths, f"ALTER ROLE postgres PASSWORD '{verifier}';\n")
    back = _psql_local(paths, _PG_READ_ADMIN_SQL)
    if back.rc == 0 and _stored_admin_verifier(back.out) == verifier:
        return "repaired", _MSG_DB_REPAIRED  # the salt is new, so this is the change just made, even if its client timed out
    if wrote.rc == 124 or (wrote.rc == 0 and back.rc != 0):
        return "deferred", _MSG_DB_UNCONFIRMED  # an answer was lost, which is not a refusal: the next run finds out
    return "failed", _MSG_DB_REFUSED


def _reconcile_locked(paths: AppliancePaths, wait_seconds: float) -> dict[str, Any]:
    if not paths.env_path.is_file():
        message = f"no .env in {paths.keystone_dir}"
        checks = {name: ("failed", message) for name in RECONCILE_CHECKS}
    else:
        ensure_initial_env(paths)  # a deleted key line is generated again; an existing key is never changed
        # The key first: its wait for the database is also the wait for the image to finish writing pg_hba.conf.
        db_admin = _reconcile_db_admin(paths, wait_seconds)
        # .env is read only now: the console address may have been saved while this waited for the database.
        checks = {"protect_access": _reconcile_protect_access(paths, read_env_map(paths.env_path)), "db_admin": db_admin}
    return _record_reconcile_status(paths, _reconcile_report(checks, ran=True))


def reconcile_appliance(
    paths: AppliancePaths,
    *,
    wait_seconds: float = 60,
    only_if_pending: bool = False,
    lock_seconds: float = 30,
) -> dict[str, Any]:
    """Make the search database follow this unit's .env. Run it with the database up and before Keystone starts.

    Two checks. protect_access: pgdata/pg_hba.conf admits the Protect console and trusted peers named in .env.
    db_admin: the stored verifier of the `postgres` role matches KEYSTONE_PG_ADMIN_PASSWORD; if not, the role is
    set to this unit's key through the container's local socket. The key in .env is never changed. Returns
    {"updated", "checks": {name: {"state", "message"}}, "ran"} and records the first two in reconcile-status.json.
    Never raises: it runs from the unit's start and reload lines.
    """
    try:
        if paths.runner is None and paths.root_prefix == Path("/") and os.geteuid() != 0:
            return _reconcile_report({name: ("failed", _MSG_NEEDS_ROOT) for name in RECONCILE_CHECKS}, ran=False)
        if only_if_pending:
            previous = load_reconcile_status(paths)
            if not _reconcile_is_pending(previous):
                return {"updated": str(previous.get("updated") or ""), "checks": previous["checks"], "ran": False}
        state_dir = paths.appliance_state_path.parent
        state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_fd = os.open(state_dir / RECONCILE_LOCK_NAME, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            deadline = time.monotonic() + max(0.0, float(lock_seconds))
            while True:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        return _reconcile_report({name: ("deferred", _MSG_LOCKED) for name in RECONCILE_CHECKS}, ran=False)
                    time.sleep(0.2)
            return _reconcile_locked(paths, wait_seconds)
        finally:
            os.close(lock_fd)  # also drops the lock
    except Exception as exc:  # noqa: BLE001 - a start-up hook must never take the unit down
        detail = exc.strerror if isinstance(exc, OSError) and exc.strerror else type(exc).__name__
        message = f"DATABASE CHECK STOPPED ({detail}) - see journalctl -u keystone"
        return _record_reconcile_status(
            paths, _reconcile_report({name: ("failed", message) for name in RECONCILE_CHECKS}, ran=True)
        )


def save_all_settings(paths: AppliancePaths, s: ApplianceSettings, *, check_network: bool = True) -> None:
    env = read_env_map(paths.env_path)
    errs = validate_settings(s, check_network=check_network, env=env)
    if errs:
        raise ValueError("; ".join(errs))

    advertise_ip = s.advertise_ip.strip()
    advertise_typed = advertise_ip != pinned_advertise_ip(env)
    pin_mode = s.gpu_pin_mode.strip().lower()
    env_updates: dict[str, str] = {
        "KEYSTONE_CONTROLLER_IP": s.controller_ip.strip(),
        "KEYSTONE_CONTROLLER_TRUSTED_PEERS": s.trusted_peers.strip(),
        "KEYSTONE_CONTROLLER_API_KEY": s.controller_api_key.strip(),
        "KEYSTONE_DEVICE_ENABLED": "true" if s.device_enabled else "false",
        "KEYSTONE_GPU_PIN_MODE": pin_mode,
        # The operator's choice. gpu-autoconfig owns WHISPER_COMPUTE_TYPE and applies this pin when it is not auto.
        "WHISPER_COMPUTE_PIN": s.whisper_compute_type,
        # Written even when blank so the key can be cleared; docker-compose.yml forwards it to Keystone.
        "KEYSTONE_VISION_API_KEY": s.vision_api_key.strip(),
    }
    for name in ("KEYSTONE_CONTROLLER_API_KEY", "KEYSTONE_VISION_API_KEY"):
        if env_updates[name] == env.get(name):
            del env_updates[name]  # not retyped: written again without its quotes or comment, Compose would read another key
    if "KEYSTONE_DEVICE_ENABLED" in env and _env_flag_on(env["KEYSTONE_DEVICE_ENABLED"]) == bool(s.device_enabled):
        del env_updates["KEYSTONE_DEVICE_ENABLED"]  # not switched: a line that Compose expands ("${X:-true}") stays as it is
    if advertise_typed:
        # Only an address the operator typed is a pin, also when it is the one gpu-autoconfig chose. A field left
        # blank stays gpu-autoconfig's to follow the LAN address, and a blanked pin is filled in by its next run.
        env_updates["KEYSTONE_DEVICE_ADVERTISE_IP"] = advertise_ip
        env_updates["KEYSTONE_DEVICE_ADVERTISE_IP_AUTO"] = "0"
    if s.whisper_compute_type != "auto":
        env_updates["WHISPER_COMPUTE_TYPE"] = s.whisper_compute_type
    if pin_mode == "manual":
        env_updates["KEYSTONE_VISIBLE_DEVICES"] = s.keystone_gpu_uuid.strip() or "all"
        env_updates["WHISPER_VISIBLE_DEVICES"] = s.whisper_gpu_uuid.strip() or "all"
        env_updates["OLLAMA_VISIBLE_DEVICES"] = s.ollama_gpu_uuid.strip() or "all"
        if s.aiport2_enabled or "AIPORT2_VISIBLE_DEVICES" in env or s.aiport2_gpu_uuid.strip() not in ("", "all"):
            env_updates["AIPORT2_VISIBLE_DEVICES"] = s.aiport2_gpu_uuid.strip() or "all"
    if s.aiport2_enabled:
        parent = s.aiport2_parent_iface.strip()
        subnet = s.aiport2_subnet.strip()
        gw = s.aiport2_gateway.strip()
        if not (parent and subnet and gw):
            rt_if, rt_gw, _rt_src = detect_default_route()
            if not parent:
                parent = s.network_iface.strip() or rt_if or "eth0"
            if not subnet:
                cand_cidr = s.static_ip_cidr.strip() if s.network_mode == "static" else ""
                if not cand_cidr:
                    for nic in list_network_interfaces():
                        if nic.get("name") == parent and nic.get("ipv4"):
                            cand_cidr = str(nic["ipv4"][0])
                            break
                try:
                    subnet = str(ipaddress.IPv4Network(cand_cidr or f"{s.aiport2_ip.strip()}/24", strict=False))
                except ValueError:
                    subnet = str(ipaddress.IPv4Network(f"{s.aiport2_ip.strip()}/24", strict=False))
            if not gw:
                gw = (s.static_gateway.strip() if s.network_mode == "static" else "") or rt_gw or s.controller_ip.strip()
        ks_pin_u = s.keystone_gpu_uuid.strip() or "all"
        ap2_pin_u = s.aiport2_gpu_uuid.strip() or "all"
        sep_gpu = pin_mode == "manual" and ap2_pin_u not in ("", "all", ks_pin_u)
        env_updates["KEYSTONE_AIPORT2_ENABLED"] = "true"
        env_updates["KEYSTONE_AIPORT2_INPROC"] = "false" if sep_gpu else "true"
        env_updates["KEYSTONE_AIPORT_IP"] = s.aiport2_ip.strip()
        env_updates["KEYSTONE_AIPORT_HOSTNAME"] = s.aiport2_hostname.strip() or "keystone-aiport-2"
        env_updates["KEYSTONE_AIPORT_PARENT_IFACE"] = parent
        env_updates["KEYSTONE_AIPORT_SUBNET"] = subnet
        env_updates["KEYSTONE_AIPORT_GATEWAY"] = gw
        if not env.get("KEYSTONE_AIPORT_LOCAL_IP"):
            env_updates["KEYSTONE_AIPORT_LOCAL_IP"] = "172.30.254.2"
    elif "KEYSTONE_AIPORT2_ENABLED" in env:
        env_updates["KEYSTONE_AIPORT2_ENABLED"] = "false"
        if s.aiport2_ip.strip():
            env_updates["KEYSTONE_AIPORT_IP"] = s.aiport2_ip.strip()
        if s.aiport2_hostname.strip():
            env_updates["KEYSTONE_AIPORT_HOSTNAME"] = s.aiport2_hostname.strip()

    yml = YamlConfigEditor(paths.config_path, fallback_template=paths.default_config_path)
    damage: ValueError | None = None
    try:
        yml.validate()
    except ValueError as exc:
        damage = exc  # damaged by hand: the lines this save rewrites may be the ones that repair it
    yml.set("controller", "host", s.controller_ip.strip())
    peers_list = [p.strip() for p in s.trusted_peers.split(",") if p.strip()]
    yml.set("controller", "trusted_peers", peers_list)
    yml.set("device", "hostname", s.device_hostname.strip() or "keystone")

    yml.set("aiport", "enabled", bool(s.aiport_enabled))
    yml.set("aiport", "hostname", s.aiport_hostname.strip() or "keystone-aiport")
    yml.set("aiport", "restream_tls", bool(s.aiport_restream_tls))
    yml.set("aiport", "detector_variant", s.detector_variant)
    yml.set("aiport", "detect_fps", round(float(s.detect_fps), 2))
    yml.set("aiport", "confidence_threshold", round(float(s.confidence_threshold), 2))
    yml.set("aiport", "analyze_max_width", int(s.analyze_max_width))
    yml.set("aiport", "motion_crops", int(s.motion_crops))
    yml.set("aiport", "package_enabled", bool(s.package_enabled))
    yml.set("aiport", "package_quantization", s.package_quantization)
    yml.set("aiport", "package_clip_verify", bool(s.package_clip_verify))
    yml.set("aiport", "audio_vad_enabled", bool(s.audio_vad_enabled))
    yml.set("aiport", "audio_alarms_enabled", bool(s.audio_alarms_enabled))
    yml.set("aiport", "audio_alarms_threshold", round(float(s.audio_alarms_threshold), 2))

    yml.set("acceleration", "ffmpeg_hwaccel", s.ffmpeg_hwaccel)
    yml.set("acceleration", "restart_on_gpu_loss", bool(s.restart_on_gpu_loss))

    yml.set("faces", "enabled", bool(s.faces_enabled))
    yml.set("faces", "detector", s.face_detector)
    yml.set("faces", "det_size", int(s.face_det_size))
    yml.set("faces", "recognizer", s.face_recognizer)
    yml.set("faces", "min_similarity", round(float(s.face_min_similarity), 2))

    yml.set("enhance", "enabled", bool(s.enhance_enabled))

    yml.set("lpr", "enabled", bool(s.lpr_enabled))
    yml.set("lpr", "detector", s.lpr_detector)
    yml.set("lpr", "ocr_model", s.lpr_ocr_model)
    p_fmts = [p.strip().lower() for p in s.lpr_plate_format.split(",") if p.strip().lower() in {"us", "de"}] or ["us"]
    yml.set("lpr", "plate_formats", p_fmts)
    yml.set_vehicles(_vehicles_spec_to_dict(s.vehicles_spec))

    if s.stt_profile == "disabled":
        yml.set("stt", "enabled", False)
    elif s.stt_profile == "openai_turbo":
        yml.set("stt", "enabled", True)
        yml.set("stt", "backend", "openai")
        yml.set("stt", "model", "deepdml/faster-whisper-large-v3-turbo-ct2")
    elif s.stt_profile == "openai_large_v3":
        yml.set("stt", "enabled", True)
        yml.set("stt", "backend", "openai")
        yml.set("stt", "model", "Systran/faster-whisper-large-v3")
    else:
        yml.set("stt", "enabled", True)
        yml.set("stt", "backend", "onnx")
        yml.set("stt", "model", "whisper-base")
    yml.set("stt", "language", s.stt_language.strip())

    yml.set("vision", "provider", s.vision_provider)
    yml.set("vision", "model", s.vision_model.strip() or "qwen3.5:9b")
    yml.set("vision", "base_url", s.vision_base_url.strip() or "http://127.0.0.1:11434")
    yml.set("vision", "language", s.vision_language.strip())

    yml.set("embeddings", "quantization", s.clip_quantization)
    yml.set("embeddings", "retroactive_processing", bool(s.retroactive_processing))
    yml.set("search", "language", s.search_language)
    yml.set_search_translation_enabled(s.search_language not in {"en"})

    yml.set("web", "bind_host", "0.0.0.0" if s.web_lan_enabled else "127.0.0.1")
    # Checked before .env is written: a config.yaml that does not parse, damaged by hand in a place this save does not
    # rewrite, would otherwise fail the save with .env already ahead of it.
    try:
        yml.validate()
    except ValueError as exc:
        if damage is not None:
            raise damage from None  # as read from the file: its line numbers are the file's, not those of this save's text
        # It parsed until this save rewrote it: the first line of a value that goes on below it (a list with one item
        # a line), or a key beside keys that are indented otherwise. Keystone reads such a file; this editor cannot
        # rewrite it.
        detail = str(exc).partition(": ")[2] or str(exc)
        raise ValueError(
            f"config.yaml: lists must be [a, b] and keys indented by two blanks; nothing was saved: {detail}"
        ) from None
    ensure_initial_env(paths, controller_ip=s.controller_ip.strip())
    update_env_file(paths.env_path, env_updates)
    yml.save()

    meta = load_appliance_meta(paths)
    meta.setup_completed = bool(s.setup_completed)
    meta.powerbtn_hold_seconds = round(float(s.powerbtn_hold_seconds), 2)
    meta.ssh_enabled = bool(s.ssh_enabled)
    meta.web_lan_enabled = bool(s.web_lan_enabled)
    meta.network_mode = s.network_mode
    meta.network_iface = s.network_iface.strip()
    meta.static_ip_cidr = s.static_ip_cidr.strip()
    meta.static_gateway = s.static_gateway.strip()
    meta.static_dns = s.static_dns.strip()
    meta.interview_portal_enabled = bool(s.interview_portal_enabled)
    meta.interview_summary_lang = (
        s.interview_summary_lang if s.interview_summary_lang in ("en", "bilingual", "zh-HK") else "en"
    )
    save_appliance_meta(paths, meta)

    # Last, so a failure here can never leave .env, config.yaml and appliance.json half-saved.
    sync_postgres_protect_access(paths, s.controller_ip, s.trusted_peers)


# ---------------------------------------------------------------------------
# Network Discovery, Hostname/Network/Firewall Apply & Protect Probe
# ---------------------------------------------------------------------------

def list_network_interfaces() -> list[dict[str, Any]]:
    """Return physical/wired/wireless NICs with active IPv4/CIDR, carrier, and MAC."""
    out: list[dict[str, Any]] = []
    addr_map: dict[str, list[str]] = {}
    try:
        res = subprocess.run(
            ["ip", "-j", "-4", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0:
            for item in json.loads(res.stdout):
                ifname = item.get("ifname", "")
                ips = [
                    f"{ai['local']}/{ai['prefixlen']}"
                    for ai in item.get("addr_info", [])
                    if ai.get("family") == "inet" and ai.get("local")
                ]
                addr_map[ifname] = ips
    except Exception:
        pass

    net_sys = Path("/sys/class/net")
    if not net_sys.is_dir():
        return out
    skip_prefixes = ("lo", "docker", "veth", "br-", "virbr", "cni", "flannel", "tailscale", "wg")
    for p in sorted(net_sys.iterdir()):
        name = p.name
        if name == "lo" or name.startswith(skip_prefixes):
            continue
        carrier = False
        mac = ""
        try:
            carrier = (p / "carrier").read_text(encoding="ascii").strip() == "1"
        except OSError:
            pass
        try:
            mac = (p / "address").read_text(encoding="ascii").strip()
        except OSError:
            pass
        out.append(
            {
                "name": name,
                "carrier": carrier,
                "mac": mac,
                "ipv4": addr_map.get(name, []),
            }
        )
    return out


def detect_default_route() -> tuple[str, str, str]:
    """Return (iface, gateway_ip, prefsrc_ip) from `ip -j -4 route show default`."""
    try:
        res = subprocess.run(
            ["ip", "-j", "-4", "route", "show", "default"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0:
            routes = json.loads(res.stdout)
            if routes:
                r0 = routes[0]
                return str(r0.get("dev") or ""), str(r0.get("gateway") or ""), str(r0.get("prefsrc") or "")
    except Exception:
        pass
    return "", "", ""


def probe_protect_controller(ip_str: str, timeout: float = 1.2) -> dict[str, Any]:
    """Probe TCP :443 (HTTPS) & :7442 (UCP4 control) on a candidate UniFi Protect Console IP."""
    ip_clean = ip_str.strip()
    try:
        ipaddress.IPv4Address(ip_clean)
    except ValueError:
        return {"ok": False, "https_443": False, "ucp4_7442": False, "fingerprint": "", "summary": "Invalid IPv4"}

    https_ok = False
    ucp4_ok = False
    fp_hex = ""

    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        with socket.create_connection((ip_clean, 443), timeout=timeout) as sock:
            https_ok = True
            with ctx.wrap_socket(sock, server_hostname=ip_clean) as ssock:
                der = ssock.getpeercert(binary_form=True)
                if der:
                    fp_hex = hashlib.sha256(der).hexdigest()
    except OSError:
        pass

    try:
        with socket.create_connection((ip_clean, 7442), timeout=timeout):
            ucp4_ok = True
    except OSError:
        pass

    if ucp4_ok and https_ok:
        summary = f"OK: UniFi Protect UCP4 (:7442) + HTTPS (:443) reachable on {ip_clean}"
    elif https_ok:
        summary = f"PARTIAL: HTTPS (:443) reachable on {ip_clean}, UCP4 (:7442) closed/filtered"
    elif ucp4_ok:
        summary = f"OK: UCP4 (:7442) reachable on {ip_clean}"
    else:
        summary = f"UNREACHABLE: {ip_clean} did not answer on TCP :443 or :7442"

    return {
        "ok": ucp4_ok or https_ok,
        "https_443": https_ok,
        "ucp4_7442": ucp4_ok,
        "fingerprint": fp_hex,
        "summary": summary,
    }


NETWORK_FIELDS = ("network_iface", "network_mode", "static_ip_cidr", "static_gateway", "static_dns")


def network_env(paths: AppliancePaths) -> netlib.NetEnv:
    # appliance.json's folder, not paths.state_dir: the switch file, the journal and the backups lie beside it.
    return netlib.NetEnv(paths.root_prefix, paths.appliance_state_path.parent, paths.runner)


def _network_request(s: ApplianceSettings) -> netlib.NetRequest:
    return netlib.make_request(s.network_iface, s.network_mode, s.static_ip_cidr, s.static_gateway, s.static_dns)


def probe_network(paths: AppliancePaths, iface: str) -> NetProbe:
    """Who configures the interface and what is saved there. Queries only, and it never raises."""
    if not iface.strip():
        return NetProbe("", "no network interface is selected", None)
    try:
        return netlib.probe_network(network_env(paths), iface.strip())
    except Exception as exc:  # noqa: BLE001 - the form must open whatever a tool of the host printed
        return NetProbe("", f"its configuration could not be read ({exc or type(exc).__name__})", None, iface=iface.strip())


def prefill_network(s: ApplianceSettings, probe: NetProbe, *, other_card: bool = False) -> None:
    """Put what the interface's manager has saved into the network fields, in place of a default nobody chose.

    other_card: the fields hold what was read for another interface. One with nothing saved then shows DHCP and
    no address, never the address of the interface that was on the form before."""
    if other_card:
        s.network_mode, s.static_ip_cidr, s.static_gateway = "dhcp", "", ""
    if probe.saved is None:
        return
    s.network_mode = probe.saved.mode
    s.static_ip_cidr = probe.saved.address
    s.static_gateway = probe.saved.gateway
    if probe.saved.mode == "static":  # under DHCP the field keeps its suggestion for a later static address
        s.static_dns = ", ".join(probe.saved.dns)


@dataclass
class HostStep:
    """What the hostname or the firewall step did."""

    lines: list[str] = field(default_factory=list)  # for the operator
    steps: list[str] = field(default_factory=list)  # every command with its exit status
    warning: str = ""  # set when the setting is not (fully) in force


@dataclass
class HostApplyReport:
    """Result of apply_host_network_and_firewall; network is None when that step was left out."""

    hostname: HostStep
    network: NetReport | None
    firewall: HostStep

    @property
    def has_warning(self) -> bool:
        """True when the result must not be shown as a plain success."""
        net = self.network
        return bool(self.firewall.warning or self.hostname.warning or (net and (net.warnings or net.status == "applied_warn")))

    def lines(self) -> list[str]:
        """Every line for the operator. A firewall warning goes first: tty1 shows them on one line, cut at its edge."""
        net = self.network.lines() if self.network else []
        if self.firewall.warning:
            return [*self.firewall.lines, *net, *self.hostname.lines]
        return [*net, *self.hostname.lines, *self.firewall.lines]


def _cmd_error(res: CmdResult) -> str:
    said = (res.err.strip() or res.out.strip()).splitlines()
    return said[-1].strip() if said else f"exit status {res.rc}"


def _rename_in_hosts(paths: AppliancePaths, old: str, new: str) -> None:
    """Debian resolves the box's own name through a 127.0.1.1 line: put the new name where the old one stands."""
    hosts = paths.root_prefix / "etc/hosts"
    if not old or old == new or not hosts.is_file():
        return

    def renamed(match: re.Match[str]) -> str:
        name = match.group()
        if name.startswith(old + ".") and "." not in old + new:  # the same name with a domain
            return new + name[len(old):]
        return new if name == old else name

    lines = hosts.read_text(encoding="utf-8").splitlines(keepends=True)
    for idx, line in enumerate(lines):
        entry, mark, comment = line.partition("#")
        if entry.split()[:1] == ["127.0.1.1"]:
            lines[idx] = re.sub(r"\S+", renamed, entry) + mark + comment
    if "".join(lines) != hosts.read_text(encoding="utf-8"):
        _atomic_write_text(hosts, "".join(lines))


def apply_hostname(paths: AppliancePaths, s: ApplianceSettings, *, dry_run: bool = False) -> HostStep:
    """Save the hostname and make it active; it counts as set only when the kernel shows it."""
    name = s.system_hostname.strip()
    if not name:
        return HostStep()
    if dry_run:
        return HostStep([f"hostname -> {name}"])
    step = HostStep()
    etc_hostname = paths.root_prefix / "etc/hostname"
    kernel = paths.root_prefix / "proc/sys/kernel/hostname"
    try:
        old = etc_hostname.read_text(encoding="utf-8", errors="replace").strip() if etc_hostname.is_file() else ""
        _atomic_write_text(etc_hostname, name + "\n", mode=0o644, preserve_owner=False)
    except (OSError, ValueError) as exc:
        step.warning = f"hostname NOT CHANGED: /etc/hostname could not be written ({exc})"
        step.lines.append(step.warning)
        return step

    res = _run(paths, ["hostnamectl", "set-hostname", name], 15)
    step.steps.append(f"hostnamectl set-hostname {name}: exit {res.rc}")
    error = "" if res.rc == 0 else _cmd_error(res)
    try:
        if res.rc != 0 and kernel.is_file():  # no D-Bus or no systemd-hostnamed: tell the kernel directly
            kernel.write_text(name + "\n", encoding="utf-8")
        active = kernel.read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as exc:
        active = ""
        error = error or str(exc)
    if active == name:
        step.lines.append(f"hostname set to {name}")
    else:
        step.warning = f"hostname saved for the next boot, not active now: {error or f'the kernel still has {active}'}"
        step.lines.append(step.warning)
    try:
        _rename_in_hosts(paths, old, name)
    except (OSError, ValueError) as exc:
        step.warning = step.warning or f"/etc/hosts still has the old hostname ({exc})"
        step.lines.append(f"/etc/hosts still has the old hostname ({exc})")
    return step


def network_advertise_warning(paths: AppliancePaths, s: ApplianceSettings) -> str:
    """A warning when a pinned advertise address is not on this box; '' when all is well or it cannot be told."""
    pinned = s.advertise_ip.strip()  # blank: gpu-autoconfig follows the LAN address
    if not pinned:
        return ""
    res = _run(paths, ["ip", "-j", "-4", "addr", "show"], 5)
    try:
        own = {info.get("local") for link in json.loads(res.out) for info in link.get("addr_info", [])}
    except (ValueError, TypeError, AttributeError):
        return ""
    if res.rc != 0 or not own or pinned in own:
        return ""
    return f"Advertise IP {pinned} is not an address of this box"


def apply_network(
    paths: AppliancePaths,
    s: ApplianceSettings,
    *,
    dry_run: bool = False,
    gateway_policy: str = "warn",
    allow_address_in_use: bool = False,
) -> NetReport:
    """Set the interface through the network manager that owns it; see keystone_network_lib.apply_network."""
    report = netlib.apply_network(
        network_env(paths), _network_request(s),
        dry_run=dry_run, gateway_policy=gateway_policy, allow_address_in_use=allow_address_in_use,
    )
    try:
        warning = network_advertise_warning(paths, s) if report.ok else ""
    except Exception:  # noqa: BLE001 - the change is in force: a warning that cannot be worked out must not hide it
        warning = ""
    if warning:
        report.warnings.append(warning)
    return report


def is_address_in_use(report: NetReport) -> bool:
    """True for the one refusal that the operator may overrule by applying the same values again."""
    return report.status == "refused" and report.headline.endswith(netlib.REASON_ADDRESS_IN_USE.rpartition("{mac}")[2])


def revert_network(paths: AppliancePaths) -> NetReport:
    """Put the last network change back; on success appliance.json follows."""
    report = netlib.revert_network(network_env(paths))
    if report.status == "rolled_back" and report.current is not None:
        # The network is back as it was by now: whatever fails below is a warning on that report, not a failed change.
        try:
            meta = load_appliance_meta(paths)
            meta.network_iface, meta.network_mode = report.current.iface, report.current.mode
            meta.static_ip_cidr, meta.static_gateway = report.current.address, report.current.gateway
            meta.static_dns = ", ".join(report.current.dns)
            save_appliance_meta(paths, meta)
        except Exception as exc:  # noqa: BLE001
            why = exc.strerror if isinstance(exc, OSError) and exc.strerror else " ".join(str(exc).split()) or type(exc).__name__
            report.warnings.append(f"{paths.appliance_state_path} could not be written ({why})")
        try:
            pinned = pinned_advertise_ip(read_env_map(paths.env_path))
            warning = network_advertise_warning(paths, ApplianceSettings(advertise_ip=pinned))
        except Exception:  # noqa: BLE001 - an .env that cannot be read: the save that follows a revert says so
            warning = ""
        if warning:
            report.warnings.append(warning)
    return report


def network_change_report(change: Any) -> NetReport:
    """Run apply_network or revert_network. They are built not to raise; if one does, that is a failed change."""
    try:
        return change()
    except Exception as exc:  # noqa: BLE001
        why = " ".join(str(exc).split()) or type(exc).__name__
        return NetReport("broken", headline=f"NETWORK CHANGE FAILED: {why}. Nothing was saved.")


def network_revert_available(paths: AppliancePaths) -> bool:
    return netlib.revert_available(network_env(paths))


def interrupted_network_change(paths: AppliancePaths) -> NetReport | None:
    """The report on a network change that a power loss cut off, or None."""
    return netlib.interrupted_change(network_env(paths))


def network_status(paths: AppliancePaths) -> dict[str, Any]:
    """Who configures the default-route interface, what is saved, what the kernel shows, how the last change ended."""
    env = network_env(paths)
    iface = netlib.default_route_iface(env) or load_appliance_meta(paths).network_iface
    probe = probe_network(paths, iface)
    try:
        last = json.loads((env.state_dir / netlib.JOURNAL_FILE_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        last = None
    return {
        **probe.to_dict(),
        "iface": iface,
        "switched_on": probe.backend in netlib.enabled_backends(env),
        "revert_available": netlib.revert_available(env),
        "last_apply": last if isinstance(last, dict) else None,
    }


def network_status_line(paths: AppliancePaths) -> str:
    return netlib.network_status_line(network_env(paths))


FIREWALL_RECORD_NAME = "firewall-synced.json"  # beside appliance.json: whose rules the last complete ufw sync left


def _ufw_source(src: str) -> str:
    """A source as ufw gets it, the prefix in plain decimal: iptables reads /024 as octal (a /20) and refuses /08."""
    addr, slash, prefix = src.partition("/")
    if slash and len(prefix) <= 3 and prefix.isascii() and prefix.isdigit() and int(prefix):
        return f"{addr}/{int(prefix)}"
    # Zero stays as typed. No setting holds it (validation refuses a /0), and a /000 written into the record by
    # hand would, as /0, delete a rule the operator made for every source.
    return src


def _source_rules(s: ApplianceSettings) -> list[list[str]]:
    """The rules that name the Protect console, the trusted peers and the console's network."""
    rules: list[list[str]] = []
    for src in [s.controller_ip.strip()] + [_ufw_source(p.strip()) for p in s.trusted_peers.split(",") if p.strip()]:
        for port, comment in (
            ("8080", "Keystone AI Key adoption"),
            ("443", "Keystone AI Port adoption"),
            ("5432", "Keystone pgvector search"),
        ):
            rules.append(["allow", "from", src, "to", "any", "port", port, "proto", "tcp", "comment", comment])
    try:
        lan_net = str(ipaddress.ip_network(f"{s.controller_ip.strip()}/24", strict=False))
        rules.append(["allow", "from", lan_net, "to", "any", "port", "10001", "proto", "udp", "comment", "Keystone discovery"])
    except ValueError:
        pass
    return rules


def _firewall_rules(s: ApplianceSettings) -> list[list[str]]:
    rules = _source_rules(s)
    rules.append([*([] if s.ssh_enabled else ["delete"]), "allow", "22/tcp"])
    rules.append([*([] if s.web_lan_enabled else ["delete"]), "allow", "8088/tcp"])
    return rules


def _stale_rules(paths: AppliancePaths, s: ApplianceSettings) -> list[list[str]]:
    """Deletions for what the last sync let in and the settings no longer name (a replaced console, a removed peer).

    Compared as ufw stores them: 10.2.0.5/32 is 10.2.0.5 there and 10.1.5.7/16 is 10.1.0.0/16, so a source that
    is only spelled differently is not deleted right after it was allowed. ufw deletes a rule that carries a comment
    when the deletion names none, and a rule that is not there is no error.
    """

    def key(rule: list[str]) -> tuple[Any, str, str]:
        src = ipaddress.ip_interface(rule[2])
        # ufw drops the host bits of an IPv4 network only: fd00::5/64 and fd00::/64 are two rules there
        return (src.network if src.version == 4 else src), rule[6], rule[8]

    try:
        was = json.loads((paths.appliance_state_path.parent / FIREWALL_RECORD_NAME).read_text(encoding="utf-8"))
        before = [
            rule
            for entry in (was, *was.get("unfinished", ()))  # also what a sync that failed may have let in
            for rule in _source_rules(
                ApplianceSettings(controller_ip=str(entry["controller_ip"]), trusted_peers=str(entry["trusted_peers"]))
            )
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []  # nothing recorded yet, or not by this program: no rule is deleted on a guess
    named = set()
    for rule in _source_rules(s):
        with contextlib.suppress(ValueError):
            named.add(key(rule))
    stale: list[list[str]] = []
    for rule in before:
        with contextlib.suppress(ValueError):  # the record is not checked again: what is no address is left out
            gone = ["delete", *rule[: rule.index("comment")]]
            if key(rule) not in named and gone not in stale:  # several notes may name one source: one deletion each
                stale.append(gone)
    return stale


def _find_ufw(paths: AppliancePaths) -> str | None:
    if paths.runner is None:  # it lies in /usr/sbin, which a root shell opened with plain `su` has not on its PATH
        return shutil.which("ufw", path=netlib.TOOL_PATH)
    find = getattr(paths.runner, "which", None)
    return find("ufw") if find else "ufw"


def _ufw_is_active(paths: AppliancePaths, ufw_bin: str) -> bool:
    # ufw is a Python program and Python's gettext reads LANGUAGE before LC_ALL.
    return "Status: active" in _run(paths, ["env", "LC_ALL=C", "LANGUAGE=C", ufw_bin, "status"], 10).out


def apply_firewall(paths: AppliancePaths, s: ApplianceSettings, *, dry_run: bool = False) -> HostStep:
    """UFW rules scoped to the Protect console. ufw is never enabled here: an inactive one only stages them."""
    ip = s.controller_ip.strip()
    if dry_run or (paths.runner is None and paths.root_prefix != Path("/")):
        return HostStep([f"ufw plan ready for Protect {ip}"])
    ufw_bin = _find_ufw(paths)
    if not ufw_bin:
        text = f"UFW NOT INSTALLED - no firewall rules for Protect {ip}"
        return HostStep([text], warning=text)
    step = HostStep()
    failed = ""
    taken: set[str] = set()  # the sources ufw took a rule for in this sync, or may have stored one for
    for rule in [*_firewall_rules(s), *_stale_rules(paths, s)]:  # every allow before the first deletion
        shown = " ".join(rule[: rule.index("comment")] if "comment" in rule else rule)
        res = _run(paths, [ufw_bin, *rule], 20)
        step.steps.append(f"ufw {shown}: exit {res.rc}")
        # ufw writes its rules file before it changes the running firewall: an allow that fails there, or that the
        # timeout cuts off, may be stored all the same. Only an IPv6 source is left out when its allow failed.
        if rule[:2] == ["allow", "from"] and (res.rc == 0 or ":" not in rule[2]):
            taken.add(rule[2])
        if res.rc != 0 and not failed:
            failed = f"ufw rule failed: {shown} ({_cmd_error(res)})"
        if res.rc == 124:  # a hanging ufw would hold the screen for 20 s a rule
            break
    record = paths.appliance_state_path.parent / FIREWALL_RECORD_NAME
    synced: dict[str, Any] = {"controller_ip": ip, "trusted_peers": s.trusted_peers.strip()}
    if failed:
        # The record stays, so that the next sync deletes what this one could not. What this one did let in is noted
        # beside it: the settings may change again before a sync succeeds, and those rules must not stay for ever.
        # An IPv6 peer whose allow failed is left out: what ufw refuses to allow (IPv6 while it has IPV6=no) it
        # refuses to delete as well, and every later sync would fail on that deletion.
        peers = ", ".join(p.strip() for p in s.trusted_peers.split(",") if _ufw_source(p.strip()) in taken)
        tried: dict[str, Any] = {"controller_ip": ip, "trusted_peers": peers}
        with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
            was = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else dict(tried)
            was["unfinished"] = [*(entry for entry in was.get("unfinished", ()) if entry != tried), tried][-8:]
            _atomic_write_text(record, json.dumps(was, sort_keys=True) + "\n", mode=0o644)
    else:
        try:
            _atomic_write_text(record, json.dumps(synced, sort_keys=True) + "\n", mode=0o644)
        except OSError as exc:
            failed = f"ufw rules set, but {record} could not be written ({exc.strerror or exc})"
    if not _ufw_is_active(paths, ufw_bin):
        step.lines.append(f"UFW INACTIVE - rules for Protect {ip} staged, NOT ENFORCED")
    if failed:
        step.lines.append(failed)
    step.warning = step.lines[0] if step.lines else ""
    if not step.lines:
        step.lines.append(f"ufw synced for Protect {ip}")
    return step


def apply_host_network_and_firewall(
    paths: AppliancePaths,
    s: ApplianceSettings,
    *,
    dry_run: bool = False,
    gateway_policy: str = "warn",
    network: bool = True,
) -> HostApplyReport:
    """Hostname, network and UFW rules (honors paths.root_prefix, paths.runner & dry_run for safe testing).

    network=False leaves the network out: tty1 and keystone-config-ctl apply it first and on its own, so that a
    refused change stops them before anything is saved.
    """
    hostname = apply_hostname(paths, s, dry_run=dry_run)
    net = apply_network(paths, s, dry_run=dry_run, gateway_policy=gateway_policy) if network else None
    return HostApplyReport(hostname, net, apply_firewall(paths, s, dry_run=dry_run))


@contextlib.contextmanager
def hold_signals(*signums: int):
    """Catch these signals while the body runs and yield the list of those that arrived; the caller acts on it.

    A handler, never SIG_IGN or a blocked mask: the commands the body starts would inherit either of those.
    """
    arrived: list[int] = []
    earlier: dict[int, Any] = {}
    try:
        for signum in signums or (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with contextlib.suppress(ValueError):  # only the main thread may set handlers
                earlier[signum] = signal.signal(signum, lambda num, _frame: arrived.append(num))
        yield arrived
    finally:
        for signum, handler in earlier.items():
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)


def replay_signals(arrived: list[int]) -> None:
    """Hand held signals to the handlers that are in place now."""
    for signum in dict.fromkeys(arrived):
        handler = signal.getsignal(signum)
        if callable(handler):
            handler(signum, None)


# ---------------------------------------------------------------------------
# USB 11 KB Protect Adoption Identity Backup, Restore & Reset
# ---------------------------------------------------------------------------

def create_identity_archive(paths: AppliancePaths, dest_archive: Path) -> list[str]:
    """Package the Protect pairing into a .tar.zst archive (format 2) and return its member names.

    Members: config.yaml and the 11 KB of mTLS adoption files that exist, identity.env with the portable .env
    settings, and manifest.json with a SHA-256 per member. Nothing bound to this unit goes in: no database key,
    no advertise address, no GPU assignment, no install path, no image tag. There is no member named .env.
    identity_backup_warnings says what a backup of this unit has to leave out.
    """
    members = _write_identity_archive(paths, dest_archive)
    if not members:
        raise FileNotFoundError(f"No Keystone config or identity files found in {paths.keystone_dir}")
    return members


def _staged_regular_file(stage_root: Path, rel: str) -> Path:
    """Return stage_root/rel only when it is a regular file reached through real directories."""
    cur = stage_root
    parts = Path(rel).parts
    try:
        for idx, part in enumerate(parts):
            cur = cur / part
            st = os.lstat(cur)
            if idx == len(parts) - 1:
                plain = stat.S_ISREG(st.st_mode) and st.st_nlink == 1
            else:
                plain = stat.S_ISDIR(st.st_mode)
            if not plain:
                raise ValueError(f"Refusing identity archive member {rel!r}: not a regular file")
    except OSError as exc:
        raise ValueError(f"Refusing identity archive member {rel!r}: {exc.strerror or exc}") from exc
    return cur


def _install_restored_file(src: Path, dest: Path, *, mode: int, owner: tuple[int, int] | None) -> None:
    """Copy one staged file into place via a temp file + rename, so an existing symlink is replaced, not followed."""
    with NamedTemporaryFile("wb", dir=dest.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            with src.open("rb") as fh:
                shutil.copyfileobj(fh, tmp)
            tmp.flush()
            # Through the open descriptor: state/ is writable by the container user, and a path-based
            # chown/chmod would follow whatever that user swapped into this directory entry.
            if owner is not None:
                os.fchown(tmp.fileno(), owner[0], owner[1])
            os.fchmod(tmp.fileno(), mode)
            os.fsync(tmp.fileno())
            tmp_path.replace(dest)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


def restore_identity_archive(paths: AppliancePaths, src_archive: Path) -> list[str]:
    """Validate and restore a Keystone identity .tar.zst archive; return the identity files written.

    A thin wrapper: inspect_identity_archive (checks everything, changes nothing), then apply_identity_restore
    (stops Keystone, saves a rollback copy, writes). The caller reloads Keystone afterwards.
    """
    return list(apply_identity_restore(paths, inspect_identity_archive(paths, src_archive))["files_restored"])


_ARCHIVE_FILE_MAX = 8 * 1024 * 1024  # the .tar.zst as it sits on the stick
_ARCHIVE_MEMBER_MAX = 1024 * 1024
_ARCHIVE_TOTAL_MAX = 4 * 1024 * 1024
_INSPECT_STAGE_PREFIX = ".identity-inspect-"
_ROLLBACK_KEEP = 5
_PORTABLE_SECRET_OK = re.compile(r"[A-Za-z0-9._~+/=:@-]{0,512}")
_PEER_NETWORK_OK = re.compile(r"[0-9a-fA-F:.]+(?:/[0-9]{1,3})?")
_IDENTITY_ENV_LINE = re.compile(r"([A-Z][A-Z0-9_]*)=(.*)")
_OLD_BACKUP_WARNING = (
    "This backup was made by older software and contains the old unit's database key. "
    "Make a new backup now and erase the old one."
)
_ROLLBACK_ELSEWHERE_WARNING = (
    "This rollback copy is not in this unit's identity-rollback folder, so it is restored like an ordinary "
    "backup: no setting is emptied and no file is removed."
)


def _display_text(value: Any) -> str:
    """Text taken from removable media, reduced so that it cannot draw on the terminal."""
    return re.sub(r"[^A-Za-z0-9 ._:+-]", "", str(value))[:64].strip()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _peer_network_ok(token: str) -> bool:
    """One trusted-peer entry, by the rules of keystone.peer_networks (the database image enforces them at start)."""
    if not _PEER_NETWORK_OK.fullmatch(token):
        return False
    try:
        net = ipaddress.ip_network(token, strict=False)
        # The address as typed decides, not the masked network address: ::ffff:10.0.0.1/64 masks to ::/64.
        typed = ipaddress.ip_address(token.partition("/")[0])
    except ValueError:
        return False
    if getattr(typed, "ipv4_mapped", None) is not None and net.prefixlen <= 96:
        return False
    return net.prefixlen > 0


def _portable_env_value(key: str, raw: str) -> str:
    """The value to keep for one portable .env key, normalised. ValueError (never quoting the value) if unacceptable.

    Nothing accepted here contains $, a quote, a backslash, #, or a control character, so Compose and
    read_env_map read the stored line the same way and nothing is interpolated.
    """
    val = raw.strip()
    if val == "":
        return ""
    if key == "KEYSTONE_CONTROLLER_IP":
        try:
            return str(ipaddress.IPv4Address(val))
        except ValueError:
            raise ValueError(f"{key} is not an IPv4 address") from None
    if key == "KEYSTONE_CONTROLLER_TRUSTED_PEERS":
        tokens = [tok.strip() for tok in val.split(",") if tok.strip()]
        if not all(_peer_network_ok(tok) for tok in tokens):
            raise ValueError(f"{key} must be a list of IP addresses or networks")
        return ", ".join(tokens)
    if key == "KEYSTONE_DEVICE_ENABLED":
        low = val.lower()
        if low in {"true", "1", "yes", "on"}:
            return "true"
        if low in {"false", "0", "no", "off"}:
            return "false"
        raise ValueError(f"{key} must be true or false")
    if not _PORTABLE_SECRET_OK.fullmatch(val):
        raise ValueError(f"{key} is longer than 512 characters or uses characters outside A-Z a-z 0-9 . _ ~ + / = : @ -")
    return val


def _identity_rollback_dir(paths: AppliancePaths) -> Path:
    """identity-rollback/ beside appliance.json: root only, and outside state/, which belongs to the container user."""
    state_dir = paths.appliance_state_path.parent
    # A missing parent is created root-only too, as the installer does (install -d -m 0700 /etc/keystone-appliance).
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    bdir = state_dir / IDENTITY_ROLLBACK_DIRNAME
    bdir.mkdir(mode=0o700, exist_ok=True)
    return bdir


def _in_own_rollback_dir(paths: AppliancePaths, archive: Path) -> bool:
    """True when `archive` lies in this unit's identity-rollback/ folder. It only looks: the folder is not created."""
    own = paths.appliance_state_path.parent / IDENTITY_ROLLBACK_DIRNAME
    return os.path.realpath(archive.parent) == os.path.realpath(own)


def _stage_local_identity_file(root: Path, rel: str, dest: Path) -> bool:
    """Copy root/rel to dest for a backup. False when it is absent or is not a plain file under real directories."""
    cur = root
    parts = Path(rel).parts
    try:
        for part in parts[:-1]:
            cur = cur / part
            if not stat.S_ISDIR(os.lstat(cur).st_mode):
                return False
        if not stat.S_ISREG(os.lstat(cur / parts[-1]).st_mode):
            return False  # state/ is writable by the container user: never follow a link out of it as root
    except FileNotFoundError:
        return False
    with os.fdopen(os.open(cur / parts[-1], os.O_RDONLY | os.O_NOFOLLOW), "rb") as fh:
        data = fh.read(_ARCHIVE_MEMBER_MAX + 1)
    if len(data) > _ARCHIVE_MEMBER_MAX:
        raise ValueError(f"{rel} is larger than 1 MiB and cannot go into an identity backup")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return True


def _fsync_directory(path: Path) -> None:
    """Make a rename inside `path` durable. Best effort: not every filesystem on a stick can sync a directory."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_identity_archive(paths: AppliancePaths, dest_archive: Path, *, exact: bool = False) -> list[str]:
    """Write a format-2 archive and return its members, or [] when this unit has nothing to back up.

    Every member is first copied into a private directory and archived from there, so the hashes in the
    manifest are of the very bytes in the archive even while Keystone rewrites device-state.json. The archive
    is on the disk (file and directory entry synced) when this returns.
    `exact` is for a rollback copy: it also records the portable settings that are empty or absent
    ("exact_settings": true in its manifest) and the state files that do not exist ("absent_files"), so that
    restoring it puts back what was empty and removes the state files a restore added. A restore honours both
    keys only for a copy it reads from this unit's own identity-rollback/ folder. config.yaml is never removed,
    and a setting whose value the format cannot hold is not in the copy ("omitted_settings").
    """
    if not paths.keystone_dir.is_dir():
        return []
    env = read_env_map(paths.env_path)
    with TemporaryDirectory(prefix=".identity-backup-", dir=paths.keystone_dir) as stage:
        stage_root = Path(stage)
        files = [rel for rel in IDENTITY_FILES if _stage_local_identity_file(paths.keystone_dir, rel, stage_root / rel)]
        portable: dict[str, str] = {}
        omitted: list[str] = []
        for key in PORTABLE_ENV_KEYS:
            if key not in env:
                continue
            try:
                portable[key] = _portable_env_value(key, env[key])
            except ValueError:
                omitted.append(key)  # a restore would refuse the whole archive over it; the manifest says it is missing
        if not files and not portable:
            return []
        if exact:
            portable = {key: portable.get(key, "") for key in PORTABLE_ENV_KEYS if key not in omitted}
        (stage_root / ARCHIVE_ENV_MEMBER).write_text("".join(f"{k}={v}\n" for k, v in portable.items()), encoding="utf-8")
        payload = [*files, ARCHIVE_ENV_MEMBER]
        manifest = {
            "kind": "keystone-identity",
            "format": ARCHIVE_FORMAT,
            "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "source_host": socket.gethostname(),
            "files": {rel: _sha256_file(stage_root / rel) for rel in payload},
            "omitted_settings": omitted,
        }
        if exact:
            manifest["exact_settings"] = True
            manifest["absent_files"] = [
                rel for rel in IDENTITY_FILES
                if rel.startswith("state/") and not os.path.lexists(paths.keystone_dir / rel)
            ]
        (stage_root / ARCHIVE_MANIFEST_MEMBER).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        members = [*payload, ARCHIVE_MANIFEST_MEMBER]
        dest_archive.parent.mkdir(parents=True, exist_ok=True)
        # Written under another name, private from its first byte, and renamed when complete: a backup that fails
        # half-way must not leave a damaged archive on the stick as the newest one, in front of the good ones.
        part = dest_archive.with_name(dest_archive.name + ".part")
        try:
            # Never reuse what is already under the temporary name: it would keep its own mode, owner and other names.
            part.unlink(missing_ok=True)
            with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as out:
                subprocess.run(
                    ["tar", "-C", stage, "-I", "zstd", "-cf", "-", *members],
                    stdout=out, check=True, timeout=30, start_new_session=True,  # as in _run
                )
                os.fsync(out.fileno())  # on the disk before the identity it saves is overwritten or cleared
            os.replace(part, dest_archive)
            _fsync_directory(dest_archive.parent)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    return members


def identity_backup_warnings(paths: AppliancePaths) -> list[str]:
    """What a backup of this unit leaves out, one line each. It only reads, and names a setting but never its value.

    A line for every portable setting whose value the archive format cannot hold, and one when config.yaml is a
    symbolic link or not a regular file. Call it after a backup and show the lines.
    """
    lines: list[str] = []
    env = read_env_map(paths.env_path)
    for key in PORTABLE_ENV_KEYS:
        if key in env:
            try:
                _portable_env_value(key, env[key])
            except ValueError:
                lines.append(f"The backup does not hold {key}: its value cannot be stored in a backup. Note it down separately.")
    try:
        left_out = not stat.S_ISREG(os.lstat(paths.config_path).st_mode)
    except OSError:
        left_out = False  # there is no config.yaml
    if left_out:
        lines.append("The backup does not hold config.yaml: it is a symbolic link or not a regular file.")
    return lines


def _read_archive_bytes(src_archive: Path) -> bytes:
    try:
        fd = os.open(src_archive, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise ValueError(f"Backup archive cannot be opened as a plain file: {exc.strerror or exc}") from exc
    with os.fdopen(fd, "rb") as fh:
        if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):
            raise ValueError("Backup archive is not a regular file")
        data = fh.read(_ARCHIVE_FILE_MAX + 1)
    if len(data) > _ARCHIVE_FILE_MAX:
        raise ValueError("Refusing identity archive: the file is larger than 8 MiB")
    if not data.startswith(b"\x28\xb5\x2f\xfd"):  # zstd frame magic; the zstd tool would also unpack gzip, xz or lz4
        raise ValueError("Backup archive is damaged or is not an identity backup")
    return data


def _unzstd_bounded(src: Path, limit: int) -> bytes:
    """Decompress a .zst file into memory; refuse anything that unpacks to more than `limit` bytes."""
    try:
        proc = subprocess.Popen(
            ["zstd", "-dc", "--", str(src)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
    except OSError as exc:
        raise ValueError(f"Backup archive could not be unpacked: {exc.strerror or exc}") from exc
    watchdog = threading.Timer(20.0, proc.kill)
    watchdog.start()
    try:
        data = proc.stdout.read(limit + 1) if proc.stdout is not None else b""
        if len(data) > limit:
            proc.kill()  # still unpacking: never let it run on
    finally:
        watchdog.cancel()
        if proc.stdout is not None:
            proc.stdout.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if len(data) > limit:
        raise ValueError("Refusing identity archive: it unpacks to more than 4 MiB")
    if proc.returncode != 0:
        raise ValueError("Backup archive is damaged or is not an identity backup")
    return data


def _stage_identity_archive(src_archive: Path, stage: Path) -> dict[str, Path]:
    """Unpack an untrusted archive inside `stage` and return {member: path} for its members.

    The archive is copied off the media first and only that copy is read. Its tar stream is size-bounded and
    handed to tar on stdin, where tar never picks a second decompressor by itself. Member names must come from
    the allowlist, only those members are extracted, and each must be a plain file of at most 1 MiB.
    """
    copy = stage / "archive.tar.zst"
    copy.write_bytes(_read_archive_bytes(src_archive))
    tar_bytes = _unzstd_bounded(copy, _ARCHIVE_TOTAL_MAX + 1024 * 1024)
    copy.unlink()

    damaged = "Backup archive is damaged or is not an identity backup"
    try:
        listing = subprocess.run(["tar", "-tf", "-"], input=tar_bytes, capture_output=True, check=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        raise ValueError(damaged) from None

    allowed = {*IDENTITY_FILES, ARCHIVE_ENV_MEMBER, ARCHIVE_MANIFEST_MEMBER, ARCHIVE_LEGACY_ENV_MEMBER}
    stored_names: list[str] = []
    members: list[str] = []
    for member in listing.decode("utf-8", "replace").split("\n"):
        norm = member
        while norm.startswith("./"):
            norm = norm[2:]
        if not norm or norm.endswith("/"):
            continue
        if norm not in allowed:
            shown = re.sub(r"[^A-Za-z0-9 ._:+/-]", "", member)[:64]
            raise ValueError(f"Refusing unexpected path in identity archive: '{shown}'")
        if member not in stored_names:
            stored_names.append(member)
        if norm not in members:
            members.append(norm)
    if not members:
        raise ValueError("Identity archive contains no valid Keystone files")

    files_root = stage / "files"
    (files_root / "state" / "aiport").mkdir(parents=True)
    try:
        subprocess.run(
            ["tar", "-xf", "-", "-C", str(files_root), "--no-same-owner", "--no-same-permissions", "--", *stored_names],
            input=tar_bytes,
            capture_output=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        raise ValueError(damaged) from None

    staged = {rel: _staged_regular_file(files_root, rel) for rel in members}
    total = 0
    for rel, path in staged.items():
        size = os.lstat(path).st_size
        if size > _ARCHIVE_MEMBER_MAX:
            raise ValueError(f"Refusing identity archive member '{rel}': larger than 1 MiB")
        total += size
    if total > _ARCHIVE_TOTAL_MAX:
        raise ValueError("Refusing identity archive: it unpacks to more than 4 MiB")
    return staged


def _checked_portable_value(key: str, raw: str) -> str:
    try:
        return _portable_env_value(key, raw)
    except ValueError as exc:
        raise ValueError(f"Refusing identity archive: {exc}") from None


def _inspect_staged_archive(paths: AppliancePaths, src_archive: Path, stage: Path) -> dict[str, Any]:
    staged = _stage_identity_archive(src_archive, stage)
    hashes = {rel: _sha256_file(path) for rel, path in staged.items()}
    settings: dict[str, str] = {}
    ignored: list[str] = []
    warnings: list[str] = []
    created = source_host = ""
    exact = False
    absent: list[str] = []

    if ARCHIVE_MANIFEST_MEMBER in staged:
        fmt = ARCHIVE_FORMAT
        if ARCHIVE_LEGACY_ENV_MEMBER in staged:
            raise ValueError("Refusing identity archive: a whole .env beside a manifest")
        try:
            manifest = json.loads(staged[ARCHIVE_MANIFEST_MEMBER].read_text(encoding="utf-8"))
        except (ValueError, RecursionError):
            raise ValueError("Refusing identity archive: its manifest cannot be read") from None
        if not isinstance(manifest, dict) or manifest.get("kind") != "keystone-identity":
            raise ValueError("Refusing identity archive: its manifest is not a Keystone identity manifest")
        declared = manifest.get("format")
        if isinstance(declared, int) and not isinstance(declared, bool) and declared > ARCHIVE_FORMAT:
            raise ValueError("This backup was made by newer appliance software. Update this unit, then restore.")
        if declared != ARCHIVE_FORMAT or isinstance(declared, bool):
            raise ValueError("Refusing identity archive: unsupported format in its manifest")
        want = manifest.get("files")
        payload = {rel: digest for rel, digest in hashes.items() if rel != ARCHIVE_MANIFEST_MEMBER}
        if not isinstance(want, dict) or set(want) != set(payload):
            raise ValueError("Refusing identity archive: its files do not match its manifest")
        for rel, digest in payload.items():
            if want[rel] != digest:
                raise ValueError(f"Refusing identity archive: '{rel}' does not match its manifest (damaged or altered)")
        created = _display_text(manifest.get("created") or "")
        source_host = _display_text(manifest.get("source_host") or "")
        if manifest.get("exact_settings") is True:
            # A rollback copy. What only such a copy may do (empty a setting, remove a state file that a restore
            # added) is done only for a copy read from this unit's own identity-rollback/ folder, which is root
            # only: anyone can put a file with this marker on a stick.
            if _in_own_rollback_dir(paths, src_archive):
                exact = True
                gone = manifest.get("absent_files")
                if isinstance(gone, list):
                    # State files that did not exist when the copy was made. config.yaml is never removed.
                    absent = [rel for rel in IDENTITY_FILES if rel.startswith("state/") and rel in gone and rel not in staged]
            else:
                warnings.append(_ROLLBACK_ELSEWHERE_WARNING)
        if ARCHIVE_ENV_MEMBER in staged:
            try:
                env_text = staged[ARCHIVE_ENV_MEMBER].read_text(encoding="utf-8")
            except UnicodeDecodeError:
                raise ValueError("Refusing identity archive: identity.env is not text") from None
            for line in env_text.split("\n"):
                if not line:
                    continue
                m = _IDENTITY_ENV_LINE.fullmatch(line)
                if not m or m.group(1) not in PORTABLE_ENV_KEYS or m.group(1) in settings:
                    raise ValueError("Refusing identity archive: identity.env may hold each portable setting once and nothing else")
                settings[m.group(1)] = _checked_portable_value(m.group(1), m.group(2))
        omitted = manifest.get("omitted_settings")
        for key in omitted if isinstance(omitted, list) else []:
            if key in PORTABLE_ENV_KEYS:
                warnings.append(f"The backup does not hold {key} (its value could not be stored). Check it on this unit.")
    else:
        fmt = 1
        if ARCHIVE_ENV_MEMBER in staged:
            raise ValueError("Refusing identity archive: identity.env without a manifest")
        if ARCHIVE_LEGACY_ENV_MEMBER in staged:
            # An old archive carries the old unit's whole .env. It is a source for the portable keys only and
            # is never installed as a file.
            try:
                old_env = read_env_map(staged[ARCHIVE_LEGACY_ENV_MEMBER])
            except UnicodeDecodeError:
                raise ValueError("Refusing identity archive: its .env is not text") from None
            for key in PORTABLE_ENV_KEYS:
                if key in old_env:
                    settings[key] = _checked_portable_value(key, old_env[key])
            ignored = sorted(
                k for k in old_env if k not in PORTABLE_ENV_KEYS and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", k)
            )[:64]
            if _PG_ADMIN_KEY in old_env:
                warnings.append(_OLD_BACKUP_WARNING)

    files = [rel for rel in IDENTITY_FILES if rel in staged]
    if not files and not any(settings.values()):
        raise ValueError("Identity archive contains no valid Keystone files")
    local_env = read_env_map(paths.env_path)
    unkept: list[str] = []
    for key, value in settings.items():
        replaced = value != "" or (exact and key != "KEYSTONE_CONTROLLER_IP")  # as apply_identity_restore decides
        mine = local_env.get(key, "")
        if replaced and mine and mine != value:
            try:
                _portable_env_value(key, mine)
            except ValueError:
                # The rollback copy leaves such a value out (omitted_settings), so the restore cannot be undone for it.
                unkept.append(key)
    # In front of the other warnings: this loss is the one that nothing undoes, and a short screen shows the first ones.
    warnings[:0] = [
        f"This unit's {key} cannot be kept in the rollback copy. Restoring replaces it for good: note it down first."
        for key in unkept
    ]
    if "config.yaml" in staged:
        try:
            YamlConfigEditor(staged["config.yaml"]).validate()
        except Exception:  # noqa: BLE001 - whatever the YAML parser makes of hostile input
            raise ValueError("Refusing identity archive: its config.yaml is not a valid configuration file") from None

    return {
        "archive": _display_text(src_archive.name),
        "format": fmt,
        "created": created,
        "source_host": source_host,
        "files": files,
        "settings": settings,
        "ignored_keys": ignored,
        "controller_ip": settings.get("KEYSTONE_CONTROLLER_IP", ""),
        "local_controller_ip": local_env.get("KEYSTONE_CONTROLLER_IP", ""),
        "warnings": warnings,
        "unkept_settings": unkept,
        "sha256": {rel: hashes[rel] for rel in files},
        "exact_settings": exact,
        "absent_files": absent,
        "stage_dir": str(stage),
    }


def inspect_identity_archive(paths: AppliancePaths, src_archive: Path) -> dict[str, Any]:
    """Check an identity archive from removable media completely, changing nothing on the unit.

    The archive is copied into a private 0700 directory under keystone_dir and unpacked there, so the bytes
    checked are the bytes apply_identity_restore writes. Refused before anything is touched: a member name
    outside the allowlist, anything but a plain file, a member over 1 MiB or more than 4 MiB in all, a manifest
    whose format or hashes do not fit, a whole .env beside a manifest, a non-portable key in identity.env, a
    value that is not a valid address, flag or key, or a config.yaml that does not load. An old archive (a whole
    .env, no manifest) is accepted; only the portable keys are read from its .env.

    Returns a dict for the confirmation screen: archive, format (2, or 1 for an old archive), created,
    source_host, files, settings ({portable key: value}), ignored_keys, controller_ip, local_controller_ip,
    warnings, unkept_settings, sha256, exact_settings, absent_files, stage_dir. Hand it to apply_identity_restore or
    discard_inspected_identity; both remove the private copy. Raises ValueError with the reason
    (FileNotFoundError when there is no such file).

    exact_settings is True and absent_files lists state files to remove only for a rollback copy that lies in
    this unit's own identity-rollback/ folder (real paths compared; the folder is not created here). A rollback
    copy anywhere else is treated as an ordinary backup, and a warning says so. unkept_settings names each
    setting of this unit that the restore would replace and that the rollback copy cannot hold; a warning at
    the front of the list says so for each.
    """
    if not src_archive.is_file():
        raise FileNotFoundError(f"Backup archive not found: {src_archive}")
    made_dir = not paths.keystone_dir.exists()
    paths.keystone_dir.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - 3600
    for stale in paths.keystone_dir.glob(_INSPECT_STAGE_PREFIX + "*"):
        # Private copies left behind by an interrupted restore.
        try:
            st = os.lstat(stale)
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode) and st.st_mtime < cutoff:
            shutil.rmtree(stale, ignore_errors=True)
    stage = Path(mkdtemp(prefix=_INSPECT_STAGE_PREFIX, dir=paths.keystone_dir))
    try:
        return _inspect_staged_archive(paths, src_archive, stage)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        if made_dir:
            try:
                paths.keystone_dir.rmdir()
            except OSError:
                pass
        raise


def inspect_latest_identity_on_usb(paths: AppliancePaths, usb_part: dict[str, str]) -> dict[str, Any]:
    """Inspect the newest keystone-identity-*.tar.zst on a USB partition. The stick is not needed afterwards."""

    def _newest(mount_dir: Path, label: str) -> Path:
        cands: list[tuple[float, Path]] = []
        for cand in mount_dir.glob("keystone-identity-*.tar.zst"):
            st = os.lstat(cand)
            if stat.S_ISREG(st.st_mode):
                cands.append((st.st_mtime, cand))
        if not cands:
            raise FileNotFoundError(f"No keystone-identity-*.tar.zst found on {label}")
        return max(cands)[1]

    mp = usb_part.get("mountpoint") or ""
    if mp and Path(mp).is_dir():
        return inspect_identity_archive(paths, _newest(Path(mp), mp))

    with _usb_mount(paths, usb_part["path"], "ro,nodev,nosuid,noexec") as tmp_mp:
        return inspect_identity_archive(paths, _newest(Path(tmp_mp), usb_part["path"]))


def _inspected_stage(paths: AppliancePaths, inspected: dict[str, Any]) -> Path | None:
    """The private directory of an inspect result, when it is one of ours and still there."""
    stage = Path(str(inspected.get("stage_dir") or "."))
    if os.path.abspath(stage.parent) != os.path.abspath(paths.keystone_dir):
        return None
    if not stage.name.startswith(_INSPECT_STAGE_PREFIX):
        return None
    if stage.is_symlink() or not stage.is_dir():
        return None
    return stage


def discard_inspected_identity(paths: AppliancePaths, inspected: dict[str, Any]) -> None:
    """Remove the private copy behind an inspect result that will not be applied (the operator said no)."""
    stage = _inspected_stage(paths, inspected)
    if stage is not None:
        shutil.rmtree(stage, ignore_errors=True)


def _install_identity_files(paths: AppliancePaths, src_root: Path, rels: list[str], done: list[str]) -> None:
    """Install staged identity files with the modes and owners the containers expect.

    `done` records progress: it names each file from the moment its write starts.
    """
    as_root = os.geteuid() == 0
    for rel in rels:
        src = _staged_regular_file(src_root, rel)
        if rel.startswith("state/"):
            mode, owner = 0o600, (KEYSTONE_UID, KEYSTONE_GID)
        else:
            mode, owner = 0o640, (0, KEYSTONE_GID)  # config.yaml: read by the container through its supplementary group
        done.append(rel)  # before the rename: an interrupt right after it must not hide this file from the put-back
        _install_restored_file(src, paths.keystone_dir / rel, mode=mode, owner=owner if as_root else None)

    if as_root and paths.state_dir.is_dir():
        for root_d, dirs, files in os.walk(paths.state_dir):
            os.chown(root_d, KEYSTONE_UID, KEYSTONE_GID, follow_symlinks=False)
            for name in (*dirs, *files):
                os.chown(os.path.join(root_d, name), KEYSTONE_UID, KEYSTONE_GID, follow_symlinks=False)


def _save_identity_rollback(paths: AppliancePaths) -> Path | None:
    """Archive the current identity as identity-rollback/pre-restore-<stamp>.tar.zst; keep the newest five."""
    bdir = _identity_rollback_dir(paths)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = bdir / f"pre-restore-{stamp}.tar.zst"
    serial = 1
    while dest.exists():
        serial += 1
        dest = bdir / f"pre-restore-{stamp}-{serial}.tar.zst"
    try:
        if not _write_identity_archive(paths, dest, exact=True):
            return None  # a bare directory: there is no previous identity
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    kept = sorted(bdir.glob("pre-restore-*.tar.zst"), key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    for old in kept[_ROLLBACK_KEEP:]:
        if old != dest:
            old.unlink(missing_ok=True)
    return dest


def _plain_file_or_gone(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return True


def _read_text_exact(path: Path) -> str:
    """The text of a file with its line endings as they are, so that writing it back gives the same bytes."""
    with path.open(encoding="utf-8", newline="") as fh:
        return fh.read()


def _put_back_identity(paths: AppliancePaths, rollback: Path | None, written: list[str], existed: dict[str, bool]) -> None:
    """Undo a part-written restore: previous files back from the rollback copy, files that were new removed."""
    back: list[str] = []
    if rollback is not None:
        # Our own copy, written a moment ago in a root-only directory: unpacked with the name, type and size checks,
        # but its contents are not judged. The unit's own config.yaml may be the broken file that was being replaced.
        stage = Path(mkdtemp(prefix=_INSPECT_STAGE_PREFIX, dir=paths.keystone_dir))
        try:
            staged = _stage_identity_archive(rollback, stage)
            back = [rel for rel in written if rel in staged]
            _install_identity_files(paths, stage / "files", back, [])
        finally:
            shutil.rmtree(stage, ignore_errors=True)
    # `written` names a file from the moment its write starts. A write always leaves a plain file, so an entry that
    # was there before, has no copy and is still something else (a link, a directory) was never replaced.
    lost = [
        rel for rel in written
        if rel not in back and existed.get(rel) and _plain_file_or_gone(paths.keystone_dir / rel)
    ]
    for rel in written:
        if rel not in back and not existed.get(rel):
            (paths.keystone_dir / rel).unlink(missing_ok=True)
    if lost:
        raise OSError(f"no rollback copy of {', '.join(lost)}")


def stop_keystone_container(paths: AppliancePaths) -> bool:
    """Stop the keystone container before its identity files change: while it runs it writes them again from memory.

    True when it was stopped. False when there is nothing to stop: no docker, no such container, or a sandbox
    without a runner. ValueError when it still runs or docker gives no answer in time; nothing was changed then.
    An interrupt (Ctrl-C) while it stops is passed on once the stop has finished and Keystone was started again.
    """
    try:
        stop = _run(paths, ["docker", "stop", "-t", "20", "keystone"], 60)
    except BaseException:
        # Interrupted (Ctrl-C) while Keystone stops. The stop may still go through, so let it finish and start
        # Keystone again: nothing has been written yet.
        if _run(paths, ["docker", "stop", "-t", "20", "keystone"], 60).rc == 0:
            _run(paths, ["docker", "start", "keystone"], 60)
        raise
    if stop.rc == 0:
        return True
    # A Keystone that still runs would rewrite device-state.json over the new one. Without docker, without such a
    # container or in a sandbox without a runner the answer is not "true": go on. A question that gets no answer
    # in time (a Docker that hangs) counts as still running.
    running = _run(paths, ["docker", "inspect", "-f", "{{.State.Running}}", "keystone"], 15)
    if running.rc == 124 or (running.rc == 0 and running.out.strip() == "true"):
        raise ValueError(f"Keystone could not be stopped (docker stop exit code {stop.rc}). Nothing was changed.")
    return False


def apply_identity_restore(paths: AppliancePaths, inspected: dict[str, Any]) -> dict[str, Any]:
    """Write an inspected identity archive onto this unit and report what happened.

    Order: stop the keystone container (while it runs it rewrites device-state.json), save a rollback copy of
    the current identity in identity-rollback/, make sure .env holds this unit's own database key and defaults,
    install the identity files and config.yaml, then set the portable .env keys in one write. Nothing else in
    .env is touched, and an empty value in the archive never replaces a value this unit has. A rollback copy
    read from this unit's own identity-rollback/ folder is the exception, so that restoring it undoes a restore:
    it puts back what was empty (except the console address) and removes the state files that were absent when
    it was made; config.yaml is never removed. If a write fails or is interrupted the previous identity and
    .env are put back and Keystone is started again; a failure is raised as RuntimeError, an interrupt as
    itself. One restore runs at a time: a second one is refused with ValueError. So is a restore whose
    `docker stop` failed while the container still runs, before anything is written or saved.

    This does not reconcile and does not start Keystone: the caller reloads (database up, reconcile, recreate
    Keystone), which is what keystone.service's reload does.

    Returns: archive, format, created, source_host, files_restored, files_removed, settings_applied,
    settings_kept_local, ignored_keys, controller_ip_before, controller_ip, rollback_path ("" when there was
    nothing to save), keystone_stopped, warnings.
    """
    stage = _inspected_stage(paths, inspected)
    if stage is None:
        raise ValueError("This backup check is no longer valid. Inspect the backup again.")
    lock_fd = -1
    try:
        files_root = stage / "files"
        files = [rel for rel in IDENTITY_FILES if rel in (inspected.get("files") or [])]
        checked = inspected.get("sha256") or {}
        for rel in files:
            if _sha256_file(_staged_regular_file(files_root, rel)) != checked.get(rel):
                raise ValueError("The inspected copy of this backup has changed. Inspect the backup again.")
        settings = {
            key: _checked_portable_value(key, str(value))
            for key, value in (inspected.get("settings") or {}).items()
            if key in PORTABLE_ENV_KEYS
        }
        # An empty value never replaces a local one, except from a rollback copy, which records what was empty so
        # that restoring it undoes a restore. The console address is never emptied: Compose does not start without it.
        exact = inspected.get("exact_settings") is True
        applied = {
            key: value
            for key, value in settings.items()
            if value != "" or (exact and key != "KEYSTONE_CONTROLLER_IP")
        }

        paths.keystone_dir.mkdir(parents=True, exist_ok=True)
        aiport_dir = paths.state_dir / "aiport"
        aiport_dir.mkdir(parents=True, exist_ok=True)
        if aiport_dir.is_symlink():
            # state/ belongs to the container user, which must not be able to redirect a root-run restore.
            raise ValueError(f"Refusing to restore into symlinked directory: {aiport_dir}")
        # One restore at a time (tty1 and the CLI can both start one): two would interleave their writes. The lock
        # is on the rollback directory itself and goes when this process does.
        lock_fd = os.open(_identity_rollback_dir(paths), os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another restore is running on this unit. Nothing was changed.") from None
        env_before = read_env_map(paths.env_path)

        stopped = stop_keystone_container(paths)
        try:
            rollback = _save_identity_rollback(paths)
        except BaseException as exc:  # also Ctrl-C: nothing has been written yet, so Keystone runs on
            if stopped:
                _run(paths, ["docker", "start", "keystone"], 60)
            if not isinstance(exc, Exception):
                raise
            raise RuntimeError(f"Could not save a rollback copy of the current identity ({exc}). Nothing was changed.") from exc

        existed = {rel: os.path.lexists(paths.keystone_dir / rel) for rel in files}
        # Only a rollback copy names files to remove: the state files a restore added, so that restoring it is a
        # whole undo. config.yaml is never among them.
        gone = inspected.get("absent_files") if exact else None
        surplus = [
            rel for rel in IDENTITY_FILES
            if rel.startswith("state/") and rel not in files and rel in (gone if isinstance(gone, list) else [])
            and os.path.lexists(paths.keystone_dir / rel)
        ]
        removed: list[str] = []
        written: list[str] = []
        env_text: str | None = None
        try:
            ensure_initial_env(paths)  # a bare directory gets its own key and defaults; none is ever imported
            _install_identity_files(paths, files_root, files, written)
            for rel in surplus:
                removed.append(rel)  # noted first, like a write; the rollback copy taken above holds a plain file
                (paths.keystone_dir / rel).unlink(missing_ok=True)
            if applied:
                env_text = _read_text_exact(paths.env_path)
                update_env_file(paths.env_path, applied)  # last, and atomic: .env is either as before or complete
        except BaseException as exc:  # also Ctrl-C or SystemExit: never leave a half-written identity behind
            reason = str(exc) if isinstance(exc, Exception) else type(exc).__name__
            try:
                _put_back_identity(paths, rollback, [*written, *removed], {**existed, **dict.fromkeys(removed, True)})
                if env_text is not None and _read_text_exact(paths.env_path) != env_text:
                    # An interrupt can arrive just after .env was replaced: the files alone would be half an undo.
                    _atomic_write_text(paths.env_path, env_text, mode=0o600)
            except Exception as undo_exc:
                raise RuntimeError(
                    f"Restore failed ({reason}) and the previous identity could not be put back ({undo_exc}). "
                    f"Rollback copy: {rollback or 'none'}"
                ) from exc
            if stopped:
                _run(paths, ["docker", "start", "keystone"], 60)
            if not isinstance(exc, Exception):
                raise  # the interrupt itself, now that the previous identity is back
            raise RuntimeError(f"Restore failed, previous identity put back: {exc}") from exc

        env_after = read_env_map(paths.env_path)
        return {
            "archive": _display_text(inspected.get("archive") or ""),
            "format": inspected.get("format"),
            "created": _display_text(inspected.get("created") or ""),
            "source_host": _display_text(inspected.get("source_host") or ""),
            "files_restored": written,
            "files_removed": removed,
            "settings_applied": [key for key in PORTABLE_ENV_KEYS if key in applied],
            "settings_kept_local": sorted(key for key in env_after if key not in applied),
            "ignored_keys": [_display_text(key) for key in (inspected.get("ignored_keys") or [])],
            "controller_ip_before": env_before.get("KEYSTONE_CONTROLLER_IP", ""),
            "controller_ip": env_after.get("KEYSTONE_CONTROLLER_IP", ""),
            "rollback_path": str(rollback) if rollback else "",
            "keystone_stopped": stopped,
            "warnings": [str(text) for text in (inspected.get("warnings") or [])],
        }
    finally:
        if lock_fd >= 0:
            os.close(lock_fd)  # also drops the lock
        shutil.rmtree(stage, ignore_errors=True)


def format_identity_restore_report(report: dict[str, Any]) -> list[str]:
    """Plain lines for an apply_identity_restore report (setting names only, never a value except the console address)."""
    made = " ".join(part for part in (report.get("source_host"), report.get("created")) if part)
    kind = "old format" if report.get("format") == 1 else f"format {report.get('format')}"
    lines = [f"Backup: {report.get('archive') or 'archive'} ({kind}{', from ' + made if made else ''})"]
    lines.append(f"Restored files: {', '.join(report.get('files_restored') or []) or 'none'}")
    if report.get("files_removed"):
        lines.append(f"Removed files (not part of the saved identity): {', '.join(report['files_removed'])}")
    lines.append(f"Settings taken from the backup: {', '.join(report.get('settings_applied') or []) or 'none'}")
    before, after = report.get("controller_ip_before") or "not set", report.get("controller_ip") or "not set"
    lines.append(f"Protect console: {after}" + ("" if before == after else f" (was {before})"))
    lines.append(f"Kept from this unit: {', '.join(report.get('settings_kept_local') or []) or 'nothing'}")
    if report.get("ignored_keys"):
        lines.append(f"Ignored in the old backup: {', '.join(report['ignored_keys'])}")
    lines.append(f"Rollback copy of the previous identity: {report.get('rollback_path') or 'none (there was none)'}")
    lines.extend(f"Warning: {text}" for text in report.get("warnings") or [])
    return lines


def reload_keystone_service(paths: AppliancePaths) -> tuple[str, str]:
    """Finish a restore: reload keystone.service when it is active, so the unit reconciles and recreates Keystone.

    Returns ("reloaded" | "inactive" | "failed", one line for the operator).
    """
    if _run(paths, ["systemctl", "is-active", "--quiet", "keystone.service"], 15).rc != 0:
        return "inactive", "Start or reload keystone.service to finish."
    res = _run(paths, ["systemctl", "reload", "keystone.service"], 900)
    if res.rc == 0:
        return "reloaded", "keystone.service reloaded: database checked, Keystone recreated."
    if res.rc == 124:
        return "failed", "keystone.service is still reloading. Check: systemctl status keystone.service"
    return "failed", "keystone.service did not reload. Check: journalctl -u keystone"


def factory_reset_adoption_identity(paths: AppliancePaths, *, stop_keystone: bool = False) -> Path | None:
    """Save a timestamped rollback backup in identity-rollback/, then clear Protect adoption certs/tokens.

    It holds the lock of a restore from start to end, so the two never write the identity at the same time:
    while a restore runs this raises ValueError and changes nothing.

    stop_keystone: stop the keystone container first, under that lock; a Keystone that runs on writes the identity
    back from its memory (the tty1 console stops it itself). If it cannot be stopped this raises ValueError and
    changes nothing. After the reset Keystone stays stopped and the caller reloads, as after a restore. If the
    reset fails, Keystone is started again before the failure is passed on.
    """
    backup_path: Path | None = None
    lock_fd = os.open(_identity_rollback_dir(paths), os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A restore is running on this unit. Nothing was changed.") from None
        stopped = stop_keystone and stop_keystone_container(paths)
        try:
            targets = [rel for rel in IDENTITY_FILES if rel.startswith("state/") and (paths.keystone_dir / rel).is_file()]
            if targets:
                bdir = _identity_rollback_dir(paths)
                stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
                backup_path = bdir / f"pre-reset-identity-{stamp}.tar.zst"
                create_identity_archive(paths, backup_path)
                for rel in targets:
                    (paths.keystone_dir / rel).unlink(missing_ok=True)
        except BaseException:  # also Ctrl-C: no reload follows a reset that did not go through
            if stopped:
                _run(paths, ["docker", "start", "keystone"], 60)
            raise
    finally:
        os.close(lock_fd)  # also drops the lock
    return backup_path


def _clear_dir_children(directory: Path, *, keep_dirs: frozenset[str] = frozenset()) -> list[str]:
    """Delete every file, symlink, and subdirectory inside `directory`, except real directories in `keep_dirs`."""
    cleared: list[str] = []
    if not directory.is_dir() or directory.is_symlink():
        return cleared
    for child in sorted(directory.iterdir(), key=lambda p: p.name):
        if child.name in keep_dirs and child.is_dir() and not child.is_symlink():
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)
        cleared.append(child.name)
    return cleared


def _stop_container_for_reset(paths: AppliancePaths, name: str, *, remove: bool = False) -> bool:
    """Stop (and optionally remove) a Docker container; raise ValueError if Docker hangs or it refuses to stop."""
    stop = _run(paths, ["docker", "stop", "-t", "20", name], 60)
    stopped = stop.rc == 0
    if not stopped:
        running = _run(paths, ["docker", "inspect", "-f", "{{.State.Running}}", name], 15)
        if running.rc == 124 or (running.rc == 0 and running.out.strip() == "true"):
            raise ValueError(f"Container {name} could not be stopped (docker stop exit code {stop.rc}). Nothing was changed.")
    if remove:
        _run(paths, ["docker", "rm", "-f", name], 30)
    return stopped


def factory_reset_full_deployment(
    paths: AppliancePaths,
    *,
    stop_services: bool = False,
    stop_interview_service: bool = True,
    reset_network: bool = True,
) -> dict[str, Any]:
    """Permanently wipe ALL previous deployment data, secrets, certs, DB, transcripts, rollbacks & PIN for a new deployment.

    Unlike `factory_reset_adoption_identity` (which only clears Protect mTLS certs and saves a rollback copy),
    this resets the entire appliance to clean out-of-the-box factory defaults while keeping the ~18 GB of
    pre-downloaded AI model caches (`state/models/`, `whisper-cache/`, `ollama/models/`) and `nvdriver` intact:
      - Clears all `state/` files & subdirectories (Protect mTLS keys, tokens, faces, `state/interview/` SQLite &
        generated HTML/PDF/ZIP reports, `.vision-auto-enabled`, `.aiport2-ip-alias`, `gpu-topology.json`) except `state/models/`
      - Clears `state-aiport-2/`, removes any active 2nd Virtual AI Port IP alias, and tears down `keystone-aiport-2`
      - Wipes `pgdata/` (PostgreSQL `Find Anything` vector search database) and generates a brand-new random DB password
      - Deletes `ollama/id_ed25519` & `ollama/id_ed25519.pub` instance keys (preserving `ollama/models/` weights)
      - Restores `config.yaml` from `config.default.yaml` and rewrites `.env` from scratch (clearing API keys, Protect IP,
        trusted peers, pinned advertise IP, and manual GPU pins)
      - Deletes ALL `identity-rollback/*` archives, `network-backup/*`, `network-last-apply.json`, `firewall-synced.json`,
        `reconcile-status.json`, `tty1-pin-lock`, old UFW Protect/peer/web rules, resets hostname to `keystone-ai`,
        resets static NIC back to DHCP (when `reset_network=True` and drivable), and resets `appliance.json`
        (`setup_completed=False`, Admin PIN disabled) so `tty1` opens Step 1/4 of the First-Boot Guided Setup Wizard.
    """
    rdir = _identity_rollback_dir(paths)
    lock_fd = os.open(rdir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A restore or reset is running on this unit. Nothing was changed.") from None

        stopped_ks = False
        if stop_services:
            stopped_ks = _stop_container_for_reset(paths, "keystone", remove=True)
            try:
                _stop_container_for_reset(paths, "keystone-postgres", remove=True)
            except BaseException:
                if stopped_ks:
                    _run(paths, ["docker", "start", "keystone"], 60)
                raise
            aiport_yml = paths.keystone_dir / "docker-compose.aiport.yml"
            if aiport_yml.is_file():
                _run(
                    paths,
                    ["docker", "compose", "--project-directory", str(paths.keystone_dir), "-f", str(aiport_yml), "down"],
                    60,
                )
            if stop_interview_service:
                _run(paths, ["systemctl", "stop", "keystone-interview.service"], 30)

        # Read previous deployment endpoints BEFORE wiping .env / state / appliance.json so IP aliases & UFW rules
        # from the old site can be removed even if .env was damaged.
        try:
            prev_env = read_env_map(paths.env_path)
        except (OSError, UnicodeDecodeError, ValueError):
            prev_env = {}
        prev_meta = load_appliance_meta(paths)

        # 1. Remove active 2nd Virtual AI Port secondary IP alias if present.
        alias_marker = paths.state_dir / ".aiport2-ip-alias"
        removed_alias = ""
        old_cidr, old_iface = "", ""
        if alias_marker.is_file():
            with contextlib.suppress(OSError):
                parts = alias_marker.read_text(encoding="utf-8", errors="ignore").strip().split()
                if len(parts) == 2:
                    old_cidr, old_iface = parts[0], parts[1]
        if old_cidr and old_iface:
            _run(paths, ["ip", "addr", "del", old_cidr, "dev", old_iface], 10)
            removed_alias = f"{old_cidr} on {old_iface}"
        ap2_ip = prev_env.get("KEYSTONE_AIPORT_IP", "").strip()
        if ap2_ip:
            with contextlib.suppress(ValueError):
                ipaddress.IPv4Address(ap2_ip)
                ap2_iface = prev_env.get("KEYSTONE_AIPORT_PARENT_IFACE", "").strip() or prev_meta.network_iface.strip()
                prefix = 24
                if prev_env.get("KEYSTONE_AIPORT_SUBNET", "").strip():
                    with contextlib.suppress(ValueError):
                        prefix = ipaddress.IPv4Network(prev_env["KEYSTONE_AIPORT_SUBNET"].strip(), strict=False).prefixlen
                cand_cidr = f"{ap2_ip}/{prefix}"
                if ap2_iface and (cand_cidr, ap2_iface) != (old_cidr, old_iface):
                    _run(paths, ["ip", "addr", "del", cand_cidr, "dev", ap2_iface], 10)
                    removed_alias = removed_alias or f"{cand_cidr} on {ap2_iface}"

        # 2. Remove UFW firewall allow rules scoped to the previous deployment's Protect Console, peers & web UI.
        ufw_removed = 0
        if paths.runner is not None or paths.root_prefix == Path("/"):
            ufw_bin = _find_ufw(paths)
            if ufw_bin:
                del_rules: list[list[str]] = list(_stale_rules(paths, ApplianceSettings(controller_ip="", trusted_peers="")))
                prev_ctrl = prev_env.get("KEYSTONE_CONTROLLER_IP", "").strip()
                prev_peers = prev_env.get("KEYSTONE_CONTROLLER_TRUSTED_PEERS", "").strip()
                if prev_ctrl:
                    for r in _source_rules(ApplianceSettings(controller_ip=prev_ctrl, trusted_peers=prev_peers)):
                        gone = ["delete", *r[: r.index("comment")]]
                        if gone not in del_rules:
                            del_rules.append(gone)
                for extra_rule in (
                    ["delete", "allow", "8088/tcp"],
                    ["delete", "allow", "8090/tcp"],
                    ["delete", "allow", "8554/tcp"],
                    ["delete", "allow", "18000:18001/udp"],
                    ["delete", "allow", "8889/tcp"],
                    ["delete", "allow", "8189/udp"],
                    ["delete", "allow", "8892/tcp"],
                    ["delete", "allow", "1935/tcp"],
                    ["delete", "allow", "8890/udp"],
                ):
                    if extra_rule not in del_rules:
                        del_rules.append(extra_rule)
                for rule in del_rules:
                    res = _run(paths, [ufw_bin, *rule], 15)
                    if res.rc == 0:
                        ufw_removed += 1
                    if res.rc == 124:
                        break
                _run(paths, [ufw_bin, "allow", "22/tcp"], 15)

        # 3. Return static network interface to DHCP for plug-and-play deployment at the new site (when drivable).
        net_note = "DHCP default"
        if reset_network:
            iface = prev_meta.network_iface.strip()
            if not iface and paths.root_prefix == Path("/") and paths.runner is None:
                iface = detect_default_route()[0]
            if iface:
                probe = probe_network(paths, iface)
                if probe.drivable and probe.saved is not None and probe.saved.mode == "static":
                    net_rep = apply_network(paths, ApplianceSettings(network_iface=iface, network_mode="dhcp"))
                    net_note = net_rep.headline or f"{iface} -> {net_rep.status}"
                elif probe.saved is not None:
                    net_note = f"{iface} ({probe.saved.mode.upper()})"

        # 4. Reset appliance OS hostname to default "keystone-ai".
        host_step = apply_hostname(paths, ApplianceSettings(system_hostname="keystone-ai"))

        # 5. Wipe state/ (keeping ONLY state/models/), state-aiport-2/, pgdata/, and ollama/id_ed25519*.
        paths.state_dir.mkdir(parents=True, exist_ok=True)
        state_cleared = _clear_dir_children(paths.state_dir, keep_dirs=frozenset({"models"}))
        for sub_name in ("aiport", "interview"):
            sub_dir = paths.state_dir / sub_name
            sub_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(sub_dir, 0o700)
                os.chown(sub_dir, KEYSTONE_UID, KEYSTONE_GID)
        with contextlib.suppress(OSError):
            os.chmod(paths.state_dir, 0o700)
            os.chown(paths.state_dir, KEYSTONE_UID, KEYSTONE_GID)

        ap2_dir = paths.keystone_dir / "state-aiport-2"
        ap2_cleared = _clear_dir_children(ap2_dir)
        if ap2_dir.is_dir():
            with contextlib.suppress(OSError):
                os.chmod(ap2_dir, 0o700)
                os.chown(ap2_dir, KEYSTONE_UID, KEYSTONE_GID)

        pg_dir = paths.keystone_dir / "pgdata"
        pg_cleared = _clear_dir_children(pg_dir)
        if pg_dir.is_dir():
            with contextlib.suppress(OSError):
                os.chmod(pg_dir, 0o700)

        ollama_keys_removed = 0
        ollama_dir = paths.keystone_dir / "ollama"
        if ollama_dir.is_dir():
            for kname in ("id_ed25519", "id_ed25519.pub"):
                kp = ollama_dir / kname
                if kp.exists() or kp.is_symlink():
                    kp.unlink(missing_ok=True)
                    ollama_keys_removed += 1

        # 6. Restore clean config.yaml from config.default.yaml & regenerate .env from scratch with new DB password.
        default_cfg = (
            paths.default_config_path.read_text(encoding="utf-8")
            if paths.default_config_path.is_file()
            else "state_dir: /state\nlog_level: INFO\n"
        )
        _atomic_write_text(paths.config_path, default_cfg, mode=0o640, preserve_owner=False)
        with contextlib.suppress(OSError):
            os.chown(paths.config_path, 0, KEYSTONE_GID)

        paths.env_path.unlink(missing_ok=True)
        ensure_initial_env(paths)

        # 7. Wipe ALL rollback archives, network backups/journals, firewall records, PIN locks & appliance.json.
        rollbacks_removed = len(_clear_dir_children(rdir))
        etc_dir = paths.appliance_state_path.parent
        shutil.rmtree(etc_dir / netlib.BACKUP_DIR_NAME, ignore_errors=True)
        for fname in (
            netlib.JOURNAL_FILE_NAME,
            FIREWALL_RECORD_NAME,
            RECONCILE_STATUS_NAME,
            "tty1-pin-lock",
        ):
            (etc_dir / fname).unlink(missing_ok=True)

        save_appliance_meta(paths, ApplianceMeta())

        if stop_services and stop_interview_service:
            _run(paths, ["systemctl", "try-restart", "keystone-interview.service"], 30)

        return {
            "state_cleared": state_cleared,
            "aiport2_cleared": len(ap2_cleared),
            "aiport2_alias_removed": removed_alias,
            "pgdata_wiped": bool(pg_cleared) or pg_dir.is_dir(),
            "rollbacks_removed": rollbacks_removed,
            "ollama_keys_removed": ollama_keys_removed,
            "ufw_rules_removed": ufw_removed,
            "hostname": "keystone-ai",
            "hostname_warning": host_step.warning,
            "network_note": net_note,
            "models_preserved": (paths.state_dir / "models").is_dir(),
        }
    finally:
        os.close(lock_fd)


def format_factory_reset_report(report: dict[str, Any]) -> list[str]:
    """Human-readable summary lines after `factory_reset_full_deployment`."""
    cleared = report.get("state_cleared") or []
    lines = [
        f"Protect identity, faces & transcripts wiped: {len(cleared)} state item(s) cleared",
        "PostgreSQL Find Anything database (pgdata/): WIPED & new random DB admin key generated",
        "Configuration (.env, config.yaml, license plates, API keys & Admin PIN): RESET TO FACTORY DEFAULT",
        f"Identity rollback archives & network history cleared: {report.get('rollbacks_removed', 0)} archive(s) deleted",
        f"Hostname & network: {report.get('hostname', 'keystone-ai')} | {report.get('network_note', 'DHCP default')}",
        f"Pre-cached GPU AI models (state/models, whisper-cache, ollama/models): {'KEPT INTACT' if report.get('models_preserved') else 'READY TO DOWNLOAD'}",
        "Next step: Complete the 4-Step First-Boot Guided Setup Wizard for the new deployment.",
    ]
    if report.get("aiport2_alias_removed"):
        lines.insert(3, f"2nd Virtual AI Port IP alias removed: {report['aiport2_alias_removed']}")
    if report.get("hostname_warning"):
        lines.append(f"Warning: {report['hostname_warning']}")
    return lines


_SYSTEM_MOUNTS = ("/", "/boot", "/efi", "/usr", "/var", "/home", "[SWAP]")


def _lsblk_mounts(node: dict[str, Any]) -> list[str]:
    mps = node.get("mountpoints")
    if mps is None:
        mps = [node.get("mountpoint")]
    return [str(m) for m in mps if m]


def _holds_system(node: dict[str, Any]) -> bool:
    """True when this lsblk node or anything below it (partition, LUKS, LVM) carries a system mount."""
    if any(m in _SYSTEM_MOUNTS or m.startswith("/boot/") for m in _lsblk_mounts(node)):
        return True
    return any(_holds_system(c) for c in node.get("children") or [])


def list_removable_usb_partitions() -> list[dict[str, str]]:
    """Detect removable USB block partitions suitable for backup/restore."""
    try:
        res = subprocess.run(
            # MOUNTPOINTS (util-linux 2.37+) lists every mount; MOUNTPOINT shows one, not always "/".
            ["lsblk", "-J", "-o", "NAME,PATH,SIZE,FSTYPE,RM,HOTPLUG,TRAN,MOUNTPOINT,MOUNTPOINTS,LABEL"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if res.returncode != 0:
            return []
        tree = json.loads(res.stdout)
    except Exception:
        return []

    parts: list[dict[str, str]] = []

    def _walk(nodes: list[dict[str, Any]], parent_usb: bool = False) -> None:
        for n in nodes:
            is_usb = parent_usb or str(n.get("tran") or "").lower() == "usb" or bool(n.get("rm")) or bool(n.get("hotplug"))
            fstype = str(n.get("fstype") or "").strip()
            children = n.get("children") or []
            if is_usb and fstype and not children and fstype not in {"swap", "squashfs", "erofs"}:
                parts.append(
                    {
                        "path": str(n.get("path") or f"/dev/{n.get('name')}"),
                        "size": str(n.get("size") or ""),
                        "fstype": fstype,
                        "mountpoint": (_lsblk_mounts(n) or [""])[0],
                        "label": str(n.get("label") or n.get("name") or "USB"),
                    }
                )
            if children:
                _walk(children, parent_usb=is_usb)

    # A USB-attached, eMMC/SD or hot-plug SATA system disk also reports TRAN=usb, RM or HOTPLUG. Skip the
    # whole disk, so that an idle EFI partition next to the root filesystem is not offered either.
    _walk([d for d in tree.get("blockdevices") or [] if not _holds_system(d)])
    return parts


@contextlib.contextmanager
def _usb_mount(paths: AppliancePaths, dev: str, options: str):
    """Mount dev on a private directory and yield it. Cleanup never deletes recursively: if the unmount
    fails, a recursive delete of the mount point would erase the drive. mount and umount go through _run,
    so a sandbox never starts either."""
    mp = mkdtemp(prefix="keystone-usb-")
    try:
        mounted = _run(paths, ["mount", "-o", options, dev, mp], 15)
        if mounted.rc != 0:
            raise OSError(f"Could not mount {dev} (mount exit code {mounted.rc})")
        yield mp
    finally:
        # Also after a failed or timed-out mount call: the kernel may have completed the mount.
        _run(paths, ["umount", mp], 15)
        try:
            os.rmdir(mp)  # removes only an empty, unmounted directory
        except OSError:
            pass  # still mounted or not empty: leave it in place


def backup_identity_to_usb(paths: AppliancePaths, usb_part: dict[str, str]) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    host = socket.gethostname()
    fname = f"keystone-identity-{host}-{stamp}.tar.zst"
    mp = usb_part.get("mountpoint") or ""
    if mp and Path(mp).is_dir():
        dest = Path(mp) / fname
        create_identity_archive(paths, dest)
        subprocess.run(["sync"], check=False)
        return dest

    with _usb_mount(paths, usb_part["path"], "nodev,nosuid,noexec") as tmp_mp:
        dest = Path(tmp_mp) / fname
        create_identity_archive(paths, dest)
        subprocess.run(["sync"], check=False)
        return Path(f"{usb_part['path']}:/{fname}")


def restore_latest_identity_from_usb(paths: AppliancePaths, usb_part: dict[str, str]) -> tuple[str, list[str]]:
    """A thin wrapper: inspect the newest archive on the stick, apply it; (archive name, identity files written)."""
    report = apply_identity_restore(paths, inspect_latest_identity_on_usb(paths, usb_part))
    return report["archive"], list(report["files_restored"])
