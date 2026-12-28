#!/usr/bin/env python3
"""Keystone AI Appliance tty1 Live NOC Monitor, First-Boot Wizard & Full 8-Tab Configurator.

Runs directly on /dev/tty1 without OS login and without any shell escape:
  - Responsive on every frame across 4:3 (80x25..160x60) and 16:9/32:9 (120x34..320x90) monitors.
  - Auto-launches the 4-Step First-Boot Guided Setup Wizard when unconfigured (when an Admin PIN is
    already set, the wizard opens from Configure instead, after that PIN).
  - Live NOC Monitor displays CPU/RAM/Temps, nvdriver (nvidia_rs) GPUs/VRAM/PCIe lanes,
    15 AI model pipelines, detection totals, and paired cameras.
  - [4 / C : CONFIGURE] opens the full 8-category Configuration Center on tty1 (protected by
    an optional PBKDF2-HMAC-SHA256 4-8 digit Admin PIN).
"""

from __future__ import annotations

import argparse
import codecs
import copy
import datetime as dt
import json
import math
import os
import re
import select
import signal
import socket
import subprocess
import sys
import termios
import textwrap
import threading
import time
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LIB_CANDIDATES = (
    Path("/usr/local/lib/keystone-appliance"),
    Path(__file__).resolve().parents[1] / "lib",
)
for _cand in LIB_CANDIDATES:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from keystone_config_lib import (  # noqa: E402
    DETECTOR_VARIANTS,
    FACE_DETECTORS,
    FACE_RECOGNIZERS,
    LPR_DETECTORS,
    LPR_OCR_MODELS,
    NETWORK_FIELDS,
    PACKAGE_VARIANTS,
    SEARCH_LANGUAGES,
    STT_PROFILES,
    VISION_PROVIDERS,
    AppliancePaths,
    ApplianceSettings,
    HostApplyReport,
    NetProbe,
    NetReport,
    apply_host_network_and_firewall,
    apply_identity_restore,
    apply_network,
    backup_identity_to_usb,
    clear_admin_pin,
    detect_default_route,
    discard_inspected_identity,
    factory_reset_adoption_identity,
    factory_reset_full_deployment,
    format_factory_reset_report,
    hold_signals,
    identity_backup_warnings,
    inspect_latest_identity_on_usb,
    interrupted_network_change,
    is_address_in_use,
    list_network_interfaces,
    list_removable_usb_partitions,
    load_all_settings,
    load_appliance_meta,
    load_reconcile_status,
    netlib,
    network_change_report,
    network_revert_available,
    prefill_network,
    probe_network,
    probe_protect_controller,
    read_env_map,
    replay_signals,
    revert_network,
    save_all_settings,
    save_appliance_meta,
    set_admin_pin,
    validate_settings,
    verify_admin_pin,
)

KEYSTONE_STATUS_URL = "http://127.0.0.1:8088/api/status"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"
POSTGRES_ADDR = ("127.0.0.1", 5432)
WHISPER_ADDR = ("127.0.0.1", 8000)
WHISPER_PS_URL = "http://127.0.0.1:8000/api/ps"

_HTTP_JSON_CACHE: dict[str, tuple[dict[str, Any] | None, float]] = {}
_ACTIVE_KEYSTONE_DIR: Path | None = None


def read_extra_aiport_urls(kdir: Path) -> list[str]:
    env = read_env_map(kdir / ".env")
    urls: list[str] = []
    for raw in env.get("KEYSTONE_EXTRA_AIPORT_URLS", "").split(","):
        tok = raw.strip()
        if not tok:
            continue
        url = tok if "://" in tok else f"http://{tok}:8088/api/status"
        if url not in urls:
            urls.append(url)
    ap2_on = env.get("KEYSTONE_AIPORT2_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}
    ap2_inproc = env.get("KEYSTONE_AIPORT2_INPROC", "true").strip().lower() not in {"0", "false", "no", "off"}
    if ap2_on and not ap2_inproc:
        lip = env.get("KEYSTONE_AIPORT_LOCAL_IP", "").strip() or "172.30.254.2"
        url2 = f"http://{lip}:8088/api/status"
        if url2 not in urls:
            urls.append(url2)
    return urls


def merge_extra_aiports(
    ks: dict[str, Any] | None,
    extra_statuses: list[dict[str, Any] | None],
) -> dict[str, Any] | None:
    if not ks or not extra_statuses:
        return ks
    merged = dict(ks)
    base_aip = dict(ks.get("aiport") or {})
    primary_on = bool(base_aip.get("enabled", True))
    base_total = int(base_aip.get("_portTotal") or (1 if primary_on else 0))
    port_total = base_total + len(extra_statuses)
    port_conn = int(base_aip.get("_portConnected") or (1 if (primary_on and base_aip.get("connected")) else 0))

    cams = [dict(c) for c in (base_aip.get("pairedCameras") or [])]
    pkg = dict(base_aip.get("packageDetection") or {})
    vad = dict(base_aip.get("audioVad") or {})
    yam = dict(base_aip.get("audioClassifier") or {})
    lpr = dict(ks.get("lpr") or {})
    fac = dict(ks.get("faces") or {})
    inf = {k: dict(v) for k, v in (ks.get("inference") or {}).items() if isinstance(v, dict)}
    smart_evts = int(base_aip.get("totalSmartEvents") or 0)

    for idx, extra in enumerate(extra_statuses, start=base_total + 1):
        if not isinstance(extra, dict):
            continue
        eaip = extra.get("aiport") or {}
        if eaip.get("connected"):
            port_conn += 1
        smart_evts += int(eaip.get("totalSmartEvents") or 0)
        for cam in eaip.get("pairedCameras") or []:
            if isinstance(cam, dict):
                c_copy = dict(cam)
                raw_name = str(c_copy.get("name") or c_copy.get("deviceId") or "cam")
                c_copy["name"] = f"[P{idx}] {raw_name}"
                cams.append(c_copy)
        epkg = eaip.get("packageDetection") or {}
        pkg["scansRun"] = int(pkg.get("scansRun") or 0) + int(epkg.get("scansRun") or 0)
        pkg["totalPackages"] = int(pkg.get("totalPackages") or 0) + int(epkg.get("totalPackages") or 0)
        evad = eaip.get("audioVad") or {}
        vad["framesInferred"] = int(vad.get("framesInferred") or 0) + int(evad.get("framesInferred") or 0)
        eyam = eaip.get("audioClassifier") or {}
        yam["windowsInferred"] = int(yam.get("windowsInferred") or 0) + int(eyam.get("windowsInferred") or 0)
        elpr = extra.get("lpr") or {}
        lpr["framesScanned"] = int(lpr.get("framesScanned") or 0) + int(elpr.get("framesScanned") or 0)
        lpr["platesRecognized"] = int(lpr.get("platesRecognized") or 0) + int(elpr.get("platesRecognized") or 0)
        efac = extra.get("faces") or {}
        fac["eventsScanned"] = int(fac.get("eventsScanned") or 0) + int(efac.get("eventsScanned") or 0)
        fac["facesMatched"] = int(fac.get("facesMatched") or 0) + int(efac.get("facesMatched") or 0)
        for ikey, ival in (extra.get("inference") or {}).items():
            if not isinstance(ival, dict):
                continue
            cur = inf.setdefault(ikey, dict(ival))
            if cur is not ival:
                cur["runs"] = int(cur.get("runs") or 0) + int(ival.get("runs") or 0)
                cur["failures"] = int(cur.get("failures") or 0) + int(ival.get("failures") or 0)
                cur["fellBack"] = bool(cur.get("fellBack")) or bool(ival.get("fellBack"))
                t_a = int(cur.get("lastSuccessAt") or 0)
                t_b = int(ival.get("lastSuccessAt") or 0)
                if max(t_a, t_b) > 0:
                    cur["lastSuccessAt"] = max(t_a, t_b)

    base_aip["pairedCameras"] = cams
    base_aip["totalSmartEvents"] = smart_evts
    base_aip["packageDetection"] = pkg
    base_aip["audioVad"] = vad
    base_aip["audioClassifier"] = yam
    base_aip["_portTotal"] = port_total
    base_aip["_portConnected"] = port_conn
    merged["aiport"] = base_aip
    merged["lpr"] = lpr
    merged["faces"] = fac
    merged["inference"] = inf
    return merged

# 16-color Linux virtual console ANSI palette
RST = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[1;31m"
GRN = "\033[1;32m"
YLW = "\033[1;33m"
BLU = "\033[1;34m"
MAG = "\033[1;35m"
CYN = "\033[1;36m"
BG_HDR = "\033[1;37;44m"
BG_SEL = "\033[1;30;46m"
BG_TAB = "\033[1;37;45m"
BG_WARN = "\033[1;30;43m"
BG_DANGER = "\033[1;37;41m"
BG_OK = "\033[1;30;42m"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

MONITOR_ACTIONS = (
    ("reload", "1/R: RELOAD MODELS", "RELOAD ALL AI MODELS (Keystone + Whisper + Ollama + CDI)"),
    ("reboot", "2/B: REBOOT", "REBOOT THIS APPLIANCE NOW"),
    ("shutdown", "3/S: SHUTDOWN", "SHUTDOWN & POWER OFF THIS APPLIANCE NOW"),
    ("configure", "4/C: CONFIGURE", "OPEN FULL TTY1 CONFIGURATION CENTER"),
)

CONFIG_TABS = (
    ("protect", "1.Protect"),
    ("network", "2.Network"),
    ("gpu", "3.GPUs"),
    ("vision_det", "4.Detectors"),
    ("llm_stt", "5.STT & LLM"),
    ("models", "6.Models"),
    ("backup", "7.USB/Reset"),
    ("system", "8.Security/Logs"),
)


def visible_len(text: str) -> int:
    return len(ANSI_RE.sub("", text))


def pad_ansi(text: str, width: int) -> str:
    if width <= 0:
        return ""
    vlen = visible_len(text)
    if vlen <= width:
        return text + (" " * (width - vlen))
    out: list[str] = []
    seen = 0
    i = 0
    target = max(0, width - 1)
    while i < len(text) and seen < target:
        m = ANSI_RE.match(text, i)
        if m:
            out.append(m.group(0))
            i = m.end()
        else:
            out.append(text[i])
            seen += 1
            i += 1
    out.append("~" if width >= 2 else "")
    out.append(RST)
    rem = width - visible_len("".join(out))
    if rem > 0:
        out.append(" " * rem)
    return "".join(out)


def center_ansi(text: str, width: int) -> str:
    vlen = visible_len(text)
    if vlen >= width:
        return pad_ansi(text, width)
    left = (width - vlen) // 2
    right = width - vlen - left
    return (" " * left) + text + (" " * right)


def plain_text(value: Any) -> str:
    """Text from an error, a status file or removable media, without anything that could draw on the terminal."""
    return "".join(ch if ch.isprintable() else "?" for ch in str(value))


def wrap_ansi(text: str, width: int) -> list[str]:
    """Word-wrap one report line. A colour set at its start is repeated on every piece."""
    plain = ANSI_RE.sub("", text)
    if len(plain) <= width:
        return [text]
    lead = ANSI_RE.match(text)
    pieces = textwrap.wrap(plain, width=max(20, width), subsequent_indent="    ", break_on_hyphens=False) or [""]
    return [f"{lead.group(0)}{piece}{RST}" if lead else piece for piece in pieces]


def cut_at_word(text: str, room: int) -> str:
    """The start of a text that is too long for `room` columns: it stops after a whole word, then three dots."""
    return text[: max(0, room - 2)].rsplit(" ", 1)[0][: max(0, room - 3)].rstrip(" .") + "..."


def fit_banner(head: str, detail: str, tail: str = "") -> str:
    """One banner line in which the detail gives way, so that the tail is never the part cut off at the edge."""
    room = max(80, get_live_term_size()[0]) - 2 - len(head) - len(tail)
    if len(detail) > room:
        if tail.startswith("."):  # the dots of the cut stand in for the full stop
            tail, room = tail[1:], room + 1
        detail = cut_at_word(detail, room)
    return f"{head}{detail}{tail}"


def sec_header(title: str, width: int) -> str:
    fill = max(1, width - len(title) - 5)
    return pad_ansi(f"{CYN}== {BOLD}{title}{RST}{CYN} {'=' * fill}{RST}", width)


def bar(pct: float, width: int = 16) -> str:
    width = max(6, width)
    pct = max(0.0, min(100.0, pct))
    filled = int(round((pct / 100.0) * width))
    color = GRN if pct < 65.0 else (YLW if pct < 85.0 else RED)
    return f"[{color}{'#' * filled}{DIM}{'.' * (width - filled)}{RST}]"


def get_live_term_size(default_cols: int = 120, default_rows: int = 36) -> tuple[int, int]:
    for fd in (sys.stdout.fileno(), sys.stdin.fileno(), sys.stderr.fileno()):
        try:
            sz = os.get_terminal_size(fd)
            if sz.columns > 0 and sz.lines > 0:
                return sz.columns, sz.lines
        except OSError:
            continue
    return default_cols, default_rows


def fmt_ago(ts_ms: int | float | None) -> str:
    if not ts_ms:
        return "idle"
    delta = max(0.0, time.time() - (float(ts_ms) / 1000.0))
    if delta < 60:
        return f"{int(delta)}s"
    if delta < 3600:
        return f"{int(delta // 60)}m"
    return f"{delta / 3600:.1f}h"


def fmt_uptime(seconds: float) -> str:
    s = int(seconds)
    days, s = divmod(s, 86400)
    hrs, s = divmod(s, 3600)
    mins, _ = divmod(s, 60)
    if days > 0:
        return f"{days}d{hrs:02d}h"
    return f"{hrs:02d}h{mins:02d}m"


def fetch_json(url: str, timeout: float = 0.65) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "keystone-tty1-console/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def fetch_json_cached(url: str, *, ttl_s: float, timeout: float = 0.65) -> dict[str, Any] | None:
    now = time.monotonic()
    cached = _HTTP_JSON_CACHE.get(url)
    if cached is not None and now < cached[1]:
        return cached[0]
    val = fetch_json(url, timeout=timeout)
    _HTTP_JSON_CACHE[url] = (val, now + ttl_s)
    return val


def tcp_alive(addr: tuple[str, int], timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection(addr, timeout=timeout):
            return True
    except OSError:
        return False


def detect_gpu_driver_badge() -> str:
    if Path("/sys/module/nvidia_rs").is_dir():
        rm = ""
        p = Path("/sys/module/nvidia_rs/parameters/ga10x_gsp_rm")
        if p.is_file():
            try:
                rm = p.read_text(encoding="ascii").strip()
            except OSError:
                pass
        return f"nvidia_rs({rm})" if rm else "nvidia_rs"
    if Path("/sys/module/nvidia").is_dir():
        return "nvidia-open"
    return "no-kmd"


class CpuSampler:
    def __init__(self) -> None:
        self.prev: dict[str, tuple[int, int]] = {}
        self.short_name = "CPU"
        self.threads = os.cpu_count() or 1
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("model name"):
                    raw = line.split(":", 1)[1].strip()
                    self.short_name = (
                        raw.replace("Intel(R) Core(TM) ", "")
                        .replace("AMD Ryzen ", "Ryzen ")
                        .replace("14th Gen ", "")
                        .strip()
                    )
                    break
        except OSError:
            pass
        self.sample()

    def sample(self) -> tuple[float, float]:
        cur: dict[str, tuple[int, int]] = {}
        try:
            for line in Path("/proc/stat").read_text(encoding="ascii").splitlines():
                if not line.startswith("cpu"):
                    continue
                parts = line.split()
                nums = [int(x) for x in parts[1:]]
                idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                cur[parts[0]] = (idle, sum(nums))
        except OSError:
            return 0.0, 0.0

        total_pct = 0.0
        core_pcts: list[float] = []
        for name, (idle, total) in cur.items():
            if name in self.prev:
                p_idle, p_total = self.prev[name]
                d_total = total - p_total
                d_idle = idle - p_idle
                pct = (100.0 * (d_total - d_idle) / d_total) if d_total > 0 else 0.0
            else:
                pct = 0.0
            if name == "cpu":
                total_pct = pct
            else:
                core_pcts.append(pct)
        self.prev = cur
        return total_pct, (max(core_pcts) if core_pcts else total_pct)


def read_hwmon_temps() -> dict[str, float]:
    temps: dict[str, float] = {}
    root = Path("/sys/class/hwmon")
    if not root.is_dir():
        return temps
    for hw in root.iterdir():
        try:
            name = (hw / "name").read_text(encoding="ascii").strip()
            raw = int((hw / "temp1_input").read_text(encoding="ascii").strip())
            temps[name] = raw / 1000.0
        except Exception:
            continue
    return temps


def read_mem_uptime_load() -> tuple[float, float, float, tuple[float, float, float]]:
    mem_total_gib = 0.0
    mem_used_gib = 0.0
    try:
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            k, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                info[k] = int(parts[0])
        total_kib = info.get("MemTotal", 0)
        avail_kib = info.get("MemAvailable", 0)
        mem_total_gib = total_kib / (1024 * 1024)
        mem_used_gib = max(0.0, (total_kib - avail_kib) / (1024 * 1024))
    except OSError:
        pass
    uptime_s = 0.0
    try:
        uptime_s = float(Path("/proc/uptime").read_text(encoding="ascii").split()[0])
    except Exception:
        pass
    try:
        load = os.getloadavg()
    except OSError:
        load = (0.0, 0.0, 0.0)
    return mem_used_gib, mem_total_gib, uptime_s, load


def query_gpus() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    gpus: list[dict[str, Any]] = []
    procs_by_uuid: dict[str, list[dict[str, Any]]] = {}
    fields = (
        "index,name,uuid,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,"
        "pcie.link.width.current,pcie.link.width.max,pstate,temperature.gpu,"
        "fan.speed,power.draw,power.limit,utilization.gpu,utilization.memory,"
        "utilization.encoder,utilization.decoder,memory.used,memory.total"
    )
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 19:
                    continue

                def _f(s: str) -> float | None:
                    try:
                        return float(s)
                    except ValueError:
                        return None

                gpus.append(
                    {
                        "index": parts[0],
                        "name": parts[1].replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""),
                        "uuid": parts[2],
                        "bus": parts[3][-7:],
                        "gen_cur": parts[4],
                        "gen_max": parts[5],
                        "width_cur": parts[6],
                        "width_max": parts[7],
                        "pstate": parts[8],
                        "temp": _f(parts[9]),
                        "fan": _f(parts[10]),
                        "pwr": _f(parts[11]),
                        "pwr_cap": _f(parts[12]),
                        "sm": _f(parts[13]) or 0.0,
                        "mem_util": _f(parts[14]) or 0.0,
                        "enc": _f(parts[15]) or 0.0,
                        "dec": _f(parts[16]) or 0.0,
                        "vram_used": _f(parts[17]) or 0.0,
                        "vram_total": _f(parts[18]) or 1.0,
                    }
                )
    except Exception:
        pass

    try:
        pres = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.2,
            check=False,
        )
        if pres.returncode == 0:
            for line in pres.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 4:
                    raw_cmd = parts[2]
                    if "speaches" in raw_cmd:
                        friendly = "whisper"
                    elif "llama-server" in raw_cmd or "ollama" in raw_cmd:
                        friendly = "ollama"
                    elif "python3" in raw_cmd:
                        friendly = "keystone"
                    else:
                        friendly = Path(raw_cmd).name
                    procs_by_uuid.setdefault(parts[0], []).append(
                        {"pid": parts[1], "name": friendly, "mem": parts[3]}
                    )
    except Exception:
        pass

    return gpus, procs_by_uuid


@dataclass
class TelemetrySnapshot:
    cpu_pct: float
    max_core_pct: float
    temps: dict[str, float]
    mem_used: float
    mem_total: float
    uptime_s: float
    load: tuple[float, float, float]
    gpus: list[dict[str, Any]]
    gpu_procs: dict[str, list[dict[str, Any]]]
    ks: dict[str, Any] | None
    ollama_tags: dict[str, Any] | None
    ollama_ps: dict[str, Any] | None
    pg_up: bool
    whisper_up: bool
    models: list[dict[str, Any]]
    driver_badge: str


def collect_models(
    ks: dict[str, Any] | None,
    ollama_tags: dict[str, Any] | None,
    ollama_ps: dict[str, Any] | None,
    whisper_up: bool = False,
    whisper_ps: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not ks:
        return rows

    inf = ks.get("inference") or {}
    acc = (ks.get("acceleration") or {}).get("activeProviders") or {}
    enh = ks.get("enhance") or {}
    emb = ks.get("embeddings") or {}
    vis = ks.get("vision") or {}

    def add_ks(name: str, short: str, key: str | None, prov_ov: str | None = None, loaded_ov: bool | None = None) -> None:
        e = (inf.get(key) if key else None) or {}
        prov = str(prov_ov or e.get("provider") or "unloaded")
        fell = bool(e.get("fellBack"))
        runs = int(e.get("runs") or 0)
        errs = int(e.get("failures") or 0)
        last = fmt_ago(e.get("lastSuccessAt"))

        if fell:
            eng = f"{RED}FALLBACK{RST}"
            st = f"{RED}CPU-FALLBK{RST}"
        elif "CUDA" in prov or "Tensorrt" in prov:
            eng = f"{GRN}GPU CUDA{RST}"
            st = f"{GRN}VRAM READY{RST}"
        elif prov == "unloaded":
            eng = f"{YLW}GPU LAZY{RST}"
            st = f"{GRN}VRAM READY{RST}" if loaded_ov else f"{YLW}ON-DISK{RST}"
        else:
            eng = f"{CYN}CPU ONNX{RST}"
            st = f"{CYN}RAM READY{RST}"

        rows.append({"name": name, "short": short, "eng": eng, "st": st, "runs": runs, "errs": errs, "last": last})

    pkg_q = str(((ks.get("aiport") or {}).get("packageDetection") or {}).get("quantization") or "fp16")
    pkg_label = "D-FINE-X fp16" if pkg_q == "x_fp16" else f"D-FINE {pkg_q}"
    obj_key = next(
        (k for k in inf if k != "aiport:package" and k.startswith(("aiport:dfine", "aiport:yolox"))),
        "aiport:dfine_x",
    )
    obj_tag = obj_key.split(":")[-1].upper().replace("_", "-")
    face_key = next((k for k in inf if k.startswith("face:scrfd") or k == "face:yunet"), "face:scrfd_10g")
    face_tag = face_key.split(":")[-1].upper().replace("_", "-")
    lpr_key = next((k for k in inf if k.startswith("lpr:det:")), "lpr:det:yolox_s")
    lpr_tag = lpr_key.split(":")[-1].upper().replace("_", "-")

    add_ks("CLIP Vision (ViT-L/14)", "CLIP Vision", "clip:vision")
    add_ks("CLIP Text (ViT-L/14)", "CLIP Text", "clip:text", acc.get("embeddingsText", "unloaded"), bool(emb.get("textModelLoaded")))
    add_ks(f"AI Port Object ({obj_tag})", f"{obj_tag} Obj", obj_key)
    add_ks(f"Package Det ({pkg_label})", "D-FINE-X" if pkg_q == "x_fp16" else "D-FINE Pkg", "aiport:package")
    add_ks(f"Face Det ({face_tag})", face_tag[:10], face_key)
    add_ks("Face Rec (ArcFace R50)", "ArcFace R50", "face:w600k_r50")
    add_ks("Face Enhance (GFPGAN)", "GFPGAN v1.4", "enhance:gfpgan", enh.get("provider") or "unloaded", bool(enh.get("modelLoaded")))
    add_ks("Plate/Obj SR (RealESRGAN)", "RealESRGAN", "enhance:realesr-general-x4v3", enh.get("plateSrProvider") or "unloaded", bool(enh.get("plateSrLoaded")))
    add_ks(f"Plate Det ({lpr_tag})", f"Plate {lpr_tag[-1]}", lpr_key)
    add_ks("Plate OCR (CCT-S v2)", "Plate OCR", "lpr:ocr:cct_s_v2")
    stt_info = ks.get("stt") or {}
    if str(stt_info.get("backend") or "") == "openai":
        w_models = (whisper_ps or {}).get("models") or []
        in_vram = len(w_models) > 0
        w_runs = int(stt_info.get("transcriptions") or stt_info.get("completed") or 0)
        w_errs = int(stt_info.get("failed") or 0)
        w_ms = int(stt_info.get("lastElapsedMs") or 0)
        w_st = f"{GRN}VRAM READY{RST}" if in_vram else (f"{YLW}ON-DISK{RST}" if whisper_up else f"{RED}OFFLINE{RST}")
        w_short = "Whisper Trb" if "turbo" in str(stt_info.get("model") or "") else "Whisper Lg3"
        rows.append(
            {
                "name": f"Whisper ({w_short})",
                "short": w_short,
                "eng": f"{GRN}GPU CUDA{RST}",
                "st": w_st,
                "runs": w_runs,
                "errs": w_errs,
                "last": f"{w_ms}ms" if w_ms > 0 else "ready",
            }
        )
    else:
        add_ks("Whisper STT Enc", "Whisper Enc", "stt:whisper-base:encoder")
        add_ks("Whisper STT Dec", "Whisper Dec", "stt:whisper-base:decoder")
    add_ks("Speech VAD (Silero v6)", "Silero VAD", "aiport:vad")
    add_ks("Audio Alarms (YAMNet)", "YAMNet Aud", "aiport:yamnet")

    ps_models = {m.get("name"): m for m in ((ollama_ps or {}).get("models") or [])}
    vis_prov = str(vis.get("provider") or "disabled")
    active_vis_model = str(vis.get("model") or "")
    cap_runs = int((ks.get("worker") or {}).get("captionCount") or 0)
    tag_list = (ollama_tags or {}).get("models") or []
    if vis_prov == "ollama" and active_vis_model:
        shown_ollama = [
            m for m in tag_list
            if m.get("name") == active_vis_model or m.get("name") in ps_models
        ] or tag_list[:1]
    else:
        shown_ollama = tag_list[:2]
    for m in shown_ollama[:3]:
        mname = str(m.get("name") or "vlm")
        sz_gb = float(m.get("size") or 0) / 1e9
        in_vram = mname in ps_models
        active_cfg = vis_prov == "ollama" and vis.get("model") == mname
        st = f"{GRN}VRAM READY{RST}" if in_vram else f"{DIM}DISK {sz_gb:.1f}G{RST}"
        last = "active" if active_cfg else vis_prov
        rows.append(
            {
                "name": f"Ollama ({mname})",
                "short": mname[:12],
                "eng": f"{MAG}GPU OLLAMA{RST}",
                "st": st,
                "runs": cap_runs if active_cfg else 0,
                "errs": 0,
                "last": last,
            }
        )
    return rows


def gather_snapshot(sampler: CpuSampler, kdir: Path | None = None) -> TelemetrySnapshot:
    cpu_pct, max_core_pct = sampler.sample()
    temps = read_hwmon_temps()
    mem_used, mem_total, uptime_s, load = read_mem_uptime_load()
    gpus, gpu_procs = query_gpus()
    ks = fetch_json(KEYSTONE_STATUS_URL)
    active_dir = kdir or _ACTIVE_KEYSTONE_DIR or Path(os.environ.get("KEYSTONE_DIR", "/opt/keystone"))
    extra_urls = read_extra_aiport_urls(active_dir)
    if ks and extra_urls:
        ks = merge_extra_aiports(ks, [fetch_json(u, timeout=0.45) for u in extra_urls])
    ollama_tags = fetch_json_cached(OLLAMA_TAGS_URL, ttl_s=20.0)
    ollama_ps = fetch_json_cached(OLLAMA_PS_URL, ttl_s=5.0)
    pg_up = tcp_alive(POSTGRES_ADDR)
    whisper_up = tcp_alive(WHISPER_ADDR)
    whisper_ps = fetch_json_cached(WHISPER_PS_URL, ttl_s=5.0, timeout=0.4) if whisper_up else None
    models = collect_models(ks, ollama_tags, ollama_ps, whisper_up=whisper_up, whisper_ps=whisper_ps)
    return TelemetrySnapshot(
        cpu_pct=cpu_pct,
        max_core_pct=max_core_pct,
        temps=temps,
        mem_used=mem_used,
        mem_total=mem_total,
        uptime_s=uptime_s,
        load=load,
        gpus=gpus,
        gpu_procs=gpu_procs,
        ks=ks,
        ollama_tags=ollama_tags,
        ollama_ps=ollama_ps,
        pg_up=pg_up,
        whisper_up=whisper_up,
        models=models,
        driver_badge=detect_gpu_driver_badge(),
    )


# ---------------------------------------------------------------------------
# Live NOC Monitor Renderer
# ---------------------------------------------------------------------------

def build_cpu_gpu_totals_section(
    w: int,
    compact_v: bool,
    cpu_name: str,
    cpu_threads: int,
    snap: TelemetrySnapshot,
    ks_uuid: str,
) -> list[str]:
    lines: list[str] = []
    bw = max(8, min(26, (w - 54) // 2))
    cpu_temp = f"{snap.temps['coretemp']:.0f}C" if "coretemp" in snap.temps else "--"
    nvme_temp = f"{snap.temps['nvme']:.0f}C" if "nvme" in snap.temps else "--"
    mem_pct = (100.0 * snap.mem_used / snap.mem_total) if snap.mem_total > 0 else 0.0
    load = snap.load

    lines.append(sec_header(f"CPU & SYSTEM [{snap.driver_badge}]", w))
    if w >= 105 and compact_v:
        lines.append(
            pad_ansi(
                f" {BOLD}{cpu_name}{RST} ({cpu_threads}T, CPU {YLW}{cpu_temp}{RST}, NVMe {CYN}{nvme_temp}{RST}) | Load: {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" CPU {bar(snap.cpu_pct, 14)} {BOLD}{snap.cpu_pct:4.1f}%{RST} (Pk {snap.max_core_pct:3.0f}%)  |  RAM {bar(mem_pct, 14)} {BOLD}{snap.mem_used:.1f}/{snap.mem_total:.1f} GiB{RST} ({mem_pct:.0f}%)",
                w,
            )
        )
    else:
        lines.append(
            pad_ansi(
                f" {BOLD}{cpu_name}{RST} ({cpu_threads}T) | Temp: {YLW}{cpu_temp}{RST} | NVMe: {CYN}{nvme_temp}{RST} | Load: {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}",
                w,
            )
        )
        lines.append(pad_ansi(f" CPU : {bar(snap.cpu_pct, bw)} {BOLD}{snap.cpu_pct:5.1f}%{RST} (Peak Thread: {snap.max_core_pct:3.0f}%)", w))
        lines.append(
            pad_ansi(
                f" RAM : {bar(mem_pct, bw)} {BOLD}{mem_pct:5.1f}%{RST} ({snap.mem_used:.1f}/{snap.mem_total:.1f} GiB, {max(0.0, snap.mem_total - snap.mem_used):.1f}G free)",
                w,
            )
        )

    if not compact_v:
        lines.append(" " * w)

    lines.append(sec_header(f"GPU LOADING ({len(snap.gpus)} GPU{'S' if len(snap.gpus) != 1 else ''})", w))
    if not snap.gpus:
        lines.append(pad_ansi(f" {RED}No NVIDIA GPUs detected{RST}", w))
    for g in snap.gpus:
        if len(snap.gpus) > 1:
            tag = f"{GRN}[KEYSTONE]{RST}" if g["uuid"] == ks_uuid else f"{MAG}[VLM+WHISPER]{RST}"
        else:
            tag = f"{GRN}[KEYSTONE+WHISPER+VLM]{RST}"
        try:
            w_cur_i = int(g["width_cur"])
            w_max_i = int(g["width_max"])
        except ValueError:
            w_cur_i, w_max_i = 0, 0
        slot_warn = f" {BG_WARN} WARN: x{w_cur_i} SLOT! {RST}" if (w_max_i >= 8 and 0 < w_cur_i <= 2) else ""
        tc = g["temp"]
        tcol = GRN if (tc or 0) < 65 else (YLW if (tc or 0) < 80 else RED)
        tstr = f"{tcol}{tc:.0f}C{RST}" if tc is not None else "--"
        fstr = f"{g['fan']:.0f}%" if g["fan"] is not None else "--"
        pstr = f"{g['pwr']:.0f}W" if g["pwr"] is not None else "N/A"
        pcap = f"/{g['pwr_cap']:.0f}W" if g["pwr_cap"] is not None else ""
        vpct = 100.0 * g["vram_used"] / max(1.0, g["vram_total"])
        vfree = max(0.0, g["vram_total"] - g["vram_used"])
        plist = snap.gpu_procs.get(g["uuid"], [])
        grouped_p: dict[str, list[int]] = {}
        for p in plist:
            try:
                m_val = int(float(p["mem"]))
            except ValueError:
                m_val = 0
            grouped_p.setdefault(p["name"], []).append(m_val)
        pdesc = (
            ", ".join(
                f"{len(vals)}x-{nm}:{sum(vals)}M" if len(vals) > 1 else f"{nm}:{vals[0]}M"
                for nm, vals in grouped_p.items()
            )
            if grouped_p
            else "ready"
        )

        lines.append(
            pad_ansi(
                f" {BOLD}GPU{g['index']} {g['name']}{RST} {tag} PCIe Gen{g['gen_cur']}x{g['width_cur']}(max x{g['width_max']}){slot_warn} | {g['pstate']} | {tstr} | Fan {fstr} | Pwr {pstr}{pcap}",
                w,
            )
        )
        if compact_v:
            lines.append(
                pad_ansi(
                    f"   SM {bar(g['sm'], 10)} {BOLD}{g['sm']:3.0f}%{RST} Mem {g['mem_util']:2.0f}% | VRAM {bar(vpct, 10)} {BOLD}{g['vram_used']:.0f}/{g['vram_total']:.0f}M{RST} ({GRN}{vfree:.0f}M free{RST}) [{CYN}{pdesc}{RST}]",
                    w,
                )
            )
        else:
            lines.append(
                pad_ansi(
                    f"   Compute: {bar(g['sm'], bw)} {BOLD}{g['sm']:4.0f}%{RST} | MemBus: {g['mem_util']:2.0f}% | Enc/Dec: {g['enc']:.0f}%/{g['dec']:.0f}%",
                    w,
                )
            )
            lines.append(
                pad_ansi(
                    f"   VRAM   : {bar(vpct, bw)} {BOLD}{vpct:4.1f}%{RST} | {BOLD}{g['vram_used']:.0f}{RST}/{g['vram_total']:.0f} MiB ({GRN}{vfree:.0f}M free{RST}) | {CYN}{pdesc}{RST}",
                    w,
                )
            )

    if not compact_v:
        lines.append(" " * w)

    lines.append(sec_header("DETECTION & ACTIVITY TOTALS", w))
    ks = snap.ks
    if not ks:
        lines.append(pad_ansi(f" {YLW}Waiting for Keystone API (127.0.0.1:8088)... Press [4 / C] to Configure.{RST}", w))
        return lines

    aip = ks.get("aiport") or {}
    inf = ks.get("inference") or {}
    lpr = ks.get("lpr") or {}
    fac = ks.get("faces") or {}
    enh = ks.get("enhance") or {}
    stt = ks.get("stt") or {}
    srch = ks.get("search") or {}
    pkg = aip.get("packageDetection") or {}
    vad = aip.get("audioVad") or {}
    yam = aip.get("audioClassifier") or {}
    paired = aip.get("pairedCameras") or []

    tot_an = sum(int(c.get("framesAnalyzed") or 0) for c in paired)
    tot_dr = sum(int(c.get("framesDropped") or 0) for c in paired)
    gpu_runs = sum(int(v.get("runs") or 0) for v in inf.values() if "CUDA" in str(v.get("provider") or ""))
    all_runs = sum(int(v.get("runs") or 0) for v in inf.values())
    yolox_runs = sum(
        int(v.get("runs") or 0)
        for k, v in inf.items()
        if k != "aiport:package" and k.startswith(("aiport:dfine", "aiport:yolox"))
    )
    clip_runs = int((inf.get("clip:vision") or {}).get("runs") or 0)
    dr_str = f"{GRN}0{RST}" if tot_dr == 0 else f"{RED}{tot_dr}{RST}"
    vdec = (((ks.get("acceleration") or {}).get("hardware") or {}).get("videoDecode") or {}).get("backend") or "software"
    vdec_badge = f"{GRN}GPU NVDEC{RST}" if vdec == "cuda" else (f"{GRN}{vdec.upper()}{RST}" if vdec != "software" else f"{YLW}CPU SW{RST}")

    emb_info = ks.get("embeddings") or {}
    wrk_info = ks.get("worker") or {}
    retro_on = bool(emb_info.get("retroactiveProcessing"))
    retro_q = int(wrk_info.get("retroactiveQueued") or 0) + int(wrk_info.get("retroactiveActive") or 0)
    retro_done = int(wrk_info.get("retroactiveCompleted") or 0)
    retro_badge = f"{DIM}OFF{RST}" if not retro_on else (f"{CYN}RUN {retro_q}q/{retro_done}{RST}" if retro_q > 0 else f"{GRN}ON ({retro_done}){RST}")

    if compact_v:
        lines.append(
            pad_ansi(
                f" Runs: {GRN}{gpu_runs:,} GPU{RST} + {CYN}{all_runs - gpu_runs:,} CPU{RST} | Cams: {BOLD}{len(paired)}{RST} [{vdec_badge}] ({tot_an:,}f, drop {dr_str}) | Evts: {GRN}{aip.get('totalSmartEvents', 0):,}{RST}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" ObjDet: {yolox_runs:,} | Pkg: {pkg.get('scansRun', 0):,}/{pkg.get('totalPackages', 0)} | LPR: {lpr.get('framesScanned', 0):,}f/{GRN}{lpr.get('platesRecognized', 0)}p{RST} | Face: {fac.get('eventsScanned', 0)}/{fac.get('facesMatched', 0)} Enh:{enh.get('enhanced', 0)}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" Audio VAD: {vad.get('framesInferred', 0):,} YAMNet: {yam.get('windowsInferred', 0):,} | STT:{stt.get('completed', 0)} | CLIP:{clip_runs:,} Retro:{retro_badge} Srch:{srch.get('queriesServed', 0)}t",
                w,
            )
        )
    else:
        lines.append(pad_ansi(f" Inferences : {GRN}{gpu_runs:,} GPU (CUDA){RST} + {CYN}{all_runs - gpu_runs:,} CPU{RST} = {BOLD}{all_runs:,}{RST} | Retro: {retro_badge}", w))
        lines.append(pad_ansi(f" Video Feed : {BOLD}{len(paired)}{RST} paired cams [{vdec_badge}] | Analyzed: {BOLD}{tot_an:,}{RST} frames | Dropped: {dr_str}", w))
        lines.append(pad_ansi(f" Detections : Smart Events: {GRN}{aip.get('totalSmartEvents', 0):,}{RST} | ObjDet: {BOLD}{yolox_runs:,}{RST} | Pkg Scans/Hits: {BOLD}{pkg.get('scansRun', 0):,}{RST}/{pkg.get('totalPackages', 0)}", w))
        lines.append(pad_ansi(f" Plates/Face: LPR {lpr.get('framesScanned', 0):,}f -> {GRN}{lpr.get('platesRecognized', 0)} plates{RST} ({lpr.get('lastInferMs', 0)}ms) | Faces {fac.get('eventsScanned', 0)}/{GRN}{fac.get('facesMatched', 0)}{RST} | GFPGAN {enh.get('enhanced', 0)}", w))
        lines.append(pad_ansi(f" Audio/Srch : VAD {vad.get('framesInferred', 0):,} | YAMNet {yam.get('windowsInferred', 0):,} | STT {stt.get('completed', 0)} | CLIP {clip_runs:,} | Search {srch.get('queriesServed', 0)}t/{srch.get('imageQueriesServed', 0)}i", w))
    return lines


def build_models_section(w: int, models: list[dict[str, Any]], two_up: bool) -> list[str]:
    lines: list[str] = [sec_header(f"AI MODELS ({len(models)} PIPELINES)", w)]
    if not models:
        lines.append(pad_ansi(f" {YLW}Waiting for model status...{RST}", w))
        return lines

    if two_up and w >= 78:
        half = (w - 3) // 2
        name_w = max(10, half - 28)
        for i in range(0, len(models), 2):
            cells: list[str] = []
            for m in models[i : i + 2]:
                nm = (m["name"] if name_w >= 18 else m["short"])[:name_w]
                r_num = m["runs"]
                r_str = f"{r_num // 1000}k" if r_num >= 10000 else str(r_num)
                c1 = pad_ansi(f" {nm} ", name_w + 2)
                c2 = pad_ansi(m["eng"], 11)
                c3 = pad_ansi(m["st"], 10)
                cells.append(pad_ansi(f"{c1}{c2}{c3}{r_str:>5}", half))
            if len(cells) == 1:
                cells.append(" " * half)
            lines.append(pad_ansi(f"{cells[0]} {BLU}|{RST} {cells[1]}", w))
        return lines

    name_w = max(18, min(32, w - 48))
    lines.append(pad_ansi(f" {BOLD}{'MODEL':<{name_w}} {'ENGINE':<11} {'STATE':<11} {'RUNS':>7} {'ERR':>3} {'LAST'}{RST}", w))
    for m in models:
        nm = (m["name"] if name_w >= 21 else m["short"])[:name_w]
        ec = GRN if m["errs"] == 0 else RED
        c_nm = pad_ansi(f" {nm}", name_w + 1)
        c_en = pad_ansi(m["eng"], 12)
        c_st = pad_ansi(m["st"], 12)
        lines.append(pad_ansi(f"{c_nm}{c_en}{c_st}{m['runs']:>7,} {ec}{m['errs']:>3}{RST} {DIM}{m['last']}{RST}", w))
    return lines


def build_cameras_section(w: int, ks: dict[str, Any] | None, max_rows: int, tick: int) -> list[str]:
    aip = (ks or {}).get("aiport") or {}
    paired = aip.get("pairedCameras") or []
    ks_cams = (ks or {}).get("cameras") or {}
    total_cams = len(paired)

    usable_rows = max(2, max_rows - 2)
    pages = max(1, math.ceil(total_cams / usable_rows)) if total_cams > 0 else 1
    page_idx = (tick // 3) % pages
    page_tag = f" [Page {page_idx + 1}/{pages}]" if pages > 1 else ""

    lines: list[str] = [sec_header(f"CAMERAS ({total_cams} PAIRED | {len(ks_cams)} AI-KEY){page_tag}", w)]
    show_caps = w >= 86
    if show_caps:
        cam_w = max(12, min(22, w - 68))
        cap_w = max(12, min(17, w - cam_w - 53))
        lines.append(pad_ansi(f" {BOLD}{'#':>2} {'CAMERA':<{cam_w}} {'STREAM':<13} {'ANALYZED':>8} {'DET':>5} {'EVT':>4} {'FEATURES':<{cap_w}} {'LAG':>5} {'DRP':>3}{RST}", w))
    else:
        cam_w = max(12, min(24, w - 52))
        cap_w = 0
        lines.append(pad_ansi(f" {BOLD}{'#':>2} {'CAMERA':<{cam_w}} {'STREAM':<13} {'ANALYZED':>8} {'DET':>5} {'EVT':>4} {'LAG':>5} {'DRP':>3}{RST}", w))

    if not paired:
        lines.append(pad_ansi(f" {DIM}No cameras paired to virtual AI Port yet.{RST}", w))
        return lines

    start = page_idx * usable_rows
    for offset, cam in enumerate(paired[start : start + usable_rows], start=start + 1):
        cid = str(cam.get("name") or cam.get("deviceId") or f"cam-{offset}")[:cam_w]
        stream = f"{cam.get('width', 0)}x{cam.get('height', 0)}@{cam.get('fps', 0)}"[:13]
        analyzed = int(cam.get("framesAnalyzed") or 0)
        det = int(cam.get("detectorFrames") or 0)
        evts = int(cam.get("eventsEmitted") or 0) + int(cam.get("audioEventsEmitted") or 0)
        lag = int(cam.get("analyzerLagMs") or 0)
        drop = int(cam.get("framesDropped") or 0)

        st_col = GRN if analyzed > 0 and not cam.get("analyzerStalled") else YLW
        dr_col = GRN if drop == 0 else RED
        ev_col = GRN if evts > 0 else DIM
        lag_str = f"{YLW}OFFLN{RST}" if analyzed == 0 else f"{lag:>3}ms"

        if show_caps:
            caps = []
            types = set(cam.get("enabledTypes") or [])
            if types & {"person", "vehicle", "animal"}:
                caps.append("OBJ")
            if "package" in types or cam.get("packageEnabled"):
                caps.append("PKG")
            if "face" in types:
                caps.append("FC")
            if "licensePlate" in types or cam.get("licensePlateEnabled"):
                caps.append("LP")
            if cam.get("audioVadRunning") or cam.get("audioSpeakEnabled"):
                caps.append("AU")
            cstr = ("+".join(caps) if caps else "off")[:cap_w]
            lines.append(pad_ansi(f" {offset:>2} {st_col}{cid:<{cam_w}}{RST} {stream:<13} {analyzed:>8,} {det:>5,} {ev_col}{evts:>4}{RST} {CYN}{cstr:<{cap_w}}{RST} {lag_str} {dr_col}{drop:>3}{RST}", w))
        else:
            lines.append(pad_ansi(f" {offset:>2} {st_col}{cid:<{cam_w}}{RST} {stream:<13} {analyzed:>8,} {det:>5,} {ev_col}{evts:>4}{RST} {lag_str} {dr_col}{drop:>3}{RST}", w))
    return lines


def reconcile_checks(status: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(name, state, message) of every check in a reconcile status, in the order of the file."""
    checks = status.get("checks")
    found: list[tuple[str, str, str]] = []
    for name, chk in checks.items() if isinstance(checks, dict) else ():
        if isinstance(chk, dict):
            found.append((str(name), str(chk.get("state") or ""), plain_text(chk.get("message") or "")))
    return found


def monitor_attention(status: dict[str, Any], now: float) -> tuple[str, str] | None:
    """The standing line of the monitor for a reconcile status, or None when every check is fine.

    The first match wins: a failed check (red), a deferred one (amber), one repaired in the last ten minutes (green).
    """
    try:
        stamp = dt.datetime.fromisoformat(str(status.get("updated") or ""))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=dt.timezone.utc)
        recent = abs(now - stamp.timestamp()) < 600
    except (ValueError, OverflowError, OSError):
        recent = False
    checks = reconcile_checks(status)
    for want, style in (("failed", BG_DANGER), ("deferred", BG_WARN), ("repaired", BG_OK)):
        if want == "repaired" and not recent:
            continue
        for _name, state, message in checks:
            if state == want:
                return style, message or f"DATABASE CHECK {want.upper()} - see journalctl -u keystone"
    return None


def build_monitor_footer(
    term_cols: int,
    selected_idx: int,
    confirm_idx: int | None,
    pin_prompt_buf: str | None,
    status_msg: tuple[str, str] | None,
    pin_locked: bool,
) -> list[str]:
    lines: list[str] = [pad_ansi(f"{BLU}{'-' * term_cols}{RST}", term_cols)]
    if status_msg is not None:
        style, msg = status_msg
        if len(msg) + 2 > term_cols:
            msg = cut_at_word(msg, term_cols - 2)
        lines.append(f"{style}{center_ansi(f' {msg} ', term_cols)}{RST}")
        return lines

    if pin_prompt_buf is not None:
        masked = "*" * len(pin_prompt_buf)
        prompt = f" ENTER ADMIN PIN: [{masked:<8}]   [Enter] = Unlock   [Esc] = Cancel "
        lines.append(f"{BG_WARN}{center_ansi(prompt, term_cols)}{RST}")
        return lines

    if confirm_idx is not None:
        key, label, full_desc = MONITOR_ACTIONS[confirm_idx]
        bg = BG_DANGER if key in ("reboot", "shutdown") else BG_WARN
        prompt = f" CONFIRM {full_desc}?   [Y] = Confirm   [N / Esc] = Cancel "
        if len(prompt) > term_cols:  # narrow screen: the short name, so the two keys are not cut off
            prompt = f" CONFIRM {label.split(': ', 1)[-1]}?   [Y] = Confirm   [N / Esc] = Cancel "
        lines.append(f"{bg}{center_ansi(prompt, term_cols)}{RST}")
        return lines

    btns: list[str] = []
    for idx, (act_k, label, _) in enumerate(MONITOR_ACTIONS):
        lbl = label
        if act_k == "configure" and pin_locked:
            lbl = label + " [PIN]"
        if term_cols < 96:
            lbl = lbl.replace(" MODELS", "").replace(" [PIN]", "*")
        if idx == selected_idx:
            btns.append(f"{BG_SEL} [{lbl}] {RST}")
        else:
            btns.append(f"{BOLD}[{lbl}]{RST}")

    sep = "   " if term_cols >= 112 else " "
    lines.append(center_ansi(sep.join(btns), term_cols))
    return lines


def render_monitor_frame(
    term_cols: int,
    term_rows: int,
    cpu_name: str,
    cpu_threads: int,
    snap: TelemetrySnapshot,
    tick: int,
    selected_idx: int,
    confirm_idx: int | None,
    pin_prompt_buf: str | None,
    status_msg: tuple[str, str] | None,
    ks_uuid: str,
    pin_locked: bool,
    setup_pending: bool = False,
    attention: tuple[str, str] | None = None,
) -> list[str]:
    ks = snap.ks
    now_str = dt.datetime.now().strftime("%H:%M:%S" if term_cols < 105 else "%Y-%m-%d %H:%M:%S")
    host = socket.gethostname()
    _, _, route_ip = detect_default_route()
    adv_ip = (ks or {}).get("advertiseIp") or route_ip or "unconfigured"
    ctrl = (ks or {}).get("control") or {}
    aip = (ks or {}).get("aiport") or {}
    sdb = (ks or {}).get("searchDb") or {}

    ks_b = f"{GRN}UP{RST}" if ks else f"{RED}DN{RST}"
    pg_b = f"{GRN}UP{RST}" if snap.pg_up else f"{RED}DN{RST}"
    wh_b = f"{GRN}UP{RST}" if snap.whisper_up else f"{YLW}--{RST}"
    ol_b = f"{GRN}UP{RST}" if snap.ollama_tags is not None else f"{YLW}--{RST}"
    # plain_text: the cut below counts characters, and a control sequence in the name would count as none
    p_name = plain_text(str(ctrl.get("consoleName") or "Protect").strip()) or "Protect"
    p_ver = str(ctrl.get("protectVersion") or "?")[:12]
    ak_b = f"{GRN}OK{RST}" if ctrl.get("connected") else f"{YLW}WAIT{RST}"
    p_tot = int(aip.get("_portTotal") or 1)
    p_con = int(aip.get("_portConnected") or (1 if aip.get("connected") else 0))
    if p_tot > 1:
        ap_b = f"{GRN}{p_con}/{p_tot} OK{RST}" if p_con == p_tot else (f"{YLW}{p_con}/{p_tot} ADPT{RST}" if p_con > 0 else f"{YLW}0/{p_tot} WAIT{RST}")
        ap_short = f"{GRN}{p_con}/{p_tot}{RST}" if p_con == p_tot else f"{YLW}{p_con}/{p_tot}{RST}"
    else:
        ap_b = f"{GRN}OK{RST}" if aip.get("connected") else f"{YLW}WAIT{RST}"
        ap_short = ap_b
    db_b = f"{GRN}OK{RST}" if sdb.get("state") == "connected" else f"{YLW}WAIT{RST}"

    def h2_for(name: str, short: bool) -> str:
        if short:
            return f" Svc: KS[{ks_b}] PG[{pg_b}] WH[{wh_b}] OL[{ol_b}] | {name}({p_ver}): K[{ak_b}] DB[{db_b}] P[{ap_short}]"
        return (
            f" Services: Keystone[{ks_b}] Postgres[{pg_b}] Whisper[{wh_b}] Ollama[{ol_b}]  |  "
            f"Protect: {BOLD}{name}{RST} (v{p_ver}) -> AI-Key[{ak_b}] Search-DB[{db_b}] AI-Port[{ap_b}]"
        )

    out: list[str] = []
    if term_cols < 105:
        h1 = f" KEYSTONE APPLIANCE (TTY1) | {adv_ip} | Up {fmt_uptime(snap.uptime_s)} | {term_cols}x{term_rows} | {now_str}"
    else:
        h1 = f" KEYSTONE AI APPLIANCE (TTY1)  |  {host} ({adv_ip})  |  Up: {fmt_uptime(snap.uptime_s)}  |  {term_cols}x{term_rows}  |  {now_str}"
    # The three link states end the row and must stay on it: the long words give way first, then the console's name.
    short = term_cols < 105 or visible_len(h2_for(p_name, False)) > term_cols
    h2 = h2_for(p_name, short)
    if visible_len(h2) > term_cols:
        h2 = h2_for(p_name[: max(1, len(p_name) - (visible_len(h2) - term_cols) - 1)] + "~", short)
    out.append(f"{BG_HDR}{pad_ansi(h1, term_cols)}{RST}")
    out.append(pad_ansi(h2, term_cols))
    if attention is not None:
        a_style, a_text = attention
        for sep in (" - ", " ("):
            if len(a_text) + 2 > term_cols:  # narrow screen: the headline stays, the hint and the detail give way
                a_text = a_text.split(sep, 1)[0]
        if len(a_text) + 2 > term_cols:  # still too long: stop after a whole word, never inside an address
            a_text = cut_at_word(a_text, term_cols - 2)
        out.append(f"{a_style}{center_ansi(f' {a_text} ', term_cols)}{RST}")
    if setup_pending:
        # Stands in for the rule under the header, so the frame keeps its exact row count.
        how = "and enter the admin PIN" if pin_locked else "to open the setup wizard"
        out.append(f"{BG_WARN}{center_ansi(f' SETUP NOT FINISHED: press 4 or C {how} ', term_cols)}{RST}")
    else:
        out.append(pad_ansi(f"{BLU}{'-' * term_cols}{RST}", term_cols))

    # The attention line takes its row from the body, so the frame keeps its exact row count.
    body_budget = max(12, term_rows - 5) - (1 if attention is not None else 0)
    if term_cols >= 156:
        gap = 3
        lw = (term_cols - gap) // 2
        rw = term_cols - gap - lw
        compact_v = body_budget < 32
        left = build_cpu_gpu_totals_section(lw, compact_v, cpu_name, cpu_threads, snap, ks_uuid)
        two_up_models = body_budget < 30
        m_lines = build_models_section(rw, snap.models, two_up=two_up_models)
        rem_cam_rows = max(4, body_budget - len(m_lines) - 1)
        c_lines = build_cameras_section(rw, ks, max_rows=rem_cam_rows, tick=tick)
        right = m_lines + [" " * rw] + c_lines
        sep = f" {BLU}|{RST} "
        for i in range(min(body_budget, max(len(left), len(right)))):
            ls = left[i] if i < len(left) else (" " * lw)
            rs = right[i] if i < len(right) else (" " * rw)
            out.append(f"{ls}{sep}{rs}")
    else:
        compact_v = body_budget < 46
        top = build_cpu_gpu_totals_section(term_cols, compact_v, cpu_name, cpu_threads, snap, ks_uuid)
        out.extend(top)
        rem = body_budget - len(top)
        if rem >= 6:
            need_two_up = rem < (len(snap.models) + 12)
            m_lines = build_models_section(term_cols, snap.models, two_up=need_two_up)
            out.extend(m_lines)
            rem2 = body_budget - len(top) - len(m_lines)
            if rem2 >= 4:
                c_lines = build_cameras_section(term_cols, ks, max_rows=rem2, tick=tick)
                out.extend(c_lines)

    target_before_footer = max(3, term_rows - 2)
    out = out[:target_before_footer]
    while len(out) < target_before_footer:
        out.append(" " * term_cols)

    out.extend(build_monitor_footer(term_cols, selected_idx, confirm_idx, pin_prompt_buf, status_msg, pin_locked))
    return out[:term_rows]


# ---------------------------------------------------------------------------
# Interactive Field Specification for Setup Wizard & 8-Tab Config Center
# ---------------------------------------------------------------------------

ADVERTISE_HELP = "Blank = automatic (follows DHCP/static changes); type an address only to pin it"
IFACE_HELP = "Enter picks an interface as it is set now (undoes network edits)"
NET_RESULT_S = 600.0  # a network change takes minutes: its result waits for an operator who has walked away
ROUTE_CHECK_S = 5.0  # how often an untouched wizard looks for a late DHCP answer
# What the hostname and firewall step works from: an edit of one of these is applied by every save.
HOST_STEP_FIELDS = ("system_hostname", "controller_ip", "trusted_peers", "ssh_enabled", "web_lan_enabled")


@dataclass
class MenuField:
    key: str
    label: str
    kind: str  # "bool" | "choice" | "text" | "float" | "int" | "secret" | "action" | "info" (read-only)
    choices: tuple[str, ...] = ()
    help_text: str = ""


class ConfigTuiController:
    """Manages interactive state for both First-Boot Setup Wizard and 8-Tab Configuration Center."""

    def __init__(self, paths: AppliancePaths) -> None:
        self.paths = paths
        self.draft: ApplianceSettings = load_all_settings(paths)
        self.saved_copy: ApplianceSettings = copy.deepcopy(self.draft)
        self.dirty: bool = False
        self.tab_idx: int = 0
        self.row_idx: int = 0
        self.wizard_step: int = 0  # 0..3
        self.wizard_preset: str = "auto"
        self.wizard_pin: str = ""

        self.edit_field: MenuField | None = None
        self.edit_buf: str = ""
        self.banner: tuple[str, str] | None = None
        self.banner_deadline: float = 0.0
        self.confirm_discard: bool = False
        self.confirm_reset_adoption: bool = False
        self.confirm_factory_default: bool = False
        # The inspect result of a USB backup that waits for the operator's Y; its private copy is on disk meanwhile.
        self.confirm_usb_restore: dict[str, Any] | None = None

        self.probe: NetProbe | None = None  # who configures probe_iface; read it through network_probe()
        self.probe_iface: str = ""
        self.can_revert_network: bool = False
        self.last_net: NetReport | None = None  # the network step of the last save; None when it had none
        self.address_in_use: list[str] | None = None  # the values refused because another device has the address
        self.interrupted: bool = False  # the banner on screen is the one about an interrupted network change
        self.guess_controller: bool = True  # False once a backup has brought the Protect address (never True again)

        self.modal_title: str = ""
        self.modal_lines: list[str] = []
        self.modal_scroll: int = 0
        self.modal_report: bool = False

        self.cached_nics: list[dict[str, Any]] = []
        self.cached_gpus: list[dict[str, Any]] = []
        self.cached_models: list[dict[str, Any]] = []
        self.cached_usbs: list[dict[str, str]] = []
        self.last_probe_msg: str = "Not tested yet — press Enter on [Test Protect Reachability]"
        self.refresh_hardware_lists()

    def reload_from_disk(self) -> None:
        self.draft = load_all_settings(self.paths)
        self.derive_from_route(self.draft)
        self.saved_copy = copy.deepcopy(self.draft)
        self.dirty = False
        self.can_revert_network = network_revert_available(self.paths)
        self.refresh_hardware_lists()

    def derive_from_route(self, settings: ApplianceSettings) -> None:
        """What the form takes from the host: the interface, what its manager has saved, a first guess for Protect."""
        dev_if, gw_ip, _src_ip = detect_default_route()
        if not settings.network_iface and dev_if:
            settings.network_iface = dev_if
        self.probe, self.probe_iface = probe_network(self.paths, settings.network_iface), settings.network_iface
        prefill_network(settings, self.probe)
        # A first-boot guess only: once setup is finished, 192.168.1.1 is an address the operator saved.
        if self.guess_controller and not settings.setup_completed and settings.controller_ip in {"", "192.168.1.1"} and gw_ip:
            settings.controller_ip = gw_ip

    def follow_default_route(self) -> None:
        """tty1 does not wait for the network at boot: a form nobody has edited yet follows a late DHCP answer."""
        try:
            fresh = load_all_settings(self.paths)
        except Exception:  # what reload_from_disk said about such files is still on screen
            return
        self.derive_from_route(fresh)
        for name in (*NETWORK_FIELDS, *(["controller_ip"] if self.guess_controller else [])):
            setattr(self.draft, name, getattr(fresh, name))
            setattr(self.saved_copy, name, getattr(fresh, name))
        if self.interrupted:
            self.show_interrupted_change()

    def refresh_after_reload(self, *, forget: tuple[str, ...] = ()) -> None:
        """Read the settings again: the reload's gpu-autoconfig may have written a new advertise address, which a
        later save from the old draft would replace. Unsaved edits stay, except those of the fields in `forget`."""
        edits: dict[str, Any] = {}
        if self.dirty:
            edits = {
                name: value for name, value in vars(self.draft).items()
                if name not in forget and value != getattr(self.saved_copy, name)
            }
        try:
            self.reload_from_disk()
        except Exception:  # the result of the action matters more than the draft
            return
        for name, value in edits.items():
            setattr(self.draft, name, value)
        self.dirty = bool(edits)

    def network_probe(self) -> NetProbe:
        """Who configures the interface on the form; asked again whenever another one is on it."""
        if self.probe is None or self.probe_iface != self.draft.network_iface:
            self.probe, self.probe_iface = probe_network(self.paths, self.draft.network_iface), self.draft.network_iface
        return self.probe

    def network_values(self) -> list[str]:
        return [str(getattr(self.draft, name)) for name in NETWORK_FIELDS]

    def network_edited(self) -> bool:
        base = self.saved_copy
        if not base.network_iface and self.draft.network_iface:  # no default route: naming the card changes nothing on it
            base = copy.copy(base)
            base.network_iface = self.draft.network_iface
            prefill_network(base, self.network_probe(), other_card=True)
        return any(getattr(self.draft, name) != getattr(base, name) for name in NETWORK_FIELDS)

    def show_interrupted_change(self) -> None:
        """Say so when a power loss cut a network change off, and whether the interface came up with it."""
        try:
            report = interrupted_network_change(self.paths)
        except Exception:
            report = None
        if report is not None:
            self.set_banner(BG_WARN if report.ok else BG_DANGER, plain_text(report.headline), seconds=NET_RESULT_S)
            self.interrupted = True

    def refresh_hardware_lists(self) -> None:
        self.cached_nics = list_network_interfaces()
        gpus, _ = query_gpus()
        self.cached_gpus = gpus
        self.cached_usbs = list_removable_usb_partitions()
        self.refresh_model_status()

    def refresh_model_status(self) -> None:
        prefetch_bin = Path("/usr/local/bin/keystone-prefetch-models")
        local_bin = Path(__file__).resolve().parent / "prefetch-models.py"
        script = prefetch_bin if prefetch_bin.is_file() else local_bin
        if not script.is_file():
            self.cached_models = []
            return
        try:
            res = subprocess.run(
                [sys.executable, str(script), "--keystone-dir", str(self.paths.keystone_dir), "--status-json"],
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            if res.returncode == 0:
                self.cached_models = json.loads(res.stdout).get("models", [])
        except Exception:
            self.cached_models = []

    def set_banner(self, style: str, msg: str, seconds: float = 6.0) -> None:
        # Callers quote typed and restored values, error texts and paths: none of that may draw on the terminal.
        self.banner = (style, plain_text(msg))
        self.banner_deadline = time.monotonic() + seconds
        self.interrupted = False

    def open_modal(self, title: str, lines: list[str], *, report: bool = False) -> None:
        self.modal_title = title
        # A report carries this console's own colours and is made safe line by line; a log or a command's output is not.
        self.modal_lines = (lines if report else [plain_text(ln) for ln in lines]) or ["(no output)"]
        # A log opens at its end with long lines cut at the edge; a report opens at its top with long lines wrapped.
        self.modal_report = report
        self.modal_scroll = 0 if report else max(0, len(self.modal_lines) - 18)

    def gpu_uuid_choices(self) -> tuple[str, ...]:
        uuids = ["all"] + [g["uuid"] for g in self.cached_gpus if g.get("uuid")]
        return tuple(dict.fromkeys(uuids))

    def nic_choices(self) -> tuple[str, ...]:
        names = [n["name"] for n in self.cached_nics if n.get("name")]
        if self.draft.network_iface and self.draft.network_iface not in names:
            names.insert(0, self.draft.network_iface)
        return tuple(names) if names else ("eth0",)

    def network_rows(self, rows: list[MenuField]) -> list[MenuField]:
        """The rows of the network form: read-only when the interface cannot be changed, and the revert when there is one."""
        if not self.network_probe().drivable:
            for f in rows:
                if f.key in NETWORK_FIELDS and f.key != "network_iface":
                    f.kind, f.help_text = "info", "Read-only on this box; the reason is shown above"
        if self.can_revert_network:
            rows.append(MenuField("act_revert_network", "[ Revert Last Network Change ]", "action", help_text="Puts back the settings from before the last change and checks them"))
        return rows

    def network_note(self, cols: int) -> list[str]:
        """Why the network fields are read-only, and the address the kernel has now; nothing when they are not."""
        probe = self.network_probe()
        if probe.drivable:
            return []
        now = f" {self.draft.network_iface} now has {', '.join(probe.addresses) or 'no IPv4 address'}." if self.draft.network_iface else ""
        text = f"{YLW}Network settings are read-only: {plain_text(probe.reason)}.{plain_text(now)}{RST}"
        return [pad_ansi(f" {piece}", cols) for piece in wrap_ansi(text, cols - 2)]

    def fields_for_tab(self, tab_idx: int) -> list[MenuField]:
        tkey = CONFIG_TABS[tab_idx][0]
        if tkey == "protect":
            return [
                MenuField("controller_ip", "UniFi Protect Console IPv4", "text", help_text="IPv4 of CloudKey / UNVR / UDM running Protect"),
                MenuField("act_probe_protect", "[ Test Protect Reachability (:443 & :7442) ]", "action", help_text=self.last_probe_msg),
                MenuField("advertise_ip", "Appliance Advertise LAN IP", "text", help_text=ADVERTISE_HELP),
                MenuField("device_enabled", "Virtual AI Key (:8080 + Search DB :5432)", "bool", help_text="Emulates AI Key (Find Anything, STT, Captions, Legacy LPR/Face)"),
                MenuField("device_hostname", "Virtual AI Key Hostname", "text"),
                MenuField("aiport_enabled", "Virtual AI Port (:443 Real-Time Streams)", "bool", help_text="Emulates AI Port for ONVIF & legacy G3/G4 cameras (10 cams)"),
                MenuField("aiport_hostname", "Virtual AI Port Hostname", "text"),
                MenuField("aiport_restream_tls", "AI Port RTSPS TLS Restream (:7441)", "bool", help_text="Off = plain RTSP :7447 (lowest CPU), On = RTSPS :7441"),
                MenuField("trusted_peers", "Extra Trusted Protect CIDRs/IPs", "text", help_text="Comma-separated NAT/routed VLAN source IPs (optional)"),
                MenuField("controller_api_key", "Protect Integration API Key", "secret", help_text="Optional local Protect API key to pull friendly camera names"),
                MenuField("aiport2_enabled", "2nd Virtual AI Port (+10 Cams, Shared VRAM)", "bool", help_text="Shares loaded GPU models in-process (0 MiB extra model VRAM) on its own LAN IPv4"),
                MenuField("aiport2_ip", "2nd AI Port Dedicated LAN IPv4", "text", help_text="Unused LAN IPv4 on same subnet (required when 2nd AI Port is ON)"),
                MenuField("aiport2_hostname", "2nd AI Port Hostname", "text", help_text="Shown in UniFi Protect Devices list (default: keystone-aiport-2)"),
                MenuField("aiport2_parent_iface", "2nd AI Port Parent NIC (blank=auto)", "text", help_text="Blank = primary LAN NIC (e.g. enp3s0 / eth0) for macvlan"),
                MenuField("aiport2_subnet", "2nd AI Port LAN CIDR (blank=auto)", "text", help_text="Blank = auto-detect from parent NIC (e.g. 192.168.1.0/24)"),
                MenuField("aiport2_gateway", "2nd AI Port Gateway IPv4 (blank=auto)", "text", help_text="Blank = default LAN gateway or UniFi Protect IPv4"),
            ]
        if tkey == "network":
            return self.network_rows([
                MenuField("system_hostname", "Appliance OS Hostname", "text"),
                MenuField("network_iface", "Primary Network Interface", "choice", choices=self.nic_choices(), help_text=IFACE_HELP),
                MenuField("network_mode", "IPv4 Addressing Mode", "choice", choices=("dhcp", "static")),
                MenuField("static_ip_cidr", "Static IPv4 / Prefix (CIDR)", "text", help_text="Example: 192.168.1.50/24 (used when mode = static)"),
                MenuField("static_gateway", "Static Default Gateway IPv4", "text", help_text="Example: 192.168.1.1"),
                MenuField("static_dns", "Static DNS Servers (CSV)", "text", help_text="Example: 1.1.1.1, 8.8.8.8"),
                MenuField("ssh_enabled", "Allow SSH Remote Login (TCP :22)", "bool", help_text="UFW rule for port 22/tcp; takes effect only while ufw is active"),
                MenuField("web_lan_enabled", "Expose Local Web Status UI on LAN (:8088)", "bool", help_text="Off = 127.0.0.1 only; On = 0.0.0.0:8088"),
                MenuField("act_apply_network", "[ Apply Network & Firewall Rules Now ]", "action", help_text=netlib.help_text(self.network_probe().manager)),
            ])
        if tkey == "gpu":
            gchoices = self.gpu_uuid_choices()
            return [
                MenuField("gpu_pin_mode", "GPU Assignment Policy", "choice", choices=("auto", "manual"), help_text="auto = largest GPU runs LLM+Whisper, 2nd GPU runs Keystone"),
                MenuField("keystone_gpu_uuid", "Keystone Pipelines GPU UUID", "choice", choices=gchoices, help_text="Used when policy = manual"),
                MenuField("whisper_gpu_uuid", "Whisper STT GPU UUID", "choice", choices=gchoices, help_text="Used when policy = manual"),
                MenuField("ollama_gpu_uuid", "Ollama Vision-LLM GPU UUID", "choice", choices=gchoices, help_text="Used when policy = manual"),
                MenuField("aiport2_gpu_uuid", "2nd AI Port Pipelines GPU UUID", "choice", choices=gchoices, help_text="Used when policy = manual (shares ONNX weights read-only)"),
                MenuField("ffmpeg_hwaccel", "Camera Video Decode Backend", "choice", choices=("auto", "none"), help_text="auto = NVIDIA NVDEC (-hwaccel cuda)"),
                MenuField("restart_on_gpu_loss", "Auto-Restart Container on GPU Context Loss", "bool"),
                MenuField("act_run_autoconfig", "[ Re-Run GPU Topology & CDI Autoconfig Now ]", "action", help_text="Refreshes /var/run/cdi/nvidia.yaml + nvdriver-cdi-patch"),
            ]
        if tkey == "vision_det":
            return [
                MenuField("detector_variant", "Smart Object Detector Model", "choice", choices=DETECTOR_VARIANTS, help_text="dfine_x = 59.3% COCO mAP FP16 flagship"),
                MenuField("detect_fps", "Camera Detection Sample FPS", "float", help_text="Frames/sec per camera (default 2.0)"),
                MenuField("confidence_threshold", "Object Confidence Floor (0.20..0.95)", "float", help_text="0.55 reduces night IR spiderweb/foliage false alarms"),
                MenuField("analyze_max_width", "Analyzer Max Width (px)", "choice", choices=("640", "960", "1280", "1920")),
                MenuField("motion_crops", "1080p Distant Motion Crops (0..4)", "choice", choices=("0", "1", "2", "3", "4")),
                MenuField("package_enabled", "Package Detection", "bool"),
                MenuField("package_quantization", "Package Detector Weights", "choice", choices=PACKAGE_VARIANTS, help_text="x_fp16 = D-FINE-X Obj365 FP16 (49.5% AP)"),
                MenuField("package_clip_verify", "Zero-Shot CLIP Package Verification", "bool"),
                MenuField("faces_enabled", "Face Recognition (SCRFD + ArcFace)", "bool"),
                MenuField("face_detector", "Face Detector Model", "choice", choices=FACE_DETECTORS),
                MenuField("face_det_size", "Face Scan Resolution (px)", "choice", choices=("640", "800", "1024", "1280")),
                MenuField("face_recognizer", "Face Embedding Model", "choice", choices=FACE_RECOGNIZERS),
                MenuField("face_min_similarity", "Face Match Similarity Threshold", "float"),
                MenuField("enhance_enabled", "GFPGAN Face + RealESRGAN 4x Plate SR", "bool"),
                MenuField("lpr_enabled", "License Plate Recognition (LPR)", "bool"),
                MenuField("lpr_detector", "License Plate Detector", "choice", choices=LPR_DETECTORS),
                MenuField("lpr_ocr_model", "License Plate OCR Model", "choice", choices=LPR_OCR_MODELS),
                MenuField("lpr_plate_format", "Plate Look-Alike Format", "choice", choices=("us", "de", "us,de")),
                MenuField("vehicles_spec", "Known Vehicles (PLATE=Name; ...)", "text", help_text="Example: ABC1234=Alice White Sedan; XYZ999=Work Van"),
                MenuField("audio_vad_enabled", "Silero v6 Speech Detection (VAD)", "bool"),
                MenuField("audio_alarms_enabled", "Google YAMNet Smart Audio Alarms", "bool"),
                MenuField("audio_alarms_threshold", "Audio Alarm Confidence Floor", "float"),
            ]
        if tkey == "llm_stt":
            return [
                MenuField("stt_profile", "Speech-to-Text (Whisper) Engine", "choice", choices=tuple(k for k, _ in STT_PROFILES), help_text="openai_large_v3 = Full 1.55B 100-language CUDA STT"),
                MenuField("stt_language", "Forced STT Language ISO (blank=auto)", "text", help_text="Blank = 100-lang auto; or en, zh, yue, es, fr, de, ja..."),
                MenuField("whisper_compute_type", "Whisper GPU Precision", "choice", choices=("auto", "float16", "int8_float16"), help_text="auto = float16 on a dedicated >=11GB or any >=15GB GPU, else int8_float16"),
                MenuField("vision_provider", "Event Descriptions / AI Summary LLM", "choice", choices=VISION_PROVIDERS, help_text="ollama = local GPU VLM; disabled = zero LLM VRAM"),
                MenuField("vision_model", "Vision-LLM Model Name", "text", help_text="qwen3.5:9b (12GB+ GPU) or qwen3.5:4b (8GB GPU)"),
                MenuField("vision_base_url", "Vision-LLM Server Base URL", "text", help_text="Local Ollama = http://127.0.0.1:11434"),
                MenuField("vision_api_key", "External Vision API Key (if cloud)", "secret"),
                MenuField("vision_language", "AI Summary Output Language (blank=en)", "text", help_text="Example: English, French, Traditional Chinese"),
                MenuField("clip_quantization", "Find Anything CLIP ViT-L/14 Precision", "choice", choices=("fp16", "fp32"), help_text="fp16 saves ~900 MiB VRAM with identical accuracy"),
                MenuField("retroactive_processing", "Retroactive Historical Event Backfill", "bool", help_text="Indexes pre-adoption NVR thumbnails in batches of 50"),
                MenuField("search_language", "Find Anything Query Language", "choice", choices=SEARCH_LANGUAGES),
                MenuField("interview_portal_enabled", "Interview Room Report Portal (:8090)", "bool", help_text="Per-camera timeline (Hourly -> 15m -> Raw Script) & reports"),
                MenuField("interview_summary_lang", "Interview Report Summary Language", "choice", choices=("en", "bilingual", "zh-HK"), help_text="en = English 15m/1h summaries (raw speech auto-detects 100+ langs)"),
            ]
        if tkey == "models":
            return [
                MenuField("act_refresh_models", "[ Refresh On-Disk AI Model Cache Status ]", "action", help_text="Scans /opt/keystone/state/models, whisper-cache, and Ollama"),
                MenuField("act_prefetch_onnx", "[ Download & SHA-256 Verify All 13 ONNX Models ]", "action", help_text="Verifies D-FINE-X, SCRFD-10G, CLIP FP16, GFPGAN, RealESRGAN, LPR, Audio"),
                MenuField("act_prefetch_whisper", "[ Pre-Download Whisper Large-v3 (+ Turbo) ]", "action", help_text="Caches faster-whisper-large-v3 & turbo in whisper-cache"),
                MenuField("act_pull_qwen9b", "[ Pull Ollama qwen3.5:9b (Flagship 12GB+ VLM) ]", "action"),
                MenuField("act_pull_qwen4b", "[ Pull Ollama qwen3.5:4b (Compact 8GB VLM) ]", "action"),
            ]
        if tkey == "backup":
            return [
                MenuField("act_scan_usb", "[ Rescan Removable USB Drives ]", "action", help_text=f"{len(self.cached_usbs)} USB partition(s) currently detected"),
                MenuField("act_usb_backup", "[ Backup 11 KB Protect Identity + Config to USB ]", "action", help_text="Writes keystone-identity-<host>-<timestamp>.tar.zst to USB #1"),
                MenuField("act_usb_restore", "[ Restore Latest Protect Identity + Config from USB ]", "action", help_text="Imports newest keystone-identity-*.tar.zst from USB #1 & reloads"),
                MenuField("act_reset_adoption", "[ Factory-Reset Protect Adoption Identity ]", "action", help_text="Saves local backup then clears certs/tokens to pair a new NVR"),
                MenuField("act_factory_default", "[ Reset Appliance to Factory Default (New Deployment) ]", "action", help_text="Wipes ALL certs, DB, transcripts, PIN & settings (keeps 15 AI models)"),
            ]
        # system
        return [
            MenuField("act_set_pin", "[ Set / Change tty1 4-8 Digit Admin PIN ]", "action", help_text="Protects Configure / Reboot / Shutdown on physical screen"),
            MenuField("act_clear_pin", "[ Disable tty1 Admin PIN Lock ]", "action"),
            MenuField("powerbtn_hold_seconds", "Physical Power Button Hold Seconds", "float", help_text="Default 1.0s (plays 3 beeps + Kokoro voice then powers off)"),
            MenuField("act_test_audio", "[ Test Shutdown Beeps & Neural Voice Audio ]", "action", help_text="Plays announcement across Analog, HDMI/DP, and piezo buzzer"),
            MenuField("act_logs_keystone", "[ View Live Keystone Container Logs ]", "action"),
            MenuField("act_logs_nvdriver", "[ View Kernel nvdriver (nvidia_rs) Logs ]", "action"),
            MenuField("act_factory_default", "[ Reset Appliance to Factory Default (New Deployment) ]", "action", help_text="Wipes ALL certs, DB, transcripts, PIN & settings (keeps 15 AI models)"),
            MenuField("act_open_wizard", "[ Re-Run 4-Step First-Boot Guided Setup Wizard ]", "action"),
        ]

    def fields_for_wizard(self, step_idx: int) -> list[MenuField]:
        if step_idx == 0:
            return self.network_rows([
                MenuField("system_hostname", "Appliance Hostname", "text"),
                MenuField("network_iface", "Network Interface", "choice", choices=self.nic_choices(), help_text=IFACE_HELP),
                MenuField("network_mode", "IPv4 Mode", "choice", choices=("dhcp", "static")),
                MenuField("static_ip_cidr", "Static IPv4/CIDR (if static)", "text", help_text="e.g. 192.168.1.50/24"),
                MenuField("static_gateway", "Gateway IPv4 (if static)", "text", help_text="e.g. 192.168.1.1"),
                MenuField("static_dns", "DNS Servers (if static)", "text"),
                MenuField("advertise_ip", "Advertise LAN IP to Protect", "text", help_text=ADVERTISE_HELP),
            ])
        if step_idx == 1:
            return [
                MenuField("controller_ip", "UniFi Protect Console IPv4", "text", help_text="IPv4 of your UNVR / UDM / CloudKey+"),
                MenuField("act_probe_protect", "[ Test Protect Reachability (:443 & :7442) ]", "action", help_text=self.last_probe_msg),
                MenuField("device_enabled", "Enable Virtual AI Key (:8080)", "bool"),
                MenuField("aiport_enabled", "Enable Virtual AI Port (:443)", "bool"),
                MenuField("controller_api_key", "Protect API Key (Optional)", "secret", help_text="Optional: shows friendly camera names on tty1"),
                MenuField("act_usb_restore", "[ Optional: Import Existing 11 KB Identity From USB ]", "action"),
            ]
        if step_idx == 2:
            return [
                MenuField("wiz_preset", "Hardware & AI Workload Preset", "choice", choices=("auto", "max_vlm", "lean_8gb"), help_text="auto = tailors VLM + Whisper precision to detected GPUs"),
                MenuField("detector_variant", "Object Detector", "choice", choices=DETECTOR_VARIANTS),
                MenuField("stt_profile", "Whisper Speech-to-Text", "choice", choices=tuple(k for k, _ in STT_PROFILES)),
                MenuField("vision_provider", "Vision-LLM Event Captions", "choice", choices=VISION_PROVIDERS),
                MenuField("vision_model", "Vision-LLM Model", "text"),
                MenuField("retroactive_processing", "Retroactive Historical Search Backfill", "bool"),
            ]
        return [
            MenuField("wiz_pin", "New Admin PIN (4-8 digits, blank = keep)", "secret", help_text="Blank changes nothing; to remove a PIN use Disable PIN in tab 8"),
            MenuField("powerbtn_hold_seconds", "Power Button Hold Seconds", "float"),
            MenuField("act_finish_wizard", "[ SAVE, APPLY FIREWALL & START KEYSTONE APPLIANCE ]", "action", help_text="Writes config, scopes UFW, runs GPU autoconfig, and launches NOC monitor"),
        ]

    def get_display_value(self, f: MenuField) -> str:
        if f.kind == "action":
            return ""
        if f.key == "wiz_preset":
            labels = {
                "auto": "Auto Smart GPU Preset (Recommended)",
                "max_vlm": "Full Flagship + Ollama qwen3.5:9b + Whisper Large-v3",
                "lean_8gb": "Single 8GB GPU Lean (D-FINE-X + Whisper Turbo, LLM Off)",
            }
            return labels.get(self.wizard_preset, self.wizard_preset)
        if f.key == "wiz_pin":
            if self.wizard_pin:
                return "*" * len(self.wizard_pin)
            return "(unchanged, PIN is set)" if self.draft.pin_enabled else "(no PIN)"
        if f.kind == "info":  # not the draft: what the interface has, as far as it can be read
            probe = self.network_probe()
            return plain_text({
                "network_mode": probe.saved.mode if probe.saved else "not known",
                "static_ip_cidr": ", ".join(probe.addresses) or "no IPv4 address",
                "static_gateway": probe.gateway or "none",
                "static_dns": ", ".join(probe.saved.dns) if probe.saved and probe.saved.dns else "not known",
            }[f.key])
        val = getattr(self.draft, f.key, "")
        if f.kind == "bool":
            return f"{GRN}ON {RST}" if val else f"{DIM}OFF{RST}"
        if f.kind == "secret":
            s = str(val or "")
            return ("*" * min(12, len(s)) + f" ({len(s)} chars)") if s else "(not set)"
        # A restored config.yaml may hold anything: nothing in it may move the cursor or keep the frame from being sent.
        return plain_text(val)

    def apply_wizard_preset(self, preset: str) -> None:
        self.wizard_preset = preset
        max_vram = max((g.get("vram_total", 0.0) for g in self.cached_gpus), default=0.0)
        dual = len(self.cached_gpus) >= 2
        self.draft.detector_variant = "dfine_x"
        self.draft.package_quantization = "x_fp16"
        self.draft.face_detector = "scrfd_10g"
        if preset == "max_vlm" or (preset == "auto" and ((dual and max_vram >= 11_000) or max_vram >= 15_000)):
            self.draft.vision_provider = "ollama"
            self.draft.vision_model = "qwen3.5:9b"
            self.draft.stt_profile = "openai_large_v3"
            # The auto preset leaves the Whisper precision to gpu-autoconfig; only the two named presets pin it.
            self.draft.whisper_compute_type = "float16" if preset == "max_vlm" else "auto"
        elif preset == "lean_8gb":
            self.draft.vision_provider = "disabled"
            self.draft.stt_profile = "openai_turbo"
            self.draft.whisper_compute_type = "int8_float16"
        else:
            self.draft.vision_provider = "disabled"
            self.draft.stt_profile = "openai_large_v3"
            self.draft.whisper_compute_type = "auto"
        self.dirty = True


# Limit of each model download action in tab 6; its wait line quotes it. Keep it above the 3300 s that
# prefetch-models.py gives one Whisper model (WHISPER_DOWNLOAD_TIMEOUT_S), or that limit never applies.
MODEL_ACTION_TIMEOUT_S = 3600


def _captured_text(part: bytes | str | None) -> str:
    # TimeoutExpired carries what was captured so far as bytes, even when run() was given text=True.
    if isinstance(part, bytes):
        return part.decode("utf-8", errors="replace")
    return part or ""


def run_privileged(argv: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    if os.geteuid() != 0:
        argv = ["/usr/bin/sudo", "-n", *argv]
    try:
        # errors="replace": one byte that is not UTF-8 in what docker prints must not raise out of the action.
        return subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        # run() has already killed the helper. Hand back a failed result (124, as timeout(1) does):
        # an exception escaping to the main loop takes the whole tty1 console down, unsaved edits included.
        # What the helper printed before the limit is kept, so the operator can see how far it got.
        err = _captured_text(exc.stderr).rstrip()
        note = f"timed out after {timeout}s"
        return subprocess.CompletedProcess(argv, 124, _captured_text(exc.stdout), f"{err}\n{note}" if err else note)
    except OSError as exc:
        return subprocess.CompletedProcess(argv, 127, "", str(exc))


RELOAD_DB_ATTENTION = "RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)"


def compose_argv(kdir: str) -> list[str]:
    """The fixed `docker compose` prefix of this appliance's stack; the caller appends the verb."""
    return [
        "/usr/bin/docker", "compose",
        "--project-directory", kdir,
        "-f", f"{kdir}/docker-compose.yml",
        "-f", f"{kdir}/docker-compose.cuda.yml",
        "-f", f"{kdir}/docker-compose.ollama.yml",
        "-f", f"{kdir}/docker-compose.whisper.yml",
    ]


def aiport_compose_argv(kdir: str) -> list[str]:
    """`docker compose` prefix for the optional secondary Virtual AI Port overlay."""
    return [
        "/usr/bin/docker", "compose",
        "--project-directory", kdir,
        "-f", f"{kdir}/docker-compose.aiport.yml",
    ]


def last_line(res: subprocess.CompletedProcess[str], default: str, room: int = 64) -> str:
    """The last line a failed command printed, cut to `room` characters and safe to draw."""
    # Output that is only blank lines has no last line to show; nothing a command printed may draw on the screen.
    said = (res.stderr or "").strip() or (res.stdout or "").strip() or default
    return plain_text(said.splitlines()[-1])[:room]


def execute_appliance_action(paths: AppliancePaths, action_key: str) -> tuple[str, str]:
    kdir = str(paths.keystone_dir)
    if action_key == "reload":
        autoconf = Path("/usr/local/bin/keystone-gpu-autoconfig")
        if autoconf.is_file():
            run_privileged(["/usr/bin/python3", str(autoconf), "--keystone-dir", kdir], timeout=30)
        # As keystone.service does: database up, then make it follow this unit's .env (admin key, Protect access
        # rule) before Keystone is recreated. Both exit codes are ignored; the recorded status is read below.
        run_privileged([*compose_argv(kdir), "up", "-d", "postgres"], timeout=120)
        run_privileged(
            ["/usr/bin/python3", "/usr/local/bin/keystone-config-ctl", "--keystone-dir", kdir, "reconcile"], timeout=120
        )
        res = run_privileged(
            [*compose_argv(kdir), "up", "-d", "--force-recreate", "keystone", "ollama", "whisper"], timeout=240
        )
        if res.returncode == 0:
            cur_env = stored_env(paths) or {}
            ap2_flag = cur_env.get("KEYSTONE_AIPORT2_ENABLED", "").strip().lower()
            ap2_inproc = cur_env.get("KEYSTONE_AIPORT2_INPROC", "true").strip().lower() not in {"0", "false", "no", "off"}
            if (paths.keystone_dir / "docker-compose.aiport.yml").is_file():
                if ap2_flag in {"1", "true", "yes", "on"} and not ap2_inproc:
                    run_privileged(
                        ["/usr/bin/install", "-d", "-m", "0700", "-o", "10001", "-g", "10001", f"{kdir}/state-aiport-2"],
                        timeout=15,
                    )
                    ap2 = run_privileged([*aiport_compose_argv(kdir), "up", "-d", "--force-recreate"], timeout=180)
                    if ap2.returncode != 0:
                        return (BG_DANGER, f"2ND AI PORT ERROR: {last_line(ap2, 'aiport-2 failed')}")
                elif ap2_flag in {"0", "false", "no", "off"} or (
                    ap2_flag in {"1", "true", "yes", "on"} and ap2_inproc and (paths.keystone_dir / "state-aiport-2").is_dir()
                ):
                    run_privileged([*aiport_compose_argv(kdir), "down"], timeout=60)
            wbin = Path("/usr/local/bin/keystone-vram-warmup")
            if wbin.is_file():
                warm = run_privileged(["/usr/bin/python3", str(wbin), "--keystone-dir", kdir], timeout=120)
                if warm.returncode != 0:
                    return (BG_WARN, "AI MODELS & CONTAINERS RELOADED — VRAM PRE-WARM DID NOT FINISH")
            checks = reconcile_checks(load_reconcile_status(paths))
            if any(state in ("deferred", "failed") for _name, state, _msg in checks):
                return (BG_WARN, RELOAD_DB_ATTENTION)
            return (BG_OK, "ALL AI MODELS & CONTAINERS RELOADED & PRE-WARMED IN VRAM")
        return (BG_DANGER, f"RELOAD ERROR: {last_line(res, 'reload failed')}")

    # systemd 257 and later refuse a reboot or poweroff, root's too, while a program holds a "block" inhibitor, as
    # apt does during dpkg. A command killed by a signal counts as done: the shutdown it asked for ends it that way.
    # logind answers "already in progress" while an earlier request is still being carried out (it may be waiting
    # for its delay inhibitors): that is no refusal, the appliance is on its way down, or to sleep.
    if action_key == "reboot":
        res = run_privileged(["/usr/bin/systemctl", "reboot"], timeout=15)
        if res.returncode > 0 and "in progress" in (res.stderr or ""):
            return (BG_WARN, "A SHUTDOWN, REBOOT OR SLEEP IS ALREADY UNDER WAY...")
        if res.returncode > 0:
            return (BG_DANGER, f"NOT REBOOTING: {last_line(res, 'refused', 58)}")
        return (BG_WARN, "REBOOTING APPLIANCE...")

    if action_key == "shutdown":
        pbtn = Path("/usr/local/bin/keystone-powerbtn")
        if pbtn.is_file():
            # 25 s: the announcement, and after a refusal the 5 s for which the helper keeps its banner up
            res = run_privileged(["/usr/bin/python3", str(pbtn), "--announce-and-poweroff"], timeout=25)
        else:
            res = run_privileged(["/usr/bin/systemctl", "poweroff"], timeout=15)
        if res.returncode > 0 and "in progress" in (res.stderr or ""):
            return (BG_WARN, "A SHUTDOWN, REBOOT OR SLEEP IS ALREADY UNDER WAY...")
        if res.returncode > 0:
            return (BG_DANGER, f"NOT SHUTTING DOWN: {last_line(res, 'refused', 58)}")
        return (BG_DANGER, "SHUTTING DOWN APPLIANCE...")

    return (BG_WARN, "Unknown action")


def reload_stack(paths: AppliancePaths) -> tuple[str, str]:
    """The reload that follows a restore or a factory reset, as a result to show whatever happens in it: Keystone is
    stopped by then, and an exception that ended the console there would leave it stopped with nothing on screen."""
    try:
        return execute_appliance_action(paths, "reload")
    except Exception as exc:  # noqa: BLE001
        return (BG_DANGER, f"RELOAD ERROR: {(plain_text(exc) or type(exc).__name__)[:64]}")


# ---------------------------------------------------------------------------
# Renderers for 8-Tab Configuration Center & First-Boot Setup Wizard
# ---------------------------------------------------------------------------

EDIT_MAX_CHARS = 512  # longest value the inline editor accepts (cloud API keys, the known-vehicles list)


def edit_prompt(ctl: ConfigTuiController, field: MenuField, cols: int, hints: str) -> str:
    """Inline-editor bar: counts the characters and keeps the end of the value, where the cursor is, on screen."""
    shown = ("*" * len(ctl.edit_buf)) if field.kind == "secret" else plain_text(ctl.edit_buf)
    count = f" ({len(ctl.edit_buf)}/{EDIT_MAX_CHARS}): "
    label = field.label
    if len(f" EDIT {label}{count}{shown}_{hints}") > cols:
        hints = "  [Esc]=Cancel "  # the cancel key stays on screen: the other hints, the label and the value give way
        spare = cols - len(" EDIT ") - len(count) - 22 - len(hints)  # 22: "<", 20 characters of the value, the cursor
        if len(label) > spare:
            label = label[: max(1, spare - 1)] + "~"
    head = f" EDIT {label}{count}"
    room = max(8, cols - len(head) - 1 - len(hints))
    if len(shown) > room:
        shown = f"<{shown[-(room - 1):]}"
    return f"{head}{shown}_{hints}"


def render_restore_confirm(out: list[str], cols: int, rows: int, inspected: dict[str, Any], unsaved: bool) -> list[str]:
    """The restore confirmation under the three header rows the caller has drawn: what the backup is, what the
    restore changes, then the warnings. Nothing is scrolled: on a short screen the first lines win."""
    made = plain_text(inspected.get("created") or "") or "not recorded (backup made by older software)"
    theirs = plain_text(inspected.get("controller_ip") or "") or "not set"
    mine = plain_text(inspected.get("local_controller_ip") or "") or "not set"
    body = [
        f"Backup file: {BOLD}{plain_text(inspected.get('archive') or 'unnamed')}{RST}",
        f"Made: {made}",
        f"Source host: {plain_text(inspected.get('source_host') or '') or 'not recorded'}",
        f"Protect console in backup: {theirs} (this unit now: {mine})",
        "",
        *textwrap.wrap(
            "This unit takes over that Protect pairing. If the backup came from another unit, power that unit off first.",
            width=max(20, cols - 2),
        ),
        "Kept from this unit: database key, GPU assignment, network address.",
        "",
    ]
    warnings = list(inspected.get("warnings") or [])
    if unsaved:  # the restore reloads the draft: say so while N still keeps what was typed
        warnings.insert(0, RESTORE_DROPS_EDITS)
    # Wrapped, not cut: what a warning asks for (note a key down, power a unit off) is read before Y is pressed.
    wrapped = [wrap_ansi(f"{YLW}{plain_text(text)}{RST}", cols - 2) for text in warnings]
    room = max(0, rows - 6) - len(body)
    if wrapped and sum(len(pieces) for pieces in wrapped) > room:
        # The first ones win, none is shown in part, and the last row says how many are missing.
        fit, room = 0, room - 1
        while len(wrapped[fit]) <= room:
            room -= len(wrapped[fit])
            fit += 1
        wrapped = [*wrapped[:fit], [f"{YLW}... and {len(wrapped) - fit} more warning(s), listed in the report after the restore{RST}"]]
    for pieces in wrapped:
        body.extend(pieces)
    out.append(sec_header("RESTORE PROTECT IDENTITY FROM USB - NOTHING HAS BEEN CHANGED YET", cols))
    for ln in body[: max(0, rows - 6)]:
        out.append(pad_ansi(" " + ln, cols))
    while len(out) < rows - 2:
        out.append(" " * cols)
    out.append(pad_ansi(f"{BLU}{'-' * cols}{RST}", cols))
    prompt = " RESTORE THIS BACKUP ONTO THIS UNIT?   [Y] = Restore   [N / Esc] = Cancel "
    out.append(f"{BG_DANGER}{center_ansi(prompt, cols)}{RST}")
    return out[:rows]


def render_factory_reset_confirm(out: list[str], cols: int, rows: int) -> list[str]:
    """Full-screen confirmation before wiping all previous deployment data for a brand-new deployment."""
    items_wiped = (
        "- UniFi Protect mTLS adoption certs, private keys, tokens & ALL rollback archives",
        "- Protect Console IP, API keys, trusted peers, UFW rules & 2nd Virtual AI Port IP",
        "- PostgreSQL Find Anything search DB (pgdata/) & enrolled face recognition data",
        "- Interview Room transcripts, actions, 15m/1h summaries & generated reports",
        "- Custom config.yaml / .env settings, known license plates, hostname & Admin PIN",
    )
    body: list[str] = [
        f"{RED}{BOLD}PERMANENTLY WIPED (0 data left from previous deployment):{RST}",
        *(piece for item in items_wiped for piece in wrap_ansi(f"  {item}", max(20, cols - 2))),
        "",
        f"{GRN}{BOLD}KEPT INTACT (offline-ready for the new deployment):{RST}",
        *wrap_ansi(
            "  - Open-source nvdriver (nvidia_rs), Docker CUDA containers & all 15 cached GPU AI models (state/models, whisper-cache, ollama/models)",
            max(20, cols - 2),
        ),
        "",
        *wrap_ansi(
            f"{YLW}After reset, containers restart clean and tty1 opens Step 1/4 of the First-Boot Guided Setup Wizard.{RST}",
            max(20, cols - 2),
        ),
    ]
    out.append(sec_header("RESET TO FACTORY DEFAULT (NEW DEPLOYMENT) - NOTHING CHANGED YET", cols))
    for ln in body[: max(0, rows - 6)]:
        out.append(pad_ansi(" " + ln, cols))
    while len(out) < rows - 2:
        out.append(" " * cols)
    out.append(pad_ansi(f"{BLU}{'-' * cols}{RST}", cols))
    prompt = " WIPE ALL PREVIOUS SETUP DATA & FACTORY-RESET?   [Y] = Reset   [N / Esc] = Cancel "
    if len(prompt) > cols:
        prompt = " WIPE ALL SETUP DATA & FACTORY-RESET?  [Y]=Reset  [N/Esc]=Cancel "
    out.append(f"{BG_DANGER}{center_ansi(prompt, cols)}{RST}")
    return out[:rows]


def banner_rows(ctl: ConfigTuiController, cols: int, most: int) -> list[str]:
    """The banner while it is due, else nothing. A text longer than the bottom row takes rows above it, up to `most`;
    what does not fit even then ends in three dots."""
    if ctl.banner is None or time.monotonic() >= ctl.banner_deadline:
        return []
    st_bg, msg = ctl.banner
    text = textwrap.wrap(msg, width=cols - 2, break_on_hyphens=False) or [""]
    if len(text) > max(1, most):
        text = [*text[: max(1, most) - 1], cut_at_word(" ".join(text[max(1, most) - 1 :]), cols - 2)]
    return [f"{st_bg}{center_ansi(f' {ln} ', cols)}{RST}" for ln in text]


def help_rows(label: str, help_text: str, cols: int, most: int) -> list[str]:
    """The help line of the selected row, on as many rows as it needs (or cut after a word when there are too few)."""
    lead = len(label) + 3
    text = textwrap.wrap(help_text, width=cols - lead) or [""]
    if len(text) > max(1, most):
        text = [cut_at_word(help_text, cols - lead)]
    rows = [pad_ansi(f" {YLW}{label}:{RST} {text[0]}", cols)]
    return rows + [pad_ansi(" " * lead + ln, cols) for ln in text[1:]]


def render_config_frame(cols: int, rows: int, ctl: ConfigTuiController) -> list[str]:
    out: list[str] = []
    dirty_tag = f" {YLW}[UNSAVED EDITS]{RST}{BG_HDR}" if ctl.dirty else ""
    h1 = f" KEYSTONE TTY1 CONFIGURATION CENTER{dirty_tag}  |  Arrows: Navigate  Enter: Edit/Run  S: Save & Apply  Esc: Monitor"
    if visible_len(h1) > cols:  # narrow screens keep the two keys that would otherwise be cut off
        h1 = f" KEYSTONE TTY1 CONFIGURATION CENTER{dirty_tag}  |  S: Save  Esc: Monitor"
    out.append(f"{BG_HDR}{pad_ansi(h1, cols)}{RST}")

    # Tab bar
    tab_cells: list[str] = []
    for idx, (_tk, tlabel) in enumerate(CONFIG_TABS):
        # The full labels need 104 columns: one in front, [label] and a space for each of the eight tabs.
        lbl = tlabel if cols >= 104 else tlabel.split(".")[0] + "." + tlabel.split(".")[1][:4]
        if idx == ctl.tab_idx:
            tab_cells.append(f"{BG_TAB} {lbl} {RST}")
        else:
            tab_cells.append(f"{DIM}[{lbl}]{RST}")
    out.append(pad_ansi(" " + " ".join(tab_cells), cols))
    out.append(pad_ansi(f"{BLU}{'-' * cols}{RST}", cols))

    if ctl.confirm_usb_restore is not None:
        return render_restore_confirm(out, cols, rows, ctl.confirm_usb_restore, ctl.dirty)

    if ctl.confirm_factory_default:
        return render_factory_reset_confirm(out, cols, rows)

    # Modal overlay (logs / command output)
    if ctl.modal_title:
        out.append(sec_header(f"{ctl.modal_title} (Up/Down/PgUp/PgDn to scroll, Esc/Enter to close)", cols))
        avail = max(6, rows - 6)
        modal_lines = ctl.modal_lines
        if ctl.modal_report:
            modal_lines = [piece for ln in modal_lines for piece in wrap_ansi(ln, cols - 2)]
        max_sc = max(0, len(modal_lines) - avail)
        ctl.modal_scroll = max(0, min(ctl.modal_scroll, max_sc))
        for ln in modal_lines[ctl.modal_scroll : ctl.modal_scroll + avail]:
            out.append(pad_ansi(" " + ln, cols))
        while len(out) < rows - 2:
            out.append(" " * cols)
        out.append(pad_ansi(f"{BLU}{'-' * cols}{RST}", cols))
        out.append(f"{BG_SEL}{center_ansi(' [Enter / Esc] Close Viewer ', cols)}{RST}")
        return out[:rows]

    fields = ctl.fields_for_tab(ctl.tab_idx)
    ctl.row_idx = max(0, min(ctl.row_idx, max(0, len(fields) - 1)))

    # Optional context summary banner at top of specific tabs
    tkey = CONFIG_TABS[ctl.tab_idx][0]
    info_lines: list[str] = []
    if tkey == "network":
        nic_summary = ", ".join(
            f"{n['name']}({'UP' if n['carrier'] else 'DN'}:{','.join(n['ipv4']) or 'no-ip'})"
            for n in ctl.cached_nics[:4]
        ) or "none detected"
        info_lines.append(pad_ansi(f" {CYN}Detected NICs:{RST} {plain_text(nic_summary)}", cols))
        info_lines.extend(ctl.network_note(cols))
    elif tkey == "gpu":
        g_summary = " | ".join(
            f"GPU{g['index']} {g['name']} ({g['vram_total']:.0f}M, Gen{g['gen_cur']}x{g['width_cur']}, {g['uuid'][:12]}..)"
            for g in ctl.cached_gpus
        ) or "No GPUs reported by nvidia-smi"
        info_lines.append(pad_ansi(f" {CYN}Driver:{RST} {BOLD}{detect_gpu_driver_badge()}{RST}  |  {g_summary}", cols))
    elif tkey == "models":
        rdy = sum(1 for m in ctl.cached_models if m.get("ready"))
        info_lines.append(pad_ansi(f" {CYN}Model Cache:{RST} {BOLD}{rdy}/{len(ctl.cached_models)}{RST} verified in {ctl.paths.keystone_dir}", cols))
        # The missing rows come first (stable sort) and the list takes the room the screen has. If missing rows
        # still do not fit, the last line counts them, so none is dropped without a word.
        ordered = sorted(ctl.cached_models, key=lambda m: bool(m.get("ready")))
        room = max(3, rows - 16)
        left_out = sum(1 for m in ordered[room:] if not m.get("ready"))
        if left_out:
            room -= 1
            left_out = sum(1 for m in ordered[room:] if not m.get("ready"))
        for m in ordered[:room]:
            badge = f"{GRN}READY  {RST}" if m.get("ready") else f"{YLW}MISSING{RST}"
            info_lines.append(pad_ansi(f"   [{badge}] {m['name']:<32} {m.get('size_mb', 0):>7.1f} MB", cols))
        if left_out:
            info_lines.append(pad_ansi(f"   [{YLW}MISSING{RST}] ... and {left_out} more that do not fit on this screen", cols))
    elif tkey == "backup":
        if ctl.cached_usbs:
            u_str = ", ".join(plain_text(f"{u['path']} ({u['label']} {u['size']} {u['fstype']})") for u in ctl.cached_usbs)
        else:
            u_str = "No removable USB filesystem detected (plug in a FAT32/exFAT/ext4 USB stick & Rescan)"
        info_lines.append(pad_ansi(f" {CYN}USB Storage:{RST} {u_str}", cols))

    out.extend(info_lines)
    if info_lines:
        out.append(pad_ansi(f"{DIM}{'.' * cols}{RST}", cols))

    asking = ctl.edit_field is not None or ctl.confirm_reset_adoption or ctl.confirm_discard
    bar = [] if asking else banner_rows(ctl, cols, rows - len(out) - 7)
    tips = help_rows("Tip", fields[ctl.row_idx].help_text if fields else "", cols, rows - len(out) - 6 - max(1, len(bar)))
    foot = len(tips) + 1 + max(1, len(bar))
    avail_rows = max(5, rows - len(out) - foot)
    start_idx = 0
    if ctl.row_idx >= avail_rows:
        start_idx = ctl.row_idx - avail_rows + 1
    visible_fields = fields[start_idx : start_idx + avail_rows]

    lbl_w = max(26, min(46, cols // 2 - 2))
    val_w = max(16, cols - lbl_w - 8)
    for offset, f in enumerate(visible_fields, start=start_idx):
        sel = offset == ctl.row_idx
        prefix = " > " if sel else "   "
        if f.kind == "action":
            line_txt = f"{prefix}{CYN if not sel else ''}{f.label}{RST}"
        else:
            vstr = ctl.get_display_value(f)
            c_lbl = pad_ansi(f"{prefix}{f.label}", lbl_w + 3)
            line_txt = f"{c_lbl} : {pad_ansi(vstr, val_w)}"
        if sel:
            plain = ANSI_RE.sub("", line_txt)
            out.append(f"{BG_SEL}{pad_ansi(plain, cols)}{RST}")
        else:
            out.append(pad_ansi(line_txt, cols))

    while len(out) < rows - foot:
        out.append(" " * cols)

    out.extend(tips)
    out.append(pad_ansi(f"{BLU}{'-' * cols}{RST}", cols))

    # Bottom bar: inline editor, confirmation, banner, or shortcut legend
    if ctl.edit_field is not None:
        prompt = edit_prompt(ctl, ctl.edit_field, cols, "   [Enter]=OK  [Esc]=Cancel  [Ctrl+U]=Clear ")
        out.append(f"{BG_WARN}{pad_ansi(prompt, cols)}{RST}")
    elif ctl.confirm_reset_adoption:
        prompt = " FACTORY-RESET PROTECT ADOPTION CERTS? (Backup saved first)  [Y]=Confirm  [N/Esc]=Cancel "
        if len(prompt) > cols:  # narrow screen: a shorter question, so the two keys are not cut off
            prompt = " FACTORY-RESET PROTECT ADOPTION CERTS?  [Y]=Confirm  [N/Esc]=Cancel "
        out.append(f"{BG_DANGER}{center_ansi(prompt, cols)}{RST}")
    elif ctl.confirm_discard:
        prompt = " DISCARD UNSAVED CHANGES AND RETURN TO MONITOR?  [Y]=Discard  [S]=Save & Apply  [N/Esc]=Stay "
        if len(prompt) > cols:
            prompt = " DISCARD UNSAVED CHANGES?  [Y]=Discard  [S]=Save & Apply  [N/Esc]=Stay "
        out.append(f"{BG_WARN}{center_ansi(prompt, cols)}{RST}")
    elif bar:
        out.extend(bar)
    else:
        legend = " [Left/Right] Switch Tab   [Up/Down] Select   [Enter/Space] Toggle/Edit   [S / F10] Save & Apply   [Esc] Live Monitor "
        if len(legend) > cols:
            legend = " Left/Right:Tab  Up/Down:Select  Enter:Edit  S:Save & Apply  Esc:Monitor "
        out.append(center_ansi(f"{BOLD}{legend}{RST}", cols))

    return out[:rows]


def render_wizard_frame(cols: int, rows: int, ctl: ConfigTuiController) -> list[str]:
    out: list[str] = []
    step_titles = (
        "STEP 1/4: NETWORK & APPLIANCE IP",
        "STEP 2/4: UNIFI PROTECT CONNECTION",
        "STEP 3/4: GPU & AI MODEL PROFILE",
        "STEP 4/4: SECURITY PIN & LAUNCH",
    )
    h1 = f" KEYSTONE AI APPLIANCE — FIRST-BOOT SETUP WIZARD (TTY1)  |  {step_titles[ctl.wizard_step]}"
    out.append(f"{BG_HDR}{pad_ansi(h1, cols)}{RST}")

    steps_bar = []
    for idx, st_lbl in enumerate(("1.Network", "2.Protect", "3.AI Profile", "4.Finish")):
        if idx == ctl.wizard_step:
            steps_bar.append(f"{BG_TAB} {st_lbl} {RST}")
        elif idx < ctl.wizard_step:
            steps_bar.append(f"{GRN}[{st_lbl} OK]{RST}")
        else:
            steps_bar.append(f"{DIM}[{st_lbl}]{RST}")
    out.append(pad_ansi(" Progress: " + " -> ".join(steps_bar), cols))
    out.append(pad_ansi(f"{BLU}{'-' * cols}{RST}", cols))

    if ctl.confirm_usb_restore is not None:
        return render_restore_confirm(out, cols, rows, ctl.confirm_usb_restore, ctl.dirty)

    if ctl.confirm_factory_default:
        return render_factory_reset_confirm(out, cols, rows)

    if ctl.modal_title:
        return render_config_frame(cols, rows, ctl)

    # Hardware summary card
    g_desc = ", ".join(f"{g['name']} ({g['vram_total']:.0f} MiB, PCIe x{g['width_cur']})" for g in ctl.cached_gpus) or "No NVIDIA GPU detected yet"
    n_desc = ", ".join(f"{n['name']} ({','.join(n['ipv4']) or 'DHCP pending'})" for n in ctl.cached_nics[:3]) or "No NIC detected"
    out.append(pad_ansi(f" {CYN}Detected GPUs [{detect_gpu_driver_badge()}]:{RST} {BOLD}{g_desc}{RST}", cols))
    out.append(pad_ansi(f" {CYN}Detected Network:{RST} {n_desc}", cols))
    if ctl.wizard_step == 0:
        out.extend(ctl.network_note(cols))
    out.append(pad_ansi(f"{DIM}{'.' * cols}{RST}", cols))

    fields = ctl.fields_for_wizard(ctl.wizard_step)
    ctl.row_idx = max(0, min(ctl.row_idx, max(0, len(fields) - 1)))
    room = rows - len(out) - len(fields) - 1
    bar = [] if ctl.edit_field is not None or ctl.confirm_discard else banner_rows(ctl, cols, room - 1)
    tips = help_rows("Guide", fields[ctl.row_idx].help_text if fields else "", cols, room - max(1, len(bar)))

    lbl_w = max(28, min(48, cols // 2))
    val_w = max(16, cols - lbl_w - 8)
    for idx, f in enumerate(fields):
        sel = idx == ctl.row_idx
        prefix = " > " if sel else "   "
        if f.kind == "action":
            style = GRN if f.key == "act_finish_wizard" else CYN
            line_txt = f"{prefix}{style if not sel else ''}{BOLD}{f.label}{RST}"
        else:
            vstr = ctl.get_display_value(f)
            line_txt = f"{pad_ansi(prefix + f.label, lbl_w + 3)} : {pad_ansi(vstr, val_w)}"
        if sel:
            out.append(f"{BG_SEL}{pad_ansi(ANSI_RE.sub('', line_txt), cols)}{RST}")
        else:
            out.append(pad_ansi(line_txt, cols))

    while len(out) < rows - len(tips) - 1 - max(1, len(bar)):
        out.append(" " * cols)

    out.extend(tips)
    out.append(pad_ansi(f"{BLU}{'-' * cols}{RST}", cols))

    if ctl.edit_field is not None:
        prompt = edit_prompt(ctl, ctl.edit_field, cols, "   [Enter]=OK  [Esc]=Cancel ")
        out.append(f"{BG_WARN}{pad_ansi(prompt, cols)}{RST}")
    elif ctl.confirm_discard:
        prompt = " DISCARD UNSAVED CHANGES AND RETURN TO MONITOR?  [Y]=Discard  [N/Esc]=Stay "
        out.append(f"{BG_WARN}{center_ansi(prompt, cols)}{RST}")
    elif bar:
        out.extend(bar)
    else:
        nav = " [Up/Down] Select Field   [Enter] Edit/Toggle   [Left/Right or PgUp/PgDn] Prev/Next Step   [F10] Finish & Start "
        if len(nav) > cols:
            nav = " Up/Down:Field  Enter:Edit  Left/Right:Step  F10:Finish & Start "
        out.append(center_ansi(f"{BOLD}{nav}{RST}", cols))

    return out[:rows]


# ---------------------------------------------------------------------------
# Action & Keystroke Handling
# ---------------------------------------------------------------------------

_OWN_SGR = frozenset((RST, BOLD, DIM, RED, GRN, YLW, BLU, MAG, CYN, BG_HDR, BG_SEL, BG_TAB, BG_WARN, BG_DANGER, BG_OK))


# Two cells on the Linux console by its own table, whatever Python's data says of them: is_double_width() in vt.c
# up to 6.15, and (second row) what the generated table of later kernels adds to it and to an older Python's
# "wide": the emoji blocks as a whole, and the symbols that Unicode 16 made wide.
_VT_WIDE = (
    (0x1100, 0x115F), (0x2329, 0x232A), (0x2E80, 0x303E), (0x3040, 0xA4CF), (0xAC00, 0xD7A3), (0xF900, 0xFAFF),
    (0xFE10, 0xFE19), (0xFE30, 0xFE6F), (0xFF00, 0xFF60), (0xFFE0, 0xFFE6), (0x20000, 0x3FFFD),
    (0x2630, 0x2637), (0x268A, 0x268F), (0x1D300, 0x1D376), (0x1F000, 0x1F02F), (0x1F0A0, 0x1F0FF), (0x1F300, 0x1F64F),
    (0x1F680, 0x1FAFF),
)


def _one_cell(text: str) -> str:
    if text.isascii() and text.isprintable():
        return text
    # Not printable covers control characters, a bare ESC, zero-width marks and half a surrogate pair (which stdout
    # cannot encode at all); a wide or combining character does not fill exactly the one cell visible_len() counted.
    return "".join(
        ch if ch.isprintable() and not unicodedata.combining(ch) and unicodedata.east_asian_width(ch) not in ("W", "F")
        and not any(lo <= ord(ch) <= hi for lo, hi in _VT_WIDE) else "?"
        for ch in text
    )


def _screen_safe(line: str) -> str:
    """A frame row as it may reach the terminal: this program's own colours and glyphs of one cell, nothing else.

    Names and output from outside (cameras, USB labels, logs) are drawn on many rows. The width visible_len()
    counted stays exact: a control sequence that is not one of the colours above counted as nothing and is dropped
    (also one ending in "m": ESC[12m switches the Linux console to another character set until it is reset), and
    every character that is not one printable cell becomes "?".
    """
    out: list[str] = []
    pos = 0
    for match in ANSI_RE.finditer(line):
        out.append(_one_cell(line[pos:match.start()]))
        if match.group(0) in _OWN_SGR:
            out.append(match.group(0))
        pos = match.end()
    out.append(_one_cell(line[pos:]))
    return "".join(out)


def draw_lines(frame: list[str]) -> None:
    buf = ["\033[H"]
    for idx, line in enumerate(frame):
        end = "\n" if idx < len(frame) - 1 else ""
        line = _screen_safe(line)
        # As on tty8: an ASCII row fills its line exactly, and an erase after a full row blanks its last cell
        # (the "~" of a cut row). Any other row may fill fewer cells than it has characters and keeps the erase.
        erase = "" if line.isascii() else "\033[K"
        buf.append(f"{line}{erase}{end}")
    buf.append("\033[J")
    sys.stdout.write("".join(buf))
    sys.stdout.flush()


# One token per key press. Sequences stay whole on purpose: the Linux console sends F1-F5 as ESC [ [ A..E
# and Alt+key as ESC key, and neither may be taken for a bare Esc followed by ordinary keys.
KEY_RE = re.compile(r"\x1b\[\[[A-E]|\x1b\[[0-?]*[ -/]*[@-~]|\x1bO[ -~]|\x1b[^\x1b]|\x1b|.", re.S)
_KEY_DECODER = codecs.getincrementaldecoder("utf-8")(errors="ignore")


def read_key_nonblocking(fd: int) -> str:
    try:
        data = os.read(fd, 4096)
    except OSError:
        return ""
    return _KEY_DECODER.decode(data)


def split_keys(text: str) -> list[str]:
    """Split one read() into single keys: a paste, type-ahead or a busy loop delivers several at once."""
    return KEY_RE.findall(text)


def discard_typeahead(fd: int, pending: list[str]) -> None:
    """Drop the keys typed while a blocking action ran, so they cannot answer whatever it leaves on screen."""
    pending.clear()
    _KEY_DECODER.reset()
    if fd >= 0:
        try:
            termios.tcflush(fd, termios.TCIFLUSH)
        except termios.error:
            pass


class RawTtyGuard:
    def __init__(self, fd: int, kiosk: bool) -> None:
        self.fd = fd
        self.kiosk = kiosk
        self.orig: list[Any] | None = None

    def __enter__(self) -> RawTtyGuard:
        if self.fd < 0:
            return self
        try:
            self.orig = termios.tcgetattr(self.fd)
            attrs = termios.tcgetattr(self.fd)
            flags = termios.ICANON | termios.ECHO
            if self.kiosk:
                flags |= termios.ISIG | termios.IEXTEN
            attrs[3] &= ~flags
            attrs[0] &= ~(termios.IXON | termios.ICRNL)
            attrs[6][termios.VMIN] = 0
            attrs[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSADRAIN, attrs)
        except Exception:
            self.orig = None
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self.orig is not None and self.fd >= 0:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.orig)
            except Exception:
                pass


def network_busy(ctl: ConfigTuiController, then: str = "") -> str:
    manager = ctl.network_probe().manager or "the network manager"
    return f"{netlib.busy_message(manager)} THIS CAN TAKE A FEW MINUTES - DO NOT POWER OFF.{then}"


def run_network_change(ctl: ConfigTuiController, change: Any) -> NetReport:
    """Run one network transaction. A signal that arrives meanwhile is answered after it: the change would be left
    half done, and an ignored signal would stay ignored in the DHCP client that the change starts."""
    with hold_signals() as arrived:
        net = network_change_report(change)
    replay_signals(arrived)
    ctl.probe = None  # whatever became of it, the interface is looked at again
    ctl.can_revert_network = network_revert_available(ctl.paths)
    return net


def show_network_failure(ctl: ConfigTuiController, net: NetReport) -> None:
    said = plain_text(" ".join(net.lines()))
    last = f"Last step: {plain_text(net.steps[-1])}" if net.steps else ""
    ctl.set_banner(BG_DANGER, " | ".join(filter(None, (said, last))), seconds=NET_RESULT_S)
    if net.status == "broken":  # the interface may be down: this one stays until the operator closes it
        steps = [f"Step: {plain_text(step)}" for step in net.steps]
        ctl.open_modal("NETWORK RESULT", [f"{RED}{said}{RST}", *steps], report=True)


def show_save_result(
    ctl: ConfigTuiController, report: HostApplyReport | None, reload_result: tuple[str, str], *, network_first: bool
) -> None:
    """One banner for a save: its colour is that of the worst part, and what needs attention comes first."""
    style, stack = reload_result[0], f"SAVED & APPLIED: {reload_result[1]}"
    net = ctl.last_net
    net_warns = net is not None and (net.status in ("applied_warn", "refused") or bool(net.warnings))
    lines = report.lines() if report is not None else net.lines() if net is not None else []
    if net is not None and net.status == "refused" and net.steps:
        last = net.steps[-1].removeprefix("not valid: ")
        if last not in net.headline:
            lines.insert(lines.index(net.lines()[-1]) + 1, f"Last step: {last}")
    if style == BG_OK and (net_warns or (report is not None and report.has_warning)):
        style = BG_WARN
    if style == BG_DANGER:
        first = 0  # the reload failed: that before anything else
    elif network_first or net_warns or (report is not None and report.hostname.warning):
        first = len(lines)
    else:
        first = len(report.firewall.lines) if report is not None and report.firewall.warning else 0
    text = " | ".join([*lines[:first], stack, *lines[first:]])
    changed = net is not None and net.status != "unchanged"
    ctl.set_banner(style, plain_text(text), seconds=NET_RESULT_S if changed and style != BG_OK else 12.0 if lines else 6.0)


def stored_env(paths: AppliancePaths) -> dict[str, str] | None:
    """What .env holds, for validate_settings; None when it cannot be read (the save that follows says why)."""
    try:
        return read_env_map(paths.env_path)
    except (OSError, ValueError):
        return None


def save_and_reload_stack(
    ctl: ConfigTuiController,
    *,
    apply_net: bool = False,
    network_action: bool = False,
    new_pin: str = "",
    redraw_busy: Any = lambda _msg: None,
) -> bool:
    """Validate, apply edited network fields, save, apply hostname and firewall (apply_net), reload the stack.

    The network goes first: when its change is not in force nothing is saved and this returns False. Fields nobody
    edited run no network command, unless the operator asked for one (network_action).
    """
    ctl.last_net = None
    edited = ctl.network_edited()
    # S on the tabs: a typed hostname or a changed firewall setting must not be reported as applied and then be gone.
    apply_net = apply_net or any(getattr(ctl.draft, name) != getattr(ctl.saved_copy, name) for name in HOST_STEP_FIELDS)
    errs = validate_settings(ctl.draft, check_network=edited, env=stored_env(ctl.paths))
    if errs:
        ctl.set_banner(BG_DANGER, f"VALIDATION ERROR: {plain_text(errs[0])}", seconds=8.0)
        return False
    if edited or (network_action and ctl.network_probe().drivable):
        values = ctl.network_values()
        redraw_busy(network_busy(ctl, " KEYSTONE RESTARTS AFTERWARDS."))
        ctl.last_net = run_network_change(
            ctl, lambda: apply_network(ctl.paths, ctl.draft, allow_address_in_use=ctl.address_in_use == values)
        )
        # The same values applied once more are the operator's answer to "already used by another device".
        ctl.address_in_use = values if is_address_in_use(ctl.last_net) else None
        # Nobody edited it and nothing was touched: a configuration this console would not set (no gateway, a /32), or
        # one that cannot be made live now, must not keep the hostname, the firewall and the other settings back.
        if not ctl.last_net.ok and (edited or ctl.last_net.status != "refused"):
            show_network_failure(ctl, ctl.last_net)
            return False
        for name in NETWORK_FIELDS:  # in force from here on, also when the save below fails
            setattr(ctl.saved_copy, name, getattr(ctl.draft, name))
    elif network_action:
        redraw_busy("APPLYING HOSTNAME & UFW RULES, THEN KEYSTONE RESTARTS - PLEASE WAIT...")

    report: HostApplyReport | None = None
    try:
        if new_pin:
            meta = load_appliance_meta(ctl.paths)
            set_admin_pin(meta, new_pin)
            save_appliance_meta(ctl.paths, meta)
            ctl.draft.pin_enabled = True
        ctl.draft.setup_completed = True
        save_all_settings(ctl.paths, ctl.draft, check_network=edited)
        if apply_net:
            report = apply_host_network_and_firewall(ctl.paths, ctl.draft, network=False)
            report.network = ctl.last_net
    except Exception as exc:
        applied = f" | {ctl.last_net.headline}" if ctl.last_net is not None else ""
        ctl.set_banner(BG_DANGER, plain_text(f"SAVE ERROR: {exc}{applied}"), seconds=NET_RESULT_S if applied else 8.0)
        return False

    ctl.saved_copy = copy.deepcopy(ctl.draft)
    ctl.dirty = False
    if ctl.last_net is not None:
        redraw_busy("NETWORK STEP DONE, SETTINGS SAVED. RESTARTING KEYSTONE - PLEASE WAIT...")
    reload_result = execute_appliance_action(ctl.paths, "reload")
    _HTTP_JSON_CACHE.clear()
    ctl.refresh_after_reload()
    show_save_result(ctl, report, reload_result, network_first=network_action)
    return True


def run_network_revert(ctl: ConfigTuiController, redraw_busy: Any) -> None:
    """Put the last network change back. Keystone is restarted after it, because it announces the address of this box."""
    running = load_appliance_meta(ctl.paths).setup_completed
    redraw_busy(network_busy(ctl, " KEYSTONE RESTARTS AFTERWARDS." if running else ""))
    net = run_network_change(ctl, lambda: revert_network(ctl.paths))
    if net.status != "rolled_back":  # for a revert this is the good result
        show_network_failure(ctl, net)
        return
    style, said = BG_WARN if net.warnings else BG_OK, " ".join(net.lines())
    if running:
        redraw_busy("NETWORK STEP DONE. RESTARTING KEYSTONE - PLEASE WAIT...")
        reload_style, reload_msg = execute_appliance_action(ctl.paths, "reload")
        _HTTP_JSON_CACHE.clear()
        style = style if reload_style == BG_OK else reload_style
        said = f"{said} | {reload_msg}"
    ctl.refresh_after_reload(forget=NETWORK_FIELDS)
    ctl.set_banner(style, plain_text(said), seconds=20.0 if style == BG_OK else NET_RESULT_S)


# What the operator set for this unit itself. A restore brings the Protect pairing and config.yaml, so these
# draft values outlive the reload of the draft that follows it (the wizard has not saved them yet).
RESTORE_KEEPS_DRAFT = (
    "system_hostname", "network_iface", "network_mode", "static_ip_cidr", "static_gateway", "static_dns",
    "advertise_ip", "ssh_enabled", "powerbtn_hold_seconds",
)
# Shown on the confirmation while the draft has unsaved edits; it names what RESTORE_KEEPS_DRAFT holds.
RESTORE_DROPS_EDITS = "Unsaved edits are dropped, except appliance hostname/IP, SSH and power button."
_PUT_BACK = "Restore failed, previous identity put back: "  # how apply_identity_restore starts that error
FIREWALL_AFTER_RESTORE = "[ Apply Network & Firewall Rules Now ] on tab 2 updates them."
# What the ufw rules are made from and a backup can bring (.env and config.yaml); the Protect address is in the report.
FIREWALL_FROM_BACKUP = ("trusted_peers", "web_lan_enabled")


def restore_check_line(label: str, status: dict[str, Any], name: str) -> tuple[str, bool]:
    """One reconcile check as a line of the restore report, and whether it still needs something."""
    state, message = next(((st, msg) for nm, st, msg in reconcile_checks(status) if nm == name), ("", ""))
    if state == "ok":
        return f"{label}: OK", False
    if state == "repaired":
        return f"{label}: {'RE-MATCHED TO THIS UNIT' if name == 'db_admin' else 'UPDATED'}", False
    if state == "waiting":
        return f"{label}: {message}", False  # no database yet: it is created from this unit's .env
    if state == "failed":
        return f"{RED}{label}: FAILED: {message}{RST}", True
    reason = message.split(" - ", 1)[0] or "no result recorded"
    return f"{YLW}{label}: NOT CHECKED: {reason} - checked again automatically at the next start or reload{RST}", True


def rollback_copy_line(path_text: str) -> str:
    """File name and folder apart: a narrow screen then wraps between the two and not inside the path."""
    rollback = Path(path_text)
    if "/" not in path_text:
        return "Rollback copy: none (there was no identity before)"
    return f"Rollback copy: {rollback.name} in {rollback.parent}"


def restore_outcome(
    report: dict[str, Any],
    failure: str,
    status: dict[str, Any],
    reload_result: tuple[str, str],
    *,
    finished_unit: bool = False,
    rules_moved: bool = False,
) -> tuple[tuple[str, str], list[str]]:
    """The banner and the report lines of a restore that got as far as stopping Keystone.

    `report` is what apply_identity_restore returned, or {} when it raised; `failure` is then its error text.
    `finished_unit`: the setup wizard is behind this unit, so nothing will run the firewall step by itself.
    `rules_moved`: the backup brought other trusted peers or another setting of the LAN web interface.
    """
    reload_style, reload_msg = reload_result
    checks = [
        restore_check_line("Database access for the console", status, "protect_access"),
        restore_check_line("Database key", status, "db_admin"),
    ]
    pending = sum(1 for _line, needs in checks if needs)
    if reload_style == BG_WARN and (reload_msg != RELOAD_DB_ATTENTION or not pending):
        pending += 1  # the reload is short of something that is not one of the two checks
    reload_colour = {BG_OK: "", BG_WARN: YLW}.get(reload_style, RED)
    tail = [*(line for line, _needs in checks), f"{reload_colour}Reload: {plain_text(reload_msg)}{RST}"]

    if failure:
        if reload_style == BG_DANGER:
            banner = "RESTORE FAILED AND RELOAD FAILED - SEE REPORT"
        elif failure.startswith(_PUT_BACK):
            banner = fit_banner("RESTORE FAILED: ", failure[len(_PUT_BACK):], ". PREVIOUS IDENTITY PUT BACK.")
        elif "could not be put back" in failure:
            banner = "RESTORE FAILED - PREVIOUS IDENTITY NOT PUT BACK, SEE REPORT"
        elif failure.endswith("Nothing was changed."):
            banner = "RESTORE FAILED: NO ROLLBACK COPY COULD BE SAVED. NOTHING WAS CHANGED."
        else:
            banner = fit_banner("RESTORE FAILED: ", failure, " - SEE REPORT")
        said, names_copy, copy = failure.partition(" Rollback copy: ")
        where = [f"{RED}{rollback_copy_line(copy)}{RST}"] if names_copy else []
        return (BG_DANGER, banner), [f"{RED}{said}{RST}", *where, *tail]

    if reload_style == BG_DANGER:
        result = (BG_DANGER, f"RESTORED BUT RELOAD FAILED: {reload_msg.removeprefix('RELOAD ERROR: ')}")
    elif pending:
        result = (BG_WARN, f"RESTORED - {pending} ITEM(S) STILL PENDING, SEE REPORT")
    else:
        result = (BG_OK, "RESTORED & RELOADED")

    made = " ".join(part for part in (report.get("source_host"), report.get("created")) if part)
    kind = "old format" if report.get("format") == 1 else f"format {report.get('format')}"
    files, settings = report.get("files_restored") or [], report.get("settings_applied") or []
    before = plain_text(report.get("controller_ip_before") or "not set")
    after = plain_text(report.get("controller_ip") or "not set")
    lines = [
        f"Backup: {report.get('archive') or 'archive'} ({kind}{', from ' + made if made else ''})",
        f"Restored files ({len(files)}): {', '.join(files) or 'none'}",
        f"Restored settings ({len(settings)}): {', '.join(settings) or 'none'}",
    ]
    if report.get("files_removed"):
        lines.append(f"Removed files (not part of the saved identity): {', '.join(report['files_removed'])}")
    lines.append(f"Protect console: {after} ({'unchanged' if before == after else 'was ' + before})")
    if finished_unit and (before != after or rules_moved):
        # The wizard's last step sets the rules; on a finished unit only a save that goes through the checks does.
        stale = "still name the previous console" if before != after else "are still those from before the restore"
        lines.append(f"{YLW}Firewall: ufw rules {stale}. {FIREWALL_AFTER_RESTORE}{RST}")
    lines.append("Kept from this unit: database key, GPU assignment, network address.")
    if report.get("ignored_keys"):
        lines.append(f"Ignored in the old backup: {', '.join(report['ignored_keys'])}")
    lines.extend(f"{YLW}Warning: {plain_text(text)}{RST}" for text in report.get("warnings") or [])
    tail.insert(2, rollback_copy_line(str(report.get("rollback_path") or "")))
    return result, [*lines, *tail]


def run_usb_restore(ctl: ConfigTuiController, redraw_busy: Any) -> None:
    """Apply the backup the operator has just confirmed with Y, reload the stack and open the report."""
    inspected = ctl.confirm_usb_restore
    ctl.confirm_usb_restore = None
    if inspected is None:
        return
    try:
        redraw_busy("RESTORING PROTECT IDENTITY - CAMERA DETECTION PAUSES FOR ABOUT A MINUTE...")
    except BaseException:  # the screen is gone: the private copy is no longer in ctl, so it is removed here
        discard_inspected_identity(ctl.paths, inspected)
        raise
    report: dict[str, Any] = {}
    failure = ""
    try:
        report = apply_identity_restore(ctl.paths, inspected)
    except ValueError as exc:
        # Refused before anything was written. Keystone was not stopped (or could not be), so nothing is reloaded.
        refusal = plain_text(exc)
        ctl.open_modal("RESTORE REPORT", [f"{RED}USB RESTORE REFUSED: {refusal}{RST}"], report=True)
        ctl.set_banner(BG_DANGER, fit_banner("USB RESTORE REFUSED: ", refusal), seconds=20.0)
        return
    except Exception as exc:  # RuntimeError: its text says whether the previous identity was put back
        failure = plain_text(exc) or type(exc).__name__
    # Keystone was stopped on the way here, whether the restore went through or not: always bring the stack back.
    recorded_before = load_reconcile_status(ctl.paths).get("updated")
    reload_result = reload_stack(ctl.paths)
    _HTTP_JSON_CACHE.clear()
    status = load_reconcile_status(ctl.paths)
    if status.get("updated") == recorded_before:
        status = {}  # this reload recorded nothing: an older result must not read as a check of the restored unit

    # Only what the operator edited: the reload may just have written a new automatic advertise address.
    kept = {
        name: getattr(ctl.draft, name) for name in RESTORE_KEEPS_DRAFT
        if getattr(ctl.draft, name) != getattr(ctl.saved_copy, name)
    }
    if "KEYSTONE_CONTROLLER_IP" in (report.get("settings_applied") or []):
        ctl.guess_controller = False  # 192.168.1.1 is now what the backup brought, no placeholder
    rules_from = [getattr(ctl.saved_copy, name) for name in FIREWALL_FROM_BACKUP]
    reread = True
    try:
        ctl.reload_from_disk()
    except Exception:  # a unit left half restored may not load: the report below matters more than the draft
        reread = False
    for name, value in kept.items():
        if getattr(ctl.draft, name) != value:
            setattr(ctl.draft, name, value)
            ctl.dirty = True

    finished = reread and ctl.saved_copy.setup_completed
    moved = reread and rules_from != [getattr(ctl.saved_copy, name) for name in FIREWALL_FROM_BACKUP]
    (style, headline), lines = restore_outcome(
        report, failure, status, reload_result, finished_unit=finished, rules_moved=moved
    )
    if not reread:
        # First under the headline: on a short screen the first lines of the report are the ones that show.
        lines.insert(0, f"{RED}Settings on screen are from before the restore (they could not be read again): do not save them.{RST}")
        if style == BG_OK:  # green would say that nothing is left to look at
            style, headline = BG_WARN, "RESTORED - SETTINGS NOT READ AGAIN, SEE REPORT"
    colour = {BG_OK: GRN, BG_WARN: YLW}.get(style, RED)
    ctl.open_modal("RESTORE REPORT", [f"{colour}{headline}{RST}", *lines], report=True)
    ctl.set_banner(style, headline, seconds=20.0)


def cancel_usb_restore(ctl: ConfigTuiController) -> None:
    """The operator said no: remove the private copy of the backup. Nothing else was touched."""
    inspected = ctl.confirm_usb_restore
    ctl.confirm_usb_restore = None
    if inspected is not None:
        discard_inspected_identity(ctl.paths, inspected)
        ctl.set_banner(BG_WARN, "USB RESTORE CANCELLED - NOTHING WAS CHANGED", seconds=5.0)


def run_adoption_reset(ctl: ConfigTuiController, redraw_busy: Any) -> None:
    """Factory-reset the Protect adoption identity the operator has just confirmed with Y."""
    redraw_busy("RESETTING PROTECT ADOPTION - CAMERA DETECTION PAUSES FOR ABOUT A MINUTE...")
    # The library does not stop Keystone, and a Keystone that runs on would write device-state.json again.
    stop = run_privileged([*compose_argv(str(ctl.paths.keystone_dir)), "stop", "keystone"], timeout=60)
    if stop.returncode != 0:
        ctl.set_banner(BG_DANGER, "RESET ABORTED: could not stop Keystone", seconds=8.0)
        return
    failure = ""
    bkp: Path | None = None
    try:
        bkp = factory_reset_adoption_identity(ctl.paths)
    except ValueError as exc:  # a restore is running; the library's text says that nothing was changed
        failure = f"RESET REFUSED: {plain_text(exc)}"
    except Exception as exc:
        failure = f"RESET FAILED: {plain_text(exc) or type(exc).__name__}"
    # Keystone is stopped by now: the reload runs whatever became of the reset, and its result is shown.
    reload_style, reload_msg = reload_stack(ctl.paths)
    _HTTP_JSON_CACHE.clear()
    ctl.refresh_after_reload()
    if failure:
        also = f" - {reload_msg}" if reload_style == BG_DANGER else ""
        if also and len(failure) + len(also) + 2 > max(80, get_live_term_size()[0]):
            # No report follows a reset: its own failure must not give way to a reload error of any length.
            also = " - RELOAD FAILED TOO"
        ctl.set_banner(BG_DANGER, fit_banner("", failure, also), seconds=10.0)
    elif reload_style != BG_OK:
        ctl.set_banner(reload_style, f"RESET DONE - {reload_msg}", seconds=10.0)
    else:
        saved = f"backup saved in {bkp.parent.name}" if bkp is not None else "there was no identity to back up"
        ctl.set_banner(BG_OK, f"Protect adoption reset & reloaded ({saved})", seconds=8.0)


def run_factory_default_reset(ctl: ConfigTuiController, redraw_busy: Any) -> bool:
    """Wipe all deployment data for a brand-new site, restart clean containers, and switch tty1 to Wizard Step 1."""
    kdir = str(ctl.paths.keystone_dir)
    redraw_busy("FACTORY DEFAULT RESET — STOPPING SERVICES & WIPING ALL PREVIOUS SETUP DATA...")
    stop = run_privileged([*compose_argv(kdir), "stop", "keystone", "postgres"], timeout=60)
    if stop.returncode != 0:
        ctl.set_banner(BG_DANGER, "FACTORY RESET ABORTED: could not stop Keystone/Postgres", seconds=8.0)
        return False
    run_privileged(["/usr/bin/docker", "rm", "-f", "keystone", "keystone-postgres"], timeout=30)
    if (ctl.paths.keystone_dir / "docker-compose.aiport.yml").is_file():
        run_privileged([*aiport_compose_argv(kdir), "down"], timeout=60)
    run_privileged(["/usr/bin/systemctl", "stop", "keystone-interview.service"], timeout=30)

    try:
        report = factory_reset_full_deployment(ctl.paths, stop_services=False)
    except ValueError as exc:
        failure = f"FACTORY RESET REFUSED: {plain_text(exc)}"
        reload_stack(ctl.paths)
        _HTTP_JSON_CACHE.clear()
        ctl.refresh_after_reload()
        ctl.set_banner(BG_DANGER, failure, seconds=10.0)
        return False
    except Exception as exc:
        failure = f"FACTORY RESET FAILED: {plain_text(exc) or type(exc).__name__}"
        reload_stack(ctl.paths)
        _HTTP_JSON_CACHE.clear()
        ctl.refresh_after_reload()
        ctl.set_banner(BG_DANGER, failure, seconds=10.0)
        return False

    redraw_busy("FACTORY DEFAULT WIPE DONE — INITIALIZING CLEAN DATABASE & CONTAINERS...")
    run_privileged(["/usr/bin/systemctl", "try-restart", "keystone-interview.service"], timeout=30)
    reload_style, reload_msg = reload_stack(ctl.paths)
    _HTTP_JSON_CACHE.clear()

    ctl.guess_controller = True
    ctl.wizard_step = 0
    ctl.row_idx = 0
    ctl.wizard_preset = "auto"
    ctl.wizard_pin = ""
    ctl.address_in_use = None
    ctl.last_net = None
    ctl.interrupted = False
    ctl.last_probe_msg = "Not tested yet — press Enter on [Test Protect Reachability]"
    ctl.reload_from_disk()

    headline = (
        "FACTORY DEFAULT RESET COMPLETE — READY FOR NEW DEPLOYMENT"
        if reload_style == BG_OK
        else f"FACTORY DEFAULT RESET DONE — {plain_text(reload_msg)}"
    )
    colour = {BG_OK: GRN, BG_WARN: YLW}.get(reload_style, RED)
    report_lines = [
        f"{colour}{headline}{RST}",
        *(plain_text(ln) for ln in format_factory_reset_report(report)),
        f"Stack reload: {plain_text(reload_msg)}",
    ]
    ctl.open_modal("FACTORY DEFAULT RESET REPORT", report_lines, report=True)
    ctl.set_banner(reload_style, headline, seconds=15.0)
    return True


def trigger_field_action(
    ctl: ConfigTuiController,
    field: MenuField,
    redraw_busy: Any,
) -> str | None:
    """Execute a MenuField action; returns 'exit_to_monitor' or 'open_wizard' when mode should switch."""
    k = field.key
    if k == "act_probe_protect":
        redraw_busy(f"PROBING UNIFI PROTECT CONSOLE ({ctl.draft.controller_ip})...")
        res = probe_protect_controller(ctl.draft.controller_ip, timeout=1.5)
        ctl.last_probe_msg = res["summary"]
        ctl.set_banner(BG_OK if res["ok"] else BG_WARN, res["summary"], seconds=8.0)
        return None

    if k == "act_apply_network":
        save_and_reload_stack(ctl, apply_net=True, network_action=True, redraw_busy=redraw_busy)
        return None

    if k == "act_revert_network":
        run_network_revert(ctl, redraw_busy)
        return None

    if k == "act_run_autoconfig":
        if ctl.dirty:
            # The helper works from the saved settings and the draft is reloaded after it: unsaved edits would vanish.
            ctl.set_banner(BG_WARN, "Save (S) or discard your edits before re-running GPU autoconfig", seconds=7.0)
            return None
        redraw_busy("RUNNING GPU TOPOLOGY & CDI AUTOCONFIG...")
        script = Path("/usr/local/bin/keystone-gpu-autoconfig")
        if not script.is_file():
            script = Path(__file__).resolve().parent / "gpu-autoconfig.py"
        res = run_privileged([sys.executable, str(script), "--keystone-dir", str(ctl.paths.keystone_dir)], timeout=30)
        ctl.reload_from_disk()
        report = (res.stdout or res.stderr) if res.returncode == 0 else (res.stderr or res.stdout)
        fallback = "gpu-autoconfig complete" if res.returncode == 0 else f"gpu-autoconfig failed (exit {res.returncode})"
        msg = (report.strip() or fallback).splitlines()[-1][:72]
        ctl.set_banner(BG_OK if res.returncode == 0 else BG_DANGER, msg, seconds=7.0)
        return None

    if k == "act_refresh_models":
        redraw_busy("SCANNING ON-DISK MODEL CACHE...")
        ctl.refresh_model_status()
        rdy = sum(1 for m in ctl.cached_models if m.get("ready"))
        ctl.set_banner(BG_OK, f"Model cache refreshed: {rdy}/{len(ctl.cached_models)} ready", seconds=5.0)
        return None

    if k in {"act_prefetch_onnx", "act_prefetch_whisper", "act_pull_qwen9b", "act_pull_qwen4b"}:
        script = Path("/usr/local/bin/keystone-prefetch-models")
        if not script.is_file():
            script = Path(__file__).resolve().parent / "prefetch-models.py"
        extra = {
            "act_prefetch_onnx": ["--onnx-only"],
            "act_prefetch_whisper": ["--whisper-only", "--include-turbo"],
            "act_pull_qwen9b": ["--ollama-model", "qwen3.5:9b"],
            "act_pull_qwen4b": ["--ollama-model", "qwen3.5:4b"],
        }[k]
        cmd = [sys.executable, str(script), "--keystone-dir", str(ctl.paths.keystone_dir), *extra]
        # No key is read while the helper runs, so the wait line says how long that can be.
        redraw_busy(f"DOWNLOADING / VERIFYING MODELS — CAN TAKE UP TO {MODEL_ACTION_TIMEOUT_S // 60} MIN, PLEASE WAIT ({field.label})...")
        res = run_privileged(cmd, timeout=MODEL_ACTION_TIMEOUT_S)
        ctl.refresh_model_status()
        out_lines = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()
        ctl.open_modal(f"MODEL MANAGER OUTPUT (exit={res.returncode})", out_lines[-120:])
        return None

    if k == "act_scan_usb":
        ctl.cached_usbs = list_removable_usb_partitions()
        ctl.set_banner(BG_OK if ctl.cached_usbs else BG_WARN, f"Detected {len(ctl.cached_usbs)} removable USB partition(s)", seconds=5.0)
        return None

    if k == "act_usb_backup":
        ctl.cached_usbs = list_removable_usb_partitions()
        if not ctl.cached_usbs:
            ctl.set_banner(BG_WARN, "No removable USB partition detected — plug in a USB drive first", seconds=6.0)
            return None
        redraw_busy(f"BACKING UP 11 KB PROTECT IDENTITY TO {ctl.cached_usbs[0]['path']}...")
        try:
            dest = backup_identity_to_usb(ctl.paths, ctl.cached_usbs[0])
            ctl.set_banner(BG_OK, f"BACKUP SAVED TO USB: {dest}", seconds=8.0)
        except Exception as exc:
            ctl.set_banner(BG_DANGER, f"USB BACKUP FAILED: {exc}", seconds=8.0)
            return None
        try:
            left_out = identity_backup_warnings(ctl.paths)
        except Exception:  # the backup is on the stick: failing to list what it leaves out is not a failed backup
            left_out = []
        if left_out:
            ctl.set_banner(BG_WARN, fit_banner(f"BACKUP SAVED WITH {len(left_out)} WARNING(S): ", left_out[0]), seconds=20.0)
            ctl.open_modal("USB BACKUP SAVED WITH WARNINGS", [f"Saved to: {dest}", *left_out], report=True)
        return None

    if k == "act_usb_restore":
        ctl.cached_usbs = list_removable_usb_partitions()
        if not ctl.cached_usbs:
            ctl.set_banner(BG_WARN, "No removable USB partition detected — plug in backup USB drive first", seconds=6.0)
            return None
        redraw_busy(f"CHECKING THE NEWEST BACKUP ON {ctl.cached_usbs[0]['path']}...")
        try:
            # Checks the whole archive and changes nothing: Keystone keeps running until the operator confirms.
            ctl.confirm_usb_restore = inspect_latest_identity_on_usb(ctl.paths, ctl.cached_usbs[0])
        except Exception as exc:
            reason = plain_text(exc).removeprefix("Refusing identity archive: ")
            ctl.set_banner(BG_DANGER, fit_banner("USB RESTORE REFUSED: ", reason), seconds=10.0)
        return None

    if k == "act_reset_adoption":
        ctl.confirm_reset_adoption = True
        return None

    if k == "act_factory_default":
        ctl.confirm_factory_default = True
        return None

    if k == "act_set_pin":
        ctl.edit_field = MenuField("__new_pin__", "New 4-8 Digit Admin PIN", "secret")
        ctl.edit_buf = ""
        return None

    if k == "act_clear_pin":
        meta = load_appliance_meta(ctl.paths)
        clear_admin_pin(meta)
        save_appliance_meta(ctl.paths, meta)
        ctl.draft.pin_enabled = ctl.saved_copy.pin_enabled = False  # saved by now: no unsaved edit
        ctl.set_banner(BG_OK, "tty1 Admin PIN lock disabled.", seconds=5.0)
        return None

    if k == "act_test_audio":
        redraw_busy("PLAYING SHUTDOWN BEEPS & NEURAL VOICE TEST...")
        pbtn = Path("/usr/local/bin/keystone-powerbtn")
        if not pbtn.is_file():
            pbtn = Path(__file__).resolve().parent / "keystone-powerbtn.py"
        res = run_privileged([sys.executable, str(pbtn), "--test-sound"], timeout=20)
        ctl.set_banner(BG_OK if res.returncode == 0 else BG_WARN, "Shutdown voice + piezo audio test finished.", seconds=5.0)
        return None

    if k == "act_logs_keystone":
        res = run_privileged(["/usr/bin/docker", "logs", "--tail", "80", "keystone"], timeout=10)
        lines = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()
        ctl.open_modal("KEYSTONE CONTAINER LOGS (LAST 80 LINES)", lines)
        return None

    if k == "act_logs_nvdriver":
        res = run_privileged(["/usr/bin/journalctl", "-k", "--no-pager", "-n", "120"], timeout=10)
        raw_lines = (res.stdout or res.stderr or "").splitlines()
        nv_lines = [ln for ln in raw_lines if any(t in ln.lower() for t in ("nvidia", "nvdriver", "pci 0000:"))] or raw_lines[-80:]
        note = (res.stderr or "").strip()
        if res.returncode != 0 and res.stdout and note:
            # Since run_privileged keeps the partial output of a timed-out helper, say that the log above is cut off.
            nv_lines = nv_lines[-79:] + [note.splitlines()[-1]]
        ctl.open_modal("KERNEL NVDRIVER (nvidia_rs) LOGS", nv_lines[-80:])
        return None

    if k == "act_open_wizard":
        ctl.wizard_step = 0
        ctl.row_idx = 0
        ctl.wizard_pin = ""
        return "open_wizard"

    if k == "act_finish_wizard":
        # Validate before anything is written, so a rejected finish cannot leave a new PIN on disk.
        errs = validate_settings(ctl.draft, check_network=ctl.network_edited(), env=stored_env(ctl.paths))
        if errs:
            ctl.set_banner(BG_DANGER, f"VALIDATION ERROR: {errs[0]}", seconds=8.0)
            return None
        new_pin = ctl.wizard_pin.strip()
        if new_pin:
            try:
                set_admin_pin(load_appliance_meta(ctl.paths), new_pin)  # only a check: it is saved with the rest
            except ValueError as exc:
                ctl.set_banner(BG_DANGER, str(exc), seconds=7.0)
                return None
        redraw_busy("SAVING CONFIGURATION, APPLYING FIREWALL & STARTING KEYSTONE...")
        saved = save_and_reload_stack(ctl, apply_net=True, new_pin=new_pin, redraw_busy=redraw_busy)
        if saved:
            ctl.wizard_pin = ""  # applied; a later finish must not put this PIN back
        net = ctl.last_net
        warned = net is not None and (net.status == "applied_warn" or (net.status == "applied" and net.warnings))
        if net is not None and (not net.ok or (saved and warned)):
            # Not in force, or in force with a warning. The second kind holds the wizard open once: with the same
            # values the next finish has no network step and goes through.
            ctl.wizard_step = 0
            ctl.row_idx = 0
            return None
        return "exit_to_monitor" if saved else None

    return None


def commit_inline_edit(ctl: ConfigTuiController) -> None:
    f = ctl.edit_field
    if f is None:
        return
    raw = ctl.edit_buf.strip()
    ctl.edit_field = None

    if f.key == "__new_pin__":
        meta = load_appliance_meta(ctl.paths)
        try:
            set_admin_pin(meta, raw)
            save_appliance_meta(ctl.paths, meta)
            ctl.draft.pin_enabled = ctl.saved_copy.pin_enabled = True  # saved by now: no unsaved edit
            ctl.set_banner(BG_OK, "tty1 Admin PIN enabled & saved.", seconds=6.0)
        except ValueError as exc:
            ctl.set_banner(BG_DANGER, str(exc), seconds=7.0)
        return

    if f.key == "wiz_pin":
        if raw and not re.fullmatch(r"\d{4,8}", raw):
            ctl.set_banner(BG_DANGER, "PIN must be 4 to 8 digits (or leave blank to keep the current setting)", seconds=6.0)
            return
        ctl.wizard_pin = raw
        return

    try:
        if f.kind == "int":
            setattr(ctl.draft, f.key, int(raw))
        elif f.kind == "float":
            setattr(ctl.draft, f.key, float(raw))
        else:
            setattr(ctl.draft, f.key, raw)
        ctl.dirty = True
    except ValueError:
        ctl.set_banner(BG_DANGER, f"Invalid numeric input for {f.label}: {raw!r}", seconds=6.0)


def toggle_or_begin_edit(ctl: ConfigTuiController, f: MenuField, *, reverse: bool = False) -> bool:
    """Returns True if f is an action that should be executed by caller."""
    if f.kind == "action":
        return not reverse  # Backspace steps a choice backwards; it never runs an action
    if f.kind == "info":
        ctl.set_banner(BG_WARN, netlib.MSG_NOT_CHANGED.format(reason=plain_text(ctl.network_probe().reason)), seconds=10.0)
        return False
    if f.kind == "bool":
        cur = bool(getattr(ctl.draft, f.key))
        setattr(ctl.draft, f.key, not cur)
        ctl.dirty = True
        return False
    if f.kind == "choice" and f.choices:
        cur_s = ctl.wizard_preset if f.key == "wiz_preset" else str(getattr(ctl.draft, f.key))
        try:
            idx = f.choices.index(cur_s)
        except ValueError:
            idx = 0
        nxt = f.choices[(idx - 1 if reverse else idx + 1) % len(f.choices)]
        if f.key == "wiz_preset":
            ctl.apply_wizard_preset(nxt)
        elif isinstance(getattr(ctl.draft, f.key), int):
            setattr(ctl.draft, f.key, int(nxt))
            ctl.dirty = True
        else:
            setattr(ctl.draft, f.key, nxt)
            ctl.dirty = True
            if f.key == "network_iface" and nxt == ctl.saved_copy.network_iface:
                for name in NETWORK_FIELDS:  # with one interface too: the way back from an edit that was refused
                    setattr(ctl.draft, name, getattr(ctl.saved_copy, name))
                ctl.dirty = bool(ctl.wizard_pin) or ctl.draft != ctl.saved_copy
            elif f.key == "network_iface":
                for name in NETWORK_FIELDS:  # as that card is set now: what was typed for another one stays behind
                    if name != "network_iface":
                        setattr(ctl.draft, name, getattr(ctl.saved_copy, name))
                prefill_network(ctl.draft, ctl.network_probe(), other_card=True)
        return False

    # Text / float / int / secret -> open inline editor
    ctl.edit_field = f
    if f.key == "wiz_pin":
        ctl.edit_buf = ctl.wizard_pin
    elif f.kind == "secret":
        ctl.edit_buf = ""
    else:
        ctl.edit_buf = str(getattr(ctl.draft, f.key, ""))
    return False


def pin_lock_path(paths: AppliancePaths) -> Path:
    return paths.appliance_state_path.with_name("tty1-pin-lock")


def pin_wait(failures: int) -> float:
    """Seconds without a PIN prompt after this many wrong PINs in a row: three are free, then the wait doubles, up
    to five minutes (a keyboard that types every 4-digit PIN in a few minutes then needs weeks)."""
    return min(300.0, 2.0 ** min(failures - 2, 9)) if failures >= 3 else 0.0


def load_pin_lock(paths: AppliancePaths) -> tuple[int, float]:
    """Wrong PINs in a row and the time before which none is asked for, as the console before this one left them:
    a restart of the console (Alt+SysRq+K, where the distribution allows it) must not hand out fresh tries."""
    try:
        count, until = pin_lock_path(paths).read_text(encoding="ascii").split()
        failures = max(0, int(count))
        # time.monotonic() starts again at a boot: never wait longer than the lock this count stands for
        return failures, min(float(until), time.monotonic() + pin_wait(failures))
    except (OSError, ValueError):
        return 0, 0.0


def store_pin_lock(paths: AppliancePaths, failures: int, until: float) -> None:
    try:
        pin_lock_path(paths).write_text(f"{failures} {until}\n", encoding="ascii")
    except OSError:
        pass  # a disk that cannot be written must not stop the console: the count then lasts as long as this process


def open_configure(ctl: ConfigTuiController) -> str:
    """Mode that Configure leads to: the setup wizard until first-boot setup is finished, then the 8 tabs."""
    ctl.reload_from_disk()
    ctl.address_in_use = None  # asked again: the answer was for the form that is closed now
    ctl.show_interrupted_change()
    if ctl.draft.setup_completed:
        return "config"
    ctl.wizard_step = 0
    ctl.row_idx = 0
    ctl.wizard_pin = ""
    return "wizard"


# ---------------------------------------------------------------------------
# Main Event Loop
# ---------------------------------------------------------------------------

def _keep_tty_running(fd: int) -> None:
    """Undo a Scroll Lock press: it stops console output in the kernel, which would freeze the kiosk."""

    def _loop() -> None:
        while True:
            time.sleep(1.0)
            try:
                # 0.25 s, not 0: a write in flight also reads as not writable, and it is over well within that
                if not select.select([], [fd], [], 0.25)[1]:  # still not writable: output is stopped
                    termios.tcflow(fd, termios.TCOOFF)  # TCOON only clears a TCOOFF stop,
                    termios.tcflow(fd, termios.TCOON)  # so issue both
            except (OSError, ValueError, termios.error):
                pass

    threading.Thread(target=_loop, daemon=True).start()


def main() -> int:
    parser = argparse.ArgumentParser(description="Keystone AI Appliance tty1 Live Monitor & Full Configurator")
    parser.add_argument("--keystone-dir", default="", help="Override /opt/keystone path")
    parser.add_argument("--state-json", default="", help="Override /etc/keystone-appliance/appliance.json")
    parser.add_argument("--interval", type=float, default=1.5, help="Monitor refresh interval in seconds")
    parser.add_argument("--kiosk", action="store_true", help="Locked tty1 appliance mode (no shell escape / no quit)")
    parser.add_argument("--once", action="store_true", help="Render one Live Monitor frame and exit")
    parser.add_argument("--once-wizard", type=int, default=-1, help="Render Wizard step (0..3) once and exit")
    parser.add_argument("--once-config-tab", type=int, default=-1, help="Render Config tab (0..7) once and exit")
    parser.add_argument("--width", type=int, default=0, help="Override terminal columns")
    parser.add_argument("--height", type=int, default=0, help="Override terminal rows")
    args = parser.parse_args()

    paths = AppliancePaths()
    if args.keystone_dir:
        paths.keystone_dir = Path(args.keystone_dir).resolve()
    if args.state_json:
        paths.appliance_state_path = Path(args.state_json).resolve()
    global _ACTIVE_KEYSTONE_DIR
    _ACTIVE_KEYSTONE_DIR = paths.keystone_dir

    sampler = CpuSampler()
    live_c, live_r = get_live_term_size()
    cols = max(80, args.width or live_c)
    rows = max(24, args.height or live_r)

    if args.once_wizard >= 0:
        ctl = ConfigTuiController(paths)
        ctl.reload_from_disk()
        ctl.wizard_step = max(0, min(3, args.once_wizard))
        for line in render_wizard_frame(cols, rows, ctl):
            print(_screen_safe(line))  # as draw_lines() does: this goes to a terminal too
        return 0

    if args.once_config_tab >= 0:
        ctl = ConfigTuiController(paths)
        ctl.reload_from_disk()
        ctl.tab_idx = max(0, min(len(CONFIG_TABS) - 1, args.once_config_tab))
        for line in render_config_frame(cols, rows, ctl):
            print(_screen_safe(line))
        return 0

    if args.once:
        time.sleep(0.2)
        snap = gather_snapshot(sampler)
        env = read_env_map(paths.env_path)
        meta = load_appliance_meta(paths)
        ks_uuid = env.get("KEYSTONE_VISIBLE_DEVICES", "")
        for line in render_monitor_frame(
            cols, rows, sampler.short_name, sampler.threads, snap, 0, 0, None, None, None, ks_uuid, meta.pin_enabled,
            setup_pending=not meta.setup_completed,
            attention=monitor_attention(load_reconcile_status(paths), time.time()),
        ):
            print(_screen_safe(line))
        return 0

    stop = False

    def _handle_term(_sig: int, _frm: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGHUP, _handle_term)  # a hang-up of the console ends the loop the same way
    if args.kiosk:
        for sig in (signal.SIGINT, signal.SIGQUIT, signal.SIGTSTP):
            signal.signal(sig, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGINT, _handle_term)

    ctl = ConfigTuiController(paths)
    ctl.reload_from_disk()
    meta = load_appliance_meta(paths)
    # A unit that already has a PIN (install --pin) starts on the monitor even while setup is unfinished:
    # the wizard is then reached through Configure, which asks for that PIN.
    mode = "wizard" if (not meta.setup_completed and not meta.pin_enabled) else "monitor"
    if mode == "wizard":
        ctl.show_interrupted_change()

    stdin_fd = sys.stdin.fileno() if sys.stdin.isatty() else -1
    pending_keys: list[str] = []
    selected_idx = 0
    confirm_idx: int | None = None
    confirm_deadline = 0.0
    pin_target_action: int | None = None
    pin_buf: str | None = None
    # No PIN is asked for before pin_locked_until (after three wrong ones in a row).
    pin_failures, pin_locked_until = load_pin_lock(paths)
    status_msg: tuple[str, str] | None = None
    status_deadline = 0.0
    attention: tuple[str, str] | None = None  # the monitor's standing line about the database checks

    prev_size = (0, 0)
    tick = 0
    next_sample = 0.0
    next_route_check = time.monotonic() + ROUTE_CHECK_S
    # Right after a boot the interface may still be coming up, so the monitor waits before it judges it.
    interrupted_check: float | None = time.monotonic() + 60.0
    snap = gather_snapshot(sampler)

    def busy_on_tabs(msg: str) -> None:
        ctl.set_banner(BG_WARN, msg, seconds=30.0)
        draw_lines(render_config_frame(cols, rows, ctl))

    def result_deadline() -> float:
        """How long the monitor shows the result of a save: one with a network step as long as the form would."""
        return ctl.banner_deadline if ctl.last_net is not None else time.monotonic() + 8.0

    # Started before the first write: that write already blocks when output is stopped.
    if args.kiosk and sys.stdout.isatty():
        _keep_tty_running(sys.stdout.fileno())
    sys.stdout.write("\033[?25l\033[2J\033[H")
    sys.stdout.flush()
    try:
        with RawTtyGuard(stdin_fd, kiosk=args.kiosk):
            while not stop:
                now = time.monotonic()
                if confirm_idx is not None and now >= confirm_deadline:
                    confirm_idx = None
                if status_msg is not None and now >= status_deadline:
                    status_msg = None

                live_c, live_r = get_live_term_size()
                cols = max(80, args.width or live_c)
                rows = max(24, args.height or live_r)
                if (cols, rows) != prev_size:
                    sys.stdout.write("\033[2J\033[H")
                    prev_size = (cols, rows)

                # Keys already read come first: a slow telemetry sample must not sit between two of them.
                if mode == "monitor" and now >= next_sample and not pending_keys:
                    snap = gather_snapshot(sampler)
                    attention = monitor_attention(load_reconcile_status(paths), time.time())
                    next_sample = now + max(0.5, args.interval)
                    tick += 1

                asking = confirm_idx is not None or pin_buf is not None or status_msg is not None
                if mode == "monitor" and interrupted_check is not None and now >= interrupted_check and not asking:
                    interrupted_check = None
                    ctl.show_interrupted_change()
                    if ctl.interrupted:
                        status_msg = ctl.banner
                        status_deadline = now + 30.0
                asking = (
                    ctl.edit_field is not None
                    or ctl.modal_title != ""
                    or ctl.confirm_usb_restore is not None
                    or ctl.confirm_factory_default
                )
                if mode == "wizard" and now >= next_route_check and not (ctl.dirty or asking or pending_keys):
                    ctl.follow_default_route()
                    next_route_check = time.monotonic() + ROUTE_CHECK_S

                env_now = read_env_map(paths.env_path)
                meta_now = load_appliance_meta(paths)
                ks_uuid = env_now.get("KEYSTONE_VISIBLE_DEVICES", "")

                if mode == "monitor":
                    draw_lines(
                        render_monitor_frame(
                            cols, rows, sampler.short_name, sampler.threads, snap, tick,
                            selected_idx, confirm_idx, pin_buf, status_msg, ks_uuid, meta_now.pin_enabled,
                            setup_pending=not meta_now.setup_completed, attention=attention,
                        )
                    )
                elif mode == "wizard":
                    draw_lines(render_wizard_frame(cols, rows, ctl))
                else:
                    draw_lines(render_config_frame(cols, rows, ctl))

                if not pending_keys:
                    wait_s = 0.25 if mode != "monitor" else max(0.05, min(0.35, next_sample - time.monotonic()))
                    if stdin_fd >= 0:
                        rlist, _, _ = select.select([stdin_fd], [], [], wait_s)
                    else:
                        time.sleep(wait_s)
                        rlist = []
                    if not rlist:
                        continue
                    pending_keys.extend(split_keys(read_key_nonblocking(stdin_fd)))
                    if not pending_keys:
                        continue
                # One key per pass, so each is handled against the state the keys before it left behind.
                key = pending_keys.pop(0)

                # ---------------- MONITOR MODE ----------------
                if mode == "monitor":
                    if pin_buf is not None:
                        if key in ("\x1b",):
                            pin_buf = None
                            pin_target_action = None
                        elif key in ("\r", "\n") and not pin_buf:
                            pass  # nothing typed: the Enter that opened the prompt, held or pressed twice, is no guess
                        elif key in ("\r", "\n"):
                            if verify_admin_pin(meta_now, pin_buf):
                                if pin_failures:
                                    pin_failures = 0
                                    store_pin_lock(paths, 0, 0.0)
                                tgt = pin_target_action or 0
                                pin_buf = None
                                pin_target_action = None
                                if MONITOR_ACTIONS[tgt][0] == "configure":
                                    mode = open_configure(ctl)
                                    discard_typeahead(stdin_fd, pending_keys)
                                else:
                                    confirm_idx = tgt
                                    confirm_deadline = time.monotonic() + 10.0
                                    pending_keys.clear()  # the rest of this burst cannot answer a prompt not yet drawn
                                    # Nor may a slow telemetry sample sit between this key and the first draw of the prompt.
                                    next_sample = max(next_sample, time.monotonic() + 0.35)
                            else:
                                pin_buf = None
                                pin_target_action = None
                                pin_failures += 1
                                wait = pin_wait(pin_failures)
                                pin_locked_until = time.monotonic() + wait
                                store_pin_lock(paths, pin_failures, pin_locked_until)
                                status_msg = (BG_DANGER, "INCORRECT ADMIN PIN" + (f" - LOCKED FOR {wait:.0f} s" if wait else ""))
                                status_deadline = time.monotonic() + max(4.0, wait)
                                discard_typeahead(stdin_fd, pending_keys)  # the rest of a typed-ahead burst of guesses
                        elif key in ("\x7f", "\x08"):
                            pin_buf = pin_buf[:-1]
                        elif key.isdigit() and len(pin_buf) < 8:
                            pin_buf += key
                        continue

                    if confirm_idx is not None:
                        # Only Y confirms: Enter opens this prompt and ends PIN entry, so a held Enter must not answer it.
                        if key in ("y", "Y"):
                            act_key, _, act_desc = MONITOR_ACTIONS[confirm_idx]
                            confirm_idx = None
                            draw_lines(
                                render_monitor_frame(
                                    cols, rows, sampler.short_name, sampler.threads, snap, tick,
                                    selected_idx, None, None,
                                    (BG_WARN, f"EXECUTING: {act_desc} — PLEASE WAIT..."),
                                    ks_uuid, meta_now.pin_enabled,
                                    setup_pending=not meta_now.setup_completed, attention=attention,
                                )
                            )
                            status_msg = execute_appliance_action(paths, act_key)
                            discard_typeahead(stdin_fd, pending_keys)
                            _HTTP_JSON_CACHE.clear()
                            status_deadline = time.monotonic() + 6.0
                            next_sample = 0.0
                        elif key in ("n", "N", "\x1b"):
                            confirm_idx = None
                        continue

                    if not args.kiosk and key in ("q", "Q", "\x03"):
                        break

                    trigger_idx: int | None = None
                    if key in ("\x1b[D", "\x1bOD", "\x1b[Z", "h", "H"):
                        selected_idx = (selected_idx - 1) % len(MONITOR_ACTIONS)
                        status_msg = None  # it covers the row that shows the selection
                    elif key in ("\x1b[C", "\x1bOC", "\t", "l", "L"):
                        selected_idx = (selected_idx + 1) % len(MONITOR_ACTIONS)
                        status_msg = None
                    elif key in ("1", "r", "R"):
                        selected_idx = 0
                        trigger_idx = 0
                    elif key in ("2", "b", "B"):
                        selected_idx = 1
                        trigger_idx = 1
                    elif key in ("3", "s", "S"):
                        selected_idx = 2
                        trigger_idx = 2
                    elif key in ("4", "c", "C"):
                        selected_idx = 3
                        trigger_idx = 3
                    elif key in ("\r", "\n", " "):
                        trigger_idx = selected_idx

                    if trigger_idx is not None:
                        status_msg = None  # the prompt opened below must be visible, not a status line still on screen
                        act_k = MONITOR_ACTIONS[trigger_idx][0]
                        if meta_now.pin_enabled and act_k in {"configure", "reboot", "shutdown"}:
                            left = pin_locked_until - time.monotonic()
                            if left > 0:
                                status_msg = (BG_DANGER, f"TOO MANY WRONG PINS - TRY AGAIN IN {left:.0f} s")
                                status_deadline = time.monotonic() + 4.0
                            else:
                                pin_target_action = trigger_idx
                                pin_buf = ""
                        elif act_k == "configure":
                            mode = open_configure(ctl)
                            discard_typeahead(stdin_fd, pending_keys)
                        else:
                            confirm_idx = trigger_idx
                            confirm_deadline = time.monotonic() + 10.0
                            pending_keys.clear()  # the rest of this burst cannot answer a prompt not yet drawn
                            # Nor may a slow telemetry sample sit between this key and the first draw of the prompt.
                            next_sample = max(next_sample, time.monotonic() + 0.35)
                    continue

                # ---------------- USB RESTORE CONFIRMATION (Config / Wizard) ----------------
                if ctl.confirm_usb_restore is not None:
                    # Only Y confirms, as on the monitor: Enter opened this prompt, so a held Enter must not answer it.
                    if key in ("y", "Y"):
                        frame_of = render_wizard_frame if mode == "wizard" else render_config_frame
                        run_usb_restore(
                            ctl, lambda msg: (ctl.set_banner(BG_WARN, msg, 30.0), draw_lines(frame_of(cols, rows, ctl)))
                        )
                        discard_typeahead(stdin_fd, pending_keys)
                    elif key in ("n", "N", "\x1b"):
                        cancel_usb_restore(ctl)
                    continue

                # ---------------- MODAL VIEWER (Config / Wizard) ----------------
                if ctl.modal_title:
                    if key in ("\x1b", "\r", "\n", "q", "Q"):
                        ctl.modal_title = ""
                        ctl.modal_lines = []
                    elif key in ("\x1b[A", "k"):
                        ctl.modal_scroll = max(0, ctl.modal_scroll - 1)
                    elif key in ("\x1b[B", "j"):
                        ctl.modal_scroll += 1
                    elif key == "\x1b[5~":
                        ctl.modal_scroll = max(0, ctl.modal_scroll - 12)
                    elif key == "\x1b[6~":
                        ctl.modal_scroll += 12
                    continue

                # ---------------- INLINE FIELD EDITOR ----------------
                if ctl.edit_field is not None:
                    if key == "\x1b":
                        ctl.edit_field = None
                    elif key in ("\r", "\n"):
                        commit_inline_edit(ctl)
                    elif key == "\x15":  # Ctrl+U
                        ctl.edit_buf = ""
                    elif key in ("\x7f", "\x08"):
                        ctl.edit_buf = ctl.edit_buf[:-1]
                    elif len(key) == 1 and key.isprintable() and len(ctl.edit_buf) < EDIT_MAX_CHARS:
                        ctl.edit_buf += key
                    continue

                # ---------------- CONFIRMATIONS IN CONFIG ----------------
                if ctl.confirm_factory_default:
                    if key in ("y", "Y"):
                        ctl.confirm_factory_default = False
                        did_reset = run_factory_default_reset(
                            ctl,
                            lambda msg: (ctl.set_banner(BG_WARN, msg, 30.0), draw_lines(render_config_frame(cols, rows, ctl))),
                        )
                        discard_typeahead(stdin_fd, pending_keys)
                        if did_reset:
                            pin_failures = 0
                            pin_locked_until = 0.0
                            mode = "wizard"
                    elif key in ("n", "N", "\x1b"):
                        ctl.confirm_factory_default = False
                        ctl.set_banner(BG_WARN, "FACTORY DEFAULT RESET CANCELLED — NOTHING WAS CHANGED", seconds=5.0)
                    continue

                if ctl.confirm_reset_adoption:
                    if key in ("y", "Y"):
                        ctl.confirm_reset_adoption = False
                        run_adoption_reset(
                            ctl,
                            lambda msg: (ctl.set_banner(BG_WARN, msg, 30.0), draw_lines(render_config_frame(cols, rows, ctl))),
                        )
                        discard_typeahead(stdin_fd, pending_keys)
                    elif key in ("n", "N", "\x1b"):
                        ctl.confirm_reset_adoption = False
                    continue

                if ctl.confirm_discard:
                    if key in ("y", "Y"):
                        ctl.confirm_discard = False
                        ctl.dirty = False
                        ctl.wizard_pin = ""  # dropped with the rest: on the tabs it would count as an unsaved edit
                        mode = "monitor"
                        next_sample = 0.0
                    elif key in ("s", "S") and mode != "wizard":  # the wizard saves with F10 (PIN and firewall too)
                        ctl.confirm_discard = False
                        busy_on_tabs("SAVING & RELOADING KEYSTONE CONTAINERS...")  # not the question, while this runs
                        saved = save_and_reload_stack(ctl, apply_net=False, redraw_busy=busy_on_tabs)
                        discard_typeahead(stdin_fd, pending_keys)
                        if saved:
                            mode = "monitor"
                            next_sample = 0.0
                            # The monitor draws status_msg and never the banner, which holds the reload result.
                            status_msg = ctl.banner
                            status_deadline = result_deadline()
                    elif key in ("n", "N", "\x1b"):
                        ctl.confirm_discard = False
                    continue

                # ---------------- WIZARD MODE ----------------
                if mode == "wizard":
                    fields = ctl.fields_for_wizard(ctl.wizard_step)
                    if key in ("\x1b[A", "k"):
                        ctl.row_idx = (ctl.row_idx - 1) % max(1, len(fields))
                    elif key in ("\x1b[B", "j"):
                        ctl.row_idx = (ctl.row_idx + 1) % max(1, len(fields))
                    elif key in ("\x1b[D", "\x1b[5~"):
                        ctl.wizard_step = max(0, ctl.wizard_step - 1)
                        ctl.row_idx = 0
                    elif key in ("\x1b[C", "\x1b[6~", "\t"):
                        ctl.wizard_step = min(3, ctl.wizard_step + 1)
                        ctl.row_idx = 0
                    elif key in ("\x1b[21~",):  # F10
                        res_sig = trigger_field_action(
                            ctl,
                            MenuField("act_finish_wizard", "Finish", "action"),
                            lambda msg: (ctl.set_banner(BG_WARN, msg, 30.0), draw_lines(render_wizard_frame(cols, rows, ctl))),
                        )
                        discard_typeahead(stdin_fd, pending_keys)
                        if res_sig == "exit_to_monitor":
                            mode = "monitor"
                            next_sample = 0.0
                            status_msg = ctl.banner
                            status_deadline = result_deadline()
                    elif key in ("\x1b",) and (meta_now.setup_completed or meta_now.pin_enabled):
                        # With a PIN the monitor is a locked state to go back to: Configure asks for the PIN again.
                        # Configure reads the settings again: ask before what was entered here is dropped. A new PIN
                        # typed in step 4 is such an entry too, and it is no field of the draft.
                        if ctl.dirty or ctl.wizard_pin:
                            ctl.confirm_discard = True
                            pending_keys.clear()
                        else:
                            mode = "monitor"
                            next_sample = 0.0
                    elif key in ("\r", "\n", " ", "\x7f", "\x08") and fields:
                        f = fields[ctl.row_idx]
                        is_rev = key in ("\x7f", "\x08")
                        if toggle_or_begin_edit(ctl, f, reverse=is_rev):
                            res_sig = trigger_field_action(
                                ctl,
                                f,
                                lambda msg: (ctl.set_banner(BG_WARN, msg, 30.0), draw_lines(render_wizard_frame(cols, rows, ctl))),
                            )
                            discard_typeahead(stdin_fd, pending_keys)
                            if res_sig == "exit_to_monitor":
                                mode = "monitor"
                                next_sample = 0.0
                                status_msg = ctl.banner
                                status_deadline = result_deadline()
                    continue

                # ---------------- 8-TAB CONFIG MODE ----------------
                fields = ctl.fields_for_tab(ctl.tab_idx)
                if key == "\x1b":
                    if ctl.dirty:
                        ctl.confirm_discard = True
                        pending_keys.clear()  # as on the monitor: the rest of this burst cannot answer a prompt not yet drawn
                    else:
                        mode = "monitor"
                        next_sample = 0.0
                elif key in ("\x1b[D", "["):
                    ctl.tab_idx = (ctl.tab_idx - 1) % len(CONFIG_TABS)
                    ctl.row_idx = 0
                elif key in ("\x1b[C", "]", "\t"):
                    ctl.tab_idx = (ctl.tab_idx + 1) % len(CONFIG_TABS)
                    ctl.row_idx = 0
                elif key in ("1", "2", "3", "4", "5", "6", "7", "8"):
                    ctl.tab_idx = int(key) - 1
                    ctl.row_idx = 0
                elif key in ("\x1b[A", "k"):
                    ctl.row_idx = (ctl.row_idx - 1) % max(1, len(fields))
                elif key in ("\x1b[B", "j"):
                    ctl.row_idx = (ctl.row_idx + 1) % max(1, len(fields))
                elif key in ("s", "S", "\x1b[21~"):  # S or F10 -> Save & Apply
                    busy_on_tabs("SAVING & RELOADING KEYSTONE CONTAINERS...")
                    save_and_reload_stack(ctl, apply_net=False, redraw_busy=busy_on_tabs)
                    discard_typeahead(stdin_fd, pending_keys)
                elif key in ("\r", "\n", " ", "\x7f", "\x08") and fields:
                    f = fields[ctl.row_idx]
                    is_rev = key in ("\x7f", "\x08")
                    if toggle_or_begin_edit(ctl, f, reverse=is_rev):
                        res_sig = trigger_field_action(
                            ctl,
                            f,
                            lambda msg: (ctl.set_banner(BG_WARN, msg, 30.0), draw_lines(render_config_frame(cols, rows, ctl))),
                        )
                        discard_typeahead(stdin_fd, pending_keys)
                        if res_sig == "open_wizard":
                            mode = "wizard"
                        elif res_sig == "exit_to_monitor":
                            mode = "monitor"
                            next_sample = 0.0
    finally:
        cancel_usb_restore(ctl)  # stopped with the question still open: do not leave the copy of the backup behind
        sys.stdout.write(f"{RST}\033[?25h\n")
        sys.stdout.flush()
    return 0


STOPPED_PAUSE_S = 15.0


def run_guarded() -> int:
    """main() as the unit runs it: an error that ends the console is named on the screen before systemd restarts it."""
    try:
        return main()
    except Exception as exc:
        if "--kiosk" in sys.argv[1:]:
            # systemd gives up on a unit that fails five times in ten seconds, and tty1 would stay blank for good.
            # Say why on the screen and wait, so that the restart loop stays slower than that limit.
            signal.signal(signal.SIGTERM, signal.SIG_DFL)  # main() left its own handler behind: a stop ends the wait
            try:
                print(
                    f"\n KEYSTONE CONSOLE STOPPED: {(plain_text(exc) or type(exc).__name__)[:200]}\n"
                    f" It starts again in {STOPPED_PAUSE_S:.0f} seconds. Details over SSH or on Alt+F2:\n"
                    " journalctl -u keystone-tty1",
                    flush=True,
                )
            except (OSError, ValueError):
                pass  # no screen to say it on: the pause is what keeps the unit below the limit
            time.sleep(STOPPED_PAUSE_S)
        raise


if __name__ == "__main__":
    raise SystemExit(run_guarded())
