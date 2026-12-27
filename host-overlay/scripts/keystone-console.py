#!/usr/bin/env python3
"""Responsive text-mode NOC console & 3-action appliance dashboard for Keystone AI + GPUs.

Designed for /dev/tty8 (no-login physical monitor console) and CLI snapshots:
- Dynamically adapts on every frame to 4:3 (80x25, 80x30, 128x48, 160x60) and
  16:9 (120x34 HiDPI, 160x45 720p, 240x67 1080p, 320x90 1440p) monitors via TIOCGWINSZ.
- Exposes ONLY 3 interactive functions (with confirmation & no shell escape):
    1) Reload All Models
    2) Reboot Computer
    3) Shutdown
"""

from __future__ import annotations

import argparse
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
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

KEYSTONE_DIR = "/opt/keystone"
KEYSTONE_STATUS_URL = "http://127.0.0.1:8088/api/status"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"
POSTGRES_ADDR = ("127.0.0.1", 5432)
WHISPER_ADDR = ("127.0.0.1", 8000)
WHISPER_PS_URL = "http://127.0.0.1:8000/api/ps"
KEYSTONE_PINNED_UUID = ""

_HTTP_JSON_CACHE: dict[str, tuple[dict[str, Any] | None, float]] = {}


def read_pinned_keystone_uuid() -> str:
    env_file = Path(KEYSTONE_DIR) / ".env"
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("KEYSTONE_VISIBLE_DEVICES="):
                val = s.partition("=")[2].strip()
                if val:
                    return val
    except OSError:
        pass
    return KEYSTONE_PINNED_UUID


def _read_simple_env(kdir: str) -> dict[str, str]:
    out: dict[str, str] = {}
    env_path = f"{kdir}/.env"
    if not os.path.isfile(env_path):
        return out
    try:
        with open(env_path, encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, _, v = s.partition("=")
                val = v.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                out[k.strip()] = val
    except OSError:
        pass
    return out


def is_external_aiport2_enabled(kdir: str) -> bool:
    env = _read_simple_env(kdir)
    on = env.get("KEYSTONE_AIPORT2_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}
    inproc = env.get("KEYSTONE_AIPORT2_INPROC", "true").strip().lower() not in {"0", "false", "no", "off"}
    return on and not inproc


def read_extra_aiport_urls(kdir: str) -> list[str]:
    env = _read_simple_env(kdir)
    urls: list[str] = []
    for raw in env.get("KEYSTONE_EXTRA_AIPORT_URLS", "").split(","):
        tok = raw.strip()
        if not tok:
            continue
        url = tok if "://" in tok else f"http://{tok}:8088/api/status"
        if url not in urls:
            urls.append(url)
    if is_external_aiport2_enabled(kdir):
        lip = env.get("KEYSTONE_AIPORT_LOCAL_IP", "").strip()
        if lip:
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

# 16-color ANSI escapes (100% compatible with Linux virtual console TERM=linux)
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
BG_WARN = "\033[1;30;43m"
BG_DANGER = "\033[1;37;41m"
BG_OK = "\033[1;30;42m"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

ACTIONS = (
    ("reload", "1 / R : RELOAD ALL MODELS", "RELOAD ALL AI MODELS (Keystone + Whisper + Ollama + CDI)"),
    ("reboot", "2 / B : REBOOT COMPUTER", "REBOOT THIS COMPUTER NOW"),
    ("shutdown", "3 / S : SHUTDOWN", "SHUTDOWN & POWER OFF THIS COMPUTER NOW"),
)


def visible_len(text: str) -> int:
    return len(ANSI_RE.sub("", text))


def pad_ansi(text: str, width: int) -> str:
    """Pad or truncate an ANSI-colored string to exact visible character width."""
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
    """Query live kernel TIOCGWINSZ directly so 4:3 <-> 16:9 monitor swaps reflow live."""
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


def fetch_json(url: str, timeout: float = 0.7) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "keystone-console/1.2"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def fetch_json_cached(url: str, *, ttl_s: float, timeout: float = 0.7) -> dict[str, Any] | None:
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
        rows.append(
            {
                "name": "Whisper Full (large-v3 1.5B)",
                "short": "Whisper Lg3",
                "eng": f"{GRN}GPU CUDA{RST}",
                "st": w_st,
                "runs": w_runs,
                "errs": w_errs,
                "last": f"{w_ms}ms" if w_ms > 0 else "ready",
            }
        )
    else:
        add_ks("Whisper STT Enc (fp32)", "Whisper Enc", "stt:whisper-base:encoder")
        add_ks("Whisper STT Dec (fp32)", "Whisper Dec", "stt:whisper-base:decoder")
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


def gather_snapshot(sampler: CpuSampler) -> TelemetrySnapshot:
    cpu_pct, max_core_pct = sampler.sample()
    temps = read_hwmon_temps()
    mem_used, mem_total, uptime_s, load = read_mem_uptime_load()
    gpus, gpu_procs = query_gpus()
    ks = fetch_json(KEYSTONE_STATUS_URL)
    extra_urls = read_extra_aiport_urls(KEYSTONE_DIR)
    if extra_urls:
        ks = merge_extra_aiports(ks, [fetch_json(u, timeout=0.35) for u in extra_urls])
    ollama_tags = fetch_json_cached(OLLAMA_TAGS_URL, ttl_s=30.0)
    ollama_ps = fetch_json_cached(OLLAMA_PS_URL, ttl_s=6.0)
    pg_up = tcp_alive(POSTGRES_ADDR)
    whisper_up = tcp_alive(WHISPER_ADDR)
    whisper_ps = (
        fetch_json_cached(WHISPER_PS_URL, ttl_s=6.0, timeout=0.4)
        if whisper_up
        else None
    )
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
    )


def build_cpu_gpu_totals_section(
    w: int,
    compact_v: bool,
    cpu_name: str,
    cpu_threads: int,
    snap: TelemetrySnapshot,
) -> list[str]:
    lines: list[str] = []
    bw = max(8, min(26, (w - 54) // 2))
    cpu_temp = f"{snap.temps['coretemp']:.0f}C" if "coretemp" in snap.temps else "--"
    nvme_temp = f"{snap.temps['nvme']:.0f}C" if "nvme" in snap.temps else "--"
    mem_pct = (100.0 * snap.mem_used / snap.mem_total) if snap.mem_total > 0 else 0.0
    load = snap.load

    lines.append(sec_header("CPU & SYSTEM", w))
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
    ks_uuid = read_pinned_keystone_uuid()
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
        slot_warn = f" {BG_WARN} WARN: x{w_cur_i} SLOT->USE PCI_E3! {RST}" if (w_max_i >= 8 and 0 < w_cur_i <= 2) else ""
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
            else "idle"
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
        lines.append(pad_ansi(f" {YLW}Waiting for Keystone API (127.0.0.1:8088)...{RST}", w))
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
    if not retro_on:
        retro_badge = f"{DIM}OFF{RST}"
    elif retro_q > 0:
        retro_badge = f"{CYN}RUN {retro_q}q/{retro_done}{RST}"
    else:
        retro_badge = f"{GRN}ON ({retro_done}){RST}"

    if compact_v:
        lines.append(
            pad_ansi(
                f" Runs: {GRN}{gpu_runs:,} GPU{RST} + {CYN}{all_runs - gpu_runs:,} CPU{RST} | Cams: {BOLD}{len(paired)}{RST} [{vdec_badge}] ({tot_an:,}f, drop {dr_str}) | Evts: {GRN}{aip.get('totalSmartEvents', 0):,}{RST}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" ObjDet: {yolox_runs:,} | Pkg: {pkg.get('scansRun', 0):,}/{pkg.get('totalPackages', 0)} | LPR: {lpr.get('framesScanned', 0):,}f/{GRN}{lpr.get('platesRecognized', 0)}p{RST} ({lpr.get('lastInferMs', 0)}ms) | Face: {fac.get('eventsScanned', 0)}/{fac.get('facesMatched', 0)} Enh:{enh.get('enhanced', 0)}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" Audio VAD: {vad.get('framesInferred', 0):,} YAMNet: {yam.get('windowsInferred', 0):,} | STT:{stt.get('completed', 0)} | CLIP:{clip_runs:,} Retro:{retro_badge} Srch:{srch.get('queriesServed', 0)}t/{srch.get('imageQueriesServed', 0)}i",
                w,
            )
        )
    else:
        lines.append(
            pad_ansi(
                f" Inferences : {GRN}{gpu_runs:,} GPU (CUDA){RST} + {CYN}{all_runs - gpu_runs:,} CPU{RST} = {BOLD}{all_runs:,}{RST} | Retro: {retro_badge}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" Video Feed : {BOLD}{len(paired)}{RST} paired cams [{vdec_badge}] | Analyzed: {BOLD}{tot_an:,}{RST} frames | Dropped: {dr_str}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" Detections : Smart Events: {GRN}{aip.get('totalSmartEvents', 0):,}{RST} | ObjDet: {BOLD}{yolox_runs:,}{RST} | Pkg Scans/Hits: {BOLD}{pkg.get('scansRun', 0):,}{RST}/{pkg.get('totalPackages', 0)}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" Plates/Face: LPR {lpr.get('framesScanned', 0):,}f -> {GRN}{lpr.get('platesRecognized', 0)} plates{RST} ({lpr.get('lastInferMs', 0)}ms) | Faces {fac.get('eventsScanned', 0)}/{GRN}{fac.get('facesMatched', 0)}{RST} | GFPGAN {enh.get('enhanced', 0)}",
                w,
            )
        )
        lines.append(
            pad_ansi(
                f" Audio/Srch : VAD {vad.get('framesInferred', 0):,} | YAMNet {yam.get('windowsInferred', 0):,} | STT {stt.get('completed', 0)} | CLIP {clip_runs:,} | Search {srch.get('queriesServed', 0)}t/{srch.get('imageQueriesServed', 0)}i",
                w,
            )
        )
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
    lines.append(
        pad_ansi(
            f" {BOLD}{'MODEL':<{name_w}} {'ENGINE':<11} {'STATE':<11} {'RUNS':>7} {'ERR':>3} {'LAST'}{RST}",
            w,
        )
    )
    for m in models:
        nm = (m["name"] if name_w >= 21 else m["short"])[:name_w]
        ec = GRN if m["errs"] == 0 else RED
        c_nm = pad_ansi(f" {nm}", name_w + 1)
        c_en = pad_ansi(m["eng"], 12)
        c_st = pad_ansi(m["st"], 12)
        lines.append(
            pad_ansi(
                f"{c_nm}{c_en}{c_st}{m['runs']:>7,} {ec}{m['errs']:>3}{RST} {DIM}{m['last']}{RST}",
                w,
            )
        )
    return lines


def build_cameras_section(
    w: int,
    ks: dict[str, Any] | None,
    max_rows: int,
    tick: int,
) -> list[str]:
    aip = (ks or {}).get("aiport") or {}
    paired = aip.get("pairedCameras") or []
    ks_cams = (ks or {}).get("cameras") or {}
    total_cams = len(paired)

    usable_rows = max(2, max_rows - 2)
    pages = max(1, math.ceil(total_cams / usable_rows)) if total_cams > 0 else 1
    page_idx = (tick // 3) % pages
    page_tag = f" [Page {page_idx + 1}/{pages}]" if pages > 1 else ""

    lines: list[str] = [
        sec_header(f"CAMERAS ({total_cams} PAIRED | {len(ks_cams)} AI-KEY){page_tag}", w)
    ]
    show_caps = w >= 86
    if show_caps:
        cam_w = max(12, min(22, w - 68))
        cap_w = max(12, min(17, w - cam_w - 53))
        lines.append(
            pad_ansi(
                f" {BOLD}{'#':>2} {'CAMERA':<{cam_w}} {'STREAM':<13} {'ANALYZED':>8} {'DET':>5} {'EVT':>4} {'FEATURES':<{cap_w}} {'LAG':>5} {'DRP':>3}{RST}",
                w,
            )
        )
    else:
        cam_w = max(12, min(24, w - 52))
        cap_w = 0
        lines.append(
            pad_ansi(
                f" {BOLD}{'#':>2} {'CAMERA':<{cam_w}} {'STREAM':<13} {'ANALYZED':>8} {'DET':>5} {'EVT':>4} {'LAG':>5} {'DRP':>3}{RST}",
                w,
            )
        )

    if not paired:
        lines.append(pad_ansi(f" {DIM}No cameras paired to virtual AI Port.{RST}", w))
        return lines

    start = page_idx * usable_rows
    chunk = paired[start : start + usable_rows]
    for offset, cam in enumerate(chunk, start=start + 1):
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
            lines.append(
                pad_ansi(
                    f" {offset:>2} {st_col}{cid:<{cam_w}}{RST} {stream:<13} {analyzed:>8,} {det:>5,} {ev_col}{evts:>4}{RST} {CYN}{cstr:<{cap_w}}{RST} {lag_str} {dr_col}{drop:>3}{RST}",
                    w,
                )
            )
        else:
            lines.append(
                pad_ansi(
                    f" {offset:>2} {st_col}{cid:<{cam_w}}{RST} {stream:<13} {analyzed:>8,} {det:>5,} {ev_col}{evts:>4}{RST} {lag_str} {dr_col}{drop:>3}{RST}",
                    w,
                )
            )
    return lines


def build_action_footer(
    term_cols: int,
    selected_idx: int,
    confirm_idx: int | None,
    status_msg: tuple[str, str] | None,
) -> list[str]:
    """Build the 2-line locked 3-function control bar at the bottom of the console."""
    lines: list[str] = [pad_ansi(f"{BLU}{'-' * term_cols}{RST}", term_cols)]

    # An armed confirmation outranks the status line: the key handler acts on it either way.
    if status_msg is not None and confirm_idx is None:
        style, msg = status_msg
        lines.append(f"{style}{center_ansi(f' {msg} ', term_cols)}{RST}")
        return lines

    if confirm_idx is not None:
        key, _, full_desc = ACTIONS[confirm_idx]
        bg = BG_DANGER if key in ("reboot", "shutdown") else BG_WARN
        prompt = f" CONFIRM {full_desc}?   [Y] = Confirm   [N / Esc] = Cancel "
        if visible_len(prompt) > term_cols:
            short = full_desc.split(" (")[0]
            prompt = f" CONFIRM {short}?   [Y] = Confirm   [N / Esc] = Cancel "
            if visible_len(prompt) > term_cols:
                prompt = f" CONFIRM {short}?  [Y]=Yes  [N/Esc]=No "
        lines.append(f"{bg}{center_ansi(prompt, term_cols)}{RST}")
        return lines

    btns: list[str] = []
    for idx, (_, label, _) in enumerate(ACTIONS):
        short_lbl = label if term_cols >= 100 else label.replace(" COMPUTER", "").replace(" ALL MODELS", " MODELS")
        if idx == selected_idx:
            btns.append(f"{BG_SEL} [ {short_lbl} ] {RST}")
        else:
            btns.append(f"{BOLD}[ {short_lbl} ]{RST}")

    sep = "    " if term_cols >= 110 else "  "
    hint = "  (Arrows+Enter or 1/2/3)" if term_cols >= 125 else ""
    bar_line = sep.join(btns) + f"{DIM}{hint}{RST}"
    lines.append(center_ansi(bar_line, term_cols))
    return lines


def render_frame(
    term_cols: int,
    term_rows: int,
    cpu_name: str,
    cpu_threads: int,
    snap: TelemetrySnapshot,
    tick: int,
    selected_idx: int,
    confirm_idx: int | None,
    status_msg: tuple[str, str] | None,
) -> list[str]:
    ks = snap.ks
    now = dt.datetime.now()
    host = socket.gethostname()
    adv_ip = (ks or {}).get("advertiseIp") or "192.168.1.50"
    ctrl = (ks or {}).get("control") or {}
    aip = (ks or {}).get("aiport") or {}
    sdb = (ks or {}).get("searchDb") or {}

    ks_b = f"{GRN}UP{RST}" if ks else f"{RED}DN{RST}"
    pg_b = f"{GRN}UP{RST}" if snap.pg_up else f"{RED}DN{RST}"
    wh_b = f"{GRN}UP{RST}" if snap.whisper_up else f"{YLW}--{RST}"
    ol_b = f"{GRN}UP{RST}" if snap.ollama_tags is not None else f"{YLW}--{RST}"
    p_name = (ctrl.get("consoleName") or "Protect").strip()
    p_ver = ctrl.get("protectVersion") or "?"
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

    out: list[str] = []
    h1 = f" KEYSTONE CONSOLE (TTY8) | {adv_ip} | Up {fmt_uptime(snap.uptime_s)} | {term_cols}x{term_rows} | {now:%H:%M:%S}"
    svc = f" Svc: KS[{ks_b}] PG[{pg_b}] WH[{wh_b}] OL[{ol_b}] | "
    badges = f"({p_ver}): K[{ak_b}] DB[{db_b}] P[{ap_short}]"
    # A long Protect console name gives way, so that the badges ending the line stay on screen.
    room = max(1, term_cols - visible_len(svc) - visible_len(badges))
    h2 = svc + (p_name if len(p_name) <= room else f"{p_name[: room - 1]}~") + badges
    if term_cols >= 105:
        wide1 = f" KEYSTONE AI + GPU CONSOLE (TTY8)  |  {host} ({adv_ip})  |  Up: {fmt_uptime(snap.uptime_s)}  |  {term_cols}x{term_rows}  |  {now:%Y-%m-%d %H:%M:%S}"
        wide2 = (
            f" Services: Keystone[{ks_b}] Postgres[{pg_b}] Whisper[{wh_b}] Ollama[{ol_b}]  |  "
            f"Protect: {BOLD}{p_name}{RST} (v{p_ver}) -> AI-Key[{ak_b}] Search-DB[{db_b}] AI-Port[{ap_b}]"
        )
        # The clock and the AI-Port badge end the wide header, so it is used only when nothing is cut.
        if visible_len(wide1) <= term_cols and visible_len(wide2) <= term_cols:
            h1, h2 = wide1, wide2
    out.append(f"{BG_HDR}{pad_ansi(h1, term_cols)}{RST}")
    out.append(pad_ansi(h2, term_cols))
    out.append(pad_ansi(f"{BLU}{'-' * term_cols}{RST}", term_cols))

    body_budget = max(12, term_rows - 5)  # 3 header rows + 2 footer control rows

    two_pane = term_cols >= 214
    if not two_pane and term_cols >= 156:
        # 156-213 columns: one column cuts no line, but it needs the rows for the full model table.
        # Without them keep the two panes, which show that table whole.
        top_rows = len(build_cpu_gpu_totals_section(term_cols, body_budget < 46, cpu_name, cpu_threads, snap))
        two_pane = body_budget - top_rows < len(snap.models) + 12

    if two_pane:
        gap = 3
        lw = (term_cols - gap) // 2
        rw = term_cols - gap - lw
        compact_v = body_budget < 32
        left = build_cpu_gpu_totals_section(lw, compact_v, cpu_name, cpu_threads, snap)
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
        top = build_cpu_gpu_totals_section(term_cols, compact_v, cpu_name, cpu_threads, snap)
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

    out.extend(build_action_footer(term_cols, selected_idx, confirm_idx, status_msg))
    return out[:term_rows]


def draw_lines(frame: list[str]) -> None:
    buf = ["\033[H"]
    for idx, line in enumerate(frame):
        end = "\n" if idx < len(frame) - 1 else ""
        # An ASCII line fills its row exactly, and an erase-to-end-of-line after a full row blanks the last cell.
        # Any other line may fill fewer cells than it has characters, so it still gets the erase.
        erase = "" if line.isascii() else "\033[K"
        buf.append(f"{line}{erase}{end}")
    buf.append("\033[J")
    sys.stdout.write("".join(buf))
    sys.stdout.flush()


def run_privileged_cmd(argv: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    if os.geteuid() != 0:
        argv = ["/usr/bin/sudo", "-n", *argv]
    try:
        # errors="replace": one byte that is not UTF-8 in what docker prints must not take the kiosk down.
        return subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        # run() has already killed the helper. Hand back a failed result (124, as timeout(1) does):
        # an exception escaping to the main loop takes the whole tty8 kiosk down.
        return subprocess.CompletedProcess(argv, 124, "", f"timed out after {timeout}s")
    except OSError as exc:
        return subprocess.CompletedProcess(argv, 127, "", str(exc))


def last_line(res: subprocess.CompletedProcess[str], default: str) -> str:
    """The last line a failed command printed, as 58 characters that are safe to draw."""
    # Output that is only blank lines has no last line to show; nothing a command printed may draw on the screen.
    said = (res.stderr or "").strip() or (res.stdout or "").strip() or default
    return "".join(ch if ch.isprintable() else "?" for ch in said.splitlines()[-1])[:58]


def execute_action(action_key: str) -> tuple[str, str]:
    """Execute one of the 3 allowed appliance actions (no shell, fixed binaries only)."""
    if action_key == "reload":
        run_privileged_cmd(["/usr/bin/python3", "/usr/local/bin/keystone-gpu-autoconfig"], timeout=25)
        res = run_privileged_cmd(
            [
                "/usr/bin/docker",
                "compose",
                "--project-directory",
                KEYSTONE_DIR,
                "-f",
                f"{KEYSTONE_DIR}/docker-compose.yml",
                "-f",
                f"{KEYSTONE_DIR}/docker-compose.cuda.yml",
                "-f",
                f"{KEYSTONE_DIR}/docker-compose.ollama.yml",
                "-f",
                f"{KEYSTONE_DIR}/docker-compose.whisper.yml",
                "up",
                "-d",
                "--force-recreate",
                "keystone",
                "ollama",
                "whisper",
            ],
            timeout=180,
        )
        if res.returncode == 0:
            if is_external_aiport2_enabled(KEYSTONE_DIR) and os.path.isfile(f"{KEYSTONE_DIR}/docker-compose.aiport.yml"):
                ap2 = run_privileged_cmd(
                    [
                        "/usr/bin/docker",
                        "compose",
                        "--project-directory",
                        KEYSTONE_DIR,
                        "-f",
                        f"{KEYSTONE_DIR}/docker-compose.aiport.yml",
                        "up",
                        "-d",
                        "--force-recreate",
                    ],
                    timeout=120,
                )
                if ap2.returncode != 0:
                    return (BG_WARN, f"PRIMARY RELOADED — AI PORT #2 ERROR: {last_line(ap2, 'failed')}")
            if Path("/usr/local/bin/keystone-vram-warmup").is_file():
                warm = run_privileged_cmd(["/usr/bin/python3", "/usr/local/bin/keystone-vram-warmup", "--keystone-dir", KEYSTONE_DIR], timeout=120)
                if warm.returncode != 0:
                    return (BG_WARN, "AI MODELS RELOADED — VRAM PRE-WARM DID NOT FINISH")
            return (BG_OK, "ALL AI MODELS RELOADED & PRE-WARMED IN GPU VRAM")
        return (BG_DANGER, f"RELOAD ERROR: {last_line(res, 'reload failed')}")

    # A command that did not run, timed out or was refused has not started anything, and the screen says so.
    # One killed by a signal counts as done: the shutdown it asked for ends it that way.
    # logind answers "already in progress" while an earlier request is still being carried out (it may be waiting
    # for its delay inhibitors): that is no refusal, the machine is on its way down, or to sleep.
    if action_key == "reboot":
        res = run_privileged_cmd(["/usr/bin/systemctl", "reboot"], timeout=15)
        if res.returncode > 0 and "in progress" in (res.stderr or ""):
            return (BG_WARN, "A SHUTDOWN, REBOOT OR SLEEP IS ALREADY UNDER WAY...")
        if res.returncode > 0:
            return (BG_DANGER, f"NOT REBOOTING: {last_line(res, 'refused')}")
        return (BG_WARN, "REBOOTING COMPUTER...")

    if action_key == "shutdown":
        if Path("/usr/local/bin/keystone-powerbtn").is_file():
            res = run_privileged_cmd(["/usr/bin/python3", "/usr/local/bin/keystone-powerbtn", "--announce-and-poweroff"], timeout=15)
        else:
            res = run_privileged_cmd(["/usr/bin/systemctl", "poweroff"], timeout=15)
        if res.returncode > 0 and "in progress" in (res.stderr or ""):
            return (BG_WARN, "A SHUTDOWN, REBOOT OR SLEEP IS ALREADY UNDER WAY...")
        if res.returncode > 0:
            return (BG_DANGER, f"NOT SHUTTING DOWN: {last_line(res, 'refused')}")
        return (BG_DANGER, "SHUTTING DOWN COMPUTER...")

    return (BG_WARN, "Unknown action")


def read_key_nonblocking(fd: int) -> str:
    try:
        data = os.read(fd, 32)
    except OSError:
        return ""
    return data.decode("latin-1", errors="ignore")


class RawTtyGuard:
    """Put TTY in raw keystroke mode (with ISIG disabled in kiosk mode so Ctrl+C/Z/\\ cannot exit)."""

    def __init__(self, fd: int, kiosk: bool) -> None:
        self.fd = fd
        self.kiosk = kiosk
        self.orig: list[Any] | None = None

    def __enter__(self) -> RawTtyGuard:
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
        if self.orig is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.orig)
            except Exception:
                pass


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
    parser = argparse.ArgumentParser(description="Responsive text-mode console monitor for Keystone AI + GPUs")
    parser.add_argument("--interval", type=float, default=1.5, help="Telemetry refresh interval in seconds")
    parser.add_argument("--once", action="store_true", help="Render a single snapshot and exit")
    parser.add_argument("--kiosk", action="store_true", help="Locked tty8 kiosk mode (no exit / no shell)")
    parser.add_argument("--width", type=int, default=0, help="Override terminal width")
    parser.add_argument("--height", type=int, default=0, help="Override terminal height")
    args = parser.parse_args()

    sampler = CpuSampler()
    if args.once:
        time.sleep(0.25)
        live_c, live_r = get_live_term_size()
        cols = max(80, args.width or live_c)
        rows = max(24, args.height or live_r)
        snap = gather_snapshot(sampler)
        for line in render_frame(cols, rows, sampler.short_name, sampler.threads, snap, 0, 0, None, None):
            print(line)
        return 0

    stop = False

    def _handle_term(_sig: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_term)
    if args.kiosk:
        for sig in (signal.SIGINT, signal.SIGQUIT, signal.SIGTSTP):
            signal.signal(sig, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGINT, _handle_term)

    stdin_fd = sys.stdin.fileno() if sys.stdin.isatty() else -1
    selected_idx = 0
    confirm_idx: int | None = None
    confirm_deadline = 0.0
    status_msg: tuple[str, str] | None = None
    status_deadline = 0.0

    prev_size = (0, 0)
    tick = 0
    next_sample = 0.0
    snap = gather_snapshot(sampler)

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

                if now >= next_sample:
                    snap = gather_snapshot(sampler)
                    next_sample = now + max(0.5, args.interval)
                    tick += 1

                live_c, live_r = get_live_term_size()
                cols = max(80, args.width or live_c)
                rows = max(24, args.height or live_r)
                if (cols, rows) != prev_size:
                    sys.stdout.write("\033[2J\033[H")
                    prev_size = (cols, rows)

                draw_lines(
                    render_frame(
                        cols, rows, sampler.short_name, sampler.threads,
                        snap, tick, selected_idx, confirm_idx, status_msg,
                    )
                )

                wait_s = max(0.05, min(0.35, next_sample - time.monotonic()))
                if stdin_fd >= 0:
                    rlist, _, _ = select.select([stdin_fd], [], [], wait_s)
                else:
                    time.sleep(wait_s)
                    rlist = []

                if not rlist:
                    continue

                key = read_key_nonblocking(stdin_fd)
                if not key:
                    continue

                if confirm_idx is not None:
                    if key in ("y", "Y"):
                        act_key, _, act_desc = ACTIONS[confirm_idx]
                        confirm_idx = None
                        draw_lines(
                            render_frame(
                                cols, rows, sampler.short_name, sampler.threads,
                                snap, tick, selected_idx, None,
                                (BG_WARN, f"EXECUTING: {act_desc} — PLEASE WAIT..."),
                            )
                        )
                        status_msg = execute_action(act_key)
                        try:
                            termios.tcflush(stdin_fd, termios.TCIFLUSH)  # drop keys typed during the action
                        except termios.error:
                            pass
                        _HTTP_JSON_CACHE.clear()
                        status_deadline = time.monotonic() + 6.0
                        next_sample = 0.0  # force immediate refresh after action
                    elif key in ("n", "N", "\x1b"):
                        confirm_idx = None
                    continue

                # Top-level navigation: ONLY the 3 functions (plus q to quit ONLY in non-kiosk CLI mode)
                if not args.kiosk and key in ("q", "Q", "\x03"):
                    break
                if key in ("\x1b[D", "\x1bOD", "\x1b[Z", "h", "H"):
                    selected_idx = (selected_idx - 1) % len(ACTIONS)
                elif key in ("\x1b[C", "\x1bOC", "\t", "l", "L"):
                    selected_idx = (selected_idx + 1) % len(ACTIONS)
                elif key in ("1", "r", "R"):
                    selected_idx = 0
                    confirm_idx = 0
                    confirm_deadline = time.monotonic() + 10.0
                elif key in ("2", "b", "B"):
                    selected_idx = 1
                    confirm_idx = 1
                    confirm_deadline = time.monotonic() + 10.0
                elif key in ("3", "s", "S"):
                    selected_idx = 2
                    confirm_idx = 2
                    confirm_deadline = time.monotonic() + 10.0
                elif key in ("\r", "\n", " "):
                    confirm_idx = selected_idx
                    confirm_deadline = time.monotonic() + 10.0
                if confirm_idx is not None:
                    # A slow telemetry sample must not sit between this key and the first draw of the prompt.
                    next_sample = max(next_sample, time.monotonic() + 0.35)
    finally:
        sys.stdout.write(f"{RST}\033[?25h\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
