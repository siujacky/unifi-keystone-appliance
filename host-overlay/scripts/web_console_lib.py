#!/usr/bin/env python3
"""Unified Web NOC Monitor, Remote 4-Step Setup Wizard & 8-Tab Appliance Control Backend (:8090).

Provides 100% feature parity with the physical `tty1` console (`keystone-tty1-console.py`) over HTTP+JSON:
  - Structured ANSI-free CPU, RAM, thermal, NVMe SMART, multi-GPU (compute/VRAM/NVENC/NVDEC/PCIe x1 warning),
    UniFi Protect AI Key / Search-DB / multi-AI-Port, 15-model pipeline, and paired-camera telemetry
  - Secret-redacted configuration & 4-step Setup Wizard read/validate/save engine (reusing `keystone_config_lib`)
  - Single-flight background job runner with live streaming log capture for long-running actions
    (Reload All Models, ONNX/Whisper/Ollama downloads, GPU autoconfig, Network Apply/Revert, Restore, Resets)
  - Direct browser `.tar.zst` Protect Identity export & pre-inspected upload restore + physical server USB support
  - Safe delayed Reboot, Neural-Voice Shutdown, Protect Adoption Reset, and in-process Factory Default Reset

Zero third-party dependencies (Python 3.11+ standard library).
"""

from __future__ import annotations

import contextlib
import copy
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import threading
import time
from typing import Any, Callable
import urllib.request

for _cand in (
    Path(__file__).resolve().parent,
    Path("/usr/local/lib/keystone-appliance"),
):
    if (_cand / "keystone_config_lib.py").is_file() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import keystone_config_lib as cfg_lib  # noqa: E402
import keystone_network_lib as netlib  # noqa: E402
import mediamtx_hub_lib as mtx_lib  # noqa: E402

KEYSTONE_STATUS_URL = "http://127.0.0.1:8088/api/status"
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"
POSTGRES_ADDR = ("127.0.0.1", 5432)
WHISPER_ADDR = ("127.0.0.1", 8000)
WHISPER_PS_URL = "http://127.0.0.1:8000/api/ps"

MAX_IDENTITY_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB hard ceiling (real 11 KB identity archive is ~15 KB)
STAGED_RESTORE_TTL_S = 600.0
NVME_CACHE_TTL_S = 60.0
MODEL_ACTION_TIMEOUT_S = 3600

EXPECTED_ONNX_ARTIFACTS = (
    ("Object Det (D-FINE-X FP16)", "yolox/dfine_x.onnx"),
    ("Object Det (YOLOX-X 99M)", "yolox/yolox_x.onnx"),
    ("Package Det (D-FINE-X Obj365)", "dfine-package/dfine_x_obj365_fp16.onnx"),
    ("Face Det (SCRFD-10G)", "face/det_10g.onnx"),
    ("Face Rec (ArcFace R50)", "face/w600k_r50.onnx"),
    ("Face Enhance (GFPGAN v1.4)", "gfpgan/GFPGANv1.4.onnx"),
    ("Plate 4x SR (RealESRGAN x4v3)", "gfpgan/realesr-general-x4v3"),
    ("Plate Det (YOLOX-S ALPR)", "lpr/yolox_plates_s.onnx"),
    ("Plate OCR (CCT-S v2)", "lpr/cct_s_v2_global.onnx"),
    ("CLIP Text (ViT-L/14 FP16)", "clip-vit-l-14/onnx/text_model_fp16.onnx"),
    ("CLIP Vision (ViT-L/14 FP16)", "clip-vit-l-14/onnx/vision_model_fp16.onnx"),
    ("CLIP Tokenizer", "clip-vit-l-14/tokenizer.json"),
    ("Speech VAD (Silero v6)", "silero-vad"),
    ("Audio Alarms (Google YAMNet)", "yamnet"),
)

HOST_STEP_FIELDS = ("system_hostname", "controller_ip", "trusted_peers", "ssh_enabled", "web_lan_enabled")


def plain_text(value: Any) -> str:
    return "".join(ch if ch.isprintable() else "?" for ch in str(value))


def fmt_uptime(seconds: float) -> str:
    s = max(0, int(seconds))
    days, s = divmod(s, 86400)
    hrs, s = divmod(s, 3600)
    mins, _ = divmod(s, 60)
    if days > 0:
        return f"{days}d {hrs:02d}h {mins:02d}m"
    return f"{hrs:02d}h {mins:02d}m"


def fmt_ago(ts_ms: int | float | None) -> str:
    if not ts_ms:
        return "idle"
    delta = max(0.0, time.time() - (float(ts_ms) / 1000.0))
    if delta < 60:
        return f"{int(delta)}s ago"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    return f"{delta / 3600:.1f}h ago"


def fetch_json(url: str, timeout: float = 0.65) -> dict[str, Any] | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "keystone-web-console/2.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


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
            with contextlib.suppress(OSError):
                rm = p.read_text(encoding="ascii").strip()
        return f"nvidia_rs ({rm})" if rm else "nvidia_rs"
    if Path("/sys/module/nvidia").is_dir():
        return "nvidia-open"
    return "no-kmd"


def read_extra_aiport_urls(kdir: Path) -> list[str]:
    try:
        env = cfg_lib.read_env_map(kdir / ".env")
    except Exception:
        return []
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
        lip = env.get("KEYSTONE_AIPORT_LOCAL_IP", "").strip() or ".".join(("172", "30", "254", "2"))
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

    cams = []
    for c0 in (base_aip.get("pairedCameras") or []):
        if isinstance(c0, dict):
            cc = dict(c0)
            cc.setdefault("portIndex", 1)
            cams.append(cc)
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
                c_copy["name"] = raw_name
                c_copy["portIndex"] = idx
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


class CpuSampler:
    """Thread-safe /proc/stat delta sampler for overall CPU % and hottest thread %."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.prev: dict[str, tuple[int, int]] = {}
        self.short_name = "CPU"
        self.threads = os.cpu_count() or 1
        with contextlib.suppress(OSError):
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
        self.sample()

    def sample(self) -> tuple[float, float]:
        with self._lock:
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
            return round(total_pct, 1), round(max(core_pcts) if core_pcts else total_pct, 1)


def read_hwmon_temps() -> dict[str, float]:
    temps: dict[str, float] = {}
    root = Path("/sys/class/hwmon")
    if not root.is_dir():
        return temps
    for hw in root.iterdir():
        try:
            name = (hw / "name").read_text(encoding="ascii").strip()
            raw = int((hw / "temp1_input").read_text(encoding="ascii").strip())
            temps[name] = round(raw / 1000.0, 1)
        except Exception:
            continue
    return temps


def read_mem_uptime_load() -> tuple[float, float, float, tuple[float, float, float]]:
    mem_total_gib = 0.0
    mem_used_gib = 0.0
    with contextlib.suppress(OSError):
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
    uptime_s = 0.0
    with contextlib.suppress(Exception):
        uptime_s = float(Path("/proc/uptime").read_text(encoding="ascii").split()[0])
    try:
        load = os.getloadavg()
    except OSError:
        load = (0.0, 0.0, 0.0)
    return mem_used_gib, mem_total_gib, uptime_s, load


def query_gpus_structured(ks_uuid: str = "") -> list[dict[str, Any]]:
    """Query nvidia-smi for GPU hardware metrics & compute process VRAM breakdown (ANSI-free)."""
    gpus: list[dict[str, Any]] = []
    procs_by_uuid: dict[str, list[dict[str, Any]]] = {}
    fields = (
        "index,name,uuid,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,"
        "pcie.link.width.current,pcie.link.width.max,pstate,temperature.gpu,"
        "fan.speed,power.draw,power.limit,utilization.gpu,utilization.memory,"
        "utilization.encoder,utilization.decoder,memory.used,memory.total"
    )
    with contextlib.suppress(Exception):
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
                        "temp_c": _f(parts[9]),
                        "fan_pct": _f(parts[10]),
                        "pwr_w": _f(parts[11]),
                        "pwr_cap_w": _f(parts[12]),
                        "sm_pct": _f(parts[13]) or 0.0,
                        "mem_util_pct": _f(parts[14]) or 0.0,
                        "enc_pct": _f(parts[15]) or 0.0,
                        "dec_pct": _f(parts[16]) or 0.0,
                        "vram_used_mib": _f(parts[17]) or 0.0,
                        "vram_total_mib": _f(parts[18]) or 1.0,
                    }
                )

    with contextlib.suppress(Exception):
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
                    try:
                        mem_val = int(float(parts[3]))
                    except ValueError:
                        mem_val = 0
                    procs_by_uuid.setdefault(parts[0], []).append(
                        {"pid": parts[1], "name": friendly, "mem_mib": mem_val}
                    )

    multi = len(gpus) > 1
    for g in gpus:
        if multi:
            g["role"] = "KEYSTONE" if g["uuid"] == ks_uuid else "VLM+WHISPER"
        else:
            g["role"] = "KEYSTONE+WHISPER+VLM"
        try:
            w_cur = int(g["width_cur"])
            w_max = int(g["width_max"])
        except ValueError:
            w_cur, w_max = 0, 0
        g["slot_warning"] = bool(w_max >= 8 and 0 < w_cur <= 2)
        v_tot = max(1.0, float(g["vram_total_mib"]))
        v_used = float(g["vram_used_mib"])
        g["vram_free_mib"] = round(max(0.0, v_tot - v_used), 0)
        g["vram_pct"] = round(100.0 * v_used / v_tot, 1)
        grouped: dict[str, list[int]] = {}
        for p in procs_by_uuid.get(g["uuid"], []):
            grouped.setdefault(p["name"], []).append(int(p["mem_mib"]))
        g["processes"] = [
            {"name": nm, "count": len(vals), "mem_mib": sum(vals)}
            for nm, vals in grouped.items()
        ]
        g["process_summary"] = (
            ", ".join(
                f"{len(vals)}x-{nm}: {sum(vals)} MiB" if len(vals) > 1 else f"{nm}: {vals[0]} MiB"
                for nm, vals in grouped.items()
            )
            if grouped
            else "ready"
        )
    return gpus


def collect_models_structured(
    ks: dict[str, Any] | None,
    ollama_tags: dict[str, Any] | None,
    ollama_ps: dict[str, Any] | None,
    *,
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
            eng, eng_lvl = "FALLBACK", "danger"
            st, st_lvl, friendly = "CPU-FALLBK", "danger", "Running on CPU"
        elif "CUDA" in prov or "Tensorrt" in prov:
            eng, eng_lvl = "GPU CUDA", "ok"
            st, st_lvl, friendly = "VRAM READY", "ok", "Ready"
        elif prov == "unloaded":
            eng, eng_lvl = "GPU LAZY", "info"
            if loaded_ov:
                st, st_lvl, friendly = "VRAM READY", "ok", "Ready"
            else:
                st, st_lvl, friendly = "ON-DISK", "info", "Loads on demand"
        else:
            eng, eng_lvl = "CPU ONNX", "info"
            st, st_lvl, friendly = "RAM READY", "info", "Ready (RAM)"

        rows.append(
            {
                "name": name,
                "short": short,
                "engine": eng,
                "engine_level": eng_lvl,
                "state": st,
                "state_level": st_lvl,
                "friendly_state": friendly,
                "runs": runs,
                "errors": errs,
                "last": last,
            }
        )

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
        if in_vram:
            w_st, w_lvl, w_friendly = "VRAM READY", "ok", "Ready"
        elif whisper_up:
            w_st, w_lvl, w_friendly = "ON-DISK", "info", "Loads on demand"
        else:
            w_st, w_lvl, w_friendly = "OFFLINE", "danger", "Offline"
        w_short = "Whisper Turbo" if "turbo" in str(stt_info.get("model") or "") else "Whisper Large-v3"
        rows.append(
            {
                "name": f"Whisper ({w_short})",
                "short": w_short,
                "engine": "GPU CUDA",
                "engine_level": "ok",
                "state": w_st,
                "state_level": w_lvl,
                "friendly_state": w_friendly,
                "runs": w_runs,
                "errors": w_errs,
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
        if in_vram:
            o_friendly = "Ready"
        elif vis_prov == "disabled":
            o_friendly = "Off by choice"
        else:
            o_friendly = f"Standby ({sz_gb:.1f} GB)"
        rows.append(
            {
                "name": f"Ollama ({mname})",
                "short": mname[:12],
                "engine": "GPU OLLAMA",
                "engine_level": "ollama",
                "state": "VRAM READY" if in_vram else f"DISK {sz_gb:.1f}G",
                "state_level": "ok" if in_vram else "muted",
                "friendly_state": o_friendly,
                "runs": cap_runs if active_cfg else 0,
                "errors": 0,
                "last": "active" if active_cfg else vis_prov,
            }
        )
    return rows


def collect_cameras_structured(ks: dict[str, Any] | None) -> list[dict[str, Any]]:
    aip = (ks or {}).get("aiport") or {}
    paired = aip.get("pairedCameras") or []
    out: list[dict[str, Any]] = []
    for idx, cam in enumerate(paired, start=1):
        if not isinstance(cam, dict):
            continue
        analyzed = int(cam.get("framesAnalyzed") or 0)
        det = int(cam.get("detectorFrames") or 0)
        evts = int(cam.get("eventsEmitted") or 0) + int(cam.get("audioEventsEmitted") or 0)
        lag = int(cam.get("analyzerLagMs") or 0)
        drop = int(cam.get("framesDropped") or 0)
        stalled = bool(cam.get("analyzerStalled"))
        caps: list[str] = []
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
        out.append(
            {
                "index": idx,
                "port_index": int(cam.get("portIndex") or 1),
                "name": plain_text(cam.get("name") or cam.get("deviceId") or f"cam-{idx}"),
                "device_id": plain_text(cam.get("deviceId") or ""),
                "stream": f"{cam.get('width', 0)}x{cam.get('height', 0)}@{cam.get('fps', 0)}",
                "analyzed": analyzed,
                "detector_frames": det,
                "events": evts,
                "features": caps,
                "lag_ms": lag,
                "online": analyzed > 0 and not stalled,
                "stalled": stalled,
                "dropped": drop,
            }
        )
    return out


def _dir_or_file_bytes(p: Path) -> int:
    if p.is_file():
        with contextlib.suppress(OSError):
            return p.stat().st_size
    if p.is_dir():
        total = 0
        for root_d, _dirs, files in os.walk(p):
            for f in files:
                fp = Path(root_d) / f
                if fp.suffix in {".onnx", ".json", ".txt", ".bin", ".safetensors"}:
                    with contextlib.suppress(OSError):
                        total += fp.stat().st_size
        return total
    return 0


def scan_models_cache_fast(keystone_dir: Path, ollama_tags: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Fast pure-Python on-disk readiness scan for all 15+ ONNX, Whisper & Ollama models."""
    models_dir = keystone_dir / "state" / "models"
    items: list[dict[str, Any]] = []
    for label, rel in EXPECTED_ONNX_ARTIFACTS:
        sz = _dir_or_file_bytes(models_dir / rel)
        items.append({"name": label, "kind": "onnx", "ready": sz > 1024, "size_mb": round(sz / (1024 * 1024), 1)})

    wh_root = keystone_dir / "whisper-cache"
    for w_label, w_slug in (
        ("Whisper Large-v3 (1.55B CUDA)", "models--Systran--faster-whisper-large-v3"),
        ("Whisper Large-v3-Turbo (809M)", "models--deepdml--faster-whisper-large-v3-turbo-ct2"),
    ):
        sz = _dir_or_file_bytes(wh_root / w_slug)
        items.append({"name": w_label, "kind": "whisper", "ready": sz > 50 * 1024 * 1024, "size_mb": round(sz / (1024 * 1024), 1)})

    tags_map = {str(m.get("name") or ""): int(m.get("size") or 0) for m in ((ollama_tags or {}).get("models") or [])}
    ollama_manifests = keystone_dir / "ollama" / "models" / "manifests" / "registry.ollama.ai" / "library" / "qwen3.5"
    for vlm_tag, approx_mb in (("9b", 6100.0), ("4b", 3400.0)):
        full_name = f"qwen3.5:{vlm_tag}"
        if full_name in tags_map:
            items.append({"name": f"Ollama VLM ({full_name})", "kind": "ollama", "ready": True, "size_mb": round(tags_map[full_name] / (1024 * 1024), 1)})
        elif (ollama_manifests / vlm_tag).is_file():
            items.append({"name": f"Ollama VLM ({full_name})", "kind": "ollama", "ready": True, "size_mb": approx_mb})
        else:
            items.append({"name": f"Ollama VLM ({full_name})", "kind": "ollama", "ready": False, "size_mb": 0.0})
    return items


def monitor_attention_structured(status: dict[str, Any], now: float) -> dict[str, str] | None:
    try:
        stamp = dt.datetime.fromisoformat(str(status.get("updated") or ""))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=dt.timezone.utc)
        recent = abs(now - stamp.timestamp()) < 600
    except (ValueError, OverflowError, OSError):
        recent = False
    checks = status.get("checks")
    entries = [
        (str(k), str(v.get("state") or ""), plain_text(v.get("message") or ""))
        for k, v in (checks.items() if isinstance(checks, dict) else ())
        if isinstance(v, dict)
    ]
    for want, level in (("failed", "danger"), ("deferred", "warn"), ("repaired", "ok")):
        if want == "repaired" and not recent:
            continue
        for _name, state, message in entries:
            if state == want:
                return {"level": level, "message": message or f"DATABASE CHECK {want.upper()} - see journalctl -u keystone"}
    return None


class ApplianceJobRunner:
    """Single-flight background task runner with live line-by-line log capture for web polling."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._busy_job_id: str | None = None
        self._jobs: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []

    def active_job(self) -> dict[str, Any] | None:
        with self._lock:
            if self._busy_job_id and self._busy_job_id in self._jobs:
                return copy.deepcopy(self._jobs[self._busy_job_id])
            return None

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return copy.deepcopy(job) if job is not None else None

    def start_job(
        self,
        kind: str,
        title: str,
        worker: Callable[[Callable[[str], None]], tuple[str, str, dict[str, Any]]],
        *,
        synchronous: bool = False,
    ) -> dict[str, Any]:
        """Launch `worker(append_log) -> (level, summary, extra_dict)`.

        Raises ValueError if another appliance job is already running.
        """
        with self._lock:
            if self._busy_job_id is not None:
                cur = self._jobs.get(self._busy_job_id)
                if cur and cur["status"] == "running":
                    raise ValueError(f"Another operation is currently running: {cur['title']}")
            jid = f"job-{int(time.time() * 1000)}-{secrets.token_hex(4)}"
            rec: dict[str, Any] = {
                "job_id": jid,
                "kind": kind,
                "title": title,
                "status": "running",  # running | done | error
                "level": "info",      # ok | warn | danger | info
                "summary": f"Running {title}...",
                "logs": [f"[{dt.datetime.now().strftime('%H:%M:%S')}] Started: {title}"],
                "started_at": time.time(),
                "finished_at": None,
                "extra": {},
            }
            self._jobs[jid] = rec
            self._order.append(jid)
            while len(self._order) > 25:
                old = self._order.pop(0)
                if old != jid:
                    self._jobs.pop(old, None)
            self._busy_job_id = jid

        def _append(line: str) -> None:
            clean = plain_text(line).rstrip()
            if not clean:
                return
            with self._lock:
                j = self._jobs.get(jid)
                if j is not None:
                    j["logs"].append(clean)
                    if len(j["logs"]) > 400:
                        j["logs"] = j["logs"][-400:]

        def _run() -> None:
            try:
                level, summary, extra = worker(_append)
                status = "error" if level == "danger" else "done"
            except Exception as exc:  # noqa: BLE001
                level = "danger"
                summary = f"Failed: {plain_text(exc) or type(exc).__name__}"
                extra = {}
                status = "error"
                _append(summary)
            with self._lock:
                j = self._jobs.get(jid)
                if j is not None:
                    j["status"] = status
                    j["level"] = level
                    j["summary"] = plain_text(summary)
                    j["finished_at"] = time.time()
                    j["extra"] = extra or {}
                    j["logs"].append(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {plain_text(summary)}")
                if self._busy_job_id == jid:
                    self._busy_job_id = None

        if synchronous:
            _run()
        else:
            threading.Thread(target=_run, name=f"keystone-web-{kind}", daemon=True).start()
        return self.get_job(jid) or rec


class WebConsoleBackend:
    """Unified Appliance Telemetry, Configuration, Backup/Restore & Power Controller for the :8090 Web Portal."""

    def __init__(
        self,
        paths: cfg_lib.AppliancePaths,
        *,
        cmd_runner: Callable[[list[str], int], subprocess.CompletedProcess[str]] | None = None,
        synchronous_jobs: bool = False,
    ) -> None:
        self.paths = paths
        self._cmd_runner = cmd_runner
        self.synchronous_jobs = synchronous_jobs
        self.cpu_sampler = CpuSampler()
        self.jobs = ApplianceJobRunner()
        self._http_cache_lock = threading.Lock()
        self._http_cache: dict[str, tuple[dict[str, Any] | None, float]] = {}
        self._nvme_cache: tuple[dict[str, Any], float] | None = None
        self._restore_lock = threading.Lock()
        self._staged_restores: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Command Execution Helpers
    # ------------------------------------------------------------------

    def run_cmd(
        self,
        argv: list[str],
        timeout: int = 180,
        *,
        on_line: Callable[[str], None] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        if self._cmd_runner is not None:
            res = self._cmd_runner(list(argv), timeout)
            if on_line:
                for ln in ((res.stdout or "") + "\n" + (res.stderr or "")).splitlines():
                    if ln.strip():
                        on_line(ln)
            return res

        full_argv = list(argv) if os.geteuid() == 0 else ["/usr/bin/sudo", "-n", *argv]
        if on_line is None:
            try:
                return subprocess.run(
                    full_argv, capture_output=True, text=True, errors="replace", timeout=timeout, check=False
                )
            except subprocess.TimeoutExpired as exc:
                out = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
                err = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
                return subprocess.CompletedProcess(full_argv, 124, out, f"{err}\ntimed out after {timeout}s".strip())
            except OSError as exc:
                return subprocess.CompletedProcess(full_argv, 127, "", str(exc))

        # Stream stdout/stderr line-by-line into the live job log viewer
        lines_collected: list[str] = []
        try:
            proc = subprocess.Popen(
                full_argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,
            )
        except OSError as exc:
            on_line(str(exc))
            return subprocess.CompletedProcess(full_argv, 127, "", str(exc))

        deadline = time.monotonic() + timeout
        assert proc.stdout is not None
        try:
            for raw_ln in proc.stdout:
                lines_collected.append(raw_ln)
                on_line(raw_ln.rstrip("\r\n"))
                if time.monotonic() > deadline:
                    proc.kill()
                    proc.wait(timeout=5)
                    msg = f"timed out after {timeout}s"
                    on_line(msg)
                    return subprocess.CompletedProcess(full_argv, 124, "".join(lines_collected), msg)
            rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
            return subprocess.CompletedProcess(full_argv, rc, "".join(lines_collected), "")
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            msg = f"timed out after {timeout}s"
            on_line(msg)
            return subprocess.CompletedProcess(full_argv, 124, "".join(lines_collected), msg)

    def _fetch_cached(self, url: str, *, ttl_s: float, timeout: float = 0.65) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._http_cache_lock:
            hit = self._http_cache.get(url)
            if hit is not None and now < hit[1]:
                return hit[0]
        val = fetch_json(url, timeout=timeout)
        with self._http_cache_lock:
            self._http_cache[url] = (val, now + ttl_s)
        return val

    def clear_http_cache(self) -> None:
        with self._http_cache_lock:
            self._http_cache.clear()

    def compose_argv(self) -> list[str]:
        kdir = str(self.paths.keystone_dir)
        return [
            "/usr/bin/docker", "compose",
            "--project-directory", kdir,
            "-f", f"{kdir}/docker-compose.yml",
            "-f", f"{kdir}/docker-compose.cuda.yml",
            "-f", f"{kdir}/docker-compose.ollama.yml",
            "-f", f"{kdir}/docker-compose.whisper.yml",
        ]

    def aiport_compose_argv(self) -> list[str]:
        kdir = str(self.paths.keystone_dir)
        return [
            "/usr/bin/docker", "compose",
            "--project-directory", kdir,
            "-f", f"{kdir}/docker-compose.aiport.yml",
        ]

    @staticmethod
    def _last_line(res: subprocess.CompletedProcess[str], default: str, room: int = 96) -> str:
        said = (res.stderr or "").strip() or (res.stdout or "").strip() or default
        return plain_text(said.splitlines()[-1])[:room]

    # ------------------------------------------------------------------
    # NVMe & Storage Health
    # ------------------------------------------------------------------

    def query_storage_health(self, *, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force and self._nvme_cache is not None and now < self._nvme_cache[1]:
            return self._nvme_cache[0]

        free_gib = 0.0
        total_gib = 0.0
        target = self.paths.keystone_dir if self.paths.keystone_dir.exists() else Path("/")
        with contextlib.suppress(OSError):
            du = shutil.disk_usage(target)
            total_gib = round(du.total / (1024**3), 1)
            free_gib = round(du.free / (1024**3), 1)

        info: dict[str, Any] = {
            "device": "",
            "model": "",
            "firmware": "",
            "passed": None,
            "percentage_used": None,
            "available_spare": None,
            "temp_c": None,
            "power_on_hours": None,
            "media_errors": None,
            "data_written_tb": None,
            "disk_free_gib": free_gib,
            "disk_total_gib": total_gib,
        }

        nvme_sys = Path("/sys/class/nvme/nvme0")
        if nvme_sys.is_dir():
            info["device"] = "/dev/nvme0n1"
            with contextlib.suppress(OSError):
                info["model"] = (nvme_sys / "model").read_text(encoding="utf-8", errors="ignore").strip()
            with contextlib.suppress(OSError):
                info["firmware"] = (nvme_sys / "firmware_rev").read_text(encoding="utf-8", errors="ignore").strip()

        smartctl = shutil.which("smartctl", path=netlib.TOOL_PATH)
        if smartctl and Path("/dev/nvme0n1").exists() and (self._cmd_runner is not None or os.geteuid() == 0):
            res = self.run_cmd([smartctl, "-j", "-a", "/dev/nvme0n1"], timeout=4)
            with contextlib.suppress(ValueError, KeyError, TypeError):
                parsed = json.loads(res.stdout or "{}")
                if parsed.get("model_name"):
                    info["model"] = str(parsed["model_name"]).strip()
                if parsed.get("firmware_version"):
                    info["firmware"] = str(parsed["firmware_version"]).strip()
                if isinstance(parsed.get("smart_status"), dict) and "passed" in parsed["smart_status"]:
                    info["passed"] = bool(parsed["smart_status"]["passed"])
                nvlog = parsed.get("nvme_smart_health_information_log") or {}
                if isinstance(nvlog, dict):
                    if "percentage_used" in nvlog:
                        info["percentage_used"] = int(nvlog["percentage_used"])
                    if "available_spare" in nvlog:
                        info["available_spare"] = int(nvlog["available_spare"])
                    if "temperature" in nvlog:
                        info["temp_c"] = int(nvlog["temperature"])
                    if "power_on_hours" in nvlog:
                        info["power_on_hours"] = int(nvlog["power_on_hours"])
                    if "media_errors" in nvlog:
                        info["media_errors"] = int(nvlog["media_errors"])
                    if "data_units_written" in nvlog:
                        # 1 NVMe Data Unit = 1,000 * 512 bytes = 512,000 bytes
                        info["data_written_tb"] = round(float(nvlog["data_units_written"]) * 512_000 / 1e12, 2)

        self._nvme_cache = (info, now + NVME_CACHE_TTL_S)
        return info

    # ------------------------------------------------------------------
    # Live NOC Monitor Telemetry Snapshot (/api/monitor/status)
    # ------------------------------------------------------------------

    def collect_monitor_snapshot(self) -> dict[str, Any]:
        cpu_pct, max_core_pct = self.cpu_sampler.sample()
        temps = read_hwmon_temps()
        mem_used, mem_total, uptime_s, load = read_mem_uptime_load()
        mem_pct = round((100.0 * mem_used / mem_total), 1) if mem_total > 0 else 0.0

        try:
            env = cfg_lib.read_env_map(self.paths.env_path)
        except Exception:
            env = {}
        meta = cfg_lib.load_appliance_meta(self.paths)
        ks_uuid = env.get("KEYSTONE_VISIBLE_DEVICES", "")

        gpus = query_gpus_structured(ks_uuid)
        ks = fetch_json(KEYSTONE_STATUS_URL)
        extra_urls = read_extra_aiport_urls(self.paths.keystone_dir)
        if ks and extra_urls:
            ks = merge_extra_aiports(ks, [fetch_json(u, timeout=0.45) for u in extra_urls])

        ollama_tags = self._fetch_cached(OLLAMA_TAGS_URL, ttl_s=20.0)
        ollama_ps = self._fetch_cached(OLLAMA_PS_URL, ttl_s=5.0)
        pg_up = tcp_alive(POSTGRES_ADDR)
        whisper_up = tcp_alive(WHISPER_ADDR)
        whisper_ps = self._fetch_cached(WHISPER_PS_URL, ttl_s=5.0, timeout=0.4) if whisper_up else None

        models = collect_models_structured(ks, ollama_tags, ollama_ps, whisper_up=whisper_up, whisper_ps=whisper_ps)
        cameras = collect_cameras_structured(ks)

        _, _, route_ip = cfg_lib.detect_default_route()
        adv_ip = (ks or {}).get("advertiseIp") or env.get("KEYSTONE_DEVICE_ADVERTISE_IP") or route_ip or "unconfigured"
        mtx_summary = mtx_lib.build_mediamtx_status_summary(
            self.paths.keystone_dir,
            cameras=cameras,
            advertise_ip=str(adv_ip),
            ks_mediamtx_info=(ks or {}).get("mediamtx"),
            include_admin_fields=False,
        )
        mtx_by_cid = {
            str(item.get("camera_id") or ""): item
            for item in (mtx_summary.get("cameras") or [])
            if isinstance(item, dict) and item.get("camera_id")
        }
        for cam_obj in cameras:
            cid_norm = mtx_lib.normalize_camera_id(str(cam_obj.get("device_id") or ""))
            cam_obj["mediamtx"] = mtx_by_cid.get(cid_norm)
        ctrl = (ks or {}).get("control") or {}
        aip = (ks or {}).get("aiport") or {}
        sdb = (ks or {}).get("searchDb") or {}

        p_tot = int(aip.get("_portTotal") or 1)
        p_con = int(aip.get("_portConnected") or (1 if aip.get("connected") else 0))
        if p_tot > 1:
            ap_badge = f"{p_con}/{p_tot} OK" if p_con == p_tot else (f"{p_con}/{p_tot} ADPT" if p_con > 0 else f"0/{p_tot} WAIT")
            ap_ok = p_con == p_tot
        else:
            ap_badge = "OK" if aip.get("connected") else "WAIT"
            ap_ok = bool(aip.get("connected"))

        inf = (ks or {}).get("inference") or {}
        lpr = (ks or {}).get("lpr") or {}
        fac = (ks or {}).get("faces") or {}
        enh = (ks or {}).get("enhance") or {}
        stt = (ks or {}).get("stt") or {}
        srch = (ks or {}).get("search") or {}
        pkg = aip.get("packageDetection") or {}
        vad = aip.get("audioVad") or {}
        yam = aip.get("audioClassifier") or {}
        emb_info = (ks or {}).get("embeddings") or {}
        wrk_info = (ks or {}).get("worker") or {}
        vdec = ((((ks or {}).get("acceleration") or {}).get("hardware") or {}).get("videoDecode") or {}).get("backend") or "software"

        gpu_runs = sum(int(v.get("runs") or 0) for v in inf.values() if "CUDA" in str(v.get("provider") or ""))
        all_runs = sum(int(v.get("runs") or 0) for v in inf.values())
        obj_runs = sum(
            int(v.get("runs") or 0)
            for k, v in inf.items()
            if k != "aiport:package" and k.startswith(("aiport:dfine", "aiport:yolox"))
        )
        clip_runs = int((inf.get("clip:vision") or {}).get("runs") or 0)

        cpu_temp = temps.get("coretemp") or temps.get("k10temp") or temps.get("zenpower")
        nvme_temp = temps.get("nvme")
        storage = self.query_storage_health()
        if nvme_temp is None and storage.get("temp_c") is not None:
            nvme_temp = float(storage["temp_c"])

        interrupted_msg = ""
        with contextlib.suppress(Exception):
            ir = cfg_lib.interrupted_network_change(self.paths)
            if ir is not None:
                interrupted_msg = plain_text(ir.headline)

        vis_cfg = (ks or {}).get("vision") or {}
        vis_prov_cur = str(vis_cfg.get("provider") or "")
        vis_url_cur = ""
        with contextlib.suppress(Exception):
            loaded_s = cfg_lib.load_all_settings(self.paths)
            if not vis_prov_cur:
                vis_prov_cur = loaded_s.vision_provider
            vis_url_cur = loaded_s.vision_base_url or ""
        vision_enabled = vis_prov_cur not in ("", "disabled")
        local_privacy = True
        if vis_prov_cur == "openai-compatible" and vis_url_cur:
            low_u = vis_url_cur.lower()
            if not any(tok in low_u for tok in ("127.0.0.1", "localhost", "://10.", "://192.168.", "://172.")):
                local_privacy = False

        online_cams = [c for c in cameras if c["online"]]
        offline_cams = [c for c in cameras if not c["online"]]
        cpu_fallbacks = max(0, all_runs - gpu_runs)
        drv_badge = detect_gpu_driver_badge()

        if not meta.setup_completed:
            verdict = {
                "level": "warn",
                "headline": "Guided setup is ready to finish",
                "detail": "Connect your UniFi Protect Console and confirm your local AI profile.",
                "action_label": "Finish Setup",
                "action_href": "/wizard",
            }
        elif ks is None or not pg_up:
            verdict = {
                "level": "danger",
                "headline": "Local AI runtime is starting or offline",
                "detail": "Keystone or the local PostgreSQL search database is not responding yet.",
                "action_label": "Open System",
                "action_href": "/system",
            }
        elif storage.get("passed") is False or int(storage.get("media_errors") or 0) > 0:
            verdict = {
                "level": "danger",
                "headline": "NVMe storage health needs immediate attention",
                "detail": "SMART diagnostics reported media errors or a health warning. Download a pairing backup now.",
                "action_label": "Inspect Storage",
                "action_href": "/system",
            }
        elif cpu_fallbacks > 0:
            verdict = {
                "level": "warn",
                "headline": "Some AI pipelines fell back to CPU",
                "detail": "Reload AI models to restore 100% NVIDIA CUDA hardware acceleration.",
                "action_label": "Reload AI Models",
                "action_href": "#reload",
            }
        elif not bool(ctrl.get("connected")) and not ap_ok:
            verdict = {
                "level": "warn",
                "headline": "Waiting for UniFi Protect pairing",
                "detail": f"Adopt Virtual AI Key & AI Port in UniFi Protect ({env.get('KEYSTONE_CONTROLLER_IP', '192.168.1.1')}).",
                "action_label": "Protect Settings",
                "action_href": "/config?tab=protect",
            }
        elif offline_cams:
            off_names = ", ".join(c["name"] for c in offline_cams[:2])
            more = f" +{len(offline_cams) - 2} more" if len(offline_cams) > 2 else ""
            verdict = {
                "level": "warn",
                "headline": f"{len(online_cams)} of {len(cameras)} paired cameras streaming · {len(offline_cams)} waiting for video",
                "detail": f"No live video signal from {off_names}{more} in UniFi Protect (auto-retrying).",
                "action_label": "View Offline",
                "action_href": "#filter-offline",
            }
        else:
            cam_phrase = f"{len(online_cams)} paired camera(s) streaming" if cameras else "Ready to pair cameras in UniFi Protect"
            priv_phrase = "zero cloud uploads" if local_privacy else "external Vision API enabled"
            verdict = {
                "level": "ok" if local_privacy else "warn",
                "headline": "All systems healthy · 100% local on-premises AI" if local_privacy else "Systems healthy · External Vision API configured",
                "detail": f"{cam_phrase} on {drv_badge} · {priv_phrase}.",
                "action_label": "",
                "action_href": "",
            }

        return {
            "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "hostname": socket.gethostname(),
            "advertise_ip": plain_text(adv_ip),
            "driver_badge": drv_badge,
            "setup_completed": bool(meta.setup_completed),
            "pin_enabled": bool(meta.pin_enabled),
            "vision_enabled": vision_enabled,
            "local_privacy_verified": local_privacy,
            "verdict": verdict,
            "attention": monitor_attention_structured(cfg_lib.load_reconcile_status(self.paths), time.time()),
            "interrupted_network": interrupted_msg,
            "active_job": self.jobs.active_job(),
            "services": {
                "keystone": ks is not None,
                "postgres": pg_up,
                "whisper": whisper_up,
                "ollama": ollama_tags is not None,
                "mediamtx": bool(mtx_summary.get("healthy")) if mtx_summary.get("enabled") else False,
            },
            "mediamtx": mtx_summary,
            "protect": {
                "console_name": plain_text(str(ctrl.get("consoleName") or "Protect").strip()) or "Protect",
                "protect_version": plain_text(str(ctrl.get("protectVersion") or "?"))[:16],
                "controller_ip": env.get("KEYSTONE_CONTROLLER_IP", "192.168.1.1"),
                "aikey_ok": bool(ctrl.get("connected")),
                "search_db_ok": sdb.get("state") == "connected",
                "search_db_state": plain_text(sdb.get("state") or "waiting"),
                "aiport_ok": ap_ok,
                "aiport_badge": ap_badge,
                "aiport_connected": p_con,
                "aiport_total": p_tot,
            },
            "system": {
                "cpu_name": self.cpu_sampler.short_name,
                "cpu_threads": self.cpu_sampler.threads,
                "cpu_pct": cpu_pct,
                "max_core_pct": max_core_pct,
                "cpu_temp_c": cpu_temp,
                "nvme_temp_c": nvme_temp,
                "mem_used_gib": round(mem_used, 2),
                "mem_total_gib": round(mem_total, 2),
                "mem_free_gib": round(max(0.0, mem_total - mem_used), 2),
                "mem_pct": mem_pct,
                "uptime_s": round(uptime_s, 0),
                "uptime_human": fmt_uptime(uptime_s),
                "load_avg": [round(x, 2) for x in load],
                "storage": storage,
            },
            "gpus": gpus,
            "totals": {
                "keystone_online": ks is not None,
                "gpu_runs": gpu_runs,
                "cpu_runs": max(0, all_runs - gpu_runs),
                "all_runs": all_runs,
                "video_decode": "GPU NVDEC" if vdec == "cuda" else (vdec.upper() if vdec != "software" else "CPU SW"),
                "video_decode_hw": vdec != "software",
                "paired_cameras": len(cameras),
                "aikey_cameras": len((ks or {}).get("cameras") or {}),
                "frames_analyzed": sum(c["analyzed"] for c in cameras),
                "frames_dropped": sum(c["dropped"] for c in cameras),
                "smart_events": int(aip.get("totalSmartEvents") or 0),
                "object_runs": obj_runs,
                "package_scans": int(pkg.get("scansRun") or 0),
                "package_hits": int(pkg.get("totalPackages") or 0),
                "lpr_frames": int(lpr.get("framesScanned") or 0),
                "lpr_plates": int(lpr.get("platesRecognized") or 0),
                "lpr_last_ms": int(lpr.get("lastInferMs") or 0),
                "face_events": int(fac.get("eventsScanned") or 0),
                "face_matches": int(fac.get("facesMatched") or 0),
                "gfpgan_enhanced": int(enh.get("enhanced") or 0),
                "vad_frames": int(vad.get("framesInferred") or 0),
                "yamnet_windows": int(yam.get("windowsInferred") or 0),
                "stt_completed": int(stt.get("transcriptions") or stt.get("completed") or 0),
                "clip_runs": clip_runs,
                "retro_enabled": bool(emb_info.get("retroactiveProcessing")),
                "retro_queued": int(wrk_info.get("retroactiveQueued") or 0) + int(wrk_info.get("retroactiveActive") or 0),
                "retro_completed": int(wrk_info.get("retroactiveCompleted") or 0),
                "search_text_queries": int(srch.get("queriesServed") or 0),
                "search_image_queries": int(srch.get("imageQueriesServed") or 0),
            },
            "models": models,
            "cameras": cameras,
        }

    # ------------------------------------------------------------------
    # Configuration & 4-Step Wizard State + Save Engine
    # ------------------------------------------------------------------

    def load_derived_settings(self) -> tuple[cfg_lib.ApplianceSettings, cfg_lib.NetProbe]:
        s = cfg_lib.load_all_settings(self.paths)
        dev_if, gw_ip, _src_ip = cfg_lib.detect_default_route()
        if not s.network_iface and dev_if:
            s.network_iface = dev_if
        probe = cfg_lib.probe_network(self.paths, s.network_iface)
        cfg_lib.prefill_network(s, probe)
        if not s.setup_completed and s.controller_ip in {"", "192.168.1.1"} and gw_ip:
            s.controller_ip = gw_ip
        return s, probe

    def get_config_payload(self) -> dict[str, Any]:
        s, probe = self.load_derived_settings()
        try:
            env = cfg_lib.read_env_map(self.paths.env_path)
        except Exception:
            env = {}
        ks_uuid = env.get("KEYSTONE_VISIBLE_DEVICES", "")
        gpus = query_gpus_structured(ks_uuid)
        nics = cfg_lib.list_network_interfaces()
        ollama_tags = self._fetch_cached(OLLAMA_TAGS_URL, ttl_s=15.0)
        models_cache = scan_models_cache_fast(self.paths.keystone_dir, ollama_tags)
        usbs = cfg_lib.list_removable_usb_partitions()

        # Redact secret values before sending to browser
        has_ctrl_key = bool(s.controller_api_key)
        has_vis_key = bool(s.vision_api_key)
        d = copy.deepcopy(vars(s))
        d["controller_api_key"] = ""
        d["vision_api_key"] = ""

        nic_names = [n["name"] for n in nics if n.get("name")]
        if s.network_iface and s.network_iface not in nic_names:
            nic_names.insert(0, s.network_iface)
        if not nic_names:
            nic_names = ["eth0"]

        gpu_choices = [{"value": "all", "label": "all (All Visible GPUs)"}]
        for g in gpus:
            if g.get("uuid"):
                gpu_choices.append({
                    "value": g["uuid"],
                    "label": f"GPU{g['index']} {g['name']} ({int(g['vram_total_mib'])} MiB — {g['uuid'][:14]}..)",
                })

        return {
            "settings": d,
            "secrets_configured": {
                "controller_api_key": has_ctrl_key,
                "vision_api_key": has_vis_key,
            },
            "choices": {
                "detector_variants": list(cfg_lib.DETECTOR_VARIANTS),
                "package_variants": list(cfg_lib.PACKAGE_VARIANTS),
                "face_detectors": list(cfg_lib.FACE_DETECTORS),
                "face_recognizers": list(cfg_lib.FACE_RECOGNIZERS),
                "lpr_detectors": list(cfg_lib.LPR_DETECTORS),
                "lpr_ocr_models": list(cfg_lib.LPR_OCR_MODELS),
                "stt_profiles": [{"value": k, "label": lbl} for k, lbl in cfg_lib.STT_PROFILES],
                "vision_providers": list(cfg_lib.VISION_PROVIDERS),
                "search_languages": list(cfg_lib.SEARCH_LANGUAGES),
                "nics": nic_names,
                "gpus": gpu_choices,
            },
            "network_probe": {
                "iface": s.network_iface,
                "drivable": bool(probe.drivable),
                "manager": probe.manager,
                "reason": plain_text(probe.reason),
                "addresses": list(probe.addresses),
                "help_text": netlib.help_text(probe.manager),
                "can_revert": cfg_lib.network_revert_available(self.paths),
            },
            "hardware": {
                "driver_badge": detect_gpu_driver_badge(),
                "gpus": gpus,
                "nics": nics,
                "usbs": usbs,
                "models_cache": models_cache,
            },
        }

    def _merge_form_into_settings(self, data: dict[str, Any]) -> tuple[cfg_lib.ApplianceSettings, cfg_lib.ApplianceSettings, bool]:
        """Merge submitted JSON/form dictionary onto current saved settings while preserving unedited secrets."""
        saved, probe = self.load_derived_settings()
        draft = copy.deepcopy(saved)

        bool_fields = {
            "device_enabled", "aiport_enabled", "aiport_restream_tls", "aiport2_enabled",
            "ssh_enabled", "web_lan_enabled", "restart_on_gpu_loss", "package_enabled",
            "package_clip_verify", "faces_enabled", "enhance_enabled", "lpr_enabled",
            "audio_vad_enabled", "audio_alarms_enabled", "retroactive_processing",
            "interview_portal_enabled",
        }
        int_fields = {"analyze_max_width", "motion_crops", "face_det_size"}
        float_fields = {
            "detect_fps", "confidence_threshold", "face_min_similarity",
            "audio_alarms_threshold", "powerbtn_hold_seconds",
        }
        secret_fields = {"controller_api_key", "vision_api_key"}

        for k, raw_val in data.items():
            if k in secret_fields or not hasattr(draft, k) or k in {"setup_completed", "pin_enabled"}:
                continue
            if k in bool_fields:
                if isinstance(raw_val, bool):
                    setattr(draft, k, raw_val)
                else:
                    setattr(draft, k, str(raw_val).strip().lower() in {"1", "true", "yes", "on"})
            elif k in int_fields:
                if str(raw_val).strip() != "":
                    setattr(draft, k, int(str(raw_val).strip()))
            elif k in float_fields:
                if str(raw_val).strip() != "":
                    setattr(draft, k, float(str(raw_val).strip()))
            else:
                setattr(draft, k, str(raw_val).strip())

        # Secret handling: blank keeps existing key unless clear_<secret> is explicitly requested
        for sk in secret_fields:
            clear_flag = str(data.get(f"clear_{sk}", "")).strip().lower() in {"1", "true", "yes", "on"}
            typed = str(data.get(sk, "")).strip()
            if clear_flag:
                setattr(draft, sk, "")
            elif typed:
                setattr(draft, sk, typed)

        base_net = copy.copy(saved)
        if not base_net.network_iface and draft.network_iface:
            base_net.network_iface = draft.network_iface
            cfg_lib.prefill_network(base_net, cfg_lib.probe_network(self.paths, draft.network_iface), other_card=True)
        net_edited = any(getattr(draft, nm) != getattr(base_net, nm) for nm in cfg_lib.NETWORK_FIELDS)
        if not probe.drivable and draft.network_iface == saved.network_iface:
            # Read-only network backend: keep saved network fields untouched so saving other tabs never fails
            for nm in cfg_lib.NETWORK_FIELDS:
                if nm != "network_iface":
                    setattr(draft, nm, getattr(saved, nm))
            net_edited = False
        return saved, draft, net_edited

    def save_settings_and_reload(
        self,
        data: dict[str, Any],
        *,
        network_action: bool = False,
        wizard_finish: bool = False,
        allow_address_in_use: bool = False,
    ) -> dict[str, Any]:
        """Validate & save configuration immediately, then start a tracked Reload All Models background job."""
        try:
            saved, draft, net_edited = self._merge_form_into_settings(data)
        except ValueError as exc:
            return {"ok": False, "error": f"Invalid numeric value: {exc}"}

        try:
            cur_env = cfg_lib.read_env_map(self.paths.env_path)
        except (OSError, ValueError):
            cur_env = None

        errs = cfg_lib.validate_settings(draft, check_network=net_edited, env=cur_env)
        if errs:
            return {"ok": False, "error": plain_text(errs[0]), "errors": [plain_text(e) for e in errs]}

        new_tty1_pin = str(data.get("wizard_tty1_pin", "")).strip() if wizard_finish else ""
        if new_tty1_pin:
            try:
                cfg_lib.set_admin_pin(cfg_lib.load_appliance_meta(self.paths), new_tty1_pin)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}

        apply_host = wizard_finish or network_action or any(
            getattr(draft, nm) != getattr(saved, nm) for nm in HOST_STEP_FIELDS
        )
        probe = cfg_lib.probe_network(self.paths, draft.network_iface)
        do_net = net_edited or (network_action and probe.drivable)

        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            net_rep = None
            if do_net:
                log(f"Applying network configuration on {draft.network_iface} ({draft.network_mode})...")
                with cfg_lib.hold_signals() as arrived:
                    net_rep = cfg_lib.network_change_report(
                        lambda: cfg_lib.apply_network(self.paths, draft, allow_address_in_use=allow_address_in_use)
                    )
                cfg_lib.replay_signals(arrived)
                for step in net_rep.steps:
                    log(f"  {step}")
                if not net_rep.ok and (net_edited or net_rep.status != "refused"):
                    addr_in_use = cfg_lib.is_address_in_use(net_rep)
                    return (
                        "danger",
                        plain_text(net_rep.headline or "Network change refused"),
                        {"address_in_use": addr_in_use, "net_status": net_rep.status},
                    )

            if new_tty1_pin:
                meta = cfg_lib.load_appliance_meta(self.paths)
                cfg_lib.set_admin_pin(meta, new_tty1_pin)
                cfg_lib.save_appliance_meta(self.paths, meta)
                draft.pin_enabled = True

            draft.setup_completed = True
            log("Writing atomic .env, config.yaml, and appliance.json...")
            cfg_lib.save_all_settings(self.paths, draft, check_network=net_edited)

            host_lines: list[str] = []
            has_warn = bool(net_rep and (net_rep.warnings or net_rep.status == "applied_warn"))
            if apply_host:
                log("Applying hostname & UFW firewall rules...")
                hrep = cfg_lib.apply_host_network_and_firewall(self.paths, draft, network=False)
                hrep.network = net_rep
                has_warn = has_warn or hrep.has_warning
                for ln in hrep.lines():
                    log(f"  {ln}")
                    host_lines.append(plain_text(ln))
            elif net_rep is not None:
                host_lines.extend(plain_text(ln) for ln in net_rep.lines())

            lvl, msg = self._reload_stack_steps(log)
            if lvl == "ok" and has_warn:
                lvl = "warn"
            new_url = ""
            if do_net and draft.network_mode == "static" and "/" in draft.static_ip_cidr:
                new_ip = draft.static_ip_cidr.split("/", 1)[0].strip()
                new_url = f"http://{new_ip}:8090/monitor"
            summary = " | ".join([*host_lines[:2], f"Saved & applied: {msg}"])
            return lvl, summary, {"new_url": new_url, "setup_completed": True}

        try:
            job = self.jobs.start_job(
                "save_config",
                "Save Configuration & Reload AI Stack",
                _worker,
                synchronous=self.synchronous_jobs,
            )
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "job": job}

    # ------------------------------------------------------------------
    # Stack Reload, Model Prefetch, GPU Autoconfig, Audio & Power Actions
    # ------------------------------------------------------------------

    def _reload_stack_steps(self, log: Callable[[str], None]) -> tuple[str, str]:
        kdir = str(self.paths.keystone_dir)
        autoconf = Path("/usr/local/bin/keystone-gpu-autoconfig")
        if not autoconf.is_file():
            cand = Path(__file__).resolve().parent.parent / "bin" / "gpu-autoconfig.py"
            if cand.is_file():
                autoconf = cand
        if autoconf.is_file():
            log("Running keystone-gpu-autoconfig (CDI & GPU topology)...")
            self.run_cmd([sys.executable, str(autoconf), "--keystone-dir", kdir], timeout=30, on_line=log)

        if (self.paths.keystone_dir / "docker-compose.mediamtx.yml").is_file():
            mtx_ctl = Path("/usr/local/lib/keystone-appliance/mediamtx_hub_lib.py")
            if not mtx_ctl.is_file():
                mtx_ctl = Path(__file__).resolve().parent / "mediamtx_hub_lib.py"
            if mtx_ctl.is_file():
                log("Ensuring MediaMTX Video Stream Hub matches configuration...")
                self.run_cmd([sys.executable, str(mtx_ctl), "--keystone-dir", kdir, "sync-service"], timeout=60, on_line=log)

        log("Ensuring PostgreSQL pgvector database is online...")
        self.run_cmd([*self.compose_argv(), "up", "-d", "postgres"], timeout=120, on_line=log)

        ctl_bin = Path("/usr/local/bin/keystone-config-ctl")
        if not ctl_bin.is_file():
            cand = Path(__file__).resolve().parent.parent / "bin" / "keystone-config-ctl.py"
            if cand.is_file():
                ctl_bin = cand
        if ctl_bin.is_file():
            log("Reconciling database admin credentials & Protect access rules...")
            self.run_cmd([sys.executable, str(ctl_bin), "--keystone-dir", kdir, "reconcile"], timeout=120, on_line=log)

        log("Recreating Keystone, Ollama, and Whisper CUDA containers...")
        res = self.run_cmd(
            [*self.compose_argv(), "up", "-d", "--force-recreate", "keystone", "ollama", "whisper"],
            timeout=240,
            on_line=log,
        )
        self.clear_http_cache()
        if res.returncode != 0:
            return "danger", f"RELOAD ERROR: {self._last_line(res, 'docker compose up failed')}"

        try:
            cur_env = cfg_lib.read_env_map(self.paths.env_path)
        except Exception:
            cur_env = {}
        ap2_flag = cur_env.get("KEYSTONE_AIPORT2_ENABLED", "").strip().lower()
        ap2_inproc = cur_env.get("KEYSTONE_AIPORT2_INPROC", "true").strip().lower() not in {"0", "false", "no", "off"}
        if (self.paths.keystone_dir / "docker-compose.aiport.yml").is_file():
            if ap2_flag in {"1", "true", "yes", "on"} and not ap2_inproc:
                log("Starting dedicated 2nd Virtual AI Port container...")
                self.run_cmd(
                    ["/usr/bin/install", "-d", "-m", "0700", "-o", "10001", "-g", "10001", f"{kdir}/state-aiport-2"],
                    timeout=15,
                )
                ap2 = self.run_cmd([*self.aiport_compose_argv(), "up", "-d", "--force-recreate"], timeout=180, on_line=log)
                if ap2.returncode != 0:
                    return "danger", f"2ND AI PORT ERROR: {self._last_line(ap2, 'aiport-2 failed')}"
            elif ap2_flag in {"0", "false", "no", "off"} or (
                ap2_flag in {"1", "true", "yes", "on"} and ap2_inproc and (self.paths.keystone_dir / "state-aiport-2").is_dir()
            ):
                self.run_cmd([*self.aiport_compose_argv(), "down"], timeout=60, on_line=log)

        wbin = Path("/usr/local/bin/keystone-vram-warmup")
        if not wbin.is_file():
            cand = Path(__file__).resolve().parent.parent / "bin" / "vram-warmup.py"
            if cand.is_file():
                wbin = cand
        if wbin.is_file():
            log("Pre-warming GPU VRAM models (Ollama + Whisper + ONNX)...")
            warm = self.run_cmd([sys.executable, str(wbin), "--keystone-dir", kdir], timeout=120, on_line=log)
            if warm.returncode != 0:
                return "warn", "AI models & containers reloaded — VRAM pre-warm did not finish"

        att = monitor_attention_structured(cfg_lib.load_reconcile_status(self.paths), time.time())
        if att and att["level"] in ("danger", "warn"):
            return "warn", f"Reloaded — {att['message']}"
        return "ok", "All AI models & CUDA containers reloaded and pre-warmed in VRAM"

    def start_reload_job(self) -> dict[str, Any]:
        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            lvl, msg = self._reload_stack_steps(log)
            return lvl, msg, {}

        return self.jobs.start_job("reload", "Reload All AI Models & Containers", _worker, synchronous=self.synchronous_jobs)

    def start_network_revert_job(self) -> dict[str, Any]:
        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            running = cfg_lib.load_appliance_meta(self.paths).setup_completed
            log("Reverting last network configuration change...")
            with cfg_lib.hold_signals() as arrived:
                net_rep = cfg_lib.network_change_report(lambda: cfg_lib.revert_network(self.paths))
            cfg_lib.replay_signals(arrived)
            for st in net_rep.steps:
                log(f"  {st}")
            if net_rep.status != "rolled_back":
                return "danger", plain_text(" ".join(net_rep.lines()) or "Network revert failed"), {}
            lvl = "warn" if net_rep.warnings else "ok"
            msg = plain_text(" ".join(net_rep.lines()))
            if running:
                rl_lvl, rl_msg = self._reload_stack_steps(log)
                if rl_lvl != "ok":
                    lvl = rl_lvl
                msg = f"{msg} | {rl_msg}"
            return lvl, msg, {}

        return self.jobs.start_job("network_revert", "Revert Last Network Change", _worker, synchronous=self.synchronous_jobs)

    def start_gpu_autoconfig_job(self) -> dict[str, Any]:
        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            script = Path("/usr/local/bin/keystone-gpu-autoconfig")
            if not script.is_file():
                script = Path(__file__).resolve().parent.parent / "bin" / "gpu-autoconfig.py"
            res = self.run_cmd(
                [sys.executable, str(script), "--keystone-dir", str(self.paths.keystone_dir)],
                timeout=35,
                on_line=log,
            )
            msg = self._last_line(res, "gpu-autoconfig complete" if res.returncode == 0 else f"gpu-autoconfig failed ({res.returncode})")
            return ("ok" if res.returncode == 0 else "danger"), msg, {}

        return self.jobs.start_job("gpu_autoconfig", "GPU Topology & CDI Autoconfig", _worker, synchronous=self.synchronous_jobs)

    def start_model_action_job(self, action: str) -> dict[str, Any]:
        mapping = {
            "onnx": ("Download & SHA-256 Verify All 13 ONNX Models", ["--onnx-only"]),
            "whisper": ("Pre-Download Whisper Large-v3 (+ Turbo)", ["--whisper-only", "--include-turbo"]),
            "qwen9b": ("Pull Ollama qwen3.5:9b (Flagship 12GB+ VLM)", ["--ollama-model", "qwen3.5:9b"]),
            "qwen4b": ("Pull Ollama qwen3.5:4b (Compact 8GB VLM)", ["--ollama-model", "qwen3.5:4b"]),
        }
        if action not in mapping:
            raise ValueError(f"Unknown model action: {action}")
        title, flags = mapping[action]

        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            script = Path("/usr/local/bin/keystone-prefetch-models")
            if not script.is_file():
                script = Path(__file__).resolve().parent.parent / "bin" / "prefetch-models.py"
            res = self.run_cmd(
                [sys.executable, str(script), "--keystone-dir", str(self.paths.keystone_dir), *flags],
                timeout=MODEL_ACTION_TIMEOUT_S,
                on_line=log,
            )
            self.clear_http_cache()
            if res.returncode == 0:
                return "ok", f"Completed: {title}", {}
            return "danger", f"{title} failed (exit {res.returncode}): {self._last_line(res, 'failed')}", {}

        return self.jobs.start_job(f"model_{action}", title, _worker, synchronous=self.synchronous_jobs)

    def start_test_audio_job(self) -> dict[str, Any]:
        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            pbtn = Path("/usr/local/bin/keystone-powerbtn")
            if not pbtn.is_file():
                pbtn = Path(__file__).resolve().parent.parent / "bin" / "keystone-powerbtn.py"
            res = self.run_cmd([sys.executable, str(pbtn), "--test-sound"], timeout=25, on_line=log)
            return ("ok" if res.returncode == 0 else "warn"), "Shutdown chimes & Kokoro-82M neural voice test finished.", {}

        return self.jobs.start_job("test_audio", "Test Shutdown Beeps & Neural Voice", _worker, synchronous=self.synchronous_jobs)

    def schedule_power_action(self, action: str, *, delay_s: float = 0.9) -> dict[str, Any]:
        if action not in ("reboot", "shutdown"):
            raise ValueError(f"Unsupported power action: {action}")
        active = self.jobs.active_job()
        if active and active["status"] == "running":
            raise ValueError(f"Cannot {action} while '{active['title']}' is still running.")

        def _fire() -> subprocess.CompletedProcess[str]:
            if delay_s > 0:
                time.sleep(delay_s)
            if action == "reboot":
                return self.run_cmd(["/usr/bin/systemctl", "reboot"], timeout=15)
            pbtn = Path("/usr/local/bin/keystone-powerbtn")
            if not pbtn.is_file():
                cand = Path(__file__).resolve().parent.parent / "bin" / "keystone-powerbtn.py"
                if cand.is_file():
                    pbtn = cand
            if pbtn.is_file() and self._cmd_runner is None:
                return self.run_cmd([sys.executable, str(pbtn), "--announce-and-poweroff"], timeout=25)
            return self.run_cmd(["/usr/bin/systemctl", "poweroff"], timeout=15)

        if self.synchronous_jobs:
            res = _fire()
            if res.returncode > 0 and "in progress" not in (res.stderr or ""):
                return {"ok": False, "error": self._last_line(res, f"{action} refused")}
            return {"ok": True, "action": action}

        threading.Thread(target=_fire, name=f"keystone-web-{action}", daemon=True).start()
        return {"ok": True, "action": action}

    # ------------------------------------------------------------------
    # Browser & Server USB Identity Backup, Restore & Factory Resets
    # ------------------------------------------------------------------

    def _prune_expired_staged_restores(self) -> None:
        now = time.monotonic()
        expired: list[dict[str, Any]] = []
        with self._restore_lock:
            for tok in [t for t, rec in self._staged_restores.items() if now >= rec["expires"]]:
                expired.append(self._staged_restores.pop(tok))
        for rec in expired:
            with contextlib.suppress(Exception):
                cfg_lib.discard_inspected_identity(self.paths, rec["inspected"])
            if rec.get("upload_dir"):
                shutil.rmtree(rec["upload_dir"], ignore_errors=True)

    def export_identity_backup_bytes(self) -> tuple[str, bytes, list[str]]:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        host = re.sub(r"[^A-Za-z0-9_.-]+", "-", socket.gethostname()).strip("-") or "appliance"
        fname = f"keystone-identity-{host}-{stamp}.tar.zst"
        with TemporaryDirectory(prefix="keystone-web-bkp-") as td:
            arc = Path(td) / fname
            cfg_lib.create_identity_archive(self.paths, arc)
            payload = arc.read_bytes()
        warnings: list[str] = []
        with contextlib.suppress(Exception):
            warnings = [plain_text(w) for w in cfg_lib.identity_backup_warnings(self.paths)]
        return fname, payload, warnings

    def stage_uploaded_identity_archive(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        self._prune_expired_staged_restores()
        if not raw_bytes:
            raise ValueError("Uploaded backup file is empty.")
        if len(raw_bytes) > MAX_IDENTITY_UPLOAD_BYTES:
            raise ValueError("Uploaded file exceeds 2 MiB limit (a Protect identity archive is ~15 KB).")
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename or "identity.tar.zst").name) or "identity.tar.zst"
        if not safe_name.endswith(".tar.zst"):
            safe_name += ".tar.zst"

        up_dir = Path(mkdtemp(prefix="keystone-web-upload-"))
        os.chmod(up_dir, 0o700)
        arc_path = up_dir / safe_name
        arc_path.write_bytes(raw_bytes)
        try:
            inspected = cfg_lib.inspect_identity_archive(self.paths, arc_path)
        except Exception:
            shutil.rmtree(up_dir, ignore_errors=True)
            raise
        shutil.rmtree(up_dir, ignore_errors=True)  # inspect_identity_archive already copied its own private temp copy
        return self._register_staged_restore(inspected)

    def stage_usb_latest_identity(self, usb_path: str = "") -> dict[str, Any]:
        self._prune_expired_staged_restores()
        usbs = cfg_lib.list_removable_usb_partitions()
        if not usbs:
            raise ValueError("No removable USB partition detected on the appliance.")
        chosen = next((u for u in usbs if u["path"] == usb_path), usbs[0])
        inspected = cfg_lib.inspect_latest_identity_on_usb(self.paths, chosen)
        return self._register_staged_restore(inspected)

    def _register_staged_restore(self, inspected: dict[str, Any]) -> dict[str, Any]:
        tok = secrets.token_urlsafe(24)
        with self._restore_lock:
            self._staged_restores[tok] = {
                "inspected": inspected,
                "expires": time.monotonic() + STAGED_RESTORE_TTL_S,
            }
        return {
            "restore_token": tok,
            "archive": plain_text(inspected.get("archive") or "identity.tar.zst"),
            "format": inspected.get("format"),
            "created": plain_text(inspected.get("created") or "not recorded"),
            "source_host": plain_text(inspected.get("source_host") or "not recorded"),
            "controller_ip": plain_text(inspected.get("controller_ip") or "not set"),
            "local_controller_ip": plain_text(inspected.get("local_controller_ip") or "not set"),
            "files": [plain_text(x) for x in (inspected.get("files") or [])],
            "warnings": [plain_text(w) for w in (inspected.get("warnings") or [])],
            "unkept_settings": [plain_text(x) for x in (inspected.get("unkept_settings") or [])],
        }

    def cancel_staged_restore(self, token: str) -> None:
        with self._restore_lock:
            rec = self._staged_restores.pop(token, None)
        if rec is not None:
            with contextlib.suppress(Exception):
                cfg_lib.discard_inspected_identity(self.paths, rec["inspected"])

    def start_apply_staged_restore_job(self, token: str) -> dict[str, Any]:
        self._prune_expired_staged_restores()
        with self._restore_lock:
            rec = self._staged_restores.pop(token, None)
        if rec is None:
            raise ValueError("Staged restore session expired or was already used; please select the backup again.")
        inspected = rec["inspected"]

        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            log(f"Restoring Protect identity archive {plain_text(inspected.get('archive') or '')}...")
            try:
                report = cfg_lib.apply_identity_restore(self.paths, inspected)
            except ValueError as exc:
                return "danger", f"Restore refused: {plain_text(exc)}", {}
            except Exception as exc:
                err_txt = plain_text(exc) or type(exc).__name__
                log(f"Restore error: {err_txt}")
                rl_lvl, rl_msg = self._reload_stack_steps(log)
                return "danger", f"Restore failed: {err_txt} ({rl_msg})", {}

            for ln in cfg_lib.format_identity_restore_report(report):
                log(f"  {ln}")
            rl_lvl, rl_msg = self._reload_stack_steps(log)
            headline = "Identity restored & AI stack reloaded" if rl_lvl == "ok" else f"Identity restored — {rl_msg}"
            return rl_lvl, headline, {"controller_ip": report.get("controller_ip", "")}

        try:
            return self.jobs.start_job("apply_restore", "Restore Protect Identity & Reload", _worker, synchronous=self.synchronous_jobs)
        except ValueError:
            cfg_lib.discard_inspected_identity(self.paths, inspected)
            raise

    def backup_identity_to_server_usb(self, usb_path: str = "") -> dict[str, Any]:
        usbs = cfg_lib.list_removable_usb_partitions()
        if not usbs:
            raise ValueError("No removable USB partition detected on the appliance.")
        chosen = next((u for u in usbs if u["path"] == usb_path), usbs[0])
        dest = cfg_lib.backup_identity_to_usb(self.paths, chosen)
        warnings: list[str] = []
        with contextlib.suppress(Exception):
            warnings = [plain_text(w) for w in cfg_lib.identity_backup_warnings(self.paths)]
        return {"ok": True, "destination": str(dest), "warnings": warnings}

    def start_reset_adoption_job(self) -> dict[str, Any]:
        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            log("Stopping Keystone container before resetting Protect adoption certificates...")
            stop = self.run_cmd([*self.compose_argv(), "stop", "keystone"], timeout=60, on_line=log)
            if stop.returncode != 0:
                return "danger", "Reset aborted: could not stop Keystone container.", {}
            failure = ""
            bkp: Path | None = None
            try:
                bkp = cfg_lib.factory_reset_adoption_identity(self.paths, stop_keystone=False)
            except Exception as exc:  # noqa: BLE001
                failure = plain_text(exc) or type(exc).__name__
                log(f"Adoption reset error: {failure}")
            rl_lvl, rl_msg = self._reload_stack_steps(log)
            if failure:
                return "danger", f"Adoption reset failed: {failure}", {}
            saved = f"rollback saved: {bkp.name}" if bkp is not None else "no prior certs on disk"
            return rl_lvl, f"Protect adoption identity reset & reloaded ({saved})", {}

        return self.jobs.start_job("reset_adoption", "Factory-Reset Protect Adoption Identity", _worker, synchronous=self.synchronous_jobs)

    def execute_in_portal_factory_reset(
        self,
        *,
        on_interview_store_wiped: Callable[[], None],
        keep_network: bool = False,
    ) -> dict[str, Any]:
        """Full Factory Default Reset executed safely from inside the running :8090 portal process."""
        def _worker(log: Callable[[str], None]) -> tuple[str, str, dict[str, Any]]:
            log("Stopping Keystone & PostgreSQL containers...")
            stop = self.run_cmd([*self.compose_argv(), "stop", "keystone", "postgres"], timeout=60, on_line=log)
            if stop.returncode != 0:
                return "danger", "Factory reset aborted: could not stop Keystone/PostgreSQL containers.", {}
            self.run_cmd(["/usr/bin/docker", "rm", "-f", "keystone", "keystone-postgres"], timeout=30, on_line=log)
            if (self.paths.keystone_dir / "docker-compose.aiport.yml").is_file():
                self.run_cmd([*self.aiport_compose_argv(), "down"], timeout=60, on_line=log)

            log("Wiping all previous deployment certs, database, transcripts, rollbacks, PIN & settings...")
            report = cfg_lib.factory_reset_full_deployment(
                self.paths,
                stop_services=False,
                stop_interview_service=False,
                reset_network=not keep_network,
            )
            on_interview_store_wiped()
            for ln in cfg_lib.format_factory_reset_report(report):
                log(f"  {ln}")

            log("Re-initializing fresh PostgreSQL database & clean Keystone containers...")
            rl_lvl, rl_msg = self._reload_stack_steps(log)
            return rl_lvl, f"Factory default reset complete — {rl_msg}", {"redirect": "/setup-pin"}

        return self.jobs.start_job(
            "factory_reset",
            "Reset Appliance to Factory Default (New Deployment)",
            _worker,
            synchronous=self.synchronous_jobs,
        )

    # ------------------------------------------------------------------
    # Live Logs & Diagnostics Collector (/api/logs)
    # ------------------------------------------------------------------

    def collect_logs(self, source: str = "keystone", lines: int = 120) -> dict[str, Any]:
        n = max(20, min(300, int(lines)))
        containers = {
            "keystone": ("Keystone Container Logs", "keystone"),
            "mediamtx": ("MediaMTX Video Stream Hub Container Logs", "keystone-mediamtx"),
            "whisper": ("Whisper CUDA STT Container Logs", "keystone-whisper"),
            "ollama": ("Ollama Vision-LLM Container Logs", "keystone-ollama"),
            "postgres": ("PostgreSQL pgvector Container Logs", "keystone-postgres"),
        }
        if source in containers:
            title, cname = containers[source]
            res = self.run_cmd(["/usr/bin/docker", "logs", "--tail", str(n), cname], timeout=10)
            combined = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()
            return {"ok": True, "source": source, "title": title, "lines": [plain_text(x) for x in combined[-n:]]}

        if source == "nvdriver":
            res = self.run_cmd(["/usr/bin/journalctl", "-k", "--no-pager", "-n", str(max(200, n * 2))], timeout=10)
            raw = (res.stdout or res.stderr or "").splitlines()
            filt = [ln for ln in raw if any(t in ln.lower() for t in ("nvidia", "nvdriver", "pci 0000:", "gsp"))] or raw[-n:]
            return {
                "ok": True,
                "source": source,
                "title": "Kernel nvdriver (nvidia_rs) & PCIe Logs",
                "lines": [plain_text(x) for x in filt[-n:]],
            }

        if source == "service":
            res = self.run_cmd(
                [
                    "/usr/bin/journalctl",
                    "-u", "keystone.service",
                    "-u", "keystone-mediamtx.service",
                    "-u", "keystone-interview.service",
                    "--no-pager",
                    "-n", str(n),
                ],
                timeout=10,
            )
            raw = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()
            return {"ok": True, "source": source, "title": "Systemd Service Logs (keystone & web portal)", "lines": [plain_text(x) for x in raw[-n:]]}

        if source == "nvme":
            smartctl = shutil.which("smartctl", path=netlib.TOOL_PATH)
            if smartctl and Path("/dev/nvme0n1").exists():
                res = self.run_cmd([smartctl, "-a", "/dev/nvme0n1"], timeout=8)
                raw = ((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()
                return {"ok": True, "source": source, "title": "NVMe SSD SMART Health Report (/dev/nvme0n1)", "lines": [plain_text(x) for x in raw[-n:]]}
            st = self.query_storage_health(force=True)
            return {"ok": True, "source": source, "title": "Storage Health Summary", "lines": json.dumps(st, indent=2).splitlines()}

        raise ValueError(f"Unknown log source: {source}")

    def probe_protect(self, controller_ip: str) -> dict[str, Any]:
        ip = (controller_ip or "").strip()
        if not ip:
            return {"ok": False, "https_443": False, "ucp4_7442": False, "summary": "Enter a UniFi Protect IPv4 address first."}
        res = cfg_lib.probe_protect_controller(ip, timeout=1.5)
        return {
            "ok": bool(res.get("ok")),
            "https_443": bool(res.get("https_443")),
            "ucp4_7442": bool(res.get("ucp4_7442")),
            "fingerprint": plain_text(res.get("fingerprint") or ""),
            "summary": plain_text(res.get("summary") or ""),
        }

    def get_mediamtx_state(
        self,
        *,
        include_admin_fields: bool = True,
        fallback_rooms: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        try:
            env = cfg_lib.read_env_map(self.paths.env_path)
        except Exception:
            env = {}
        ks = fetch_json(KEYSTONE_STATUS_URL, timeout=0.55)
        extra_urls = read_extra_aiport_urls(self.paths.keystone_dir)
        if ks and extra_urls:
            ks = merge_extra_aiports(ks, [fetch_json(u, timeout=0.4) for u in extra_urls])
        cameras = collect_cameras_structured(ks)
        seen_cids = {mtx_lib.normalize_camera_id(str(c.get("device_id") or "")) for c in cameras}
        for rm in fallback_rooms or []:
            rcid = mtx_lib.normalize_camera_id(str(rm.get("camera_id") or ""))
            if rcid != "UNKNOWN" and rcid not in seen_cids:
                seen_cids.add(rcid)
                cameras.append({
                    "device_id": rcid,
                    "name": plain_text(rm.get("room_name") or rcid),
                    "online": False,
                    "stream": "",
                })
        _, _, route_ip = cfg_lib.detect_default_route()
        adv_ip = (ks or {}).get("advertiseIp") or env.get("KEYSTONE_DEVICE_ADVERTISE_IP") or route_ip or "127.0.0.1"
        return mtx_lib.build_mediamtx_status_summary(
            self.paths.keystone_dir,
            cameras=cameras,
            advertise_ip=str(adv_ip),
            ks_mediamtx_info=(ks or {}).get("mediamtx"),
            include_admin_fields=include_admin_fields,
        )

    def save_mediamtx_state(
        self,
        payload: dict[str, Any],
        *,
        fallback_rooms: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        try:
            env = cfg_lib.read_env_map(self.paths.env_path)
        except Exception:
            env = {}
        _, _, route_ip = cfg_lib.detect_default_route()
        local_hosts = {
            h for h in (
                env.get("KEYSTONE_DEVICE_ADVERTISE_IP", ""),
                env.get("KEYSTONE_AIPORT_IP", ""),
                route_ip or "",
                socket.gethostname(),
            )
            if h
        }
        prev_cfg = mtx_lib.load_mediamtx_config(self.paths.keystone_dir)
        new_cfg, needs_restart = mtx_lib.save_mediamtx_config(
            self.paths.keystone_dir,
            payload,
            local_hosts=local_hosts,
        )

        mtx_ctl = Path("/usr/local/lib/keystone-appliance/mediamtx_hub_lib.py")
        if not mtx_ctl.is_file():
            mtx_ctl = Path(__file__).resolve().parent / "mediamtx_hub_lib.py"

        ufw_note = "ufw skipped"
        if self._cmd_runner is None and os.geteuid() == 0:
            ufw_note = mtx_lib.sync_mediamtx_ufw(self.paths.keystone_dir, prev_cfg=prev_cfg)
        elif mtx_ctl.is_file():
            fw_res = self.run_cmd([sys.executable, str(mtx_ctl), "--keystone-dir", str(self.paths.keystone_dir), "sync-firewall"], timeout=25)
            ufw_note = self._last_line(fw_res, "ufw synced")

        client = mtx_lib.MediaMtxClient(api_port=int(new_cfg["api_port"]), rtsp_port=int(new_cfg["rtsp_port"]), timeout=0.8)
        svc_action = "hot_reconciled"
        if (self.paths.keystone_dir / "docker-compose.mediamtx.yml").is_file() and (
            needs_restart or (new_cfg["enabled"] and not client.tcp_ready()) or (not new_cfg["enabled"])
        ):
            svc_argv = [
                sys.executable,
                str(mtx_ctl),
                "--keystone-dir",
                str(self.paths.keystone_dir),
                "sync-service",
                *(["--force-recreate"] if needs_restart else []),
            ]
            sres = self.run_cmd(svc_argv, timeout=90)
            svc_action = "recreated" if needs_restart else ("stopped" if not new_cfg["enabled"] else "started")
            if sres.returncode != 0 and self._cmd_runner is None:
                raise ValueError(f"MediaMTX container update failed: {self._last_line(sres, 'docker compose failed')}")

        ks = fetch_json(KEYSTONE_STATUS_URL, timeout=0.55)
        cameras = collect_cameras_structured(ks)
        seen_cids = {mtx_lib.normalize_camera_id(str(c.get("device_id") or "")) for c in cameras}
        for rm in fallback_rooms or []:
            rcid = mtx_lib.normalize_camera_id(str(rm.get("camera_id") or ""))
            if rcid != "UNKNOWN" and rcid not in seen_cids:
                seen_cids.add(rcid)
                cameras.append({"device_id": rcid, "name": plain_text(rm.get("room_name") or rcid), "online": False, "stream": ""})

        reconciled = mtx_lib.hot_reconcile_mediamtx_from_existing(
            self.paths.keystone_dir,
            cameras=cameras,
            prev_cfg=prev_cfg,
        )
        updated_state = self.get_mediamtx_state(include_admin_fields=True, fallback_rooms=fallback_rooms)
        msg = (
            "MediaMTX Video Stream Hub disabled."
            if not new_cfg["enabled"]
            else (
                "Saved & restarted MediaMTX listener ports/authentication (0s GPU AI downtime)."
                if needs_restart
                else "Saved & hot-updated MediaMTX video stream endpoints live (0s downtime)."
            )
        )
        return {
            "ok": True,
            "restarted": bool(needs_restart),
            "service_action": svc_action,
            "firewall": ufw_note,
            "reconciled": reconciled,
            "message": msg,
            "mediamtx": updated_state,
        }

    def set_or_clear_tty1_pin(self, action: str, pin: str = "") -> dict[str, Any]:
        meta = cfg_lib.load_appliance_meta(self.paths)
        if action == "clear":
            cfg_lib.clear_admin_pin(meta)
            cfg_lib.save_appliance_meta(self.paths, meta)
            return {"ok": True, "pin_enabled": False, "message": "Physical tty1 Admin PIN lock disabled."}
        if action == "set":
            cfg_lib.set_admin_pin(meta, (pin or "").strip())
            cfg_lib.save_appliance_meta(self.paths, meta)
            return {"ok": True, "pin_enabled": True, "message": "Physical tty1 Admin PIN enabled & saved."}
        raise ValueError(f"Unknown tty1 PIN action: {action}")


# ======================================================================
# Apple HIG x Ubiquiti UniFi OS Offline Design System & View Renderers
# ======================================================================

APPLE_UNIFI_SVG_SPRITE = """
<svg xmlns="http://www.w3.org/2000/svg" style="display:none" aria-hidden="true">
  <symbol id="ico-home" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <rect x="3" y="3" width="8" height="8" rx="2"/><rect x="13" y="3" width="8" height="5" rx="2"/>
    <rect x="13" y="10" width="8" height="11" rx="2"/><rect x="3" y="13" width="8" height="8" rx="2"/>
  </symbol>
  <symbol id="ico-cameras" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <path d="M15 10l4.553-2.276A1 1 0 0 1 21 8.618v6.764a1 1 0 0 1-1.447.894L15 14v-4z"/>
    <rect x="3" y="6" width="12" height="12" rx="2.5"/>
  </symbol>
  <symbol id="ico-reports" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <path d="M14 2H7a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7z"/>
    <path d="M14 2v5h5"/><path d="M9 13h6"/><path d="M9 17h6"/><path d="M9 9h2"/>
  </symbol>
  <symbol id="ico-system" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <rect x="5" y="5" width="14" height="14" rx="2.5"/><rect x="9" y="9" width="6" height="6" rx="1"/>
    <path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>
  </symbol>
  <symbol id="ico-settings" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="12" cy="12" r="3.2"/>
    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.08a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>
  </symbol>
  <symbol id="ico-search" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="11" cy="11" r="7.5"/><path d="M20.5 20.5l-4.2-4.2"/>
  </symbol>
  <symbol id="ico-shield" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <path d="M12 2.5l7.5 3.2v5.8c0 5.1-3.3 8.9-7.5 10.3-4.2-1.4-7.5-5.2-7.5-10.3V5.7L12 2.5z"/>
    <path d="M8.8 12.2l2.2 2.2 4.4-4.5"/>
  </symbol>
  <symbol id="ico-alert" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
    <path d="M12 9v4"/><path d="M12 17h.01"/>
  </symbol>
  <symbol id="ico-more" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="5" cy="12" r="1.5"/><circle cx="12" cy="12" r="1.5"/><circle cx="19" cy="12" r="1.5"/>
  </symbol>
  <symbol id="ico-lock" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>
  </symbol>
  <symbol id="ico-power" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <path d="M12 3v9"/><path d="M18.36 6.64a9 9 0 1 1-12.73 0"/>
  </symbol>
  <symbol id="ico-refresh" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <path d="M21 12a9 9 0 1 1-2.64-6.36L21 8"/><path d="M21 3v5h-5"/>
  </symbol>
  <symbol id="ico-logout" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><path d="M16 17l5-5-5-5"/><path d="M21 12H9"/>
  </symbol>
  <symbol id="ico-close" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">
    <path d="M18 6L6 18M6 6l12 12"/>
  </symbol>
  <symbol id="ico-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
    <path d="M20 6L9 17l-5-5"/>
  </symbol>
</svg>
"""

CONSOLE_EXTRA_CSS = """
  /* Apple HIG x Ubiquiti UniFi OS Adaptive Token System (WCAG AA >= 4.5:1 Verified) */
  :root, html[data-theme="light"] {
    color-scheme: light;
    --bg: #f5f5f7;
    --surface: #ffffff;
    --surface-2: #f2f4f8;
    --surface-3: #e6eaf2;
    --glass: rgba(255, 255, 255, 0.82);
    --bar-solid: rgba(255, 255, 255, 0.96);
    --rail-bg: rgba(255, 255, 255, 0.86);
    --seg-thumb: #ffffff;
    --line: rgba(15, 23, 42, 0.09);
    --line-strong: rgba(15, 23, 42, 0.17);
    --ink: #1d1d1f;
    --text: #1d1d1f;
    --muted: #525257;
    --text-2: #525257;
    --text-3: #636368;
    --card: #ffffff;
    --brand: #0062e0;
    --brand-hover: #0051bd;
    --accent: #0059cc;
    --accent-tag-ink: #004eb3;
    --accent-fill: #0062e0;
    --accent-soft: rgba(0, 98, 224, 0.10);
    --purple-ink: #5b21b6;
    --purple-bg: rgba(109, 40, 217, 0.12);
    --ok: #11692b;
    --ok-bg: rgba(52, 199, 89, 0.14);
    --ok-ink: #0f5f26;
    --warn: #945600;
    --warn-bg: rgba(255, 159, 10, 0.15);
    --danger: #c9252d;
    --err-bg: rgba(255, 59, 48, 0.13);
    --err-ink: #b4232a;
    --dot-ok: #34c759;
    --dot-warn: #ff9f0a;
    --dot-danger: #ff3b30;
    --dot-idle: #8e8e93;
    --shadow-1: 0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03);
    --shadow-2: 0 20px 52px rgba(15, 23, 42, 0.20);
    --r-ctl: 9px;
    --r-card: 14px;
    --r-sheet: 18px;
    --ease: cubic-bezier(0.32, 0.72, 0, 1);
  }

  html[data-theme="dark"] {
    color-scheme: dark;
    --bg: #0b0e14;
    --surface: #131822;
    --surface-2: #1b2230;
    --surface-3: #263044;
    --glass: rgba(19, 24, 34, 0.84);
    --bar-solid: rgba(18, 23, 33, 0.97);
    --rail-bg: rgba(14, 18, 26, 0.92);
    --seg-thumb: #2a344a;
    --line: rgba(255, 255, 255, 0.09);
    --line-strong: rgba(255, 255, 255, 0.19);
    --ink: #f5f5f7;
    --text: #f5f5f7;
    --muted: #a6afc0;
    --text-2: #a6afc0;
    --text-3: #969dab;
    --card: #131822;
    --brand: #0062e0;
    --brand-hover: #2984ff;
    --accent: #5ca4ff;
    --accent-tag-ink: #7ab8ff;
    --accent-fill: #0062e0;
    --accent-soft: rgba(71, 151, 255, 0.16);
    --purple-ink: #d8b4fe;
    --purple-bg: rgba(192, 132, 252, 0.16);
    --ok: #30d158;
    --ok-bg: rgba(48, 209, 88, 0.16);
    --ok-ink: #4ae06e;
    --warn: #ffb340;
    --warn-bg: rgba(255, 179, 64, 0.16);
    --danger: #ff6961;
    --err-bg: rgba(255, 105, 97, 0.16);
    --err-ink: #ff827b;
    --shadow-1: 0 1px 2px rgba(0, 0, 0, 0.35);
    --shadow-2: 0 22px 60px rgba(0, 0, 0, 0.68);
  }

  @media (prefers-color-scheme: dark) {
    html[data-theme="auto"] {
      color-scheme: dark;
      --bg: #0b0e14;
      --surface: #131822;
      --surface-2: #1b2230;
      --surface-3: #263044;
      --glass: rgba(19, 24, 34, 0.84);
      --bar-solid: rgba(18, 23, 33, 0.97);
      --rail-bg: rgba(14, 18, 26, 0.92);
      --seg-thumb: #2a344a;
      --line: rgba(255, 255, 255, 0.09);
      --line-strong: rgba(255, 255, 255, 0.19);
      --ink: #f5f5f7;
      --text: #f5f5f7;
      --muted: #a6afc0;
      --text-2: #a6afc0;
      --text-3: #969dab;
      --card: #131822;
      --brand: #0062e0;
      --brand-hover: #2984ff;
      --accent: #5ca4ff;
      --accent-tag-ink: #7ab8ff;
      --accent-fill: #0062e0;
      --accent-soft: rgba(71, 151, 255, 0.16);
      --purple-ink: #d8b4fe;
      --purple-bg: rgba(192, 132, 252, 0.16);
      --ok: #30d158;
      --ok-bg: rgba(48, 209, 88, 0.16);
      --ok-ink: #4ae06e;
      --warn: #ffb340;
      --warn-bg: rgba(255, 179, 64, 0.16);
      --danger: #ff6961;
      --err-bg: rgba(255, 105, 97, 0.16);
      --err-ink: #ff827b;
      --shadow-1: 0 1px 2px rgba(0, 0, 0, 0.35);
      --shadow-2: 0 22px 60px rgba(0, 0, 0, 0.68);
    }
  }

  body {
    background: var(--bg);
    color: var(--text);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "SF Pro Text", "SF Pro Display", system-ui, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
  }

  .ico { width: 19px; height: 19px; flex-shrink: 0; vertical-align: middle; }
  .ico.sm { width: 15px; height: 15px; }
  .ico.lg { width: 22px; height: 22px; }
  .num { font-variant-numeric: tabular-nums; }
  .mobile-only { display: none !important; }

  /* Keyboard Focus Ring Across All Interactive Elements */
  a:focus-visible, button:focus-visible, summary:focus-visible,
  input[type=checkbox]:focus-visible, #ks-global-search-input:focus-visible,
  tr.clickable-row:focus-visible, .tl-node.clickable:focus-visible, .preset-card:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }

  mark.ks-hl {
    background: rgba(255, 196, 0, 0.28);
    color: inherit;
    padding: 0 2px;
    border-radius: 3px;
    font-weight: 600;
  }

  /* UniFi OS App Shell: Fixed Left Icon Rail + Frosted Top Context Bar */
  .unifi-app { display: flex; min-height: 100vh; }
  .unifi-rail {
    position: fixed; top: 0; bottom: 0; left: 0; width: 76px; z-index: 60;
    background: var(--rail-bg); border-right: 1px solid var(--line);
    backdrop-filter: saturate(180%) blur(20px); -webkit-backdrop-filter: saturate(180%) blur(20px);
    display: flex; flex-direction: column; align-items: center; justify-content: space-between;
    padding: 12px 8px;
  }
  .rail-brand {
    width: 42px; height: 42px; border-radius: 12px;
    background: linear-gradient(145deg, #006fff, #004bb5);
    color: #fff; display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 16px; letter-spacing: -0.03em;
    box-shadow: 0 4px 12px rgba(0, 111, 255, 0.28); text-decoration: none; margin-bottom: 10px;
  }
  .rail-group { display: flex; flex-direction: column; gap: 6px; width: 100%; align-items: center; }
  .rail-item {
    position: relative; width: 60px; min-height: 52px; border-radius: 11px;
    color: var(--text-2); text-decoration: none; border: 0; background: transparent;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px;
    font-size: 10.5px; font-weight: 600; cursor: pointer; transition: background 0.14s var(--ease), color 0.14s var(--ease);
    padding: 6px 2px;
  }
  .rail-item:hover { background: var(--surface-2); color: var(--text); }
  .rail-item.active { background: var(--accent-soft); color: var(--accent); }
  .rail-item.active::before {
    content: ""; position: absolute; left: -8px; top: 14px; bottom: 14px; width: 3.5px;
    background: var(--accent); border-radius: 0 4px 4px 0;
  }

  .unifi-stage { flex: 1; margin-left: 76px; min-width: 0; display: flex; flex-direction: column; }
  .unifi-topbar {
    position: sticky; top: 0; z-index: 50; min-height: 56px;
    background: var(--glass); border-bottom: 1px solid var(--line);
    backdrop-filter: saturate(180%) blur(20px); -webkit-backdrop-filter: saturate(180%) blur(20px);
    padding: 8px 24px; display: flex; align-items: center; justify-content: space-between; gap: 14px;
  }
  .topbar-left { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .page-heading { font-size: 17px; font-weight: 600; letter-spacing: -0.01em; color: var(--text); margin: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .topbar-right { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }

  .search-pill {
    display: inline-flex; align-items: center; gap: 8px; height: 36px; padding: 0 12px;
    border-radius: 999px; border: 1px solid var(--line); background: var(--surface-2);
    color: var(--text-2); font-size: 12.5px; font-weight: 500; cursor: pointer; min-width: 230px;
    transition: border-color 0.14s, background 0.14s;
  }
  .search-pill:hover { border-color: var(--accent); color: var(--text); background: var(--surface); }
  .kbd-hint {
    margin-left: auto; font-size: 11px; font-weight: 600; padding: 1px 6px;
    border-radius: 5px; background: var(--surface); border: 1px solid var(--line); color: var(--text-3);
  }

  .trust-pill {
    display: inline-flex; align-items: center; gap: 6px; height: 30px; padding: 0 11px;
    border-radius: 999px; font-size: 12px; font-weight: 600; white-space: nowrap;
    background: var(--ok-bg); color: var(--ok); border: 1px solid rgba(52, 199, 89, 0.25);
  }
  .trust-pill.warn { background: var(--warn-bg); color: var(--warn); border-color: rgba(255, 159, 10, 0.30); }

  .theme-seg {
    display: inline-flex; background: var(--surface-2); border: 1px solid var(--line);
    border-radius: 999px; padding: 2px; gap: 1px;
  }
  .theme-btn {
    border: 1px solid transparent; background: transparent; color: var(--text-2); font-size: 11.5px; font-weight: 600;
    padding: 4px 10px; border-radius: 999px; cursor: pointer;
  }
  .theme-btn.active {
    background: var(--seg-thumb); color: var(--text); border-color: var(--line); box-shadow: var(--shadow-1);
  }

  .wrap { max-width: 1280px; width: 100%; margin: 20px auto; padding: 0 24px 72px; }
  .wrap.wide { max-width: 1420px; }

  /* Onboarding Full-Screen Apple Glass Shell */
  .onboard-bg {
    min-height: 100vh; display: flex; flex-direction: column; align-items: center; justify-content: center;
    padding: 28px 18px;
    background:
      radial-gradient(650px circle at 15% 15%, rgba(0, 111, 255, 0.10), transparent 65%),
      radial-gradient(600px circle at 85% 80%, rgba(52, 199, 89, 0.08), transparent 65%),
      var(--bg);
  }
  .onboard-wrap { width: 100%; max-width: 820px; }
  .onboard-wrap.narrow { max-width: 460px; }
  .preflight-list {
    display: flex; flex-direction: column; gap: 10px; padding: 14px 16px; border-radius: 12px;
    background: var(--surface-2); border: 1px solid var(--line); margin-bottom: 18px;
  }
  .preflight-item { display: flex; align-items: flex-start; gap: 10px; font-size: 13px; }
  .preflight-check {
    width: 22px; height: 22px; border-radius: 50%; background: var(--ok-bg); color: var(--ok);
    display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0; margin-top: 1px;
  }

  /* Cards, Controls & Surfaces (Uniform 38px Control Rhythm) */
  .card {
    background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card);
    padding: 18px 20px; margin-bottom: 16px; box-shadow: var(--shadow-1);
  }
  .card.subtle { background: var(--surface-2); box-shadow: none; }
  .card h2 { margin: 0 0 8px; font-size: 17px; font-weight: 600; letter-spacing: -0.01em; color: var(--text); }
  .card h3 { margin: 0 0 8px; font-size: 14.5px; font-weight: 600; color: var(--text); }
  .muted { color: var(--text-2); font-size: 12.5px; }
  code {
    background: var(--surface-2); color: var(--text); border: 1px solid var(--line);
    padding: 1px 6px; border-radius: 5px; font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  input[type=text], input[type=password], input[type=date], input[type=time], input[type=datetime-local], input[type=number], select, textarea {
    min-height: 38px; padding: 7px 11px; border: 1px solid var(--line-strong); border-radius: var(--r-ctl);
    font: inherit; background: var(--surface); color: var(--text); transition: border-color 0.14s, box-shadow 0.14s;
  }
  input:focus, select:focus, textarea:focus {
    outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft);
  }
  .field label { color: var(--text-2); font-size: 12.5px; font-weight: 600; }

  .btn {
    background: var(--accent-fill); color: #fff; border: 1px solid transparent; border-radius: var(--r-ctl);
    padding: 7px 14px; min-height: 38px; font-weight: 600; font-size: 13px; cursor: pointer;
    text-decoration: none; display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    transition: filter 0.12s, background 0.12s, transform 0.08s; white-space: nowrap;
  }
  .btn:hover { filter: brightness(1.07); }
  .btn.sec { background: var(--surface-2); color: var(--text); border-color: var(--line-strong); }
  .btn.sec:hover { background: var(--surface-3); filter: none; }
  .btn.green { background: #167933; color: #fff; }
  .btn.amber { background: #b45309; color: #fff; }
  .btn.danger { background: #c9252d; color: #fff; }
  .btn.sm { min-height: 32px; padding: 4px 10px; font-size: 12px; border-radius: 7px; }
  .btn:disabled { opacity: 0.50; cursor: not-allowed; }
  .btn-ghost {
    background: transparent; border: 1px solid var(--line-strong); color: var(--text-2);
    border-radius: var(--r-ctl); padding: 6px 12px; min-height: 36px; cursor: pointer; font-size: 12.5px; font-weight: 600;
    display: inline-flex; align-items: center; gap: 6px; text-decoration: none; white-space: nowrap;
  }
  .btn-ghost:hover { background: var(--surface-2); color: var(--text); }
  .btn-ghost.warn-hover:hover { border-color: var(--warn); color: var(--warn); background: var(--warn-bg); }
  .btn-ghost.danger-hover:hover { border-color: var(--danger); color: var(--danger); background: var(--err-bg); }

  .pills { display: inline-flex; border: 1px solid var(--line); border-radius: 9px; overflow: hidden; background: var(--surface-2); padding: 2px; gap: 2px; }
  .pill { padding: 6px 12px; border-radius: 7px; text-decoration: none; color: var(--text-2); background: transparent; font-weight: 600; font-size: 12.5px; border: 1px solid transparent; cursor: pointer; white-space: nowrap; }
  .pill:hover { color: var(--text); }
  .pill.active { background: var(--seg-thumb); color: var(--accent); border-color: var(--line); box-shadow: var(--shadow-1); }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { border-bottom: 1px solid var(--line); padding: 10px 11px; text-align: left; vertical-align: middle; }
  th { background: var(--surface-2); font-weight: 600; color: var(--text-2); font-size: 12px; }
  tr.clickable-row { cursor: pointer; transition: background 0.12s; }
  tr.clickable-row:hover { background: var(--surface-2); }

  .alert { padding: 11px 15px; border-radius: 11px; margin-bottom: 14px; font-weight: 500; font-size: 13.5px; }
  .alert.ok { background: var(--ok-bg); color: var(--ok); border: 1px solid rgba(52, 199, 89, 0.28); }
  .alert.warn { background: var(--warn-bg); color: var(--warn); border: 1px solid rgba(255, 159, 10, 0.30); }
  .alert.err { background: var(--err-bg); color: var(--err-ink); border: 1px solid rgba(255, 59, 48, 0.30); }
  .alert.info { background: var(--accent-soft); color: var(--accent); border: 1px solid rgba(0, 111, 255, 0.24); }

  /* Status Dots & Badges */
  .sdot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex-shrink: 0; background: var(--dot-idle); }
  .sdot.ok { background: var(--dot-ok); box-shadow: 0 0 0 3px rgba(52, 199, 89, 0.18); }
  .sdot.warn { background: var(--dot-warn); box-shadow: 0 0 0 3px rgba(255, 159, 10, 0.18); }
  .sdot.danger { background: var(--dot-danger); box-shadow: 0 0 0 3px rgba(255, 59, 48, 0.18); }

  .badge {
    display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600; white-space: nowrap;
  }
  .badge.ok { background: var(--ok-bg); color: var(--ok); }
  .badge.warn { background: var(--warn-bg); color: var(--warn); }
  .badge.danger { background: var(--err-bg); color: var(--err-ink); }
  .badge.info { background: var(--accent-soft); color: var(--accent-tag-ink); }
  .badge.ollama { background: var(--purple-bg); color: var(--purple-ink); }
  .badge.muted { background: var(--surface-2); color: var(--text-2); border: 1px solid var(--line); }

  .tag { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; margin: 1px 4px 1px 0; }
  .tag.on { background: var(--accent-soft); color: var(--accent-tag-ink); }
  .tag.speech { background: var(--ok-bg); color: var(--ok); }
  .tag.off { background: var(--surface-2); color: var(--text-2); }
  .tag.party { background: var(--purple-bg); color: var(--purple-ink); }

  /* Verdict Banner & 4 Hero Cards */
  .verdict-card {
    display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    padding: 15px 20px; border-radius: var(--r-card); background: var(--surface);
    border: 1px solid var(--line); box-shadow: var(--shadow-1); margin-bottom: 16px;
  }
  .verdict-left { display: flex; align-items: center; gap: 14px; min-width: 0; }
  .verdict-orb {
    width: 40px; height: 40px; border-radius: 12px; display: flex; align-items: center; justify-content: center;
    background: var(--ok-bg); color: var(--ok); flex-shrink: 0;
  }
  .verdict-orb.warn { background: var(--warn-bg); color: var(--warn); }
  .verdict-orb.danger { background: var(--err-bg); color: var(--err-ink); }
  .verdict-headline { font-size: 16px; font-weight: 600; color: var(--text); margin: 0; }
  .verdict-sub { font-size: 13px; color: var(--text-2); margin-top: 2px; }

  .hero-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px;
  }
  .hero-card {
    background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-card);
    padding: 14px 16px; box-shadow: var(--shadow-1); min-width: 0;
  }
  .hero-kicker { font-size: 11.5px; font-weight: 600; color: var(--text-2); display: flex; align-items: center; justify-content: space-between; }
  .hero-value { font-size: 20px; font-weight: 600; letter-spacing: -0.02em; color: var(--text); margin: 5px 0 3px; font-variant-numeric: tabular-nums; }
  .hero-meta { font-size: 12px; color: var(--text-2); font-variant-numeric: tabular-nums; }

  /* Interactive Spatial UniFi Topology Map With SVG Cubic-Bezier Branching Traces */
  .topo-wrap {
    display: grid; grid-template-columns: 1fr 66px 1fr 66px 1fr 66px 1.12fr;
    align-items: center; gap: 0; padding: 8px 2px; overflow-x: auto;
  }
  .topo-col { display: flex; flex-direction: column; justify-content: center; gap: 10px; min-width: 175px; }
  .topo-node {
    text-align: left; width: 100%; border: 1px solid var(--line-strong); background: var(--surface-2);
    border-radius: 12px; padding: 11px 14px; cursor: pointer; font: inherit; color: var(--text);
    transition: border-color 0.15s, transform 0.12s, background 0.15s; min-height: 58px;
  }
  .topo-node:hover { border-color: var(--accent); background: var(--surface); transform: translateY(-1px); }
  .topo-node-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-weight: 600; font-size: 13px; }
  .topo-node-sub { font-size: 11.5px; color: var(--text-2); margin-top: 3px; font-variant-numeric: tabular-nums; }
  .topo-link {
    position: relative; display: flex; align-items: center; justify-content: center;
    width: 66px; height: 126px; flex-shrink: 0;
  }
  .topo-svg { width: 66px; height: 126px; overflow: visible; display: block; }
  .topo-path-base { fill: none; stroke: var(--line-strong); stroke-width: 1.75; }
  .topo-path-flow {
    fill: none; stroke: var(--accent); stroke-width: 1.9;
    stroke-dasharray: 5 6; animation: topoDash 1.3s linear infinite;
  }
  .topo-path-flow.warn { stroke: var(--dot-warn); animation: none; }
  .topo-proto {
    position: absolute; font-size: 9.5px; font-weight: 700; letter-spacing: 0.04em;
    padding: 1px 5px; border-radius: 999px; background: var(--surface); border: 1px solid var(--line-strong);
    color: var(--text-3); pointer-events: none;
  }
  @keyframes topoDash { from { stroke-dashoffset: 22; } to { stroke-dashoffset: 0; } }

  /* SVG Circular Ring Gauges (UniFi Blue Normal, Amber >=80%, Red >=93%) & Segmented VRAM Bar */
  .hw-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 14px; margin-bottom: 16px; }
  .rings-row { display: flex; align-items: center; justify-content: space-around; gap: 10px; margin: 12px 0; }
  .ring-item { display: flex; flex-direction: column; align-items: center; gap: 4px; }
  .ring-svg { width: 56px; height: 56px; transform: rotate(-90deg); }
  .ring-bg { fill: none; stroke: var(--surface-3); stroke-width: 5.5; }
  .ring-fg { fill: none; stroke: var(--accent); stroke-width: 5.5; stroke-linecap: round; transition: stroke-dashoffset 0.35s var(--ease); }
  .ring-fg.ok { stroke: var(--accent); }
  .ring-fg.warn { stroke: var(--dot-warn); }
  .ring-fg.danger { stroke: var(--dot-danger); }
  .ring-box { position: relative; width: 56px; height: 56px; display: flex; align-items: center; justify-content: center; }
  .ring-box svg { position: absolute; inset: 0; }
  .ring-num { font-size: 12px; font-weight: 600; font-variant-numeric: tabular-nums; color: var(--text); }
  .ring-cap { font-size: 11px; font-weight: 600; color: var(--text-2); }

  .vram-seg-track {
    height: 10px; border-radius: 999px; background: var(--surface-3); overflow: hidden;
    display: flex; gap: 1px; margin: 6px 0;
  }
  .vram-seg { height: 100%; transition: width 0.3s var(--ease); }
  .vram-seg.ks { background: #006fff; }
  .vram-seg.ol { background: #8b5cf6; }
  .vram-seg.wh { background: #10b981; }
  .vram-seg.ot { background: #f59e0b; }
  .vram-legend { display: flex; gap: 10px; flex-wrap: wrap; font-size: 11.5px; color: var(--text-2); font-variant-numeric: tabular-nums; }
  .leg-dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; margin-right: 4px; }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 11px; margin-bottom: 16px; }
  .kpi-tile { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 12px 15px; }
  .kpi-label { font-size: 11.5px; font-weight: 600; color: var(--text-2); }
  .kpi-val { font-size: 18px; font-weight: 600; color: var(--text); margin: 4px 0 2px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 12px; color: var(--text-2); font-variant-numeric: tabular-nums; }

  /* 2-Column UniFi OS Settings Layout & Unobscured Sticky Save Bar */
  .settings-shell { display: grid; grid-template-columns: 236px 1fr; gap: 18px; align-items: start; }
  .settings-main { padding-bottom: 96px; min-width: 0; }
  .settings-nav {
    position: sticky; top: 72px; background: var(--surface); border: 1px solid var(--line);
    border-radius: var(--r-card); padding: 10px; box-shadow: var(--shadow-1);
  }
  .snav-group { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-3); padding: 8px 10px 4px; }
  .snav-btn {
    width: 100%; text-align: left; border: 0; background: transparent; color: var(--text-2);
    padding: 9px 11px; border-radius: 9px; font-size: 13px; font-weight: 600; cursor: pointer;
    display: flex; align-items: center; justify-content: space-between;
  }
  .snav-btn:hover { background: var(--surface-2); color: var(--text); }
  .snav-btn.active { background: var(--accent-soft); color: var(--accent); }
  .cfg-pane { display: none; }
  .cfg-pane.active { display: block; }

  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(255px, 1fr)); gap: 13px 16px; margin-bottom: 14px; }
  .chk-card {
    display: flex; align-items: flex-start; gap: 10px; padding: 11px 13px; min-height: 44px;
    border: 1px solid var(--line); border-radius: 10px; background: var(--surface-2); cursor: pointer;
  }
  .chk-card input[type=checkbox] { margin-top: 3px; transform: scale(1.14); accent-color: var(--accent-fill); }
  .help-hint { font-size: 11.5px; color: var(--text-2); margin-top: 3px; }

  details.adv-box {
    border: 1px solid var(--line); border-radius: 11px; padding: 10px 14px; margin-top: 10px; background: var(--surface-2);
  }
  details.adv-box > summary { cursor: pointer; font-weight: 600; font-size: 13px; color: var(--accent); user-select: none; }
  details.adv-box[open] > summary { margin-bottom: 12px; }

  /* Sticky Consequence-Aware Unsaved Changes Bar (High-Opacity Frosted Surface) */
  .sticky-save-bar {
    position: fixed; left: 96px; right: 20px; bottom: 16px; max-width: 1120px; margin: 0 auto; z-index: 80;
    background: var(--bar-solid); backdrop-filter: saturate(180%) blur(24px); -webkit-backdrop-filter: saturate(180%) blur(24px);
    border: 1.5px solid var(--accent); border-radius: 14px; padding: 12px 18px;
    box-shadow: var(--shadow-2); display: none; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .sticky-save-bar.open { display: flex; }

  /* Timeline Upgrades (40+ Camera Sidebar + Theme-Aware) */
  .tl-layout { display: grid; grid-template-columns: 245px 1fr; gap: 16px; align-items: start; }
  .tl-sidebar {
    position: sticky; top: 72px; background: var(--surface); border: 1px solid var(--line);
    border-radius: var(--r-card); padding: 12px; max-height: calc(100vh - 96px); overflow-y: auto;
  }
  .tl-cam-btn {
    width: 100%; text-align: left; border: 0; background: transparent; color: var(--text);
    padding: 8px 10px; border-radius: 9px; cursor: pointer; display: flex; justify-content: space-between;
    align-items: center; gap: 6px; font-size: 13px; font-weight: 500; min-height: 38px;
  }
  .tl-cam-btn:hover { background: var(--surface-2); }
  .tl-cam-btn.active { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
  .sticky-zoom { background: var(--glass) !important; border-color: var(--line) !important; border-radius: var(--r-card) !important; }
  .cam-lane { background: var(--surface) !important; border-color: var(--line) !important; border-radius: var(--r-card) !important; }
  .cam-title { color: var(--text) !important; }
  .ruler-wrap { background: var(--surface-2) !important; border-color: var(--line) !important; padding: 10px 12px 8px !important; }
  .ruler-track { height: 38px !important; background: var(--surface-3) !important; border-radius: 7px !important; }
  .q-cell { background: var(--surface) !important; }
  .q-cell.has-action { background: rgba(0, 111, 255, 0.48) !important; }
  .q-cell.has-speech { background: #10b981 !important; }
  .q-cell.in-focus { box-shadow: inset 0 0 0 2px var(--accent) !important; }
  .tl-node { background: var(--surface) !important; border-color: var(--line) !important; }
  .tl-time { color: var(--text) !important; }
  .raw-line { background: var(--surface-2) !important; color: var(--text) !important; }
  .raw-line.speech { background: var(--ok-bg) !important; border-left-color: var(--dot-ok) !important; }
  .focus-bar { background: var(--accent-soft) !important; border-color: rgba(0,111,255,0.25) !important; color: var(--text) !important; }
  .exec-pre { background: var(--surface-2) !important; border-color: var(--line) !important; color: var(--text) !important; }
  .date-chip { background: var(--surface-2) !important; color: var(--text-2) !important; border-color: var(--line) !important; }
  .date-chip.active { background: var(--accent-soft) !important; color: var(--accent) !important; border-color: var(--accent) !important; }

  /* Onboarding Steps & Preset Cards */
  .wiz-steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 18px; }
  .wiz-step-btn {
    border: 1px solid var(--line); background: var(--surface-2); border-radius: 10px; padding: 10px 12px;
    text-align: left; cursor: pointer; font: inherit; color: var(--text);
  }
  .wiz-step-btn.active { border-color: var(--accent); background: var(--accent-soft); }
  .wiz-step-btn.done { border-color: rgba(52, 199, 89, 0.45); background: var(--ok-bg); }
  .preset-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .preset-card {
    border: 1.5px solid var(--line); border-radius: 12px; padding: 14px 16px; cursor: pointer; background: var(--surface-2);
    transition: border-color 0.14s, background 0.14s;
  }
  .preset-card:hover { border-color: var(--accent); }
  .preset-card.active { border-color: var(--accent); background: var(--accent-soft); }

  /* Modals, Spotlight Search, Docked Unblurred Slide-Over Inspector & 5-Stage Stepper */
  .log-box {
    background: #0d1117; color: #e2e8f0; font: 12px/1.48 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    padding: 12px 14px; border-radius: 10px; max-height: 380px; overflow: auto; white-space: pre-wrap;
    word-break: break-word; border: 1px solid rgba(255,255,255,0.12);
  }
  .ks-backdrop {
    position: fixed; inset: 0; background: rgba(5, 10, 20, 0.54); backdrop-filter: blur(4px); z-index: 1000;
    display: none; align-items: center; justify-content: center; padding: 16px;
  }
  .ks-backdrop.open { display: flex; }
  .ks-modal {
    background: var(--surface); color: var(--text); border-radius: var(--r-sheet); max-width: 680px; width: 100%;
    padding: 20px 24px; box-shadow: var(--shadow-2); border: 1px solid var(--line-strong); max-height: 90vh;
    display: flex; flex-direction: column; gap: 12px;
  }
  .ks-modal h3 { margin: 0; font-size: 17px; font-weight: 600; color: var(--text); }
  .ks-modal-foot { display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap; margin-top: 4px; }

  /* Docked below topbar and right of left rail on desktop so app chrome stays 100% sharp! */
  .ks-drawer-wrap {
    position: fixed; top: 56px; left: 76px; right: 0; bottom: 0;
    background: rgba(5, 10, 20, 0.24); z-index: 900;
    display: none; justify-content: flex-end;
  }
  .ks-drawer-wrap.open { display: flex; }
  .ks-drawer {
    width: 100%; max-width: 448px; height: 100%; background: var(--surface); color: var(--text);
    border-left: 1px solid var(--line-strong); box-shadow: var(--shadow-2); padding: 18px 22px;
    overflow-y: auto; display: flex; flex-direction: column; gap: 14px;
  }
  .insp-stream-preview {
    border-radius: 12px; padding: 14px 16px;
    background: linear-gradient(145deg, #101624, #1b2538);
    border: 1px solid rgba(255, 255, 255, 0.10); color: #f5f5f7;
    display: flex; flex-direction: column; justify-content: space-between; min-height: 112px;
  }

  .stage-list { display: flex; flex-direction: column; gap: 7px; margin: 6px 0; }
  .stage-row {
    display: flex; align-items: center; gap: 10px; padding: 8px 11px; border-radius: 9px;
    background: var(--surface-2); font-size: 13px; font-weight: 500;
  }
  .stage-row.done { color: var(--ok); background: var(--ok-bg); }
  .stage-row.active { color: var(--accent); background: var(--accent-soft); font-weight: 600; }

  .two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 14px; align-items: start; }

  /* Responsive Breakpoints: Tablet & True iOS/UniFi Mobile (<768px) */
  @media (max-width: 1120px) {
    .hero-grid, .kpi-grid { grid-template-columns: repeat(2, 1fr); }
  }
  @media (max-width: 960px) {
    .settings-shell, .tl-layout { grid-template-columns: 1fr; }
    .settings-nav, .tl-sidebar { position: static; max-height: none; }
    .topo-wrap { grid-template-columns: 1fr; gap: 0; }
    .topo-link {
      width: 100%; height: 22px;
    }
    .topo-svg, .topo-proto { display: none; }
    .topo-link::after {
      content: ""; width: 2px; height: 20px; border-radius: 2px;
      background: linear-gradient(180deg, var(--accent), var(--line-strong));
    }
  }
  @media (max-width: 768px) {
    .desktop-only { display: none !important; }
    .mobile-only { display: inline-flex !important; }
    .unifi-topbar {
      min-height: 52px; height: 52px; padding: 0 16px; flex-wrap: nowrap; gap: 10px;
    }
    .page-heading { font-size: 16px; }
    .search-pill {
      min-width: 36px; width: 36px; height: 36px; padding: 0; justify-content: center;
    }
    .search-pill-text, .kbd-hint { display: none !important; }
    .unifi-rail {
      top: auto; bottom: 0; left: 0; right: 0; width: 100%;
      height: calc(58px + env(safe-area-inset-bottom, 0px));
      flex-direction: row; padding: 4px 6px env(safe-area-inset-bottom, 4px);
      border-right: 0; border-top: 1px solid var(--line-strong);
      background: var(--bar-solid);
    }
    .rail-brand, .rail-bottom-only { display: none !important; }
    .rail-group { flex-direction: row; justify-content: space-around; gap: 2px; }
    .rail-item {
      width: auto; flex: 1; min-height: 48px; border-radius: 0; background: transparent !important;
      color: var(--text-3);
    }
    .rail-item.active { background: transparent !important; color: var(--accent); }
    .rail-item.active::before {
      left: 50%; right: auto; top: -4px; bottom: auto; transform: translateX(-50%);
      width: 28px; height: 2.5px; border-radius: 0 0 3px 3px;
    }
    .unifi-stage { margin-left: 0; padding-bottom: 66px; }
    .wrap { margin: 14px auto; padding: 0 16px 88px; }
    .hero-grid, .kpi-grid, .two-col, .hw-grid, .wiz-steps { grid-template-columns: 1fr; }
    .sticky-save-bar { left: 12px; right: 12px; bottom: 70px; }
    .ks-drawer-wrap { top: 0; left: 0; backdrop-filter: blur(3px); background: rgba(5, 10, 20, 0.45); }
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; }
  }
"""

CONSOLE_GLOBAL_MODAL_AND_JS = r"""
<!-- Global Operation & Confirmation Sheet -->
<div id="ks-modal-backdrop" class="ks-backdrop" role="dialog" aria-modal="true">
  <div class="ks-modal" tabindex="-1">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px">
      <h3 id="ks-modal-title">Operation</h3>
      <span id="ks-modal-badge" class="badge info" style="display:none"></span>
    </div>
    <div id="ks-modal-body" style="font-size:13.5px;overflow-y:auto"></div>
    <div id="ks-modal-stages" class="stage-list" style="display:none"></div>
    <details id="ks-modal-logs-wrap" style="display:none">
      <summary style="cursor:pointer;font-size:12.5px;font-weight:600;color:var(--text-2);margin-bottom:6px">Technical progress logs</summary>
      <pre id="ks-modal-logs" class="log-box" style="margin:0;max-height:240px"></pre>
    </details>
    <div id="ks-modal-foot" class="ks-modal-foot"></div>
  </div>
</div>

<!-- Cmd+K Global Spotlight Transcript & Room Search -->
<div id="ks-search-backdrop" class="ks-backdrop" role="dialog" aria-modal="true" aria-label="Search transcripts and rooms">
  <div class="ks-modal" tabindex="-1" style="max-width:740px">
    <div class="row" style="align-items:center;gap:10px;flex-wrap:nowrap">
      <svg class="ico"><use href="#ico-search"/></svg>
      <input type="text" id="ks-global-search-input" placeholder="Search transcripts, topics, participants, or room notes..." style="flex:1;border:0;font-size:15.5px;background:transparent;box-shadow:none;min-height:36px"/>
      <button type="button" class="btn sec sm" id="ks-search-close">Esc</button>
    </div>
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding-top:4px">
      <div class="pills" role="tablist" aria-label="Search result type">
        <button type="button" class="pill active" data-srch-kind="all">All</button>
        <button type="button" class="pill" data-srch-kind="speech">Speech</button>
        <button type="button" class="pill" data-srch-kind="summary">Summaries</button>
        <button type="button" class="pill" data-srch-kind="people">People &amp; Notes</button>
      </div>
      <span id="ks-global-search-count" class="muted num"></span>
    </div>
    <div id="ks-global-search-results" style="max-height:56vh;overflow-y:auto;border-top:1px solid var(--line);padding-top:10px">
      <div class="muted">Type any keyword, phrase, participant name, or topic across all recorded dates and rooms.</div>
    </div>
  </div>
</div>

<!-- Slide-Over Right Drawer (Camera Inspector, Mobile Quick Menu & Guarded System Maintenance) -->
<div id="ks-drawer-wrap" class="ks-drawer-wrap" role="dialog" aria-modal="true">
  <aside class="ks-drawer" id="ks-drawer-panel" tabindex="-1">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;border-bottom:1px solid var(--line);padding-bottom:12px">
      <h3 id="ks-drawer-title" style="margin:0;font-size:16.5px">Inspector</h3>
      <button type="button" class="btn sec sm" id="ks-drawer-close" aria-label="Close">✕</button>
    </div>
    <div id="ks-drawer-body" style="display:flex;flex-direction:column;gap:14px"></div>
  </aside>
</div>

<script>
window.KSConsole = (function() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  const CSRF = meta ? meta.getAttribute("content") : "";
  const roleMeta = document.querySelector('meta[name="portal-role"]');
  const ROLE = roleMeta ? roleMeta.getAttribute("content") : "admin";

  const backdrop = document.getElementById("ks-modal-backdrop");
  const titleEl = document.getElementById("ks-modal-title");
  const badgeEl = document.getElementById("ks-modal-badge");
  const bodyEl = document.getElementById("ks-modal-body");
  const stagesEl = document.getElementById("ks-modal-stages");
  const logsWrapEl = document.getElementById("ks-modal-logs-wrap");
  const logsEl = document.getElementById("ks-modal-logs");
  const footEl = document.getElementById("ks-modal-foot");

  const searchBackdrop = document.getElementById("ks-search-backdrop");
  const searchInput = document.getElementById("ks-global-search-input");
  const searchResults = document.getElementById("ks-global-search-results");
  const searchCount = document.getElementById("ks-global-search-count");

  const drawerWrap = document.getElementById("ks-drawer-wrap");
  const drawerTitle = document.getElementById("ks-drawer-title");
  const drawerBody = document.getElementById("ks-drawer-body");

  let pollTimer = null;
  let searchTimer = null;
  let searchSeq = 0;
  let searchKindFilter = "all";
  let lastSearchItems = [];
  let lastSearchQuery = "";
  let prevFocusModal = null;
  let prevFocusSearch = null;
  let prevFocusDrawer = null;
  let activeModalCancel = null;

  const CAP_NAMES = {
    OBJ: "Objects",
    OB: "Objects",
    PKG: "Packages",
    PK: "Packages",
    FC: "Faces",
    LP: "Plates",
    AU: "Speech"
  };

  function esc(s) {
    const d = document.createElement("div");
    d.textContent = s == null ? "" : String(s);
    return d.innerHTML;
  }

  function formatStreamLabel(raw) {
    const s = String(raw || "").trim();
    const m = s.match(/^(\d+)x(\d+)@(\d+)$/i);
    if (!m) return s || "Stream";
    const w = Number(m[1]), h = Number(m[2]), fps = Number(m[3]);
    let res = h + "p";
    if (w >= 3800 || h >= 2100) res = "4K";
    else if (w >= 2500 || h >= 1400) res = "2K";
    else if (h === 1080) res = "1080p";
    else if (h === 720) res = "720p";
    return res + (fps ? " · " + fps + " fps" : "");
  }

  function formatCapLabel(code) {
    return CAP_NAMES[code] || code;
  }

  function highlightEscaped(text, query) {
    const raw = text == null ? "" : String(text);
    const tokens = String(query || "").trim().split(/\s+/).filter(Boolean).slice(0, 6);
    if (!tokens.length) return esc(raw);
    const escapedToks = tokens.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const rx = new RegExp("(" + escapedToks.join("|") + ")", "gi");
    const parts = raw.split(rx);
    return parts.map((part, idx) => (idx % 2 === 1 ? '<mark class="ks-hl">' + esc(part) + '</mark>' : esc(part))).join("");
  }

  // Theme Manager (Auto / Light / Dark)
  function syncThemeButtons(clean) {
    document.querySelectorAll("[data-set-theme]").forEach(b => {
      b.classList.toggle("active", b.getAttribute("data-set-theme") === clean);
    });
  }
  function setTheme(mode) {
    const clean = ["auto", "light", "dark"].includes(mode) ? mode : "auto";
    localStorage.setItem("ks_theme", clean);
    document.documentElement.setAttribute("data-theme", clean);
    syncThemeButtons(clean);
  }
  let autoLblSeq = 0;
  function linkFieldLabels(root) {
    (root || document).querySelectorAll(".field").forEach(fld => {
      const lbl = fld.querySelector("label");
      const ctl = fld.querySelector("input, select, textarea");
      if (!lbl || !ctl) return;
      if (!ctl.id) ctl.id = "ks-fld-" + (++autoLblSeq);
      if (!lbl.getAttribute("for")) lbl.setAttribute("for", ctl.id);
    });
  }

  setTheme(localStorage.getItem("ks_theme") || "auto");
  document.addEventListener("DOMContentLoaded", () => {
    syncThemeButtons(localStorage.getItem("ks_theme") || "auto");
    linkFieldLabels(document);
  });

  async function apiJson(url, opts) {
    const o = Object.assign({ method: "GET", headers: {} }, opts || {});
    o.headers = Object.assign({ "Accept": "application/json" }, o.headers || {});
    if (o.method !== "GET" && CSRF) {
      o.headers["X-CSRF-Token"] = CSRF;
    }
    if (o.json !== undefined) {
      o.headers["Content-Type"] = "application/json";
      o.body = JSON.stringify(o.json);
      delete o.json;
    }
    const resp = await fetch(url, o);
    let data = null;
    try { data = await resp.json(); } catch (_e) { data = { ok: false, error: "HTTP " + resp.status }; }
    if (resp.status === 401 && data && data.login_url && !o.allow401) {
      window.location.href = data.login_url;
      throw new Error("Session expired");
    }
    return { status: resp.status, ok: resp.ok && (!data || data.ok !== false), data: data || {} };
  }

  function restoreFocus(el) {
    if (el && typeof el.focus === "function") {
      try { el.focus(); } catch (_e) {}
    }
  }

  function closeModal(runCancelHook) {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    const cancelFn = runCancelHook ? activeModalCancel : null;
    activeModalCancel = null;
    if (backdrop) backdrop.classList.remove("open");
    if (cancelFn) { try { cancelFn(); } catch (_e) {} }
    restoreFocus(prevFocusModal);
    prevFocusModal = null;
  }

  function closeDrawer() {
    if (drawerBody) {
      drawerBody.querySelectorAll("iframe").forEach(f => {
        try { f.src = "about:blank"; f.remove(); } catch (_e) {}
      });
    }
    if (drawerWrap) drawerWrap.classList.remove("open");
    restoreFocus(prevFocusDrawer);
    prevFocusDrawer = null;
  }

  function copyTextToClipboard(txt, btn) {
    if (!txt) return;
    const flashCopied = () => {
      if (!btn) return;
      const prev = btn.dataset.origLabel || btn.textContent;
      btn.dataset.origLabel = prev;
      btn.textContent = "Copied ✓";
      setTimeout(() => { btn.textContent = prev; }, 1300);
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(txt).then(flashCopied).catch(() => {});
      return;
    }
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.setAttribute("readonly", "readonly");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); flashCopied(); } catch (_e) {}
    document.body.removeChild(ta);
  }

  function resolveBrowserStreamUrls(rawUrls) {
    const out = {};
    const bHost = (window.location.hostname || "").trim();
    const useBrowserHost = Boolean(bHost && bHost !== "127.0.0.1" && bHost !== "localhost" && bHost !== "::1");
    for (const [k, u] of Object.entries(rawUrls || {})) {
      if (!u) continue;
      let s = String(u);
      if (useBrowserHost && s.includes("://127.0.0.1:")) {
        const fmtHost = bHost.includes(":") && !bHost.startsWith("[") ? ("[" + bHost + "]") : bHost;
        s = s.replace("://127.0.0.1:", "://" + fmtHost + ":");
      }
      out[k] = s;
    }
    if (out.webrtc && bHost) {
      try {
        const parsed = new URL(out.webrtc);
        parsed.hostname = bHost;
        out.webrtc_browser = parsed.toString();
      } catch (_e) {
        out.webrtc_browser = out.webrtc;
      }
    }
    return out;
  }

  function closeSearch() {
    if (searchBackdrop) searchBackdrop.classList.remove("open");
    restoreFocus(prevFocusSearch);
    prevFocusSearch = null;
  }

  if (drawerWrap) {
    drawerWrap.addEventListener("click", ev => { if (ev.target === drawerWrap) closeDrawer(); });
  }
  const drClose = document.getElementById("ks-drawer-close");
  if (drClose) drClose.onclick = closeDrawer;

  if (searchBackdrop) {
    searchBackdrop.addEventListener("click", ev => { if (ev.target === searchBackdrop) closeSearch(); });
  }
  const srClose = document.getElementById("ks-search-close");
  if (srClose) srClose.onclick = closeSearch;

  function trapDialogTab(ev, container) {
    if (!container) return;
    const focusables = [...container.querySelectorAll(
      'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])'
    )].filter(el => el.offsetParent !== null);
    if (!focusables.length) {
      ev.preventDefault();
      container.focus();
      return;
    }
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (!container.contains(document.activeElement)) {
      ev.preventDefault();
      (ev.shiftKey ? last : first).focus();
      return;
    }
    if (ev.shiftKey && document.activeElement === first) {
      ev.preventDefault();
      last.focus();
    } else if (!ev.shiftKey && document.activeElement === last) {
      ev.preventDefault();
      first.focus();
    }
  }

  document.addEventListener("keydown", ev => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
      if (searchBackdrop) { ev.preventDefault(); openSearch(""); }
      return;
    }
    if (ev.key === "Tab") {
      if (searchBackdrop && searchBackdrop.classList.contains("open")) { trapDialogTab(ev, searchBackdrop); return; }
      if (backdrop && backdrop.classList.contains("open")) { trapDialogTab(ev, backdrop); return; }
      if (drawerWrap && drawerWrap.classList.contains("open")) { trapDialogTab(ev, document.getElementById("ks-drawer-panel")); return; }
    }
    if (ev.key === "Escape") {
      if (searchBackdrop && searchBackdrop.classList.contains("open")) { closeSearch(); return; }
      if (drawerWrap && drawerWrap.classList.contains("open")) { closeDrawer(); return; }
      if (backdrop && backdrop.classList.contains("open") && !pollTimer) { closeModal(true); }
    }
  });

  // Cmd+K Spotlight Search With Type Filters & Highlighted Snippets
  function renderSearchItems() {
    if (!searchResults) return;
    const q = lastSearchQuery;
    if (!q) {
      if (searchCount) searchCount.textContent = "";
      searchResults.innerHTML = '<div class="muted">Type any keyword, phrase, participant name, or topic across all dates and rooms.</div>';
      return;
    }
    const filtered = lastSearchItems.filter(it => {
      if (searchKindFilter === "speech") return it.kind === "speech";
      if (searchKindFilter === "summary") return it.kind === "summary";
      if (searchKindFilter === "people") return ["party", "participant", "note", "action", "activity"].includes(it.kind);
      return true;
    });
    if (searchCount) searchCount.textContent = filtered.length + " match" + (filtered.length === 1 ? "" : "es");
    if (!filtered.length) {
      searchResults.innerHTML = '<div class="muted">No matching entries found for "' + esc(q) + '" in this category.</div>';
      return;
    }
    searchResults.innerHTML = '<div style="display:flex;flex-direction:column;gap:8px">' + filtered.map(it => {
      const hIdx = Number(it.hour_index || 0);
      const startHH = String(hIdx).padStart(2, "0") + ":00";
      const endHH = hIdx >= 23 ? "23:59" : (String(hIdx + 1).padStart(2, "0") + ":00");
      const tlHref = "/timeline?" + new URLSearchParams({
        date: it.date,
        camera: it.camera_id,
        zoom: String(it.zoom || 3),
        hour: String(hIdx),
        quarter: String(it.quarter_index || 0),
        q: q
      }).toString();
      const copyHref = "/adhoc?" + new URLSearchParams({
        camera: it.camera_id,
        start_dt: it.date + "T" + startHH,
        end_dt: it.date + "T" + endHH
      }).toString();
      const badgeCls = it.kind === "speech" ? "ok" : (it.kind === "summary" ? "info" : "muted");
      return '<div class="card subtle" style="margin:0;padding:11px 14px;display:flex;justify-content:space-between;align-items:flex-start;gap:12px">' +
        '<div style="min-width:0;flex:1">' +
          '<div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap;margin-bottom:4px">' +
            '<strong>' + esc(it.room_name) + '</strong>' +
            '<span class="muted num">' + esc(it.date) + ' · ' + esc(it.clock) + '</span>' +
            '<span class="badge ' + badgeCls + '">' + esc(it.badge) + '</span>' +
            (it.speaker ? '<span class="tag party">' + highlightEscaped(it.speaker, q) + '</span>' : '') +
          '</div>' +
          '<div style="font-size:13.5px;line-height:1.45">' + highlightEscaped(it.snippet, q) + '</div>' +
        '</div>' +
        '<div style="display:flex;gap:6px;flex-shrink:0;align-items:center">' +
          '<a class="btn sm" href="' + esc(tlHref) + '">Open in Timeline</a>' +
          '<a class="btn sec sm" href="' + esc(copyHref) + '">Session Copy</a>' +
        '</div>' +
      '</div>';
    }).join("") + '</div>';
  }

  function openSearch(prefill) {
    if (!searchBackdrop) return;
    prevFocusSearch = document.activeElement;
    searchBackdrop.classList.add("open");
    if (prefill !== undefined && prefill !== null && searchInput) searchInput.value = prefill;
    setTimeout(() => { if (searchInput) { searchInput.focus(); if (searchInput.value.trim()) runGlobalSearch(); } }, 30);
  }

  async function runGlobalSearch() {
    if (!searchInput || !searchResults) return;
    const q = searchInput.value.trim();
    const mySeq = ++searchSeq;
    lastSearchQuery = q;
    if (!q) {
      lastSearchItems = [];
      renderSearchItems();
      return;
    }
    searchResults.innerHTML = '<div class="muted">Searching local transcripts &amp; summaries...</div>';
    try {
      const r = await apiJson("/api/search?q=" + encodeURIComponent(q) + "&kind=" + encodeURIComponent(searchKindFilter) + "&limit=50");
      if (mySeq !== searchSeq) return;
      lastSearchItems = (r.data && r.data.results) || [];
      renderSearchItems();
    } catch (_e) {
      if (mySeq !== searchSeq) return;
      searchResults.innerHTML = '<div class="alert err">Search request failed.</div>';
    }
  }

  if (searchInput) {
    searchInput.addEventListener("input", () => {
      if (searchTimer) clearTimeout(searchTimer);
      searchTimer = setTimeout(runGlobalSearch, 160);
    });
  }

  document.querySelectorAll("[data-srch-kind]").forEach(btn => {
    btn.addEventListener("click", () => {
      searchKindFilter = btn.getAttribute("data-srch-kind") || "all";
      document.querySelectorAll("[data-srch-kind]").forEach(b => b.classList.toggle("active", b === btn));
      if (lastSearchQuery) runGlobalSearch();
      else renderSearchItems();
    });
  });

  // Mobile Quick Menu Drawer (<768px Theme, Privacy, Maintenance, Sign Out)
  function openMobileMenuDrawer() {
    if (!drawerWrap) return;
    prevFocusDrawer = document.activeElement;
    const curTheme = localStorage.getItem("ks_theme") || "auto";
    drawerTitle.textContent = "Workspace Menu";
    drawerBody.innerHTML =
      '<div class="card subtle" style="margin:0">' +
        '<h3 style="margin-top:0">Appearance</h3>' +
        '<div class="theme-seg" style="width:100%;justify-content:space-between">' +
          '<button type="button" class="theme-btn' + (curTheme === "auto" ? " active" : "") + '" style="flex:1" data-set-theme="auto">Auto</button>' +
          '<button type="button" class="theme-btn' + (curTheme === "light" ? " active" : "") + '" style="flex:1" data-set-theme="light">Light</button>' +
          '<button type="button" class="theme-btn' + (curTheme === "dark" ? " active" : "") + '" style="flex:1" data-set-theme="dark">Dark</button>' +
        '</div>' +
      '</div>' +
      '<div class="card subtle" style="margin:0">' +
        '<h3 style="margin-top:0">On-Premises Privacy</h3>' +
        '<div class="muted">100% local NVIDIA GPU inference. Zero audio, video, or transcripts ever leave your LAN.</div>' +
      '</div>' +
      (ROLE === "admin"
        ? '<button type="button" class="btn sec" id="mob-open-maint">System Maintenance &amp; Power...</button>'
        : '') +
      '<form method="post" action="/logout" style="margin:0">' +
        '<input type="hidden" name="csrf_token" value="' + esc(CSRF) + '"/>' +
        '<button type="submit" class="btn sec" style="width:100%">Sign Out</button>' +
      '</form>';
    drawerWrap.classList.add("open");
    setTimeout(() => { if (drClose) drClose.focus(); }, 30);
    const mb = document.getElementById("mob-open-maint");
    if (mb) mb.onclick = () => openMaintenanceDrawer();
  }

  document.addEventListener("click", ev => {
    const tBtn = ev.target.closest && ev.target.closest("[data-set-theme]");
    if (tBtn) { setTheme(tBtn.getAttribute("data-set-theme")); return; }
    const sBtn = ev.target.closest && ev.target.closest("[data-open-search]");
    if (sBtn) { ev.preventDefault(); openSearch(""); return; }
    const mBtn = ev.target.closest && ev.target.closest("[data-open-maint]");
    if (mBtn) { ev.preventDefault(); openMaintenanceDrawer(); return; }
    const mobBtn = ev.target.closest && ev.target.closest("[data-open-mobile-menu]");
    if (mobBtn) { ev.preventDefault(); openMobileMenuDrawer(); }
  });

  function openConfirm(opts) {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    prevFocusModal = document.activeElement;
    titleEl.textContent = opts.title || "Confirm Action";
    badgeEl.style.display = "none";
    stagesEl.style.display = "none";
    logsWrapEl.style.display = "none";
    let extraInput = "";
    if (opts.requireWord) {
      extraInput += '<div class="field" style="margin-top:10px">' +
        '<label>Type <code>' + esc(opts.requireWord) + '</code> to confirm:</label>' +
        '<input type="text" id="ks-confirm-word" autocomplete="off" placeholder="' + esc(opts.requireWord) + '"/>' +
        '</div>';
    }
    if (opts.extraHtml) extraInput += opts.extraHtml;
    bodyEl.innerHTML = '<div>' + (opts.html || esc(opts.message || "")) + '</div>' + extraInput +
      '<div id="ks-confirm-err" class="alert err" style="display:none;margin-top:10px;margin-bottom:0"></div>';
    linkFieldLabels(bodyEl);
    footEl.innerHTML = "";
    activeModalCancel = opts.onCancel || null;
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn sec";
    cancelBtn.textContent = opts.cancelLabel || "Cancel";
    cancelBtn.onclick = () => closeModal(true);

    const okBtn = document.createElement("button");
    okBtn.type = "button";
    okBtn.className = "btn " + (opts.btnClass || "");
    okBtn.textContent = opts.confirmLabel || "Confirm";
    okBtn.onclick = async () => {
      const errBox = document.getElementById("ks-confirm-err");
      if (opts.requireWord) {
        const typed = (document.getElementById("ks-confirm-word").value || "").trim();
        if (typed !== opts.requireWord) {
          errBox.textContent = 'Please type "' + opts.requireWord + '" accurately to continue.';
          errBox.style.display = "block";
          return;
        }
      }
      okBtn.disabled = true;
      cancelBtn.disabled = true;
      try {
        await opts.onConfirm(errTxt => {
          errBox.textContent = errTxt;
          errBox.style.display = "block";
          okBtn.disabled = false;
          cancelBtn.disabled = false;
        });
      } catch (e) {
        errBox.textContent = String(e.message || e);
        errBox.style.display = "block";
        okBtn.disabled = false;
        cancelBtn.disabled = false;
      }
    };
    footEl.appendChild(cancelBtn);
    footEl.appendChild(okBtn);
    backdrop.classList.add("open");
    const inp = document.getElementById("ks-confirm-word");
    setTimeout(() => { if (inp) inp.focus(); else okBtn.focus(); }, 35);
  }

  function computeReloadStages(j) {
    if (!["reload", "save_config", "apply_restore", "factory_reset"].includes(j.kind || "")) return null;
    const joined = (j.logs || []).join("\n");
    const defs = [
      ["1. Verify NVIDIA GPUs & CDI Topology", /gpu-autoconfig|Applying network|Writing atomic/i],
      ["2. Start Local Search Database", /PostgreSQL/i],
      ["3. Reconcile UniFi Protect Access Rules", /Reconciling/i],
      ["4. Refresh CUDA AI Containers", /Recreating Keystone/i],
      ["5. Pre-Warm GPU VRAM Pipelines", /Pre-warming GPU VRAM/i]
    ];
    let highest = 0;
    defs.forEach((d, i) => { if (d[1].test(joined)) highest = i + 1; });
    if (j.status === "done") highest = 6;
    return defs.map((d, i) => {
      const idx = i + 1;
      const st = idx < highest ? "done" : (idx === highest && j.status === "running" ? "active" : "pending");
      return { label: d[0], state: st };
    });
  }

  function waitForFactoryResetFinish() {
    badgeEl.className = "badge warn";
    badgeEl.textContent = "RESETTING";
    bodyEl.innerHTML = "Factory reset cleared credentials and is initializing clean containers. Redirecting to Welcome Setup as soon as startup completes...";
    const check = async () => {
      try {
        const r = await fetch("/api/health", { cache: "no-store" });
        const d = await r.json();
        if (d && d.ok && !d.busy) {
          window.location.href = "/setup-pin";
          return;
        }
      } catch (_e) {}
      pollTimer = setTimeout(check, 1500);
    };
    pollTimer = setTimeout(check, 1200);
  }

  function watchJob(job, opts) {
    const o = opts || {};
    activeModalCancel = null;
    closeDrawer();
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    if (!backdrop.classList.contains("open") || !prevFocusModal) {
      prevFocusModal = document.activeElement;
    }
    backdrop.classList.add("open");

    function render(j) {
      titleEl.textContent = j.title || "Applying Changes";
      badgeEl.style.display = "inline-flex";
      if (j.status === "running") {
        badgeEl.className = "badge info";
        badgeEl.textContent = "IN PROGRESS";
      } else if (j.status === "error" || j.level === "danger") {
        badgeEl.className = "badge danger";
        badgeEl.textContent = "ATTENTION NEEDED";
      } else if (j.level === "warn") {
        badgeEl.className = "badge warn";
        badgeEl.textContent = "COMPLETED WITH NOTICE";
      } else {
        badgeEl.className = "badge ok";
        badgeEl.textContent = "READY";
      }
      let extraHtml = "";
      if (j.extra && j.extra.new_url) {
        extraHtml += '<div class="alert info" style="margin-top:8px;margin-bottom:0">Static IP updated — if your browser changes address, open <a href="' +
          esc(j.extra.new_url) + '"><strong>' + esc(j.extra.new_url) + '</strong></a>.</div>';
      }
      bodyEl.innerHTML = "<div><strong>" + esc(j.summary || "") + "</strong></div>" + extraHtml;

      const stages = computeReloadStages(j);
      if (stages) {
        stagesEl.style.display = "flex";
        stagesEl.innerHTML = stages.map(s =>
          '<div class="stage-row ' + s.state + '">' +
          '<span>' + (s.state === "done" ? "✓" : (s.state === "active" ? "●" : "○")) + '</span>' +
          '<span>' + esc(s.label) + '</span></div>'
        ).join("");
      } else {
        stagesEl.style.display = "none";
      }

      logsWrapEl.style.display = "block";
      if (j.status === "error" || !stages) logsWrapEl.open = true;
      logsEl.textContent = (j.logs || []).join("\n");
      logsEl.scrollTop = logsEl.scrollHeight;

      footEl.innerHTML = "";
      if (j.status !== "running") {
        if (j.extra && j.extra.redirect) {
          const goBtn = document.createElement("a");
          goBtn.className = "btn";
          goBtn.href = j.extra.redirect;
          goBtn.textContent = "Continue →";
          footEl.appendChild(goBtn);
          setTimeout(() => { window.location.href = j.extra.redirect; }, 1200);
          return;
        }
        if (o.primaryHref) {
          const pBtn = document.createElement("a");
          pBtn.className = "btn";
          pBtn.href = o.primaryHref;
          pBtn.textContent = o.primaryLabel || "Open Overview →";
          footEl.appendChild(pBtn);
        }
        const clsBtn = document.createElement("button");
        clsBtn.type = "button";
        clsBtn.className = "btn sec";
        clsBtn.textContent = "Done";
        clsBtn.onclick = () => {
          closeModal();
          if (o.onDone) o.onDone(j);
        };
        footEl.appendChild(clsBtn);
      }
      if (backdrop && backdrop.classList.contains("open") && !backdrop.contains(document.activeElement)) {
        const sumEl = logsWrapEl.querySelector("summary");
        const fallback = footEl.querySelector("button, a") || sumEl || backdrop.querySelector(".ks-modal");
        if (fallback) fallback.focus();
      }
    }

    render(job);
    if (job.status !== "running") {
      if (o.onDone && !(job.extra && job.extra.redirect)) o.onDone(job);
      return;
    }

    const tick = async () => {
      try {
        const res = await apiJson("/api/jobs/" + encodeURIComponent(job.job_id), { allow401: true });
        if (res.status === 401 && job.kind === "factory_reset") {
          waitForFactoryResetFinish();
          return;
        }
        if (res.data && res.data.job) {
          render(res.data.job);
          if (res.data.job.status === "running") {
            pollTimer = setTimeout(tick, 1000);
          } else {
            pollTimer = null;
            if (o.onDone && !(res.data.job.extra && res.data.job.extra.redirect)) {
              o.onDone(res.data.job);
            }
          }
          return;
        }
      } catch (_e) {}
      pollTimer = setTimeout(tick, 1400);
    };
    pollTimer = setTimeout(tick, 900);
  }

  function triggerReload(onDone) {
    openConfirm({
      title: "Reload AI Models & Pre-Warm GPU VRAM",
      html: "Refreshes GPU topology, verifies local search database rules, recreates CUDA containers, and pre-warms resident AI models. Camera AI detection pauses for ~20–45 seconds.",
      confirmLabel: "Reload AI Models",
      onConfirm: async (showErr) => {
        const r = await apiJson("/api/control/reload", { method: "POST", json: { confirm: true } });
        if (!r.ok) { showErr(r.data.error || "Reload refused"); return; }
        watchJob(r.data.job, { onDone: onDone });
      }
    });
  }

  function triggerReboot() {
    openConfirm({
      title: "Restart Keystone Appliance",
      html: "Cleanly restarts the Linux appliance OS and all local AI services. Camera AI detection pauses for ~40–60 seconds and this browser tab will reconnect automatically.",
      requireWord: "REBOOT",
      btnClass: "amber",
      confirmLabel: "Restart Appliance",
      onConfirm: async (showErr) => {
        const r = await apiJson("/api/control/reboot", { method: "POST", json: { confirm: "REBOOT" } });
        if (!r.ok) { showErr(r.data.error || "Restart refused"); return; }
        titleEl.textContent = "Restarting Appliance...";
        badgeEl.style.display = "inline-flex";
        badgeEl.className = "badge warn";
        badgeEl.textContent = "REBOOTING";
        bodyEl.innerHTML = "Appliance is restarting. Waiting for services to come back online...";
        stagesEl.style.display = "none";
        logsWrapEl.style.display = "none";
        footEl.innerHTML = "";
        let sawDown = false;
        const startTs = Date.now();
        const checkUp = async () => {
          try {
            const h = await fetch("/api/health", { cache: "no-store" });
            if (h.ok && (sawDown || (Date.now() - startTs > 8000))) {
              window.location.reload();
              return;
            }
          } catch (_e) {
            sawDown = true;
          }
          pollTimer = setTimeout(checkUp, 2000);
        };
        pollTimer = setTimeout(checkUp, 3000);
      }
    });
  }

  function triggerShutdown() {
    openConfirm({
      title: "Power Off Appliance",
      html: "<p style='margin-top:0'><strong>Physical Power-Off:</strong> The appliance will play 3 alert chimes + the offline neural voice announcement and shut completely down.</p>" +
            "<p style='margin-bottom:0' class='muted'>You will need physical power-button access (or smart PDU / Wake-on-LAN) to turn it back on.</p>",
      requireWord: "SHUTDOWN",
      btnClass: "danger",
      confirmLabel: "Announce & Power Off",
      onConfirm: async (showErr) => {
        const r = await apiJson("/api/control/shutdown", { method: "POST", json: { confirm: "SHUTDOWN" } });
        if (!r.ok) { showErr(r.data.error || "Shutdown refused"); return; }
        titleEl.textContent = "Powering Off Appliance";
        badgeEl.style.display = "inline-flex";
        badgeEl.className = "badge danger";
        badgeEl.textContent = "POWERING OFF";
        bodyEl.innerHTML = "Voice shutdown announcement and clean OS poweroff initiated.";
        stagesEl.style.display = "none";
        logsWrapEl.style.display = "none";
        footEl.innerHTML = "";
      }
    });
  }

  // Guarded System Maintenance Slide-Over Drawer
  function openMaintenanceDrawer(onAfterReload) {
    if (!drawerWrap || ROLE !== "admin") return;
    prevFocusDrawer = document.activeElement;
    drawerTitle.textContent = "System Maintenance";
    drawerBody.innerHTML =
      '<div class="card subtle" style="margin:0">' +
        '<h3>AI Runtime &amp; Pairing Backup</h3>' +
        '<p class="muted" style="margin-top:0">Reload GPU containers without rebooting, or save a backup of your UniFi Protect camera pairing.</p>' +
        '<div style="display:flex;flex-direction:column;gap:8px">' +
          '<button type="button" class="btn" id="dr-reload-btn">Reload All AI Models &amp; Warm VRAM</button>' +
          '<a class="btn sec" href="/api/backup/download">Download Protect Pairing Backup (.tar.zst)</a>' +
          '<a class="btn sec" href="/system">Open Hardware, Model Cache &amp; Live Logs →</a>' +
        '</div>' +
      '</div>' +
      '<div class="card subtle" style="margin:0">' +
        '<h3>Appliance Power</h3>' +
        '<p class="muted" style="margin-top:0">Guarded power controls require typed confirmation so a mis-tap never interrupts live rooms.</p>' +
        '<div class="row">' +
          '<button type="button" class="btn-ghost warn-hover" id="dr-reboot-btn" style="flex:1;justify-content:center">Restart Appliance...</button>' +
          '<button type="button" class="btn-ghost danger-hover" id="dr-shutdown-btn" style="flex:1;justify-content:center">Power Off...</button>' +
        '</div>' +
      '</div>';
    drawerWrap.classList.add("open");
    setTimeout(() => { const rb = document.getElementById("dr-reload-btn"); if (rb) rb.focus(); }, 30);
    document.getElementById("dr-reload-btn").onclick = () => triggerReload(onAfterReload);
    document.getElementById("dr-reboot-btn").onclick = () => { closeDrawer(); triggerReboot(); };
    document.getElementById("dr-shutdown-btn").onclick = () => { closeDrawer(); triggerShutdown(); };
  }

  // Docked Slide-Over Camera Inspector Sheet (Overview -> Timeline Bridge + MediaMTX Live WebRTC & Re-Publish)
  async function openCameraInspector(cam, videoDecodeMode, mtxSummary) {
    if (!drawerWrap || !cam) return;
    prevFocusDrawer = document.activeElement;
    const cid = cam.device_id || cam.camera_id || cam.name;
    const hasSpeech = (cam.features || []).includes("AU");
    const humanStream = formatStreamLabel(cam.stream);
    const decTxt = String(videoDecodeMode || cam.video_decode || "GPU NVDEC").includes("CPU")
      ? "Software Video Decode · Real-Time AI Pipeline"
      : "Hardware NVDEC Active · Real-Time CUDA Pipeline";
    drawerTitle.textContent = cam.name || cid;

    const statusBadge = cam.online
      ? '<span class="badge ok"><span class="sdot ok"></span>Streaming · ' + Number(cam.lag_ms || 0) + ' ms</span>'
      : '<span class="badge warn"><span class="sdot warn"></span>Waiting for video</span>';
    const caps = (cam.features || []).map(f => '<span class="tag ' + (f === "AU" ? "speech" : "on") + '">' + esc(formatCapLabel(f)) + '</span>').join("") || '<span class="muted">Standard</span>';

    const mtx = mtxSummary || {};
    const camMtx = cam.mediamtx || {};
    const urls = resolveBrowserStreamUrls(camMtx.urls || {});
    const mtxOn = mtx.enabled !== false && Boolean(camMtx.slug);
    const canPreview = Boolean(mtxOn && camMtx.republish_enabled && (mtx.webrtc_preview_enabled !== false) && urls.webrtc_browser && !mtx.auth_required);

    let mtxCardHtml = "";
    if (camMtx && camMtx.slug) {
      const mtxBadge = !mtxOn
        ? '<span class="badge muted">Relay Disabled</span>'
        : (camMtx.republish_enabled
            ? '<span class="badge ' + (camMtx.mtx_ready ? 'ok' : 'info') + '">/' + esc(camMtx.slug) + (camMtx.external_readers ? (' · ' + camMtx.external_readers + ' viewer' + (camMtx.external_readers > 1 ? 's' : '')) : '') + '</span>'
            : '<span class="badge muted">GPU Internal Only</span>');
      const copyPills = [];
      for (const [k, lbl] of [["rtsp", "RTSP"], ["webrtc", "WebRTC"], ["hls", "LL-HLS"], ["srt", "SRT"], ["rtmp", "RTMP"]]) {
        if (urls[k]) {
          copyPills.push('<button type="button" class="btn sec sm" data-copy-url="' + esc(urls[k]) + '">Copy ' + lbl + '</button>');
        }
      }
      const fwdHtml = camMtx.forward_active
        ? '<div class="muted" style="margin-top:6px">Outbound Push: <code>' + esc(camMtx.forward_dest_redacted || "active") + '</code></div>'
        : '';
      const tracksHtml = (camMtx.tracks && camMtx.tracks.length)
        ? '<span class="muted num">Tracks: ' + esc(camMtx.tracks.join(" + ")) + '</span>'
        : '<span class="muted">' + (camMtx.routed_via_mediamtx ? 'Single-pull MediaMTX → GPU NVDEC' : 'Direct upstream feed') + '</span>';

      const adminQuickEdit = ROLE === "admin"
        ? '<details style="margin-top:10px;border-top:1px solid var(--line);padding-top:8px">' +
            '<summary style="cursor:pointer;font-size:12.5px;font-weight:600;color:var(--accent)">Configure Stream Endpoint &amp; Outbound Push</summary>' +
            '<div style="display:flex;flex-direction:column;gap:8px;margin-top:8px">' +
              '<label style="display:flex;align-items:center;gap:8px;font-size:12.5px;font-weight:600;cursor:pointer">' +
                '<input type="checkbox" id="insp-mtx-repub"' + (camMtx.republish_enabled ? ' checked' : '') + '/> Re-publish camera feed on LAN (RTSP / WebRTC / HLS / SRT)</label>' +
              '<div class="row" style="gap:6px">' +
                '<div class="field" style="min-width:130px"><label>Stream Path Slug</label><input type="text" id="insp-mtx-slug" value="' + esc(camMtx.slug || "") + '" placeholder="e.g. front-lobby"/></div>' +
                '<div class="field" style="flex:2;min-width:180px"><label>Outbound Push Endpoint (Optional)</label><input type="text" id="insp-mtx-push" value="" placeholder="rtsp://192.168.1.50:8554/' + esc(camMtx.slug || "stream") + '"/></div>' +
              '</div>' +
              '<div class="row" style="justify-content:space-between;align-items:center">' +
                '<a href="/config?tab=mediamtx" style="font-size:12px;font-weight:600;color:var(--accent);text-decoration:none">All Video Relay Settings →</a>' +
                '<button type="button" class="btn sm" id="insp-mtx-save">Apply Live</button>' +
              '</div>' +
              '<div id="insp-mtx-msg" class="help-hint"></div>' +
            '</div>' +
          '</details>'
        : '';

      mtxCardHtml =
        '<div class="card subtle" style="margin:0;padding:12px 14px">' +
          '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">' +
            '<h3 style="margin:0">Video Stream Relay (MediaMTX)</h3>' +
            mtxBadge +
          '</div>' +
          '<div style="margin-bottom:8px">' + tracksHtml + '</div>' +
          (canPreview
            ? '<div style="margin-bottom:8px;display:flex;gap:6px;flex-wrap:wrap">' +
                '<button type="button" class="btn sm" id="insp-webrtc-toggle">Watch Live WebRTC Stream</button>' +
                '<a class="btn sec sm" target="_blank" rel="noopener" href="' + esc(urls.webrtc_browser) + '">Open Player ↗</a>' +
              '</div>' +
              '<div id="insp-webrtc-box" style="display:none;margin-bottom:8px;aspect-ratio:16/9;background:#0b0e14;border-radius:10px;overflow:hidden;border:1px solid var(--line-strong)"></div>'
            : (mtx.auth_required && urls.webrtc_browser
                ? '<div style="margin-bottom:8px"><a class="btn sec sm" target="_blank" rel="noopener" href="' + esc(urls.webrtc_browser) + '">Open Auth-Protected WebRTC Stream ↗</a></div>'
                : '')) +
          (copyPills.length ? '<div style="display:flex;gap:6px;flex-wrap:wrap">' + copyPills.join("") + '</div>' : '') +
          fwdHtml +
          adminQuickEdit +
        '</div>';
    }

    const renameCardHtml = ROLE === "admin"
      ? '<div class="card subtle" style="margin:0;padding:12px 14px">' +
          '<h3 style="margin-top:0">Friendly Room Name</h3>' +
          '<div class="row" style="gap:6px;flex-wrap:nowrap">' +
            '<input type="text" id="insp-room-name" aria-label="Friendly Room Name" value="' + esc(cam.name || "") + '" style="flex:1" placeholder="e.g. Mediation Suite A"/>' +
            '<button type="button" class="btn sec" id="insp-room-save">Save Name</button>' +
          '</div>' +
          '<div id="insp-room-msg" class="help-hint"></div>' +
        '</div>'
      : '';

    drawerBody.innerHTML =
      '<div class="insp-stream-preview">' +
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px">' +
          statusBadge +
          '<span style="font-size:11.5px;font-weight:600;color:#a6afc0">Port ' + esc(cam.port_index || 1) + ' · ' + esc(humanStream) + '</span>' +
        '</div>' +
        '<div style="margin-top:14px">' +
          '<div style="font-size:13px;font-weight:600;color:#f5f5f7">' + (cam.online ? decTxt : "RTSP Relay Reconnecting Automatically") + '</div>' +
          '<div style="font-size:11.5px;color:#969dab;margin-top:2px">Video recordings stay on your UniFi Protect NVR · Device <code>' + esc(cid) + '</code></div>' +
        '</div>' +
      '</div>' +
      mtxCardHtml +
      '<div class="card subtle" style="margin:0;padding:12px 14px">' +
        '<div style="margin-bottom:6px">' + caps + '</div>' +
        '<div class="muted num">Frames analyzed: ' + Number(cam.analyzed || 0).toLocaleString() + ' · Smart events: ' + Number(cam.events || 0).toLocaleString() + '</div>' +
        '<div class="row" style="margin-top:10px;gap:8px">' +
          '<a class="btn" id="insp-open-tl" style="flex:1" href="/timeline?camera=' + encodeURIComponent(cid) + '">Open 24h Timeline →</a>' +
          (hasSpeech
            ? '<a class="btn sec" style="flex:1" href="/adhoc?camera=' + encodeURIComponent(cid) + '">Session Copy</a>'
            : '<a class="btn-ghost" href="/adhoc?camera=' + encodeURIComponent(cid) + '">Activity Export</a>') +
        '</div>' +
      '</div>' +
      renameCardHtml +
      '<div id="insp-activity-box" class="card subtle" style="margin:0;padding:12px 14px"><div class="muted">Loading today\'s conversations &amp; room activity...</div></div>';
    linkFieldLabels(drawerBody);
    drawerWrap.classList.add("open");
    setTimeout(() => { const tlBtn = document.getElementById("insp-open-tl"); if (tlBtn) tlBtn.focus(); }, 30);

    drawerBody.querySelectorAll("[data-copy-url]").forEach(btn => {
      btn.onclick = () => copyTextToClipboard(btn.getAttribute("data-copy-url"), btn);
    });

    const webrtcBtn = document.getElementById("insp-webrtc-toggle");
    const webrtcBox = document.getElementById("insp-webrtc-box");
    if (webrtcBtn && webrtcBox && urls.webrtc_browser) {
      webrtcBtn.onclick = () => {
        const openNow = webrtcBox.style.display === "none";
        if (openNow) {
          webrtcBox.style.display = "block";
          webrtcBox.innerHTML = '<iframe src="' + esc(urls.webrtc_browser) + '" title="Live WebRTC Stream" allow="autoplay; fullscreen" style="width:100%;height:100%;border:0;display:block"></iframe>';
          webrtcBtn.textContent = "Stop Live Preview";
        } else {
          webrtcBox.querySelectorAll("iframe").forEach(f => { f.src = "about:blank"; f.remove(); });
          webrtcBox.style.display = "none";
          webrtcBtn.textContent = "Watch Live WebRTC Stream";
        }
      };
    }

    if (ROLE === "admin" && document.getElementById("insp-mtx-save")) {
      apiJson("/api/mediamtx/state").then(r => {
        if (!r.ok || !r.data || !r.data.mediamtx) return;
        const hit = (r.data.mediamtx.cameras || []).find(x => x.camera_id === (camMtx.camera_id || String(cid).toUpperCase()));
        const pushEl = document.getElementById("insp-mtx-push");
        if (hit && pushEl && hit.push_url) pushEl.value = hit.push_url;
      }).catch(() => {});

      document.getElementById("insp-mtx-save").onclick = async () => {
        const msgBox = document.getElementById("insp-mtx-msg");
        msgBox.textContent = "Applying live stream endpoint...";
        const camUpdate = {
          camera_id: camMtx.camera_id || cid,
          republish_enabled: document.getElementById("insp-mtx-repub").checked,
          slug: document.getElementById("insp-mtx-slug").value.trim(),
          push_url: document.getElementById("insp-mtx-push").value.trim()
        };
        const r = await apiJson("/api/mediamtx/save", { method: "POST", json: { cameras: [camUpdate] } });
        if (!r.ok) {
          msgBox.textContent = r.data.error || "Could not update endpoint.";
          return;
        }
        const newMtx = r.data.mediamtx || mtx;
        const updatedCamMtx = (newMtx.cameras || []).find(x => x.camera_id === (camMtx.camera_id || String(cid).toUpperCase()));
        if (updatedCamMtx) {
          const refreshedCam = Object.assign({}, cam, { mediamtx: updatedCamMtx });
          openCameraInspector(refreshedCam, videoDecodeMode, newMtx);
        } else {
          msgBox.textContent = r.data.message || "Updated live.";
        }
      };
    }

    const saveBtn = document.getElementById("insp-room-save");
    if (saveBtn) {
      saveBtn.onclick = async () => {
        const val = document.getElementById("insp-room-name").value.trim();
        if (!val) return;
        // Omit enabled so existing Daily Digest inclusion flag is preserved untouched!
        const r = await apiJson("/api/settings/room", { method: "POST", json: { camera_id: cid, room_name: val } });
        const m = document.getElementById("insp-room-msg");
        m.textContent = r.ok ? "Saved friendly room name." : (r.data.error || "Could not save.");
        if (r.ok) drawerTitle.textContent = val;
      };
    }

    try {
      const tl = await apiJson("/api/timeline?camera=" + encodeURIComponent(cid));
      const cdata = ((tl.data && tl.data.cameras) || [])[0];
      const box = document.getElementById("insp-activity-box");
      if (!box) return;
      if (!cdata || (!cdata.day_speech_count && !cdata.day_action_count)) {
        box.innerHTML = '<h3 style="margin-top:0">Today\'s Room Activity</h3><div class="muted">No speech transcripts or room events recorded today yet.</div>';
      } else {
        const recent = (cdata.raw_script || []).slice(-6).reverse();
        box.innerHTML =
          '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">' +
            '<h3 style="margin:0">Today (' + esc(tl.data.date) + ')</h3>' +
            '<span class="badge ok">' + cdata.day_speech_count + ' speech · ' + cdata.day_action_count + ' activity</span>' +
          '</div>' +
          '<div style="display:flex;flex-direction:column;gap:6px">' +
            recent.map(item =>
              '<div style="font-size:12.5px;padding:7px 9px;border-radius:8px;background:var(--surface)">' +
              '<span class="muted num">' + esc(item.clock) + '</span> · ' +
              (item.entry_type === "speech" ? '<strong>Speech:</strong> ' : '<span class="muted">' + esc(item.kind) + ':</span> ') +
              esc(item.text.slice(0, 140)) + '</div>'
            ).join("") +
          '</div>';
      }
    } catch (_e) {}
  }

  function inspectAndConfirmRestore(staged, onDone) {
    const warns = (staged.warnings || []).map(w => '<div class="alert warn" style="margin:6px 0">' + esc(w) + '</div>').join("");
    const files = (staged.files || []).map(f => "<code>" + esc(f) + "</code>").join(", ") || "none";
    const html =
      '<div style="display:flex;flex-direction:column;gap:6px">' +
      '<div><strong>Backup Archive:</strong> <code>' + esc(staged.archive) + '</code></div>' +
      '<div><strong>Created On:</strong> ' + esc(staged.source_host) + ' · ' + esc(staged.created) + '</div>' +
      '<div><strong>UniFi Protect Console IP:</strong> <code>' + esc(staged.controller_ip) + '</code> (current: <code>' + esc(staged.local_controller_ip) + '</code>)</div>' +
      '<div><strong>Pairing Files (' + (staged.files || []).length + '):</strong> ' + files + '</div>' +
      '<div class="muted">A rollback copy of your current pairing is saved automatically before restoring.</div>' +
      warns +
      '</div>';
    openConfirm({
      title: "Confirm UniFi Protect Pairing Restore",
      html: html,
      confirmLabel: "Restore Pairing & Reload",
      onCancel: () => {
        apiJson("/api/backup/cancel-restore", { method: "POST", json: { restore_token: staged.restore_token } }).catch(() => {});
      },
      onConfirm: async (showErr) => {
        const r = await apiJson("/api/backup/apply-restore", {
          method: "POST",
          json: { restore_token: staged.restore_token, confirm: true }
        });
        if (!r.ok) { showErr(r.data.error || "Restore failed"); return; }
        watchJob(r.data.job, { onDone: onDone });
      }
    });
  }

  // Shared SVG Ring Gauge & Silicon Hardware Card Builder (used on Overview & System)
  const CIRC = 2 * Math.PI * 22;
  function ringSvg(pct, label, levelOverride) {
    const p = Math.max(0, Math.min(100, Number(pct) || 0));
    const offset = CIRC * (1 - p / 100);
    const lvl = levelOverride || (p >= 93 ? "danger" : (p >= 80 ? "warn" : "ok"));
    return '<div class="ring-item">' +
      '<div class="ring-box">' +
        '<svg class="ring-svg" viewBox="0 0 56 56">' +
          '<circle class="ring-bg" cx="28" cy="28" r="22"/>' +
          '<circle class="ring-fg ' + lvl + '" cx="28" cy="28" r="22" stroke-dasharray="' + CIRC.toFixed(1) + '" stroke-dashoffset="' + offset.toFixed(1) + '"/>' +
        '</svg>' +
        '<span class="ring-num">' + p.toFixed(0) + '%</span>' +
      '</div>' +
      '<span class="ring-cap">' + esc(label) + '</span>' +
    '</div>';
  }

  function buildHardwareCardsHtml(d, showSystemLink) {
    const gpus = d.gpus || [];
    const sys = d.system || {};
    const st = sys.storage || {};
    let hwHtml = "";
    for (const g of gpus) {
      const slotWarn = g.slot_warning
        ? '<div class="alert warn" style="padding:7px 10px;margin:6px 0 8px;font-size:12px">PCIe x' + esc(g.width_cur) +
          ' slot detected (card supports x' + esc(g.width_max) + ') — move to a x16 or x4 slot for full bandwidth.</div>'
        : "";
      const vTot = Math.max(1, Number(g.vram_total_mib || 1));
      const procs = g.processes || [];
      let segsHtml = "";
      let legHtml = "";
      for (const p of procs) {
        const pct = Math.min(100, (100 * Number(p.mem_mib || 0)) / vTot);
        const cls = p.name === "keystone" ? "ks" : (p.name === "ollama" ? "ol" : (p.name === "whisper" ? "wh" : "ot"));
        const col = cls === "ks" ? "#006fff" : (cls === "ol" ? "#8b5cf6" : (cls === "wh" ? "#10b981" : "#f59e0b"));
        segsHtml += '<div class="vram-seg ' + cls + '" style="width:' + pct.toFixed(1) + '%"></div>';
        legHtml += '<span><span class="leg-dot" style="background:' + col + '"></span>' + esc(p.name) + ' ' + (Number(p.mem_mib) / 1024).toFixed(1) + ' GiB</span>';
      }
      if (!procs.length && g.vram_used_mib > 0) {
        segsHtml = '<div class="vram-seg ks" style="width:' + Number(g.vram_pct).toFixed(1) + '%"></div>';
      }
      legHtml += '<span><span class="leg-dot" style="background:var(--surface-3)"></span>Free ' + (Number(g.vram_free_mib) / 1024).toFixed(1) + ' GiB</span>';

      hwHtml += '<div class="card" style="margin:0">' +
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">' +
          '<h3 style="margin:0">GPU ' + esc(g.index) + ' · ' + esc(g.name) + '</h3>' +
          '<span class="badge info">' + esc(g.role === "KEYSTONE" ? "Vision + NVDEC" : (g.role === "VLM+WHISPER" ? "Speech + Captions" : "Unified AI")) + '</span>' +
        '</div>' +
        '<div class="muted num" style="margin-top:3px">PCIe Gen' + esc(g.gen_cur) + ' x' + esc(g.width_cur) +
          (g.temp_c != null ? ' · ' + g.temp_c + '°C' : '') +
          (g.pwr_w != null ? ' · ' + Number(g.pwr_w).toFixed(0) + 'W' : '') +
          (g.fan_pct != null ? ' · Fan ' + g.fan_pct + '%' : '') + '</div>' +
        slotWarn +
        '<div class="rings-row">' +
          ringSvg(g.sm_pct, "Compute") +
          ringSvg(g.dec_pct, "NVDEC") +
          ringSvg(g.vram_pct, "VRAM", g.vram_pct >= 96 ? "danger" : (g.vram_pct >= 92 ? "warn" : "ok")) +
        '</div>' +
        '<div class="muted num" style="display:flex;justify-content:space-between"><span>Permanent VRAM Residency</span><span>' + (Number(g.vram_used_mib)/1024).toFixed(1) + ' / ' + (Number(g.vram_total_mib)/1024).toFixed(1) + ' GiB</span></div>' +
        '<div class="vram-seg-track">' + segsHtml + '</div>' +
        '<div class="vram-legend">' + legHtml + '</div>' +
      '</div>';
    }

    const nvmeBadge = st.passed === false
      ? '<span class="badge danger">SMART Alert</span>'
      : (st.passed === true ? '<span class="badge ok">SMART Healthy</span>' : '<span class="badge muted">' + esc(d.driver_badge) + '</span>');
    const nvmeMeta = [];
    if (st.model) nvmeMeta.push(st.model);
    if (st.percentage_used != null) nvmeMeta.push((100 - Math.min(100, st.percentage_used)) + "% life remaining");
    if (st.temp_c != null) nvmeMeta.push(st.temp_c + "°C");
    nvmeMeta.push(st.disk_free_gib + " / " + st.disk_total_gib + " GiB free");

    hwHtml += '<div class="card" style="margin:0">' +
      '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">' +
        '<h3 style="margin:0">Host Silicon &amp; Storage</h3>' + nvmeBadge +
      '</div>' +
      '<div class="muted" style="margin-top:3px">' + esc(sys.cpu_name || "CPU") + ' (' + esc(sys.cpu_threads || 1) + ' threads)' + (sys.cpu_temp_c ? ' · ' + sys.cpu_temp_c + '°C' : '') + '</div>' +
      '<div class="rings-row">' +
        ringSvg(sys.cpu_pct, "CPU") +
        ringSvg(sys.mem_pct, "Memory") +
        ringSvg(st.disk_total_gib > 0 ? (100 * (st.disk_total_gib - st.disk_free_gib) / st.disk_total_gib) : 0, "Storage") +
      '</div>' +
      '<div class="muted num">' + esc(nvmeMeta.join(" · ")) + '</div>' +
      (showSystemLink && ROLE === "admin"
        ? '<div style="margin-top:10px;display:flex;justify-content:space-between;align-items:center">' +
            '<span class="muted">' + ((d.models && d.models.length) ? (d.models.filter(m => m.state !== "DISABLED").length + " of " + d.models.length + " Local AI Pipelines Active") : "Local AI Pipelines Ready") + '</span>' +
            '<a href="/system" style="font-size:12.5px;font-weight:600;color:var(--accent);text-decoration:none">AI Engines &amp; Logs →</a>' +
          '</div>'
        : '') +
    '</div>';
    return hwHtml;
  }

  return {
    csrf: CSRF,
    role: ROLE,
    esc: esc,
    formatStreamLabel: formatStreamLabel,
    formatCapLabel: formatCapLabel,
    copyTextToClipboard: copyTextToClipboard,
    resolveBrowserStreamUrls: resolveBrowserStreamUrls,
    ringSvg: ringSvg,
    buildHardwareCardsHtml: buildHardwareCardsHtml,
    apiJson: apiJson,
    openSearch: openSearch,
    openConfirm: openConfirm,
    closeModal: closeModal,
    closeDrawer: closeDrawer,
    watchJob: watchJob,
    triggerReload: triggerReload,
    triggerReboot: triggerReboot,
    triggerShutdown: triggerShutdown,
    openMaintenanceDrawer: openMaintenanceDrawer,
    openCameraInspector: openCameraInspector,
    inspectAndConfirmRestore: inspectAndConfirmRestore
  };
})();
</script>
"""


# ----------------------------------------------------------------------
# 1. Overview & Interactive SVG Cubic-Bezier UniFi Topology (/ & /monitor)
# ----------------------------------------------------------------------

_OVERVIEW_JS = r"""
(function() {
  const esc = KSConsole.esc;
  let liveOn = true;
  let timer = null;
  let latestSnap = null;
  let camFilter = "all";
  let camSearch = "";

  // Signature caches so 2-second polling never tears down unchanged DOM or hover/focus states
  let sigVerdictAct = "";
  let sigAlerts = "";
  let sigHeroes = "";
  let sigTopo = "";
  let sigCams = "";
  let sigHw = "";

  function svgLink1to1(warn, proto) {
    const cls = warn ? "topo-path-flow warn" : "topo-path-flow";
    return '<div class="topo-link" aria-hidden="true">' +
      '<svg class="topo-svg" viewBox="0 0 66 126">' +
        '<path class="topo-path-base" d="M 0 63 C 22 63, 44 63, 66 63"/>' +
        '<path class="' + cls + '" d="M 0 63 C 22 63, 44 63, 66 63"/>' +
      '</svg>' +
      '<span class="topo-proto">' + esc(proto) + '</span>' +
    '</div>';
  }

  function svgLink1to2(warnTop, warnBot, proto) {
    return '<div class="topo-link" aria-hidden="true">' +
      '<svg class="topo-svg" viewBox="0 0 66 126">' +
        '<path class="topo-path-base" d="M 0 63 L 32 63 C 46 63, 44 30, 66 30"/>' +
        '<path class="topo-path-base" d="M 0 63 L 32 63 C 46 63, 44 96, 66 96"/>' +
        '<path class="topo-path-flow' + (warnTop ? ' warn' : '') + '" d="M 0 63 L 32 63 C 46 63, 44 30, 66 30"/>' +
        '<path class="topo-path-flow' + (warnBot ? ' warn' : '') + '" d="M 0 63 L 32 63 C 46 63, 44 96, 66 96"/>' +
      '</svg>' +
      '<span class="topo-proto" style="left:4px">' + esc(proto) + '</span>' +
    '</div>';
  }

  function svgLink2toN(gpuCount, proto) {
    if (gpuCount >= 2) {
      return '<div class="topo-link" aria-hidden="true">' +
        '<svg class="topo-svg" viewBox="0 0 66 126">' +
          '<path class="topo-path-base" d="M 0 30 C 24 30, 42 30, 66 30"/>' +
          '<path class="topo-path-base" d="M 0 96 C 24 96, 42 96, 66 96"/>' +
          '<path class="topo-path-flow" d="M 0 30 C 24 30, 42 30, 66 30"/>' +
          '<path class="topo-path-flow" d="M 0 96 C 24 96, 42 96, 66 96"/>' +
        '</svg>' +
        '<span class="topo-proto">' + esc(proto) + '</span>' +
      '</div>';
    }
    return '<div class="topo-link" aria-hidden="true">' +
      '<svg class="topo-svg" viewBox="0 0 66 126">' +
        '<path class="topo-path-base" d="M 0 30 C 34 30, 38 63, 66 63"/>' +
        '<path class="topo-path-base" d="M 0 96 C 34 96, 38 63, 66 63"/>' +
        '<path class="topo-path-flow" d="M 0 30 C 34 30, 38 63, 66 63"/>' +
        '<path class="topo-path-flow" d="M 0 96 C 34 96, 38 63, 66 63"/>' +
      '</svg>' +
      '<span class="topo-proto">' + esc(proto) + '</span>' +
    '</div>';
  }

  function renderCamerasTable(d, force) {
    const cams = (d && d.cameras) || [];
    const onlineCnt = cams.filter(c => c.online).length;
    document.getElementById("ov-cams-badge").textContent = onlineCnt + " of " + cams.length + " streaming";

    const q = camSearch.trim().toLowerCase();
    const filtered = cams.filter(c => {
      if (camFilter === "attention" && c.online && c.lag_ms <= 500) return false;
      if (camFilter === "port1" && Number(c.port_index || 1) !== 1) return false;
      if (camFilter === "port2" && Number(c.port_index || 1) !== 2) return false;
      if (camFilter === "speech" && !(c.features || []).includes("AU")) return false;
      if (q && !(String(c.name || "").toLowerCase().includes(q) || String(c.device_id || "").toLowerCase().includes(q))) return false;
      return true;
    }).sort((a, b) => {
      if (a.online !== b.online) return a.online ? 1 : -1;
      return a.index - b.index;
    });

    const nextSig = camFilter + "|" + q + "|" + JSON.stringify(filtered.map(c => [c.device_id, c.name, c.port_index, c.stream, c.features, c.events, c.online, c.lag_ms, c.mediamtx && c.mediamtx.slug, c.mediamtx && c.mediamtx.republish_enabled, c.mediamtx && c.mediamtx.forward_active]));
    if (!force && nextSig === sigCams) return;
    sigCams = nextSig;

    const tbody = document.getElementById("ov-cams-tbody");
    if (!cams.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted">No cameras paired yet. Adopt the Virtual AI Port in UniFi Protect → Devices and pair up to 10 cameras per port.</td></tr>';
      return;
    }
    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted">No cameras match the active filter.</td></tr>';
      return;
    }
    const mtxGlobalOn = !(d && d.mediamtx && d.mediamtx.enabled === false);
    tbody.innerHTML = filtered.map((c, idx) => {
      const cm = c.mediamtx || {};
      const mtxPills = (mtxGlobalOn && cm.slug && cm.republish_enabled)
        ? (' <span class="tag on" title="Re-published via MediaMTX">/' + esc(cm.slug) + '</span>' +
           (cm.forward_active ? '<span class="tag party" title="Outbound push active">Push</span>' : ''))
        : '';
      const caps = ((c.features || []).map(f =>
        '<span class="tag ' + (f === "AU" ? "speech" : "on") + '">' + esc(KSConsole.formatCapLabel(f)) + '</span>'
      ).join("") || '<span class="muted">—</span>') + mtxPills;
      const stHtml = c.online
        ? '<span class="badge ' + (c.lag_ms > 500 ? 'warn' : 'ok') + '"><span class="sdot ' + (c.lag_ms > 500 ? 'warn' : 'ok') + '"></span>' + Number(c.lag_ms) + ' ms</span>'
        : '<span class="badge warn"><span class="sdot warn"></span>No Signal</span>';
      return '<tr class="clickable-row" tabindex="0" role="button" aria-label="Inspect ' + esc(c.name) + '" data-cam-idx="' + idx + '">' +
        '<td><strong>' + esc(c.name) + '</strong></td>' +
        '<td><span class="badge muted">Port ' + esc(c.port_index || 1) + '</span></td>' +
        '<td class="muted num">' + esc(KSConsole.formatStreamLabel(c.stream)) + '</td>' +
        '<td>' + caps + '</td>' +
        '<td class="num">' + Number(c.events || 0).toLocaleString() + '</td>' +
        '<td>' + stHtml + '</td>' +
        '<td style="text-align:right"><span style="color:var(--accent);font-weight:600;font-size:12.5px">Inspect →</span></td>' +
      '</tr>';
    }).join("");

    tbody.querySelectorAll("[data-cam-idx]").forEach(row => {
      const activate = () => {
        const chosen = filtered[Number(row.dataset.camIdx)];
        const decMode = (d && d.totals && d.totals.video_decode) || "GPU NVDEC";
        if (chosen) KSConsole.openCameraInspector(chosen, decMode, d && d.mediamtx);
      };
      row.onclick = activate;
      row.onkeydown = ev => {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); activate(); }
      };
    });
  }

  function renderSnapshot(d) {
    latestSnap = d;
    const v = d.verdict || { level: "ok", headline: "All systems healthy", detail: "" };
    const orb = document.getElementById("ov-verdict-orb");
    orb.className = "verdict-orb " + (v.level === "ok" ? "" : v.level);
    orb.innerHTML = '<svg class="ico lg"><use href="#' + (v.level === "ok" ? "ico-shield" : "ico-alert") + '"/></svg>';
    document.getElementById("ov-verdict-head").textContent = v.headline || "All systems healthy";
    const cleanDetail = String(v.detail || "").replace(/\.+$/, "");
    document.getElementById("ov-verdict-sub").textContent =
      (cleanDetail ? cleanDetail + " · " : "") + "Uptime " + ((d.system && d.system.uptime_human) || "00h 00m") + " · Updated " + (d.timestamp || "");

    const actSig = (v.action_label || "") + "|" + (v.action_href || "");
    if (actSig !== sigVerdictAct) {
      sigVerdictAct = actSig;
      const actWrap = document.getElementById("ov-verdict-act");
      actWrap.innerHTML = "";
      if (v.action_label && v.action_href) {
        if (v.action_href === "#reload") {
          const b = document.createElement("button");
          b.className = "btn sm";
          b.textContent = v.action_label;
          b.onclick = () => KSConsole.triggerReload(fetchNow);
          actWrap.appendChild(b);
        } else if (v.action_href === "#filter-offline") {
          const b = document.createElement("button");
          b.className = "btn sec sm";
          b.textContent = v.action_label;
          b.onclick = () => {
            camFilter = "attention";
            document.querySelectorAll("[data-cam-filter]").forEach(p => p.classList.toggle("active", p.dataset.camFilter === "attention"));
            renderCamerasTable(latestSnap, true);
            document.getElementById("ov-cameras-card").scrollIntoView({ behavior: "smooth" });
          };
          actWrap.appendChild(b);
        } else {
          const a = document.createElement("a");
          a.className = "btn sm";
          a.href = v.action_href;
          a.textContent = v.action_label;
          actWrap.appendChild(a);
        }
      }
    }

    // Active background job & network notice banner (avoid duplicating verdict message)
    let alertsHtml = "";
    if (d.interrupted_network) {
      alertsHtml += '<div class="alert warn" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">' +
        '<span><strong>Network Notice:</strong> ' + esc(d.interrupted_network) + '</span>' +
        '<a class="btn sec sm" href="/config?tab=network">Network Settings</a></div>';
    }
    if (d.active_job && d.active_job.status === "running") {
      alertsHtml += '<div class="alert info" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">' +
        '<span><strong>Task in Progress:</strong> ' + esc(d.active_job.title) + '</span>' +
        '<button type="button" class="btn sm" id="ov-watch-job">View Progress</button></div>';
    }
    if (alertsHtml !== sigAlerts) {
      sigAlerts = alertsHtml;
      document.getElementById("ov-alerts").innerHTML = alertsHtml;
      const wj = document.getElementById("ov-watch-job");
      if (wj && d.active_job) wj.onclick = () => KSConsole.watchJob(d.active_job, { onDone: fetchNow });
    }

    // 4 Hero Cards
    const pr = d.protect || {};
    const cams = d.cameras || [];
    const onlineCams = cams.filter(c => c.online);
    const allCamsOnline = cams.length > 0 && onlineCams.length === cams.length;
    const avgLag = onlineCams.length ? Math.round(onlineCams.reduce((s, c) => s + Number(c.lag_ms || 0), 0) / onlineCams.length) : 0;
    const t = d.totals || {};
    const sys = d.system || {};
    const st = sys.storage || {};
    const gpus = d.gpus || [];
    const maxGpuTemp = gpus.reduce((m, g) => Math.max(m, Number(g.temp_c || 0)), 0);
    const totalPwr = gpus.reduce((s, g) => s + Number(g.pwr_w || 0), 0);

    const heroesHtml =
      '<div class="hero-card">' +
        '<div class="hero-kicker"><span>UniFi Protect Console</span><span class="sdot ' + (pr.aikey_ok && pr.aiport_ok ? 'ok' : 'warn') + '"></span></div>' +
        '<div class="hero-value">' + esc(pr.console_name || "Protect") + ' <span class="muted">v' + esc(pr.protect_version || "?") + '</span></div>' +
        '<div class="hero-meta">AI Key: ' + (pr.aikey_ok ? "Connected" : "Waiting") + ' · Ports: ' + esc(pr.aiport_badge || "WAIT") + ' · Find Anything: ' + (pr.search_db_ok ? "Active" : "Connecting") + '</div>' +
      '</div>' +
      '<div class="hero-card">' +
        '<div class="hero-kicker"><span>Paired Camera Fleet</span><span class="sdot ' + (allCamsOnline ? 'ok' : 'warn') + '"></span></div>' +
        '<div class="hero-value">' + onlineCams.length + ' / ' + cams.length + ' <span class="muted">Streaming</span></div>' +
        '<div class="hero-meta">' + (onlineCams.length ? ('Avg latency ' + avgLag + ' ms · ' + Number(t.smart_events || 0).toLocaleString() + ' smart events') : 'Pair cameras in UniFi Protect') + '</div>' +
      '</div>' +
      '<div class="hero-card">' +
        '<div class="hero-kicker"><span>Local AI &amp; Privacy</span><span class="sdot ' + ((t.cpu_runs || 0) === 0 && d.local_privacy_verified ? 'ok' : 'warn') + '"></span></div>' +
        '<div class="hero-value">' + (d.local_privacy_verified ? '100% On-Premises' : 'External Vision URL') + '</div>' +
        '<div class="hero-meta">' + esc(t.video_decode || "GPU NVDEC") + ' · ' + Number(t.stt_completed || 0).toLocaleString() + ' transcripts · ' + Number(t.cpu_runs || 0) + ' CPU fallbacks</div>' +
      '</div>' +
      '<div class="hero-card">' +
        '<div class="hero-kicker"><span>Silicon &amp; NVMe Storage</span><span class="sdot ' + (st.passed === false ? 'danger' : 'ok') + '"></span></div>' +
        '<div class="hero-value">' + (gpus.length ? (gpus.length + '× NVIDIA GPU') : 'Host') + (maxGpuTemp ? ' · ' + maxGpuTemp.toFixed(0) + '°C' : '') + '</div>' +
        '<div class="hero-meta">' + (totalPwr ? totalPwr.toFixed(0) + 'W GPU draw · ' : '') + 'Free ' + esc(st.disk_free_gib) + ' GiB' + (st.passed === true ? ' · SMART Passed' : '') + '</div>' +
      '</div>';
    if (heroesHtml !== sigHeroes) {
      sigHeroes = heroesHtml;
      document.getElementById("ov-heroes").innerHTML = heroesHtml;
    }

    // Workload-Aligned Spatial UniFi Topology:
    // Top track: Virtual AI Ports <---> KEYSTONE GPU (Vision & NVDEC)
    // Bottom track: Virtual AI Key + DB <---> VLM+WHISPER GPU (Speech & Captions)
    const sortedTopoGpus = gpus.slice().sort((a, b) => {
      const rank = r => (r === "KEYSTONE" ? 0 : (r === "VLM+WHISPER" ? 2 : 1));
      return rank(a.role) - rank(b.role);
    });
    const gpuNodesHtml = sortedTopoGpus.length
      ? sortedTopoGpus.map(g =>
          '<button type="button" class="topo-node" data-topo="gpu">' +
            '<div class="topo-node-head"><span>GPU ' + esc(g.index) + ' · ' + esc(g.name) + '</span><span class="sdot ' + (g.slot_warning ? 'warn' : 'ok') + '"></span></div>' +
            '<div class="topo-node-sub">' + esc(g.role === "KEYSTONE" ? "Vision & NVDEC" : (g.role === "VLM+WHISPER" ? "Speech & Captions" : "All Local AI Pipelines")) +
            ' · ' + Number(g.vram_used_mib / 1024).toFixed(1) + '/' + Number(g.vram_total_mib / 1024).toFixed(1) + ' GiB</div>' +
          '</button>'
        ).join("")
      : '<button type="button" class="topo-node" data-topo="gpu"><div class="topo-node-head"><span>GPU Runtime</span><span class="sdot warn"></span></div><div class="topo-node-sub">' + esc(d.driver_badge) + '</div></button>';

    const mtx = d.mediamtx || {};
    const mtxCounts = mtx.counts || {};
    const mtxNodeHtml = mtx.enabled
      ? '<button type="button" class="topo-node" data-topo="mediamtx">' +
          '<div class="topo-node-head"><span>MediaMTX Stream Hub</span><span class="sdot ' + (mtx.healthy ? 'ok' : 'warn') + '"></span></div>' +
          '<div class="topo-node-sub">' + Number(mtxCounts.streams_online || 0) + ' feeds · ' +
          Number(mtxCounts.republished_ready || 0) + ' LAN' +
          (mtxCounts.forward_targets ? (' · ' + Number(mtxCounts.forward_targets) + ' push') : ' · :' + Number((mtx.ports && mtx.ports.rtsp) || 8554)) +
          '</div>' +
        '</button>'
      : '';

    const topoHtml =
      '<div class="topo-col">' +
        '<button type="button" class="topo-node" data-topo="cams">' +
          '<div class="topo-node-head"><span>Paired Cameras</span><span class="sdot ' + (allCamsOnline ? 'ok' : 'warn') + '"></span></div>' +
          '<div class="topo-node-sub">' + onlineCams.length + ' of ' + cams.length + ' active streams · ' + esc(t.video_decode || "NVDEC") + '</div>' +
        '</button>' +
      '</div>' +
      svgLink1to1(!allCamsOnline, "RTSP") +
      '<div class="topo-col">' +
        '<button type="button" class="topo-node" data-topo="protect">' +
          '<div class="topo-node-head"><span>' + esc(pr.console_name || "UniFi Protect") + '</span><span class="sdot ' + (pr.aikey_ok || pr.aiport_ok ? 'ok' : 'warn') + '"></span></div>' +
          '<div class="topo-node-sub">' + esc(pr.controller_ip || "") + ' · Protect v' + esc(pr.protect_version || "?") + '</div>' +
        '</button>' +
        mtxNodeHtml +
      '</div>' +
      svgLink1to2(!pr.aiport_ok, !(pr.aikey_ok && pr.search_db_ok), "UCP4") +
      '<div class="topo-col">' +
        '<button type="button" class="topo-node" data-topo="aiport">' +
          '<div class="topo-node-head"><span>Virtual AI Port' + ((pr.aiport_total || 1) > 1 ? 's' : '') + '</span><span class="sdot ' + (pr.aiport_ok ? 'ok' : 'warn') + '"></span></div>' +
          '<div class="topo-node-sub">' + esc(pr.aiport_badge || "WAIT") + ' · Objects, Faces, Plates</div>' +
        '</button>' +
        '<button type="button" class="topo-node" data-topo="aikey">' +
          '<div class="topo-node-head"><span>Virtual AI Key + DB</span><span class="sdot ' + (pr.aikey_ok && pr.search_db_ok ? 'ok' : 'warn') + '"></span></div>' +
          '<div class="topo-node-sub">100-Lang Speech · Find Anything</div>' +
        '</button>' +
      '</div>' +
      svgLink2toN(sortedTopoGpus.length || 1, "CUDA") +
      '<div class="topo-col">' + gpuNodesHtml + '</div>';

    if (topoHtml !== sigTopo) {
      sigTopo = topoHtml;
      document.getElementById("ov-topology").innerHTML = topoHtml;
      document.querySelectorAll("[data-topo]").forEach(btn => {
        btn.onclick = () => {
          const k = btn.dataset.topo;
          if (k === "cams") document.getElementById("ov-cameras-card").scrollIntoView({ behavior: "smooth" });
          else if (k === "gpu") document.getElementById("ov-silicon-grid").scrollIntoView({ behavior: "smooth" });
          else if (k === "mediamtx") {
            if (KSConsole.role === "admin") window.location.href = "/config?tab=mediamtx";
            else document.getElementById("ov-cameras-card").scrollIntoView({ behavior: "smooth" });
          } else if (KSConsole.role === "admin") window.location.href = "/config?tab=protect";
        };
      });
    }

    // Cameras table
    renderCamerasTable(d, false);

    // Silicon & NVMe Ring Cards
    const hwHtml = KSConsole.buildHardwareCardsHtml(d, true);
    if (hwHtml !== sigHw) {
      sigHw = hwHtml;
      document.getElementById("ov-silicon-grid").innerHTML = hwHtml;
    }
  }

  async function fetchNow() {
    try {
      const r = await KSConsole.apiJson("/api/monitor/status");
      if (r.ok) renderSnapshot(r.data);
    } catch (_e) {}
  }

  function scheduleNext() {
    if (timer) clearTimeout(timer);
    if (!liveOn) return;
    timer = setTimeout(async () => {
      if (!document.hidden) await fetchNow();
      scheduleNext();
    }, 2000);
  }

  document.querySelectorAll("[data-cam-filter]").forEach(btn => {
    btn.onclick = () => {
      camFilter = btn.dataset.camFilter;
      document.querySelectorAll("[data-cam-filter]").forEach(b => b.classList.toggle("active", b === btn));
      if (latestSnap) renderCamerasTable(latestSnap, true);
    };
  });
  const camSearchEl = document.getElementById("ov-cam-search");
  if (camSearchEl) {
    camSearchEl.addEventListener("input", () => {
      camSearch = camSearchEl.value;
      if (latestSnap) renderCamerasTable(latestSnap, true);
    });
  }

  const pauseBtn = document.getElementById("ov-live-btn");
  if (pauseBtn) {
    pauseBtn.onclick = () => {
      liveOn = !liveOn;
      pauseBtn.innerHTML = '<span class="sdot ' + (liveOn ? 'ok' : '') + '"></span> ' + (liveOn ? "Live" : "Paused");
      if (liveOn) { fetchNow(); scheduleNext(); } else if (timer) { clearTimeout(timer); }
    };
  }

  const initEl = document.getElementById("monitor-init");
  if (initEl) renderSnapshot(JSON.parse(initEl.textContent));
  scheduleNext();
})();
"""


def render_monitor_body(snapshot: dict[str, Any], *, is_admin: bool = True) -> str:
    _ = is_admin
    safe_json = json.dumps(snapshot, ensure_ascii=False).replace("</", "<\\/")
    return f"""
    <div id="ov-alerts"></div>

    <section class="verdict-card">
      <div class="verdict-left">
        <div class="verdict-orb" id="ov-verdict-orb"><svg class="ico lg"><use href="#ico-shield"/></svg></div>
        <div>
          <h2 class="verdict-headline" id="ov-verdict-head">Checking appliance status...</h2>
          <div class="verdict-sub" id="ov-verdict-sub">Verifying local NVIDIA GPUs, UniFi Protect link &amp; storage health...</div>
        </div>
      </div>
      <div class="row" style="align-items:center;gap:8px">
        <div id="ov-verdict-act"></div>
        <button type="button" class="btn-ghost" id="ov-live-btn" title="Toggle 2-second live telemetry"><span class="sdot ok"></span> Live</button>
      </div>
    </section>

    <div class="hero-grid" id="ov-heroes"></div>

    <section class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
        <div>
          <h2 style="margin:0">UniFi Protect AI Topology</h2>
          <div class="muted">Click any node to inspect live streams, pairing settings, or GPU VRAM residency</div>
        </div>
      </div>
      <div class="topo-wrap" id="ov-topology"></div>
    </section>

    <section class="card" id="ov-cameras-card">
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px">
        <div class="row" style="align-items:center;gap:10px">
          <h2 style="margin:0">Paired Cameras &amp; Rooms</h2>
          <span id="ov-cams-badge" class="badge info"></span>
        </div>
        <div class="row" style="align-items:center;gap:8px">
          <input type="text" id="ov-cam-search" placeholder="Filter cameras..." style="min-height:34px;width:185px;font-size:12.5px"/>
          <div class="pills">
            <button type="button" class="pill active" data-cam-filter="all">All</button>
            <button type="button" class="pill" data-cam-filter="attention">Attention</button>
            <button type="button" class="pill" data-cam-filter="speech">Speech Rooms</button>
            <button type="button" class="pill" data-cam-filter="port1">Port 1</button>
            <button type="button" class="pill" data-cam-filter="port2">Port 2</button>
          </div>
        </div>
      </div>
      <div style="overflow-x:auto">
        <table>
          <thead><tr><th>Room / Camera</th><th>Port</th><th>Stream</th><th>Active AI</th><th>Events</th><th>Status &amp; Latency</th><th></th></tr></thead>
          <tbody id="ov-cams-tbody"></tbody>
        </table>
      </div>
    </section>

    <div class="hw-grid" id="ov-silicon-grid"></div>

    <script id="monitor-init" type="application/json">{safe_json}</script>
    <script>{_OVERVIEW_JS}</script>
    """


# ----------------------------------------------------------------------
# 2. Dedicated System, Silicon Rings, 15 AI Engines & Live Logs (/system)
# ----------------------------------------------------------------------

_SYSTEM_JS = r"""
(function() {
  const esc = KSConsole.esc;
  const INIT = JSON.parse(document.getElementById("system-init").textContent);

  function renderSystem(snap, cacheList) {
    // 1. Live GPU & Host NVMe Ring Cards
    const hwEl = document.getElementById("sys-hw-grid");
    if (hwEl) hwEl.innerHTML = KSConsole.buildHardwareCardsHtml(snap, false);

    // 2. 4x2 Lifetime Inference Counters
    const t = snap.totals || {};
    const tiles = [
      ["CUDA GPU Inferences", Number(t.gpu_runs || 0).toLocaleString(), (t.cpu_runs || 0) + " CPU fallbacks"],
      ["Hardware Video Decode", t.video_decode || "GPU NVDEC", (t.paired_cameras || 0) + " paired · " + Number(t.frames_analyzed || 0).toLocaleString() + " frames"],
      ["Smart Detections", Number(t.smart_events || 0).toLocaleString() + " events", Number(t.object_runs || 0).toLocaleString() + " detector scans"],
      ["Package Verification", Number(t.package_hits || 0).toLocaleString() + " packages", Number(t.package_scans || 0).toLocaleString() + " scans"],
      ["License Plates (LPR)", Number(t.lpr_plates || 0).toLocaleString() + " plates", Number(t.lpr_frames || 0).toLocaleString() + " frames · " + (t.lpr_last_ms || 0) + " ms"],
      ["Faces & Super-Res", Number(t.face_matches || 0).toLocaleString() + " matched", Number(t.gfpgan_enhanced || 0).toLocaleString() + " enhanced crops"],
      ["Speech & Audio", Number(t.stt_completed || 0).toLocaleString() + " transcripts", Number(t.vad_frames || 0).toLocaleString() + " VAD · " + Number(t.yamnet_windows || 0).toLocaleString() + " alarms"],
      ["Semantic Search", Number(t.clip_runs || 0).toLocaleString() + " embeddings", "Backfill: " + Number(t.retro_completed || 0).toLocaleString() + " indexed"]
    ];
    document.getElementById("sys-kpis").innerHTML = tiles.map(x =>
      '<div class="kpi-tile"><div class="kpi-label">' + esc(x[0]) + '</div><div class="kpi-val">' + esc(x[1]) + '</div><div class="kpi-sub">' + esc(x[2]) + '</div></div>'
    ).join("");

    // 3. 15 AI Pipelines
    const models = snap.models || [];
    const readyCnt = models.filter(m => m.state === "VRAM READY").length;
    const runtimeActive = readyCnt > 0 || Number(t.gpu_runs || 0) > 0;
    document.getElementById("sys-models-badge").textContent = readyCnt + " resident in VRAM";
    document.getElementById("sys-models-tbody").innerHTML = models.length
      ? models.map(m =>
          '<tr>' +
            '<td><strong>' + esc(m.name) + '</strong></td>' +
            '<td><span class="badge ' + esc(m.engine_level || "info") + '">' + esc(m.engine) + '</span></td>' +
            '<td><span class="badge ' + esc(m.state_level || "muted") + '">' + esc(m.friendly_state || m.state) + '</span></td>' +
            '<td class="num">' + Number(m.runs || 0).toLocaleString() + '</td>' +
            '<td class="num">' + (m.errors > 0 ? '<span class="badge danger">' + m.errors + '</span>' : '0') + '</td>' +
            '<td class="muted">' + esc(m.last) + '</td>' +
          '</tr>'
        ).join("")
      : '<tr><td colspan="6" class="muted">Waiting for Keystone runtime telemetry...</td></tr>';

    // 4. Offline AI Model Cache (reconciled with container-resident runtime so containerized volumes never show false warnings)
    const mc = cacheList || [];
    const diskReady = mc.filter(m => m.ready).length;
    document.getElementById("sys-cache-badge").textContent = diskReady === mc.length && mc.length > 0
      ? (diskReady + " / " + mc.length + " verified on disk")
      : (runtimeActive ? (readyCnt + " active in VRAM · " + diskReady + " host-cached") : (diskReady + " / " + mc.length + " verified on disk"));
    document.getElementById("sys-cache-tbody").innerHTML = mc.map(m => {
      const stCls = m.ready ? "ok" : (runtimeActive ? "info" : "warn");
      const stLbl = m.ready ? "Verified on Disk" : (runtimeActive ? "Active in Container" : "Not Downloaded");
      return '<tr><td><strong>' + esc(m.name) + '</strong></td><td><code>' + esc(m.kind) + '</code></td>' +
        '<td><span class="badge ' + stCls + '">' + stLbl + '</span></td>' +
        '<td class="num">' + (m.size_mb > 0 ? Number(m.size_mb).toFixed(1) + ' MB' : 'Container') + '</td></tr>';
    }).join("");
  }

  async function refreshAll() {
    const [sRes, cRes] = await Promise.all([
      KSConsole.apiJson("/api/monitor/status"),
      KSConsole.apiJson("/api/config/state")
    ]);
    if (sRes.ok && cRes.ok) {
      renderSystem(sRes.data, (cRes.data.hardware || {}).models_cache || []);
    }
  }

  document.getElementById("sys-reload-btn").onclick = () => KSConsole.triggerReload(refreshAll);
  document.getElementById("sys-reboot-btn").onclick = () => KSConsole.triggerReboot();
  document.getElementById("sys-shutdown-btn").onclick = () => KSConsole.triggerShutdown();
  document.getElementById("sys-refresh-btn").onclick = refreshAll;

  document.querySelectorAll("[data-sys-mact]").forEach(btn => {
    btn.onclick = async () => {
      const act = btn.dataset.sysMact;
      if (act === "refresh") { await refreshAll(); return; }
      const r = await KSConsole.apiJson("/api/models/action", { method: "POST", json: { action: act } });
      if (r.ok) KSConsole.watchJob(r.data.job, { onDone: refreshAll });
    };
  });

  async function fetchLogs() {
    const out = document.getElementById("sys-log-out");
    const src = document.getElementById("sys-log-src").value;
    const lines = document.getElementById("sys-log-lines").value;
    out.textContent = "Loading " + src + " diagnostics...";
    const r = await KSConsole.apiJson("/api/logs?source=" + encodeURIComponent(src) + "&lines=" + encodeURIComponent(lines));
    if (!r.ok) { out.textContent = "Error: " + (r.data.error || "failed"); return; }
    out.textContent = "# " + (r.data.title || src) + "\n" + ((r.data.lines || []).join("\n") || "(no output)");
    out.scrollTop = out.scrollHeight;
  }
  document.getElementById("sys-log-btn").onclick = fetchLogs;
  document.getElementById("sys-log-src").onchange = fetchLogs;

  renderSystem(INIT.snapshot, INIT.models_cache);
  fetchLogs();
})();
"""


def render_system_body(snapshot: dict[str, Any], cfg_payload: dict[str, Any]) -> str:
    models_cache = (cfg_payload.get("hardware") or {}).get("models_cache") or []
    safe_json = json.dumps({"snapshot": snapshot, "models_cache": models_cache}, ensure_ascii=False).replace("</", "<\\/")
    return f"""
    <section class="card" style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap">
      <div>
        <h2 style="margin:0">System, Silicon &amp; AI Engines</h2>
        <div class="muted">Real-time GPU VRAM residency, lifetime inference counters, offline model cache manager, and live container / NVMe logs</div>
      </div>
      <div class="row" style="align-items:center">
        <button type="button" class="btn sec" id="sys-refresh-btn">Refresh</button>
        <button type="button" class="btn" id="sys-reload-btn">Reload All Models</button>
        <button type="button" class="btn-ghost warn-hover" id="sys-reboot-btn">Restart...</button>
        <button type="button" class="btn-ghost danger-hover" id="sys-shutdown-btn">Power Off...</button>
      </div>
    </section>

    <div class="hw-grid" id="sys-hw-grid"></div>

    <div class="kpi-grid" id="sys-kpis"></div>

    <div class="two-col">
      <section class="card">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
          <h2 style="margin:0">AI Model Pipelines &amp; VRAM Residency</h2>
          <span id="sys-models-badge" class="badge ok"></span>
        </div>
        <div style="overflow-x:auto">
          <table>
            <thead><tr><th>Pipeline</th><th>Engine</th><th>Status</th><th>Runs</th><th>Err</th><th>Last</th></tr></thead>
            <tbody id="sys-models-tbody"></tbody>
          </table>
        </div>
      </section>

      <section class="card">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
          <h2 style="margin:0">Offline AI Model Cache</h2>
          <span id="sys-cache-badge" class="badge info"></span>
        </div>
        <div class="row" style="margin-bottom:10px;gap:6px">
          <button type="button" class="btn sec sm" data-sys-mact="refresh">Rescan</button>
          <button type="button" class="btn sm" data-sys-mact="onnx">Verify 13 ONNX</button>
          <button type="button" class="btn sec sm" data-sys-mact="whisper">Download Whisper</button>
          <button type="button" class="btn sec sm" data-sys-mact="qwen9b">Pull Qwen 9B</button>
          <button type="button" class="btn sec sm" data-sys-mact="qwen4b">Pull Qwen 4B</button>
        </div>
        <div style="overflow-x:auto;max-height:460px;overflow-y:auto">
          <table>
            <thead><tr><th>Model</th><th>Type</th><th>Availability</th><th>Size</th></tr></thead>
            <tbody id="sys-cache-tbody"></tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="card">
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
        <h2 style="margin:0">Live Container, Kernel &amp; NVMe SMART Logs</h2>
        <div class="row">
          <select id="sys-log-src">
            <option value="keystone">Keystone AI Container</option>
            <option value="mediamtx">MediaMTX Video Stream Hub</option>
            <option value="whisper">Whisper Speech-to-Text</option>
            <option value="ollama">Ollama Vision-LLM</option>
            <option value="postgres">PostgreSQL Search DB</option>
            <option value="nvdriver">Kernel nvdriver (nvidia_rs)</option>
            <option value="service">Systemd Services</option>
            <option value="nvme">NVMe SSD SMART Health</option>
          </select>
          <select id="sys-log-lines">
            <option value="80">80 lines</option>
            <option value="150" selected>150 lines</option>
            <option value="250">250 lines</option>
          </select>
          <button type="button" class="btn sec" id="sys-log-btn">Refresh Logs</button>
        </div>
      </div>
      <pre id="sys-log-out" class="log-box">Loading diagnostics...</pre>
    </section>

    <script id="system-init" type="application/json">{safe_json}</script>
    <script>{_SYSTEM_JS}</script>
    """


# ----------------------------------------------------------------------
# 3. Apple / UniFi Guided 4-Step Setup Onboarding (/wizard)
# ----------------------------------------------------------------------

_WIZARD_JS = r"""
(function() {
  const esc = KSConsole.esc;
  const INIT = JSON.parse(document.getElementById("wizard-init").textContent);
  const form = document.getElementById("wiz-form");
  const errEl = document.getElementById("wiz-err");
  let step = 0;

  function fillSelect(sel, items, val) {
    if (!sel) return;
    sel.innerHTML = (items || []).map(it => {
      const v = typeof it === "object" ? it.value : it;
      const lbl = typeof it === "object" ? it.label : it;
      return '<option value="' + esc(v) + '">' + esc(lbl) + '</option>';
    }).join("");
    if (val !== undefined && val !== null) sel.value = String(val);
  }

  fillSelect(document.getElementById("wiz-iface"), INIT.choices.nics, INIT.settings.network_iface);
  fillSelect(document.getElementById("wiz-det"), INIT.choices.detector_variants, INIT.settings.detector_variant);
  fillSelect(document.getElementById("wiz-stt"), INIT.choices.stt_profiles, INIT.settings.stt_profile);
  fillSelect(document.getElementById("wiz-vis"), INIT.choices.vision_providers, INIT.settings.vision_provider);

  for (const [k, v] of Object.entries(INIT.settings)) {
    const el = form.elements[k];
    if (!el) continue;
    if (el.type === "checkbox") el.checked = Boolean(v);
    else el.value = v == null ? "" : String(v);
  }
  const ps = INIT.portal_settings || {};
  document.getElementById("wiz-org-name").value = ps.org_name || "";
  document.getElementById("wiz-consent").value = ps.default_consent_notice || "";
  document.getElementById("wiz-daily-time").value = ps.daily_report_time || "23:55";

  if (INIT.secrets_configured.controller_api_key) {
    document.getElementById("wiz-ctrl-key").placeholder = "Saved (leave blank to keep existing key)";
  }

  const np = INIT.network_probe || {};
  const addrSummary = (np.addresses || []).join(", ") || "Automatic DHCP";
  document.getElementById("wiz-net-summary").textContent =
    "Appliance IP: " + addrSummary + " on " + (INIT.settings.network_iface || "LAN") + " (" + (INIT.settings.network_mode || "dhcp").toUpperCase() + ")";
  if (!np.drivable) {
    form.elements["network_mode"].disabled = true;
    document.querySelectorAll(".wiz-static-fld").forEach(el => { el.disabled = true; });
  }
  function syncStaticEnable() {
    if (!np.drivable) return;
    const isStatic = form.elements["network_mode"].value === "static";
    document.querySelectorAll(".wiz-static-fld").forEach(el => { el.disabled = !isStatic; });
  }
  form.elements["network_mode"].addEventListener("change", syncStaticEnable);
  syncStaticEnable();

  // Auto-probe UniFi Protect IP immediately on Step 1 load!
  async function runProtectProbe() {
    const resEl = document.getElementById("wiz-probe-res");
    const ip = document.getElementById("wiz-ctrl-ip").value.trim();
    if (!ip) return;
    resEl.innerHTML = '<span class="muted">Checking UniFi Protect Console at ' + esc(ip) + '...</span>';
    try {
      const r = await KSConsole.apiJson("/api/config/probe-protect", { method: "POST", json: { controller_ip: ip } });
      resEl.innerHTML = '<span class="badge ' + (r.data.ok ? "ok" : "warn") + '"><span class="sdot ' + (r.data.ok ? "ok" : "warn") + '"></span>' +
        esc(r.data.ok ? ("Found UniFi Protect Console at " + ip + " — Ready to Pair") : ("No response at " + ip + " yet — enter your UDM-Pro / UNVR IPv4")) + '</span>';
    } catch (_e) {}
  }
  document.getElementById("wiz-probe-btn").onclick = runProtectProbe;
  runProtectProbe();

  // Hardware & Plain-English Preset Cards
  const gpus = (INIT.hardware && INIT.hardware.gpus) || [];
  const gpuBox = document.getElementById("wiz-gpu-summary");
  if (gpus.length) {
    gpuBox.innerHTML = "<strong>Detected Local AI Hardware:</strong> " +
      gpus.map(g => esc(g.name) + " (" + (Number(g.vram_total_mib) / 1024).toFixed(0) + " GB VRAM)").join(" + ");
  } else {
    gpuBox.innerHTML = "<strong>Private Local GPU Runtime Verified</strong>";
  }

  let activePreset = "auto";
  function applyPreset(preset) {
    activePreset = preset;
    document.querySelectorAll("#wiz-presets .preset-card").forEach(c => c.classList.toggle("active", c.dataset.preset === preset));
    const maxVram = gpus.reduce((m, g) => Math.max(m, Number(g.vram_total_mib || 0)), 0);
    const dual = gpus.length >= 2;
    form.elements["detector_variant"].value = "dfine_x";
    if (preset === "max_vlm" || (preset === "auto" && ((dual && maxVram >= 11000) || maxVram >= 15000))) {
      form.elements["vision_provider"].value = "ollama";
      form.elements["vision_model"].value = "qwen3.5:9b";
      form.elements["stt_profile"].value = "openai_large_v3";
      form.elements["whisper_compute_type"].value = preset === "max_vlm" ? "float16" : "auto";
    } else if (preset === "lean_8gb") {
      form.elements["vision_provider"].value = "disabled";
      form.elements["stt_profile"].value = "openai_turbo";
      form.elements["whisper_compute_type"].value = "int8_float16";
    } else {
      form.elements["vision_provider"].value = "disabled";
      form.elements["stt_profile"].value = "openai_large_v3";
      form.elements["whisper_compute_type"].value = "auto";
    }
  }
  document.querySelectorAll("#wiz-presets .preset-card").forEach(c => {
    c.tabIndex = 0;
    c.onclick = () => applyPreset(c.dataset.preset);
    c.onkeydown = ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); applyPreset(c.dataset.preset); } };
  });

  function collectPayload(allowInUse) {
    const out = {};
    for (const el of form.elements) {
      if (!el.name) continue;
      out[el.name] = el.type === "checkbox" ? el.checked : el.value;
    }
    out.wizard_tty1_pin = (document.getElementById("wiz-tty1-pin").value || "").trim();
    if (allowInUse) out.allow_address_in_use = true;
    return out;
  }

  function renderReview() {
    const p = collectPayload(false);
    const profNames = {
      auto: "Automatic Smart Balance (100-Language Speech + Flagship Smart Detection)",
      max_vlm: "Maximum Visual & Speech Detail (100-Language Whisper + Local Vision-LLM)",
      lean_8gb: "Quiet Single-GPU Eco Profile (~38W)"
    };
    document.getElementById("wiz-review-box").innerHTML =
      '<h3 style="margin-top:0">Summary — Ready to Start</h3>' +
      '<div class="form-grid" style="margin-bottom:0;font-size:13.5px">' +
        '<div><strong>UniFi Protect Console:</strong> <code>' + esc(p.controller_ip) + '</code></div>' +
        '<div><strong>Appliance Network:</strong> <code>' + esc(p.system_hostname) + '</code> (' + esc(p.network_mode.toUpperCase()) + ')</div>' +
        '<div><strong>Intelligence Profile:</strong> ' + esc(profNames[activePreset] || activePreset) + '</div>' +
        '<div><strong>Privacy Guarantee:</strong> <span class="badge ok">100% On-Premises · Zero Cloud APIs</span></div>' +
      '</div>' +
      '<div class="alert info" style="margin-top:14px;margin-bottom:0;font-size:12.5px">' +
        '<strong>Next Step in UniFi Protect After Launch:</strong> Open <em>UniFi Protect → Devices</em> to click <strong>Adopt</strong>, then toggle <em>Settings → Intelligence → Basic Understanding</em> Off → Apply → On → Apply once to activate live Speech-to-Text.' +
      '</div>';
  }

  function showStep(idx) {
    step = Math.max(0, Math.min(3, idx));
    errEl.style.display = "none";
    document.querySelectorAll(".wiz-pane").forEach(p => { p.style.display = Number(p.dataset.wpane) === step ? "block" : "none"; });
    document.querySelectorAll(".wiz-step-btn").forEach(b => {
      const bi = Number(b.dataset.wstep);
      b.classList.toggle("active", bi === step);
      b.classList.toggle("done", bi < step);
    });
    document.getElementById("wiz-prev-btn").style.visibility = step === 0 ? "hidden" : "visible";
    document.getElementById("wiz-next-btn").style.display = step < 3 ? "inline-flex" : "none";
    document.getElementById("wiz-finish-btn").style.display = step === 3 ? "inline-flex" : "none";
    if (step === 3) renderReview();
  }

  document.querySelectorAll(".wiz-step-btn").forEach(b => { b.onclick = () => showStep(Number(b.dataset.wstep)); });
  document.getElementById("wiz-prev-btn").onclick = () => showStep(step - 1);
  document.getElementById("wiz-next-btn").onclick = () => showStep(step + 1);

  document.getElementById("wiz-upload-btn").onclick = async () => {
    const fInput = document.getElementById("wiz-upload-file");
    if (!fInput.files || !fInput.files[0]) {
      errEl.textContent = "Select a Protect pairing backup (.tar.zst) file first.";
      errEl.style.display = "block";
      return;
    }
    errEl.style.display = "none";
    const file = fInput.files[0];
    const resp = await fetch("/api/backup/inspect-upload?filename=" + encodeURIComponent(file.name), {
      method: "POST",
      headers: { "X-CSRF-Token": KSConsole.csrf, "Content-Type": "application/octet-stream" },
      body: file
    });
    const d = await resp.json();
    if (!resp.ok || !d.ok) {
      errEl.textContent = d.error || "Backup inspection failed.";
      errEl.style.display = "block";
      return;
    }
    KSConsole.inspectAndConfirmRestore(d.staged, () => { window.location.href = "/monitor"; });
  };

  document.getElementById("wiz-usb-btn").onclick = async () => {
    errEl.style.display = "none";
    const r = await KSConsole.apiJson("/api/backup/usb-inspect", { method: "POST", json: {} });
    if (!r.ok) {
      errEl.textContent = r.data.error || "No USB pairing backup found.";
      errEl.style.display = "block";
      return;
    }
    KSConsole.inspectAndConfirmRestore(r.data.staged, () => { window.location.href = "/monitor"; });
  };

  async function submitWizard(allowInUse) {
    errEl.style.display = "none";
    await KSConsole.apiJson("/api/settings/workspace", {
      method: "POST",
      json: {
        org_name: document.getElementById("wiz-org-name").value.trim(),
        default_consent_notice: document.getElementById("wiz-consent").value.trim(),
        daily_report_time: document.getElementById("wiz-daily-time").value || "23:55"
      }
    }).catch(() => {});

    const r = await KSConsole.apiJson("/api/wizard/finish", { method: "POST", json: collectPayload(allowInUse) });
    if (!r.ok) {
      errEl.textContent = r.data.error || "Validation failed";
      errEl.style.display = "block";
      return;
    }
    KSConsole.watchJob(r.data.job, {
      primaryHref: "/monitor",
      primaryLabel: "Open Overview →",
      onDone: (j) => {
        if (j.extra && j.extra.address_in_use && !allowInUse) {
          KSConsole.openConfirm({
            title: "IPv4 Address Answered on LAN — Assign Anyway?",
            html: esc(j.summary) + "<p class='muted'>Only confirm if this static IP belongs to this appliance.</p>",
            btnClass: "amber",
            confirmLabel: "Assign Static IP Anyway",
            onConfirm: async () => { KSConsole.closeModal(); await submitWizard(true); }
          });
        }
      }
    });
  }

  document.getElementById("wiz-finish-btn").onclick = () => submitWizard(false);
})();
"""


def render_wizard_body(cfg_payload: dict[str, Any], portal_settings: dict[str, str] | None = None) -> str:
    merged = {**cfg_payload, "portal_settings": portal_settings or {}}
    safe_json = json.dumps(merged, ensure_ascii=False).replace("</", "<\\/")
    return f"""
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:14px">
        <div>
          <h2 style="margin:0;font-size:21px">4-Step Guided Appliance Setup Wizard</h2>
          <div class="muted">100% On-Premises Local AI for UniFi Protect · Zero Cloud Uploads · Zero Video Duplication</div>
        </div>
        <a class="btn-ghost" href="/monitor">Skip to Overview</a>
      </div>

      <div class="wiz-steps">
        <button type="button" class="wiz-step-btn active" data-wstep="0"><strong>1 · UniFi Protect</strong><div class="muted">Connect console</div></button>
        <button type="button" class="wiz-step-btn" data-wstep="1"><strong>2 · AI Profile</strong><div class="muted">Local GPU balance</div></button>
        <button type="button" class="wiz-step-btn" data-wstep="2"><strong>3 · Rooms &amp; Policy</strong><div class="muted">Consent &amp; schedule</div></button>
        <button type="button" class="wiz-step-btn" data-wstep="3"><strong>4 · Launch</strong><div class="muted">Review &amp; start</div></button>
      </div>

      <div id="wiz-err" class="alert err" style="display:none"></div>

      <form id="wiz-form" onsubmit="return false;">
        <!-- STEP 1: PROTECT + COLLAPSED NETWORK + MIGRATION -->
        <section class="wiz-pane" data-wpane="0">
          <h3>Connect to Your UniFi Protect Console</h3>
          <div class="form-grid">
            <div class="field">
              <label>UniFi Protect Console IPv4 (UDM-Pro / UNVR / CloudKey+)</label>
              <div class="row" style="gap:8px;flex-wrap:nowrap">
                <input type="text" name="controller_ip" id="wiz-ctrl-ip" style="flex:1" placeholder="e.g. 192.168.1.1" required/>
                <button type="button" class="btn sec" id="wiz-probe-btn">Verify</button>
              </div>
              <div id="wiz-probe-res" class="help-hint" style="margin-top:6px"></div>
            </div>
            <div class="field">
              <label>Local Protect API Key (Optional — syncs camera names)</label>
              <input type="password" name="controller_api_key" id="wiz-ctrl-key" placeholder="UniFi OS → Control Plane → Integrations"/>
            </div>
          </div>

          <details class="adv-box">
            <summary>Network &amp; Static IP Settings — <span id="wiz-net-summary" class="muted" style="font-weight:500"></span></summary>
            <div class="form-grid">
              <div class="field"><label>Appliance Hostname</label><input type="text" name="system_hostname" required/></div>
              <div class="field"><label>Network Interface</label><select name="network_iface" id="wiz-iface"></select></div>
              <div class="field">
                <label>IPv4 Mode</label>
                <select name="network_mode"><option value="dhcp">DHCP (Automatic)</option><option value="static">Static IPv4</option></select>
              </div>
              <div class="field"><label>Advertise LAN IP (blank = auto)</label><input type="text" name="advertise_ip" placeholder="Automatic"/></div>
              <div class="field"><label>Static IPv4 / CIDR</label><input type="text" name="static_ip_cidr" class="wiz-static-fld" placeholder="e.g. 192.168.1.50/24"/></div>
              <div class="field"><label>Default Gateway</label><input type="text" name="static_gateway" class="wiz-static-fld" placeholder="e.g. 192.168.1.1"/></div>
              <div class="field"><label>DNS Servers</label><input type="text" name="static_dns" class="wiz-static-fld" placeholder="e.g. 192.168.1.1"/></div>
            </div>
            <div class="form-grid" style="margin-bottom:0">
              <label class="chk-card"><input type="checkbox" name="device_enabled"/><div><strong>Virtual AI Key (:8080)</strong><div class="help-hint">Speech-to-text, captions &amp; semantic search</div></div></label>
              <label class="chk-card"><input type="checkbox" name="aiport_enabled"/><div><strong>Virtual AI Port (:443)</strong><div class="help-hint">Real-time smart detection for up to 10 cameras</div></div></label>
            </div>
          </details>

          <details class="adv-box">
            <summary>Replacing an Existing Keystone Box? Restore Protect Pairing Backup</summary>
            <p class="muted" style="margin-top:0">Import your previous pairing archive (<code>.tar.zst</code>) so all adopted cameras reconnect automatically.</p>
            <div class="row">
              <input type="file" id="wiz-upload-file" accept=".zst,.tar.zst,application/zstd,application/octet-stream"/>
              <button type="button" class="btn sec" id="wiz-upload-btn">Upload &amp; Inspect</button>
              <button type="button" class="btn sec" id="wiz-usb-btn">Import From Server USB</button>
            </div>
          </details>
        </section>

        <!-- STEP 2: PLAIN-ENGLISH AI PROFILE -->
        <section class="wiz-pane" data-wpane="1" style="display:none">
          <h3>Choose Your Local Intelligence Profile</h3>
          <div id="wiz-gpu-summary" class="alert info"></div>
          <div class="preset-grid" id="wiz-presets">
            <div class="preset-card active" data-preset="auto">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
                <strong>Smart Balance</strong><span class="badge ok">Recommended</span>
              </div>
              <div class="muted">100-language speech transcription, English 15m &amp; hourly summaries, flagship object/face/plate detection, and historical search tailored to your GPU.</div>
            </div>
            <div class="preset-card" data-preset="max_vlm">
              <strong>Maximum Visual + Speech Detail</strong>
              <div class="muted" style="margin-top:4px">Enables local Vision-LLM written scene captions alongside full 100-language Whisper Large-v3 (ideal for 12 GB+ or Dual-GPU systems).</div>
            </div>
            <div class="preset-card" data-preset="lean_8gb">
              <strong>Quiet Eco Profile (~38W)</strong>
              <div class="muted" style="margin-top:4px">Fast multilingual transcription and flagship smart camera detection tuned for compact single-8GB-GPU efficiency.</div>
            </div>
          </div>

          <details class="adv-box">
            <summary>Customize AI Engines (Advanced)</summary>
            <div class="form-grid" style="margin-bottom:0">
              <div class="field"><label>Object Detector</label><select name="detector_variant" id="wiz-det"></select></div>
              <div class="field"><label>Whisper Speech Engine</label><select name="stt_profile" id="wiz-stt"></select></div>
              <div class="field">
                <label>Whisper Precision</label>
                <select name="whisper_compute_type"><option value="auto">auto</option><option value="float16">float16</option><option value="int8_float16">int8_float16</option></select>
              </div>
              <div class="field"><label>Vision-LLM Captions</label><select name="vision_provider" id="wiz-vis"></select></div>
              <div class="field"><label>Vision-LLM Model</label><input type="text" name="vision_model" placeholder="qwen3.5:9b"/></div>
              <label class="chk-card"><input type="checkbox" name="retroactive_processing"/><div><strong>Historical Search Backfill</strong><div class="help-hint">Indexes existing NVR thumbnails</div></div></label>
            </div>
          </details>
        </section>

        <!-- STEP 3: ORGANIZATION & RECORDING CONSENT -->
        <section class="wiz-pane" data-wpane="2" style="display:none">
          <h3>Organization Masthead &amp; Consented Recording Policy</h3>
          <div class="form-grid">
            <div class="field">
              <label>Organization / Office Name (Printed on Official PDF Reports)</label>
              <input type="text" id="wiz-org-name" placeholder="e.g. Lin &amp; Associates Mediation"/>
            </div>
            <div class="field">
              <label>Automatic Daily Digest Time</label>
              <input type="time" id="wiz-daily-time" value="23:55"/>
            </div>
          </div>
          <div class="field">
            <label>Official Room Recording Consent Banner (Printed on Reports &amp; Participant Copies)</label>
            <textarea id="wiz-consent" rows="2"></textarea>
          </div>
        </section>

        <!-- STEP 4: SECURITY & LAUNCH -->
        <section class="wiz-pane" data-wpane="3" style="display:none">
          <h3>Review &amp; Start Keystone Local AI</h3>
          <div id="wiz-review-box" class="card subtle"></div>
          <details class="adv-box">
            <summary>Optional Physical Server Monitor PIN &amp; Power Button</summary>
            <div class="form-grid" style="margin-bottom:0">
              <div class="field">
                <label>Physical tty1 Screen Lock PIN (4–8 digits, optional)</label>
                <input type="password" id="wiz-tty1-pin" pattern="[0-9]*" maxlength="8" placeholder="Leave blank to keep unlocked"/>
              </div>
              <div class="field">
                <label>Physical Power-Button Hold Duration (Seconds)</label>
                <input type="number" name="powerbtn_hold_seconds" step="0.1" min="0.5" max="5.0"/>
              </div>
            </div>
          </details>
        </section>

        <div class="row" style="justify-content:space-between;margin-top:18px;padding-top:14px;border-top:1px solid var(--line)">
          <button type="button" class="btn sec" id="wiz-prev-btn" style="visibility:hidden">← Back</button>
          <div class="row">
            <button type="button" class="btn" id="wiz-next-btn">Continue →</button>
            <button type="button" class="btn" id="wiz-finish-btn" style="display:none">Start Keystone Local AI</button>
          </div>
        </div>
      </form>
    </div>

    <script id="wizard-init" type="application/json">{safe_json}</script>
    <script>{_WIZARD_JS}</script>
    """


# ----------------------------------------------------------------------
# 4. Unified 2-Column UniFi OS Settings (/config & /settings)
# ----------------------------------------------------------------------

_SETTINGS_JS = r"""
(function() {
  const esc = KSConsole.esc;
  let STATE = JSON.parse(document.getElementById("config-init").textContent);
  const form = document.getElementById("cfg-form");
  const wsForm = document.getElementById("ws-form");
  const mtxForm = document.getElementById("mtx-form");
  const errEl = document.getElementById("cfg-err");
  const msgEl = document.getElementById("cfg-msg");
  const saveBar = document.getElementById("sticky-save-bar");
  const saveBarText = document.getElementById("sticky-save-text");
  const saveBtn = document.getElementById("cfg-save-btn");
  const discardBtn = document.getElementById("cfg-discard-btn");

  let sysDirty = false;
  let wsDirty = false;
  let mtxDirty = false;
  let proMode = localStorage.getItem("ks_pro_mode") === "1";

  const FRIENDLY_DETECTORS = {
    dfine_x: "D-FINE-X Flagship (59.3% COCO mAP · FP16 · Recommended)",
    yolox_x: "YOLOX-X (99M · High Capacity)",
    yolox_l: "YOLOX-L (Balanced)",
    yolox_m: "YOLOX-M (Medium)",
    yolox_s: "YOLOX-S (Lightweight)"
  };
  const FRIENDLY_PACKAGES = {
    x_fp16: "D-FINE-X Objects365 FP16 (49.5% AP · Recommended)",
    fp16: "Standard FP16",
    fp32: "Standard FP32",
    int8: "Compact INT8"
  };
  const FRIENDLY_FACES = {
    scrfd_10g: "InsightFace SCRFD-10G (High Detail · Recommended)",
    "scrfd_2.5g": "InsightFace SCRFD-2.5G (Compact)",
    yunet: "YuNet Lightweight"
  };

  function applyProMode(on) {
    proMode = Boolean(on);
    localStorage.setItem("ks_pro_mode", proMode ? "1" : "0");
    document.querySelectorAll("[data-pro-toggle]").forEach(b => {
      b.classList.toggle("active", (b.dataset.proToggle === "pro") === proMode);
    });
    document.querySelectorAll("details.adv-box").forEach(d => { d.open = proMode; });
  }
  document.querySelectorAll("[data-pro-toggle]").forEach(b => {
    b.onclick = () => applyProMode(b.dataset.proToggle === "pro");
  });

  function flash(okMsg, errMsg) {
    msgEl.style.display = okMsg ? "block" : "none";
    msgEl.textContent = okMsg || "";
    errEl.style.display = errMsg ? "block" : "none";
    errEl.textContent = errMsg || "";
  }

  function updateSaveBar() {
    if (!sysDirty && !wsDirty && !mtxDirty) {
      saveBar.classList.remove("open");
      return;
    }
    saveBar.classList.add("open");
    if (sysDirty) {
      saveBarText.innerHTML = "<strong>Unsaved appliance settings</strong> · AI detection pauses ~20–45s while reloading containers";
      saveBtn.textContent = "Apply & Reload AI Stack";
    } else if (mtxDirty && wsDirty) {
      saveBarText.innerHTML = "<strong>Unsaved Video Relay &amp; workspace settings</strong> · Applies live with 0s AI downtime";
      saveBtn.textContent = "Save & Apply Live";
    } else if (mtxDirty) {
      saveBarText.innerHTML = "<strong>Unsaved Video Relay (MediaMTX) endpoints</strong> · Applies live with 0s AI downtime";
      saveBtn.textContent = "Apply Stream Hub Live";
    } else {
      saveBarText.innerHTML = "<strong>Unsaved workspace &amp; room preferences</strong> · Applies immediately with 0s AI downtime";
      saveBtn.textContent = "Save Preferences";
    }
  }

  window.addEventListener("beforeunload", ev => {
    if (sysDirty || wsDirty || mtxDirty) { ev.preventDefault(); ev.returnValue = ""; }
  });

  function fillSelect(sel, items, val, labelMap) {
    if (!sel) return;
    sel.innerHTML = (items || []).map(it => {
      const v = typeof it === "object" ? it.value : it;
      const lbl = typeof it === "object" ? it.label : ((labelMap && labelMap[it]) || it);
      return '<option value="' + esc(v) + '">' + esc(lbl) + '</option>';
    }).join("");
    if (val !== undefined && val !== null) {
      if (![...sel.options].some(o => o.value === String(val))) {
        const opt = document.createElement("option");
        opt.value = String(val);
        opt.textContent = String(val);
        sel.appendChild(opt);
      }
      sel.value = String(val);
    }
  }

  // Unified Batch Room Editor (participates directly in the sticky save bar — zero per-row Save button clutter!)
  function renderRoomsEditor(rooms) {
    const box = document.getElementById("ws-rooms-tbody");
    if (!box) return;
    if (!rooms || !rooms.length) {
      box.innerHTML = '<tr><td colspan="3" class="muted">No cameras discovered yet. Pair cameras in UniFi Protect and they will appear here automatically.</td></tr>';
      return;
    }
    box.innerHTML = rooms.map(c =>
      '<tr data-room-row="' + esc(c.camera_id) + '">' +
        '<td><input type="text" data-rname aria-label="Friendly room name for ' + esc(c.camera_id) + '" value="' + esc(c.room_name) + '" style="width:100%" placeholder="Friendly Room Name"/></td>' +
        '<td><code>' + esc(c.camera_id) + '</code><div class="muted num">' + Number(c.transcript_count || 0) + ' speech · ' + Number(c.event_count || 0) + ' activity</div></td>' +
        '<td><label style="display:inline-flex;align-items:center;gap:8px;cursor:pointer;font-weight:500"><input type="checkbox" data-renabled style="transform:scale(1.12);accent-color:var(--accent-fill)"' + (c.enabled ? ' checked' : '') + '/> Include in Daily Digest</label></td>' +
      '</tr>'
    ).join("");

    box.querySelectorAll("input").forEach(inp => {
      const markWs = () => { wsDirty = true; updateSaveBar(); };
      inp.addEventListener("input", markWs);
      inp.addEventListener("change", markWs);
    });
  }

  function collectRoomsPayload() {
    const box = document.getElementById("ws-rooms-tbody");
    if (!box) return [];
    const out = [];
    box.querySelectorAll("[data-room-row]").forEach(row => {
      const cid = row.getAttribute("data-room-row");
      const rname = (row.querySelector("[data-rname]").value || "").trim();
      const en = Boolean(row.querySelector("[data-renabled]").checked);
      if (cid) out.push({ camera_id: cid, room_name: rname, enabled: en });
    });
    return out;
  }

  function renderHardwareAndBadges(st) {
    const s = st.settings || {};
    const sec = st.secrets_configured || {};
    document.getElementById("cfg-ctrl-key-badge").innerHTML = sec.controller_api_key
      ? '<span class="badge ok">Saved</span>' : '<span class="badge muted">Not set</span>';
    document.getElementById("cfg-vis-key-badge").innerHTML = sec.vision_api_key
      ? '<span class="badge ok">Saved</span>' : '<span class="badge muted">Not set</span>';

    const pinBadge = document.getElementById("cfg-tty1-pin-badge");
    pinBadge.className = "badge " + (s.pin_enabled ? "ok" : "muted");
    pinBadge.textContent = s.pin_enabled ? "PIN Enabled" : "Unlocked";

    const viewerBadge = document.getElementById("cfg-viewer-pin-badge");
    if (viewerBadge) {
      const vOn = Boolean(st.viewer_pin_enabled);
      viewerBadge.className = "badge " + (vOn ? "ok" : "muted");
      viewerBadge.textContent = vOn ? "Viewer Passcode Active" : "Not Set";
    }

    const np = st.network_probe || {};
    const netBanner = document.getElementById("cfg-net-banner");
    if (!np.drivable) {
      netBanner.innerHTML = '<div class="alert warn" style="margin:0">IPv4 static/DHCP addressing is managed externally on this host (' +
        esc(np.reason || np.manager) + '). Active IPv4: <code>' + esc((np.addresses || []).join(", ") || "none") + '</code>. Hostname &amp; firewall switches remain editable.</div>';
    } else {
      netBanner.innerHTML = '<div class="alert info" style="margin:0">Managed via <code>' + esc(np.manager) + '</code> — ' + esc(np.help_text || "") + '</div>';
    }
    document.getElementById("cfg-revert-net-btn").style.display = np.can_revert ? "inline-flex" : "none";

    const gpus = (st.hardware && st.hardware.gpus) || [];
    document.getElementById("cfg-gpus-table").innerHTML = gpus.length
      ? '<table><thead><tr><th>GPU</th><th>Workload Role</th><th>PCIe Link</th><th>VRAM</th></tr></thead><tbody>' +
        gpus.map(g => '<tr><td><strong>GPU ' + esc(g.index) + ' · ' + esc(g.name) + '</strong></td>' +
          '<td><span class="badge info">' + esc(g.role) + '</span></td>' +
          '<td>Gen' + esc(g.gen_cur) + ' x' + esc(g.width_cur) + (g.slot_warning ? ' <span class="badge warn">x1/x2 Slot</span>' : '') + '</td>' +
          '<td class="num">' + Number(g.vram_used_mib).toFixed(0) + ' / ' + Number(g.vram_total_mib).toFixed(0) + ' MiB</td></tr>').join("") +
        '</tbody></table>'
      : '<div class="alert warn">No NVIDIA GPUs reported (' + esc((st.hardware || {}).driver_badge || "") + ').</div>';

    const mc = (st.hardware && st.hardware.models_cache) || [];
    const readyCnt = mc.filter(m => m.ready).length;
    document.getElementById("cfg-models-count").textContent = readyCnt + " / " + mc.length + " Verified";
    document.getElementById("cfg-models-tbody").innerHTML = mc.map(m =>
      '<tr><td><strong>' + esc(m.name) + '</strong></td><td><code>' + esc(m.kind) + '</code></td>' +
      '<td><span class="badge ' + (m.ready ? "ok" : "info") + '">' + (m.ready ? "Verified on Disk" : "On-Demand / Container") + '</span></td>' +
      '<td class="num">' + (m.size_mb > 0 ? Number(m.size_mb).toFixed(1) + ' MB' : '—') + '</td></tr>'
    ).join("");

    const usbs = (st.hardware && st.hardware.usbs) || [];
    document.getElementById("cfg-usb-list").innerHTML = usbs.length
      ? "Server USB Drive(s): " + usbs.map(u => "<code>" + esc(u.path) + "</code> (" + esc(u.label || u.fstype || "USB") + ")").join(", ")
      : "No removable USB drive currently plugged into the server.";
  }

  function hydrateSysFields(st) {
    const ch = st.choices || {};
    const s = st.settings || {};
    fillSelect(document.getElementById("cfg-net-iface"), ch.nics, s.network_iface);
    document.querySelectorAll(".cfg-gpu-sel").forEach(sel => fillSelect(sel, ch.gpus, s[sel.name]));
    fillSelect(document.getElementById("cfg-det-var"), ch.detector_variants, s.detector_variant, FRIENDLY_DETECTORS);
    fillSelect(document.getElementById("cfg-pkg-q"), ch.package_variants, s.package_quantization, FRIENDLY_PACKAGES);
    fillSelect(document.getElementById("cfg-face-det"), ch.face_detectors, s.face_detector, FRIENDLY_FACES);
    fillSelect(document.getElementById("cfg-face-rec"), ch.face_recognizers, s.face_recognizer);
    fillSelect(document.getElementById("cfg-lpr-det"), ch.lpr_detectors, s.lpr_detector);
    fillSelect(document.getElementById("cfg-lpr-ocr"), ch.lpr_ocr_models, s.lpr_ocr_model);
    fillSelect(document.getElementById("cfg-stt-prof"), ch.stt_profiles, s.stt_profile);
    fillSelect(document.getElementById("cfg-vis-prov"), ch.vision_providers, s.vision_provider);
    fillSelect(document.getElementById("cfg-srch-lang"), ch.search_languages, s.search_language);

    for (const [k, v] of Object.entries(s)) {
      const el = form.elements[k];
      if (!el) continue;
      if (el.type === "checkbox") el.checked = Boolean(v);
      else el.value = v == null ? "" : String(v);
    }
    document.getElementById("cfg-pbtn-hold").value = s.powerbtn_hold_seconds != null ? s.powerbtn_hold_seconds : 1.0;
    document.getElementById("clear_controller_api_key").checked = false;
    document.getElementById("clear_vision_api_key").checked = false;
    syncFieldEnablement();
  }

  function hydrateWsFields(st) {
    const s = st.settings || {};
    const ps = st.portal_settings || {};
    if (wsForm) {
      wsForm.elements["org_name"].value = ps.org_name || "";
      wsForm.elements["default_summary_lang"].value = ps.default_summary_lang || s.interview_summary_lang || "en";
      wsForm.elements["rollup_auto_enabled"].value = ps.rollup_auto_enabled !== "0" ? "1" : "0";
      wsForm.elements["daily_auto_enabled"].value = ps.daily_auto_enabled !== "0" ? "1" : "0";
      wsForm.elements["daily_report_time"].value = ps.daily_report_time || "23:55";
      wsForm.elements["retention_days"].value = ps.retention_days || "0";
      wsForm.elements["default_consent_notice"].value = ps.default_consent_notice || "";
    }
    renderRoomsEditor(st.rooms || []);
  }

  function hydrateMtxFields(st) {
    const m = st.mediamtx || {};
    const ms = m.settings || {};
    const counts = m.counts || {};
    const badge = document.getElementById("mtx-status-badge");
    if (badge) {
      if (m.enabled === false) {
        badge.className = "badge muted";
        badge.textContent = "Disabled";
      } else if (m.healthy) {
        badge.className = "badge ok";
        badge.textContent = "Healthy · " + Number(counts.streams_online || 0) + " active · " + Number(counts.republished_ready || 0) + " LAN";
      } else {
        badge.className = "badge warn";
        badge.textContent = "Starting / Standby";
      }
    }
    const pwBadge = document.getElementById("mtx-auth-pw-badge");
    if (pwBadge) {
      pwBadge.innerHTML = ms.auth_password_configured
        ? '<span class="badge ok">Saved</span>'
        : '<span class="badge muted">Open LAN</span>';
    }
    if (mtxForm) {
      for (const bkey of [
        "enabled", "ingest_via_mediamtx", "lan_read_enabled", "webrtc_preview_enabled",
        "default_republish_enabled", "webrtc_enabled", "hls_enabled", "rtmp_enabled", "srt_enabled"
      ]) {
        if (mtxForm.elements[bkey]) mtxForm.elements[bkey].checked = ms[bkey] !== undefined ? Boolean(ms[bkey]) : true;
      }
      for (const tkey of [
        "auth_user", "global_push_template", "global_push_dest_fingerprint",
        "rtsp_port", "webrtc_port", "webrtc_udp_port", "hls_port", "rtmp_port", "srt_port"
      ]) {
        if (mtxForm.elements[tkey]) mtxForm.elements[tkey].value = ms[tkey] != null ? String(ms[tkey]) : "";
      }
      if (mtxForm.elements["auth_password"]) mtxForm.elements["auth_password"].value = "";
      const clr = document.getElementById("mtx-clear-auth-pw");
      if (clr) clr.checked = false;
    }

    const tbody = document.getElementById("mtx-cams-tbody");
    if (!tbody) return;
    const cams = m.cameras || [];
    if (!cams.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted">No paired cameras discovered yet. Pair cameras in UniFi Protect and their re-publish endpoints will appear here automatically.</td></tr>';
      return;
    }
    tbody.innerHTML = cams.map(c => {
      const urls = KSConsole.resolveBrowserStreamUrls(c.urls || {});
      const stPill = !m.enabled
        ? '<span class="badge muted">Hub Off</span>'
        : (c.mtx_ready
            ? '<span class="badge ok"><span class="sdot ok"></span>Ready' + (c.tracks && c.tracks.length ? (' · ' + esc(c.tracks.join("+"))) : '') + (c.external_readers ? (' · ' + c.external_readers + ' viewer' + (c.external_readers > 1 ? 's' : '')) : '') + '</span>'
            : (c.routed_via_mediamtx
                ? '<span class="badge info">Routed</span>'
                : '<span class="badge warn">Waiting</span>'));
      const copyBtns = [];
      for (const [k, lbl] of [["rtsp", "RTSP"], ["webrtc", "WebRTC"], ["hls", "HLS"], ["srt", "SRT"]]) {
        if (urls[k]) copyBtns.push('<button type="button" class="btn sec sm" data-mtx-copy="' + esc(urls[k]) + '">' + lbl + '</button>');
      }
      if (urls.webrtc_browser && !m.auth_required) {
        copyBtns.push('<a class="btn sec sm" target="_blank" rel="noopener" href="' + esc(urls.webrtc_browser) + '" title="Open Live WebRTC Player">Live ↗</a>');
      }
      return '<tr data-mtx-cam="' + esc(c.camera_id) + '">' +
        '<td><strong>' + esc(c.name) + '</strong><div style="margin-top:3px;display:flex;gap:6px;align-items:center;flex-wrap:wrap"><code>' + esc(c.camera_id) + '</code>' + stPill + '</div></td>' +
        '<td><label style="display:inline-flex;align-items:center;gap:7px;cursor:pointer;font-weight:600"><input type="checkbox" data-mc-repub style="transform:scale(1.12);accent-color:var(--accent-fill)"' + (c.republish_enabled ? ' checked' : '') + '/> LAN Feed</label></td>' +
        '<td><input type="text" data-mc-slug aria-label="Stream slug for ' + esc(c.name) + '" value="' + esc(c.slug || "") + '" placeholder="stream-slug" style="width:100%;min-width:135px"/></td>' +
        '<td><input type="text" data-mc-push aria-label="Outbound push URL for ' + esc(c.name) + '" value="' + esc(c.push_url || "") + '" placeholder="Blank = global template (or rtsp://... / rtmp://... / srt://...)" style="width:100%;min-width:220px"/></td>' +
        '<td><div style="display:flex;gap:4px;flex-wrap:wrap">' + (copyBtns.join("") || '<span class="muted">Private</span>') + '</div></td>' +
      '</tr>';
    }).join("");

    tbody.querySelectorAll("input").forEach(inp => {
      const mark = () => { mtxDirty = true; updateSaveBar(); };
      inp.addEventListener("input", mark);
      inp.addEventListener("change", mark);
    });
    tbody.querySelectorAll("[data-mtx-copy]").forEach(btn => {
      btn.onclick = () => KSConsole.copyTextToClipboard(btn.getAttribute("data-mtx-copy"), btn);
    });
  }

  function collectMtxPayload() {
    if (!mtxForm) return {};
    const out = {};
    for (const el of mtxForm.elements) {
      if (!el.name) continue;
      out[el.name] = el.type === "checkbox" ? el.checked : el.value;
    }
    const clr = document.getElementById("mtx-clear-auth-pw");
    out.clear_auth_password = Boolean(clr && clr.checked);
    const cams = [];
    const tbody = document.getElementById("mtx-cams-tbody");
    if (tbody) {
      tbody.querySelectorAll("[data-mtx-cam]").forEach(row => {
        cams.push({
          camera_id: row.getAttribute("data-mtx-cam"),
          republish_enabled: Boolean(row.querySelector("[data-mc-repub]").checked),
          slug: (row.querySelector("[data-mc-slug]").value || "").trim(),
          push_url: (row.querySelector("[data-mc-push]").value || "").trim()
        });
      });
    }
    out.cameras = cams;
    return out;
  }

  async function saveMediamtxOnly() {
    if (!mtxForm) return true;
    const r = await KSConsole.apiJson("/api/mediamtx/save", { method: "POST", json: collectMtxPayload() });
    if (!r.ok) {
      flash("", r.data.error || "Could not save MediaMTX Video Stream Hub settings.");
      return false;
    }
    STATE.mediamtx = r.data.mediamtx || STATE.mediamtx;
    hydrateMtxFields(STATE);
    mtxDirty = false;
    updateSaveBar();
    return r.data.message || "Saved & updated MediaMTX Video Stream Hub live (0s AI downtime).";
  }

  function hydrate(st) {
    STATE = st;
    hydrateSysFields(st);
    hydrateWsFields(st);
    hydrateMtxFields(st);
    renderHardwareAndBadges(st);
    sysDirty = false;
    wsDirty = false;
    mtxDirty = false;
    updateSaveBar();
    applyProMode(proMode);
  }

  function syncFieldEnablement() {
    const np = STATE.network_probe || {};
    const netModeEl = document.getElementById("cfg-net-mode");
    netModeEl.disabled = !np.drivable;
    const staticOn = np.drivable && netModeEl.value === "static";
    document.querySelectorAll(".cfg-static-fld").forEach(el => { el.disabled = !staticOn; });
    const manualGpu = document.getElementById("cfg-gpu-mode").value === "manual";
    document.querySelectorAll(".cfg-gpu-sel").forEach(el => { el.disabled = !manualGpu; });
  }

  async function reloadConfigState(preserveSys) {
    const r = await KSConsole.apiJson("/api/config/state");
    if (!r.ok) return;
    const keepSys = preserveSys === true && sysDirty;
    if (!keepSys && !wsDirty && !mtxDirty) {
      hydrate(r.data);
      return;
    }
    STATE = Object.assign({}, STATE, {
      hardware: r.data.hardware,
      choices: r.data.choices,
      network_probe: r.data.network_probe,
      secrets_configured: r.data.secrets_configured,
      viewer_pin_enabled: r.data.viewer_pin_enabled
    });
    if (!keepSys) {
      STATE.settings = r.data.settings;
      hydrateSysFields(r.data);
      sysDirty = false;
    } else if (STATE.settings && r.data.settings) {
      STATE.settings.pin_enabled = r.data.settings.pin_enabled;
    }
    if (!wsDirty) {
      STATE.portal_settings = r.data.portal_settings;
      STATE.rooms = r.data.rooms;
      hydrateWsFields(r.data);
    }
    if (!mtxDirty) {
      STATE.mediamtx = r.data.mediamtx;
      hydrateMtxFields(r.data);
    }
    renderHardwareAndBadges(r.data);
    updateSaveBar();
  }

  function switchTab(tab) {
    document.querySelectorAll("[data-stab]").forEach(b => b.classList.toggle("active", b.dataset.stab === tab));
    document.querySelectorAll(".cfg-pane").forEach(p => p.classList.toggle("active", p.dataset.pane === tab));
    const url = new URL(window.location.href);
    url.searchParams.set("tab", tab);
    window.history.replaceState(null, "", url.toString());
  }

  document.querySelectorAll("[data-stab]").forEach(b => { b.onclick = () => switchTab(b.dataset.stab); });
  form.addEventListener("input", () => { syncFieldEnablement(); sysDirty = true; updateSaveBar(); });
  form.addEventListener("change", () => { syncFieldEnablement(); sysDirty = true; updateSaveBar(); });
  document.getElementById("cfg-pbtn-hold").addEventListener("input", () => { sysDirty = true; updateSaveBar(); });
  if (wsForm) {
    wsForm.addEventListener("input", () => { wsDirty = true; updateSaveBar(); });
    wsForm.addEventListener("change", () => { wsDirty = true; updateSaveBar(); });
  }
  if (mtxForm) {
    mtxForm.addEventListener("input", () => { mtxDirty = true; updateSaveBar(); });
    mtxForm.addEventListener("change", () => { mtxDirty = true; updateSaveBar(); });
  }
  const mtxApplyBtn = document.getElementById("mtx-apply-btn");
  if (mtxApplyBtn) {
    mtxApplyBtn.onclick = async () => {
      flash("", "");
      const okMsg = await saveMediamtxOnly();
      if (okMsg) flash(typeof okMsg === "string" ? okMsg : "MediaMTX Video Stream Hub updated live.", "");
    };
  }
  const mtxRefreshBtn = document.getElementById("mtx-refresh-btn");
  if (mtxRefreshBtn) {
    mtxRefreshBtn.onclick = async () => {
      const r = await KSConsole.apiJson("/api/mediamtx/state");
      if (r.ok && r.data.mediamtx) {
        STATE.mediamtx = r.data.mediamtx;
        hydrateMtxFields(STATE);
        mtxDirty = false;
        updateSaveBar();
        flash("Refreshed live MediaMTX stream telemetry.", "");
      }
    };
  }
  discardBtn.onclick = () => { flash("", ""); hydrate(STATE); };

  function collectSysForm(networkAction, allowInUse) {
    const out = {};
    for (const el of form.elements) {
      if (!el.name) continue;
      out[el.name] = el.type === "checkbox" ? el.checked : el.value;
    }
    if (wsForm && wsForm.elements["default_summary_lang"]) {
      out.interview_summary_lang = wsForm.elements["default_summary_lang"].value;
    }
    out.powerbtn_hold_seconds = document.getElementById("cfg-pbtn-hold").value;
    out.clear_controller_api_key = document.getElementById("clear_controller_api_key").checked;
    out.clear_vision_api_key = document.getElementById("clear_vision_api_key").checked;
    if (networkAction) out.network_action = true;
    if (allowInUse) out.allow_address_in_use = true;
    return out;
  }

  async function saveWorkspaceOnly() {
    if (!wsForm) return true;
    const payload = {
      org_name: wsForm.elements["org_name"].value.trim(),
      default_summary_lang: wsForm.elements["default_summary_lang"].value,
      rollup_auto_enabled: wsForm.elements["rollup_auto_enabled"].value,
      daily_auto_enabled: wsForm.elements["daily_auto_enabled"].value,
      daily_report_time: wsForm.elements["daily_report_time"].value || "23:55",
      retention_days: wsForm.elements["retention_days"].value || "0",
      default_consent_notice: wsForm.elements["default_consent_notice"].value.trim(),
      rooms: collectRoomsPayload()
    };
    const r = await KSConsole.apiJson("/api/settings/workspace", { method: "POST", json: payload });
    if (!r.ok) {
      flash("", r.data.error || "Could not save workspace settings.");
      return false;
    }
    // Commit saved workspace values into STATE immediately so Discard never reverts committed preferences
    STATE.portal_settings = Object.assign({}, STATE.portal_settings || {}, {
      org_name: payload.org_name,
      default_summary_lang: payload.default_summary_lang,
      rollup_auto_enabled: payload.rollup_auto_enabled,
      daily_auto_enabled: payload.daily_auto_enabled,
      daily_report_time: payload.daily_report_time,
      retention_days: payload.retention_days,
      default_consent_notice: payload.default_consent_notice
    });
    if (Array.isArray(STATE.rooms)) {
      const byId = {};
      for (const rm of payload.rooms) byId[rm.camera_id] = rm;
      STATE.rooms = STATE.rooms.map(c => byId[c.camera_id] ? Object.assign({}, c, { room_name: byId[c.camera_id].room_name || c.room_name, enabled: byId[c.camera_id].enabled }) : c);
    }
    wsDirty = false;
    updateSaveBar();
    return true;
  }

  async function saveChanges(networkAction, allowInUse) {
    flash("", "");
    let liveMsgs = [];
    if (wsDirty) {
      const okWs = await saveWorkspaceOnly();
      if (!okWs) return;
      liveMsgs.push("Saved workspace & room preferences");
    }
    if (mtxDirty) {
      const mtxMsg = await saveMediamtxOnly();
      if (!mtxMsg) return;
      liveMsgs.push(typeof mtxMsg === "string" ? mtxMsg : "Saved Video Relay endpoints");
    }
    if (!sysDirty && !networkAction) {
      if (liveMsgs.length) {
        flash(liveMsgs.join(" · "), "");
        await reloadConfigState(true);
      }
      return;
    }
    const r = await KSConsole.apiJson("/api/config/save", {
      method: "POST",
      json: collectSysForm(networkAction, allowInUse)
    });
    if (!r.ok) {
      flash("", r.data.error || "Failed to save configuration.");
      return;
    }
    sysDirty = false;
    updateSaveBar();
    KSConsole.watchJob(r.data.job, {
      onDone: async (j) => {
        if (j.extra && j.extra.address_in_use && !allowInUse) {
          sysDirty = true;
          updateSaveBar();
          KSConsole.openConfirm({
            title: "IPv4 Address Answered on LAN — Assign Anyway?",
            html: esc(j.summary) + "<p class='muted'>Confirm only if that IPv4 belongs to this appliance.</p>",
            btnClass: "amber",
            confirmLabel: "Assign Static IP Anyway",
            onConfirm: async () => { KSConsole.closeModal(); await saveChanges(networkAction, true); }
          });
          return;
        }
        await reloadConfigState(false);
      }
    });
  }

  saveBtn.onclick = () => saveChanges(false, false);
  document.getElementById("cfg-apply-net-btn").onclick = () => saveChanges(true, false);

  document.getElementById("ws-backfill-btn").onclick = async () => {
    const r = await KSConsole.apiJson("/api/settings/backfill", { method: "POST", json: {} });
    if (r.ok) {
      flash(r.data.message || "Historical transcripts imported.", "");
      await reloadConfigState(true);
    } else {
      flash("", r.data.error || "Import failed");
    }
  };

  document.getElementById("cfg-revert-net-btn").onclick = () => {
    KSConsole.openConfirm({
      title: "Revert Last Network Change",
      html: "Restore the previous network configuration backup and verify interface connectivity?",
      btnClass: "amber",
      confirmLabel: "Revert Network",
      onConfirm: async (showErr) => {
        const r = await KSConsole.apiJson("/api/config/network-revert", { method: "POST", json: {} });
        if (!r.ok) { showErr(r.data.error || "Revert failed"); return; }
        KSConsole.watchJob(r.data.job, { onDone: () => reloadConfigState(false) });
      }
    });
  };

  document.getElementById("cfg-probe-btn").onclick = async () => {
    const ip = document.getElementById("cfg-ctrl-ip").value.trim();
    const resEl = document.getElementById("cfg-probe-res");
    resEl.textContent = "Checking " + ip + "...";
    const r = await KSConsole.apiJson("/api/config/probe-protect", { method: "POST", json: { controller_ip: ip } });
    resEl.innerHTML = '<span class="badge ' + (r.data.ok ? "ok" : "warn") + '">' + esc(r.data.summary || r.data.error) + '</span>';
  };

  document.getElementById("cfg-autoconfig-btn").onclick = async () => {
    if (sysDirty) { flash("", "Apply or discard your unsaved appliance edits before running GPU autoconfig."); return; }
    const r = await KSConsole.apiJson("/api/config/gpu-autoconfig", { method: "POST", json: {} });
    if (!r.ok) { flash("", r.data.error || "Autoconfig failed"); return; }
    KSConsole.watchJob(r.data.job, { onDone: () => reloadConfigState(false) });
  };

  document.querySelectorAll("[data-mact]").forEach(btn => {
    btn.onclick = async () => {
      const act = btn.dataset.mact;
      if (act === "refresh") { await reloadConfigState(true); flash("Refreshed offline model cache status.", ""); return; }
      const r = await KSConsole.apiJson("/api/models/action", { method: "POST", json: { action: act } });
      if (!r.ok) { flash("", r.data.error || "Could not start model task"); return; }
      KSConsole.watchJob(r.data.job, { onDone: () => reloadConfigState(true) });
    };
  });

  document.getElementById("cfg-upload-btn").onclick = async () => {
    const fi = document.getElementById("cfg-upload-file");
    if (!fi.files || !fi.files[0]) { flash("", "Select a .tar.zst pairing backup file first."); return; }
    flash("", "");
    const file = fi.files[0];
    const resp = await fetch("/api/backup/inspect-upload?filename=" + encodeURIComponent(file.name), {
      method: "POST",
      headers: { "X-CSRF-Token": KSConsole.csrf, "Content-Type": "application/octet-stream" },
      body: file
    });
    const d = await resp.json();
    if (!resp.ok || !d.ok) { flash("", d.error || "Backup inspection refused."); return; }
    KSConsole.inspectAndConfirmRestore(d.staged, () => reloadConfigState(false));
  };

  document.getElementById("cfg-usb-scan-btn").onclick = async () => { await reloadConfigState(true); flash("Rescanned server USB ports.", ""); };
  document.getElementById("cfg-usb-backup-btn").onclick = async () => {
    const r = await KSConsole.apiJson("/api/backup/usb-backup", { method: "POST", json: {} });
    if (!r.ok) { flash("", r.data.error || "USB backup failed"); return; }
    flash("Saved Protect Pairing Backup to server USB: " + r.data.destination, "");
  };
  document.getElementById("cfg-usb-restore-btn").onclick = async () => {
    const r = await KSConsole.apiJson("/api/backup/usb-inspect", { method: "POST", json: {} });
    if (!r.ok) { flash("", r.data.error || "USB restore inspection failed"); return; }
    KSConsole.inspectAndConfirmRestore(r.data.staged, () => reloadConfigState(false));
  };

  document.getElementById("cfg-reset-adopt-btn").onclick = () => {
    KSConsole.openConfirm({
      title: "Reset UniFi Protect Pairing Only",
      html: "Saves a local rollback archive, clears mutual-TLS pairing certificates, and restarts Keystone ready to adopt into a different UniFi Protect Console.",
      requireWord: "RESET",
      btnClass: "amber",
      confirmLabel: "Reset Protect Pairing",
      onConfirm: async (showErr) => {
        const r = await KSConsole.apiJson("/api/control/reset-adoption", { method: "POST", json: { confirm: "RESET_ADOPTION" } });
        if (!r.ok) { showErr(r.data.error || "Reset failed"); return; }
        KSConsole.watchJob(r.data.job, { onDone: () => reloadConfigState(false) });
      }
    });
  };

  document.getElementById("cfg-factory-reset-btn").onclick = () => {
    KSConsole.openConfirm({
      title: "Reset Appliance to Factory Default (New Deployment)",
      html: "<p style='margin-top:0;color:var(--danger)'><strong>Permanent New-Site Wipe:</strong> Clears all UniFi Protect pairing keys, search database, room transcripts &amp; reports, API keys, rollback copies, firewall rules, passcodes, and settings.</p>" +
            "<p class='muted'>Pre-downloaded GPU AI models (~18 GB) and the <code>nvidia_rs</code> driver remain intact.</p>",
      extraHtml: '<label class="chk-card" style="margin-top:10px"><input type="checkbox" id="ks-keep-net"/>' +
        '<div><strong>Keep current LAN IP / network configuration</strong><div class="help-hint">Recommended if resetting remotely over a static IP without DHCP.</div></div></label>',
      requireWord: "RESET",
      btnClass: "danger",
      confirmLabel: "Wipe & Factory Reset",
      onConfirm: async (showErr) => {
        const keepNet = Boolean(document.getElementById("ks-keep-net") && document.getElementById("ks-keep-net").checked);
        const r = await KSConsole.apiJson("/api/control/factory-reset", {
          method: "POST",
          json: { confirm: "RESET", keep_network: keepNet }
        });
        if (!r.ok) { showErr(r.data.error || "Factory reset failed"); return; }
        KSConsole.watchJob(r.data.job, {});
      }
    });
  };

  document.getElementById("cfg-web-pin-btn").onclick = async () => {
    const p1 = document.getElementById("cfg-web-pin1").value.trim();
    const p2 = document.getElementById("cfg-web-pin2").value.trim();
    const r = await KSConsole.apiJson("/api/security/portal-pin", { method: "POST", json: { new_pin: p1, confirm_pin: p2 } });
    if (!r.ok) { flash("", r.data.error || "Failed to update Admin Passcode"); return; }
    document.getElementById("cfg-web-pin1").value = "";
    document.getElementById("cfg-web-pin2").value = "";
    flash(r.data.message || "Admin Passcode updated.", "");
  };

  document.getElementById("cfg-viewer-pin-set").onclick = async () => {
    const p1 = document.getElementById("cfg-viewer-pin1").value.trim();
    const r = await KSConsole.apiJson("/api/security/viewer-pin", { method: "POST", json: { action: "set", pin: p1 } });
    if (!r.ok) { flash("", r.data.error || "Could not set Viewer Passcode"); return; }
    document.getElementById("cfg-viewer-pin1").value = "";
    flash(r.data.message, "");
    await reloadConfigState(true);
  };

  document.getElementById("cfg-viewer-pin-clear").onclick = async () => {
    const r = await KSConsole.apiJson("/api/security/viewer-pin", { method: "POST", json: { action: "clear" } });
    if (!r.ok) { flash("", r.data.error || "Could not disable Viewer Passcode"); return; }
    flash(r.data.message, "");
    await reloadConfigState(true);
  };

  document.getElementById("cfg-tty1-pin-set").onclick = async () => {
    const pin = (document.getElementById("cfg-tty1-pin-input").value || "").trim();
    const r = await KSConsole.apiJson("/api/security/tty1-pin", { method: "POST", json: { action: "set", pin: pin } });
    if (!r.ok) { flash("", r.data.error || "Could not set tty1 PIN"); return; }
    document.getElementById("cfg-tty1-pin-input").value = "";
    flash(r.data.message, "");
    await reloadConfigState(true);
  };

  document.getElementById("cfg-tty1-pin-clear").onclick = async () => {
    const r = await KSConsole.apiJson("/api/security/tty1-pin", { method: "POST", json: { action: "clear" } });
    if (!r.ok) { flash("", r.data.error || "Could not clear tty1 PIN"); return; }
    flash(r.data.message, "");
    await reloadConfigState(true);
  };

  document.getElementById("cfg-test-audio-btn").onclick = async () => {
    const r = await KSConsole.apiJson("/api/control/test-audio", { method: "POST", json: {} });
    if (r.ok) KSConsole.watchJob(r.data.job, {});
  };

  hydrate(STATE);
  switchTab(STATE.initial_tab || "workspace");
})();
"""


def render_config_body(
    cfg_payload: dict[str, Any],
    *,
    portal_settings: dict[str, str] | None = None,
    rooms: list[dict[str, Any]] | None = None,
    viewer_pin_enabled: bool = False,
    active_tab: str = "workspace",
) -> str:
    valid_tabs = ("workspace", "protect", "mediamtx", "network", "gpu", "vision_det", "llm_stt", "models", "backup", "system")
    init_tab = active_tab if active_tab in valid_tabs else "workspace"
    full_state = {
        **cfg_payload,
        "portal_settings": portal_settings or {},
        "rooms": rooms or [],
        "viewer_pin_enabled": bool(viewer_pin_enabled),
        "initial_tab": init_tab,
    }
    safe_json = json.dumps(full_state, ensure_ascii=False).replace("</", "<\\/")
    return f"""
    <div id="cfg-err" class="alert err" style="display:none"></div>
    <div id="cfg-msg" class="alert ok" style="display:none"></div>

    <div class="settings-shell">
      <!-- Left UniFi OS Settings Navigation -->
      <nav class="settings-nav" aria-label="Settings categories">
        <div style="display:flex;justify-content:space-between;align-items:center;padding:4px 8px 10px;border-bottom:1px solid var(--line);margin-bottom:6px">
          <span style="font-weight:600;font-size:13px">View Mode</span>
          <div class="theme-seg">
            <button type="button" class="theme-btn active" data-pro-toggle="simple">Simple</button>
            <button type="button" class="theme-btn" data-pro-toggle="pro">Pro</button>
          </div>
        </div>
        <div class="snav-group">Workspace</div>
        <button type="button" class="snav-btn" data-stab="workspace">Rooms &amp; Compliance</button>

        <div class="snav-group">UniFi &amp; Network</div>
        <button type="button" class="snav-btn" data-stab="protect">UniFi Protect Pairing</button>
        <button type="button" class="snav-btn" data-stab="mediamtx">Video Relay (MediaMTX)</button>
        <button type="button" class="snav-btn" data-stab="network">Network &amp; Firewall</button>

        <div class="snav-group">AI &amp; Silicon</div>
        <button type="button" class="snav-btn" data-stab="vision_det">Camera Smart Detection</button>
        <button type="button" class="snav-btn" data-stab="llm_stt">Speech &amp; Summaries</button>
        <button type="button" class="snav-btn" data-stab="gpu">NVIDIA GPUs</button>
        <button type="button" class="snav-btn" data-stab="models">Offline Model Cache</button>

        <div class="snav-group">Administration</div>
        <button type="button" class="snav-btn" data-stab="system">Access &amp; Power Button</button>
        <button type="button" class="snav-btn" data-stab="backup">Backup &amp; Factory Reset</button>
      </nav>

      <!-- Right Settings Content Panes -->
      <div class="settings-main">
        <!-- PANE 0: WORKSPACE (ROOMS, MASTHEAD, CONSENT, SCHEDULE, RETENTION) -->
        <section class="cfg-pane" data-pane="workspace">
          <form id="ws-form" onsubmit="return false;" class="card">
            <h2>Organization, Recording Consent &amp; Retention Policy</h2>
            <p class="muted" style="margin-top:0">Changes in this section (including room names below) save together in one click with zero AI downtime. Reports marked <strong>Legal Hold</strong> are always protected from retention pruning.</p>
            <div class="form-grid">
              <div class="field">
                <label>Organization / Office Name (Report Masthead)</label>
                <input type="text" name="org_name" placeholder="e.g. Lin &amp; Partners Mediation"/>
              </div>
              <div class="field">
                <label>Summary Output Language</label>
                <select name="default_summary_lang">
                  <option value="en">English (100-language raw speech preserved)</option>
                  <option value="bilingual">Bilingual (English + Traditional Chinese)</option>
                  <option value="zh-HK">Traditional Chinese / Cantonese</option>
                </select>
              </div>
              <div class="field">
                <label>Automatic 15m &amp; Hourly Summaries</label>
                <select name="rollup_auto_enabled">
                  <option value="1">Automatic (:00 / :15 / :30 / :45)</option>
                  <option value="0">Manual Only</option>
                </select>
              </div>
              <div class="field">
                <label>Automatic Daily Digest</label>
                <select name="daily_auto_enabled">
                  <option value="1">Enabled</option>
                  <option value="0">Disabled</option>
                </select>
              </div>
              <div class="field">
                <label>Daily Digest Time</label>
                <input type="time" name="daily_report_time" value="23:55"/>
              </div>
              <div class="field">
                <label>Transcript &amp; Report Retention Window</label>
                <select name="retention_days">
                  <option value="0">Keep Forever (Manual deletion only)</option>
                  <option value="30">30 Days</option>
                  <option value="90">90 Days</option>
                  <option value="180">180 Days</option>
                  <option value="365">365 Days (1 Year)</option>
                </select>
              </div>
            </div>
            <div class="field">
              <label>Official Room Recording Consent Banner (Printed on Reports &amp; Participant Copies)</label>
              <textarea name="default_consent_notice" rows="2"></textarea>
            </div>
          </form>

          <div class="card">
            <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
              <div>
                <h2 style="margin:0">Room Display Names &amp; Daily Digest Scope</h2>
                <div class="muted">Edit any room names or digest checkboxes below, then click <strong>Save Preferences</strong>.</div>
              </div>
              <button type="button" class="btn sec sm" id="ws-backfill-btn">Sync Historical Activity</button>
            </div>
            <div style="overflow-x:auto">
              <table>
                <thead><tr><th>Friendly Room Name</th><th>Camera ID &amp; Records</th><th>Daily Digest Scope</th></tr></thead>
                <tbody id="ws-rooms-tbody"></tbody>
              </table>
            </div>
          </div>
        </section>

        <!-- PANE 1B: VIDEO RELAY & RE-PUBLISHER (MEDIAMTX) -->
        <section class="cfg-pane" data-pane="mediamtx">
          <form id="mtx-form" onsubmit="return false;" class="card">
            <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
              <div>
                <h2 style="margin:0">MediaMTX Video Stream Hub &amp; Re-Publisher</h2>
                <div class="muted">Pulls each UniFi Protect camera feed once via <code>bluenviron/mediamtx</code>, feeds NVIDIA NVDEC AI locally, and re-publishes zero-transcode video streams on configurable LAN &amp; outbound push endpoints.</div>
              </div>
              <div class="row" style="align-items:center">
                <span id="mtx-status-badge" class="badge info">Checking...</span>
                <button type="button" class="btn sec sm" id="mtx-refresh-btn">Refresh</button>
                <button type="button" class="btn sm" id="mtx-apply-btn">Apply Stream Hub Live</button>
              </div>
            </div>

            <div class="two-col" style="margin-bottom:12px">
              <label class="chk-card"><input type="checkbox" name="enabled"/><div><strong>Enable MediaMTX Stream Hub</strong><div class="help-hint">Single-pull zero-copy stream fan-out service</div></div></label>
              <label class="chk-card"><input type="checkbox" name="ingest_via_mediamtx"/><div><strong>Route GPU AI Ingest Through MediaMTX</strong><div class="help-hint">One upstream Protect pull shared by NVDEC AI &amp; viewers (auto-fallback if hub stops)</div></div></label>
              <label class="chk-card"><input type="checkbox" name="lan_read_enabled"/><div><strong>Allow LAN Stream Playback</strong><div class="help-hint">Serve RTSP, WebRTC, LL-HLS, RTMP &amp; SRT feeds on LAN</div></div></label>
              <label class="chk-card"><input type="checkbox" name="webrtc_preview_enabled"/><div><strong>Live WebRTC Preview in Camera Inspector</strong><div class="help-hint">1-click browser video preview inside Overview → Inspect</div></div></label>
            </div>

            <div class="form-grid">
              <div class="field">
                <label>Global Outbound Push Endpoint Template (Optional — zero-transcode forward)</label>
                <input type="text" name="global_push_template" placeholder="e.g. rtsp://192.168.1.50:8554/unifi/{{stream}} or rtmp://192.168.1.50:1935/live/{{slug}}"/>
                <div class="help-hint">Placeholders: <code>{{stream}}</code>, <code>{{slug}}</code>, <code>{{camera_id}}</code> · Supports <code>rtsp://</code>, <code>rtsps://</code>, <code>rtmp://</code>, <code>rtmps://</code>, <code>srt://</code>, <code>whip://</code></div>
              </div>
              <div class="field">
                <label>Optional LAN Reader Username (blank = open LAN playback)</label>
                <input type="text" name="auth_user" placeholder="Leave blank for open LAN playback"/>
              </div>
              <div class="field">
                <label>Optional LAN Reader Password</label>
                <input type="password" name="auth_password" placeholder="Leave blank to keep current"/>
                <label class="help-hint" style="display:flex;align-items:center;gap:6px">
                  <input type="checkbox" id="mtx-clear-auth-pw"/> Clear password (open LAN) <span id="mtx-auth-pw-badge"></span>
                </label>
              </div>
            </div>

            <details class="adv-box">
              <summary>Protocol Ports, Listener Toggles &amp; Outbound TLS Fingerprint</summary>
              <div class="form-grid">
                <div class="field"><label>RTSP TCP Port</label><input type="number" name="rtsp_port" min="1024" max="65535"/></div>
                <div class="field"><label>WebRTC HTTP / WHEP Port</label><input type="number" name="webrtc_port" min="1024" max="65535"/></div>
                <div class="field"><label>WebRTC ICE UDP Port</label><input type="number" name="webrtc_udp_port" min="1024" max="65535"/></div>
                <div class="field"><label>Low-Latency HLS HTTP Port</label><input type="number" name="hls_port" min="1024" max="65535"/></div>
                <div class="field"><label>RTMP TCP Port</label><input type="number" name="rtmp_port" min="1024" max="65535"/></div>
                <div class="field"><label>SRT UDP Port</label><input type="number" name="srt_port" min="1024" max="65535"/></div>
                <label class="chk-card"><input type="checkbox" name="webrtc_enabled"/><div><strong>Enable WebRTC / WHEP Server</strong></div></label>
                <label class="chk-card"><input type="checkbox" name="hls_enabled"/><div><strong>Enable Low-Latency HLS Server</strong></div></label>
                <label class="chk-card"><input type="checkbox" name="rtmp_enabled"/><div><strong>Enable RTMP Server</strong></div></label>
                <label class="chk-card"><input type="checkbox" name="srt_enabled"/><div><strong>Enable SRT Server</strong></div></label>
                <label class="chk-card"><input type="checkbox" name="default_republish_enabled"/><div><strong>Auto Re-Publish Newly Paired Cameras</strong></div></label>
                <div class="field"><label>Outbound RTSPS Target SHA-256 Fingerprint (Optional)</label><input type="text" name="global_push_dest_fingerprint" placeholder="64-hex SHA-256 certificate fingerprint"/></div>
              </div>
            </details>
          </form>

          <div class="card">
            <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
              <div>
                <h2 style="margin:0">Per-Camera Re-Publish Slugs &amp; Outbound Push Endpoints</h2>
                <div class="muted">Customize each camera's clean stream URL slug or push it to an external RTSP / RTMP / SRT / WHIP server. Unchecked cameras still route privately to GPU NVDEC without LAN playback.</div>
              </div>
            </div>
            <div style="overflow-x:auto">
              <table>
                <thead><tr><th>Camera / Room &amp; Track Status</th><th>Re-Publish</th><th>Stream Path Slug</th><th>Outbound Push Endpoint URL</th><th>Playback URLs</th></tr></thead>
                <tbody id="mtx-cams-tbody"></tbody>
              </table>
            </div>
          </div>
        </section>

        <form id="cfg-form" onsubmit="return false;">
          <!-- PANE 1: PROTECT -->
          <section class="cfg-pane card" data-pane="protect">
            <h2>UniFi Protect Pairing &amp; Virtual Devices</h2>
            <div class="form-grid">
              <div class="field">
                <label>UniFi Protect Console IPv4</label>
                <div class="row" style="gap:8px;flex-wrap:nowrap">
                  <input type="text" name="controller_ip" id="cfg-ctrl-ip" style="flex:1" required/>
                  <button type="button" class="btn sec" id="cfg-probe-btn">Test Connection</button>
                </div>
                <div id="cfg-probe-res" class="help-hint">IPv4 of UDM-Pro / UNVR / CloudKey+</div>
              </div>
              <div class="field">
                <label>Protect Integration API Key (Optional — syncs camera names)</label>
                <input type="password" name="controller_api_key" id="cfg-ctrl-key" placeholder="Leave blank to keep current"/>
                <label class="help-hint" style="display:flex;align-items:center;gap:6px">
                  <input type="checkbox" id="clear_controller_api_key"/> Clear saved key <span id="cfg-ctrl-key-badge"></span>
                </label>
              </div>
            </div>
            <div class="form-grid">
              <label class="chk-card"><input type="checkbox" name="device_enabled"/><div><strong>Virtual AI Key (:8080)</strong><div class="help-hint">100-language speech transcription, captions &amp; Find Anything search</div></div></label>
              <label class="chk-card"><input type="checkbox" name="aiport_enabled"/><div><strong>Virtual AI Port #1 (:443)</strong><div class="help-hint">Pairs up to 10 cameras for real-time smart detection</div></div></label>
            </div>

            <details class="adv-box">
              <summary>2nd Virtual AI Port (+10 Cameras) &amp; Advanced Pairing Options</summary>
              <div class="form-grid">
                <label class="chk-card"><input type="checkbox" name="aiport2_enabled"/><div><strong>Enable 2nd Virtual AI Port (+10 Cameras)</strong><div class="help-hint">Shares GPU models in-process (0 MB extra VRAM) on a dedicated LAN IP</div></div></label>
                <div class="field"><label>2nd AI Port Dedicated LAN IPv4</label><input type="text" name="aiport2_ip" placeholder="Unused LAN IPv4"/></div>
                <div class="field"><label>2nd AI Port Hostname</label><input type="text" name="aiport2_hostname"/></div>
                <div class="field"><label>2nd AI Port Parent NIC (blank = auto)</label><input type="text" name="aiport2_parent_iface"/></div>
                <div class="field"><label>2nd AI Port LAN CIDR (blank = auto)</label><input type="text" name="aiport2_subnet" placeholder="Blank = auto-detect"/></div>
                <div class="field"><label>2nd AI Port Gateway (blank = auto)</label><input type="text" name="aiport2_gateway"/></div>
                <div class="field"><label>Advertise LAN IP (blank = auto)</label><input type="text" name="advertise_ip"/></div>
                <div class="field"><label>Extra Trusted Protect CIDRs</label><input type="text" name="trusted_peers" placeholder="e.g. 192.168.1.50/32"/></div>
                <div class="field"><label>Virtual AI Key Hostname</label><input type="text" name="device_hostname"/></div>
                <div class="field"><label>Virtual AI Port #1 Hostname</label><input type="text" name="aiport_hostname"/></div>
                <label class="chk-card"><input type="checkbox" name="aiport_restream_tls"/><div><strong>Use RTSPS TLS Restream (:7441)</strong><div class="help-hint">Off = plain RTSP :7447 (lowest CPU)</div></div></label>
              </div>
            </details>
          </section>

          <!-- PANE 2: NETWORK -->
          <section class="cfg-pane card" data-pane="network">
            <h2>Network Addressing &amp; Firewall</h2>
            <div id="cfg-net-banner" style="margin-bottom:12px"></div>
            <div class="form-grid">
              <div class="field"><label>Appliance Hostname</label><input type="text" name="system_hostname"/></div>
              <div class="field"><label>Network Interface</label><select name="network_iface" id="cfg-net-iface"></select></div>
              <div class="field"><label>IPv4 Mode</label><select name="network_mode" id="cfg-net-mode"><option value="dhcp">DHCP (Automatic)</option><option value="static">Static IPv4</option></select></div>
              <div class="field"><label>Static IPv4 / CIDR</label><input type="text" name="static_ip_cidr" class="cfg-static-fld" placeholder="e.g. 192.168.1.50/24"/></div>
              <div class="field"><label>Default Gateway</label><input type="text" name="static_gateway" class="cfg-static-fld" placeholder="e.g. 192.168.1.1"/></div>
              <div class="field"><label>DNS Servers</label><input type="text" name="static_dns" class="cfg-static-fld" placeholder="e.g. 192.168.1.1"/></div>
            </div>
            <details class="adv-box">
              <summary>Firewall Ports (SSH &amp; Debug Status)</summary>
              <div class="form-grid" style="margin-bottom:0">
                <label class="chk-card"><input type="checkbox" name="ssh_enabled"/><div><strong>Allow SSH Login (TCP :22)</strong></div></label>
                <label class="chk-card"><input type="checkbox" name="web_lan_enabled"/><div><strong>Expose Raw Debug JSON on LAN (:8088)</strong></div></label>
              </div>
            </details>
            <div class="row" style="margin-top:14px">
              <button type="button" class="btn" id="cfg-apply-net-btn">Apply Network &amp; Firewall Now</button>
              <button type="button" class="btn amber" id="cfg-revert-net-btn" style="display:none">Revert Last Network Change</button>
            </div>
          </section>

          <!-- PANE 3: GPUS -->
          <section class="cfg-pane card" data-pane="gpu">
            <h2>NVIDIA GPUs &amp; Hardware Acceleration</h2>
            <div id="cfg-gpus-table" style="margin-bottom:14px"></div>
            <div class="form-grid">
              <div class="field">
                <label>GPU Workload Assignment</label>
                <select name="gpu_pin_mode" id="cfg-gpu-mode">
                  <option value="auto">Automatic (Smart Single / Dual-GPU Partitioning)</option>
                  <option value="manual">Manual GPU Pinning</option>
                </select>
              </div>
              <div class="field">
                <label>Camera Video Decode</label>
                <select name="ffmpeg_hwaccel">
                  <option value="auto">NVIDIA NVDEC Hardware Decode (Recommended)</option>
                  <option value="none">Software CPU Decode</option>
                </select>
              </div>
            </div>
            <details class="adv-box">
              <summary>Manual GPU Pinning &amp; Context Recovery</summary>
              <div class="form-grid">
                <div class="field"><label>Vision Pipelines GPU</label><select name="keystone_gpu_uuid" class="cfg-gpu-sel"></select></div>
                <div class="field"><label>Whisper Speech GPU</label><select name="whisper_gpu_uuid" class="cfg-gpu-sel"></select></div>
                <div class="field"><label>Ollama Vision-LLM GPU</label><select name="ollama_gpu_uuid" class="cfg-gpu-sel"></select></div>
                <div class="field"><label>2nd AI Port GPU</label><select name="aiport2_gpu_uuid" class="cfg-gpu-sel"></select></div>
                <label class="chk-card"><input type="checkbox" name="restart_on_gpu_loss"/><div><strong>Auto-Recover on GPU Context Loss</strong></div></label>
              </div>
              <button type="button" class="btn sec sm" id="cfg-autoconfig-btn">Re-Run GPU Topology &amp; CDI Autoconfig</button>
            </details>
          </section>

          <!-- PANE 4: DETECTORS -->
          <section class="cfg-pane card" data-pane="vision_det">
            <h2>Smart Camera Detection, Faces, License Plates &amp; Audio</h2>
            <div class="form-grid">
              <label class="chk-card"><input type="checkbox" name="package_enabled"/><div><strong>Package Detection</strong><div class="help-hint">Doorstep parcel detection</div></div></label>
              <label class="chk-card"><input type="checkbox" name="faces_enabled"/><div><strong>Face Recognition</strong><div class="help-hint">High-detail face embeddings &amp; matching</div></div></label>
              <label class="chk-card"><input type="checkbox" name="enhance_enabled"/><div><strong>Low-Res Face &amp; Plate Super-Resolution</strong><div class="help-hint">GFPGAN + 4× Real-ESRGAN restoration</div></div></label>
              <label class="chk-card"><input type="checkbox" name="lpr_enabled"/><div><strong>License Plate Recognition (LPR)</strong><div class="help-hint">Plate localization + OCR</div></div></label>
              <label class="chk-card"><input type="checkbox" name="audio_vad_enabled"/><div><strong>Speech Voice Activity (VAD)</strong><div class="help-hint">Triggers live room transcription</div></div></label>
              <label class="chk-card"><input type="checkbox" name="audio_alarms_enabled"/><div><strong>Smart Sound Alarms</strong><div class="help-hint">Glass break, siren, smoke/CO, bark</div></div></label>
            </div>
            <div class="field" style="margin-bottom:12px">
              <label>Known Vehicles (<code>PLATE=Description; PLATE2=Description</code>)</label>
              <input type="text" name="vehicles_spec" placeholder="e.g. ABC1234=Office Van; XYZ999=Partner Sedan"/>
            </div>

            <details class="adv-box">
              <summary>Advanced Model Selection, FPS &amp; Confidence Thresholds</summary>
              <div class="form-grid" style="margin-bottom:0">
                <div class="field"><label>Object Detector</label><select name="detector_variant" id="cfg-det-var"></select></div>
                <div class="field"><label>Detection Sample FPS</label><input type="number" name="detect_fps" step="0.1" min="0.2" max="15"/></div>
                <div class="field"><label>Object Confidence Floor</label><input type="number" name="confidence_threshold" step="0.01" min="0.20" max="0.95"/></div>
                <div class="field"><label>Max Frame Width (px)</label><select name="analyze_max_width"><option value="640">640</option><option value="960">960</option><option value="1280">1280</option><option value="1920">1920</option></select></div>
                <div class="field"><label>Distant Motion Crops</label><select name="motion_crops"><option value="0">0</option><option value="1">1</option><option value="2">2</option><option value="3">3</option><option value="4">4</option></select></div>
                <div class="field"><label>Package Weights</label><select name="package_quantization" id="cfg-pkg-q"></select></div>
                <label class="chk-card"><input type="checkbox" name="package_clip_verify"/><div><strong>CLIP Package Verification</strong></div></label>
                <div class="field"><label>Face Detector</label><select name="face_detector" id="cfg-face-det"></select></div>
                <div class="field"><label>Face Scan Size (px)</label><select name="face_det_size"><option value="640">640</option><option value="800">800</option><option value="1024">1024</option><option value="1280">1280</option></select></div>
                <div class="field"><label>Face Embedder</label><select name="face_recognizer" id="cfg-face-rec"></select></div>
                <div class="field"><label>Face Match Similarity</label><input type="number" name="face_min_similarity" step="0.01" min="0.20" max="0.95"/></div>
                <div class="field"><label>Plate Detector</label><select name="lpr_detector" id="cfg-lpr-det"></select></div>
                <div class="field"><label>Plate OCR Model</label><select name="lpr_ocr_model" id="cfg-lpr-ocr"></select></div>
                <div class="field"><label>Plate Format</label><select name="lpr_plate_format"><option value="us">us</option><option value="de">de</option><option value="us,de">us,de</option></select></div>
                <div class="field"><label>Sound Alarm Threshold</label><input type="number" name="audio_alarms_threshold" step="0.01" min="0.10" max="0.95"/></div>
              </div>
            </details>
          </section>

          <!-- PANE 5: STT & LLM -->
          <section class="cfg-pane card" data-pane="llm_stt">
            <h2>Speech-to-Text, Vision Descriptions &amp; Find Anything Search</h2>
            <div class="form-grid">
              <div class="field"><label>Speech-to-Text Engine</label><select name="stt_profile" id="cfg-stt-prof"></select></div>
              <div class="field"><label>Spoken Language (blank = auto-detect 100+ languages)</label><input type="text" name="stt_language" placeholder="Automatic (or en, zh, yue, es, fr, de, ja...)"/></div>
              <div class="field"><label>Visual Event Descriptions (AI Summary)</label><select name="vision_provider" id="cfg-vis-prov"></select></div>
              <div class="field"><label>Visual Description Output Language</label><input type="text" name="vision_language" placeholder="English"/></div>
            </div>
            <div class="form-grid">
              <label class="chk-card"><input type="checkbox" name="retroactive_processing"/><div><strong>Index Historical NVR Thumbnails</strong><div class="help-hint">Backfills older UniFi Protect events for Find Anything search</div></div></label>
              <label class="chk-card"><input type="checkbox" name="interview_portal_enabled"/><div><strong>Keep Web Console &amp; Transcript Portal Active (:8090)</strong></div></label>
            </div>

            <details class="adv-box">
              <summary>Advanced Precision, Model Name &amp; Custom Endpoints</summary>
              <div class="form-grid" style="margin-bottom:0">
                <div class="field"><label>Whisper GPU Precision</label><select name="whisper_compute_type"><option value="auto">auto</option><option value="float16">float16</option><option value="int8_float16">int8_float16</option></select></div>
                <div class="field"><label>Vision-LLM Model</label><input type="text" name="vision_model" placeholder="qwen3.5:9b"/></div>
                <div class="field"><label>Vision-LLM Base URL</label><input type="text" name="vision_base_url" placeholder="http://127.0.0.1:11434"/></div>
                <div class="field">
                  <label>External Vision API Key (Cloud only)</label>
                  <input type="password" name="vision_api_key" id="cfg-vis-key" placeholder="Leave blank to keep local"/>
                  <label class="help-hint" style="display:flex;align-items:center;gap:6px"><input type="checkbox" id="clear_vision_api_key"/> Clear saved key <span id="cfg-vis-key-badge"></span></label>
                </div>
                <div class="field"><label>CLIP Embedding Precision</label><select name="clip_quantization"><option value="fp16">fp16 (Recommended)</option><option value="fp32">fp32</option></select></div>
                <div class="field"><label>Find Anything Query Language</label><select name="search_language" id="cfg-srch-lang"></select></div>
              </div>
            </details>
          </section>
        </form>

        <!-- PANE 6: MODELS -->
        <section class="cfg-pane card" data-pane="models">
          <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px">
            <div>
              <h2 style="margin:0">Offline AI Model Cache</h2>
              <div class="muted">Pre-downloaded models verified by SHA-256 so your appliance operates 100% offline.</div>
            </div>
            <span id="cfg-models-count" class="badge ok"></span>
          </div>
          <div class="row" style="margin-bottom:14px">
            <button type="button" class="btn sec" data-mact="refresh">Refresh</button>
            <button type="button" class="btn" data-mact="onnx">Verify / Download 13 ONNX Models</button>
            <button type="button" class="btn" data-mact="whisper">Pre-Download Whisper Large-v3</button>
            <button type="button" class="btn sec" data-mact="qwen9b">Pull Ollama Qwen3.5 9B</button>
            <button type="button" class="btn sec" data-mact="qwen4b">Pull Ollama Qwen3.5 4B</button>
          </div>
          <table>
            <thead><tr><th>Model</th><th>Family</th><th>Availability</th><th>Disk Size</th></tr></thead>
            <tbody id="cfg-models-tbody"></tbody>
          </table>
        </section>

        <!-- PANE 7: BACKUP & RESET -->
        <section class="cfg-pane" data-pane="backup">
          <div class="card">
            <h2>UniFi Protect Pairing Backup &amp; Restore</h2>
            <p class="muted" style="margin-top:0">Download a portable pairing backup (<code>.tar.zst</code>) so you can migrate or restore your adopted AI Key, Virtual AI Ports, and paired cameras without re-adopting in UniFi Protect.</p>
            <div class="two-col">
              <div class="card subtle" style="margin:0">
                <h3>Browser Download &amp; Restore</h3>
                <div style="margin-bottom:12px">
                  <a class="btn" href="/api/backup/download">Download Protect Pairing Backup (.tar.zst)</a>
                </div>
                <div class="field">
                  <label>Restore From Backup File</label>
                  <div class="row">
                    <input type="file" id="cfg-upload-file" accept=".zst,.tar.zst,application/zstd,application/octet-stream"/>
                    <button type="button" class="btn sec" id="cfg-upload-btn">Inspect &amp; Restore</button>
                  </div>
                </div>
              </div>
              <div class="card subtle" style="margin:0">
                <h3>Physical Server USB Drive</h3>
                <div id="cfg-usb-list" class="muted" style="margin-bottom:10px"></div>
                <div class="row">
                  <button type="button" class="btn sec sm" id="cfg-usb-scan-btn">Rescan USB</button>
                  <button type="button" class="btn sm" id="cfg-usb-backup-btn">Save to USB</button>
                  <button type="button" class="btn sec sm" id="cfg-usb-restore-btn">Restore From USB</button>
                </div>
              </div>
            </div>
          </div>

          <div class="card" style="border-color:rgba(255,59,48,0.35)">
            <h2 style="color:var(--danger)">Danger Zone — Pairing &amp; Factory Default Resets</h2>
            <div class="two-col">
              <div class="card subtle" style="margin:0">
                <h3>Reset UniFi Protect Pairing Only</h3>
                <p class="muted">Saves a local rollback copy and clears Protect pairing certificates so this appliance can pair with a new UniFi Protect Console. Keeps room transcripts, passcodes, and settings.</p>
                <button type="button" class="btn amber" id="cfg-reset-adopt-btn">Reset Protect Pairing...</button>
              </div>
              <div class="card subtle" style="margin:0">
                <h3 style="color:var(--danger)">Factory Default Reset (New Deployment)</h3>
                <p class="muted">Wipes all Protect pairing keys, search database, room transcripts &amp; reports, API keys, rollbacks, passcodes, and settings while preserving the ~18 GB offline AI models.</p>
                <button type="button" class="btn danger" id="cfg-factory-reset-btn">Reset to Factory Default...</button>
              </div>
            </div>
          </div>
        </section>

        <!-- PANE 8: ACCESS PASSCODES & POWER BUTTON -->
        <section class="cfg-pane" data-pane="system">
          <div class="card">
            <h2>Access Passcodes &amp; Role Separation</h2>
            <div class="two-col">
              <div class="card subtle" style="margin:0">
                <h3>Administrator Passcode (Full Control)</h3>
                <p class="muted" style="margin-top:0">Grants full access to Timelines, Reports, System maintenance, and Appliance Settings.</p>
                <div class="row">
                  <input type="password" id="cfg-web-pin1" minlength="4" maxlength="64" placeholder="New Admin Passcode" style="flex:1"/>
                  <input type="password" id="cfg-web-pin2" minlength="4" maxlength="64" placeholder="Confirm" style="flex:1"/>
                  <button type="button" class="btn" id="cfg-web-pin-btn">Update</button>
                </div>
              </div>

              <div class="card subtle" style="margin:0">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
                  <h3 style="margin:0">Staff / Viewer Passcode (Optional)</h3>
                  <span id="cfg-viewer-pin-badge" class="badge muted"></span>
                </div>
                <p class="muted" style="margin-top:0">Allows staff or managers to search timelines, tag participants, and print/download PDF &amp; ZIP copies—without access to Settings, Reboot, or Factory Reset.</p>
                <div class="row">
                  <input type="password" id="cfg-viewer-pin1" minlength="4" maxlength="64" placeholder="4–64 char Viewer Passcode" style="flex:1"/>
                  <button type="button" class="btn sec" id="cfg-viewer-pin-set">Enable Viewer</button>
                  <button type="button" class="btn sec" id="cfg-viewer-pin-clear">Disable</button>
                </div>
              </div>
            </div>
          </div>

          <div class="card">
            <h2>Physical Server Monitor Lock &amp; Power Button</h2>
            <div class="two-col">
              <div>
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
                  <strong>Physical <code>tty1</code> Screen PIN (4–8 digits)</strong>
                  <span id="cfg-tty1-pin-badge" class="badge muted"></span>
                </div>
                <div class="row">
                  <input type="password" id="cfg-tty1-pin-input" pattern="[0-9]*" maxlength="8" placeholder="4–8 digit PIN" style="flex:1"/>
                  <button type="button" class="btn sec" id="cfg-tty1-pin-set">Set PIN</button>
                  <button type="button" class="btn sec" id="cfg-tty1-pin-clear">Unlock</button>
                </div>
              </div>
              <div>
                <div class="row" style="margin-bottom:10px">
                  <div class="field">
                    <label>Power-Button Hold Seconds</label>
                    <input type="number" id="cfg-pbtn-hold" step="0.1" min="0.5" max="5.0"/>
                  </div>
                  <button type="button" class="btn sec" id="cfg-test-audio-btn">Test Voice &amp; Chimes</button>
                </div>
                <div class="row">
                  <a class="btn sec sm" href="/wizard">Run Guided Setup Wizard Again</a>
                  <a class="btn sec sm" href="/system">Open Live Logs &amp; Diagnostics →</a>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>

    <!-- Consequence-Aware Sticky Unsaved Changes Bar -->
    <div class="sticky-save-bar" id="sticky-save-bar">
      <div id="sticky-save-text">Unsaved changes</div>
      <div class="row">
        <button type="button" class="btn sec" id="cfg-discard-btn">Discard</button>
        <button type="button" class="btn" id="cfg-save-btn">Save Changes</button>
      </div>
    </div>

    <script id="config-init" type="application/json">{safe_json}</script>
    <script>{_SETTINGS_JS}</script>
    """
