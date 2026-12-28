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
            st, st_lvl = "CPU-FALLBK", "danger"
        elif "CUDA" in prov or "Tensorrt" in prov:
            eng, eng_lvl = "GPU CUDA", "ok"
            st, st_lvl = "VRAM READY", "ok"
        elif prov == "unloaded":
            eng, eng_lvl = "GPU LAZY", "warn"
            st, st_lvl = ("VRAM READY", "ok") if loaded_ov else ("ON-DISK", "warn")
        else:
            eng, eng_lvl = "CPU ONNX", "info"
            st, st_lvl = "RAM READY", "info"

        rows.append(
            {
                "name": name,
                "short": short,
                "engine": eng,
                "engine_level": eng_lvl,
                "state": st,
                "state_level": st_lvl,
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
            w_st, w_lvl = "VRAM READY", "ok"
        elif whisper_up:
            w_st, w_lvl = "ON-DISK", "warn"
        else:
            w_st, w_lvl = "OFFLINE", "danger"
        w_short = "Whisper Turbo" if "turbo" in str(stt_info.get("model") or "") else "Whisper Large-v3"
        rows.append(
            {
                "name": f"Whisper ({w_short})",
                "short": w_short,
                "engine": "GPU CUDA",
                "engine_level": "ok",
                "state": w_st,
                "state_level": w_lvl,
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
        rows.append(
            {
                "name": f"Ollama ({mname})",
                "short": mname[:12],
                "engine": "GPU OLLAMA",
                "engine_level": "ollama",
                "state": "VRAM READY" if in_vram else f"DISK {sz_gb:.1f}G",
                "state_level": "ok" if in_vram else "muted",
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

        return {
            "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "hostname": socket.gethostname(),
            "advertise_ip": plain_text(adv_ip),
            "driver_badge": detect_gpu_driver_badge(),
            "setup_completed": bool(meta.setup_completed),
            "pin_enabled": bool(meta.pin_enabled),
            "attention": monitor_attention_structured(cfg_lib.load_reconcile_status(self.paths), time.time()),
            "interrupted_network": interrupted_msg,
            "active_job": self.jobs.active_job(),
            "services": {
                "keystone": ks is not None,
                "postgres": pg_up,
                "whisper": whisper_up,
                "ollama": ollama_tags is not None,
            },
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
                ["/usr/bin/journalctl", "-u", "keystone.service", "-u", "keystone-interview.service", "--no-pager", "-n", str(n)],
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
# Zero-Dependency Offline HTML / CSS / JS Builders for Unified :8090 UI
# ======================================================================

CONSOLE_EXTRA_CSS = """
  .wrap.wide { max-width: 1420px; }
  .btn.amber { background: #b45309; color: #fff; }
  .btn.amber:hover { background: #92400e; }
  .btn.danger { background: #b91c1c; color: #fff; }
  .btn.danger:hover { background: #991b1b; }
  .btn:disabled { opacity: 0.55; cursor: not-allowed; }
  .alert.warn { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
  .alert.info { background: #eff6ff; color: #1e40af; border: 1px solid #93c5fd; }

  .noc-bar {
    background: #0f172a; color: #f8fafc; border-radius: 10px; padding: 14px 18px;
    margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center;
    gap: 14px; flex-wrap: wrap; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.10);
  }
  .noc-title { font-size: 17px; font-weight: 700; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .noc-sub { font-size: 12.5px; color: #94a3b8; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .noc-actions { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }

  .badge {
    display: inline-flex; align-items: center; gap: 4px; padding: 2px 9px; border-radius: 999px;
    font-size: 11.5px; font-weight: 700; letter-spacing: 0.01em; white-space: nowrap;
  }
  .badge.ok { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
  .badge.warn { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
  .badge.danger { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
  .badge.info { background: #dbeafe; color: #1e40af; border: 1px solid #93c5fd; }
  .badge.ollama { background: #f3e8ff; color: #6b21a8; border: 1px solid #d8b4fe; }
  .badge.muted { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
  .badge.dark { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; }

  .strip-card {
    background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 11px 16px;
    margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center;
    gap: 10px; flex-wrap: wrap;
  }
  .strip-group { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; font-size: 12.5px; }

  .hw-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 14px; margin-bottom: 14px;
  }
  .gauge-row { margin-bottom: 9px; }
  .gauge-label {
    display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 600;
    margin-bottom: 3px; font-variant-numeric: tabular-nums;
  }
  .gauge-track {
    height: 9px; background: #e2e8f0; border-radius: 999px; overflow: hidden;
  }
  .gauge-fill {
    height: 100%; background: #2563eb; border-radius: 999px; transition: width 0.25s ease;
  }
  .gauge-fill.ok { background: #16a34a; }
  .gauge-fill.warn { background: #d97706; }
  .gauge-fill.danger { background: #dc2626; }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .kpi-tile {
    background: #fff; border: 1px solid var(--line); border-radius: 9px; padding: 11px 14px;
  }
  .kpi-label { font-size: 11.5px; font-weight: 700; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em; }
  .kpi-val { font-size: 18px; font-weight: 800; color: #0f172a; margin: 3px 0 2px; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 12px; color: #475569; font-variant-numeric: tabular-nums; }

  .two-col {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 14px; align-items: start;
  }
  @media (max-width: 640px) {
    .two-col, .hw-grid { grid-template-columns: 1fr; }
  }

  .cfg-tabs {
    display: flex; gap: 5px; flex-wrap: wrap; background: #e2e8f0; padding: 6px;
    border-radius: 10px; margin-bottom: 14px;
  }
  .cfg-tab {
    border: 0; background: transparent; color: #334155; font-weight: 700; font-size: 12.5px;
    padding: 8px 12px; border-radius: 7px; cursor: pointer;
  }
  .cfg-tab:hover { background: rgba(255,255,255,0.65); color: #0f172a; }
  .cfg-tab.active { background: #1e3a8a; color: #fff; box-shadow: 0 1px 3px rgba(15,23,42,0.18); }
  .cfg-pane { display: none; }
  .cfg-pane.active { display: block; }

  .form-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 13px 16px; margin-bottom: 14px;
  }
  .chk-card {
    display: flex; align-items: flex-start; gap: 9px; padding: 10px 12px;
    border: 1px solid #e2e8f0; border-radius: 8px; background: #f8fafc; cursor: pointer;
  }
  .chk-card input[type=checkbox] { margin-top: 3px; transform: scale(1.12); }
  .help-hint { font-size: 11.5px; color: #64748b; margin-top: 2px; }

  .wiz-steps {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 16px;
  }
  .wiz-step-btn {
    border: 1px solid var(--line); background: #fff; border-radius: 8px; padding: 10px 12px;
    text-align: left; cursor: pointer; font: inherit;
  }
  .wiz-step-btn.active { border-color: #2563eb; background: #eff6ff; box-shadow: 0 0 0 1px #2563eb; }
  .wiz-step-btn.done { border-color: #86efac; background: #f0fdf4; }
  .preset-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .preset-card {
    border: 2px solid #cbd5e1; border-radius: 10px; padding: 13px 15px; cursor: pointer; background: #fff;
    transition: border-color 0.12s, background 0.12s;
  }
  .preset-card:hover { border-color: #3b82f6; }
  .preset-card.active { border-color: #1d4ed8; background: #eff6ff; }

  .log-box {
    background: #0f172a; color: #e2e8f0; font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    padding: 12px 14px; border-radius: 8px; max-height: 400px; overflow: auto; white-space: pre-wrap;
    word-break: break-word; border: 1px solid #334155;
  }

  .ks-backdrop {
    position: fixed; inset: 0; background: rgba(15, 23, 42, 0.62); z-index: 1000;
    display: none; align-items: center; justify-content: center; padding: 16px;
  }
  .ks-backdrop.open { display: flex; }
  .ks-modal {
    background: #fff; border-radius: 12px; max-width: 680px; width: 100%; padding: 20px 22px;
    box-shadow: 0 20px 50px rgba(15, 23, 42, 0.32); border: 1px solid #cbd5e1; max-height: 90vh;
    display: flex; flex-direction: column; gap: 12px;
  }
  .ks-modal h3 { margin: 0; font-size: 17px; color: #0f172a; }
  .ks-modal-foot { display: flex; justify-content: flex-end; gap: 8px; flex-wrap: wrap; margin-top: 4px; }
"""

CONSOLE_GLOBAL_MODAL_AND_JS = r"""
<div id="ks-modal-backdrop" class="ks-backdrop" role="dialog" aria-modal="true">
  <div class="ks-modal">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px">
      <h3 id="ks-modal-title">Operation</h3>
      <span id="ks-modal-badge" class="badge info" style="display:none"></span>
    </div>
    <div id="ks-modal-body" style="font-size:13.5px;overflow-y:auto"></div>
    <pre id="ks-modal-logs" class="log-box" style="display:none;margin:0;max-height:280px"></pre>
    <div id="ks-modal-foot" class="ks-modal-foot"></div>
  </div>
</div>
<script>
window.KSConsole = (function() {
  const meta = document.querySelector('meta[name="csrf-token"]');
  const CSRF = meta ? meta.getAttribute("content") : "";
  const backdrop = document.getElementById("ks-modal-backdrop");
  const titleEl = document.getElementById("ks-modal-title");
  const badgeEl = document.getElementById("ks-modal-badge");
  const bodyEl = document.getElementById("ks-modal-body");
  const logsEl = document.getElementById("ks-modal-logs");
  const footEl = document.getElementById("ks-modal-foot");
  let pollTimer = null;

  function esc(s) {
    const d = document.createElement("div");
    d.textContent = s == null ? "" : String(s);
    return d.innerHTML;
  }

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

  function closeModal() {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    if (backdrop) backdrop.classList.remove("open");
  }

  function openConfirm(opts) {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    titleEl.textContent = opts.title || "Confirm Action";
    badgeEl.style.display = "none";
    logsEl.style.display = "none";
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
    footEl.innerHTML = '';
    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn sec";
    cancelBtn.textContent = opts.cancelLabel || "Cancel";
    cancelBtn.onclick = () => { closeModal(); if (opts.onCancel) opts.onCancel(); };

    const okBtn = document.createElement("button");
    okBtn.type = "button";
    okBtn.className = "btn " + (opts.btnClass || "");
    okBtn.textContent = opts.confirmLabel || "Confirm";
    okBtn.onclick = async () => {
      const errBox = document.getElementById("ks-confirm-err");
      if (opts.requireWord) {
        const typed = (document.getElementById("ks-confirm-word").value || "").trim();
        if (typed !== opts.requireWord) {
          errBox.textContent = 'Please type "' + opts.requireWord + '" accurately to proceed.';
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
    if (inp) setTimeout(() => inp.focus(), 40);
  }

  function waitForFactoryResetFinish() {
    badgeEl.className = "badge warn";
    badgeEl.textContent = "RESETTING";
    bodyEl.innerHTML = "Factory reset wiped portal credentials and is re-creating clean PostgreSQL &amp; Keystone containers. Waiting for startup to finish...";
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
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    backdrop.classList.add("open");

    function render(j) {
      titleEl.textContent = j.title || "Background Operation";
      badgeEl.style.display = "inline-flex";
      if (j.status === "running") {
        badgeEl.className = "badge info";
        badgeEl.textContent = "RUNNING...";
      } else if (j.status === "error" || j.level === "danger") {
        badgeEl.className = "badge danger";
        badgeEl.textContent = "FAILED";
      } else if (j.level === "warn") {
        badgeEl.className = "badge warn";
        badgeEl.textContent = "COMPLETED WITH WARNING";
      } else {
        badgeEl.className = "badge ok";
        badgeEl.textContent = "COMPLETED";
      }
      let extraHtml = "";
      if (j.extra && j.extra.new_url) {
        extraHtml += '<div class="alert info" style="margin-top:8px;margin-bottom:0">Static IP updated — if your browser loses connection on this address, open <a href="' +
          esc(j.extra.new_url) + '"><strong>' + esc(j.extra.new_url) + '</strong></a>.</div>';
      }
      bodyEl.innerHTML = "<div><strong>" + esc(j.summary || "") + "</strong></div>" + extraHtml;
      logsEl.style.display = "block";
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
          pBtn.className = "btn green";
          pBtn.href = o.primaryHref;
          pBtn.textContent = o.primaryLabel || "Open NOC Monitor →";
          footEl.appendChild(pBtn);
        }
        const clsBtn = document.createElement("button");
        clsBtn.type = "button";
        clsBtn.className = "btn sec";
        clsBtn.textContent = "Close";
        clsBtn.onclick = () => {
          closeModal();
          if (o.onDone) o.onDone(j);
        };
        footEl.appendChild(clsBtn);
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
          } else if (o.onDone && !(res.data.job.extra && res.data.job.extra.redirect)) {
            o.onDone(res.data.job);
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
      title: "Reload All AI Models & CUDA Containers",
      html: "Re-runs <code>keystone-gpu-autoconfig</code>, reconciles PostgreSQL access, recreates <code>keystone</code>, <code>ollama</code>, and <code>whisper</code> containers, and pre-warms all GPU VRAM models (~20–45s).",
      confirmLabel: "Reload All Models Now",
      onConfirm: async (showErr) => {
        const r = await apiJson("/api/control/reload", { method: "POST", json: { confirm: true } });
        if (!r.ok) { showErr(r.data.error || "Reload refused"); return; }
        watchJob(r.data.job, { onDone: onDone });
      }
    });
  }

  function triggerReboot() {
    openConfirm({
      title: "Reboot Keystone Appliance",
      html: "This will cleanly restart the Linux appliance OS and all GPU containers. Camera AI detection will pause for ~35–60 seconds while rebooting.",
      requireWord: "REBOOT",
      btnClass: "amber",
      confirmLabel: "Reboot Appliance Now",
      onConfirm: async (showErr) => {
        const r = await apiJson("/api/control/reboot", { method: "POST", json: { confirm: "REBOOT" } });
        if (!r.ok) { showErr(r.data.error || "Reboot refused"); return; }
        titleEl.textContent = "Rebooting Appliance...";
        badgeEl.style.display = "inline-flex";
        badgeEl.className = "badge warn";
        badgeEl.textContent = "REBOOTING";
        bodyEl.innerHTML = "System reboot initiated. This page will automatically reconnect as soon as the appliance is back online...";
        logsEl.style.display = "none";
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
      title: "Power Off / Shutdown Appliance",
      html: "<p style='margin-top:0'><strong>Warning:</strong> The appliance will play the 3 alert chimes + offline <em>Kokoro-82M</em> neural voice shutdown announcement and power completely <strong>OFF</strong>.</p>" +
            "<p style='margin-bottom:0' class='muted'>You will need physical power-button access (or Wake-on-LAN / smart PDU) to turn the computer back on.</p>",
      requireWord: "SHUTDOWN",
      btnClass: "danger",
      confirmLabel: "Announce & Power Off Now",
      onConfirm: async (showErr) => {
        const r = await apiJson("/api/control/shutdown", { method: "POST", json: { confirm: "SHUTDOWN" } });
        if (!r.ok) { showErr(r.data.error || "Shutdown refused"); return; }
        titleEl.textContent = "Shutting Down Appliance";
        badgeEl.style.display = "inline-flex";
        badgeEl.className = "badge danger";
        badgeEl.textContent = "POWERING OFF";
        bodyEl.innerHTML = "Shutdown voice announcement &amp; clean OS poweroff initiated. It is safe to disconnect power once fans stop.";
        logsEl.style.display = "none";
        footEl.innerHTML = "";
      }
    });
  }

  function inspectAndConfirmRestore(staged, onDone) {
    const warns = (staged.warnings || []).map(w => '<div class="alert warn" style="margin:6px 0">' + esc(w) + '</div>').join("");
    const files = (staged.files || []).map(f => "<code>" + esc(f) + "</code>").join(", ") || "none";
    const html =
      '<div style="display:flex;flex-direction:column;gap:6px">' +
      '<div><strong>Archive:</strong> <code>' + esc(staged.archive) + '</code> (format ' + esc(staged.format) + ')</div>' +
      '<div><strong>Source Host &amp; Created:</strong> ' + esc(staged.source_host) + ' · ' + esc(staged.created) + '</div>' +
      '<div><strong>UniFi Protect Console IP in Backup:</strong> <code>' + esc(staged.controller_ip) + '</code> (current: <code>' + esc(staged.local_controller_ip) + '</code>)</div>' +
      '<div><strong>Identity Files (' + (staged.files || []).length + '):</strong> ' + files + '</div>' +
      '<div class="muted">A timestamped rollback copy of your current identity is saved automatically before restoring.</div>' +
      warns +
      '</div>';
    openConfirm({
      title: "Confirm 11 KB UniFi Protect Identity Restore",
      html: html,
      confirmLabel: "Restore Identity & Reload Stack",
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

  return {
    csrf: CSRF,
    esc: esc,
    apiJson: apiJson,
    openConfirm: openConfirm,
    closeModal: closeModal,
    watchJob: watchJob,
    triggerReload: triggerReload,
    triggerReboot: triggerReboot,
    triggerShutdown: triggerShutdown,
    inspectAndConfirmRestore: inspectAndConfirmRestore
  };
})();
</script>
"""


def render_monitor_body(snapshot: dict[str, Any]) -> str:
    safe_json = json.dumps(snapshot, ensure_ascii=False).replace("</", "<\\/")
    return f"""
    <div class="noc-bar">
      <div>
        <div class="noc-title">
          <span id="mon-host">Keystone Appliance</span>
          <span id="mon-ip" class="badge dark"></span>
          <span id="mon-driver" class="badge ok"></span>
        </div>
        <div class="noc-sub" id="mon-sub">Loading live GPU &amp; camera telemetry...</div>
      </div>
      <div class="noc-actions">
        <button type="button" class="btn-ghost" id="mon-pause-btn">Live 2s: ON</button>
        <button type="button" class="btn-ghost" id="mon-refresh-btn">Refresh</button>
        <button type="button" class="btn" id="mon-reload-btn">1 · Reload All Models</button>
        <a class="btn sec" href="/config">4 · Configure (8 Tabs)</a>
        <a class="btn sec" href="/wizard">Setup Wizard</a>
        <button type="button" class="btn amber" id="mon-reboot-btn">2 · Reboot</button>
        <button type="button" class="btn danger" id="mon-shutdown-btn">3 · Shutdown</button>
      </div>
    </div>

    <div id="mon-alerts"></div>
    <div id="mon-services" class="strip-card"></div>
    <div id="mon-hw-grid" class="hw-grid"></div>
    <div id="mon-totals" class="kpi-grid"></div>

    <div class="two-col">
      <div class="card">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:8px">
          <h2 style="margin:0">AI Model Pipelines &amp; VRAM Residency</h2>
          <span id="mon-models-badge" class="badge info"></span>
        </div>
        <div style="overflow-x:auto">
          <table>
            <thead><tr><th>Pipeline</th><th>Engine</th><th>State</th><th>Runs</th><th>Err</th><th>Last</th></tr></thead>
            <tbody id="mon-models-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:8px">
          <h2 style="margin:0">Paired UniFi Protect Cameras</h2>
          <span id="mon-cams-badge" class="badge info"></span>
        </div>
        <div style="overflow-x:auto">
          <table>
            <thead><tr><th>#</th><th>Camera</th><th>Stream</th><th>Analyzed</th><th>Events</th><th>Capabilities</th><th>Lag</th><th>Drop</th></tr></thead>
            <tbody id="mon-cams-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>

    <script id="monitor-init" type="application/json">{safe_json}</script>
    <script>
    (function() {{
      const esc = KSConsole.esc;
      let liveOn = true;
      let timer = null;
      let currentJob = null;

      function gaugeBar(pct, cls) {{
        const p = Math.max(0, Math.min(100, Number(pct) || 0));
        const level = cls || (p >= 92 ? "danger" : (p >= 78 ? "warn" : "ok"));
        return '<div class="gauge-track"><div class="gauge-fill ' + level + '" style="width:' + p.toFixed(1) + '%"></div></div>';
      }}

      function pill(label, ok, okTxt, waitTxt, warnMode) {{
        const cls = ok ? "ok" : (warnMode ? "warn" : "danger");
        return '<span class="badge ' + cls + '">' + esc(label) + ': ' + esc(ok ? (okTxt || "UP") : (waitTxt || "DOWN")) + '</span>';
      }}

      function renderSnapshot(d) {{
        document.getElementById("mon-host").textContent = d.hostname || "keystone-ai";
        document.getElementById("mon-ip").textContent = d.advertise_ip || "";
        const drv = document.getElementById("mon-driver");
        drv.textContent = d.driver_badge || "no-kmd";
        drv.className = "badge " + ((d.driver_badge || "").indexOf("no-kmd") >= 0 ? "danger" : "ok");
        const sys = d.system || {{}};
        document.getElementById("mon-sub").textContent =
          "Uptime " + (sys.uptime_human || "00h 00m") +
          " · Load " + ((sys.load_avg || [0,0,0]).join(" / ")) +
          " · Updated " + (d.timestamp || "");

        // Alerts
        let alertsHtml = "";
        if (!d.setup_completed) {{
          alertsHtml += '<div class="alert warn" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">' +
            '<span><strong>First-Boot Setup Not Completed:</strong> Configure your UniFi Protect Console IP, Network &amp; GPU Preset to begin pairing cameras.</span>' +
            '<a class="btn sm" href="/wizard">Open 4-Step Setup Wizard →</a></div>';
        }}
        if (d.interrupted_network) {{
          alertsHtml += '<div class="alert warn" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">' +
            '<span><strong>Network Notice:</strong> ' + esc(d.interrupted_network) + '</span>' +
            '<a class="btn sec sm" href="/config?tab=network">Review Network Tab</a></div>';
        }}
        if (d.attention) {{
          const aCls = d.attention.level === "danger" ? "err" : (d.attention.level === "warn" ? "warn" : "ok");
          alertsHtml += '<div class="alert ' + aCls + '">' + esc(d.attention.message) + '</div>';
        }}
        currentJob = d.active_job || null;
        if (currentJob && currentJob.status === "running") {{
          alertsHtml += '<div class="alert info" style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">' +
            '<span><strong>Background Task Running:</strong> ' + esc(currentJob.title) + '</span>' +
            '<button type="button" class="btn sm" id="mon-watch-job-btn">View Live Logs</button></div>';
        }}
        document.getElementById("mon-alerts").innerHTML = alertsHtml;
        const wBtn = document.getElementById("mon-watch-job-btn");
        if (wBtn && currentJob) wBtn.onclick = () => KSConsole.watchJob(currentJob, {{ onDone: fetchNow }});

        // Services & Protect Link Strip
        const sv = d.services || {{}};
        const pr = d.protect || {{}};
        document.getElementById("mon-services").innerHTML =
          '<div class="strip-group">' +
            '<strong>Services:</strong> ' +
            pill("Keystone", sv.keystone, "UP", "DOWN") +
            pill("Postgres", sv.postgres, "UP", "DOWN") +
            pill("Whisper", sv.whisper, "UP", "DOWN", true) +
            pill("Ollama", sv.ollama, "UP", "OFF", true) +
          '</div>' +
          '<div class="strip-group">' +
            '<strong>UniFi Protect (' + esc(pr.console_name || "Protect") + ' v' + esc(pr.protect_version || "?") + ' @ ' + esc(pr.controller_ip || "") + '):</strong> ' +
            pill("AI-Key", pr.aikey_ok, "OK", "WAIT", true) +
            pill("Search-DB", pr.search_db_ok, "OK", "WAIT", true) +
            '<span class="badge ' + (pr.aiport_ok ? "ok" : "warn") + '">AI-Port: ' + esc(pr.aiport_badge || "WAIT") + '</span>' +
          '</div>';

        // System + Per-GPU Hardware Grid
        const st = sys.storage || {{}};
        let nvmeHtml = "";
        if (st.model || st.passed !== null) {{
          const smBadge = st.passed === false
            ? '<span class="badge danger">SMART FAILED</span>'
            : (st.passed === true ? '<span class="badge ok">SMART PASSED</span>' : '<span class="badge muted">NVMe</span>');
          const details = [];
          if (st.temp_c != null) details.push(st.temp_c + "°C");
          if (st.percentage_used != null) details.push("Wear " + st.percentage_used + "%");
          if (st.available_spare != null) details.push("Spare " + st.available_spare + "%");
          if (st.media_errors != null) details.push("Err " + st.media_errors);
          if (st.power_on_hours != null) details.push(st.power_on_hours + "h");
          nvmeHtml = '<div style="margin-top:10px;padding-top:9px;border-top:1px solid #e2e8f0;font-size:12.5px">' +
            '<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap">' +
              '<strong>NVMe: ' + esc(st.model || st.device || "/dev/nvme0n1") + '</strong>' + smBadge +
            '</div>' +
            '<div class="muted" style="margin-top:3px">' + esc(details.join(" · ")) +
            ' · Free ' + esc(st.disk_free_gib) + ' / ' + esc(st.disk_total_gib) + ' GiB</div>' +
          '</div>';
        }} else {{
          nvmeHtml = '<div class="muted" style="margin-top:8px;padding-top:8px;border-top:1px solid #e2e8f0">' +
            'Storage Free: <strong>' + esc(st.disk_free_gib) + ' GiB</strong> / ' + esc(st.disk_total_gib) + ' GiB</div>';
        }}

        let hwHtml = '<div class="card" style="margin:0">' +
          '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px">' +
            '<h3 style="margin:0">Host CPU, Memory &amp; Storage</h3>' +
            (sys.cpu_temp_c ? '<span class="badge ' + (sys.cpu_temp_c >= 85 ? 'danger' : 'info') + '">CPU ' + esc(sys.cpu_temp_c) + '°C</span>' : '') +
          '</div>' +
          '<div class="muted" style="margin-bottom:8px">' + esc(sys.cpu_name || "CPU") + ' (' + esc(sys.cpu_threads || 1) + ' threads)</div>' +
          '<div class="gauge-row">' +
            '<div class="gauge-label"><span>CPU Load</span><span>' + Number(sys.cpu_pct || 0).toFixed(1) + '% (peak thread ' + Number(sys.max_core_pct || 0).toFixed(0) + '%)</span></div>' +
            gaugeBar(sys.cpu_pct) +
          '</div>' +
          '<div class="gauge-row">' +
            '<div class="gauge-label"><span>System RAM</span><span>' + esc(sys.mem_used_gib) + ' / ' + esc(sys.mem_total_gib) + ' GiB (' + esc(sys.mem_free_gib) + ' GiB free)</span></div>' +
            gaugeBar(sys.mem_pct) +
          '</div>' +
          nvmeHtml +
        '</div>';

        const gpus = d.gpus || [];
        if (!gpus.length) {{
          hwHtml += '<div class="card" style="margin:0"><h3>NVIDIA GPUs</h3><div class="alert warn" style="margin:0">No NVIDIA GPUs reported by <code>nvidia-smi</code>. Check <code>nvdriver</code> logs in Config → Tab 8.</div></div>';
        }}
        for (const g of gpus) {{
          const slotWarn = g.slot_warning
            ? '<div class="alert warn" style="padding:7px 10px;margin:0 0 9px;font-size:12px">⚠ <strong>WARN: PCIe x' + esc(g.width_cur) +
              ' SLOT!</strong> Card supports x' + esc(g.width_max) + ' — move GPU to PCI_E1 (x16) or PCI_E3 (x4) for full bandwidth.</div>'
            : '';
          const vramCls = g.vram_pct >= 96 ? "danger" : (g.vram_pct >= 86 ? "warn" : "ok");
          hwHtml += '<div class="card" style="margin:0">' +
            '<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:4px">' +
              '<h3 style="margin:0">GPU' + esc(g.index) + ' · ' + esc(g.name) + '</h3>' +
              '<span class="badge info">' + esc(g.role) + '</span>' +
            '</div>' +
            '<div class="muted" style="margin-bottom:9px;font-variant-numeric:tabular-nums">' +
              'PCIe Gen' + esc(g.gen_cur) + ' x' + esc(g.width_cur) + ' (max Gen' + esc(g.gen_max) + ' x' + esc(g.width_max) + ') · ' +
              esc(g.pstate) + ' · ' + (g.temp_c != null ? g.temp_c + '°C' : '?°C') +
              (g.fan_pct != null ? ' · Fan ' + g.fan_pct + '%' : '') +
              (g.pwr_w != null ? ' · ' + Number(g.pwr_w).toFixed(0) + 'W' + (g.pwr_cap_w ? '/' + Number(g.pwr_cap_w).toFixed(0) + 'W' : '') : '') +
            '</div>' +
            slotWarn +
            '<div class="gauge-row">' +
              '<div class="gauge-label"><span>Compute SM / Video Engines</span><span>SM ' + Number(g.sm_pct).toFixed(0) + '% · MemBus ' + Number(g.mem_util_pct).toFixed(0) + '% · Enc ' + Number(g.enc_pct).toFixed(0) + '% / Dec ' + Number(g.dec_pct).toFixed(0) + '%</span></div>' +
              gaugeBar(g.sm_pct) +
            '</div>' +
            '<div class="gauge-row">' +
              '<div class="gauge-label"><span>VRAM Residency</span><span>' + Number(g.vram_used_mib).toFixed(0) + ' / ' + Number(g.vram_total_mib).toFixed(0) + ' MiB (' + Number(g.vram_free_mib).toFixed(0) + ' MiB free)</span></div>' +
              gaugeBar(g.vram_pct, vramCls) +
            '</div>' +
            '<div class="muted" style="margin-top:6px">Processes: <code>' + esc(g.process_summary || "ready") + '</code></div>' +
          '</div>';
        }}
        document.getElementById("mon-hw-grid").innerHTML = hwHtml;

        // Detection & Activity KPI Grid
        const t = d.totals || {{}};
        const tiles = [
          ["GPU CUDA Inferences", Number(t.gpu_runs || 0).toLocaleString(), (t.cpu_runs || 0) + " CPU fallbacks"],
          ["Camera Video Decode", t.video_decode || "CPU SW", (t.paired_cameras || 0) + " paired · " + Number(t.frames_analyzed || 0).toLocaleString() + " frames"],
          ["Smart Detections", Number(t.smart_events || 0).toLocaleString() + " events", Number(t.object_runs || 0).toLocaleString() + " object detector runs"],
          ["Package Detection", Number(t.package_hits || 0).toLocaleString() + " packages", Number(t.package_scans || 0).toLocaleString() + " scans"],
          ["License Plates (LPR)", Number(t.lpr_plates || 0).toLocaleString() + " plates", Number(t.lpr_frames || 0).toLocaleString() + " frames · " + (t.lpr_last_ms || 0) + " ms"],
          ["Faces & SR Enhance", Number(t.face_matches || 0).toLocaleString() + " matched", Number(t.face_events || 0).toLocaleString() + " scanned · " + Number(t.gfpgan_enhanced || 0).toLocaleString() + " enhanced"],
          ["Whisper STT & Audio", Number(t.stt_completed || 0).toLocaleString() + " transcripts", Number(t.vad_frames || 0).toLocaleString() + " VAD · " + Number(t.yamnet_windows || 0).toLocaleString() + " YAMNet"],
          ["CLIP & Find Anything", Number(t.clip_runs || 0).toLocaleString() + " embeddings", (t.search_text_queries || 0) + " text / " + (t.search_image_queries || 0) + " img · Retro " + (t.retro_completed || 0)]
        ];
        document.getElementById("mon-totals").innerHTML = tiles.map(x =>
          '<div class="kpi-tile"><div class="kpi-label">' + esc(x[0]) + '</div><div class="kpi-val">' + esc(x[1]) + '</div><div class="kpi-sub">' + esc(x[2]) + '</div></div>'
        ).join("");

        // Models Table
        const models = d.models || [];
        const vramReadyCnt = models.filter(m => m.state === "VRAM READY").length;
        document.getElementById("mon-models-badge").textContent = vramReadyCnt + " / " + models.length + " VRAM READY";
        document.getElementById("mon-models-tbody").innerHTML = models.length
          ? models.map(m =>
              '<tr>' +
                '<td><strong>' + esc(m.name) + '</strong></td>' +
                '<td><span class="badge ' + esc(m.engine_level || "info") + '">' + esc(m.engine) + '</span></td>' +
                '<td><span class="badge ' + esc(m.state_level || "muted") + '">' + esc(m.state) + '</span></td>' +
                '<td style="font-variant-numeric:tabular-nums">' + Number(m.runs || 0).toLocaleString() + '</td>' +
                '<td style="font-variant-numeric:tabular-nums">' + (m.errors > 0 ? '<span class="badge danger">' + m.errors + '</span>' : '0') + '</td>' +
                '<td class="muted">' + esc(m.last) + '</td>' +
              '</tr>'
            ).join("")
          : '<tr><td colspan="6" class="muted">Waiting for Keystone runtime telemetry (:8088)...</td></tr>';

        // Cameras Table
        const cams = d.cameras || [];
        const onlineCnt = cams.filter(c => c.online).length;
        document.getElementById("mon-cams-badge").textContent = onlineCnt + " / " + cams.length + " Streaming";
        document.getElementById("mon-cams-tbody").innerHTML = cams.length
          ? cams.map(c => {{
              const caps = (c.features || []).map(f => '<span class="tag on">' + esc(f) + '</span>').join("") || "—";
              let lagBadge = '<span class="badge warn">OFFLN</span>';
              if (c.online) {{
                const lcls = c.lag_ms > 500 ? "warn" : "ok";
                lagBadge = '<span class="badge ' + lcls + '">' + Number(c.lag_ms) + ' ms</span>';
              }}
              return '<tr>' +
                '<td>' + esc(c.index) + '</td>' +
                '<td><strong>' + esc(c.name) + '</strong>' + (c.device_id ? '<div class="muted"><code>' + esc(c.device_id) + '</code></div>' : '') + '</td>' +
                '<td><code>' + esc(c.stream) + '</code></td>' +
                '<td style="font-variant-numeric:tabular-nums">' + Number(c.analyzed).toLocaleString() + '</td>' +
                '<td style="font-variant-numeric:tabular-nums">' + Number(c.events).toLocaleString() + '</td>' +
                '<td>' + caps + '</td>' +
                '<td>' + lagBadge + '</td>' +
                '<td style="font-variant-numeric:tabular-nums">' + Number(c.dropped).toLocaleString() + '</td>' +
              '</tr>';
            }}).join("")
          : '<tr><td colspan="8" class="muted">No paired cameras yet. Adopt the Virtual AI Port in UniFi Protect and pair up to 10 cameras per port.</td></tr>';
      }}

      async function fetchNow() {{
        try {{
          const r = await KSConsole.apiJson("/api/monitor/status");
          if (r.ok) renderSnapshot(r.data);
        }} catch (_e) {{}}
      }}

      function scheduleNext() {{
        if (timer) clearTimeout(timer);
        if (!liveOn) return;
        timer = setTimeout(async () => {{
          if (!document.hidden) await fetchNow();
          scheduleNext();
        }}, 2000);
      }}

      const initEl = document.getElementById("monitor-init");
      if (initEl) renderSnapshot(JSON.parse(initEl.textContent));

      const pauseBtn = document.getElementById("mon-pause-btn");
      pauseBtn.onclick = () => {{
        liveOn = !liveOn;
        pauseBtn.textContent = "Live 2s: " + (liveOn ? "ON" : "PAUSED");
        if (liveOn) {{ fetchNow(); scheduleNext(); }} else if (timer) {{ clearTimeout(timer); }}
      }};
      document.getElementById("mon-refresh-btn").onclick = fetchNow;
      document.getElementById("mon-reload-btn").onclick = () => KSConsole.triggerReload(fetchNow);
      document.getElementById("mon-reboot-btn").onclick = () => KSConsole.triggerReboot();
      document.getElementById("mon-shutdown-btn").onclick = () => KSConsole.triggerShutdown();
      scheduleNext();
    }})();
    </script>
    """


def render_wizard_body(cfg_payload: dict[str, Any]) -> str:
    safe_json = json.dumps(cfg_payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""
    <div class="card">
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px">
        <div>
          <h2 style="margin:0">4-Step Guided Appliance Setup Wizard</h2>
          <div class="muted">Configure network, UniFi Protect pairing (or 11 KB identity restore), GPU workload preset, and optional PIN directly from your browser.</div>
        </div>
        <div class="row">
          <a class="btn sec" href="/monitor">NOC Monitor</a>
          <a class="btn sec" href="/config">Advanced 8-Tab Config</a>
        </div>
      </div>

      <div class="wiz-steps" id="wiz-step-bar">
        <button type="button" class="wiz-step-btn active" data-wstep="0"><strong>Step 1 of 4</strong><div class="muted">Network &amp; Hostname</div></button>
        <button type="button" class="wiz-step-btn" data-wstep="1"><strong>Step 2 of 4</strong><div class="muted">UniFi Protect &amp; Identity</div></button>
        <button type="button" class="wiz-step-btn" data-wstep="2"><strong>Step 3 of 4</strong><div class="muted">GPU &amp; AI Preset</div></button>
        <button type="button" class="wiz-step-btn" data-wstep="3"><strong>Step 4 of 4</strong><div class="muted">Security &amp; Launch</div></button>
      </div>

      <div id="wiz-err" class="alert err" style="display:none"></div>

      <form id="wiz-form" onsubmit="return false;">
        <!-- STEP 1 -->
        <section class="wiz-pane" data-wpane="0">
          <h3>Step 1 · Appliance Hostname &amp; LAN Addressing</h3>
          <div id="wiz-net-banner" style="margin-bottom:12px"></div>
          <div class="form-grid">
            <div class="field">
              <label>Appliance OS Hostname</label>
              <input type="text" name="system_hostname" required/>
            </div>
            <div class="field">
              <label>Primary Network Interface</label>
              <select name="network_iface" id="wiz-iface"></select>
            </div>
            <div class="field">
              <label>IPv4 Addressing Mode</label>
              <select name="network_mode" id="wiz-net-mode">
                <option value="dhcp">DHCP (Automatic)</option>
                <option value="static">Static IPv4</option>
              </select>
            </div>
            <div class="field">
              <label>Advertise LAN IP to UniFi Protect (blank = auto)</label>
              <input type="text" name="advertise_ip" placeholder="Leave blank for automatic primary NIC IP"/>
            </div>
            <div class="field">
              <label>Static IPv4 / Prefix CIDR</label>
              <input type="text" name="static_ip_cidr" class="wiz-static-fld" placeholder="e.g. 192.168.1.50/24"/>
            </div>
            <div class="field">
              <label>Static Default Gateway IPv4</label>
              <input type="text" name="static_gateway" class="wiz-static-fld" placeholder="e.g. 192.168.1.1"/>
            </div>
            <div class="field">
              <label>Static DNS Servers (CSV)</label>
              <input type="text" name="static_dns" class="wiz-static-fld" placeholder="e.g. 192.168.1.1"/>
            </div>
          </div>
        </section>

        <!-- STEP 2 -->
        <section class="wiz-pane" data-wpane="1" style="display:none">
          <h3>Step 2 · UniFi Protect Console &amp; Optional 11 KB Identity Import</h3>
          <div class="form-grid">
            <div class="field">
              <label>UniFi Protect Console IPv4 (UDM / UNVR / CloudKey+)</label>
              <div class="row" style="gap:8px">
                <input type="text" name="controller_ip" id="wiz-ctrl-ip" style="flex:1" placeholder="e.g. 192.168.1.1" required/>
                <button type="button" class="btn sec" id="wiz-probe-btn">Test Reachability (:443 &amp; :7442)</button>
              </div>
              <div id="wiz-probe-res" class="help-hint"></div>
            </div>
            <div class="field">
              <label>Protect Integration API Key (Optional)</label>
              <input type="password" name="controller_api_key" id="wiz-ctrl-key" placeholder="Optional: pulls friendly camera names"/>
              <div class="help-hint" id="wiz-ctrl-key-hint"></div>
            </div>
          </div>
          <div class="form-grid">
            <label class="chk-card">
              <input type="checkbox" name="device_enabled"/>
              <div><strong>Enable Virtual AI Key (:8080 + Search DB :5432)</strong><div class="help-hint">Find Anything semantic search, 100-language Whisper STT, Vision-LLM captions</div></div>
            </label>
            <label class="chk-card">
              <input type="checkbox" name="aiport_enabled"/>
              <div><strong>Enable Virtual AI Port (:443 Real-Time Camera Streams)</strong><div class="help-hint">Pairs up to 10 ONVIF / G3 / G4 / G5 cameras with D-FINE-X, Face, Package &amp; LPR</div></div>
            </label>
          </div>

          <div class="card" style="background:#f8fafc;margin-top:12px">
            <h3 style="margin-top:0">Migrating From an Earlier Box? Import 11 KB Protect Identity Backup</h3>
            <p class="muted" style="margin-top:0">Restoring an existing <code>.tar.zst</code> identity backup preserves your mutual-TLS adoption and all paired cameras without re-adopting in UniFi Protect.</p>
            <div class="row">
              <input type="file" id="wiz-upload-file" accept=".zst,.tar.zst,application/zstd,application/octet-stream"/>
              <button type="button" class="btn sec" id="wiz-upload-btn">Upload &amp; Inspect Backup (.tar.zst)</button>
              <button type="button" class="btn sec" id="wiz-usb-btn">Import Latest Backup from Server USB</button>
            </div>
          </div>
        </section>

        <!-- STEP 3 -->
        <section class="wiz-pane" data-wpane="2" style="display:none">
          <h3>Step 3 · Hardware &amp; AI Workload Preset</h3>
          <div id="wiz-gpu-summary" class="alert info"></div>
          <div class="preset-grid" id="wiz-presets">
            <div class="preset-card active" data-preset="auto">
              <strong>Auto Smart GPU Preset (Recommended)</strong>
              <div class="muted" style="margin-top:4px">Automatically tailors Vision-LLM &amp; Whisper precision to your detected NVIDIA GPU VRAM.</div>
            </div>
            <div class="preset-card" data-preset="max_vlm">
              <strong>Full Flagship VLM + Whisper Large-v3</strong>
              <div class="muted" style="margin-top:4px">Enables <code>Ollama qwen3.5:9b</code> captions + full <code>1.55B</code> Whisper Large-v3 FP16 (best for 12 GB+ or Dual-GPU).</div>
            </div>
            <div class="preset-card" data-preset="lean_8gb">
              <strong>Single 8 GB GPU Lean Profile</strong>
              <div class="muted" style="margin-top:4px">Flagship <code>D-FINE-X</code> + <code>SCRFD-10G</code> + <code>Whisper Large-v3-Turbo</code> (`int8_float16`), Vision-LLM disabled (~38W).</div>
            </div>
          </div>
          <div class="form-grid">
            <div class="field">
              <label>Smart Object Detector</label>
              <select name="detector_variant" id="wiz-det"></select>
            </div>
            <div class="field">
              <label>Whisper Speech-to-Text Engine</label>
              <select name="stt_profile" id="wiz-stt"></select>
            </div>
            <div class="field">
              <label>Whisper GPU Precision</label>
              <select name="whisper_compute_type">
                <option value="auto">auto</option>
                <option value="float16">float16</option>
                <option value="int8_float16">int8_float16</option>
              </select>
            </div>
            <div class="field">
              <label>Vision-LLM Event Captions</label>
              <select name="vision_provider" id="wiz-vis"></select>
            </div>
            <div class="field">
              <label>Vision-LLM Model</label>
              <input type="text" name="vision_model" placeholder="qwen3.5:9b"/>
            </div>
            <label class="chk-card">
              <input type="checkbox" name="retroactive_processing"/>
              <div><strong>Retroactive Historical Event Backfill</strong><div class="help-hint">Indexes existing UniFi Protect NVR thumbnails for Find Anything</div></div>
            </label>
          </div>
        </section>

        <!-- STEP 4 -->
        <section class="wiz-pane" data-wpane="3" style="display:none">
          <h3>Step 4 · Physical Security PIN, Power Button &amp; Launch</h3>
          <div class="form-grid">
            <div class="field">
              <label>Physical tty1 Console Admin PIN (4–8 digits, optional)</label>
              <input type="password" id="wiz-tty1-pin" pattern="[0-9]*" maxlength="8" placeholder="Leave blank to keep current / unlocked"/>
              <div class="help-hint" id="wiz-pin-hint">Protects Configure / Reboot / Shutdown on an attached physical monitor.</div>
            </div>
            <div class="field">
              <label>Physical Power-Button Hold Seconds (0.5 – 5.0s)</label>
              <input type="number" name="powerbtn_hold_seconds" step="0.1" min="0.5" max="5.0"/>
              <div class="help-hint">Plays 3 chimes + offline Kokoro-82M neural voice before clean poweroff.</div>
            </div>
          </div>
          <div class="card" style="background:#f8fafc" id="wiz-review-box"></div>
        </section>

        <div class="row" style="justify-content:space-between;margin-top:16px;padding-top:14px;border-top:1px solid #e2e8f0">
          <button type="button" class="btn sec" id="wiz-prev-btn" style="visibility:hidden">← Previous Step</button>
          <div class="row">
            <button type="button" class="btn" id="wiz-next-btn">Next Step →</button>
            <button type="button" class="btn green" id="wiz-finish-btn" style="display:none">Save, Apply Firewall &amp; Start Keystone Appliance</button>
          </div>
        </div>
      </form>
    </div>

    <script id="wizard-init" type="application/json">{safe_json}</script>
    <script>
    (function() {{
      const esc = KSConsole.esc;
      const INIT = JSON.parse(document.getElementById("wizard-init").textContent);
      const form = document.getElementById("wiz-form");
      const errEl = document.getElementById("wiz-err");
      let step = 0;

      function fillSelect(sel, items, val) {{
        sel.innerHTML = items.map(it => {{
          const v = typeof it === "object" ? it.value : it;
          const lbl = typeof it === "object" ? it.label : it;
          return '<option value="' + esc(v) + '">' + esc(lbl) + '</option>';
        }}).join("");
        if (val !== undefined && val !== null) sel.value = String(val);
      }}

      fillSelect(document.getElementById("wiz-iface"), INIT.choices.nics, INIT.settings.network_iface);
      fillSelect(document.getElementById("wiz-det"), INIT.choices.detector_variants, INIT.settings.detector_variant);
      fillSelect(document.getElementById("wiz-stt"), INIT.choices.stt_profiles, INIT.settings.stt_profile);
      fillSelect(document.getElementById("wiz-vis"), INIT.choices.vision_providers, INIT.settings.vision_provider);

      for (const [k, v] of Object.entries(INIT.settings)) {{
        const el = form.elements[k];
        if (!el) continue;
        if (el.type === "checkbox") el.checked = Boolean(v);
        else el.value = v == null ? "" : String(v);
      }}
      if (INIT.secrets_configured.controller_api_key) {{
        document.getElementById("wiz-ctrl-key").placeholder = "Configured (leave blank to keep existing key)";
        document.getElementById("wiz-ctrl-key-hint").textContent = "A Protect API Key is already saved on disk.";
      }}
      if (INIT.settings.pin_enabled) {{
        document.getElementById("wiz-pin-hint").textContent = "A tty1 PIN is currently enabled (leave blank to keep it).";
      }}

      const np = INIT.network_probe || {{}};
      const netBanner = document.getElementById("wiz-net-banner");
      if (!np.drivable) {{
        netBanner.innerHTML = '<div class="alert warn" style="margin:0">Network addressing is read-only on this OS (' +
          esc(np.reason || np.manager) + '). Current IPv4: <code>' + esc((np.addresses || []).join(", ") || "none") + '</code></div>';
        form.elements["network_mode"].disabled = true;
        document.querySelectorAll(".wiz-static-fld").forEach(el => {{ el.disabled = true; }});
      }} else {{
        netBanner.innerHTML = '<div class="muted">Managed via <code>' + esc(np.manager) + '</code> — current IPv4: <code>' +
          esc((np.addresses || []).join(", ") || "DHCP") + '</code></div>';
      }}

      function syncStaticEnable() {{
        if (!np.drivable) return;
        const isStatic = form.elements["network_mode"].value === "static";
        document.querySelectorAll(".wiz-static-fld").forEach(el => {{ el.disabled = !isStatic; }});
      }}
      form.elements["network_mode"].addEventListener("change", syncStaticEnable);
      syncStaticEnable();

      const gpus = (INIT.hardware && INIT.hardware.gpus) || [];
      const gpuBox = document.getElementById("wiz-gpu-summary");
      if (gpus.length) {{
        gpuBox.innerHTML = "<strong>Detected NVIDIA Hardware (" + esc(INIT.hardware.driver_badge) + "):</strong> " +
          gpus.map(g => "GPU" + esc(g.index) + " " + esc(g.name) + " (" + Number(g.vram_total_mib).toFixed(0) + " MiB, PCIe Gen" + esc(g.gen_cur) + "x" + esc(g.width_cur) + ")").join(" · ");
      }} else {{
        gpuBox.innerHTML = "<strong>Driver:</strong> " + esc(INIT.hardware.driver_badge) + " (no GPUs currently reported by nvidia-smi)";
      }}

      function applyPreset(preset) {{
        document.querySelectorAll("#wiz-presets .preset-card").forEach(c => c.classList.toggle("active", c.dataset.preset === preset));
        const maxVram = gpus.reduce((m, g) => Math.max(m, Number(g.vram_total_mib || 0)), 0);
        const dual = gpus.length >= 2;
        form.elements["detector_variant"].value = "dfine_x";
        if (preset === "max_vlm" || (preset === "auto" && ((dual && maxVram >= 11000) || maxVram >= 15000))) {{
          form.elements["vision_provider"].value = "ollama";
          form.elements["vision_model"].value = "qwen3.5:9b";
          form.elements["stt_profile"].value = "openai_large_v3";
          form.elements["whisper_compute_type"].value = preset === "max_vlm" ? "float16" : "auto";
        }} else if (preset === "lean_8gb") {{
          form.elements["vision_provider"].value = "disabled";
          form.elements["stt_profile"].value = "openai_turbo";
          form.elements["whisper_compute_type"].value = "int8_float16";
        }} else {{
          form.elements["vision_provider"].value = "disabled";
          form.elements["stt_profile"].value = "openai_large_v3";
          form.elements["whisper_compute_type"].value = "auto";
        }}
      }}
      document.querySelectorAll("#wiz-presets .preset-card").forEach(c => {{
        c.onclick = () => applyPreset(c.dataset.preset);
      }});

      function collectPayload(allowInUse) {{
        const out = {{}};
        for (const el of form.elements) {{
          if (!el.name) continue;
          out[el.name] = el.type === "checkbox" ? el.checked : el.value;
        }}
        out.wizard_tty1_pin = (document.getElementById("wiz-tty1-pin").value || "").trim();
        if (allowInUse) out.allow_address_in_use = true;
        return out;
      }}

      function renderReview() {{
        const p = collectPayload(false);
        document.getElementById("wiz-review-box").innerHTML =
          '<h3 style="margin-top:0">Ready to Launch — Summary</h3>' +
          '<div class="form-grid" style="margin-bottom:0;font-size:13px">' +
            '<div><strong>Hostname / NIC:</strong> <code>' + esc(p.system_hostname) + '</code> on <code>' + esc(p.network_iface) + '</code> (' + esc(p.network_mode) + ')</div>' +
            '<div><strong>UniFi Protect Console:</strong> <code>' + esc(p.controller_ip) + '</code> (AI Key: ' + (p.device_enabled ? "ON" : "OFF") + ', AI Port: ' + (p.aiport_enabled ? "ON" : "OFF") + ')</div>' +
            '<div><strong>Object &amp; STT Pipeline:</strong> <code>' + esc(p.detector_variant) + '</code> · <code>' + esc(p.stt_profile) + '</code></div>' +
            '<div><strong>Vision-LLM Captions:</strong> <code>' + esc(p.vision_provider) + '</code>' + (p.vision_provider !== "disabled" ? ' (<code>' + esc(p.vision_model) + '</code>)' : '') + '</div>' +
          '</div>';
      }}

      function showStep(idx) {{
        step = Math.max(0, Math.min(3, idx));
        errEl.style.display = "none";
        document.querySelectorAll(".wiz-pane").forEach(p => {{ p.style.display = Number(p.dataset.wpane) === step ? "block" : "none"; }});
        document.querySelectorAll(".wiz-step-btn").forEach(b => {{
          const bi = Number(b.dataset.wstep);
          b.classList.toggle("active", bi === step);
          b.classList.toggle("done", bi < step);
        }});
        document.getElementById("wiz-prev-btn").style.visibility = step === 0 ? "hidden" : "visible";
        document.getElementById("wiz-next-btn").style.display = step < 3 ? "inline-block" : "none";
        document.getElementById("wiz-finish-btn").style.display = step === 3 ? "inline-block" : "none";
        if (step === 3) renderReview();
      }}

      document.querySelectorAll(".wiz-step-btn").forEach(b => {{ b.onclick = () => showStep(Number(b.dataset.wstep)); }});
      document.getElementById("wiz-prev-btn").onclick = () => showStep(step - 1);
      document.getElementById("wiz-next-btn").onclick = () => showStep(step + 1);

      document.getElementById("wiz-probe-btn").onclick = async () => {{
        const resEl = document.getElementById("wiz-probe-res");
        const ip = document.getElementById("wiz-ctrl-ip").value.trim();
        resEl.textContent = "Probing " + ip + " (:443 & :7442)...";
        const r = await KSConsole.apiJson("/api/config/probe-protect", {{ method: "POST", json: {{ controller_ip: ip }} }});
        resEl.innerHTML = '<span class="badge ' + (r.data.ok ? "ok" : "warn") + '">' + esc(r.data.summary || r.data.error || "Probe finished") + '</span>';
      }};

      document.getElementById("wiz-upload-btn").onclick = async () => {{
        const fInput = document.getElementById("wiz-upload-file");
        if (!fInput.files || !fInput.files[0]) {{
          errEl.textContent = "Choose a keystone-identity-*.tar.zst backup file first.";
          errEl.style.display = "block";
          return;
        }}
        errEl.style.display = "none";
        const file = fInput.files[0];
        const resp = await fetch("/api/backup/inspect-upload?filename=" + encodeURIComponent(file.name), {{
          method: "POST",
          headers: {{ "X-CSRF-Token": KSConsole.csrf, "Content-Type": "application/octet-stream" }},
          body: file
        }});
        const d = await resp.json();
        if (!resp.ok || !d.ok) {{
          errEl.textContent = d.error || "Backup inspection failed.";
          errEl.style.display = "block";
          return;
        }}
        KSConsole.inspectAndConfirmRestore(d.staged, () => {{ window.location.reload(); }});
      }};

      document.getElementById("wiz-usb-btn").onclick = async () => {{
        errEl.style.display = "none";
        const r = await KSConsole.apiJson("/api/backup/usb-inspect", {{ method: "POST", json: {{}} }});
        if (!r.ok) {{
          errEl.textContent = r.data.error || "No USB backup found.";
          errEl.style.display = "block";
          return;
        }}
        KSConsole.inspectAndConfirmRestore(r.data.staged, () => {{ window.location.reload(); }});
      }};

      async function submitWizard(allowInUse) {{
        errEl.style.display = "none";
        const r = await KSConsole.apiJson("/api/wizard/finish", {{ method: "POST", json: collectPayload(allowInUse) }});
        if (!r.ok) {{
          errEl.textContent = r.data.error || "Validation failed";
          errEl.style.display = "block";
          return;
        }}
        KSConsole.watchJob(r.data.job, {{
          primaryHref: "/monitor",
          primaryLabel: "Open Live NOC Monitor →",
          onDone: (j) => {{
            if (j.extra && j.extra.address_in_use && !allowInUse) {{
              KSConsole.openConfirm({{
                title: "IPv4 Address Answered on LAN — Assign Anyway?",
                html: esc(j.summary) + "<p class='muted'>Only confirm if this static IP belongs to this appliance.</p>",
                btnClass: "amber",
                confirmLabel: "Assign Static IP Anyway",
                onConfirm: async () => {{ KSConsole.closeModal(); await submitWizard(true); }}
              }});
            }}
          }}
        }});
      }}

      document.getElementById("wiz-finish-btn").onclick = () => submitWizard(false);
    }})();
    </script>
    """


def render_config_body(cfg_payload: dict[str, Any], active_tab: str = "protect") -> str:
    valid_tabs = ("protect", "network", "gpu", "vision_det", "llm_stt", "models", "backup", "system")
    init_tab = active_tab if active_tab in valid_tabs else "protect"
    safe_json = json.dumps({**cfg_payload, "initial_tab": init_tab}, ensure_ascii=False).replace("</", "<\\/")
    return f"""
    <div class="noc-bar">
      <div>
        <div class="noc-title">
          <span>8-Tab Appliance Configuration Center</span>
          <span id="cfg-dirty-badge" class="badge ok">All Changes Saved</span>
        </div>
        <div class="noc-sub">Atomic parity with physical <code>tty1</code> console — edits write <code>.env</code>, <code>config.yaml</code>, UFW &amp; reload CUDA containers.</div>
      </div>
      <div class="noc-actions">
        <a class="btn-ghost" href="/monitor">← NOC Monitor</a>
        <a class="btn-ghost" href="/wizard">4-Step Wizard</a>
        <button type="button" class="btn-ghost" id="cfg-discard-btn" style="display:none">Discard Edits</button>
        <button type="button" class="btn green" id="cfg-save-btn">Save &amp; Reload AI Stack</button>
      </div>
    </div>

    <div id="cfg-err" class="alert err" style="display:none"></div>
    <div id="cfg-msg" class="alert ok" style="display:none"></div>

    <div class="cfg-tabs" id="cfg-tab-bar">
      <button type="button" class="cfg-tab" data-tab="protect">1 · Protect &amp; Ports</button>
      <button type="button" class="cfg-tab" data-tab="network">2 · Network &amp; UFW</button>
      <button type="button" class="cfg-tab" data-tab="gpu">3 · GPUs &amp; CDI</button>
      <button type="button" class="cfg-tab" data-tab="vision_det">4 · Detectors &amp; LPR</button>
      <button type="button" class="cfg-tab" data-tab="llm_stt">5 · STT, VLM &amp; Search</button>
      <button type="button" class="cfg-tab" data-tab="models">6 · AI Model Cache</button>
      <button type="button" class="cfg-tab" data-tab="backup">7 · Backup, USB &amp; Reset</button>
      <button type="button" class="cfg-tab" data-tab="system">8 · Security &amp; Live Logs</button>
    </div>

    <form id="cfg-form" onsubmit="return false;">
      <!-- TAB 1: PROTECT -->
      <section class="cfg-pane card" data-pane="protect">
        <h2>Tab 1 · UniFi Protect Pairing &amp; Virtual AI Ports</h2>
        <div class="form-grid">
          <div class="field">
            <label>UniFi Protect Console IPv4</label>
            <div class="row" style="gap:8px">
              <input type="text" name="controller_ip" id="cfg-ctrl-ip" style="flex:1" required/>
              <button type="button" class="btn sec" id="cfg-probe-btn">Test (:443 &amp; :7442)</button>
            </div>
            <div id="cfg-probe-res" class="help-hint">IPv4 of CloudKey / UNVR / UDM running UniFi Protect</div>
          </div>
          <div class="field">
            <label>Appliance Advertise LAN IP (blank = auto)</label>
            <input type="text" name="advertise_ip" placeholder="Blank = automatic primary NIC IPv4"/>
            <div class="help-hint">Address Protect connects back to for PostgreSQL Find Anything (:5432)</div>
          </div>
          <div class="field">
            <label>Extra Trusted Protect CIDRs / IPs (Optional CSV)</label>
            <input type="text" name="trusted_peers" placeholder="e.g. 192.168.1.50/32"/>
            <div class="help-hint">Optional routed/NAT VLAN source IPs allowed through UFW &amp; pg_hba</div>
          </div>
          <div class="field">
            <label>Protect Integration API Key (Optional)</label>
            <input type="password" name="controller_api_key" id="cfg-ctrl-key" placeholder="Leave blank to keep current"/>
            <label class="help-hint" style="display:flex;align-items:center;gap:5px">
              <input type="checkbox" id="clear_controller_api_key"/> Clear saved API key
              <span id="cfg-ctrl-key-badge"></span>
            </label>
          </div>
        </div>

        <div class="form-grid">
          <label class="chk-card">
            <input type="checkbox" name="device_enabled"/>
            <div><strong>Virtual AI Key (:8080 + Search DB :5432)</strong><div class="help-hint">Find Anything semantic search, Whisper STT, Vision-LLM summaries</div></div>
          </label>
          <div class="field">
            <label>Virtual AI Key Hostname</label>
            <input type="text" name="device_hostname"/>
          </div>
          <label class="chk-card">
            <input type="checkbox" name="aiport_enabled"/>
            <div><strong>Virtual AI Port #1 (:443 Real-Time Streams)</strong><div class="help-hint">Pairs up to 10 ONVIF / G3 / G4 / G5 cameras</div></div>
          </label>
          <div class="field">
            <label>Virtual AI Port #1 Hostname</label>
            <input type="text" name="aiport_hostname"/>
          </div>
          <label class="chk-card">
            <input type="checkbox" name="aiport_restream_tls"/>
            <div><strong>AI Port RTSPS TLS Restream (:7441)</strong><div class="help-hint">Off = plain RTSP :7447 (lowest CPU overhead); On = TLS :7441</div></div>
          </label>
        </div>

        <h3 style="margin-top:18px;padding-top:14px;border-top:1px solid #e2e8f0">2nd Virtual AI Port (+10 Cameras, Shared GPU VRAM)</h3>
        <div class="form-grid">
          <label class="chk-card">
            <input type="checkbox" name="aiport2_enabled"/>
            <div><strong>Enable 2nd Virtual AI Port (+10 Cameras)</strong><div class="help-hint">Shares already-loaded GPU ONNX weights in-process (0 MiB extra model VRAM) on a dedicated LAN IPv4</div></div>
          </label>
          <div class="field">
            <label>2nd AI Port Dedicated LAN IPv4</label>
            <input type="text" name="aiport2_ip" placeholder="Unused LAN IPv4 on same subnet"/>
          </div>
          <div class="field">
            <label>2nd AI Port Hostname</label>
            <input type="text" name="aiport2_hostname" placeholder="keystone-aiport-2"/>
          </div>
          <div class="field">
            <label>2nd AI Port Parent NIC (blank = auto)</label>
            <input type="text" name="aiport2_parent_iface" placeholder="Blank = primary NIC"/>
          </div>
          <div class="field">
            <label>2nd AI Port LAN CIDR (blank = auto)</label>
            <input type="text" name="aiport2_subnet" placeholder="Blank = auto-detect from NIC"/>
          </div>
          <div class="field">
            <label>2nd AI Port Gateway IPv4 (blank = auto)</label>
            <input type="text" name="aiport2_gateway" placeholder="e.g. 192.168.1.1"/>
          </div>
        </div>
      </section>

      <!-- TAB 2: NETWORK -->
      <section class="cfg-pane card" data-pane="network">
        <h2>Tab 2 · Network Addressing &amp; UFW Firewall</h2>
        <div id="cfg-net-banner" style="margin-bottom:12px"></div>
        <div id="cfg-nics-table" style="margin-bottom:14px"></div>
        <div class="form-grid">
          <div class="field">
            <label>Appliance OS Hostname</label>
            <input type="text" name="system_hostname"/>
          </div>
          <div class="field">
            <label>Primary Network Interface</label>
            <select name="network_iface" id="cfg-net-iface"></select>
          </div>
          <div class="field">
            <label>IPv4 Addressing Mode</label>
            <select name="network_mode" id="cfg-net-mode">
              <option value="dhcp">dhcp</option>
              <option value="static">static</option>
            </select>
          </div>
          <div class="field">
            <label>Static IPv4 / Prefix CIDR</label>
            <input type="text" name="static_ip_cidr" class="cfg-static-fld" placeholder="e.g. 192.168.1.50/24"/>
          </div>
          <div class="field">
            <label>Static Default Gateway IPv4</label>
            <input type="text" name="static_gateway" class="cfg-static-fld" placeholder="e.g. 192.168.1.1"/>
          </div>
          <div class="field">
            <label>Static DNS Servers (CSV)</label>
            <input type="text" name="static_dns" class="cfg-static-fld" placeholder="e.g. 192.168.1.1"/>
          </div>
        </div>
        <div class="form-grid">
          <label class="chk-card">
            <input type="checkbox" name="ssh_enabled"/>
            <div><strong>Allow SSH Remote Login (TCP :22)</strong><div class="help-hint">UFW allow rule for 22/tcp</div></div>
          </label>
          <label class="chk-card">
            <input type="checkbox" name="web_lan_enabled"/>
            <div><strong>Expose Raw Keystone Debug Status UI on LAN (:8088)</strong><div class="help-hint">Off = bound to 127.0.0.1 only; On = exposed on 0.0.0.0:8088</div></div>
          </label>
        </div>
        <div class="row" style="margin-top:10px">
          <button type="button" class="btn" id="cfg-apply-net-btn">Apply Network &amp; Firewall Rules Now</button>
          <button type="button" class="btn amber" id="cfg-revert-net-btn" style="display:none">Revert Last Network Change</button>
        </div>
      </section>

      <!-- TAB 3: GPUS -->
      <section class="cfg-pane card" data-pane="gpu">
        <h2>Tab 3 · NVIDIA GPUs, CDI Runtime &amp; Workload Pinning</h2>
        <div id="cfg-gpus-table" style="margin-bottom:14px"></div>
        <div class="form-grid">
          <div class="field">
            <label>GPU Assignment Policy</label>
            <select name="gpu_pin_mode" id="cfg-gpu-mode">
              <option value="auto">auto (Smart Single/Dual-GPU Partitioning)</option>
              <option value="manual">manual (Pin Individual GPU UUIDs)</option>
            </select>
          </div>
          <div class="field">
            <label>Camera Video Decode Backend</label>
            <select name="ffmpeg_hwaccel">
              <option value="auto">auto (NVIDIA NVDEC -hwaccel cuda)</option>
              <option value="none">none (Software CPU FFmpeg)</option>
            </select>
          </div>
          <div class="field">
            <label>Keystone Pipelines GPU UUID</label>
            <select name="keystone_gpu_uuid" class="cfg-gpu-sel"></select>
          </div>
          <div class="field">
            <label>Whisper CUDA STT GPU UUID</label>
            <select name="whisper_gpu_uuid" class="cfg-gpu-sel"></select>
          </div>
          <div class="field">
            <label>Ollama Vision-LLM GPU UUID</label>
            <select name="ollama_gpu_uuid" class="cfg-gpu-sel"></select>
          </div>
          <div class="field">
            <label>2nd Virtual AI Port GPU UUID</label>
            <select name="aiport2_gpu_uuid" class="cfg-gpu-sel"></select>
          </div>
        </div>
        <div class="form-grid">
          <label class="chk-card">
            <input type="checkbox" name="restart_on_gpu_loss"/>
            <div><strong>Auto-Restart Container on GPU Context Loss</strong><div class="help-hint">Recovers automatically if CUDA context drops</div></div>
          </label>
        </div>
        <button type="button" class="btn sec" id="cfg-autoconfig-btn">Re-Run GPU Topology &amp; CDI Autoconfig Now</button>
      </section>

      <!-- TAB 4: DETECTORS -->
      <section class="cfg-pane card" data-pane="vision_det">
        <h2>Tab 4 · Smart Object Detectors, Faces, License Plates &amp; Audio</h2>
        <div class="form-grid">
          <div class="field">
            <label>Smart Object Detector Model</label>
            <select name="detector_variant" id="cfg-det-var"></select>
            <div class="help-hint"><code>dfine_x</code> = 59.3% COCO mAP FP16 flagship</div>
          </div>
          <div class="field">
            <label>Camera Detection Sample FPS</label>
            <input type="number" name="detect_fps" step="0.1" min="0.2" max="15"/>
          </div>
          <div class="field">
            <label>Object Confidence Threshold (0.20 – 0.95)</label>
            <input type="number" name="confidence_threshold" step="0.01" min="0.20" max="0.95"/>
          </div>
          <div class="field">
            <label>Analyzer Max Width (px)</label>
            <select name="analyze_max_width">
              <option value="640">640</option>
              <option value="960">960</option>
              <option value="1280">1280</option>
              <option value="1920">1920</option>
            </select>
          </div>
          <div class="field">
            <label>1080p Distant Motion Crops (0 – 4)</label>
            <select name="motion_crops">
              <option value="0">0</option><option value="1">1</option><option value="2">2</option><option value="3">3</option><option value="4">4</option>
            </select>
          </div>
        </div>

        <h3>Package, Face &amp; Super-Resolution Pipelines</h3>
        <div class="form-grid">
          <label class="chk-card">
            <input type="checkbox" name="package_enabled"/>
            <div><strong>Package Detection</strong><div class="help-hint">Doorstep parcel detection</div></div>
          </label>
          <div class="field">
            <label>Package Detector Weights</label>
            <select name="package_quantization" id="cfg-pkg-q"></select>
          </div>
          <label class="chk-card">
            <input type="checkbox" name="package_clip_verify"/>
            <div><strong>Zero-Shot CLIP Package Verification</strong><div class="help-hint">Suppresses non-parcel false positives</div></div>
          </label>
          <label class="chk-card">
            <input type="checkbox" name="faces_enabled"/>
            <div><strong>Face Recognition (SCRFD + ArcFace)</strong><div class="help-hint">512-d face embeddings &amp; matching</div></div>
          </label>
          <div class="field">
            <label>Face Detector Model</label>
            <select name="face_detector" id="cfg-face-det"></select>
          </div>
          <div class="field">
            <label>Face Scan Resolution (px)</label>
            <select name="face_det_size">
              <option value="640">640</option><option value="800">800</option><option value="1024">1024</option><option value="1280">1280</option>
            </select>
          </div>
          <div class="field">
            <label>Face Embedding Model</label>
            <select name="face_recognizer" id="cfg-face-rec"></select>
          </div>
          <div class="field">
            <label>Face Match Similarity Floor</label>
            <input type="number" name="face_min_similarity" step="0.01" min="0.20" max="0.95"/>
          </div>
          <label class="chk-card">
            <input type="checkbox" name="enhance_enabled"/>
            <div><strong>GFPGAN v1.4 Face + Real-ESRGAN 4× Plate SR</strong><div class="help-hint">VRAM-resident low-res crop restoration</div></div>
          </label>
        </div>

        <h3>License Plate Recognition (LPR) &amp; Smart Audio</h3>
        <div class="form-grid">
          <label class="chk-card">
            <input type="checkbox" name="lpr_enabled"/>
            <div><strong>License Plate Recognition (LPR)</strong><div class="help-hint">ALPR detection + beam-search OCR</div></div>
          </label>
          <div class="field">
            <label>License Plate Detector</label>
            <select name="lpr_detector" id="cfg-lpr-det"></select>
          </div>
          <div class="field">
            <label>License Plate OCR Model</label>
            <select name="lpr_ocr_model" id="cfg-lpr-ocr"></select>
          </div>
          <div class="field">
            <label>Plate Look-Alike Format</label>
            <select name="lpr_plate_format">
              <option value="us">us</option><option value="de">de</option><option value="us,de">us,de</option>
            </select>
          </div>
          <div class="field" style="grid-column:1 / -1">
            <label>Known Vehicles Registry (<code>PLATE=Description; PLATE2=Description</code>)</label>
            <input type="text" name="vehicles_spec" placeholder="e.g. ABC1234=Alice White Sedan; XYZ999=Delivery Van"/>
          </div>
          <label class="chk-card">
            <input type="checkbox" name="audio_vad_enabled"/>
            <div><strong>Silero v6 Speech Detection (VAD)</strong><div class="help-hint">Triggers speech events &amp; Whisper STT</div></div>
          </label>
          <label class="chk-card">
            <input type="checkbox" name="audio_alarms_enabled"/>
            <div><strong>Google YAMNet Smart Audio Alarms</strong><div class="help-hint">Bark, siren, glass break, smoke/CO, horn, baby cry</div></div>
          </label>
          <div class="field">
            <label>Audio Alarm Confidence Threshold</label>
            <input type="number" name="audio_alarms_threshold" step="0.01" min="0.10" max="0.95"/>
          </div>
        </div>
      </section>

      <!-- TAB 5: STT & LLM -->
      <section class="cfg-pane card" data-pane="llm_stt">
        <h2>Tab 5 · Whisper Speech-to-Text, Vision-LLM &amp; Semantic Search</h2>
        <div class="form-grid">
          <div class="field">
            <label>Speech-to-Text (Whisper) Engine</label>
            <select name="stt_profile" id="cfg-stt-prof"></select>
          </div>
          <div class="field">
            <label>Forced STT Language ISO (blank = 100-language auto)</label>
            <input type="text" name="stt_language" placeholder="Blank = auto (or en, zh, yue, es, fr, de, ja...)"/>
          </div>
          <div class="field">
            <label>Whisper GPU Precision</label>
            <select name="whisper_compute_type">
              <option value="auto">auto</option>
              <option value="float16">float16</option>
              <option value="int8_float16">int8_float16</option>
            </select>
          </div>
          <div class="field">
            <label>Event Descriptions / AI Summary LLM</label>
            <select name="vision_provider" id="cfg-vis-prov"></select>
          </div>
          <div class="field">
            <label>Vision-LLM Model Name</label>
            <input type="text" name="vision_model" placeholder="qwen3.5:9b or qwen3.5:4b"/>
          </div>
          <div class="field">
            <label>Vision-LLM Server Base URL</label>
            <input type="text" name="vision_base_url" placeholder="http://127.0.0.1:11434"/>
          </div>
          <div class="field">
            <label>External Vision API Key (if cloud openai-compatible)</label>
            <input type="password" name="vision_api_key" id="cfg-vis-key" placeholder="Leave blank to keep current"/>
            <label class="help-hint" style="display:flex;align-items:center;gap:5px">
              <input type="checkbox" id="clear_vision_api_key"/> Clear saved Vision API key
              <span id="cfg-vis-key-badge"></span>
            </label>
          </div>
          <div class="field">
            <label>AI Summary Output Language (blank = English)</label>
            <input type="text" name="vision_language" placeholder="English"/>
          </div>
          <div class="field">
            <label>CLIP ViT-L/14 Embedding Precision</label>
            <select name="clip_quantization">
              <option value="fp16">fp16 (Recommended — saves ~900 MiB VRAM)</option>
              <option value="fp32">fp32</option>
            </select>
          </div>
          <div class="field">
            <label>Find Anything Query Language</label>
            <select name="search_language" id="cfg-srch-lang"></select>
          </div>
          <div class="field">
            <label>Interview Report Summary Language</label>
            <select name="interview_summary_lang">
              <option value="en">en (English 15m/1h reports)</option>
              <option value="bilingual">bilingual</option>
              <option value="zh-HK">zh-HK</option>
            </select>
          </div>
        </div>
        <div class="form-grid">
          <label class="chk-card">
            <input type="checkbox" name="retroactive_processing"/>
            <div><strong>Retroactive Historical Event Backfill</strong><div class="help-hint">Indexes pre-adoption NVR thumbnails in batches of 50</div></div>
          </label>
          <label class="chk-card">
            <input type="checkbox" name="interview_portal_enabled"/>
            <div><strong>Keep Unified Web Portal &amp; Report Engine Enabled (:8090)</strong><div class="help-hint">NOC Monitor, Config Center &amp; 15m/1h Camera Timelines</div></div>
          </label>
        </div>
      </section>
    </form>

    <!-- TAB 6: MODELS -->
    <section class="cfg-pane card" data-pane="models">
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:12px">
        <div>
          <h2 style="margin:0">Tab 6 · On-Disk AI Model Cache Manager</h2>
          <div class="muted">Verify SHA-256 checksums or pre-download ONNX, Whisper Large-v3/Turbo, and Ollama Qwen3.5 models with live progress output.</div>
        </div>
        <span id="cfg-models-count" class="badge info"></span>
      </div>
      <div class="row" style="margin-bottom:14px">
        <button type="button" class="btn sec" data-mact="refresh">Refresh Cache Status</button>
        <button type="button" class="btn" data-mact="onnx">Download &amp; Verify 13 ONNX Models</button>
        <button type="button" class="btn" data-mact="whisper">Pre-Download Whisper Large-v3 (+ Turbo)</button>
        <button type="button" class="btn" data-mact="qwen9b">Pull Ollama qwen3.5:9b</button>
        <button type="button" class="btn sec" data-mact="qwen4b">Pull Ollama qwen3.5:4b</button>
      </div>
      <table>
        <thead><tr><th>Model Artifact</th><th>Runtime Family</th><th>Status</th><th>On-Disk Size</th></tr></thead>
        <tbody id="cfg-models-tbody"></tbody>
      </table>
    </section>

    <!-- TAB 7: BACKUP, USB & RESET -->
    <section class="cfg-pane" data-pane="backup">
      <div class="card">
        <h2>Tab 7 · Browser &amp; USB 11 KB Protect Identity Backup / Restore</h2>
        <p class="muted">Your entire UniFi Protect AI Key + Virtual AI Port mutual-TLS adoption state is ~11 KB (<code>.tar.zst</code>). Back it up to your computer or a server USB stick so you never have to re-adopt or re-pair cameras.</p>
        <div class="two-col">
          <div class="card" style="background:#f8fafc;margin:0">
            <h3>Direct Browser Download &amp; Upload</h3>
            <div class="row" style="margin-bottom:12px">
              <a class="btn green" href="/api/backup/download">Download 11 KB Identity Backup (.tar.zst)</a>
            </div>
            <div class="field">
              <label>Restore From Local <code>.tar.zst</code> File</label>
              <div class="row">
                <input type="file" id="cfg-upload-file" accept=".zst,.tar.zst,application/zstd,application/octet-stream"/>
                <button type="button" class="btn" id="cfg-upload-btn">Upload &amp; Inspect</button>
              </div>
            </div>
          </div>

          <div class="card" style="background:#f8fafc;margin:0">
            <h3>Physical USB Stick on Server</h3>
            <div id="cfg-usb-list" class="muted" style="margin-bottom:10px"></div>
            <div class="row">
              <button type="button" class="btn sec" id="cfg-usb-scan-btn">Rescan Server USB</button>
              <button type="button" class="btn" id="cfg-usb-backup-btn">Backup to Server USB</button>
              <button type="button" class="btn sec" id="cfg-usb-restore-btn">Inspect &amp; Restore Latest from USB</button>
            </div>
          </div>
        </div>
      </div>

      <div class="card" style="border-color:#fca5a5">
        <h2 style="color:#991b1b">Danger Zone — Adoption &amp; Full Factory Default Resets</h2>
        <div class="two-col">
          <div class="card" style="margin:0;border-color:#fcd34d;background:#fffbeb">
            <h3>Reset UniFi Protect Adoption Identity Only</h3>
            <p class="muted">Saves a timestamped rollback archive locally, then clears Protect mutual-TLS certs &amp; tokens so this box can be adopted by a different UniFi Protect Console. Keeps network, PIN, database, and AI settings.</p>
            <button type="button" class="btn amber" id="cfg-reset-adopt-btn">Reset Protect Adoption Identity</button>
          </div>
          <div class="card" style="margin:0;border-color:#fca5a5;background:#fef2f2">
            <h3 style="color:#991b1b">Reset Appliance to Factory Default (New Deployment)</h3>
            <p class="muted">Permanently wipes <strong>all</strong> Protect certs, PostgreSQL vector DB, interview transcripts &amp; reports, API keys, rollback copies, UFW rules, PINs &amp; settings for a brand-new site deployment (keeps the ~18 GB of pre-downloaded AI models).</p>
            <button type="button" class="btn danger" id="cfg-factory-reset-btn">Reset Appliance to Factory Default...</button>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 8: SECURITY, AUDIO & LIVE LOGS -->
    <section class="cfg-pane" data-pane="system">
      <div class="two-col">
        <div class="card">
          <h2>Physical tty1 Console PIN &amp; Web Portal Password</h2>
          <div style="margin-bottom:16px;padding-bottom:14px;border-bottom:1px solid #e2e8f0">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
              <strong>Physical <code>tty1</code> Monitor Admin PIN (4–8 digits)</strong>
              <span id="cfg-tty1-pin-badge" class="badge muted"></span>
            </div>
            <div class="row">
              <input type="password" id="cfg-tty1-pin-input" pattern="[0-9]*" maxlength="8" placeholder="4–8 digit numeric PIN" style="flex:1"/>
              <button type="button" class="btn" id="cfg-tty1-pin-set">Set tty1 PIN</button>
              <button type="button" class="btn sec" id="cfg-tty1-pin-clear">Disable tty1 PIN</button>
            </div>
          </div>

          <div>
            <strong>Change Web Portal Sign-In PIN / Password (4–64 chars)</strong>
            <div class="row" style="margin-top:8px">
              <input type="password" id="cfg-web-pin1" minlength="4" maxlength="64" placeholder="New Web PIN / Password" style="flex:1"/>
              <input type="password" id="cfg-web-pin2" minlength="4" maxlength="64" placeholder="Confirm" style="flex:1"/>
              <button type="button" class="btn sec" id="cfg-web-pin-btn">Update Web PIN</button>
            </div>
          </div>
        </div>

        <div class="card">
          <h2>Power Button, Neural Voice Audio &amp; Setup Wizard</h2>
          <div class="row" style="margin-bottom:14px">
            <div class="field">
              <label>Physical Power-Button Hold Duration (Seconds)</label>
              <input type="number" id="cfg-pbtn-hold" step="0.1" min="0.5" max="5.0"/>
              <div class="help-hint">Saved when you click <strong>Save &amp; Reload AI Stack</strong> at top right.</div>
            </div>
            <button type="button" class="btn sec" id="cfg-test-audio-btn">Test Shutdown Beeps &amp; Neural Voice</button>
          </div>
          <div class="row">
            <a class="btn sec" href="/wizard">Re-Run 4-Step Guided Setup Wizard</a>
            <button type="button" class="btn" id="cfg-sys-reload-btn">Reload All Models</button>
            <button type="button" class="btn amber" id="cfg-sys-reboot-btn">Reboot Appliance</button>
            <button type="button" class="btn danger" id="cfg-sys-shutdown-btn">Shutdown Appliance</button>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:10px">
          <h2 style="margin:0">Live Appliance Diagnostics, Container Logs &amp; NVMe SMART Viewer</h2>
          <div class="row">
            <select id="cfg-log-src">
              <option value="keystone">Keystone Container (keystone)</option>
              <option value="whisper">Whisper CUDA STT (keystone-whisper)</option>
              <option value="ollama">Ollama Vision-LLM (keystone-ollama)</option>
              <option value="postgres">PostgreSQL pgvector (keystone-postgres)</option>
              <option value="nvdriver">Kernel nvdriver (nvidia_rs &amp; PCIe)</option>
              <option value="service">Systemd Services (keystone &amp; portal)</option>
              <option value="nvme">NVMe SSD SMART Health (smartctl)</option>
            </select>
            <select id="cfg-log-lines">
              <option value="80">80 lines</option>
              <option value="150" selected>150 lines</option>
              <option value="250">250 lines</option>
            </select>
            <button type="button" class="btn sec" id="cfg-log-btn">Fetch Logs</button>
          </div>
        </div>
        <pre id="cfg-log-out" class="log-box">Select a diagnostic log source above and click "Fetch Logs"...</pre>
      </div>
    </section>

    <script id="config-init" type="application/json">{safe_json}</script>
    <script>
    (function() {{
      const esc = KSConsole.esc;
      let STATE = JSON.parse(document.getElementById("config-init").textContent);
      const form = document.getElementById("cfg-form");
      const errEl = document.getElementById("cfg-err");
      const msgEl = document.getElementById("cfg-msg");
      const dirtyBadge = document.getElementById("cfg-dirty-badge");
      const discardBtn = document.getElementById("cfg-discard-btn");
      let dirty = false;

      function flash(okMsg, errMsg) {{
        msgEl.style.display = okMsg ? "block" : "none";
        msgEl.textContent = okMsg || "";
        errEl.style.display = errMsg ? "block" : "none";
        errEl.textContent = errMsg || "";
      }}

      function setDirty(flag) {{
        dirty = Boolean(flag);
        dirtyBadge.className = "badge " + (dirty ? "warn" : "ok");
        dirtyBadge.textContent = dirty ? "Unsaved Edits" : "All Changes Saved";
        discardBtn.style.display = dirty ? "inline-block" : "none";
      }}

      function fillSelect(sel, items, val) {{
        if (!sel) return;
        sel.innerHTML = (items || []).map(it => {{
          const v = typeof it === "object" ? it.value : it;
          const lbl = typeof it === "object" ? it.label : it;
          return '<option value="' + esc(v) + '">' + esc(lbl) + '</option>';
        }}).join("");
        if (val !== undefined && val !== null) {{
          if (![...sel.options].some(o => o.value === String(val))) {{
            const opt = document.createElement("option");
            opt.value = String(val);
            opt.textContent = String(val);
            sel.appendChild(opt);
          }}
          sel.value = String(val);
        }}
      }}

      function hydrate(st) {{
        STATE = st;
        const ch = st.choices || {{}};
        const s = st.settings || {{}};
        fillSelect(document.getElementById("cfg-net-iface"), ch.nics, s.network_iface);
        document.querySelectorAll(".cfg-gpu-sel").forEach(sel => fillSelect(sel, ch.gpus, s[sel.name]));
        fillSelect(document.getElementById("cfg-det-var"), ch.detector_variants, s.detector_variant);
        fillSelect(document.getElementById("cfg-pkg-q"), ch.package_variants, s.package_quantization);
        fillSelect(document.getElementById("cfg-face-det"), ch.face_detectors, s.face_detector);
        fillSelect(document.getElementById("cfg-face-rec"), ch.face_recognizers, s.face_recognizer);
        fillSelect(document.getElementById("cfg-lpr-det"), ch.lpr_detectors, s.lpr_detector);
        fillSelect(document.getElementById("cfg-lpr-ocr"), ch.lpr_ocr_models, s.lpr_ocr_model);
        fillSelect(document.getElementById("cfg-stt-prof"), ch.stt_profiles, s.stt_profile);
        fillSelect(document.getElementById("cfg-vis-prov"), ch.vision_providers, s.vision_provider);
        fillSelect(document.getElementById("cfg-srch-lang"), ch.search_languages, s.search_language);

        for (const [k, v] of Object.entries(s)) {{
          const el = form.elements[k];
          if (!el) continue;
          if (el.type === "checkbox") el.checked = Boolean(v);
          else el.value = v == null ? "" : String(v);
        }}
        document.getElementById("cfg-pbtn-hold").value = s.powerbtn_hold_seconds != null ? s.powerbtn_hold_seconds : 1.0;
        document.getElementById("clear_controller_api_key").checked = false;
        document.getElementById("clear_vision_api_key").checked = false;

        const sec = st.secrets_configured || {{}};
        document.getElementById("cfg-ctrl-key-badge").innerHTML = sec.controller_api_key
          ? '<span class="badge ok">Saved</span>' : '<span class="badge muted">Not set</span>';
        document.getElementById("cfg-vis-key-badge").innerHTML = sec.vision_api_key
          ? '<span class="badge ok">Saved</span>' : '<span class="badge muted">Not set</span>';

        const pinBadge = document.getElementById("cfg-tty1-pin-badge");
        pinBadge.className = "badge " + (s.pin_enabled ? "ok" : "muted");
        pinBadge.textContent = s.pin_enabled ? "PIN Enabled" : "Unlocked (No PIN)";

        // Network banner & NIC table
        const np = st.network_probe || {{}};
        const netBanner = document.getElementById("cfg-net-banner");
        if (!np.drivable) {{
          netBanner.innerHTML = '<div class="alert warn" style="margin:0">IPv4 static/DHCP addressing is read-only on this host (' +
            esc(np.reason || np.manager) + '). Current IPv4: <code>' + esc((np.addresses || []).join(", ") || "none") + '</code>. Hostname &amp; UFW toggles remain editable.</div>';
        }} else {{
          netBanner.innerHTML = '<div class="alert info" style="margin:0">Network manager: <code>' + esc(np.manager) + '</code> — ' + esc(np.help_text || "") + '</div>';
        }}
        document.getElementById("cfg-revert-net-btn").style.display = np.can_revert ? "inline-block" : "none";

        const nics = (st.hardware && st.hardware.nics) || [];
        document.getElementById("cfg-nics-table").innerHTML = nics.length
          ? '<table><thead><tr><th>Interface</th><th>Link</th><th>MAC</th><th>Active IPv4</th></tr></thead><tbody>' +
            nics.map(n => '<tr><td><code>' + esc(n.name) + '</code></td><td>' + esc(n.state || "") + '</td><td><code>' + esc(n.mac || "") + '</code></td><td><code>' + esc(n.ipv4 || "—") + '</code></td></tr>').join("") +
            '</tbody></table>'
          : '';

        // GPUs table
        const gpus = (st.hardware && st.hardware.gpus) || [];
        document.getElementById("cfg-gpus-table").innerHTML = gpus.length
          ? '<table><thead><tr><th>GPU</th><th>Role</th><th>UUID</th><th>PCIe Link</th><th>VRAM</th></tr></thead><tbody>' +
            gpus.map(g => '<tr><td><strong>GPU' + esc(g.index) + ' ' + esc(g.name) + '</strong></td>' +
              '<td><span class="badge info">' + esc(g.role) + '</span></td>' +
              '<td><code>' + esc(g.uuid) + '</code></td>' +
              '<td>Gen' + esc(g.gen_cur) + ' x' + esc(g.width_cur) + (g.slot_warning ? ' <span class="badge warn">x1/x2 SLOT WARN</span>' : '') + '</td>' +
              '<td>' + Number(g.vram_used_mib).toFixed(0) + ' / ' + Number(g.vram_total_mib).toFixed(0) + ' MiB</td></tr>').join("") +
            '</tbody></table>'
          : '<div class="alert warn">No NVIDIA GPUs reported by nvidia-smi (' + esc((st.hardware || {{}}).driver_badge || "") + ').</div>';

        // Models table
        const mc = (st.hardware && st.hardware.models_cache) || [];
        const readyCnt = mc.filter(m => m.ready).length;
        document.getElementById("cfg-models-count").textContent = readyCnt + " / " + mc.length + " Cached on Disk";
        document.getElementById("cfg-models-tbody").innerHTML = mc.map(m =>
          '<tr><td><strong>' + esc(m.name) + '</strong></td><td><code>' + esc(m.kind) + '</code></td>' +
          '<td><span class="badge ' + (m.ready ? "ok" : "warn") + '">' + (m.ready ? "READY" : "MISSING") + '</span></td>' +
          '<td>' + (m.size_mb > 0 ? Number(m.size_mb).toFixed(1) + ' MB' : '—') + '</td></tr>'
        ).join("");

        // USB table
        const usbs = (st.hardware && st.hardware.usbs) || [];
        document.getElementById("cfg-usb-list").innerHTML = usbs.length
          ? "Detected Server USB Partition(s): " + usbs.map(u => "<code>" + esc(u.path) + "</code> (" + esc(u.label || u.fstype || "USB") + ", " + esc(u.size || "") + ")").join(", ")
          : "No removable USB partition currently plugged into the server.";

        syncFieldEnablement();
        setDirty(false);
      }}

      function syncFieldEnablement() {{
        const np = STATE.network_probe || {{}};
        const netModeEl = document.getElementById("cfg-net-mode");
        netModeEl.disabled = !np.drivable;
        const staticOn = np.drivable && netModeEl.value === "static";
        document.querySelectorAll(".cfg-static-fld").forEach(el => {{ el.disabled = !staticOn; }});
        const manualGpu = document.getElementById("cfg-gpu-mode").value === "manual";
        document.querySelectorAll(".cfg-gpu-sel").forEach(el => {{ el.disabled = !manualGpu; }});
      }}

      async function reloadConfigState() {{
        const r = await KSConsole.apiJson("/api/config/state");
        if (r.ok) hydrate(r.data);
      }}

      function switchTab(tab) {{
        document.querySelectorAll(".cfg-tab").forEach(b => b.classList.toggle("active", b.dataset.tab === tab));
        document.querySelectorAll(".cfg-pane").forEach(p => p.classList.toggle("active", p.dataset.pane === tab));
        const url = new URL(window.location.href);
        url.searchParams.set("tab", tab);
        window.history.replaceState(null, "", url.toString());
        if (tab === "system" && document.getElementById("cfg-log-out").textContent.indexOf("Select a diagnostic") === 0) {{
          fetchLogs();
        }}
      }}

      document.querySelectorAll(".cfg-tab").forEach(b => {{ b.onclick = () => switchTab(b.dataset.tab); }});
      form.addEventListener("input", () => {{ syncFieldEnablement(); setDirty(true); }});
      form.addEventListener("change", () => {{ syncFieldEnablement(); setDirty(true); }});
      document.getElementById("cfg-pbtn-hold").addEventListener("input", () => setDirty(true));
      discardBtn.onclick = () => {{ flash("", ""); hydrate(STATE); }};

      function collectForm(networkAction, allowInUse) {{
        const out = {{}};
        for (const el of form.elements) {{
          if (!el.name) continue;
          out[el.name] = el.type === "checkbox" ? el.checked : el.value;
        }}
        out.powerbtn_hold_seconds = document.getElementById("cfg-pbtn-hold").value;
        out.clear_controller_api_key = document.getElementById("clear_controller_api_key").checked;
        out.clear_vision_api_key = document.getElementById("clear_vision_api_key").checked;
        if (networkAction) out.network_action = true;
        if (allowInUse) out.allow_address_in_use = true;
        return out;
      }}

      async function saveAndReload(networkAction, allowInUse) {{
        flash("", "");
        const r = await KSConsole.apiJson("/api/config/save", {{
          method: "POST",
          json: collectForm(networkAction, allowInUse)
        }});
        if (!r.ok) {{
          flash("", r.data.error || "Failed to save configuration.");
          return;
        }}
        KSConsole.watchJob(r.data.job, {{
          onDone: async (j) => {{
            if (j.extra && j.extra.address_in_use && !allowInUse) {{
              KSConsole.openConfirm({{
                title: "IPv4 Address Answered on LAN — Assign Anyway?",
                html: esc(j.summary) + "<p class='muted'>Confirm only if that IPv4 belongs to this appliance.</p>",
                btnClass: "amber",
                confirmLabel: "Assign Static IP Anyway",
                onConfirm: async () => {{ KSConsole.closeModal(); await saveAndReload(networkAction, true); }}
              }});
              return;
            }}
            await reloadConfigState();
          }}
        }});
      }}

      document.getElementById("cfg-save-btn").onclick = () => saveAndReload(false, false);
      document.getElementById("cfg-apply-net-btn").onclick = () => saveAndReload(true, false);

      document.getElementById("cfg-revert-net-btn").onclick = () => {{
        KSConsole.openConfirm({{
          title: "Revert Last Network Change",
          html: "Restore the previous network configuration backup and verify interface connectivity?",
          btnClass: "amber",
          confirmLabel: "Revert Network Now",
          onConfirm: async (showErr) => {{
            const r = await KSConsole.apiJson("/api/config/network-revert", {{ method: "POST", json: {{}} }});
            if (!r.ok) {{ showErr(r.data.error || "Revert failed"); return; }}
            KSConsole.watchJob(r.data.job, {{ onDone: reloadConfigState }});
          }}
        }});
      }};

      document.getElementById("cfg-probe-btn").onclick = async () => {{
        const ip = document.getElementById("cfg-ctrl-ip").value.trim();
        const resEl = document.getElementById("cfg-probe-res");
        resEl.textContent = "Probing " + ip + "...";
        const r = await KSConsole.apiJson("/api/config/probe-protect", {{ method: "POST", json: {{ controller_ip: ip }} }});
        resEl.innerHTML = '<span class="badge ' + (r.data.ok ? "ok" : "warn") + '">' + esc(r.data.summary || r.data.error) + '</span>';
      }};

      document.getElementById("cfg-autoconfig-btn").onclick = async () => {{
        if (dirty) {{
          flash("", "Save or discard your unsaved edits before running GPU autoconfig.");
          return;
        }}
        const r = await KSConsole.apiJson("/api/config/gpu-autoconfig", {{ method: "POST", json: {{}} }});
        if (!r.ok) {{ flash("", r.data.error || "Autoconfig failed"); return; }}
        KSConsole.watchJob(r.data.job, {{ onDone: reloadConfigState }});
      }};

      document.querySelectorAll("[data-mact]").forEach(btn => {{
        btn.onclick = async () => {{
          const act = btn.dataset.mact;
          if (act === "refresh") {{
            await reloadConfigState();
            flash("Refreshed on-disk AI model cache status.", "");
            return;
          }}
          const r = await KSConsole.apiJson("/api/models/action", {{ method: "POST", json: {{ action: act }} }});
          if (!r.ok) {{ flash("", r.data.error || "Could not start model task"); return; }}
          KSConsole.watchJob(r.data.job, {{ onDone: reloadConfigState }});
        }};
      }});

      // Tab 7: Upload / USB / Resets
      document.getElementById("cfg-upload-btn").onclick = async () => {{
        const fi = document.getElementById("cfg-upload-file");
        if (!fi.files || !fi.files[0]) {{ flash("", "Select a .tar.zst identity backup file first."); return; }}
        flash("", "");
        const file = fi.files[0];
        const resp = await fetch("/api/backup/inspect-upload?filename=" + encodeURIComponent(file.name), {{
          method: "POST",
          headers: {{ "X-CSRF-Token": KSConsole.csrf, "Content-Type": "application/octet-stream" }},
          body: file
        }});
        const d = await resp.json();
        if (!resp.ok || !d.ok) {{ flash("", d.error || "Archive inspection refused."); return; }}
        KSConsole.inspectAndConfirmRestore(d.staged, reloadConfigState);
      }};

      document.getElementById("cfg-usb-scan-btn").onclick = async () => {{
        await reloadConfigState();
        flash("Rescanned server removable USB partitions.", "");
      }};

      document.getElementById("cfg-usb-backup-btn").onclick = async () => {{
        const r = await KSConsole.apiJson("/api/backup/usb-backup", {{ method: "POST", json: {{}} }});
        if (!r.ok) {{ flash("", r.data.error || "USB backup failed"); return; }}
        const w = (r.data.warnings || []).length ? " (" + r.data.warnings.join("; ") + ")" : "";
        flash("Saved Protect Identity backup to server USB: " + r.data.destination + w, "");
      }};

      document.getElementById("cfg-usb-restore-btn").onclick = async () => {{
        const r = await KSConsole.apiJson("/api/backup/usb-inspect", {{ method: "POST", json: {{}} }});
        if (!r.ok) {{ flash("", r.data.error || "USB restore inspection failed"); return; }}
        KSConsole.inspectAndConfirmRestore(r.data.staged, reloadConfigState);
      }};

      document.getElementById("cfg-reset-adopt-btn").onclick = () => {{
        KSConsole.openConfirm({{
          title: "Reset UniFi Protect Adoption Identity",
          html: "Saves a local rollback copy in <code>/etc/keystone-appliance/identity-rollback/</code>, clears Protect mTLS certificates &amp; tokens, and reloads Keystone ready to pair with a new NVR.",
          requireWord: "RESET",
          btnClass: "amber",
          confirmLabel: "Reset Protect Adoption Identity",
          onConfirm: async (showErr) => {{
            const r = await KSConsole.apiJson("/api/control/reset-adoption", {{ method: "POST", json: {{ confirm: "RESET_ADOPTION" }} }});
            if (!r.ok) {{ showErr(r.data.error || "Reset failed"); return; }}
            KSConsole.watchJob(r.data.job, {{ onDone: reloadConfigState }});
          }}
        }});
      }};

      document.getElementById("cfg-factory-reset-btn").onclick = () => {{
        KSConsole.openConfirm({{
          title: "Reset Appliance to Factory Default (New Deployment)",
          html: "<p style='margin-top:0;color:#991b1b'><strong>Permanent New-Deployment Wipe:</strong> Clears ALL UniFi Protect adoption keys, PostgreSQL Find Anything database, camera transcripts &amp; reports, API keys, rollback backups, UFW rules, PINs, and settings.</p>" +
                "<p class='muted'>Pre-downloaded GPU AI models (~18 GB) and the <code>nvidia_rs</code> driver are preserved.</p>",
          extraHtml: '<label class="chk-card" style="margin-top:10px"><input type="checkbox" id="ks-keep-net"/>' +
            '<div><strong>Keep current LAN IP / network configuration</strong><div class="help-hint">Leave unchecked for full DHCP factory reset; check if managing remotely over a static IP without DHCP.</div></div></label>',
          requireWord: "RESET",
          btnClass: "danger",
          confirmLabel: "Wipe & Reset to Factory Default",
          onConfirm: async (showErr) => {{
            const keepNet = Boolean(document.getElementById("ks-keep-net") && document.getElementById("ks-keep-net").checked);
            const r = await KSConsole.apiJson("/api/control/factory-reset", {{
              method: "POST",
              json: {{ confirm: "RESET", keep_network: keepNet }}
            }});
            if (!r.ok) {{ showErr(r.data.error || "Factory reset failed"); return; }}
            KSConsole.watchJob(r.data.job, {{}});
          }}
        }});
      }};

      // Tab 8: PINs, Audio, Power & Logs
      document.getElementById("cfg-tty1-pin-set").onclick = async () => {{
        const pin = (document.getElementById("cfg-tty1-pin-input").value || "").trim();
        const r = await KSConsole.apiJson("/api/security/tty1-pin", {{ method: "POST", json: {{ action: "set", pin: pin }} }});
        if (!r.ok) {{ flash("", r.data.error || "Could not set tty1 PIN"); return; }}
        document.getElementById("cfg-tty1-pin-input").value = "";
        flash(r.data.message, "");
        await reloadConfigState();
      }};

      document.getElementById("cfg-tty1-pin-clear").onclick = async () => {{
        const r = await KSConsole.apiJson("/api/security/tty1-pin", {{ method: "POST", json: {{ action: "clear" }} }});
        if (!r.ok) {{ flash("", r.data.error || "Could not clear tty1 PIN"); return; }}
        flash(r.data.message, "");
        await reloadConfigState();
      }};

      document.getElementById("cfg-web-pin-btn").onclick = async () => {{
        const p1 = document.getElementById("cfg-web-pin1").value.trim();
        const p2 = document.getElementById("cfg-web-pin2").value.trim();
        const r = await KSConsole.apiJson("/api/security/portal-pin", {{
          method: "POST",
          json: {{ new_pin: p1, confirm_pin: p2 }}
        }});
        if (!r.ok) {{ flash("", r.data.error || "Failed to update Web PIN"); return; }}
        document.getElementById("cfg-web-pin1").value = "";
        document.getElementById("cfg-web-pin2").value = "";
        flash(r.data.message || "Web Portal PIN updated.", "");
      }};

      document.getElementById("cfg-test-audio-btn").onclick = async () => {{
        const r = await KSConsole.apiJson("/api/control/test-audio", {{ method: "POST", json: {{}} }});
        if (!r.ok) {{ flash("", r.data.error || "Audio test failed"); return; }}
        KSConsole.watchJob(r.data.job, {{}});
      }};

      document.getElementById("cfg-sys-reload-btn").onclick = () => KSConsole.triggerReload(reloadConfigState);
      document.getElementById("cfg-sys-reboot-btn").onclick = () => KSConsole.triggerReboot();
      document.getElementById("cfg-sys-shutdown-btn").onclick = () => KSConsole.triggerShutdown();

      async function fetchLogs() {{
        const out = document.getElementById("cfg-log-out");
        const src = document.getElementById("cfg-log-src").value;
        const lines = document.getElementById("cfg-log-lines").value;
        out.textContent = "Loading " + src + " logs...";
        const r = await KSConsole.apiJson("/api/logs?source=" + encodeURIComponent(src) + "&lines=" + encodeURIComponent(lines));
        if (!r.ok) {{ out.textContent = "Error: " + (r.data.error || "failed"); return; }}
        out.textContent = "# " + (r.data.title || src) + "\n" + ((r.data.lines || []).join("\n") || "(no output)");
        out.scrollTop = out.scrollHeight;
      }}
      document.getElementById("cfg-log-btn").onclick = fetchLogs;
      document.getElementById("cfg-log-src").onchange = fetchLogs;

      hydrate(STATE);
      switchTab(STATE.initial_tab || "protect");
    }})();
    </script>
    """

