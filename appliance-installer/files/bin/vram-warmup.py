#!/usr/bin/env python3
"""Pre-load Whisper STT and Ollama Vision-LLM models directly into GPU VRAM at boot & reload.

Automatically inspects total/dedicated GPU VRAM so 8 GB single-GPU systems keep safe on-demand
sharing while Dual-GPU (e.g. RTX 5070 + RTX 4060) or >=15 GB Single-GPU appliances pre-warm
100% of models directly into VRAM. Pass --force to always pre-warm.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import socket
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path


def _read_yaml_scalar(cfg_text: str, section: str, key: str, default: str = "") -> str:
    m = re.search(rf"(?m)^{re.escape(section)}:\n(?:(?:  .*|(?!  )[ \t]*)\n)*?  {re.escape(key)}:[ \t]*([^\n#]+)", cfg_text)
    if not m:
        return default
    val = m.group(1).strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        val = val[1:-1]
    return val


def _has_ample_vram_for_eager_resident() -> bool:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if res.returncode == 0:
            cards = [float(x.strip()) for x in res.stdout.splitlines() if x.strip()]
            if len(cards) >= 2 and max(cards) >= 11_000:
                return True
            if cards and max(cards) >= 15_000:
                return True
    except Exception:
        pass
    return False


def _wait_url(url: str, timeout_s: float = 35.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0):
                return True
        except Exception:
            time.sleep(1.0)
    return False


def _warmup_whisper_ptx_jit(stt_model: str) -> None:
    import struct
    samples = 4000
    pcm = b"\x00\x00" * samples
    wav = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16, b"data", len(pcm)) + pcm
    b = "----KeystoneWarmupBoundary"
    body = (
        f"--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{stt_model}\r\n"
        f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"w.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + wav + f"\r\n--{b}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={b}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            _ = resp.read()
    except Exception:
        pass


def warmup_whisper(stt_model: str) -> bool:
    if not _wait_url("http://127.0.0.1:8000/api/ps", timeout_s=35.0):
        print("vram-warmup: keystone-whisper (:8000) not reachable yet", flush=True)
        return False
    enc = urllib.parse.quote(stt_model, safe="")
    req = urllib.request.Request(f"http://127.0.0.1:8000/api/ps/{enc}", data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            _ = resp.read()
        _warmup_whisper_ptx_jit(stt_model)
        print(f"vram-warmup: Whisper '{stt_model}' loaded & JIT-warmed in GPU VRAM", flush=True)
        return True
    except urllib.error.HTTPError as exc:
        if exc.code == 409:
            _warmup_whisper_ptx_jit(stt_model)
            print(f"vram-warmup: Whisper '{stt_model}' already in GPU VRAM", flush=True)
            return True
        print(f"vram-warmup: Whisper preload HTTP {exc.code}: {exc}", flush=True)
        return False
    except Exception as exc:
        print(f"vram-warmup: Whisper preload error: {exc}", flush=True)
        return False


def warmup_ollama(vision_model: str) -> bool:
    if not _wait_url("http://127.0.0.1:11434/api/tags", timeout_s=35.0):
        print("vram-warmup: keystone-ollama (:11434) not reachable yet", flush=True)
        return False
    payload = json.dumps({"model": vision_model, "prompt": "", "keep_alive": -1}).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            _ = resp.read()
        print(f"vram-warmup: Ollama '{vision_model}' loaded into GPU VRAM (keep_alive=-1)", flush=True)
        return True
    except Exception as exc:
        print(f"vram-warmup: Ollama preload error: {exc}", flush=True)
        return False


def _is_local(url: str) -> bool:
    """config.yaml may name a model server on another machine; that one is not this script's to pre-warm.

    The local servers publish their ports on 127.0.0.1 only, so every other address is another machine."""
    try:
        host = urllib.parse.urlsplit(url).hostname or ""
    except ValueError:
        return True  # no address Keystone could use either: handled as before
    if host in ("", "localhost"):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        try:
            # 127.1, 2130706433, 0: spellings the resolver takes for an address although ipaddress does not
            addr = ipaddress.ip_address(socket.inet_aton(host))
        except (OSError, ValueError):
            return False
    # 0.0.0.0 as a destination is this machine as well, and reaches a port published on 127.0.0.1
    return addr.is_loopback or addr.is_unspecified


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-load Whisper & Ollama models into GPU VRAM")
    parser.add_argument("--keystone-dir", default="", help="Override /opt/keystone path")
    parser.add_argument("--force", action="store_true", help="Pre-warm regardless of detected GPU size")
    args = parser.parse_args()

    if not args.force and not _has_ample_vram_for_eager_resident():
        print("vram-warmup: single <=10GB GPU detected; keeping Whisper/Ollama on-demand to preserve VRAM headroom", flush=True)
        return 0

    kdir = Path(args.keystone_dir or os.environ.get("KEYSTONE_DIR", "/opt/keystone")).resolve()
    cfg_path = kdir / "config.yaml"
    cfg_text = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else ""

    stt_enabled = _read_yaml_scalar(cfg_text, "stt", "enabled", "true").lower() == "true"
    stt_backend = _read_yaml_scalar(cfg_text, "stt", "backend", "openai").lower()
    stt_model = _read_yaml_scalar(cfg_text, "stt", "model", "Systran/faster-whisper-large-v3")

    vis_provider = _read_yaml_scalar(cfg_text, "vision", "provider", "disabled").lower()
    vis_model = _read_yaml_scalar(cfg_text, "vision", "model", "qwen3.5:9b")

    # Exit 1 when an attempted warm-up failed so the consoles can say so; both steps still run.
    ok = True
    if stt_enabled and stt_backend == "openai" and stt_model:
        if _is_local(_read_yaml_scalar(cfg_text, "stt", "base_url")):
            ok = warmup_whisper(stt_model) and ok
        else:
            print("vram-warmup: stt.base_url names another machine; nothing to pre-warm here for speech", flush=True)
    if vis_provider == "ollama" and vis_model:
        if _is_local(_read_yaml_scalar(cfg_text, "vision", "base_url")):
            ok = warmup_ollama(vis_model) and ok
        else:
            print("vram-warmup: vision.base_url names another machine; nothing to pre-warm here for vision", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
