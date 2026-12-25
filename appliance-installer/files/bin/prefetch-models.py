#!/usr/bin/env python3
"""Deterministic All-Model Downloader, SHA-256 Verifier & Cache Inspector for Keystone AI Appliance.

Downloads and verifies every AI model required by the appliance so it operates 100% locally:
  1. Keystone + Flagship CUDA ONNX models (executed inside ghcr.io/seearms/keystone:latest-cuda with sitecustomize.py):
     - AI Port Object Detectors : dfine_x.onnx (59.3% COCO mAP FP16) + yolox_x.onnx (99M)
     - Package Detector         : dfine_x_obj365_fp16.onnx (x_fp16, 49.5% Objects365 AP)
     - Face Recognition         : det_10g.onnx (SCRFD-10G) + w600k_r50.onnx (ArcFace R50)
     - Super-Resolution         : GFPGANv1.4.onnx + realesr-general-x4v3.onnx (4x plate/object SR)
     - License Plate Recognition: yolox_s (autolane) + cct_s_v2 OCR
     - Semantic Search (CLIP)   : openai-vit-l-14 FP16 vision + text encoders + tokenizer
     - Smart Audio & Speech VAD : silero_vad.onnx + yamnet.onnx
  2. Whisper CUDA Speech-to-Text (via keystone-whisper / speaches-ai):
     - Systran/faster-whisper-large-v3 (1.55B, 100 languages)
     - Optional: deepdml/faster-whisper-large-v3-turbo-ct2 (809M low-VRAM alternative)
  3. Ollama Vision-LLM Event Descriptions (via keystone-ollama):
     - qwen3.5:9b (6.1 GB) and/or qwen3.5:4b (3.4 GB)
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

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

# Seconds the Whisper server gets to download one model; just under the tty1 console's 3600 s limit per model action.
WHISPER_DOWNLOAD_TIMEOUT_S = 3300

CONTAINER_PREFETCH_SNIPPET = r'''
import atexit, hashlib, os, signal, sys
from pathlib import Path


def _fix_ownership():
    # A SIGTERM or Ctrl+C from here on must not cut the walk short (either would raise inside it).
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Fix permissions to UID/GID 10001
    for root_d, dirs, files in os.walk("/state"):
        try:
            os.chown(root_d, 10001, 10001)
        except OSError:
            pass
        for d in dirs:
            try:
                os.chown(os.path.join(root_d, d), 10001, 10001)
            except OSError:
                pass
        for f in files:
            try:
                os.chown(os.path.join(root_d, f), 10001, 10001)
            except OSError:
                pass


# Runs at interpreter exit, also after a failed step: this snippet runs as root, and a folder it left
# root-owned would stop Keystone (uid 10001) from fetching the missing file itself. The exit status is kept.
atexit.register(_fix_ownership)
# docker stop and a host shutdown send SIGTERM. This snippet is PID 1 of its container, where a signal
# without a handler is ignored, and the SIGKILL that follows skips the walk: leave through SystemExit.
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
# The helper starts this interpreter with -S so that the handler above exists before the slow imports:
# site-packages and the mounted sitecustomize.py (numpy, PIL, the Keystone model modules) load only here.
import site

site.main()


def _sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


models_root = Path("/state/models")
models_root.mkdir(parents=True, exist_ok=True)

steps = []

# 1. Object Detectors (dfine_x + yolox_x)
from keystone import aiport_detector as ad
for variant in ("dfine_x", "yolox_x"):
    url, _sz = ad.YOLOX_URLS[variant]
    sha = ad.YOLOX_SHA256[variant]
    dest = models_root / "yolox" / f"{variant}.onnx"
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ONNX] Verifying {variant} -> {dest}", flush=True)
    # _download_verified() always downloads; keep a file that is already present and intact.
    if not (dest.is_file() and _sha256_of(dest) == sha):
        ad._download_verified(url, dest, sha)
    steps.append(variant)

# 2. Package Detector (x_fp16)
from keystone import aiport_package as ap
print("[ONNX] Verifying package detector x_fp16", flush=True)
ap.ensure_package_model(models_root / "dfine-package", quantization="x_fp16", auto_download=True)
steps.append("package:x_fp16")

# 3. Face Detector & Recognizer (scrfd_10g + w600k_r50)
from keystone import face
print("[ONNX] Verifying face models scrfd_10g + w600k_r50", flush=True)
face.ensure_face_model(face.DETECTOR_MODELS["scrfd_10g"], models_root / "face", auto_download=True)
face.ensure_face_model(face.RECOGNIZER_MODELS["w600k_r50"], models_root / "face", auto_download=True)
steps.append("face:scrfd_10g+w600k_r50")

# 4. GFPGAN v1.4 + Real-ESRGAN x4v3
# Keystone loads GFPGAN from <state>/models/gfpgan/ and the plate SR model from the
# <state>/models/gfpgan/<PLATE_SR_X4.name>/ subdirectory (enhancer.FaceEnhancer).
from keystone import enhancer
print("[ONNX] Verifying GFPGAN v1.4 + Real-ESRGAN x4v3", flush=True)
enhancer.ensure_enhance_model(enhancer.GFPGAN_V14, models_root / "gfpgan", auto_download=True)
enhancer.ensure_enhance_model(enhancer.PLATE_SR_X4, models_root / "gfpgan" / enhancer.PLATE_SR_X4.name, auto_download=True)
steps.append("enhance:gfpgan+realesrgan")

# 5. License Plate Detector (yolox_s) + OCR (cct_s_v2)
from keystone import lpr
print("[ONNX] Verifying LPR yolox_s + cct_s_v2", flush=True)
lpr.ensure_lpr_model(lpr.PLATE_DETECTORS["yolox_s"], models_root / "lpr", auto_download=True)
lpr.ensure_lpr_model(lpr.PLATE_OCR_MODELS["cct_s_v2"], models_root / "lpr", auto_download=True)
steps.append("lpr:yolox_s+cct_s_v2")

# 6. CLIP ViT-L/14 FP16 (vision + text + tokenizer)
# Config.resolve_defaults() places the OpenAI profile in <state>/models/clip-vit-l-14.
from keystone import embedder
from keystone.config import EmbeddingsConfig
print("[ONNX] Verifying OpenAI CLIP ViT-L/14 FP16", flush=True)
ecfg = EmbeddingsConfig(
    enabled=True,
    backend="clip",
    model="openai-vit-l-14",
    model_dir=str(models_root / "clip-vit-l-14"),
    quantization="fp16",
    auto_download=True,
    lazy_text_model=False,
)
embedder.ClipOnnxEmbedder(ecfg)._ensure_files_sync()
steps.append("clip:openai-vit-l-14-fp16")

# 7. Silero VAD + Google YAMNet
from keystone import aiport_audio as aud
print("[ONNX] Verifying Silero VAD + Google YAMNet", flush=True)
aud.ensure_silero_vad_model(models_root / "silero-vad", auto_download=True)
aud.ensure_yamnet_model(models_root / "yamnet", auto_download=True)
steps.append("audio:silero_vad+yamnet")

print("[OK] Verified ONNX pipelines:", ", ".join(steps), flush=True)
'''


def _dir_or_file_bytes(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    if p.is_dir():
        total = 0
        for root_d, _dirs, files in os.walk(p):
            for f in files:
                fp = Path(root_d) / f
                if fp.suffix in {".onnx", ".json", ".txt", ".bin", ".safetensors"}:
                    try:
                        total += fp.stat().st_size
                    except OSError:
                        pass
        return total
    return 0


def collect_model_cache_status(keystone_dir: Path) -> dict[str, Any]:
    models_dir = keystone_dir / "state" / "models"
    items: list[dict[str, Any]] = []

    for label, rel in EXPECTED_ONNX_ARTIFACTS:
        target = models_dir / rel
        sz = _dir_or_file_bytes(target)
        items.append(
            {
                "name": label,
                "category": "onnx",
                "ready": sz > 32_768,
                "size_mb": round(sz / (1024 * 1024), 1),
                "path": str(target),
            }
        )

    w_cache = keystone_dir / "whisper-cache"
    for w_model, w_dir in (
        ("Whisper Large-v3 (1.55B)", "models--Systran--faster-whisper-large-v3"),
        ("Whisper Large-v3-Turbo (809M)", "models--deepdml--faster-whisper-large-v3-turbo-ct2"),
    ):
        p = w_cache / w_dir
        sz = _dir_or_file_bytes(p)
        items.append(
            {
                "name": w_model,
                "category": "whisper",
                "ready": sz > 100 * 1024 * 1024,
                "size_mb": round(sz / (1024 * 1024), 1),
                "path": str(p),
            }
        )

    ollama_tags: list[str] = []
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            for m in data.get("models", []):
                nm = str(m.get("name") or "")
                sz = float(m.get("size") or 0)
                ollama_tags.append(nm)
                items.append(
                    {
                        "name": f"Ollama VLM ({nm})",
                        "category": "ollama",
                        "ready": True,
                        "size_mb": round(sz / (1024 * 1024), 1),
                        "path": "http://127.0.0.1:11434",
                    }
                )
    except Exception:
        blobs_dir = keystone_dir / "ollama" / "models" / "blobs"
        sz = 0
        if blobs_dir.is_dir():
            for f in blobs_dir.iterdir():
                if f.is_file():
                    sz += f.stat().st_size
        items.append(
            {
                "name": "Ollama VLM Cache",
                "category": "ollama",
                "ready": sz > 500 * 1024 * 1024,
                "size_mb": round(sz / (1024 * 1024), 1),
                "path": str(blobs_dir),
            }
        )

    ready_cnt = sum(1 for x in items if x["ready"])
    return {
        "keystoneDir": str(keystone_dir),
        "readyCount": ready_cnt,
        "totalCount": len(items),
        "ollamaModels": ollama_tags,
        "models": items,
    }


def detect_max_gpu_vram_mib() -> float:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if res.returncode == 0:
            vals = [float(x.strip()) for x in res.stdout.splitlines() if x.strip()]
            return max(vals) if vals else 0.0
    except Exception:
        pass
    return 0.0


def prefetch_onnx_models(keystone_dir: Path, image_tag: str = "latest") -> None:
    state_dir = keystone_dir / "state"
    site_py = keystone_dir / "gpu_all" / "sitecustomize.py"
    state_dir.mkdir(parents=True, exist_ok=True)
    image = f"ghcr.io/seearms/keystone:{image_tag}-cuda"
    print(f"==> Downloading & SHA-256 verifying all 13 Keystone + Flagship ONNX models using {image}...", flush=True)
    cmd = [
        "docker", "run", "--rm",
        "--user", "0:0",
        "-e", "KEYSTONE_ACCEL_PROVIDER=cpu",
        "-v", f"{state_dir}:/state",
    ]
    if site_py.is_file():
        cmd.extend(["-v", f"{site_py}:/usr/local/lib/python3.12/site-packages/sitecustomize.py:ro"])
    # The image's ENTRYPOINT is the `keystone` CLI, which rejects `python3` as an unknown subcommand,
    # so the interpreter has to replace the entrypoint rather than be passed as its argument.
    # -S: the snippet loads site-packages itself, after it has installed its SIGTERM handler.
    cmd.extend(["--entrypoint", "python3", image, "-S", "-c", CONTAINER_PREFETCH_SNIPPET])
    subprocess.run(cmd, check=True)


def wait_http_ready(url: str, timeout_s: float = 45.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.5):
                return True
        except Exception:
            time.sleep(1.5)
    return False


def prefetch_whisper_models(include_turbo: bool = False) -> list[str]:
    """Cache the Whisper model(s); returns the optional ones that could not be cached."""
    print("==> Waiting for keystone-whisper (http://127.0.0.1:8000) to come online...", flush=True)
    if not wait_http_ready("http://127.0.0.1:8000/health", timeout_s=60.0):
        wait_http_ready("http://127.0.0.1:8000/v1/models", timeout_s=20.0)
    models = ["Systran/faster-whisper-large-v3"]
    if include_turbo:
        models.append("deepdml/faster-whisper-large-v3-turbo-ct2")
    missing: list[str] = []
    for mid in models:
        enc = urllib.parse.quote(mid, safe="")
        url = f"http://127.0.0.1:8000/v1/models/{enc}"
        print(f"==> Pre-downloading Whisper model: {mid} ...", flush=True)
        req = urllib.request.Request(url, data=b"", method="POST")
        try:
            with urllib.request.urlopen(req, timeout=WHISPER_DOWNLOAD_TIMEOUT_S) as resp:
                _ = resp.read()
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            # Only the first model is required; the turbo repo is an optional third-party extra
            # and must not abort a prefetch or an install.
            if mid == models[0]:
                raise
            print(f"[WARN] optional Whisper model not cached: {mid}: {exc}", flush=True)
            missing.append(mid)
            continue
        print(f"[OK] Whisper model cached: {mid}", flush=True)
    return missing


def prefetch_ollama_models(all_vlm: bool = False, custom_model: str = "") -> None:
    print("==> Waiting for keystone-ollama (http://127.0.0.1:11434) to come online...", flush=True)
    wait_http_ready("http://127.0.0.1:11434/api/tags", timeout_s=45.0)
    if custom_model:
        targets = [custom_model]
    elif all_vlm:
        targets = ["qwen3.5:9b", "qwen3.5:4b"]
    else:
        max_vram = detect_max_gpu_vram_mib()
        targets = ["qwen3.5:9b", "qwen3.5:4b"] if max_vram >= 11_000 else ["qwen3.5:4b", "qwen3.5:9b"]
    for tag in targets:
        print(f"==> Pre-pulling Ollama VLM model: {tag} ...", flush=True)
        subprocess.run(["docker", "exec", "keystone-ollama", "ollama", "pull", tag], check=True)
        print(f"[OK] Ollama model cached: {tag}", flush=True)


def _image_tag(keystone_dir: Path) -> str:
    """The Keystone image tag docker compose uses in this folder: KEYSTONE_IMAGE_TAG in .env, else latest."""
    try:
        # utf-8-sig: compose drops a byte order mark in front of the first key as well
        lines = (keystone_dir / ".env").read_text(encoding="utf-8-sig", errors="replace").splitlines()
    except OSError:
        return "latest"
    tag = ""
    for line in lines:  # as compose reads it: the last line of a key counts, and an empty value means the default
        m = re.match(r"\s*(?:export\s+)?KEYSTONE_IMAGE_TAG\s*[=:](.*)$", line)
        if m:
            tag = re.sub(r"\s+#.*$", "", m.group(1)).strip().strip("\"'")
    if not tag:
        return "latest"
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}", tag):
        print("[WARN] KEYSTONE_IMAGE_TAG in .env is no image tag; the models are checked against the latest image", flush=True)
        return "latest"
    return tag


def main() -> int:
    parser = argparse.ArgumentParser(description="Keystone AI Appliance All-Model Downloader & Verifier")
    parser.add_argument("--keystone-dir", default="", help="Override /opt/keystone directory")
    parser.add_argument("--status-json", action="store_true", help="Print cached model readiness JSON and exit")
    parser.add_argument("--onnx-only", action="store_true", help="Only download/verify Keystone ONNX models")
    parser.add_argument("--whisper-only", action="store_true", help="Only pre-download the Whisper model(s); skips the ONNX and Ollama stages")
    parser.add_argument("--skip-whisper", action="store_true", help="Skip Whisper model pre-download")
    parser.add_argument("--skip-ollama", action="store_true", help="Skip Ollama model pre-download")
    parser.add_argument("--include-turbo", action="store_true", help="Also pre-cache faster-whisper-large-v3-turbo")
    parser.add_argument("--all-vlm", action="store_true", help="Pre-pull both qwen3.5:9b and qwen3.5:4b")
    parser.add_argument("--ollama-model", default="", help="Pull a specific Ollama model tag")
    parser.add_argument("--dry-run", action="store_true", help="Print planned downloads without executing")
    args = parser.parse_args()
    if args.whisper_only and (args.onnx_only or args.skip_whisper or args.ollama_model):
        parser.error("--whisper-only cannot be combined with --onnx-only, --skip-whisper or --ollama-model")

    kdir = Path(args.keystone_dir or os.environ.get("KEYSTONE_DIR", "/opt/keystone")).resolve()

    if args.status_json:
        print(json.dumps(collect_model_cache_status(kdir), indent=2))
        return 0

    if args.dry_run:
        if args.whisper_only:
            what = "Whisper Large-v3 + Large-v3-Turbo" if args.include_turbo else "Whisper Large-v3"
            print(f"[DRY-RUN] Would download only {what} into {kdir / 'whisper-cache'} (ONNX and Ollama stages skipped)")
            return 0
        print(f"[DRY-RUN] Would verify 13 ONNX models in {kdir / 'state/models'}, Whisper in {kdir / 'whisper-cache'}, and Ollama VLMs in {kdir / 'ollama'}")
        return 0

    if args.ollama_model:
        prefetch_ollama_models(custom_model=args.ollama_model)
        return 0

    if not args.whisper_only:
        prefetch_onnx_models(kdir, _image_tag(kdir))
        if args.onnx_only:
            return 0
    missing: list[str] = []
    if not args.skip_whisper:
        missing = prefetch_whisper_models(include_turbo=args.include_turbo)
    if not args.skip_ollama and not args.whisper_only:
        prefetch_ollama_models(all_vlm=args.all_vlm)

    if missing:
        # Still exit 0: an optional model must not fail a prefetch or an install.
        print(f"==> Finished, but an optional model is still missing: {', '.join(missing)}", flush=True)
    elif args.whisper_only:
        print("==> All requested Whisper models are downloaded!", flush=True)
    else:
        print("==> All Keystone, Whisper, and Ollama AI models are downloaded and verified!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
