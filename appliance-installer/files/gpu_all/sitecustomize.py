"""Enable full GPU offload + flagship RTX 4060 XL/10G detection models in Keystone.

Mounted read-only into /usr/local/lib/python3.12/site-packages/sitecustomize.py
so Python loads it automatically on container startup while keeping the upstream
ghcr.io/seearms/keystone:latest-cuda image untouched for clean updates.

Capabilities unlocked when KEYSTONE_ACCEL_PROVIDER=cuda:
  1. AI Port FFmpeg camera video decoding -> NVIDIA NVDEC (-hwaccel cuda)
  2. Flagship AI Port Object Detectors    -> D-FINE-X Obj2COCO FP16 (59.3 COCO mAP, 63M) & YOLOX-X (51.5 mAP, 99M)
  3. Flagship Package Detector            -> D-FINE-X Obj365 FP16 (x_fp16, 49.5 Objects365 AP, 63M) on CUDA
  4. Flagship Face Detector               -> InsightFace SCRFD-10G (det_10g.onnx, 83.1 WIDERFace Hard) @ 1024px
  5. Plate/Object 4x Super-Resolution     -> Real-ESRGAN x4v3 enabled & offloaded to CUDAExecutionProvider
  6. Audio & STT ONNX pipelines           -> Silero VAD, YAMNet, and Whisper decoder on CUDAExecutionProvider
"""

from __future__ import annotations

from collections.abc import Mapping
import contextvars
import copy
import ipaddress
import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

LOG = logging.getLogger("keystone.gpu_all")
_NVDEC_LOCK = threading.Lock()
_NVDEC_FAILURE_TTL_S = 15.0
_NVDEC_CACHE: dict[str, tuple[bool, float]] = {}


def _cuda_enabled() -> bool:
    return os.environ.get("KEYSTONE_ACCEL_PROVIDER", "").strip().lower() == "cuda"


def _has_nvidia_device_node() -> bool:
    if os.path.exists("/dev/nvidiactl"):
        return True
    try:
        return any(name.startswith("nvidia") and name[-1].isdigit() for name in os.listdir("/dev"))
    except OSError:
        return False


def _probe_cuda_nvdec(ffmpeg_path: str) -> bool:
    if not _cuda_enabled() or not _has_nvidia_device_node():
        return False
    now = time.monotonic()
    cached = _NVDEC_CACHE.get(ffmpeg_path)
    if cached is not None:
        ok, expires_at = cached
        if ok or now < expires_at:
            return ok

    with _NVDEC_LOCK:
        now = time.monotonic()
        cached = _NVDEC_CACHE.get(ffmpeg_path)
        if cached is not None:
            ok, expires_at = cached
            if ok or now < expires_at:
                return ok
        try:
            sample = subprocess.run(
                [
                    ffmpeg_path, "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-f", "lavfi", "-i", "nullsrc=s=64x64:r=5:d=0.4",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-f", "flv", "pipe:1",
                ],
                capture_output=True,
                timeout=15,
                check=True,
            ).stdout
            subprocess.run(
                [
                    ffmpeg_path, "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-hwaccel", "cuda", "-f", "flv", "-i", "pipe:0",
                    "-frames:v", "1", "-f", "null", "-",
                ],
                input=sample,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=True,
            )
            _NVDEC_CACHE[ffmpeg_path] = (True, float("inf"))
            return True
        except Exception as exc:
            LOG.warning("CUDA NVDEC probe failed (will retry in %.0fs): %s", _NVDEC_FAILURE_TTL_S, exc)
            _NVDEC_CACHE[ffmpeg_path] = (False, time.monotonic() + _NVDEC_FAILURE_TTL_S)
            return False


def _register_flagship_models() -> None:
    """Register SHA-256-pinned flagship XL/10G detection models across Keystone modules."""
    # A. AI Port Object Detectors: YOLOX-X (99M) + D-FINE-X Obj2COCO FP16 (63M, 59.3 mAP)
    try:
        import numpy as np
        from PIL import Image
        from keystone import aiport_detector as ad

        ad.YOLOX_URLS["yolox_x"] = (
            "https://huggingface.co/halffried/yolox/resolve/"
            "eb9884e95be3ba96f9cc32c547c641caeb389d9e/yolox_x.onnx",
            640,
        )
        ad.YOLOX_SHA256["yolox_x"] = "c892d7aaf1c4746d8a4d675bec669a4db4f434b4ee1efb654bc9b353379c7c55"

        ad.YOLOX_URLS["dfine_x"] = (
            "https://huggingface.co/onnx-community/dfine_x_obj2coco-ONNX/resolve/"
            "4d3a85a6c29f55a5346fabaf9728f5f3751f947a/onnx/model_fp16.onnx",
            640,
        )
        ad.YOLOX_SHA256["dfine_x"] = "a0d904a9081d0856b2f6230607ebd3fe056cd144c9af6e6d7f0c43bb9777e4d0"

        orig_detections = ad.YoloxDetector._detections

        def _patched_detections(
            self: Any,
            image: Any,
            bounds: tuple[int, int, int, int],
            size: tuple[int, int],
            *,
            from_crop: bool = False,
            confidence_threshold: float | Mapping[str, float] | None = None,
        ) -> list[Any]:
            if self.variant != "dfine_x":
                return orig_detections(
                    self,
                    image,
                    bounds,
                    size,
                    from_crop=from_crop,
                    confidence_threshold=confidence_threshold,
                )

            crop_w, crop_h = image.size
            orig_w, orig_h = size
            if crop_w <= 0 or crop_h <= 0:
                return []

            resized = image.resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
            arr = np.asarray(resized, dtype=np.float32) * (1.0 / 255.0)
            blob = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...])
            in_meta = self._session.get_inputs()[0]
            in_name = getattr(in_meta, "name", None) or self._input_name
            if "float16" in str(getattr(in_meta, "type", "")).lower():
                blob = blob.astype(np.float16)

            logits, pred_boxes = self._session.run(["logits", "pred_boxes"], {in_name: blob})
            logits_arr = np.asarray(logits, dtype=np.float32)
            boxes_norm = np.asarray(pred_boxes, dtype=np.float32)
            if logits_arr.ndim == 3:
                logits_arr = logits_arr[0]
            if boxes_norm.ndim == 3:
                boxes_norm = boxes_norm[0]
            scores_mat = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -60.0, 60.0)))
            cls_ids = scores_mat.argmax(axis=1)
            scores = scores_mat[np.arange(scores_mat.shape[0]), cls_ids]

            threshold = self.confidence_threshold if confidence_threshold is None else confidence_threshold
            if isinstance(threshold, Mapping):
                if not threshold:
                    floor = self.confidence_threshold
                elif all(t in threshold for t in ("person", "vehicle", "animal")):
                    floor = min(threshold.values())
                else:
                    floor = min(self.confidence_threshold, *threshold.values())
                mask = scores >= floor
            else:
                mask = scores >= threshold
            if not np.any(mask):
                return []

            boxes_f = boxes_norm[mask]
            cls_f = cls_ids[mask]
            scores_f = scores[mask]

            cx, cy, bw, bh = boxes_f[:, 0], boxes_f[:, 1], boxes_f[:, 2], boxes_f[:, 3]
            x1 = np.clip((cx - bw * 0.5) * crop_w, 0.0, crop_w)
            y1 = np.clip((cy - bh * 0.5) * crop_h, 0.0, crop_h)
            x2 = np.clip((cx + bw * 0.5) * crop_w, 0.0, crop_w)
            y2 = np.clip((cy + bh * 0.5) * crop_h, 0.0, crop_h)
            boxes_xyxy = np.stack((x1, y1, x2, y2), axis=1)

            out: list[Any] = []
            grouped: dict[str, list[int]] = {}
            for idx, cid in enumerate(cls_f.tolist()):
                mapped = ad._COCO_TO_PROTECT.get(cid)
                if mapped is None:
                    continue
                obj_type = mapped[0]
                if isinstance(threshold, Mapping):
                    cutoff = threshold.get(obj_type, self.confidence_threshold)
                    if scores_f[idx] < scores_f.dtype.type(cutoff):
                        continue
                grouped.setdefault(obj_type, []).append(idx)

            min_side_px = ad._MIN_BOX_PX_AT_REF_WIDTH * min(1.0, orig_w / ad._REF_ANALYZE_WIDTH)
            left, top, right, bottom = bounds
            margin = 0.01 * max(crop_w, crop_h)

            for obj_type, indices in grouped.items():
                idx_arr = np.array(indices, dtype=np.int64)
                keep = ad._nms(boxes_xyxy[idx_arr], scores_f[idx_arr], self.nms_threshold)
                for k in keep:
                    orig_idx = int(idx_arr[k])
                    bx1, by1, bx2, by2 = boxes_xyxy[orig_idx].tolist()
                    if (bx2 - bx1) < min_side_px or (by2 - by1) < min_side_px:
                        continue
                    if (
                        (left > 0 and bx1 <= margin)
                        or (top > 0 and by1 <= margin)
                        or (right < orig_w and bx2 >= crop_w - margin)
                        or (bottom < orig_h and by2 >= crop_h - margin)
                    ):
                        continue
                    nx1, ny1 = (bx1 + left) / orig_w, (by1 + top) / orig_h
                    nx2, ny2 = (bx2 + left) / orig_w, (by2 + top) / orig_h
                    box_1000 = ad.box_norm_to_1000((nx1, ny1, nx2, ny2))
                    _, subtype = ad._COCO_TO_PROTECT[int(cls_f[orig_idx])]
                    out.append(
                        ad.Detection(
                            object_type=obj_type,
                            confidence=float(scores_f[orig_idx]),
                            box_1000=box_1000,
                            box_norm=(nx1, ny1, nx2, ny2),
                            vehicle_type=subtype if obj_type == "vehicle" else None,
                            subclass=subtype if obj_type == "animal" else None,
                            from_crop=from_crop,
                        )
                    )
            return out

        ad.YoloxDetector._detections = _patched_detections
    except Exception as exc:
        LOG.warning("Flagship object detector registration skipped: %s", exc)

    # B. Flagship D-FINE-X Objects365 FP16 Package Detector (63M params, 49.5 AP)
    try:
        from keystone import aiport_package as ap

        ap.PACKAGE_MODELS["x_fp16"] = ap.PackageModelSpec(
            key="x_fp16",
            filename="dfine_x_obj365_fp16.onnx",
            rel_path="onnx/model_fp16.onnx",
            url=(
                "https://huggingface.co/onnx-community/dfine_x_obj365-ONNX/resolve/"
                "8b0ccdfc94d2a405acaaeceade13b6d2b4fccd16/onnx/model_fp16.onnx"
            ),
            sha256="2abdf558041e63785b366b5dcd4e8a541b7d6908fe1c966a1306ec71a7a35ee2",
            size=126_312_063,
        )
    except Exception as exc:
        LOG.warning("Flagship D-FINE-X package model registration skipped: %s", exc)

    # C. Flagship InsightFace SCRFD-10G Face Detector & ArcFace R50 Recognizer via Hugging Face Hub
    try:
        from dataclasses import dataclass
        from keystone import face

        @dataclass(frozen=True)
        class _HfFaceModelSpec(face.FaceModelSpec):
            hf_url: str = ""

            @property
            def url(self) -> str:
                return self.hf_url or super().url

        _HF_INSIGHTFACE_BASE = (
            "https://huggingface.co/lithiumice/insightface/resolve/"
            "8c253c7565ac522f99c69317f2362700b89645c4/models/buffalo_l"
        )
        face.DETECTOR_MODELS["scrfd_10g"] = _HfFaceModelSpec(
            None,
            "models/buffalo_l/det_10g.onnx",
            "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
            f"{_HF_INSIGHTFACE_BASE}/det_10g.onnx",
        )
        face.RECOGNIZER_MODELS["w600k_r50"] = _HfFaceModelSpec(
            None,
            "models/buffalo_l/w600k_r50.onnx",
            "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
            f"{_HF_INSIGHTFACE_BASE}/w600k_r50.onnx",
        )
    except Exception as exc:
        LOG.warning("Flagship SCRFD-10G face model registration skipped: %s", exc)


def _parse_inproc_aiport_specs() -> list[tuple[int, str, str]]:
    """Return [(slot_idx, ipv4, hostname), ...] for extra in-process shared-VRAM AI Ports."""
    if os.environ.get("KEYSTONE_AIPORT2_INPROC", "true").strip().lower() in {"0", "false", "no", "off"}:
        return []
    specs: list[tuple[int, str, str]] = []
    seen_ips: set[str] = set()
    if os.environ.get("KEYSTONE_AIPORT2_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}:
        ip2 = os.environ.get("KEYSTONE_AIPORT_IP", "").strip()
        host2 = os.environ.get("KEYSTONE_AIPORT_HOSTNAME", "").strip() or "keystone-aiport-2"
        if ip2:
            try:
                addr = ipaddress.IPv4Address(ip2)
                if not (addr.is_loopback or addr.is_unspecified or addr.is_multicast):
                    specs.append((2, str(addr), host2))
                    seen_ips.add(str(addr))
            except ValueError:
                LOG.warning("Ignoring invalid KEYSTONE_AIPORT_IP=%r", ip2)
    next_slot = 3
    for raw in os.environ.get("KEYSTONE_INPROC_AIPORTS", "").split(","):
        tok = raw.strip()
        if not tok:
            continue
        ip_part, _, host_part = tok.partition("=")
        ip_s = ip_part.strip()
        try:
            addr = ipaddress.IPv4Address(ip_s)
        except ValueError:
            LOG.warning("Ignoring invalid KEYSTONE_INPROC_AIPORTS entry %r", tok)
            continue
        if addr.is_loopback or addr.is_unspecified or addr.is_multicast or str(addr) in seen_ips:
            continue
        specs.append((next_slot, str(addr), host_part.strip() or f"keystone-aiport-{next_slot}"))
        seen_ips.add(str(addr))
        next_slot += 1
    return specs


def _register_inprocess_multi_aiports() -> None:
    """Run 2..N Virtual AI Ports inside the single Keystone process sharing 1 set of VRAM models."""
    try:
        from keystone import aiport, app, discovery
    except ImportError:
        return
    if getattr(app.KeystoneRuntime, "_inproc_multi_aiport_patched", False):
        return

    extra_local_ip: contextvars.ContextVar[str] = contextvars.ContextVar(
        "_keystone_extra_aiport_local_ip", default=""
    )
    orig_pinned_connector = aiport.PinnedTCPConnector

    def _local_ip_pinned_connector(*args: Any, **kwargs: Any) -> Any:
        lip = extra_local_ip.get()
        if lip and "local_addr" not in kwargs:
            kwargs["local_addr"] = (lip, 0)
        return orig_pinned_connector(*args, **kwargs)

    aiport.PinnedTCPConnector = _local_ip_pinned_connector

    orig_start = app.KeystoneRuntime.start
    orig_stop = app.KeystoneRuntime.stop
    orig_get_status = app.KeystoneRuntime.get_status
    orig_live_activity = app.KeystoneRuntime._live_activity

    async def _multi_aiport_start(self: Any) -> None:
        self._extra_aiports = []
        specs = [
            (slot, ip, hname)
            for slot, ip, hname in _parse_inproc_aiport_specs()
            if ip != self.config.effective_aiport_advertise_ip
        ]
        if specs and self.config.aiport.enabled and not self.config.aiport.bind_host:
            adv1 = self.config.effective_aiport_advertise_ip
            if adv1 and not adv1.startswith("127.") and adv1 != "0.0.0.0":
                self.config.aiport.bind_host = adv1

        await orig_start(self)

        if not specs or self.aiport is None:
            return

        base_state = Path(self.config.state_dir)
        control_fp = self.aiport.expected_fingerprint

        def _on_extra_reset() -> None:
            if self.discovery is not None:
                self.discovery.ensure_unicast_announce_loop()

        for slot_idx, ap_ip, ap_hostname in specs:
            try:
                slot_state = base_state / f"aiport-{slot_idx}"
                (slot_state / "aiport").mkdir(parents=True, exist_ok=True)
                for pin_name in (
                    "controller-control.pem",
                    "controller-control.sha256",
                    "controller-api.pem",
                    "controller-api.sha256",
                ):
                    src_pin = base_state / pin_name
                    dst_pin = slot_state / pin_name
                    if src_pin.is_file() and not dst_pin.is_file():
                        shutil.copy2(src_pin, dst_pin)

                cfg_n = copy.deepcopy(self.config)
                cfg_n.state_dir = slot_state
                cfg_n.device.enabled = False
                cfg_n.aiport.enabled = True
                cfg_n.aiport.mac = ""
                cfg_n.aiport.bind_host = ap_ip
                cfg_n.aiport.advertise_ip = ap_ip
                cfg_n.aiport.hostname = ap_hostname

                ep = aiport.AiPortService(
                    cfg_n,
                    expected_fingerprint=control_fp,
                    detector=self.aiport.detector,
                    audio_vad=self.aiport.audio_vad,
                    audio_classifier=self.aiport.audio_classifier,
                    package_detector=self.aiport.package_detector,
                    face_recognizer=self.faces,
                    lpr=self.lpr,
                    embedder=self.embedder if self.config.embeddings.enabled else None,
                    history=self.history,
                    on_reset=_on_extra_reset,
                )
                tok = extra_local_ip.set(ap_ip)
                try:
                    await ep.start()
                finally:
                    extra_local_ip.reset(tok)

                self._extra_aiports.append(ep)
                if self.discovery is not None:
                    self.discovery._targets.append(
                        discovery.DiscoveryTarget(
                            mac=ep.mac,
                            advertise_ip=ep.advertise_ip,
                            hostname=ap_hostname,
                            info_provider=ep.get_discovery_info,
                            adopted_provider=lambda _ep=ep: _ep.adopted,
                        )
                    )
                    self.discovery.ensure_unicast_announce_loop()
                LOG.info(
                    "In-process shared-VRAM AI Port #%d ready (hostname=%s, MAC=%s, IP=%s, adopted=%s, 0 MiB extra model VRAM)",
                    slot_idx,
                    ap_hostname,
                    ep.mac,
                    ep.advertise_ip,
                    ep.adopted,
                )
            except Exception as exc:
                LOG.error(
                    "Failed to start in-process AI Port #%d (%s @ %s): %s",
                    slot_idx,
                    ap_hostname,
                    ap_ip,
                    exc,
                )

        if self._extra_aiports and self.worker is not None:
            all_ports = [self.aiport, *self._extra_aiports]

            async def _wait_all_ports_idle() -> None:
                for p in all_ports:
                    await p.wait_for_detection_idle()

            self.worker.wait_for_live_detection = _wait_all_ports_idle

    async def _multi_aiport_stop(self: Any) -> None:
        extras = list(getattr(self, "_extra_aiports", ()) or ())
        for ep in extras:
            try:
                await ep.close_flv_sinks()
            except Exception:
                pass
        for ep in extras:
            try:
                await ep.stop()
            except Exception:
                LOG.exception("In-process extra AI Port shutdown error")
        self._extra_aiports = []
        await orig_stop(self)

    def _multi_aiport_get_status(self: Any) -> dict[str, Any]:
        st = orig_get_status(self)
        extras = list(getattr(self, "_extra_aiports", ()) or ())
        if not extras:
            return st
        base_aip = dict(st.get("aiport") or {})
        primary_on = bool(base_aip.get("enabled", True))
        port_total = (1 if primary_on else 0) + len(extras)
        port_conn = (1 if (primary_on and base_aip.get("connected")) else 0) + sum(
            1 for ep in extras if ep.connected
        )
        cams = [dict(c) for c in (base_aip.get("pairedCameras") or [])]
        smart_evts = int(base_aip.get("totalSmartEvents") or 0)
        pkg = dict(base_aip.get("packageDetection") or {})
        tot_pkgs = int(pkg.get("totalPackages") or base_aip.get("totalPackages") or 0)
        tot_audio = int(base_aip.get("totalAudioEvents") or 0)
        tot_faces = int(base_aip.get("totalFaces") or 0)
        tot_plates = int(base_aip.get("totalPlates") or 0)
        extra_statuses: list[dict[str, Any]] = []
        for idx, ep in enumerate(extras, start=2):
            est = ep.status()
            extra_statuses.append(est)
            smart_evts += int(est.get("totalSmartEvents") or 0)
            tot_pkgs += int((est.get("packageDetection") or {}).get("totalPackages") or 0)
            tot_audio += int(est.get("totalAudioEvents") or 0)
            tot_faces += int(est.get("totalFaces") or 0)
            tot_plates += int(est.get("totalPlates") or 0)
            for cam in est.get("pairedCameras") or []:
                if isinstance(cam, dict):
                    c_copy = dict(cam)
                    raw_name = str(c_copy.get("name") or c_copy.get("deviceId") or "cam")
                    c_copy["name"] = f"[P{idx}] {raw_name}"
                    cams.append(c_copy)
        pkg["totalPackages"] = tot_pkgs
        base_aip["pairedCameras"] = cams
        base_aip["totalSmartEvents"] = smart_evts
        base_aip["packageDetection"] = pkg
        base_aip["totalAudioEvents"] = tot_audio
        base_aip["totalFaces"] = tot_faces
        base_aip["totalPlates"] = tot_plates
        base_aip["_portTotal"] = port_total
        base_aip["_portConnected"] = port_conn
        st["aiport"] = base_aip
        st["extraAiports"] = extra_statuses
        return st

    def _multi_aiport_live_activity(self: Any) -> list[dict[str, Any]]:
        items = list(orig_live_activity(self))
        for ep in getattr(self, "_extra_aiports", ()) or ():
            items.extend(ep.recent_activity)
        items.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
        return items[:64]

    app.KeystoneRuntime.start = _multi_aiport_start
    app.KeystoneRuntime.stop = _multi_aiport_stop
    app.KeystoneRuntime.get_status = _multi_aiport_get_status
    app.KeystoneRuntime._live_activity = _multi_aiport_live_activity
    app.KeystoneRuntime._inproc_multi_aiport_patched = True


def _build_wav_bytes_16k(pcm_s16le: bytes) -> bytes:
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16_000)
        wf.writeframes(pcm_s16le)
    return buf.getvalue()


def _post_whisper_verbose_json(
    *,
    base_url: str,
    model: str,
    wav_bytes: bytes,
    language: str = "",
    api_key: str = "",
    timeout: float = 45.0,
) -> dict[str, Any] | None:
    import json
    import secrets
    import urllib.request

    boundary = f"----KeystoneInterview{secrets.token_hex(12)}"
    parts: list[bytes] = []

    def _add_field(name: str, val: str) -> None:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode("utf-8")
        )

    _add_field("model", model)
    _add_field("response_format", "verbose_json")
    if language and language.lower() != "auto":
        _add_field("language", language)

    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="chunk.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
        + wav_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    url = base_url.rstrip("/")
    if not url.endswith("/v1/audio/transcriptions"):
        if url.endswith("/v1"):
            url = f"{url}/audio/transcriptions"
        else:
            url = f"{url}/v1/audio/transcriptions"

    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _pcm_rms_s16le(pcm: bytes) -> float:
    if len(pcm) < 2:
        return 0.0
    try:
        import numpy as np

        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        return float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    except Exception:
        import array
        import math

        samples = array.array("h")
        samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
        if not samples:
            return 0.0
        return math.sqrt(sum(s * s for s in samples) / len(samples))


def _register_interview_room_capture() -> None:
    """Tap untruncated STT/actions & run opt-in continuous room MP4 + 60s Whisper STT."""
    try:
        import asyncio
        import contextlib
        import datetime as dt
        from keystone import aiport, aiport_flv, app, stt, worker
        import interview_report_lib as iv_lib
    except ImportError:
        return
    if getattr(app.KeystoneRuntime, "_interview_capture_patched", False):
        return

    active_runtime_box: list[Any] = []
    enabled_rooms_cache: dict[str, dict[str, Any]] = {}
    store_box: list[Any] = []

    def _get_store() -> Any | None:
        if store_box:
            return store_box[0]
        rt = active_runtime_box[0] if active_runtime_box else None
        state_dir = Path(rt.config.state_dir) if (rt is not None and getattr(rt, "config", None)) else None
        try:
            paths = iv_lib.resolve_interview_paths(state_dir=state_dir)
            st_obj = iv_lib.InterviewStore(paths)
            store_box.append(st_obj)
            return st_obj
        except Exception as exc:
            LOG.warning("InterviewStore initialization skipped: %s", exc)
            return None

    def _all_aiports() -> list[Any]:
        rt = active_runtime_box[0] if active_runtime_box else None
        if rt is None:
            return []
        ports: list[Any] = []
        if getattr(rt, "aiport", None) is not None:
            ports.append(rt.aiport)
        ports.extend(getattr(rt, "_extra_aiports", ()) or ())
        return ports

    def _canonical_cam_id(raw_id: str) -> str:
        norm = iv_lib.normalize_camera_id(raw_id)
        if not norm or norm == "UNKNOWN":
            return norm
        for port in _all_aiports():
            if norm in {iv_lib.normalize_camera_id(k) for k in getattr(port, "_cameras", {})}:
                return norm
            ids_by_mac = getattr(port, "_protect_camera_ids_by_mac", None) or {}
            for mac, pid in ids_by_mac.items():
                if iv_lib.normalize_camera_id(pid) == norm:
                    return iv_lib.normalize_camera_id(mac)
        return norm

    def _submit_db(fn: Any, *args: Any, **kwargs: Any) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.run_in_executor(None, lambda: fn(*args, **kwargs))
        except RuntimeError:
            try:
                fn(*args, **kwargs)
            except Exception as exc:
                LOG.debug("Interview DB sync write error: %s", exc)

    # 1. Untruncated Protect speechToText segment tap (bypasses worker.py's [:500] char truncation)
    orig_build_stt_payload = stt.build_stt_payload

    def _tapped_build_stt_payload(camera: str, event: str, segments: list[dict[str, Any]]) -> dict[str, Any]:
        payload = orig_build_stt_payload(camera, event, segments)
        if segments:
            st_obj = _get_store()
            if st_obj is not None:
                cid = _canonical_cam_id(str(camera))
                anchored = [
                    {
                        "start_ms": int(s.get("startMs") or 0),
                        "end_ms": int(s.get("endMs") or s.get("startMs") or 0),
                        "text": str(s.get("text") or ""),
                    }
                    for s in segments
                    if isinstance(s, dict) and s.get("text")
                ]
                if anchored:
                    _submit_db(
                        st_obj.add_transcript_segments,
                        cid,
                        anchored,
                        source="protect_stt",
                        event_id=str(event or ""),
                    )
        return payload

    stt.build_stt_payload = _tapped_build_stt_payload
    worker.build_stt_payload = _tapped_build_stt_payload

    # 2. WorkerService caption & Face ID activity tap
    orig_worker_record = worker.WorkerService.record_activity

    async def _tapped_worker_record(
        self: Any, entry: dict[str, Any], *, thumb_jpeg: bytes | None = None, worker_event: bool = False
    ) -> dict[str, Any]:
        item = await orig_worker_record(self, entry, thumb_jpeg=thumb_jpeg, worker_event=worker_event)
        try:
            kind = str(item.get("kind") or "")
            if kind == "caption":
                st_obj = _get_store()
                if st_obj is not None:
                    cid = _canonical_cam_id(str(item.get("cameraId") or ""))
                    ts = int(item.get("timestamp") or iv_lib.now_ms())
                    desc = str(item.get("description") or "").strip()
                    idents = [
                        str(i.get("name") or "").strip()
                        for i in (item.get("identities") or [])
                        if isinstance(i, dict) and str(i.get("name") or "").strip()
                    ]
                    tags = [str(t) for t in (item.get("tags") or []) if t]
                    if desc or idents:
                        _submit_db(
                            st_obj.add_timeline_event,
                            camera_id=cid,
                            camera_name=str(item.get("cameraName") or ""),
                            start_ms=ts,
                            end_ms=ts,
                            kind="action_caption",
                            event_id=str(item.get("eventId") or ""),
                            party_names=idents,
                            tags=tags,
                            summary_text=desc or f"Identified: {', '.join(idents)}",
                        )
        except Exception as exc:
            LOG.debug("Interview worker activity tap skipped: %s", exc)
        return item

    worker.WorkerService.record_activity = _tapped_worker_record

    # 3. AiPortService smart enter/leave, face, package & audio event taps + audio keep-alive
    orig_emit_smart = aiport.AiPortService._emit_smart_event
    orig_aiport_record = aiport.AiPortService._record_activity
    orig_audio_vad_wanted = aiport.AiPortService._audio_vad_wanted

    def _patched_audio_vad_wanted(self: Any, cam: Any) -> bool:
        if orig_audio_vad_wanted(self, cam):
            return True
        cid = iv_lib.normalize_camera_id(getattr(cam, "device_id", ""))
        room = enabled_rooms_cache.get(cid)
        return bool(room and getattr(cam, "audio", True) and (room.get("continuous_record") or room.get("continuous_stt")))

    async def _tapped_emit_smart(self: Any, cam: Any, payload: dict[str, Any]) -> None:
        await orig_emit_smart(self, cam, payload)
        try:
            edge = str(payload.get("edgeType") or "")
            if edge in {"enter", "leave"}:
                st_obj = _get_store()
                if st_obj is not None:
                    cid = iv_lib.normalize_camera_id(str(getattr(cam, "device_id", "")))
                    types = sorted({
                        str(d.get("objectType") or "")
                        for d in (payload.get("descriptors") or [])
                        if isinstance(d, dict) and d.get("objectType")
                    })
                    if types:
                        cam_name = self._camera_name(cam.device_id) or cam.device_id
                        ts = iv_lib.now_ms()
                        verb = "Entered room" if edge == "enter" else "Left room"
                        _submit_db(
                            st_obj.add_timeline_event,
                            camera_id=cid,
                            camera_name=str(cam_name),
                            start_ms=ts,
                            end_ms=ts,
                            kind=edge,
                            tags=types,
                            summary_text=f"{verb}: {', '.join(types)}",
                        )
        except Exception as exc:
            LOG.debug("Interview smart-event tap skipped: %s", exc)

    async def _tapped_aiport_record(self: Any, entry: dict[str, Any], *, thumb_jpeg: bytes | None = None) -> None:
        await orig_aiport_record(self, entry, thumb_jpeg=thumb_jpeg)
        try:
            raw_kind = str(entry.get("kind") or "")
            if raw_kind in {"face", "package", "audio", "lpr"}:
                st_obj = _get_store()
                if st_obj is not None:
                    cid = _canonical_cam_id(str(entry.get("cameraId") or ""))
                    ts = int(entry.get("timestamp") or iv_lib.now_ms())
                    idents = [
                        str(i.get("name") or "").strip()
                        for i in (entry.get("identities") or [])
                        if isinstance(i, dict) and str(i.get("name") or "").strip()
                    ]
                    mapped_kind = (
                        "face_match" if raw_kind == "face"
                        else "audio_alarm" if raw_kind == "audio"
                        else raw_kind
                    )
                    desc = str(entry.get("description") or "").strip()
                    _submit_db(
                        st_obj.add_timeline_event,
                        camera_id=cid,
                        camera_name=str(entry.get("cameraName") or ""),
                        start_ms=ts,
                        end_ms=ts,
                        kind=mapped_kind,
                        party_names=idents if raw_kind == "face" else [],
                        tags=[raw_kind],
                        summary_text=desc or f"{mapped_kind}: {', '.join(idents)}",
                    )
        except Exception as exc:
            LOG.debug("Interview aiport activity tap skipped: %s", exc)

    aiport.AiPortService._audio_vad_wanted = _patched_audio_vad_wanted
    aiport.AiPortService._emit_smart_event = _tapped_emit_smart
    aiport.AiPortService._record_activity = _tapped_aiport_record

    # 4. Opt-in continuous lossless 5-min MP4 segment recorder & 60s Whisper Large-v3 transcriber
    async def _feed_fd_from_sub(sub: Any, write_fd: int) -> None:
        loop = asyncio.get_running_loop()
        try:
            while (chunk := await sub.read()) is not None:
                await loop.run_in_executor(None, os.write, write_fd, chunk)
        except OSError:
            pass
        finally:
            sub.close()
            with contextlib.suppress(OSError):
                os.close(write_fd)

    async def _wait_sub_initialized(sub: Any, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while not sub.closed and time.monotonic() < deadline:
            if sub.initialized:
                return True
            await asyncio.sleep(0.05)
        return bool(sub.initialized and not sub.closed)

    async def _record_camera_mp4_loop(rt: Any, port: Any, cam: Any, cid: str) -> None:
        import signal

        segment_seconds = 300.0
        while True:
            room = enabled_rooms_cache.get(cid)
            if not room or not room.get("continuous_record") or not port._camera_active(cam):
                return
            relay = port._local_flv_relay(cam)
            use_relay = bool(relay is not None and relay.running)
            stream_url = str(getattr(cam, "stream_url", "") or "").strip()
            if not use_relay and not stream_url:
                await asyncio.sleep(2.0)
                continue

            v_sub = None
            a_sub = None
            if use_relay and relay is not None:
                if getattr(cam, "audio", True) and not relay.audio_active:
                    relay.refresh_audio()
                v_sub = relay.subscribe_local(video=True, audio=False)
                if not await _wait_sub_initialized(v_sub, 6.0):
                    v_sub.close()
                    v_sub = None
                    if not stream_url:
                        await asyncio.sleep(2.0)
                        continue
                    use_relay = False
                elif relay.audio_active:
                    cand_a = relay.subscribe_local(video=False, audio=True)
                    if await _wait_sub_initialized(cand_a, 1.5):
                        a_sub = cand_a
                    else:
                        cand_a.close()

            st_obj = _get_store()
            if st_obj is None:
                if v_sub is not None:
                    v_sub.close()
                if a_sub is not None:
                    a_sub.close()
                await asyncio.sleep(5.0)
                continue

            seg_start_ms = iv_lib.now_ms()
            dt_now = dt.datetime.fromtimestamp(seg_start_ms / 1000.0).astimezone()
            day_dir = st_obj.paths.recordings_dir / cid / dt_now.strftime("%Y-%m-%d")
            day_dir.mkdir(parents=True, exist_ok=True)
            iv_lib.ensure_shared_permissions(day_dir, is_dir=True)
            stamp = dt_now.strftime("%Y%m%d_%H%M%S")
            part_path = day_dir / f"{cid}_{stamp}.part.mp4"
            final_path = day_dir / f"{cid}_{stamp}.mp4"

            aud_r, aud_w = (-1, -1)
            proc = None
            v_task = None
            a_task = None
            has_audio_track = bool(a_sub is not None or (not use_relay and getattr(cam, "audio", True)))
            try:
                pass_fds: tuple[int, ...] = ()
                if use_relay and v_sub is not None:
                    cmd = [
                        rt.config.ffmpeg_path, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-fflags", "+genpts", "-use_wallclock_as_timestamps", "1", "-f", "flv", "-i", "pipe:0",
                    ]
                    if a_sub is not None:
                        aud_r, aud_w = os.pipe()
                        os.set_inheritable(aud_r, True)
                        pass_fds = (aud_r,)
                        cmd += [
                            "-fflags", "+genpts", "-use_wallclock_as_timestamps", "1",
                            "-f", "flv", "-i", f"pipe:{aud_r}",
                            "-map", "0:v:0", "-map", "1:a:0",
                            "-c:v", "copy", "-c:a", "aac", "-b:a", "96k",
                        ]
                    else:
                        cmd += ["-map", "0:v:0", "-c:v", "copy", "-an"]
                    stdin_mode: int | None = asyncio.subprocess.PIPE
                else:
                    cmd = [
                        rt.config.ffmpeg_path, "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
                        "-rtsp_transport", "tcp", "-i", stream_url,
                        "-t", f"{int(segment_seconds)}",
                        "-map", "0:v:0", "-map", "0:a?",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "96k",
                    ]
                    stdin_mode = asyncio.subprocess.DEVNULL

                cmd += [
                    "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
                    "-f", "mp4", str(part_path),
                ]
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=stdin_mode,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    pass_fds=pass_fds,
                )
                if aud_r >= 0:
                    os.close(aud_r)
                    aud_r = -1
                if use_relay and v_sub is not None and proc.stdin is not None:
                    v_task = asyncio.create_task(v_sub.feed(proc.stdin))
                    if a_sub is not None and aud_w >= 0:
                        a_task = asyncio.create_task(_feed_fd_from_sub(a_sub, aud_w))
                        aud_w = -1

                deadline = time.monotonic() + segment_seconds
                while time.monotonic() < deadline:
                    if proc.returncode is not None or (v_sub is not None and v_sub.closed):
                        break
                    cur_room = enabled_rooms_cache.get(cid)
                    if not cur_room or not cur_room.get("continuous_record") or not port._camera_active(cam):
                        break
                    await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("Interview room MP4 recorder error cam=%s: %s", cid, exc)
            finally:
                if v_sub is not None:
                    v_sub.close()
                if a_sub is not None:
                    a_sub.close()
                if aud_r >= 0:
                    with contextlib.suppress(OSError):
                        os.close(aud_r)
                if aud_w >= 0:
                    with contextlib.suppress(OSError):
                        os.close(aud_w)
                if proc is not None and proc.stdin is not None and not proc.stdin.is_closing():
                    with contextlib.suppress(Exception):
                        proc.stdin.close()
                if proc is not None and proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        proc.send_signal(signal.SIGINT)
                for t in (v_task, a_task):
                    if t is not None:
                        with contextlib.suppress(Exception, asyncio.CancelledError):
                            await asyncio.wait_for(t, timeout=2.0)
                if proc is not None:
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
                    except (TimeoutError, asyncio.CancelledError):
                        await aiport_flv.terminate_process(proc)

                seg_end_ms = iv_lib.now_ms()
                if part_path.is_file() and part_path.stat().st_size > 1024:
                    with contextlib.suppress(OSError):
                        part_path.replace(final_path)
                        try:
                            st_obj.register_recording_segment(
                                camera_id=cid,
                                start_ms=seg_start_ms,
                                end_ms=seg_end_ms,
                                file_path=final_path,
                                has_audio=has_audio_track,
                            )
                        except Exception as reg_exc:
                            LOG.debug("Segment DB register error cam=%s: %s", cid, reg_exc)
                else:
                    with contextlib.suppress(OSError):
                        part_path.unlink(missing_ok=True)

    async def _continuous_camera_stt_loop(rt: Any, port: Any, cam: Any, cid: str) -> None:
        pcm_1s_bytes = 32_000  # 16 kHz * 2 bytes (s16le mono)
        rms_floor = 180.0
        while True:
            room = enabled_rooms_cache.get(cid)
            if not room or not room.get("continuous_stt") or not port._camera_active(cam):
                return
            if not getattr(rt.config.stt, "enabled", True) or not getattr(cam, "audio", True):
                await asyncio.sleep(10.0)
                continue
            relay = port._local_flv_relay(cam)
            use_relay = bool(relay is not None and relay.running and relay.audio_active)
            stream_url = str(getattr(cam, "stream_url", "") or "").strip()
            a_sub = None
            if use_relay and relay is not None:
                cand = relay.subscribe_local(video=False, audio=True)
                if await _wait_sub_initialized(cand, 6.0):
                    a_sub = cand
                else:
                    cand.close()
                    use_relay = False
            elif relay is not None and relay.running and getattr(cam, "audio", True):
                relay.refresh_audio()

            if a_sub is None and not stream_url:
                await asyncio.sleep(3.0)
                continue

            proc = None
            feeder = None
            buf_chunks: list[bytes] = []
            buf_start_ms = 0
            speech_secs = 0
            quiet_tail_secs = 0
            preroll: tuple[int, bytes] | None = None

            async def _flush_speech_buffer() -> None:
                nonlocal buf_chunks, buf_start_ms, speech_secs, quiet_tail_secs
                if not buf_chunks or speech_secs < 1:
                    buf_chunks = []
                    speech_secs = 0
                    quiet_tail_secs = 0
                    return
                pcm_blob = b"".join(buf_chunks)
                chunk_origin_ms = buf_start_ms
                buf_chunks = []
                speech_secs = 0
                quiet_tail_secs = 0

                st_obj = _get_store()
                if st_obj is None:
                    return
                wav_bytes = _build_wav_bytes_16k(pcm_blob)
                base_url = str(getattr(rt.config.stt, "base_url", "") or "http://127.0.0.1:8000")
                model_name = str(getattr(rt.config.stt, "model", "") or "Systran/faster-whisper-large-v3")
                forced_lang = str(getattr(rt.config.stt, "language", "") or "")
                api_key = str(getattr(rt.config.stt, "api_key", "") or "")

                try:
                    loop = asyncio.get_running_loop()
                    resp = await loop.run_in_executor(
                        None,
                        lambda: _post_whisper_verbose_json(
                            base_url=base_url,
                            model=model_name,
                            wav_bytes=wav_bytes,
                            language=forced_lang,
                            api_key=api_key,
                        ),
                    )
                    if not isinstance(resp, dict):
                        return
                    det_lang = str(resp.get("language") or forced_lang or "").strip()
                    raw_segs = resp.get("segments")
                    anchored: list[dict[str, Any]] = []
                    if isinstance(raw_segs, list) and raw_segs:
                        for seg in raw_segs:
                            if not isinstance(seg, dict):
                                continue
                            txt = str(seg.get("text") or "").strip()
                            if not txt:
                                continue
                            s_off = max(0, int(round(float(seg.get("start") or 0.0) * 1000)))
                            e_off = max(s_off + 400, int(round(float(seg.get("end") or (s_off / 1000.0 + 1.0)) * 1000)))
                            anchored.append({
                                "start_ms": chunk_origin_ms + s_off,
                                "end_ms": chunk_origin_ms + e_off,
                                "language": det_lang,
                                "text": txt,
                            })
                    elif isinstance(resp.get("text"), str) and resp["text"].strip():
                        dur_ms = int(len(pcm_blob) / 32)
                        anchored.append({
                            "start_ms": chunk_origin_ms,
                            "end_ms": chunk_origin_ms + max(1000, dur_ms),
                            "language": det_lang,
                            "text": resp["text"].strip(),
                        })
                    if anchored:
                        await loop.run_in_executor(
                            None,
                            lambda: st_obj.add_transcript_segments(
                                cid,
                                anchored,
                                source="continuous",
                                default_language=det_lang,
                            ),
                        )
                except Exception as exc:
                    LOG.debug("Interview continuous STT chunk failed cam=%s: %s", cid, exc)

            try:
                in_args = (
                    ["-f", "flv", "-i", "pipe:0"]
                    if a_sub is not None
                    else ["-rtsp_transport", "tcp", "-i", stream_url]
                )
                proc = await asyncio.create_subprocess_exec(
                    rt.config.ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error",
                    *in_args,
                    "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
                    stdin=asyncio.subprocess.PIPE if a_sub is not None else asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                assert proc.stdout is not None
                if a_sub is not None and proc.stdin is not None:
                    feeder = asyncio.create_task(a_sub.feed(proc.stdin))

                while True:
                    cur_room = enabled_rooms_cache.get(cid)
                    if not cur_room or not cur_room.get("continuous_stt") or not port._camera_active(cam):
                        await _flush_speech_buffer()
                        break
                    try:
                        pcm = await asyncio.wait_for(proc.stdout.readexactly(pcm_1s_bytes), timeout=25.0)
                    except (asyncio.IncompleteReadError, TimeoutError):
                        await _flush_speech_buffer()
                        break

                    slice_start_ms = iv_lib.now_ms() - 1000
                    rms = _pcm_rms_s16le(pcm)
                    is_speech = rms >= rms_floor

                    if not buf_chunks:
                        if not is_speech:
                            preroll = (slice_start_ms, pcm)
                            continue
                        if preroll is not None and slice_start_ms - preroll[0] <= 2500:
                            buf_start_ms = preroll[0]
                            buf_chunks.append(preroll[1])
                        else:
                            buf_start_ms = slice_start_ms
                        preroll = None

                    buf_chunks.append(pcm)
                    if is_speech:
                        speech_secs += 1
                        quiet_tail_secs = 0
                    else:
                        quiet_tail_secs += 1

                    total_secs = len(buf_chunks)
                    if total_secs >= 60 or (total_secs >= 12 and speech_secs >= 1 and quiet_tail_secs >= 3):
                        await _flush_speech_buffer()
            except asyncio.CancelledError:
                with contextlib.suppress(Exception):
                    await _flush_speech_buffer()
                raise
            except Exception as exc:
                LOG.debug("Interview continuous STT loop error cam=%s: %s", cid, exc)
            finally:
                if a_sub is not None:
                    a_sub.close()
                if feeder is not None:
                    feeder.cancel()
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        await feeder
                await aiport_flv.terminate_process(proc)

    async def _interview_supervisor_loop(rt: Any) -> None:
        rec_tasks: dict[str, asyncio.Task[None]] = {}
        stt_tasks: dict[str, asyncio.Task[None]] = {}
        try:
            while True:
                st_obj = _get_store()
                if st_obj is not None:
                    try:
                        loop = asyncio.get_running_loop()
                        rooms = await loop.run_in_executor(None, lambda: st_obj.list_rooms(enabled_only=True))
                        enabled_rooms_cache.clear()
                        for r in rooms:
                            enabled_rooms_cache[iv_lib.normalize_camera_id(str(r["camera_id"]))] = r
                    except Exception as exc:
                        LOG.debug("Interview room refresh failed: %s", exc)

                live_cams: dict[str, tuple[Any, Any]] = {}
                for port in _all_aiports():
                    for raw_cid, cam in list((getattr(port, "_cameras", None) or {}).items()):
                        if port._camera_active(cam):
                            live_cams[iv_lib.normalize_camera_id(str(raw_cid))] = (port, cam)

                for cid in list(rec_tasks):
                    t = rec_tasks[cid]
                    room = enabled_rooms_cache.get(cid)
                    if t.done() or not room or not room.get("continuous_record") or cid not in live_cams:
                        if not t.done():
                            t.cancel()
                            with contextlib.suppress(Exception, asyncio.CancelledError):
                                await t
                        rec_tasks.pop(cid, None)

                for cid in list(stt_tasks):
                    t = stt_tasks[cid]
                    room = enabled_rooms_cache.get(cid)
                    if t.done() or not room or not room.get("continuous_stt") or cid not in live_cams:
                        if not t.done():
                            t.cancel()
                            with contextlib.suppress(Exception, asyncio.CancelledError):
                                await t
                        stt_tasks.pop(cid, None)

                for cid, room in list(enabled_rooms_cache.items()):
                    if cid not in live_cams:
                        continue
                    port, cam = live_cams[cid]
                    if room.get("continuous_record") and cid not in rec_tasks:
                        LOG.info("Starting consented Interview Room lossless MP4 recorder for cam=%s (%s)", cid, room.get("room_name"))
                        rec_tasks[cid] = asyncio.create_task(
                            _record_camera_mp4_loop(rt, port, cam, cid),
                            name=f"interview-rec-{cid}",
                        )
                    if room.get("continuous_stt") and cid not in stt_tasks:
                        LOG.info("Starting consented Interview Room continuous Whisper Large-v3 STT for cam=%s (%s)", cid, room.get("room_name"))
                        stt_tasks[cid] = asyncio.create_task(
                            _continuous_camera_stt_loop(rt, port, cam, cid),
                            name=f"interview-stt-{cid}",
                        )

                await asyncio.sleep(8.0)
        except asyncio.CancelledError:
            all_tasks = [*rec_tasks.values(), *stt_tasks.values()]
            for t in all_tasks:
                t.cancel()
            if all_tasks:
                await asyncio.gather(*all_tasks, return_exceptions=True)
            raise

    prev_start = app.KeystoneRuntime.start
    prev_stop = app.KeystoneRuntime.stop

    async def _interview_runtime_start(self: Any) -> None:
        active_runtime_box.clear()
        active_runtime_box.append(self)
        await prev_start(self)
        self._interview_supervisor_task = asyncio.create_task(
            _interview_supervisor_loop(self),
            name="keystone-interview-supervisor",
        )

    async def _interview_runtime_stop(self: Any) -> None:
        sup = getattr(self, "_interview_supervisor_task", None)
        self._interview_supervisor_task = None
        if sup is not None:
            sup.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await sup
        active_runtime_box.clear()
        await prev_stop(self)

    app.KeystoneRuntime.start = _interview_runtime_start
    app.KeystoneRuntime.stop = _interview_runtime_stop
    app.KeystoneRuntime._interview_capture_patched = True


def _apply_gpu_patches() -> None:
    _register_flagship_models()
    _register_inprocess_multi_aiports()
    _register_interview_room_capture()
    if not _cuda_enabled():
        return

    from keystone import ort_runtime
    from keystone.config import AccelerationConfig
    from keystone.ort_runtime import create_onnx_session, guard_session

    cuda_accel = AccelerationConfig(enabled=True, provider="cuda")
    cuda_ep_opts = {
        "arena_extend_strategy": "kSameAsRequested",
        "cudnn_conv_algo_search": "HEURISTIC",
        "cudnn_conv_use_max_workspace": "0",
    }

    # 0. Silence benign ORT C++ ScatterND warnings & stop CPU worker spin-wait on CUDA sessions
    try:
        import onnxruntime as ort

        if hasattr(ort, "set_default_logger_severity"):
            ort.set_default_logger_severity(3)

        orig_make_session_options = ort_runtime._make_session_options

        def _cuda_quiet_session_options(
            ort_mod: Any, threads: int, *, allow_spinning: bool = False
        ) -> Any:
            opts = orig_make_session_options(ort_mod, threads, allow_spinning=False)
            try:
                opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
            except Exception:
                pass
            return opts

        ort_runtime._make_session_options = _cuda_quiet_session_options
    except Exception as exc:
        LOG.warning("ORT session-options spin patch skipped: %s", exc)

    # 1. NVIDIA NVDEC hardware video decode for AI Port camera streams
    try:
        from keystone import aiport, hw_probe

        orig_probe_video_decode = hw_probe.probe_video_decode

        def _patched_probe_video_decode(
            ffmpeg_path: str, mode: str, device: str
        ) -> tuple[str | None, str | None]:
            if mode in {"auto", "cuda"} and _probe_cuda_nvdec(ffmpeg_path):
                return "cuda", None
            return orig_probe_video_decode(ffmpeg_path, mode, device)

        hw_probe.probe_video_decode = _patched_probe_video_decode
        aiport.probe_video_decode = _patched_probe_video_decode

        orig_build_args = aiport.build_analyzer_ffmpeg_args

        def _patched_build_analyzer_ffmpeg_args(
            *, hwaccel_backend: str | None = None, **kwargs: Any
        ) -> list[str]:
            if hwaccel_backend == "cuda":
                args = list(orig_build_args(hwaccel_backend=None, **kwargs))
                try:
                    in_idx = args.index("-i")
                except ValueError:
                    in_idx = args.index("error") + 1 if "error" in args else 1
                # Hardware decode needs at most 2 decoder threads even on 4K streams
                for i in range(max(0, in_idx - 1)):
                    if args[i] == "-threads":
                        args[i + 1] = "2"
                        break
                return [*args[:in_idx], "-hwaccel", "cuda", *args[in_idx:]]
            return orig_build_args(hwaccel_backend=hwaccel_backend, **kwargs)

        aiport.build_analyzer_ffmpeg_args = _patched_build_analyzer_ffmpeg_args
    except Exception as exc:
        LOG.warning("NVDEC patch skipped: %s", exc)

    # 2. D-FINE Package Detector -> CUDAExecutionProvider
    try:
        from keystone import aiport_package

        def _dfine_cuda_session(self: Any, path: Path) -> Any:
            if self._session_factory is not None:
                return self._session_factory(path)
            if getattr(self, "quantization", "") == "int8":
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.threads
                opts.inter_op_num_threads = 1
                opts.log_severity_level = 3
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                has_cuda = "CUDAExecutionProvider" in (ort.get_available_providers() or ())
                provs = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if has_cuda
                    else ["CPUExecutionProvider"]
                )
                prov_opts = [dict(cuda_ep_opts), {}] if has_cuda else [{}]
                sess = ort.InferenceSession(
                    str(path), sess_options=opts, providers=provs, provider_options=prov_opts
                )
                act = (sess.get_providers() or ["CPUExecutionProvider"])[0]
                if act == "CUDAExecutionProvider":
                    sess.disable_fallback()
                return guard_session(sess, label="aiport:package", provider=act)
            sess, _ = create_onnx_session(
                path,
                threads=self.threads,
                acceleration=cuda_accel,
                allow_openvino=False,
                allow_cuda=True,
                allow_spinning=False,
                label="aiport:package",
            )
            return sess

        aiport_package.DFinePackageDetector._create_session = _dfine_cuda_session
    except Exception as exc:
        LOG.warning("D-FINE CUDA patch skipped: %s", exc)

    # 3. Real-ESRGAN x4v3 Plate/Object 4x Super-Resolution -> enabled & CUDAExecutionProvider
    try:
        from keystone import enhancer

        orig_enh_init = enhancer.FaceEnhancer.__init__

        def _patched_enh_init(self: Any, config: Any, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("plate_sr", True)
            orig_enh_init(self, config, *args, **kwargs)

        def _patched_load_plate_sr_locked(self: Any, *, allow_openvino: bool) -> None:
            path = enhancer.ensure_enhance_model(
                enhancer.PLATE_SR_X4,
                self.model_dir / enhancer.PLATE_SR_X4.name,
                auto_download=bool(self.config.auto_download),
            )
            self._sr_session, _ = create_onnx_session(
                path,
                threads=self.config.threads,
                acceleration=self.acceleration or cuda_accel,
                allow_openvino=allow_openvino,
                allow_cuda=True,
                allow_spinning=False,
                label="enhance:realesr-general-x4v3",
            )
            self.loads += 1

        enhancer.FaceEnhancer.__init__ = _patched_enh_init
        enhancer.FaceEnhancer._load_plate_sr_locked = _patched_load_plate_sr_locked

        orig_prepare_sync = enhancer.FaceEnhancer.prepare_sync

        def _patched_prepare_sync(self: Any) -> None:
            orig_prepare_sync(self)
            if getattr(self, "plate_sr", False) and getattr(self, "_sr_session", None) is None:
                with self._lock:
                    if self._sr_session is None:
                        self._load_plate_sr_locked(allow_openvino=False)

        enhancer.FaceEnhancer.prepare_sync = _patched_prepare_sync
    except Exception as exc:
        LOG.warning("Enhancer plate SR CUDA patch skipped: %s", exc)

    # 4. Silero VAD & YAMNet Audio Alarms -> CUDAExecutionProvider
    try:
        from keystone import aiport_audio

        def _silero_cuda_session(self: Any, path: Path) -> Any:
            if self._session_factory is not None:
                return self._session_factory(path)
            sess, _ = create_onnx_session(
                path,
                threads=self.threads,
                acceleration=cuda_accel,
                allow_openvino=False,
                allow_cuda=True,
                allow_spinning=False,
                label="aiport:vad",
            )
            return sess

        def _yamnet_cuda_session(self: Any, path: Path) -> Any:
            if self._session_factory is not None:
                return self._session_factory(path)
            sess, _ = create_onnx_session(
                path,
                threads=self.threads,
                acceleration=cuda_accel,
                allow_openvino=False,
                allow_cuda=True,
                allow_spinning=False,
                label="aiport:yamnet",
            )
            return sess

        aiport_audio.SileroVadDetector._create_session = _silero_cuda_session
        aiport_audio.YamnetAudioClassifier._create_session = _yamnet_cuda_session
    except Exception as exc:
        LOG.warning("Audio CUDA patch skipped: %s", exc)

    # 5. Whisper STT FP32 Decoder -> CUDAExecutionProvider
    try:
        from keystone import stt

        def _whisper_cuda_decoder(self: Any, path: Path, threads: int) -> Any:
            use_cuda = bool(self.config.cuda_encoder and self.quantization == "fp32")
            sess, _ = create_onnx_session(
                path,
                threads=threads,
                acceleration=self.acceleration,
                allow_openvino=False,
                allow_cuda=use_cuda,
                allow_spinning=False,
                label=f"stt:{self.model}:decoder",
            )
            return sess

        stt.WhisperOnnxTranscriber._load_cpu_decoder = _whisper_cuda_decoder
    except Exception as exc:
        LOG.warning("Whisper decoder CUDA patch skipped: %s", exc)


try:
    _apply_gpu_patches()
except Exception as _patch_exc:
    LOG.warning("Keystone GPU patch initialization error: %s", _patch_exc)
