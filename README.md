# UniFi Keystone Appliance (`unifi-keystone-appliance`)

Turnkey **NVIDIA CUDA + Open-Source `nvdriver` Bare-Metal Appliance Stack** for local UniFi Protect AI — featuring **100% GPU/NVDEC offload**, **14/14 permanent VRAM-resident flagship AI pipelines**, a **no-login physical `tty1` / `tty8` NOC monitor & full TUI configurator**, a **1-second neural-voice power-button shutdown daemon**, and a **power-pull-proof read-only appliance architecture**.

> [!IMPORTANT]
> **Upstream Attribution — Built on [`seeARMS/keystone`](https://github.com/seeARMS/keystone)**
>
> This project is built directly on top of the awesome **[`seeARMS/keystone`](https://github.com/seeARMS/keystone)** project (*Local AI Key & AI Port for UniFi Protect*, licensed under Apache-2.0).
> `unifi-keystone-appliance` does **not** fork or modify the upstream `ghcr.io/seearms/keystone:latest-cuda` container image; instead, it packages a bare-metal Linux appliance installer, a read-only Python runtime GPU hook (`sitecustomize.py`), multi-GPU VRAM residency automation, and physical appliance controls around upstream Keystone so `docker compose pull` upgrades remain 100% clean.

---

## Highlights — What This Appliance Stack Adds

1. **Turnkey New-Computer Bare-Metal Installer ([`appliance-installer/`](./appliance-installer/README.md))**
   * Supports **Debian 13 ("Trixie") Minimal** *(recommended)*, **Ubuntu Server 24.04 LTS**, and **Arch Linux / Omarchy**.
   * Automatically compiles and DKMS-registers the clean-room open-source Rust **`nvdriver` (`nvidia_rs.ko`)** kernel driver alongside version-pinned NVIDIA headless CUDA/NVML userspace and GSP firmware.
   * Configures Docker **NVIDIA CDI (`runtime: nvidia`)** with automatic dynamic device-node patching (`/dev/nvidia-uvm`).
   * Pre-downloads and **SHA-256 verifies all 15 GPU AI models** during installation so the box runs 100% offline on your LAN.
   * Replaces `getty@tty1` with a no-login **`tty1` 4-Step First-Boot Setup Wizard**, live **4:3 / 16:9 responsive NOC dashboard**, and **8-Tab Interactive Configuration Center** (with optional PBKDF2-HMAC-SHA256 Admin PIN).

2. **100% GPU Offload & Flagship Model Upgrade via Read-Only `sitecustomize.py`**
   * Keeps `ghcr.io/seearms/keystone:latest-cuda` untouched via a `:ro` bind-mounted `sitecustomize.py`.
   * Offloads multi-camera H.264/HEVC decoding to **NVIDIA NVDEC (`ffmpeg -hwaccel cuda`)** with serialized cold-boot probing and automatic retry.
   * Offloads `D-FINE`, `Silero VAD`, `YAMNet`, `Real-ESRGAN x4v3` (4× license-plate & face super-resolution), and `Whisper` ONNX to `CUDAExecutionProvider` (`0` CPU inferences).
   * Registers SHA-256-pinned flagship accuracy models:
     * **Primary Smart Detector:** `dfine_x` (`D-FINE-X Obj2COCO FP16`, `62.9M` params, **`59.3%` COCO mAP** — `+9.6` mAP higher and lower VRAM than `YOLOX-L`) + `yolox_x` (`99M`).
     * **Package Detector:** `x_fp16` (`D-FINE-X Obj365 FP16`, `62.9M` params, **`49.5%+` Objects365 AP**).
     * **Face Detector:** `scrfd_10g` @ `1024×1024` (`InsightFace buffalo_l`, **`83.1%` WIDERFace Hard**) + `ArcFace w600k_r50`.

3. **Smart Single/Dual-GPU Autoconfig & 100% Resident VRAM (`0` Cold-Load Delay)**
   * `gpu-autoconfig.py` detects installed NVIDIA GPUs on every boot/reload and automatically partitions workloads:
     * **Single 8 GB GPU (e.g., RTX 4060):** Runs all real-time camera vision pipelines + NVDEC + Speech-to-Text on one card (~35–45W).
     * **Dual GPU (e.g., RTX 5070 12 GB + RTX 4060 8 GB) or Single 16 GB+ GPU:** Dedicates the 8 GB card to 24/7 real-time camera detection/NVDEC and dedicates the 12 GB+ card to **permanent-VRAM `Ollama qwen3.5:9b` Vision-LLM captions** + **full `1.55B` `faster-whisper-large-v3` (FP16, 100 languages)**.
   * `vram-warmup.py` pre-warms `Ollama`, `Whisper` (including Blackwell `sm_120` CUDA PTX JIT compilation), `GFPGAN v1.4`, `Real-ESRGAN x4v3`, and `CLIP ViT-L/14 FP16` at startup (`TTL = -1` / `keep_alive = -1m`) so every model stays permanently resident in GPU VRAM.

4. **Physical Headless Appliance UX (`tty1` / `tty8` Consoles + 1-Second Neural Voice Power Button)**
   * Boots into `multi-user.target` (`0 MiB` wasted GUI/compositor VRAM).
   * **Responsive NOC Console:** Automatically adapts layout across **4:3 (`80×25`..`160×60`)**, **16:9 (`120×34`..`320×90`)**, and ultrawide monitors — displaying CPU/RAM, per-GPU compute/VRAM/PCIe link width (with automatic `PCIe x1` slot-misplacement warnings), all AI pipeline run counts, and per-camera stream lag.
   * **1-Second Voice Power Button (`keystone-powerbtn.service`):** Holding the PC's physical front-panel power button for `1.0s` flashes a shutdown banner, plays alert chimes + an offline **`Kokoro-82M` neural voice announcement** (*"Power button held. System shutting down now."*) across HDMI/DP, analog audio, and the motherboard `pcspkr` piezo buzzer, and executes a clean `systemctl poweroff`.

5. **Abuse-Ready / Power-Pull-Proof Dedicated Box Blueprint**
   * Complete architecture and build scripts in **[`keystone-appliance-plan.md`](./keystone-appliance-plan.md)** and interactive offline sizing calculator **[`keystone-appliance-plan.html`](./keystone-appliance-plan.html)**: A/B immutable `EROFS` OS & model partitions, `ECC tmpfs` RAM overlays/logs (`0` `fsck` on boot), isolated `OpenZFS` (`recordsize=8K`) PostgreSQL storage on PLP NVMe, and a `<1.5s` 5-second supercapacitor / `LiFePO4` UPS flush daemon.

6. **Apple × UniFi OS Web Console, Conversation Browser & Report Studio (`:8090`)**
   * **Adaptive Apple Light & UniFi OS Dark App Shell (`/monitor`, `/timeline`, `/daily`, `/adhoc`, `/system`, `/config`, `/wizard`):** Manage a headless appliance 100% from any laptop, iPad, or iPhone on your LAN (`http://<server-ip>:8090`, 100% offline zero-CDN design system) — featuring a 5-destination UniFi OS left icon rail (collapsing into a frosted iOS bottom tab bar on `<768px`), **`⌘K` Global Spotlight Search** across all dates/rooms, an interactive **SVG Cubic-Bezier UniFi Protect AI Topology Map**, circular **UniFi Blue GPU/CPU/NVMe Ring Gauges** & multi-process segmented VRAM bars, a docked **Camera Inspector** drawer, a distraction-free **4-Step Onboarding Wizard**, and a **2-Column UniFi OS Settings** layout (`Simple | Pro` progressive disclosure, Staff/Viewer vs. Admin role passcodes, browser `.tar.zst` Protect pairing backup/restore, `Legal Hold` report protection, and `RESET`-confirmed **Factory Default Reset**).
   * **Zero Duplicate Video Storage, Zero Extra Video Processes:** Video remains on your UniFi Protect DVR. Whenever Keystone produces a speech transcript (auto-detecting any of **100+ spoken languages** via `faster-whisper-large-v3`) or visual action/face observation on any camera, `sitecustomize.py` passively writes a full untruncated copy into `state/interview/interview_room.sqlite3`.
   * **Hierarchical English `15-Minute` → `1-Hour` Summaries:** Every 15 minutes (`:00`, `:15`, `:30`, `:45`), active camera transcripts (whatever language was spoken) and actions are summarized into **English** via local **`Ollama qwen3.5:9b`** (`summaries_15m`); every hour (`:00`), `summaries_1h` is synthesized **directly from that hour's 15-minute summaries**.
   * **Interactive Per-Camera 3-Level Zoom Timeline & Print Preview Studio (`/timeline` + `keystone-interview-ctl`):** Shows each camera as a **24-Hour Timeline** at **Hourly** summary zoom — click/Ctrl+scroll in once for **15-Minute** summaries, and zoom in further for the **Raw Verbatim Script** (plus Daily Digests & Official Participant Copy `.ZIP` packages with `SHA256SUMS.txt` and per-participant signature blocks).

7. **MediaMTX Zero-Copy Video Stream Hub & Configurable Multi-Protocol Re-Publisher ([`bluenviron/mediamtx`](https://github.com/bluenviron/mediamtx))**
   * **Single Upstream Pull → GPU AI + Re-Published Feeds:** `keystone-mediamtx.service` (`docker.io/bluenviron/mediamtx:1-ffmpeg`) pulls each paired UniFi Protect (`:7447` RTSP / `:7441` RTSPS) or ONVIF camera stream **once** and splits it with **zero CPU/GPU transcoding** to both **Keystone's NVIDIA NVDEC AI pipeline** (with automatic direct-to-Protect fail-safe fallback if MediaMTX is stopped) and **clean re-published video endpoints**.
   * **Configurable in `:8090` Web UI (`Settings → Video Relay (MediaMTX)` & Camera Inspector):**
     * **Local Multi-Protocol Endpoints:** Per-camera customizable path slugs (`rtsp://<appliance-ip>:8554/<slug>`, WebRTC/WHEP `:8889`, Low-Latency HLS `:8892`, RTMP `:1935`, SRT `:8890`) with 1-click **Live WebRTC Video Preview** right inside the Camera Inspector drawer and optional LAN reader username/password protection (never exposing Protect's internal `:7447` tokens).
     * **Outbound Push Forwarding:** Global URL template (`rtsp://.../{stream}`, `rtmp://.../{slug}`, `srt://...`, `whip://...`) and per-camera custom outbound push destinations applied live with **`0s` AI downtime**.

---

## System Architecture

```mermaid
flowchart LR
    subgraph LAN["Local UniFi Protect VLAN"]
        UFP["UniFi Protect Console<br/>(UDM-Pro / UNVR / CloudKey+)"]
        CAMS["Paired Protect & ONVIF Cameras<br/>(10x 1080p per Virtual AI Port)"]
    end

    subgraph BOX["Keystone NVIDIA CUDA Appliance (Headless multi-user.target)"]
        DRV["Open-Source Rust nvdriver (nvidia_rs.ko)<br/>+ Docker NVIDIA CDI (runtime: nvidia)"]
        TTY["Physical Monitor (tty1 Configurator / tty8 Kiosk)<br/>+ 1.0s Kokoro-82M Voice Power Button"]

        subgraph GPU_VISION["Vision GPU (e.g. RTX 4060 8 GB)"]
            KS["keystone (:latest-cuda + sitecustomize.py:ro)<br/>Virtual AI Key (:8080) + Virtual AI Port (:443)<br/>NVDEC + D-FINE-X + SCRFD-10G + CLIP FP16 + LPR + Audio"]
        end

        subgraph GPU_LLM["LLM & Audio GPU (e.g. RTX 5070 12 GB, or shared 16 GB+ GPU)"]
            OL["keystone-ollama<br/>Qwen3.5:9b VLM (VRAM Resident)"]
            WH["keystone-whisper (speaches CUDA)<br/>Whisper Large-v3 1.55B FP16 (VRAM Resident)"]
        end

        MTX["keystone-mediamtx (bluenviron/mediamtx)<br/>Single-Pull Zero-Copy Video Hub<br/>RTSP :8554 · WebRTC :8889 · LL-HLS :8892 · SRT :8890 + Outbound Push"]
        PG["keystone-postgres<br/>PostgreSQL + pgvector (:5432 TLS)"]
    end

    CAMS -->|"RTSP Restream"| UFP
    UFP -->|"1 RTSP/RTSPS Pull / Camera"| MTX
    MTX -->|"Loopback RTSP"| KS
    UFP <-->|"UCP4 mTLS (:8080 / :443 / WSS)"| KS
    UFP <-->|"Find Anything HNSW (:5432 TLS)"| PG
    KS -->|"Event Frame Captions"| OL
    KS -->|"100-Language STT"| WH
    KS -->|"768-d CLIP Embeddings"| PG
    DRV --- GPU_VISION
    DRV --- GPU_LLM
```

---

## Active GPU AI Pipeline Matrix (`0` CPU Fallbacks)

| Pipeline | Active GPU Model | Accuracy / Capability | Typical CUDA Latency |
| :--- | :--- | :--- | :--- |
| **Camera Video Decode** | **NVIDIA NVDEC (`ffmpeg -hwaccel cuda`)** | Hardware H.264 / HEVC decode (`10× 1080p` streams/port) | ~13% NVDEC load |
| **Smart Object Detection** | **`dfine_x` (`D-FINE-X Obj2COCO FP16`, `62.9M`)** | **`59.3%` COCO mAP** (`person`, `vehicle`, `animal`, `2.0 fps`) | `~25.9 ms` |
| **Package Detection** | **`x_fp16` (`D-FINE-X Obj365 FP16`, `62.9M`)** | **`49.5%+` Objects365 AP** + CLIP zero-shot verification | `~29.8 ms` |
| **Face Detection & Re-ID** | **`scrfd_10g` (`1024px`) + `ArcFace w600k_r50`** | **`83.1%` WIDERFace Hard** + 512-d face embeddings | `~15.6 ms` |
| **Face & Plate Enhancement** | **`GFPGAN v1.4` + `Real-ESRGAN x4v3` (4× SR)** | Restores low-res faces & distant license plates in VRAM | On event crop |
| **License Plate Recognition** | **`autolane yolox_s` + `cct_s_v2` OCR** | Fast plate localization + 10-slot beam-search plate OCR | `~4.9 ms` |
| **Semantic Search (`Find Anything`)** | **`OpenAI CLIP ViT-L/14 FP16`** | 768-d visual + text embeddings + retroactive NVR backfill | `2×` FP32 speed |
| **Smart Audio & Speech VAD** | **`Silero VAD v6` + `Google YAMNet`** | Speech, bark, glass break, siren, smoke/CO, horn, baby cry | `<0.4 ms` |
| **Speech-to-Text (`stt`)** | **`Systran/faster-whisper-large-v3` (`1.55B`)** | Full 100-language Whisper Large-v3 FP16 (incl. `en`, `yue`, `zh`) | `~1.7s` / clip |
| **Rich Event Descriptions** | **`Ollama qwen3.5:9b`** *(or `qwen3.5:4b`)* | Multi-frame visual event summaries for UniFi Protect | `~1.9s` / event |

---

## Hardware & GPU Sizing Guide

| Hardware Profile | Recommended GPUs | What Runs Resident in VRAM | Camera Capacity |
| :--- | :--- | :--- | :--- |
| **Compact No-LLM Box** | **1× RTX 4060 (8 GB)** | All 12 vision/audio ONNX pipelines + 10× NVDEC + `Whisper Large-v3-Turbo` | **10 × 1080p cams** (~35–45W GPU draw) |
| **Full Flagship Dual-GPU** | **RTX 5070 (12 GB, `PCIe x16`) + RTX 4060 (8 GB, `PCIe x4`)** | **4060:** 12 ONNX models + 10× NVDEC (`~5.1 / 8.2 GiB`)<br/>**5070:** `Qwen3.5:9b` + `Whisper Large-v3 FP16` (`~11.2 / 12.2 GiB`) | **10–20 × 1080p cams** + full LLM captions + full 1.55B Whisper |
| **Single-Card All-in-One** | **1× RTX 5060 Ti (16 GB) / RTX 5070 Ti (16 GB) / RTX 5090 (32 GB)** | All 14 pipelines (`D-FINE-X`, `CLIP FP16`, `Qwen3.5:9b`, `Whisper Large-v3`) on 1 card | **10–30+ × 1080p cams** |
| **Multi-Card NVR Scale-Out** | **1× Primary GPU + N× Secondary RTX 4060 (8 GB)** | 1 Primary AI Key + **2–3 Virtual AI Port containers per extra RTX 4060** (1 LAN IP per 10 cams) | **30 – 70+ × 1080p cams** (see [`BUILD_README.md`](./BUILD_README.md)) |

---

## Quick Start

### Option A: Turnkey Bare-Metal New-Computer Installer *(Recommended)*

Turn a fresh minimal **Debian 13 ("Trixie")**, **Ubuntu Server 24.04 LTS**, or **Arch Linux** machine with 1+ NVIDIA GPUs into a complete `tty1`-managed appliance:

```bash
git clone https://github.com/siujacky/unifi-keystone-appliance.git
cd unifi-keystone-appliance/appliance-installer

# Build the portable installer bundle (or use prebuilt dist/keystone-nvdriver-appliance.tar.zst)
./build-bundle.sh

# OR create a 100% zero-question bootable Debian 13 USB stick (installs OS + nvdriver + all 15 AI models hands-free):
sudo ./build-unattended-usb.sh --include-local-nvdriver --include-cached-models --write-usb /dev/sdX --yes

# (Manual OS option) Copy dist/keystone-nvdriver-appliance.tar.zst to your new appliance PC, extract, and install:
tar -I zstd -xf dist/keystone-nvdriver-appliance.tar.zst
cd keystone-appliance-installer
sudo ./install-appliance.sh
```

On completion, plug any monitor and keyboard directly into the box: **`tty1`** opens the **4-Step First-Boot Setup Wizard** (*Network IP → UniFi Protect Console IP & Reachability Probe / USB Identity Restore → GPU & AI Preset → Optional Admin PIN*) and transitions into the live NOC monitor + **8-Tab Configuration Center** (`[4 / C : CONFIGURE]`).

Full installer documentation: **[`appliance-installer/README.md`](./appliance-installer/README.md)**.

---

### Option B: Layer Onto an Existing [`seeARMS/keystone`](https://github.com/seeARMS/keystone) Docker Host

If you already have a Linux machine with Docker, `nvidia-container-toolkit` (CDI mode `/var/run/cdi/nvidia.yaml`), and a clone of [`seeARMS/keystone`](https://github.com/seeARMS/keystone):

1. Clone upstream Keystone and copy the overlay files from [`host-overlay/`](./host-overlay/):
   ```bash
   git clone https://github.com/seeARMS/keystone.git /opt/keystone
   cp -r host-overlay/gpu_all host-overlay/scripts host-overlay/sounds /opt/keystone/
   cp host-overlay/docker-compose.*.yml /opt/keystone/
   cp host-overlay/.env.example /opt/keystone/.env
   cp host-overlay/config.appliance.example.yaml /opt/keystone/config.yaml
   ```
2. Edit `/opt/keystone/.env` and `/opt/keystone/config.yaml` with your UniFi Protect Console IP (e.g. `192.168.1.1`), host LAN IP (e.g. `192.168.1.50`), and a random `KEYSTONE_PG_ADMIN_PASSWORD`.
3. Install the host autoconfig, VRAM warmup, locked `tty8` kiosk console, and 1-second voice power-button services — full step-by-step instructions in **[`BUILD_README.md`](./BUILD_README.md)**.

---

## Repository Structure & Documentation

| Path | Description |
| :--- | :--- |
| **[`appliance-installer/`](./appliance-installer/README.md)** | Turnkey bare-metal installer (`install-appliance.sh`, `build-bundle.sh`, `nvdriver` + DKMS + CDI scripts, `tty1` Setup Wizard & 8-tab TUI Configurator, preflight/unit tests) |
| **[`host-overlay/`](./host-overlay/)** | Sanitized drop-in overlay (`gpu_all/sitecustomize.py`, `scripts/*`, `sounds/*`, `docker-compose.{cuda,ollama,whisper}.yml`, `.env.example`, `config.appliance.example.yaml`) for existing [`seeARMS/keystone`](https://github.com/seeARMS/keystone) hosts |
| **[`BUILD_README.md`](./BUILD_README.md)** | Manual host build guide, dual-GPU hardware placement notes, & scaling multiple RTX 4060s to 30–70+ cameras |
| **[`TROUBLESHOOTING.md`](./TROUBLESHOOTING.md)** | Symptom → root cause → exact fix runbook (`nvidia_rs` CDI `10:263`, Protect 7.4 `Basic Understanding` toggle quirk, cold-boot DHCP race, NVDEC retry, & `11 KB` mTLS identity backup/restore) |
| **[`keystone-appliance-plan.md`](./keystone-appliance-plan.md)** | Full engineering blueprint for a power-pull-proof Read-Only `EROFS` + `ECC tmpfs` + `OpenZFS` + `5s UPS` appliance |
| **[`keystone-appliance-plan.html`](./keystone-appliance-plan.html)** | Zero-dependency offline interactive HTML manual with live Camera / GPU VRAM / ECC RAM-Disk sizing calculator |

---

## Security & Zero-Key-Leak Design

* **100% Local Inference:** No video frames, face embeddings, license plates, audio clips, or transcripts ever leave your local network.
* **No Secrets or Weights in Git:** Live `.env` files, `config.yaml`, mutual-TLS adoption keys (`state/device.key`, `state/aiport/device.key`, `device-state.json`), PostgreSQL data (`pgdata/`), and cached model weights are strictly excluded via [`.gitignore`](./.gitignore).
* **Portable `11 KB` Protect Identity Backup:** Your entire UniFi Protect AI Key + AI Port pairing state is ~11 KB of mutual-TLS certificates and state JSON — easily backed up or migrated to a new appliance via USB stick directly from `tty1` Tab 7 (`USB/Reset`).
* **Console-Scoped Firewall & Optional `tty1` PIN:** UFW rules restrict `:8080`, `:443`, and `:5432` strictly to your UniFi Protect Console IP, and physical `tty1` configuration/power actions support an optional PBKDF2-HMAC-SHA256 (`200,000`-iteration) 4–8 digit Admin PIN.

---

## Credits, Upstream Acknowledgments & License

* **Core UniFi Protect AI Key & AI Port Engine:** **[`seeARMS/keystone`](https://github.com/seeARMS/keystone)** by the Keystone Contributors (Apache License 2.0) — which also includes portions adapted from [`Olli0103/unifi-protect-local-ai`](https://github.com/Olli0103/unifi-protect-local-ai) (Apache License 2.0). Huge thanks to **seeARMS** and all Keystone contributors for building Keystone!
* **Open-Source Rust NVIDIA Kernel Driver:** **[`nvdriver` (`nvidia_rs.ko`)](https://github.com/omacom-io/nvdriver)**.
* **Open-Weight AI Models & Runtimes *(downloaded directly from upstream sources at install/runtime and SHA-256 verified; no weights are redistributed in this repo)*:**
  * [`Peterande/D-FINE`](https://github.com/Peterande/D-FINE) (`ustc-community` / `onnx-community` Obj2COCO & Objects365 FP16 ONNX)
  * [`Megvii-BaseDetection/YOLOX`](https://github.com/Megvii-BaseDetection/YOLOX) & `autolane` ALPR + `CCT-S v2` OCR
  * [`deepinsight/insightface`](https://github.com/deepinsight/insightface) (`SCRFD-10G` & `ArcFace`)
  * [`TencentARC/GFPGAN`](https://github.com/TencentARC/GFPGAN) & [`xinntao/Real-ESRGAN`](https://github.com/xinntao/Real-ESRGAN)
  * [`openai/CLIP`](https://github.com/openai/CLIP) (`Xenova/clip-vit-large-patch14` FP16 ONNX)
  * [`snakers4/silero-vad`](https://github.com/snakers4/silero-vad) & Google `YAMNet`
  * [`SYSTRAN/faster-whisper`](https://github.com/SYSTRAN/faster-whisper) & [`speaches-ai/speaches`](https://github.com/speaches-ai/speaches) (`Kokoro-82M` TTS & CUDA Whisper server)
  * [`ollama/ollama`](https://github.com/ollama/ollama) & [`QwenLM/Qwen3.5`](https://github.com/QwenLM)
  * [`bluenviron/mediamtx`](https://github.com/bluenviron/mediamtx) (Zero-copy multi-protocol RTSP / WebRTC / LL-HLS / RTMP / SRT video stream hub & forwarder)
* **License:** Licensed under the **[Apache License, Version 2.0](./LICENSE)**.
* **Disclaimer:** This project is unofficial and is **not** affiliated with, endorsed by, or sponsored by Ubiquiti Inc. "UniFi" and "UniFi Protect" are trademarks of Ubiquiti Inc. No proprietary Ubiquiti firmware, binaries, or model weights are included in this repository.
