# Build & Scaling Guide (`BUILD_README.md`)

Step-by-step instructions to:
1. **Track A:** Rebuild this exact Arch / Omarchy Docker + CUDA + Flagship Models + `tty8` + Power-Button server from scratch.
2. **Track B:** Install the **1600W PSU + RTX 5070 (`PCI_E1`) + RTX 4060 (`PCI_E3`)** dual-GPU upgrade.
3. **Track C:** Scale **multiple `$300` RTX 4060 cards** to **30 – 70+ cameras** using extra Virtual AI Port instances.
4. **Track D:** Build a dedicated **Power-Pull-Proof Read-Only `EROFS` + `OpenZFS` + `ECC RAM-Disk` Appliance** from scratch.

---

## Track A: Rebuilding This Keystone CUDA Host From Scratch

### Step 1: Host Drivers, Headless Boot & NVIDIA CDI Setup
```bash
# 1. Ensure NVIDIA open driver, container toolkit, and PyYAML (needed by nvdriver-cdi-patch) are installed
sudo pacman -S --needed nvidia-container-toolkit python-yaml docker docker-compose ufw

# 2. Configure Docker's NVIDIA runtime & enable persistence/CDI services
sudo nvidia-ctk runtime configure --runtime=docker
sudo mkdir -p /var/run/cdi
sudo nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml
[[ -x /usr/local/sbin/nvdriver-cdi-patch && -d /sys/module/nvidia_rs ]] && \
  sudo /usr/local/sbin/nvdriver-cdi-patch /var/run/cdi/nvidia.yaml

sudo systemctl enable --now nvidia-persistenced.service nvidia-cdi-refresh.service docker.service

# 3. Boot headless into text mode to free 100% of GUI VRAM
sudo systemctl set-default multi-user.target
```

### Step 2: Firewall Rules (UFW — Scoped to Your UniFi Protect Console IP, e.g. `192.168.1.1`)
```bash
sudo ufw allow from 192.168.1.1 to any port 8080 proto tcp comment 'Keystone AI Key adoption'
sudo ufw allow from 192.168.1.1 to any port 443 proto tcp comment 'Keystone AI Port adoption'
sudo ufw allow from 192.168.1.1 to any port 5432 proto tcp comment 'Keystone pgvector search'
sudo ufw allow from 192.168.1.0/24 to any port 10001 proto udp comment 'Keystone Ubiquiti discovery'
```

### Step 3: Clone Keystone & Apply Overlay Customizations
All customizations sit cleanly alongside upstream [`seeARMS/keystone`](https://github.com/seeARMS/keystone) without modifying the upstream Docker image (`ghcr.io/seearms/keystone:latest-cuda`):
* [`host-overlay/.env.example`](./host-overlay/.env.example) → `/opt/keystone/.env` — Absolute `COMPOSE_FILE` chain (`docker-compose.yml:docker-compose.cuda.yml:docker-compose.ollama.yml:docker-compose.whisper.yml`), `KEYSTONE_CONTROLLER_IP`, pinned `KEYSTONE_DEVICE_ADVERTISE_IP=192.168.1.50` (prevents cold-boot `127.0.0.1` fallback before DHCP settles), Postgres admin password, and auto-managed GPU UUIDs.
* [`host-overlay/config.appliance.example.yaml`](./host-overlay/config.appliance.example.yaml) → `/opt/keystone/config.yaml` — Tuned for `dfine_x`, `x_fp16` package detection, `scrfd_10g` @ `1024px`, `yolox_s` LPR, `CLIP fp16` (`retroactive_processing: true`), and `stt.backend: openai` (`Systran/faster-whisper-large-v3`).
* [`host-overlay/gpu_all/sitecustomize.py`](./host-overlay/gpu_all/sitecustomize.py) → `/opt/keystone/gpu_all/sitecustomize.py` — Mounted read-only to `/usr/local/lib/python3.12/site-packages/sitecustomize.py:ro`; registers SHA-256-verified flagship `dfine_x`, `yolox_x`, `x_fp16`, `scrfd_10g`, enables `Real-ESRGAN x4v3` 4× plate SR on CUDA, offloads `D-FINE` / `Silero VAD` / `YAMNet` / `Whisper` to `CUDAExecutionProvider`, and enables thread-locked/retry-capable `ffmpeg -hwaccel cuda` NVDEC.
* [`host-overlay/docker-compose.cuda.yml`](./host-overlay/docker-compose.cuda.yml), [`host-overlay/docker-compose.ollama.yml`](./host-overlay/docker-compose.ollama.yml), [`host-overlay/docker-compose.whisper.yml`](./host-overlay/docker-compose.whisper.yml) — **Must use `runtime: nvidia` (CDI mode), NOT `gpus: all`** (see [`TROUBLESHOOTING.md`](./TROUBLESHOOTING.md) #1).

### Step 4: Pre-Download Models & Install Host Appliance Services
```bash
# 1. Install GPU autoconfig, VRAM warmup, tty8 console, and 1-second voice power-button services
sudo install -m 0755 /opt/keystone/scripts/gpu-autoconfig.py /usr/local/bin/keystone-gpu-autoconfig
sudo install -m 0755 /opt/keystone/scripts/vram-warmup.py /usr/local/bin/keystone-vram-warmup
sudo install -m 0755 /opt/keystone/scripts/keystone-console.py /usr/local/bin/keystone-console
sudo install -d -m 0755 /usr/local/lib/keystone-appliance
sudo install -m 0644 /opt/keystone/scripts/interview_report_lib.py /usr/local/lib/keystone-appliance/interview_report_lib.py
sudo install -m 0755 /opt/keystone/scripts/keystone-interview-portal.py /usr/local/bin/keystone-interview-portal
sudo install -m 0755 /opt/keystone/scripts/keystone-interview-ctl.py /usr/local/bin/keystone-interview-ctl
sudo install -m 0644 /opt/keystone/scripts/keystone-interview.service /etc/systemd/system/keystone-interview.service
sudo /opt/keystone/scripts/install-powerbtn.sh

# 2. Start Keystone stack, Interview Room Portal (:8090) & pre-pull full Whisper Large-v3 (1.55B) + Qwen3.5 VLM weights
sudo systemctl daemon-reload
sudo systemctl enable --now keystone.service keystone-console.service keystone-interview.service

curl -fsS -X POST "http://127.0.0.1:8000/v1/models/Systran%2Ffaster-whisper-large-v3"
sudo docker exec keystone-ollama ollama pull qwen3.5:9b
sudo docker exec keystone-ollama ollama pull qwen3.5:4b
```

---

## Track B: Installing the 1600W PSU + RTX 5070 + RTX 4060 Upgrade

1. **Power Off Cleanly:** Hold the case power button for **1 second** (wait for *"Power button held. System shutting down now."* and full power-off) or use `tty8` → **`3` (`Shutdown`) → `Y`**.
2. **Modular PSU Warning:** Remove **every** old PSU modular cable and use **only the cables shipped inside the new 1600W PSU box**.
3. **Motherboard Slot Placement (`MSI PRO B760-VC WIFI`):**
   * **`PCI_E1` (1st x16 slot, top):** Install **RTX 5070 (12 GB)** (`PCIe 4.0 x16` direct to CPU) + dedicated native `12V-2x6` cable clicked flush.
   * **`PCI_E3` (3rd full-length slot down):** Install **RTX 4060 (8 GB)** (`PCIe 4.0 x4` via B760) + dedicated 8-pin PCIe cable.
   * *(Skip `PCI_E2`, `PCI_E4`, `PCI_E5` — electrically `PCIe 3.0 x1`.)*
4. **Boot & Verify:**
   * Plug monitor into the RTX 5070.
   * On boot, `keystone-gpu-autoconfig` automatically regenerates `/var/run/cdi/nvidia.yaml`, pins `keystone` → **RTX 4060**, pins `keystone-ollama` + `keystone-whisper` (`float16`, `TTL=-1`) → **RTX 5070**, and unlocks `vision.provider: ollama` (`qwen3.5:9b`) in `config.yaml`!
   * In **UniFi Protect (`https://192.168.1.1`) → Settings → Intelligence → Basic Understanding**, toggle **Basic Understanding** `Off → Apply → On → Apply` so Protect sets `aiSummary: True`.

---

## Track C: Scaling Multiple `$300` RTX 4060 Cards to 30 – 70+ Cameras

UniFi Protect caps each AI Port device at **30 capacity points (`10 × 1080p` cameras)** and requires **TCP `:443`** per AI Port.

To add **+10 cameras per Virtual AI Port** across extra RTX 4060 cards:
1. Keep **1 Primary `keystone` + `keystone-postgres` + `keystone-whisper`** on GPU #0 (`192.168.1.50`). That single AI Key serves *Find Anything*, Face/Plate indexing, and Speech-to-Text for the entire NVR.
2. **Same GPU (`0 MiB` Duplicate Model VRAM — Recommended up to 20–30 Cameras per Card):**
   Enable **`2nd Virtual AI Port (+10 Cams, Shared VRAM)`** in `tty1` → **Tab 1 (`Protect`)** (or set `KEYSTONE_AIPORT2_ENABLED=true` and `KEYSTONE_AIPORT_IP=192.168.1.51` in `.env`, plus optional `KEYSTONE_INPROC_AIPORTS=192.168.1.52=keystone-aiport-3` for 3rd+ ports).
   * `gpu-autoconfig.py` automatically attaches the secondary LAN IPv4 alias (`noprefixroute` + Gratuitous ARP) on your NIC, and `sitecustomize.py` runs `AiPortService` #2..#N **inside the single `keystone` Python process** (`1x-keystone`), sharing the **exact same in-VRAM ONNX sessions** (`0 MiB` extra model VRAM — only `~94 MiB` per active NVDEC camera stream!).
   * `tty1` and `tty8` automatically display **`AI-Port[2/2 OK]`**, `[P2]` paired cameras, and unified CUDA inference totals.
3. **Multi-Card Scale-Out (Pinning AI Port #2+ to a 2nd/3rd Physical RTX 4060 Card):**
   When you add an extra physical RTX 4060 and pin `2nd AI Port Pipelines GPU UUID` to that separate card in `tty1` → **Tab 3 (`GPUs`)**, the appliance automatically sets `KEYSTONE_AIPORT2_INPROC=false` and runs `docker-compose.aiport.yml` on the second GPU card (sharing `./state/models:ro` on disk).
4. Each 8 GB RTX 4060 easily runs **20 – 25+ × 1080p cameras** sharing 1 set of VRAM models at ~35–45W.

---

## Track D: Building a New Dedicated "Abuse-Ready" Appliance Box

When building a purpose-built hardware box designed for hard power-cord pulls, zero `fsck`, read-only OS/models (`EROFS`), ECC RAM disks (`tmpfs`), isolated `OpenZFS` 8K CoW SQL storage on Enterprise PLP NVMe (`Micron 7450 PRO`), and a 5-second supercap/`LiFePO4` flush buffer:
* Follow **[`keystone-appliance-plan.md`](./keystone-appliance-plan.md)** (includes complete `mkosi.conf`, `keystone-commit`, `keystone-ram-bootstrap`, `keystone-config-compile`, USB stick auto-importer, and ZFS `recordsize=8K` commands).
* Open **[`keystone-appliance-plan.html`](./keystone-appliance-plan.html)** in any browser for the interactive Camera / VRAM / ECC RAM-Disk sizing calculator and printable bench sign-off checklist.
