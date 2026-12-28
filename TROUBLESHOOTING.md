# Troubleshooting & "How To Fix" Runbook (`TROUBLESHOOTING.md`)

Fast symptom → root-cause → exact fix reference for common edge cases on Keystone CUDA / `nvdriver` appliances.

---

## 1. Models Fall Back to CPU (`CUDA failure 999` / `cuInit(0) failed` / `ENXIO` on `/dev/nvidia-uvm`)

* **Symptom:** `tty8` shows `CPU-FALLBK` or `CPU ONNX`, or `docker logs keystone` shows `CUDA failure 999: unknown error`.
* **Root Cause:** Under the open-source Rust NVIDIA kernel driver (`nvidia_rs 0.4.0`), `/dev/nvidia-uvm` is allocated on a dynamic `misc` device major:minor (e.g. **`10:263`**) instead of legacy `237:0`. Docker's legacy `gpus: all` flag (`nvidia-container-cli`) hardcodes `237:0` and breaks CUDA inside containers. All GPU services **must** use **`runtime: nvidia` (CDI mode)** with an up-to-date `/var/run/cdi/nvidia.yaml`.
* **Exact Fix:**
  ```bash
  sudo systemctl start nvidia-cdi-refresh.service
  sudo systemctl reload keystone.service
  ```
  *(Verify `python-yaml` is installed so `/usr/local/sbin/nvdriver-cdi-patch /var/run/cdi/nvidia.yaml` succeeds.)*

---

## 2. Speech-to-Text Transcripts or `AI Summary` Captions Not Showing in UniFi Protect

* **Symptom:** `keystone-whisper` (`Whisper[UP]`) or `keystone-ollama` (`Ollama[UP]`) is healthy, `tty8` shows `0` errors, yet UniFi Protect shows no transcripts or no written event summaries.
* **Root Cause:** Known **UniFi Protect `7.4.x` UI bug**: **Settings → Intelligence → Basic Understanding** can show **On (All)** in the UI while keeping `enableSTT: false` or `aiSummary: false` internally.
* **Diagnose:**
  ```bash
  curl -fsS http://127.0.0.1:8088/api/status | python3 -c 'import sys,json; s=json.load(sys.stdin); print(s["control"]["protectAiSettings"])'
  ```
  Check that `'stt': True` (and `'aiSummary': True` once `vision.provider: ollama` is enabled on the RTX 5070).
* **Exact Fix:**
  In **UniFi Protect (`https://192.168.1.1`) → Settings → Intelligence**:
  1. Toggle **Basic Understanding** **`Off`** → click **Apply Changes**.
  2. Toggle **Basic Understanding** **`On`** (or set to **Selected Only** and explicitly check **Speech to Text** + **AI Summary**) → click **Apply Changes**.
  *(Note: Protect only dispatches STT/captions for **new** events recorded after toggling—it does not retroactively transcribe older audio clips.)*

---

## 3. Container Fails to Start After Removing or Swapping a Graphics Card (`unknown or invalid runtime` / `GPU UUID not found`)

* **Symptom:** After removing a GPU or bench-testing a new card solo, Docker refuses to start `keystone`, `ollama`, or `whisper` due to a stale `GPU-...` UUID in `.env`.
* **Exact Fix:**
  [`host-overlay/scripts/gpu-autoconfig.py`](./host-overlay/scripts/gpu-autoconfig.py) automatically updates `.env` whenever `keystone.service` starts or reloads:
  ```bash
  sudo /usr/local/bin/keystone-gpu-autoconfig
  sudo systemctl reload keystone.service
  ```

---

## 4. `tty8` Flashes `WARN: x1 SLOT->USE PCI_E3!`

* **Symptom:** Yellow warning badge appears next to a GPU on `tty8`.
* **Root Cause:** On the **MSI PRO B760-VC WIFI (`MS-7D98`)**, slots `PCI_E2`, `PCI_E4`, and `PCI_E5` are physically full-length x16 slots, **but electrically wired as `PCIe 3.0 x1` (`~0.98 GB/s`)**.
* **Exact Fix:** Power off and place GPU #1 (RTX 5070) in **`PCI_E1`** (top slot, `PCIe 4.0 x16`) and GPU #2 (RTX 4060) in **`PCI_E3`** (3rd full-length slot down, `PCIe 4.0 x4`).

---

## 5. A Paired Camera Shows `OFFLN` on the Console

* **Symptom:** A paired camera (e.g. `AA:BB:CC:DD:EE:FF`) has `ANALYZED = 0` and `LAG = OFFLN`, and `docker logs keystone` logs `FLV relay for <MAC> interrupted (0 bytes read)`.
* **Root Cause:** That camera is physically offline/disconnected in UniFi Protect, so Protect's RTSP restream (`<PROTECT_IP>:7447`) closes immediately.
* **Exact Fix:** None needed on Keystone—Keystone retries automatically every 15–30s and begins analyzing the stream the moment the camera comes back online in UniFi Protect.

---

## 6. Whisper CUDA Out-of-Memory (`ERR > 0` on Solo 8 GB RTX 4060)

* **Symptom:** When running **without** the RTX 5070 (all 15 pipelines + 10× NVDEC + full `1.55B` `whisper-large-v3` sharing a single 8 GB RTX 4060), occasional simultaneous spikes (`GFPGAN` + `CLIP Text` + `Whisper` all active at the exact same second) can push VRAM close to `8,188 MiB`.
* **Exact Fix:**
  * **Once RTX 5070 is installed:** Resolved automatically (`keystone-gpu-autoconfig` moves Whisper + Ollama onto the 12 GB RTX 5070).
  * **If staying permanently on a single 8 GB RTX 4060:** Either keep `enhance.idle_unload_seconds: 60` + `embeddings.text_model_idle_unload_seconds: 30`, or switch `stt.model` in `config.yaml` to `Systran/faster-whisper-large-v3-turbo` (saves ~800 MiB VRAM).

---

## 7. Protect `Search-DB[WAIT]`, Header Showing `(127.0.0.1)`, or Retroactive Processing Not Running

* **Symptom:** Console shows `Search-DB[WAIT]` (or `(127.0.0.1)` in the top header), `Find Anything` stops saving new events, or historical **Retroactive Processing** is not running.
* **Root Causes:**
  1. **Cold-boot DHCP race:** Docker (`restart: always`) can start `keystone` 1–2s before the NIC acquires its LAN IPv4 (e.g. `192.168.1.50`), causing Keystone to auto-detect `advertiseIp: 127.0.0.1` unless `KEYSTONE_DEVICE_ADVERTISE_IP=192.168.1.50` is pinned in `/opt/keystone/.env`.
  2. **Retroactive backfill disabled:** `embeddings.retroactive_processing` must be `true` in `/opt/keystone/config.yaml` (along with an active `Search-DB[OK]` connection on `5432/tcp`). Note that Protect only dispatches **unindexed** historical events in batches of up to 50 and skips events already marked indexed (and does not retroactively transcribe historical audio STT).
  3. **Firewall / Postgres role sync:** Firewall blocking `<PROTECT_IP> -> TCP 5432`, `keystone-postgres` stopped, or PostgreSQL `unifi-protect` password out of sync.
* **Exact Fix:**
  ```bash
  # 1. Verify KEYSTONE_DEVICE_ADVERTISE_IP=<HOST_LAN_IP> in .env and retroactive_processing: true in config.yaml
  grep -E 'KEYSTONE_DEVICE_ADVERTISE_IP' /opt/keystone/.env
  grep -E 'retroactive_processing' /opt/keystone/config.yaml
  # 2. Verify UFW allows Protect controller IP (e.g. 192.168.1.1) -> 5432/tcp
  sudo ufw status | grep 5432
  # 3. Reload Keystone (re-advertises your LAN IP, syncs Postgres password, and starts backfill)
  sudo systemctl reload keystone.service
  ```

---

## 8. `Video Feed` Shows `[CPU SW]` Instead of `[GPU NVDEC]` After Cold Boot

* **Symptom:** Console shows `Video Feed : 10 paired cams [CPU SW]`, `Enc/Dec: 0%/0%`, and elevated camera analyzer lag (`~1,200+ ms` instead of `~70–850 ms`) even though ONNX AI models show `GPU CUDA`.
* **Root Cause:** If the startup FFmpeg `-hwaccel cuda` probe fails or times out during simultaneous 10-camera cold-boot contention, software decode is used until re-probed. [`host-overlay/gpu_all/sitecustomize.py`](./host-overlay/gpu_all/sitecustomize.py) serializes `_probe_cuda_nvdec` with `_NVDEC_LOCK`, a 15s timeout, and a 15s failure retry TTL (only `True` is cached permanently).
* **Exact Fix:**
  Press **`1` / `R` → `Y` (`Reload All Models`)** on the console, or run:
  ```bash
  sudo systemctl reload keystone.service
  ```

---

## 9. Power Button Hold or Voice Announcement Troubleshooting

* **Test audio & piezo speaker without shutting down:**
  ```bash
  python3 /opt/keystone/scripts/keystone-powerbtn.py --test-sound
  ```
* **Check which power buttons & audio cards were detected:**
  ```bash
  sudo systemctl status keystone-powerbtn.service
  aplay -l
  ```
* **If `systemd-logind` ever overwrites power-key handling after a system update:**
  Re-run `sudo /opt/keystone/scripts/install-powerbtn.sh` to restore `/etc/systemd/logind.conf.d/10-ignore-power-button.conf` (`HandlePowerKey=ignore`).

---

## 10. Backing Up & Restoring Your `11 KB` UniFi Protect Adoption Identity

Never lose your Protect pairing (avoids having to "Remove & Re-Adopt" AI Key + AI Port + re-pair 10 cameras in UniFi Protect):

```bash
# Backup (creates a ~15 KB archive of AI Key + AI Port mTLS certs, MACs, tokens & config.yaml)
sudo tar -C /opt/keystone -I zstd -cf ~/keystone-identity-backup.tar.zst \
  config.yaml .env \
  state/device.crt state/device.key state/device-state.json \
  state/controller-control.pem state/controller-control.sha256 \
  state/controller-search.pem state/controller-search.sha256 \
  state/aiport/device.crt state/aiport/device.key state/aiport/device-state.json

# Restore onto a rebuilt directory (or use tty1 Tab 7: USB/Reset)
sudo tar -C /opt/keystone -I zstd -xf ~/keystone-identity-backup.tar.zst
sudo chown -R 10001:10001 /opt/keystone/state
```

---

## 11. `Failed to start nvidia-persistenced.service` on a Fresh Debian / Ubuntu Install

* **Symptom:** Boot console shows `[FAILED] Failed to start nvidia-persistenced.service` and `lspci -nnk -d 10de:` shows `Kernel driver in use: nouveau` (or `dmesg` reports missing `nvidia/{ad102,gb202}/gsp/*-580.bin`).
* **Root Causes:**
  1. Debian/Ubuntu's default `initrd.img` loads `nouveau` (`nouveaudrmfb`) in early boot before `/` is mounted unless `nouveau` is blacklisted in both GRUB (`nouveau.modeset=0 modprobe.blacklist=nouveau`) and the initramfs (`update-initramfs -u`).
  2. RTX 40-series (`AD10x`) and RTX 50-series (`GB20x`) require `580.178.04` GSP boot microcode (`/lib/firmware/nvidia/{ad102,gb202}/gsp/*-580.bin`) alongside `firmware-nvidia-gsp`.
* **Exact Fix:** Handled automatically by [`appliance-installer/install-appliance.sh`](./appliance-installer/install-appliance.sh) and [`appliance-installer/files/unattended/late-install.sh`](./appliance-installer/files/unattended/late-install.sh). On a pre-existing host where `nouveau` loaded before installing:
  ```bash
  sudo ./install-appliance.sh
  sudo reboot
  ```
