# Keystone AI Appliance — Turnkey New-Computer Installer (`nvdriver` + All AI Models + Full `tty1` Configurator)

Self-contained installer package that turns a brand-new bare-metal PC with 1 or more NVIDIA GPUs into a headless, plug-and-play **UniFi Protect Local AI Appliance** powered by the open-source Rust **`nvdriver` (`nvidia_rs.ko`)** kernel driver, all 15 GPU AI models pre-downloaded & SHA-256 verified, and a no-login **`tty1` Live Monitor + Full Interactive Configuration TUI**.

---

## 1. Recommended Linux OS for a New Appliance Computer

| Rank | Distribution | Why Choose It |
| :--- | :--- | :--- |
| **#1 (Best)** | **Debian 13 ("Trixie") Minimal Netinst** | **`~140 MB` idle RAM**, `<4s` boot, stable `6.12 LTS` kernel ABI for `nvdriver` DKMS, `apt-mark hold` exact version-locking of NVIDIA userspace/GSP firmware (`580.178.04`), network changes from `tty1` go through the network manager Debian installed (`ifupdown`) and are checked before they are reported, zero `snapd` bloat. *(During Debian install, uncheck Desktop Environment and check only **SSH server** + **standard system utilities**.)* |
| **#2** | **Ubuntu Server 24.04 LTS (Noble)** | Supported out-of-the-box (`apt` + `apt-mark hold` NVIDIA CUDA repo). Netplan is left untouched: a network change on `tty1` takes the interface over with `/etc/systemd/network/05-keystone-appliance.network`. |
| **#3** | **Arch Linux / Omarchy (`linux-lts` recommended)** | Supported out-of-the-box (`pacman` backend). The NVIDIA userspace is the `nvidia-utils` release the repository carries at the first install: nothing pins or holds it, a later `pacman -Syu` replaces it, and the installer names the `IgnorePkg` line that would hold it without editing `pacman.conf`. A later run of the installer leaves an installed `nvidia-utils` alone. |

> **BIOS / UEFI Tip:** Enable **Above 4G Decoding** + **Resizable BAR**, and disable **Secure Boot** (or let `install-appliance.sh` auto-generate and import a MOK signing certificate for `nvidia_rs.ko`; DKMS is then told, in `/etc/dkms/framework.conf.d/keystone-nvdriver.conf`, to sign its rebuilds at a kernel update with the same key).

---

## 2. Build a Portable Bundle (USB Stick or `scp`)

From this repository on the build host:

```bash
cd appliance-installer

# Standard lightweight bundle (~650 KB — clones nvdriver & downloads the AI models during install: Hugging Face, GitHub and the Ollama registry)
./build-bundle.sh

# Include the local nvdriver checkout that lies next to this repository (../../nvdriver from here; carries local Blackwell RTX 5070 / 620.85.02 patches!)
./build-bundle.sh --include-local-nvdriver

# Bundle that also carries the local nvdriver + all cached ONNX, Whisper & Ollama weights. Needs root (the
# caches belong to the container users). It saves the model downloads only: OS packages, the Rust
# toolchain and the container images still need Internet on the new computer.
sudo ./build-bundle.sh --include-local-nvdriver --include-cached-models
```

Output archive: `dist/keystone-nvdriver-appliance.tar.zst` (+ `.sha256`, which names the archive by file name, so it verifies wherever both files are copied).

### Zero-Touch Bootable Unattended USB / Hybrid ISO (`0` Questions From Power-On to Ready)

To build a bootable **Debian 13 ("Trixie")** USB stick (or hybrid UEFI + BIOS `.iso`) that automatically wipes the target PC's primary internal NVMe/SATA disk, installs headless Debian 13, compiles `nvdriver`, copies all 15 pre-cached AI models offline, and opens `tty1` without asking a single interactive question:

```bash
# 1) Build a standalone bootable hybrid ISO (dist/keystone-debian13-unattended-amd64.iso):
./build-unattended-usb.sh --include-local-nvdriver

# 2) Build & flash directly onto a USB drive (/dev/sdX), appending a writable FAT32 answer
#    partition (LABEL=KS_SEED with keystone-seed.conf & backups/) + offline 15-model cache (LABEL=KS_CACHE):
sudo ./build-unattended-usb.sh --include-local-nvdriver --include-cached-models --write-usb /dev/sdX --yes
```

* **Editable `keystone-seed.conf` (`KS_SEED` FAT32 partition):** Edit on any Windows, macOS, or Linux machine before booting to pre-set `KEYSTONE_SEED_HOSTNAME`, `KEYSTONE_SEED_CONTROLLER_IP`, `KEYSTONE_SEED_ADMIN_PIN`, or `KEYSTONE_SEED_AIPORT2_IP` (plus optional `backups/keystone-identity-*.tar.zst` to clone an existing box automatically).
* **Anti-Wipe-Loop Guard:** Leaving the USB stick plugged in across the post-install reboot is safe — GRUB detects `/etc/keystone-appliance/.os-installed` on the internal disk and boots the installed appliance instead of re-wiping.

---

## 3. Install on the New Computer

Copy `keystone-nvdriver-appliance.tar.zst` and its `.sha256` to the new computer, verify, extract, and run:

```bash
sha256sum -c keystone-nvdriver-appliance.tar.zst.sha256
tar -I zstd -xf keystone-nvdriver-appliance.tar.zst
cd keystone-appliance-installer

# Interactive appliance mode (boots tty1 straight into the 4-Step First-Boot Setup Wizard; with --pin and
# without --controller-ip, tty1 starts on the Live Monitor with the line SETUP NOT FINISHED instead):
sudo ./install-appliance.sh

# Or pre-seed UniFi Protect IP + optional tty1 4-8 digit Admin PIN non-interactively:
sudo ./install-appliance.sh --controller-ip 192.168.1.1 --pin 2580
```

Re-running the installer on a working appliance keeps the loaded `nvidia_rs` driver, reloads `keystone.service` so that the new settings and files take effect, and restarts the power-button daemon and the `tty1` console. Pass `--reinstall-nvdriver` to rebuild the driver: the new driver is built first, then the AI stack, every other GPU container and the `tty1` console are stopped while it is installed, and started again afterwards.

With `--install-dir <path>` the appliance lives in that directory instead of `/opt/keystone`. The services know it; a `keystone-config-ctl` command typed in a shell does not, so name the directory before the command word: `sudo keystone-config-ctl --keystone-dir <path> restore <file>.tar.zst`. Without the option a command that works on the installation (`show`, `set`, `backup`, `restore`, `reset-adoption`, `factory-reset`) looks at `/opt/keystone`, and stops without changing anything when that directory does not exist. `reconcile` does not stop there: it reports both checks as failed for `/opt/keystone` and records that, and `tty1` shows it until the next start or reload of `keystone.service`.

### What `install-appliance.sh` Installs Automatically
1. **Headless Boot & Toolchain:** Sets `multi-user.target` (`0 MiB` GUI VRAM waste), installs kernel headers (on Debian also the headers metapackage, so that the next kernel update brings its headers), DKMS, Docker CE + Compose v2, `nvidia-container-toolkit`, ALSA audio utilities, and UFW.
2. **Open-Source Rust GPU Driver (`nvdriver` / `nvidia_rs.ko`):** Blacklists `nouveau` & stock `nvidia.ko`, installs the NVIDIA headless CUDA/NVML userspace + GSP firmware (pinned and held on Debian and Ubuntu; on Arch the repository's `nvidia-utils`, not held), installs `rustup` bare-metal target and links `cargo`, `rustc` and `rustup` into `/usr/local/bin` and `/usr/bin` (on Arch only the former) so that DKMS can rebuild the driver at a kernel update (an unattended one too), compiles & installs `nvidia_rs.ko` + `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko`, registers DKMS, binds `/dev/nvidia*`, and patches `/var/run/cdi/nvidia.yaml` (`runtime: nvidia`). On Debian and Ubuntu the NVIDIA userspace is pinned to exactly `580.178.04`, because `nvidia_rs` boots the GSP firmware of that release and cannot boot the newest 580 release, which apt would install otherwise. On Debian 13 the NVIDIA repository is on during this step only and stays behind as `/etc/apt/sources.list.d/cuda-debian12-*.list.disabled`: its key signs itself with SHA-1, which `apt` refuses there and the installer accepts for this step.
3. **All 15 GPU AI Models Pre-Downloaded & SHA-256 Verified (`/opt/keystone`):**
   - `D-FINE-X Obj2COCO FP16` (`59.3%` mAP) + `YOLOX-X` (`99M`)
   - `D-FINE-X Obj365 FP16` (`x_fp16`, `49.5%` Objects365 AP package detector)
   - `InsightFace SCRFD-10G` (`1024px`) + `ArcFace w600k_r50`
   - `GFPGAN v1.4` face restoration + `Real-ESRGAN x4v3` 4× plate/object super-resolution
   - `autolane YOLOX-S` plate detector + `CCT-S v2` plate OCR
   - `OpenAI CLIP ViT-L/14 FP16` (vision + text + tokenizer, `retroactive_processing: true`)
   - `Silero VAD v6` + `Google YAMNet` audio alarms
   - `Systran/faster-whisper-large-v3` (`1.55B`, 100 languages) + `deepdml/faster-whisper-large-v3-turbo-ct2`
   - `Ollama qwen3.5:9b` & `qwen3.5:4b`
   - Offline `Kokoro-82M` neural voice shutdown prompts (`shutdown-voice.wav` + `beep-tick.wav`) wired to a 1.0-second physical power-button hold (`keystone-powerbtn.service`).
4. **Physical Monitor on `tty1` (`keystone-tty1.service`):** Replaces `getty@tty1.service` (keeping `tty2`–`tty6` available for local emergency root login). Ctrl+Alt+Del is switched off (`ctrl-alt-del.target` masked, `CtrlAltDelBurstAction=none`) and logind ignores the keyboard's power, sleep, hibernate and restart keys, so none of these reboots or suspends the appliance without the confirmation on `tty1`. A keyboard's power key is left, like the power button, to `keystone-powerbtn.service`: held for the configured time (1.0 s unless changed) it shuts the appliance down with the voice prompt, without that confirmation and without the admin PIN. The kernel's Alt+SysRq combinations stay as the distribution sets them (`kernel.sysrq`).

---

## 4. Configuring Everything Directly on `tty1`

Plug any **4:3 (`80x25+`)** or **16:9 (`120x34+`..`320x90`)** monitor and USB keyboard into the appliance:

* **First Boot:** `tty1` automatically opens the **4-Step Guided Setup Wizard** (*1. Network DHCP/Static IP → 2. UniFi Protect IP & Live Reachability Test / USB Identity Import → 3. Smart GPU & AI Model Preset → 4. Optional `tty1` Admin PIN & Launch*). If an Admin PIN was set at install time (`--pin` without `--controller-ip`), `tty1` starts on the Live Monitor with the line `SETUP NOT FINISHED` instead: press `4` or `C` and enter the PIN to open the wizard.
* **Live NOC Dashboard Footer Controls:**
  * **`1` or `R`** — Reload All AI Models & GPU CDI
  * **`2` or `B`** — Reboot Appliance
  * **`3` or `S`** — Shutdown Appliance (plays 3 beeps + neural voice announcement)
  * **`4` or `C`** — Open the **8-Tab `tty1` Configuration Center**:
    1. **Protect:** Protect IPv4, live `:443`/`:7442` probe, Advertise IP (blank = automatic, it follows DHCP and static changes; a typed address is pinned), AI Key/AI Port toggles, optional **2nd Virtual AI Port (`UP AI PORT X` #2, `+10` cameras on a secondary LAN IPv4 sharing the loaded GPU models in-process with `0 MiB` duplicate model VRAM)**, Trusted Peers, API Key
    2. **Network:** Hostname, NIC selector, DHCP vs Static IPv4 (CIDR, Gateway, DNS; see section 7), UFW auto-scope, SSH `:22` & LAN Web UI `:8088`
    3. **GPUs:** `nvidia_rs` driver telemetry, Auto vs Manual GPU UUID pinning (`Keystone`, `Whisper`, `Ollama`, `2nd AI Port`), NVDEC mode
    4. **Detectors:** Object detector (`dfine_x`/`yolox_x`), FPS, thresholds, crops, Package (`x_fp16`), Face (`scrfd_10g`), GFPGAN/RealESRGAN, LPR + Known Vehicles, Silero VAD & YAMNet
    5. **STT & LLM:** Whisper (`large-v3` / `turbo` / `base`), language, precision; Vision-LLM (`ollama` / `openai-compatible` / `disabled`, `qwen3.5:9b`/`4b`), CLIP `fp16` & Retroactive backfill, **Interview Room Report Portal (`:8090`)** toggle & summary language (`en` default; raw speech auto-detects 100+ languages)
    6. **Models:** On-disk readiness table + 1-key model download/repair & `ollama pull` inside `tty1`
    7. **USB/Reset:** 1-key Backup `11 KB` Protect Adoption Identity to USB, Restore from USB, Reset Protect Adoption Pairing Only, or **Reset Appliance to Factory Default (New Deployment)** (wipes all Protect certs, rollback archives, API keys, PostgreSQL `pgdata/`, enrolled faces, Interview Room transcripts/reports, license plates, UFW rules, hostname & Admin PIN while keeping all 15 cached GPU AI models intact, returning `tty1` to Step 1/4 of the First-Boot Guided Setup Wizard; also available via `sudo keystone-config-ctl factory-reset --yes`)
    8. **Security/Logs:** Set/Clear PBKDF2 `tty1` Admin PIN, Power-Button hold seconds & live audio test, scrollable Keystone & `nvidia_rs` kernel log viewers.

---

## 4b. Apple × UniFi OS Web Console, Conversation Browser & Report Studio (`http://<appliance-ip>:8090`)

Every installed appliance runs **`keystone-interview.service`** (`http://<appliance-ip>:8090`, 100% offline zero-CDN Adaptive Apple Light & UniFi OS Dark UI protected by role-aware PBKDF2 Admin & optional Staff/Viewer passcodes, brute-force IP lockout, and CSRF tokens) providing **100% remote browser parity** with physical `tty1`:

* **Overview & Interactive UniFi Protect AI Topology (`/monitor`):** 5-destination UniFi OS left icon rail (`Overview`, `Cameras`, `Reports`, `System`, `Settings`; frosted iOS bottom tab bar on `<768px`), single-sentence health verdict, 4 hero telemetry cards, interactive SVG cubic-Bezier topology map (`Paired Cameras → Protect Console → Virtual AI Ports & Virtual AI Key + DB → NVIDIA GPUs`), clickable Paired Cameras table opening a docked **Camera Inspector** drawer, and circular **UniFi Blue GPU/CPU/NVMe Ring Gauges** with segmented multi-process VRAM bars.
* **`⌘K` Global Spotlight Search (`/api/search`):** Instant multi-token search across all dates and rooms with category tabs (`All`, `Speech`, `Summaries`, `People & Notes`), `<mark>` keyword highlighting, and one-click deep links into `/timeline` or `/adhoc`.
* **System, Silicon & 15 AI Engines (`/system`):** Real-time GPU & Host NVMe SMART health rings, `4×2` lifetime inference KPIs, all 15 GPU AI pipelines, container-reconciled Offline AI Model Cache manager, live container/`nvdriver`/NVMe SMART log viewer, and guarded **Maintenance** drawer (`Reload All Models` 5-stage progress stepper, `REBOOT`-confirmed restart with auto-reconnect poller, and `SHUTDOWN`-confirmed neural-voice poweroff).
* **Distraction-Free 4-Step Guided Setup Wizard (`/wizard`):** Full-screen Apple onboarding (*1. Connect UniFi Protect Console + Auto-Probe + Optional `.tar.zst` Pairing Restore → 2. Plain-English AI Profile → 3. Organization Masthead & Recording Consent Policy → 4. Review & Start*).
* **2-Column UniFi OS Settings (`/config` & `/settings`):** `Simple | Pro` progressive disclosure, unified batch Room Display Name & Daily Digest Scope editor, **`Video Relay (MediaMTX)`** multi-protocol stream hub & outbound push endpoint configurator (`bluenviron/mediamtx` single-pull zero-copy fan-out to GPU NVDEC + local RTSP `:8554` / WebRTC `:8889` / LL-HLS `:8892` / RTMP `:1935` / SRT `:8890` + global/per-camera outbound `rtsp://` / `rtmp://` / `srt://` / `whip://` push URLs + 1-click Live WebRTC Camera Inspector preview), transcript retention policy (`Keep Forever` / `30` / `90` / `180` / `365` days), Staff/Viewer vs. Admin passcode separation, direct browser `.tar.zst` `11 KB` Protect pairing download & pre-inspected upload restore, and **`RESET`-confirmed Full Factory Default Reset (New Deployment)**.
* **100-Language Auto-Detected Speech → English `15m → 1h` Summaries & 3-Level Zoom Timeline (`/timeline`, `/daily`, `/adhoc`):** Video stays on your UniFi Protect NVR (`0` extra video processes, `0` MP4 duplication). Active-room-filtered 24-hour scrubber zooms from **1 · Hourly (Default)** → **2 · 15-Min** → **3 · Raw Script**, with inline multi-date participant tagging & room notes, live rolling Daily Digests, `Legal Hold` report protection, one-click `Amend`, and an **Official Print Preview Studio** (`Summaries / Verbatim / Room Activity / Staff Notes / Signature Block` toggles + content-verified `SHA-256` & `SHA256SUMS.txt` `.ZIP` packages).
* **Headless CLI (`keystone-interview-ctl`):**
  ```bash
  sudo keystone-interview-ctl rooms
  sudo keystone-interview-ctl label-room <CAMERA_ID> --name "Interview Room 1"
  sudo keystone-interview-ctl rollup --hours 24
  sudo keystone-interview-ctl daily --bucket both
  sudo keystone-interview-ctl adhoc --camera <CAMERA_ID> --start "2026-12-27 14:00" --end "2026-12-27 15:00" --parties "Party A, Party B"
  ```

---

## 5. Running the Automated Verification Suite

```bash
cd appliance-installer   # from the root of the repository
python3 -B -m unittest discover -s tests -v
```

---

## 6. Identity Backups, Replacement Units and the Database Key

### What a backup contains

A backup (`tty1` tab 7, or `keystone-config-ctl backup <file>.tar.zst`) holds what belongs to the Protect pairing and nothing else:

* the adoption identity files under `state/` that exist (`device.crt`, `device.key`, `device-state.json`, `controller-*.pem`, `controller-*.sha256`, `aiport/device.*`);
* `config.yaml`;
* `identity.env`: six settings from `.env`: `KEYSTONE_CONTROLLER_IP`, `KEYSTONE_CONTROLLER_TRUSTED_PEERS`, `KEYSTONE_CONTROLLER_API_KEY`, `KEYSTONE_CONTROLLER_API_FINGERPRINT`, `KEYSTONE_DEVICE_ENABLED`, `KEYSTONE_VISION_API_KEY`;
* `manifest.json`: format number, creation time, source host name and a SHA-256 for every file.

A setting whose value a backup cannot hold, and a `config.yaml` that is a symbolic link, are left out. `keystone-config-ctl backup` prints a warning for each, and `tty1` tab 7 lists them on screen after the backup.

The device keys and API keys in it are not encrypted. Keep the USB drive locked away.

### What stays with the unit

Everything else in `.env` belongs to the machine and is never written to a backup and never read from one: the database key (`KEYSTONE_PG_ADMIN_PASSWORD`), the advertised address, the GPU assignment, `COMPOSE_FILE`, the install paths and the image tag. A restore sets the six settings above, `config.yaml` and the identity files. It never empties a setting the unit has and never removes a file; the one exception is the rollback copy described below.

A restore stops Keystone while it writes. If Keystone cannot be stopped and is still running, the restore is refused before anything is written. The restore first saves the unit's current identity in `/etc/keystone-appliance/identity-rollback/` (the newest five are kept), and that copy is on the disk before the first file is changed.

To undo a restore, restore that copy from that folder: `sudo keystone-config-ctl restore /etc/keystone-appliance/identity-rollback/pre-restore-<date>-<time>.tar.zst`. The identity files and the six settings return to what they were. Settings that were empty are emptied again, except the console address, which is never emptied. Identity files under `state/` that the restore had added are removed, and the command lists them. Three limits:

* `config.yaml` is never removed. A unit that had none before the restore keeps the restored one.
* The copy does this only while it is in that folder. Copied to a USB drive or to another directory, it is restored like any other backup: no setting is emptied, no file is removed, and the restore says so.
* A setting whose value the copy cannot hold (for example an API key with characters other than letters, digits and `. _ ~ + / = : @ -`) is not in the copy, so an undo cannot bring it back. When a restore would replace such a value, `keystone-config-ctl restore` refuses and names the setting before anything is changed: note the value down from `.env`, then run the same command with `--yes`. `tty1` names it on the confirmation screen.

If a write fails or the restore is interrupted with Ctrl-C, the previous identity and `.env` are put back and Keystone is started again. Once a restore or an adoption reset is written, `keystone-config-ctl` holds Ctrl-C back until `keystone.service` has been reloaded, so that Keystone is not left stopped; the command then ends with status 130. A restore cut off by a power loss or a kill is not undone: run the restore again, or restore the rollback copy. Only one restore or adoption reset runs at a time; a second one is refused.

A backup made by older software contains a whole `.env`. It can still be restored: only the six settings are read from it, and the file is never installed. It also still contains the old unit's database key, so make a new backup afterwards and erase the old one.

### The reconcile step

The database image reads `KEYSTONE_PG_ADMIN_PASSWORD` only when it creates an empty `pgdata`. After that the database keeps its own copy, and Keystone must present the same key. `keystone-config-ctl reconcile` keeps the two together. It does two checks:

* **Database key:** through the database container's local socket it compares the key stored for the `postgres` role with the key in `.env`. If they differ, it sets the role to this unit's key. `.env` is not changed. This check needs the database container running.
* **Protect access:** it makes `pgdata/pg_hba.conf` admit the Protect console and the trusted peers named in `.env`.

`keystone.service` runs it on every start and every reload, after the database is up and before Keystone is started or recreated. The installer runs it once the database is up, and `Reload All Models` on `tty1` runs it before it recreates Keystone. It can also be run by hand at any time; it changes nothing when everything already matches and always exits 0. The result is printed (so it is in `journalctl -u keystone`) and kept in `/etc/keystone-appliance/reconcile-status.json`. When the database is not running yet, the check is left open and is done at the next start or reload. The `tty1` monitor shows one line under its header while a check has failed or is left open, and for ten minutes after a repair.

Two consequences:

* A `pgdata` directory copied from another unit works: the first start re-keys it to this unit.
* To change the database key, edit `KEYSTONE_PG_ADMIN_PASSWORD` in `.env` (letters, digits and `. _ ~ + = @ % ^ , : / -`, at most 128 characters) or delete the line to have a new key generated, then run `sudo systemctl reload keystone.service`.

### Replacing a unit

1. Power off the old unit. Two units must not present the same identity to Protect.
2. Optional, to keep the search history: copy the old unit's `pgdata` directory to the new unit's install directory (`/opt/keystone/pgdata`) before installing.
3. Install the new unit with `install-appliance.sh`. It gets its own database key.
4. Restore the backup with `sudo keystone-config-ctl restore <file>.tar.zst`. The command prints what it restored and what it kept, then reloads `keystone.service`, which checks the database and recreates Keystone. If the service is not running it says so; start it to finish. `tty1` tab 7 (and step 2 of the setup wizard) does the same from a USB drive: it checks the newest backup, shows what it is and asks for `Y`, restores it, reloads the stack with the reconcile step and shows a report of what was restored, what was kept and what is still open. When the backup brings another Protect console address than the unit had, the ufw rules still name the previous console, and both say so: on a finished unit `[ Apply Network & Firewall Rules Now ]` on tab 2 of `tty1` or `sudo keystone-config-ctl set controller_ip=<address> --apply-network` updates them (in the setup wizard the last step does).

Protect sends the search database password again when an adopted AI Key reconnects; this was seen in the Keystone log of a running unit, not yet on a replacement unit. If Find Anything stays offline for more than a few minutes after the restore, remove the AI Key in Protect and adopt it again.

---

## 7. Network Changes on the Appliance

The installer does not change the network. Afterwards the Network step of the wizard, tab 2 on `tty1` and `keystone-config-ctl set ... --apply-network` change the IPv4 settings of one interface through the network manager that already configures it. They find it out themselves:

| Manager | Typical system | What is changed |
| :--- | :--- | :--- |
| `ifupdown` | Debian 13 netinst | the interface's stanza in `/etc/network/interfaces` or `interfaces.d/` |
| `networkmanager` | desktop installs | the interface's active connection profile (`nmcli`) |
| `networkd` | Ubuntu Server (Netplan), Arch | `/etc/systemd/network/05-keystone-appliance.network`, which goes before the file that configured the interface until then; that file and `/etc/netplan` are left as they are |

A change is reported as applied only after the interface shows it. If it fails, the previous settings are put back and checked, and nothing is saved.

### Switched off until tested

Each manager is switched off until it has passed a test on that OS. Until then an edited network setting is refused with a message that names the line to add; everything else, the display of the current settings included, works. To switch one on:

* at install time: `sudo ./install-appliance.sh --network-backends ifupdown` (comma-separated `ifupdown`, `networkmanager`, `networkd`, or `all`);
* later: write the same names, one per line, to `/etc/keystone-appliance/network-backends`.

### What is refused

The fields are read-only, with the reason and the current address on screen, when two managers configure the same interface, when another program configures it, or when its configuration holds something this appliance does not manage. Under `systemd-networkd` only one interface can be taken over. Static addresses need a prefix from `/8` to `/31` and a gateway inside that network. An address that another device already answers for is refused once; applying the same values again uses it anyway (on the command line: `--allow-address-in-use`). A refused edit stays on the screen; `Enter` on the interface row puts the current settings back.

### Status, backups and undoing a change

* `sudo keystone-config-ctl net-status` shows the manager, the saved and the current settings and how the last change ended.
* `[ Revert Last Network Change ]` on `tty1`, or `sudo keystone-config-ctl net-revert`, puts the settings from before the last change back.
* The files from before each change are in `/etc/keystone-appliance/network-backup/` (the newest ten), the result of the last change in `/etc/keystone-appliance/network-last-apply.json`.
* Over SSH, `keystone-config-ctl set ... --apply-network` stops when the session arrives through the interface it is to change; `--yes` goes ahead.
* After a change on the command line run `sudo systemctl reload keystone.service`, so that Keystone announces the new address. `tty1` does this itself.
* The firewall step (every save on `tty1` that changes the hostname, the Protect address, the trusted peers or the SSH and LAN-web switches, `[ Apply Network & Firewall Rules Now ]`, and `--apply-network`) notes the Protect address and the trusted peers it set rules for in `/etc/keystone-appliance/firewall-synced.json`. The next one deletes the rules of a console or peer that the settings no longer name. A step in which a rule failed leaves that note as it is and adds what it let in, and every IPv4 source it tried to let in, so that those rules go as well once a step succeeds; an IPv6 peer whose rule failed is not noted, and a rule ufw stored for it all the same has to be deleted by hand. Rules made before that file existed are not known to it and stay. ufw itself is never switched on or off by the appliance.
* To hand an interface taken over under `networkd` back to Netplan or to its own `.network` file: `sudo rm /etc/systemd/network/05-keystone-appliance.network`, then `sudo networkctl reload` and `sudo networkctl reconfigure <interface>`, or reboot. `ifupdown` and NetworkManager keep the interface all along.
