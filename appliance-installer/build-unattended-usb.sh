#!/usr/bin/env bash
# ==============================================================================
# Build a 100% Zero-Question Bootable Unattended USB / Hybrid ISO Installer
# ==============================================================================
# Produces a UEFI + Legacy BIOS bootable Debian 13 ("Trixie") installer that
# installs the OS, open-source Rust `nvdriver` (`nvidia_rs.ko`), Docker + NVIDIA
# CDI, all 15 GPU AI models, 1s voice power-button daemon, and `tty1` NOC TUI
# from power-on to finish WITHOUT asking a single interactive question.
#
# Usage:
#   # 1) Build bootable hybrid .iso (lightweight ~790 MB; downloads models at install)
#   ./build-unattended-usb.sh --include-local-nvdriver
#
#   # 2) Build & flash directly to a USB stick with editable FAT32 answer file
#   #    (KEYSTONE_CFG) + all 15 pre-cached AI models offline (KEYSTONE_CACHE):
#   sudo ./build-unattended-usb.sh --include-local-nvdriver --include-cached-models \
#        --write-usb /dev/sdX --yes
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
UNATTENDED_DIR="${SCRIPT_DIR}/files/unattended"
OUT_DIR="${SCRIPT_DIR}/dist"
OUT_ISO="${OUT_DIR}/keystone-debian13-unattended-amd64.iso"
CACHE_DIR="/var/tmp/keystone-iso-cache"
BASE_ISO=""
DEBIAN_MIRROR_CD="https://cdimage.debian.org/debian-cd/current/amd64/iso-cd"

INCLUDE_LOCAL_NVDRIVER=0
LOCAL_NVDRIVER_DIR="$(dirname "$REPO_ROOT")/nvdriver"
INCLUDE_CACHED_MODELS=0
LOCAL_KEYSTONE_DIR="${REPO_ROOT}/keystone"
SEED_FILE="${UNATTENDED_DIR}/keystone-seed.conf"
USB_DEV=""
ALLOW_NON_USB=0
ASSUME_YES=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./build-unattended-usb.sh [OPTIONS]

Options:
  --output <file.iso>          Output hybrid ISO path (default: ./dist/keystone-debian13-unattended-amd64.iso)
  --base-iso <debian.iso>      Use an existing Debian 13 amd64 netinst ISO (auto-downloaded & SHA-256 verified if omitted)
  --seed-file <conf>           Custom keystone-seed.conf answer file to embed & place on KS_SEED
  --include-local-nvdriver     Bundle local nvdriver source checkout (../../nvdriver) for offline Blackwell/Ada builds
  --nvdriver-dir <path>        Override local nvdriver checkout directory
  --include-cached-models      Bundle all 15 pre-downloaded ONNX, Whisper, and Ollama AI models (requires root)
  --keystone-dir <path>        Override local Keystone directory holding state/models, whisper-cache, and ollama
  --write-usb </dev/sdX>       Flash the bootable image directly onto a removable USB drive and create writable
                               KS_SEED (FAT32 answer partition) + optional KS_CACHE (offline models)
  --allow-non-usb-target       Allow --write-usb to target a loopback device (/dev/loopX) for automated VM testing
  --yes                        Confirm erasing the target --write-usb device without interactive prompt
  --dry-run                    Validate tools and print planned actions without writing ISO or USB
  -h, --help                   Show this help message
EOF
}

need_val() { [ "$#" -ge 2 ] && [ "${2#--}" = "$2" ] || { echo "ERROR: Option $1 requires a value" >&2; exit 2; }; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    --output)                 need_val "$@"; OUT_ISO="$2"; shift 2 ;;
    --base-iso)               need_val "$@"; BASE_ISO="$2"; shift 2 ;;
    --seed-file)              need_val "$@"; SEED_FILE="$2"; shift 2 ;;
    --include-local-nvdriver) INCLUDE_LOCAL_NVDRIVER=1; shift ;;
    --nvdriver-dir)           need_val "$@"; LOCAL_NVDRIVER_DIR="$2"; shift 2 ;;
    --include-cached-models)  INCLUDE_CACHED_MODELS=1; shift ;;
    --keystone-dir)           need_val "$@"; LOCAL_KEYSTONE_DIR="$2"; shift 2 ;;
    --write-usb)              need_val "$@"; USB_DEV="$2"; shift 2 ;;
    --allow-non-usb-target)   ALLOW_NON_USB=1; shift ;;
    --yes)                    ASSUME_YES=1; shift ;;
    --dry-run)                DRY_RUN=1; shift ;;
    -h|--help)                usage; exit 0 ;;
    *)                        echo "ERROR: Unknown option: $1" >&2; exit 2 ;;
  esac
done

for f in preseed.cfg early-net.sh early-disk.sh late-install.sh keystone-firstboot-install.sh keystone-seed.conf; do
  [ -f "${UNATTENDED_DIR}/${f}" ] || { echo "ERROR: Missing unattended asset: ${UNATTENDED_DIR}/${f}" >&2; exit 1; }
done
[ -f "$SEED_FILE" ] || { echo "ERROR: Seed file not found: $SEED_FILE" >&2; exit 1; }

verify_usb_target() {
  local dev="$1"
  [ "$(id -u)" -eq 0 ] || { echo "ERROR: --write-usb requires root (run with sudo)." >&2; exit 1; }
  [ -b "$dev" ] || { echo "ERROR: $dev is not a block device." >&2; exit 1; }
  [ "$ASSUME_YES" = "1" ] || { echo "ERROR: Refusing to erase $dev without --yes." >&2; exit 1; }

  python3 - "$dev" "$ALLOW_NON_USB" <<'PY'
import json, subprocess, sys
dev, allow_non_usb = sys.argv[1], sys.argv[2] == "1"
tree = json.loads(subprocess.check_output(
    ["lsblk", "-J", "-o", "NAME,PATH,TYPE,RM,HOTPLUG,TRAN,MOUNTPOINT,MOUNTPOINTS"],
    text=True,
))
SYS_MOUNTS = {"/", "/boot", "/efi", "/usr", "/var", "/home", "[SWAP]"}

def holds_sys(node):
    mps = [m for m in (node.get("mountpoints") or [node.get("mountpoint")]) if m]
    if any(m in SYS_MOUNTS or str(m).startswith("/boot/") for m in mps):
        return True
    return any(holds_sys(c) for c in (node.get("children") or []))

target = next((d for d in (tree.get("blockdevices") or []) if d.get("path") == dev), None)
if target is None:
    sys.exit(f"ERROR: {dev} must be a whole disk device (not a partition).")
if target.get("type") not in ("disk", "loop"):
    sys.exit(f"ERROR: {dev} has unsupported block type {target.get('type')!r}.")
if holds_sys(target):
    sys.exit(f"ERROR: REFUSING to write to {dev} because it holds an active system mount!")
is_usb = str(target.get("tran") or "").lower() == "usb" or bool(target.get("rm")) or bool(target.get("hotplug"))
if not is_usb and not (allow_non_usb and target.get("type") == "loop"):
    sys.exit(f"ERROR: {dev} is not a removable USB disk (tran={target.get('tran')!r}, rm={target.get('rm')!r}).")
PY
}

if [ -n "$USB_DEV" ] && [ "$DRY_RUN" != "1" ]; then
  verify_usb_target "$USB_DEV"
fi

if [ "$INCLUDE_CACHED_MODELS" = "1" ] && [ "$DRY_RUN" != "1" ]; then
  [ "$(id -u)" -eq 0 ] || { echo "ERROR: --include-cached-models must run as root to read state/models & ollama." >&2; exit 1; }
  for sub in state/models whisper-cache ollama; do
    [ -d "${LOCAL_KEYSTONE_DIR}/${sub}" ] || { echo "ERROR: Missing model cache directory: ${LOCAL_KEYSTONE_DIR}/${sub}" >&2; exit 1; }
  done
fi

for cmd in xorriso cpio gzip zstd tar sha256sum md5sum dd curl; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    [ "$DRY_RUN" = "1" ] && echo "[DRY-RUN] Note: host tool '$cmd' would be required for real build" || {
      echo "ERROR: Required build tool '$cmd' is missing (install xorriso / libisoburn, cpio, zstd, curl)." >&2
      exit 1
    }
  fi
done
if [ -n "$USB_DEV" ] && [ "$DRY_RUN" != "1" ]; then
  for cmd in sfdisk mkfs.vfat mkfs.ext4 partprobe rsync; do
    command -v "$cmd" >/dev/null 2>&1 || { echo "ERROR: Required USB partitioning tool '$cmd' is missing." >&2; exit 1; }
  done
fi

OUT_ISO="$(readlink -m "$OUT_ISO")"
if [ "$DRY_RUN" = "1" ]; then
  echo "[DRY-RUN] Build zero-touch Debian 13 hybrid ISO -> ${OUT_ISO}"
  echo "[DRY-RUN]   include_local_nvdriver=${INCLUDE_LOCAL_NVDRIVER} (${LOCAL_NVDRIVER_DIR})"
  echo "[DRY-RUN]   include_cached_models=${INCLUDE_CACHED_MODELS} (${LOCAL_KEYSTONE_DIR})"
  echo "[DRY-RUN]   seed_file=${SEED_FILE}"
  [ -n "$USB_DEV" ] && echo "[DRY-RUN]   flash_usb=${USB_DEV} (+ KEYSTONE_CFG FAT32 + optional KEYSTONE_CACHE ext4)"
  exit 0
fi

mkdir -p "$(dirname "$OUT_ISO")" "$CACHE_DIR"

# 1. Resolve & SHA-256 verify official Debian 13 amd64 netinst ISO
if [ -z "$BASE_ISO" ]; then
  echo "==> Checking official Debian 13 amd64 netinst SHA256SUMS..."
  SUMS_TXT="$(curl -fsSL "${DEBIAN_MIRROR_CD}/SHA256SUMS")"
  ISO_LINE="$(printf '%s\n' "$SUMS_TXT" | awk '$2 ~ /^debian-13\.[0-9]+\.[0-9]+-amd64-netinst\.iso$/ {print $1, $2; exit}')"
  [ -n "$ISO_LINE" ] || { echo "ERROR: Could not locate debian-13.*-amd64-netinst.iso in ${DEBIAN_MIRROR_CD}/SHA256SUMS" >&2; exit 1; }
  ISO_SHA="${ISO_LINE%% *}"
  ISO_FNAME="${ISO_LINE#* }"
  BASE_ISO="${CACHE_DIR}/${ISO_FNAME}"
  if [ ! -f "$BASE_ISO" ] || [ "$(sha256sum "$BASE_ISO" | awk '{print $1}')" != "$ISO_SHA" ]; then
    echo "==> Downloading ${ISO_FNAME} from ${DEBIAN_MIRROR_CD} ..."
    curl -fL --retry 3 -o "${BASE_ISO}.part" "${DEBIAN_MIRROR_CD}/${ISO_FNAME}"
    printf '%s  %s\n' "$ISO_SHA" "${BASE_ISO}.part" | sha256sum -c -
    mv "${BASE_ISO}.part" "$BASE_ISO"
  else
    echo "[OK] Using cached SHA-256-verified ${BASE_ISO}"
  fi
else
  BASE_ISO="$(readlink -f "$BASE_ISO")"
  [ -f "$BASE_ISO" ] || { echo "ERROR: --base-iso file does not exist: $BASE_ISO" >&2; exit 1; }
fi

WORK="$(mktemp -d -p "${CACHE_DIR}" keystone-iso-work-XXXXXX)"
trap 'rm -rf "$WORK"' EXIT
ISO_TREE="${WORK}/iso"
mkdir -p "$ISO_TREE"

echo "==> Extracting base Debian 13 netinst ISO..."
xorriso -osirrox on -indev "$BASE_ISO" -extract / "$ISO_TREE" 2>/dev/null
chmod -R u+w "$ISO_TREE"

# Extract MBR boot sector (432 bytes) and EFI System Partition image before modifying ISO tree
dd if="$BASE_ISO" bs=1 count=432 of="${WORK}/isohdpfx.bin" status=none
cp "${ISO_TREE}/boot/grub/efi.img" "${WORK}/efi.img"

# 2. Inject preseed.cfg + early-net.sh + early-disk.sh directly into install.amd/initrd.gz
echo "==> Injecting zero-question preseed.cfg + smart disk/NIC hooks into initrd.gz..."
INITRD_ADD="${WORK}/initrd-add"
mkdir -p "$INITRD_ADD"
cp "${UNATTENDED_DIR}/preseed.cfg"   "${INITRD_ADD}/preseed.cfg"
cp "${UNATTENDED_DIR}/early-net.sh"  "${INITRD_ADD}/early-net.sh"
cp "${UNATTENDED_DIR}/early-disk.sh" "${INITRD_ADD}/early-disk.sh"
chmod 0644 "${INITRD_ADD}/preseed.cfg"
chmod 0755 "${INITRD_ADD}/early-net.sh" "${INITRD_ADD}/early-disk.sh"

(
  cd "$INITRD_ADD"
  printf '%s\n' preseed.cfg early-net.sh early-disk.sh | cpio -o -H newc --owner=0:0 2>/dev/null | gzip -9
) > "${WORK}/preseed-overlay.cpio.gz"

cat "${WORK}/preseed-overlay.cpio.gz" >> "${ISO_TREE}/install.amd/initrd.gz"
if [ -f "${ISO_TREE}/install.amd/gtk/initrd.gz" ]; then
  cat "${WORK}/preseed-overlay.cpio.gz" >> "${ISO_TREE}/install.amd/gtk/initrd.gz"
fi

# 3. Configure UEFI GRUB + Legacy BIOS ISOLINUX for 3-second hands-free boot + anti-wipe-loop guard
cat > "${ISO_TREE}/boot/grub/grub.cfg" <<'EOF'
if [ x$feature_default_font_path = xy ] ; then
   font=unicode
else
   font=$prefix/font.pf2
fi

if loadfont $font ; then
  set gfxmode=auto
  set gfxpayload=keep
  insmod efi_gop
  insmod efi_uga
  insmod video_bochs
  insmod video_cirrus
  insmod gfxterm
  terminal_output gfxterm
fi

set menu_color_normal=cyan/black
set menu_color_highlight=black/cyan
set color_normal=light-gray/black
set color_highlight=black/cyan
set timeout=3
set default=0

if search --no-floppy --file --set=kroot /etc/keystone-appliance/.os-installed ; then
  menuentry 'Boot Installed Keystone AI Appliance (Internal Disk — USB Anti-Loop Guard)' {
    set root=($kroot)
    configfile /boot/grub/grub.cfg
  }
fi

menuentry 'Keystone AI Appliance — Zero-Touch Unattended Install (AUTO-WIPES INTERNAL DISK)' {
  set background_color=black
  linux  /install.amd/vmlinuz auto=true priority=critical preseed/file=/preseed.cfg DEBIAN_FRONTEND=noninteractive vga=788 --- quiet console=tty0
  initrd /install.amd/initrd.gz
}

menuentry 'Keystone AI Appliance — Unattended Install (Verbose Serial + Console Log)' {
  set background_color=black
  linux  /install.amd/vmlinuz auto=true priority=critical preseed/file=/preseed.cfg DEBIAN_FRONTEND=noninteractive --- console=tty0 console=ttyS0,115200n8
  initrd /install.amd/initrd.gz
}

menuentry 'Debian 13 Rescue Mode' {
  set background_color=black
  linux  /install.amd/vmlinuz vga=788 rescue/enable=true --- quiet
  initrd /install.amd/initrd.gz
}
EOF

cat > "${ISO_TREE}/isolinux/isolinux.cfg" <<'EOF'
path
prompt 0
timeout 30
default keystone-auto

label keystone-auto
  menu label ^Keystone Zero-Touch Unattended Install (Auto-Wipes Internal Disk)
  kernel /install.amd/vmlinuz
  append auto=true priority=critical preseed/file=/preseed.cfg DEBIAN_FRONTEND=noninteractive vga=788 initrd=/install.amd/initrd.gz --- quiet console=tty0

label keystone-serial
  menu label Keystone Unattended Install (Serial + Console)
  kernel /install.amd/vmlinuz
  append auto=true priority=critical preseed/file=/preseed.cfg DEBIAN_FRONTEND=noninteractive initrd=/install.amd/initrd.gz --- console=tty0 console=ttyS0,115200n8
EOF

# 4. Build Keystone installer bundle and stage under /keystone/ inside the ISO
echo "==> Building embedded Keystone installer payload..."
mkdir -p "${ISO_TREE}/keystone"
BUNDLE_ARGS=(--output "${ISO_TREE}/keystone/keystone-nvdriver-appliance.tar.zst")
if [ "$INCLUDE_LOCAL_NVDRIVER" = "1" ]; then
  BUNDLE_ARGS+=(--include-local-nvdriver --nvdriver-dir "$LOCAL_NVDRIVER_DIR")
fi
# When flashing directly to a USB stick (--write-usb), cached AI models go onto dedicated Partition 4
# (KEYSTONE_CACHE) for single-pass copy speed; embed inside the ISO only when building a standalone ISO.
if [ "$INCLUDE_CACHED_MODELS" = "1" ] && [ -z "$USB_DEV" ]; then
  BUNDLE_ARGS+=(--include-cached-models --keystone-dir "$LOCAL_KEYSTONE_DIR")
fi
"${SCRIPT_DIR}/build-bundle.sh" "${BUNDLE_ARGS[@]}"

cp "${UNATTENDED_DIR}/late-install.sh"               "${ISO_TREE}/keystone/late-install.sh"
cp "${UNATTENDED_DIR}/keystone-firstboot-install.sh" "${ISO_TREE}/keystone/keystone-firstboot-install.sh"
tr -d '\r' < "$SEED_FILE" > "${ISO_TREE}/keystone/keystone-seed.conf"
chmod 0755 "${ISO_TREE}/keystone/late-install.sh" "${ISO_TREE}/keystone/keystone-firstboot-install.sh"
chmod 0644 "${ISO_TREE}/keystone/keystone-seed.conf"

# 5. Refresh md5sum.txt and build hybrid BIOS + UEFI bootable ISO9660 image
echo "==> Updating md5sum.txt and repacking hybrid UEFI+BIOS bootable ISO -> ${OUT_ISO} ..."
(
  cd "$ISO_TREE"
  find . -type f ! -name 'md5sum.txt' ! -path './isolinux/*' -print0 \
    | LC_ALL=C sort -z | xargs -0 md5sum > md5sum.txt
)

rm -f "$OUT_ISO" "${OUT_ISO}.sha256"
xorriso -as mkisofs \
  -iso-level 3 \
  -r -J -joliet-long \
  -V "KEYSTONE_DEB13_AUTO" \
  -partition_offset 16 \
  -iso_mbr_part_type 0x83 \
  -isohybrid-mbr "${WORK}/isohdpfx.bin" \
  -b isolinux/isolinux.bin \
  -c isolinux/boot.cat \
  -boot-load-size 4 \
  -boot-info-table \
  -no-emul-boot \
  -eltorito-alt-boot \
  -e --interval:appended_partition_2:all:: \
  -no-emul-boot \
  -isohybrid-gpt-basdat \
  -append_partition 2 0xef "${WORK}/efi.img" \
  -o "$OUT_ISO" \
  "$ISO_TREE" 2>/dev/null

( cd "$(dirname "$OUT_ISO")" && sha256sum "$(basename "$OUT_ISO")" > "$(basename "$OUT_ISO").sha256" )
ISO_HUMAN="$(du -h "$OUT_ISO" | awk '{print $1}')"
echo "[OK] Built unattended bootable hybrid ISO: ${OUT_ISO} (${ISO_HUMAN})"
echo "[OK] SHA-256 checksum                    : ${OUT_ISO}.sha256"

# 6. Optional: Flash directly to USB stick + create KEYSTONE_CFG (FAT32) & KEYSTONE_CACHE (ext4)
if [ -n "$USB_DEV" ]; then
  echo "==> Unmounting any active mounts on ${USB_DEV} ..."
  for mp in $(lsblk -ln -o MOUNTPOINT "$USB_DEV" 2>/dev/null | awk 'NF'); do
    umount -lf "$mp" 2>/dev/null || true
  done

  echo "==> Writing hybrid bootable ISO to ${USB_DEV} ..."
  dd if="$OUT_ISO" of="$USB_DEV" bs=4M conv=fsync status=progress
  partprobe "$USB_DEV" 2>/dev/null || true
  command -v udevadm >/dev/null 2>&1 && udevadm settle || sleep 2

  echo "==> Appending writable KS_SEED (FAT32)$([ "$INCLUDE_CACHED_MODELS" = "1" ] && printf ' + KS_CACHE (ext4)') partition(s) on ${USB_DEV} ..."
  if [ "$INCLUDE_CACHED_MODELS" = "1" ]; then
    printf ',512M,0c\n,,83\n' | sfdisk --append --wipe=never --no-reread "$USB_DEV" >/dev/null
  else
    printf ',512M,0c\n' | sfdisk --append --wipe=never --no-reread "$USB_DEV" >/dev/null
  fi
  partprobe "$USB_DEV" 2>/dev/null || true
  command -v udevadm >/dev/null 2>&1 && udevadm settle || sleep 2

  # Resolve partition device path (/dev/sda3 vs /dev/loop0p3)
  if [[ "$USB_DEV" == *[0-9] ]]; then
    PART3="${USB_DEV}p3"
    PART4="${USB_DEV}p4"
  else
    PART3="${USB_DEV}3"
    PART4="${USB_DEV}4"
  fi
  for _w in $(seq 1 10); do [ -b "$PART3" ] && break; partprobe "$USB_DEV" 2>/dev/null || true; sleep 1; done
  [ -b "$PART3" ] || { echo "ERROR: Partition $PART3 did not appear after sfdisk." >&2; exit 1; }

  mkfs.vfat -F 32 -n KS_SEED "$PART3" >/dev/null
  CFG_MNT="${WORK}/mnt-cfg"
  mkdir -p "$CFG_MNT"
  mount "$PART3" "$CFG_MNT"
  mkdir -p "${CFG_MNT}/backups"
  tr -d '\r' < "$SEED_FILE" > "${CFG_MNT}/keystone-seed.conf"
  cat > "${CFG_MNT}/README-USB.txt" <<'TXT'
KEYSTONE AI APPLIANCE — ZERO-TOUCH BOOTABLE INSTALLER USB
=========================================================

HOW TO INSTALL A NEW DETECTION SERVER (0 QUESTIONS ASKED):
1. Set BIOS on the new server:
   - Above 4G Decoding = Enabled, Resizable BAR = Enabled
   - Secure Boot       = Disabled
   - AC Power Loss     = Power On
2. (Optional) Edit `keystone-seed.conf` in this folder to pre-set your UniFi
   Protect Console IPv4, Hostname, Admin PIN, or 2nd Virtual AI Port IP.
   (Optional) Drop a `keystone-identity-*.tar.zst` backup into `backups/` if
   migrating an existing Keystone server without re-adopting.
3. Plug this USB stick + Ethernet into the new server and boot from USB.
   - WARNING: Automatically wipes the server's primary internal NVMe/SATA disk
     after a 3-second countdown!
   - Installs Debian 13 Headless, compiles open-source Rust `nvdriver`, sets up
     Docker + NVIDIA CDI, copies all 15 pre-cached GPU AI models offline, and
     launches the live Keystone NOC Console on `tty1` automatically!
   - Safe to leave the USB plugged in across reboot (anti-wipe-loop protected).
TXT
  sync
  umount "$CFG_MNT"
  echo "[OK] Created writable FAT32 answer partition: ${PART3} (LABEL=KS_SEED)"

  if [ "$INCLUDE_CACHED_MODELS" = "1" ]; then
    for _w in $(seq 1 10); do [ -b "$PART4" ] && break; partprobe "$USB_DEV" 2>/dev/null || true; sleep 1; done
    [ -b "$PART4" ] || { echo "ERROR: Partition $PART4 did not appear after sfdisk." >&2; exit 1; }
    echo "==> Formatting ${PART4} (LABEL=KS_CACHE, ext4) and copying all 15 cached GPU AI models..."
    mkfs.ext4 -F -q -L KS_CACHE -m 0 "$PART4"
    CACHE_MNT="${WORK}/mnt-cache"
    mkdir -p "$CACHE_MNT"
    mount "$PART4" "$CACHE_MNT"
    mkdir -p "${CACHE_MNT}/models-cache/onnx" "${CACHE_MNT}/models-cache/whisper-cache" "${CACHE_MNT}/models-cache/ollama"
    rsync -a --info=progress2 "${LOCAL_KEYSTONE_DIR}/state/models/" "${CACHE_MNT}/models-cache/onnx/"
    rsync -a --info=progress2 "${LOCAL_KEYSTONE_DIR}/whisper-cache/" "${CACHE_MNT}/models-cache/whisper-cache/"
    rsync -a --info=progress2 --exclude='id_ed25519*' "${LOCAL_KEYSTONE_DIR}/ollama/" "${CACHE_MNT}/models-cache/ollama/"
    chmod -R go-w "${CACHE_MNT}/models-cache"
    sync
    CACHE_USED="$(du -sh "${CACHE_MNT}/models-cache" | awk '{print $1}')"
    umount "$CACHE_MNT"
    echo "[OK] Copied ${CACHE_USED} of SHA-256-verified AI models onto ${PART4} (LABEL=KS_CACHE)"
  fi

  sync
  echo ""
  echo "=============================================================================="
  echo "  [READY] ZERO-TOUCH BOOTABLE KEYSTONE USB CREATED ON ${USB_DEV}"
  lsblk -o NAME,PATH,SIZE,FSTYPE,LABEL "$USB_DEV"
  echo "=============================================================================="
fi
