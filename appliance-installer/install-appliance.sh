#!/usr/bin/env bash
# ==============================================================================
# Keystone AI Appliance — Turnkey New-Computer Bare-Metal Installer
# ==============================================================================
# Deploys on a fresh Linux computer:
#   1. Recommended OS : Debian 13 ("Trixie" Minimal Server)
#      Also supported : Ubuntu Server 24.04 LTS, Arch Linux / Omarchy
#   2. GPU Driver     : Clean-room Rust open-source `nvdriver` (`nvidia_rs.ko`)
#                       + version-pinned official NVIDIA CUDA/NVML userspace
#                       + DKMS + /dev/nvidia* bind mounts + patched Docker CDI
#   3. AI Models      : Pre-downloads & SHA-256 verifies all 15 GPU pipelines:
#                       D-FINE-X FP16, YOLOX-X, D-FINE-X Obj365 FP16, SCRFD-10G,
#                       ArcFace R50, GFPGAN v1.4, Real-ESRGAN x4v3, YOLOX-S LPR,
#                       CCT-S v2, CLIP ViT-L/14 FP16, Silero VAD, YAMNet,
#                       Full Whisper Large-v3 (1.55B), Ollama Qwen3.5 (9B & 4B),
#                       and offline Kokoro-82M neural shutdown voice WAVs.
#   4. Physical Screen: Replaces getty@tty1 with `keystone-tty1.service`:
#                       - Auto-launches First-Boot Setup Wizard on tty1
#                       - Responsive 4:3 & 16:9 Live NOC Monitor + [4/C: Configure]
#                         letting the operator configure EVERYTHING on tty1.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
FILES_DIR="${SCRIPT_DIR}/files"

INSTALL_DIR="/opt/keystone"
APPLIANCE_ETC="/etc/keystone-appliance"
CONTROLLER_IP=""
ADVERTISE_IP=""
INITIAL_PIN=""
NETWORK_BACKENDS=""
NVDRIVER_SRC=""
NVDRIVER_GIT_URL="https://github.com/nvdriver/nvdriver.git"
GSP_PROFILE="auto"
SKIP_NVDRIVER=0
REINSTALL_NVDRIVER=0
SKIP_MODEL_PREFETCH=0
INCLUDE_TURBO=1
ALL_VLM=1
OS_RELEASE_FILE="/etc/os-release"
NVIDIA_RS_SYSFS="/sys/module/nvidia_rs"
APT_SEQUOIA_DEFAULT="/usr/share/apt/default-sequoia.config"
DRY_RUN=0
# What --reinstall-nvdriver stopped itself and has to start again
GPU_CONTAINERS=()
TTY1_STOPPED=0
STACK_STOPPED=0
# The source tree of the loaded driver, set aside while --reinstall-nvdriver fetches and builds the new one
NV_STAGE_KEPT=""
# keystone.service was already active when the installer got to it (re-run on a running appliance)
WAS_RUNNING=0

say()  { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
ok()   { printf '\033[1;32m  [OK]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m  [WARN]\033[0m %s\n' "$*" >&2; }
die()  { printf '\n\033[1;31m[ERROR]\033[0m %s\n' "$*" >&2; exit 1; }

run_cmd() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '  [DRY-RUN] %s\n' "$*"
    return 0
  fi
  "$@"
}

usage() {
  cat <<'EOF'
Usage: sudo ./install-appliance.sh [OPTIONS]

Options:
  --controller-ip <IPv4>     Pre-seed UniFi Protect Console IP (if omitted, tty1 opens First-Boot Wizard)
  --advertise-ip <IPv4>      Pre-seed Appliance LAN IP advertised to Protect
  --pin <4-8 digits>         Set initial tty1 Admin PIN lock (optional; configurable anytime in tty1)
  --install-dir <path>       Target Keystone directory (default: /opt/keystone)
  --network-backends <list>  Let tty1 change network settings through these network managers: ifupdown,
                             networkmanager, networkd (comma-separated) or all. Without it such a change is
                             refused; each one is to pass a test on its OS first (README section 7)
  --nvdriver-src <path|url>  Local nvdriver directory, .tar.zst bundle, or git URL
                             (defaults to ./vendor/nvdriver.tar.zst if bundled, else GitHub)
  --gsp-profile <profile>    nvidia_rs ga10x_gsp_rm profile: auto | 620.85.02 | 615.71.09 | 621.73.03 | 580.178.04
                             (default: auto)
  --skip-nvdriver            Skip building/installing nvdriver (use when nvidia_rs is already installed)
  --reinstall-nvdriver       Rebuild nvdriver although nvidia_rs is already loaded (stops the AI stack and
                             the tty1 console while the driver is replaced; without it a loaded driver is kept)
  --skip-model-prefetch      Skip pre-downloading AI models during install (can download later from tty1)
  --os-release <file>        Override /etc/os-release path (for testing)
  --nvidia-rs-sysfs <dir>    Override /sys/module/nvidia_rs, whose presence means the driver is loaded (for testing)
  --dry-run                  Validate distro plan and print every action without modifying the host
  -h, --help                 Show this help message
EOF
}

# A value must follow, and it must not be the next option (which would silently be swallowed).
need_val() { [ "$#" -ge 2 ] && [ "${2#--}" = "$2" ] || die "Option $1 requires a value"; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    --controller-ip)       need_val "$@"; CONTROLLER_IP="$2"; shift 2 ;;
    --advertise-ip)        need_val "$@"; ADVERTISE_IP="$2"; shift 2 ;;
    --pin)                 need_val "$@"; INITIAL_PIN="$2"; shift 2 ;;
    --install-dir)         need_val "$@"; INSTALL_DIR="$2"; shift 2 ;;
    --network-backends)    need_val "$@"; NETWORK_BACKENDS="$2"; shift 2 ;;
    --nvdriver-src)        need_val "$@"; NVDRIVER_SRC="$2"; shift 2 ;;
    --gsp-profile)         need_val "$@"; GSP_PROFILE="$2"; shift 2 ;;
    --skip-nvdriver)       SKIP_NVDRIVER=1; shift ;;
    --reinstall-nvdriver)  REINSTALL_NVDRIVER=1; shift ;;
    --skip-model-prefetch) SKIP_MODEL_PREFETCH=1; shift ;;
    --os-release)          need_val "$@"; OS_RELEASE_FILE="$2"; shift 2 ;;
    --nvidia-rs-sysfs)     need_val "$@"; NVIDIA_RS_SYSFS="$2"; shift 2 ;;
    --dry-run)             DRY_RUN=1; shift ;;
    -h|--help)             usage; exit 0 ;;
    *)                     die "Unknown option: $1 (run --help)" ;;
  esac
done

# Same rules as keystone-config-ctl applies in Phase 4, checked here before the driver build.
is_ipv4() {
  local octet
  [[ "$1" =~ ^([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3})$ ]] || return 1
  for octet in "${BASH_REMATCH[@]:1}"; do
    case "$octet" in 0|[1-9]*) ;; *) return 1 ;; esac
    [ "$octet" -le 255 ] || return 1
  done
}
[ -z "$INITIAL_PIN" ] || [[ "$INITIAL_PIN" =~ ^[0-9]{4,8}$ ]] || die "--pin must be 4 to 8 digits (0-9)"
[ -z "$CONTROLLER_IP" ] || is_ipv4 "$CONTROLLER_IP" || die "--controller-ip is not a valid IPv4 address: $CONTROLLER_IP"
[ -z "$ADVERTISE_IP" ] || is_ipv4 "$ADVERTISE_IP" || die "--advertise-ip is not a valid IPv4 address: $ADVERTISE_IP"
[ -z "$NETWORK_BACKENDS" ] || [[ "$NETWORK_BACKENDS" =~ ^(ifupdown|networkmanager|networkd|all)(,(ifupdown|networkmanager|networkd|all))*$ ]] ||
  die "--network-backends takes ifupdown, networkmanager, networkd (comma-separated) or all: $NETWORK_BACKENDS"
[ -n "$INSTALL_DIR" ] && [ "${INSTALL_DIR#/}" != "$INSTALL_DIR" ] || die "--install-dir must be an absolute path"
# The path is written into the systemd units (sed with # as delimiter, unquoted ExecStart= words)
case "$INSTALL_DIR" in *[!A-Za-z0-9/._-]*) die "--install-dir may only contain letters, digits and / . _ - : $INSTALL_DIR" ;; esac
[ "$SKIP_NVDRIVER" != "1" ] || [ "$REINSTALL_NVDRIVER" != "1" ] || die "--skip-nvdriver and --reinstall-nvdriver exclude each other"

[ -d "$FILES_DIR" ] || die "Missing installer payload directory: $FILES_DIR"

if [ "$DRY_RUN" != "1" ] && [ "$(id -u)" -ne 0 ]; then
  die "Run this installer as root: sudo $0"
fi

# ------------------------------------------------------------------------------
# Phase 1: Distro, Architecture, Disk, GPU & Secure Boot Preflight
# ------------------------------------------------------------------------------
say "Phase 1/6: Hardware, OS & Secure Boot Preflight"

ARCH_UNAME="$(uname -m)"
case "$ARCH_UNAME" in
  x86_64)  RUST_BARE_TARGET="x86_64-unknown-none"; DEB_ARCH="amd64"; CUDA_REPO_ARCH="x86_64" ;;
  aarch64) RUST_BARE_TARGET="aarch64-unknown-none"; DEB_ARCH="arm64"; CUDA_REPO_ARCH="sbsa" ;;
  *)       die "Unsupported CPU architecture: $ARCH_UNAME (requires x86_64 or aarch64)" ;;
esac

[ -f "$OS_RELEASE_FILE" ] || die "Cannot read OS release metadata at $OS_RELEASE_FILE"
# shellcheck disable=SC1090
. "$OS_RELEASE_FILE"

DISTRO_FAMILY=""
DISTRO_ID="${ID:-unknown}"
DISTRO_VER="${VERSION_ID:-}"
case "${ID:-}:${ID_LIKE:-}" in
  debian:*|*:debian*)
    if [ "${ID:-}" = "ubuntu" ]; then
      DISTRO_FAMILY="ubuntu"
    else
      DISTRO_FAMILY="debian"
    fi
    ;;
  ubuntu:*|*:ubuntu*)
    DISTRO_FAMILY="ubuntu"
    ;;
  arch:*|omarchy:*|cachyos:*|*arch*)
    DISTRO_FAMILY="arch"
    ;;
  *)
    die "Unsupported Linux distribution '${ID:-unknown}'. Recommended: Debian 13 (Trixie), Ubuntu 24.04 LTS, or Arch Linux."
    ;;
esac

ok "Detected OS: ${PRETTY_NAME:-$DISTRO_ID} (family=${DISTRO_FAMILY}, arch=${ARCH_UNAME})"

# Smallest free space (GiB) among the given paths. A path that does not exist yet (the install
# directory, Docker's data root on a fresh box) is measured at its nearest existing ancestor.
min_free_gb() {
  local p gb min=""
  for p in "$@"; do
    while [ ! -d "$p" ]; do p="$(dirname -- "$p")"; done
    gb="$(df -BG --output=avail "$p" 2>/dev/null | tail -n 1 | tr -dc '0-9' || true)"
    [ -n "$gb" ] || continue
    if [ -z "$min" ] || [ "$gb" -lt "$min" ]; then min="$gb"; fi
  done
  printf '%s' "$min"
}
FREE_GB="$(min_free_gb "$INSTALL_DIR" /var/lib/docker)"
if [ "${FREE_GB:-0}" -lt 30 ] && [ "$DRY_RUN" != "1" ] && [ "$SKIP_MODEL_PREFETCH" != "1" ]; then
  warn "Only ${FREE_GB} GB free for ${INSTALL_DIR} or /var/lib/docker; >= 35 GB is recommended for all Docker images + 15 AI models + VLM weights."
fi

NV_PCI_COUNT=0
NV_VGA_COUNT=0
for dev in /sys/bus/pci/devices/*; do
  [ -r "$dev/vendor" ] || continue
  if [ "$(cat "$dev/vendor" 2>/dev/null)" = "0x10de" ] && [ -r "$dev/class" ]; then
    cls="$(cat "$dev/class" 2>/dev/null)"
    case "$cls" in
      0x0300*|0x0302*)
        NV_PCI_COUNT=$((NV_PCI_COUNT + 1))
        case "$cls" in 0x0300*) NV_VGA_COUNT=$((NV_VGA_COUNT + 1)) ;; esac
        bdf="$(basename "$dev")"
        spd="$(cat "$dev/current_link_speed" 2>/dev/null || echo '?')"
        wid="$(cat "$dev/current_link_width" 2>/dev/null || echo '?')"
        ok "Detected NVIDIA PCIe GPU at ${bdf} (Link: ${spd} x${wid})"
        ;;
    esac
  fi
done
NV_LOAD_KMS=0
[ "$NV_VGA_COUNT" -gt 0 ] && NV_LOAD_KMS=1
if [ "$NV_PCI_COUNT" -eq 0 ]; then
  warn "No NVIDIA GPU (vendor 0x10de) detected on PCIe right now; proceeding with software staging."
fi

check_secure_boot_mok() {
  if ! command -v mokutil >/dev/null 2>&1; then
    return 0
  fi
  local sb_state
  sb_state="$(mokutil --sb-state 2>/dev/null || true)"
  if printf '%s' "$sb_state" | grep -qi "SecureBoot enabled"; then
    warn "UEFI Secure Boot is ENABLED."
    local mok_priv="/root/mok/MOK.priv"
    local mok_der="/etc/nvdriver/MOK.der"
    if [ -f "/var/lib/shim-signed/mok/MOK.priv" ] && [ -f "/var/lib/shim-signed/mok/MOK.der" ]; then
      mok_priv="/var/lib/shim-signed/mok/MOK.priv"
      mok_der="/var/lib/shim-signed/mok/MOK.der"
    fi
    if [ ! -f "$mok_der" ]; then
      say "Generating Machine Owner Key (MOK) for signing nvdriver (nvidia_rs.ko) under Secure Boot..."
      run_cmd install -d -m 0700 /root/mok
      run_cmd install -d -m 0755 /etc/nvdriver
      run_cmd openssl req -new -x509 -newkey rsa:2048 \
        -keyout "$mok_priv" -outform DER -out "$mok_der" \
        -nodes -days 36500 -subj "/CN=Keystone nvdriver MOK/"
      run_cmd chmod 0600 "$mok_priv"
      run_cmd chmod 0644 "$mok_der"
    fi
    # The certificate file existing says nothing about enrollment (missed MokManager prompt, failed
    # import, never-enrolled distro key). mokutil exits non-zero when the key IS enrolled.
    local mok_state
    mok_state="$(mokutil --test-key "$mok_der" 2>/dev/null || true)"
    if ! grep -q 'is already enrolled' <<<"$mok_state"; then
      if [ "$DRY_RUN" = "1" ]; then
        printf '  [DRY-RUN] mokutil --import %s, then stop here for MOK enrollment and a reboot\n' "$mok_der"
        return 0
      fi
      mokutil --import "$mok_der"
      die "MOK certificate imported into MokManager. Reboot now, choose 'Enroll MOK' on the blue boot screen, and re-run: sudo $0"
    fi
    export MOK_PRIV="$mok_priv"
    export MOK_DER="$mok_der"
    # The vendor script signs this build with the pair. DKMS rebuilds nvidia_rs at every kernel update and would
    # sign that with a key of its own, which nobody enrolled: it is told to use the same pair.
    if [ "$DRY_RUN" = "1" ]; then
      printf '  [DRY-RUN] Write /etc/dkms/framework.conf.d/keystone-nvdriver.conf: DKMS signs its rebuilds with %s\n' "$mok_priv"
    else
      install -d -m 0755 /etc/dkms/framework.conf.d
      printf 'mok_signing_key="%s"\nmok_certificate="%s"\n' "$mok_priv" "$mok_der" \
        > /etc/dkms/framework.conf.d/keystone-nvdriver.conf
    fi
    ok "Secure Boot MOK signing key ready (${MOK_DER})"
  else
    ok "UEFI Secure Boot is disabled (no MOK enrollment required)"
  fi
}

# ------------------------------------------------------------------------------
# Phase 2: OS Toolchain, Docker CE, NVIDIA Userspace & Headless Boot Setup
# ------------------------------------------------------------------------------
write_pre_blacklist_for_nvdriver() {
  # Prevent stock proprietary/open nvidia.ko or nouveau from grabbing GPUs while installing nvidia-utils,
  # and order/gate nvidia-persistenced.service on /dev/nvidiactl so package postinst does not fail before Phase 3.
  if [ "$DRY_RUN" = "1" ]; then
    printf '  [DRY-RUN] Write /etc/modprobe.d/nvdriver.conf blacklisting nouveau & stock nvidia.ko\n'
    return 0
  fi
  install -d -m 0755 /etc/modprobe.d
  cat > /etc/modprobe.d/keystone-blacklist-nouveau.conf <<'EOF'
# Managed by Keystone AI Appliance — keep nouveau out of early boot & initramfs
blacklist nouveau
blacklist lbm-nouveau
options nouveau modeset=0
alias nouveau off
alias lbm-nouveau off
install nouveau /bin/false
EOF
  cat > /etc/modprobe.d/zz-nvdriver-fbdev.conf <<'EOF'
# Enable DRM fbdev console emulation & simpledrm/efifb handoff for native monitor tty1/tty8 resolution
options nvidia_rs_drm modeset=1 fbdev=1
EOF
  if [ ! -f /etc/modprobe.d/nvdriver.conf ]; then
    cat > /etc/modprobe.d/nvdriver.conf <<EOF
# Pre-seeded by Keystone Appliance Installer for nvdriver (nvidia_rs)
blacklist nouveau
options nouveau modeset=0
install nouveau /bin/false
blacklist nvidia
blacklist nvidia_drm
blacklist nvidia_modeset
blacklist nvidia_uvm
install nvidia /bin/false
install nvidia_drm /bin/false
install nvidia_modeset /bin/false
install nvidia_uvm /bin/false
alias char-major-195-* nvidia_rs
options nvidia_rs uvm_sysfs_compat=1 runtime_engines=1 pci_target=* ga10x_gsp_rm=${GSP_PROFILE}
options nvidia_rs_drm modeset=1 fbdev=1
EOF
  fi
  if [ -f "${FILES_DIR}/systemd/nvidia-persistenced-nvdriver.conf" ]; then
    install -d -m 0755 /etc/systemd/system/nvidia-persistenced.service.d
    install -m 0644 -o root -g root "${FILES_DIR}/systemd/nvidia-persistenced-nvdriver.conf" \
      /etc/systemd/system/nvidia-persistenced.service.d/10-nvdriver.conf
    systemctl daemon-reload 2>/dev/null || true
  fi
}

install_os_packages_apt() {
  export DEBIAN_FRONTEND=noninteractive
  local krel
  krel="$(uname -r)"
  say "Installing Debian/Ubuntu base toolchain, kernel headers (${krel}), ALSA audio, and UFW..."
  if [ "$DRY_RUN" != "1" ] && [ -n "${APT_SEQUOIA_DEFAULT:-}" ] && [ -f "$APT_SEQUOIA_DEFAULT" ] \
    && [ -f "/etc/apt/sources.list.d/cuda-debian12-${CUDA_REPO_ARCH}.list" ]; then
    mv -f "/etc/apt/sources.list.d/cuda-debian12-${CUDA_REPO_ARCH}.list" \
      "/etc/apt/sources.list.d/cuda-debian12-${CUDA_REPO_ARCH}.list.disabled"
  fi
  run_cmd apt-get update -qq
  local -a hdr_meta=()
  if command -v apt-cache >/dev/null 2>&1; then
    if ! apt-cache show "linux-headers-${krel}" >/dev/null 2>&1; then
      # Debian's repositories carry the headers of the newest kernel only
      if [ "$DRY_RUN" = "1" ]; then
        warn "apt knows no package linux-headers-${krel} for the running kernel: a real run stops here unless 'apt-get update' finds it"
      else
        die "apt knows no package linux-headers-${krel} for the running kernel (a newer kernel has replaced it, or it is no distribution kernel): run 'apt full-upgrade', reboot into the new kernel and re-run"
      fi
    fi
    # Debian names every kernel update as a new package (linux-image-6.12.N+deb13-amd64). Only the headers
    # metapackage brings the headers of the next one, and without them DKMS leaves nvidia_rs out of that kernel.
    if [ "$DISTRO_FAMILY" = "debian" ] && apt-cache show "linux-headers-${krel#*-}" >/dev/null 2>&1; then
      hdr_meta=("linux-headers-${krel#*-}")
    fi
  fi
  run_cmd apt-get install -y --no-install-recommends \
    build-essential dkms git curl ca-certificates gnupg lsb-release sudo \
    python3 python3-yaml binutils kmod zstd mokutil openssl \
    alsa-utils ufw jq iproute2 pciutils "linux-headers-${krel}" "${hdr_meta[@]}"

  if grep -qi "clang" /proc/version 2>/dev/null; then
    run_cmd apt-get install -y --no-install-recommends clang lld llvm
  fi

  # Docker CE + Compose v2
  if ! command -v docker >/dev/null 2>&1; then
    say "Configuring official Docker CE APT repository..."
    run_cmd install -d -m 0755 /etc/apt/keyrings
    if [ "$DRY_RUN" != "1" ]; then
      curl -fsSL "https://download.docker.com/linux/${DISTRO_FAMILY}/gpg" \
        | gpg --dearmor --yes -o /etc/apt/keyrings/docker.gpg
      chmod a+r /etc/apt/keyrings/docker.gpg
      codename="${VERSION_CODENAME:-trixie}"
      echo "deb [arch=${DEB_ARCH} signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/${DISTRO_FAMILY} ${codename} stable" \
        > /etc/apt/sources.list.d/docker.list
    else
      printf '  [DRY-RUN] Add Docker CE APT repo for %s (%s)\n' "$DISTRO_FAMILY" "${VERSION_CODENAME:-stable}"
    fi
    run_cmd apt-get update -qq
    run_cmd apt-get install -y --no-install-recommends docker-ce docker-ce-cli containerd.io docker-compose-plugin
  fi

  # NVIDIA Container Toolkit (for CDI runtime: nvidia)
  if ! command -v nvidia-ctk >/dev/null 2>&1; then
    say "Configuring official NVIDIA Container Toolkit APT repository..."
    if [ "$DRY_RUN" != "1" ]; then
      curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | gpg --dearmor --yes -o /etc/apt/keyrings/nvidia-container-toolkit.gpg
      curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed 's#deb https://#deb [signed-by=/etc/apt/keyrings/nvidia-container-toolkit.gpg] https://#g' \
        > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    else
      printf '  [DRY-RUN] Add NVIDIA Container Toolkit APT repo\n'
    fi
    run_cmd apt-get update -qq
    run_cmd apt-get install -y --no-install-recommends nvidia-container-toolkit
  fi

  # Official NVIDIA headless userspace + GSP firmware (pinned with apt-mark hold for nvdriver ABI stability!)
  write_pre_blacklist_for_nvdriver
  # The 580 release whose GSP firmware nvidia_rs boots by default. It has no entry for the newest 580 release.
  local nv_version="580.178.04"
  # A run that apt or the firmware check below stopped can leave nvidia-smi and this installer's pin file behind.
  # The next run must repeat the install, the check and the hold, not report the userspace as installed.
  local nv_unfinished=0
  if [ -f /etc/apt/preferences.d/keystone-nvidia-userspace ] \
    && { ! compgen -G "/lib/firmware/nvidia/${nv_version}/gsp_*.bin" >/dev/null \
      || [[ "$(apt-mark showhold 2>/dev/null)" != *nvidia-driver* ]]; }; then
    nv_unfinished=1
  fi
  if [ "$nv_unfinished" = "1" ] || ! command -v nvidia-smi >/dev/null 2>&1; then
    say "Installing version-locked NVIDIA CUDA/NVML headless userspace & GSP firmware..."
    # NVIDIA's debian12 repository also serves Debian 13 (its debian13 repository starts at branch 590).
    # Debian and Ubuntu name the same userspace packages differently.
    local cuda_distro="debian12"
    local -a nv_userspace=(nvidia-driver-cuda libcuda1 libnvidia-ml1 libnvidia-encode1 libnvcuvid1 nvidia-persistenced firmware-nvidia-gsp)
    if [ "$DISTRO_FAMILY" = "ubuntu" ]; then
      cuda_distro="ubuntu2404"
      nv_userspace=(nvidia-headless-no-dkms-580 nvidia-utils-580 libnvidia-encode-580 libnvidia-decode-580)
    fi
    if [ "$DRY_RUN" != "1" ]; then
      tmp_deb="$(mktemp --suffix=.deb)"
      curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/${cuda_distro}/${CUDA_REPO_ARCH}/cuda-keyring_1.1-1_all.deb" -o "$tmp_deb"
      dpkg -i "$tmp_deb"
      rm -f "$tmp_deb"
      if [ -f "/etc/apt/sources.list.d/cuda-${cuda_distro}-${CUDA_REPO_ARCH}.list.disabled" ]; then
        mv -f "/etc/apt/sources.list.d/cuda-${cuda_distro}-${CUDA_REPO_ARCH}.list.disabled" \
          "/etc/apt/sources.list.d/cuda-${cuda_distro}-${CUDA_REPO_ARCH}.list"
      fi
      local sqv_policy="/etc/apt/keystone-sequoia-policy.conf"
      if [ -n "${APT_SEQUOIA_DEFAULT:-}" ] && [ -f "$APT_SEQUOIA_DEFAULT" ]; then
        # Debian 13+ APT 3.0 (sqv) rejects SHA-1 UID self-signatures after 2026-02-01, blocking NVIDIA's 2022
        # debian12 cuda-keyring (EB693B30...3BF863CC) even though InRelease itself is SHA-256 signed. Scope the
        # override strictly to installing & holding 580.178.04, then archive the debian12 source list so later
        # 'apt update' / unattended-upgrades runs keep Debian's strict default policy with zero sqv errors.
        sed 's/^sha1\.second_preimage_resistance.*/sha1.second_preimage_resistance = 2030-02-01/' \
          "$APT_SEQUOIA_DEFAULT" > "$sqv_policy"
        chmod 0644 "$sqv_policy"
        export APT_SEQUOIA_CRYPTO_POLICY="$sqv_policy"
      fi
      apt-get update -qq
      # nvidia-driver-pinning-580 only pins the branch, and apt would take the newest release of it. This file
      # name must sort before NVIDIA's /etc/apt/preferences.d/nvidia-driver-pin: for a version that several
      # records match, apt takes the priority of the first one.
      cat > /etc/apt/preferences.d/keystone-nvidia-userspace <<PIN
Package: src:nvidia-graphics-drivers:any src:nvidia-graphics-drivers-580:any src:nvidia-persistenced src:nvidia-modprobe src:nvidia-settings src:nvidia-xconfig
Pin: version ${nv_version}*
Pin-Priority: 1001
PIN
      # Install userspace utilities, CUDA driver libs, NVENC/NVDEC libs, persistenced & GSP firmware without X11 bloat.
      # nvidia-driver-pinning-580 goes first: it ships the APT preferences that keep every dependency on branch 580.
      apt-get install -y --no-install-recommends nvidia-driver-pinning-580 \
        || die "apt could not install nvidia-driver-pinning-580 from the NVIDIA ${cuda_distro} repository"
      apt-get install -y --no-install-recommends "${nv_userspace[@]}" \
        || die "apt could not install the NVIDIA 580 userspace from the ${cuda_distro} repository: ${nv_userspace[*]}"
      unset APT_SEQUOIA_CRYPTO_POLICY
      if [ -f "$sqv_policy" ]; then rm -f "$sqv_policy"; fi
      ls /lib/firmware/nvidia/"${nv_version}"/gsp_*.bin >/dev/null 2>&1 \
        || die "apt did not install the NVIDIA ${nv_version} userspace with its GSP firmware (/lib/firmware/nvidia/${nv_version}/gsp_*.bin), the release nvidia_rs boots"
      # Pin installed NVIDIA userspace packages so unattended upgrades never break nvidia_rs ABI
      # (not the container toolkit, which is independent of the driver and must keep receiving fixes)
      mapfile -t nv_pkgs < <(dpkg-query -W -f='${Package}:${db:Status-Status}\n' 'nvidia-*' 'libnvidia-*' 'libcuda*' 'libnvcuvid*' 'firmware-nvidia-*' 2>/dev/null | grep -E '^[^:]+(:installed)?$' | grep -Ev '^(nvidia-container|libnvidia-container)' | sort -u)
      if [ "${#nv_pkgs[@]}" -gt 0 ]; then
        if apt-mark hold "${nv_pkgs[@]%:installed}" >/dev/null; then
          ok "Pinned ${#nv_pkgs[@]} NVIDIA userspace packages via apt-mark hold"
        else
          warn "apt-mark hold failed: the NVIDIA userspace packages are NOT pinned against upgrades"
        fi
      fi
      if [ -n "${APT_SEQUOIA_DEFAULT:-}" ] && [ -f "$APT_SEQUOIA_DEFAULT" ] && [ -f "/etc/apt/sources.list.d/cuda-${cuda_distro}-${CUDA_REPO_ARCH}.list" ]; then
        mv -f "/etc/apt/sources.list.d/cuda-${cuda_distro}-${CUDA_REPO_ARCH}.list" \
          "/etc/apt/sources.list.d/cuda-${cuda_distro}-${CUDA_REPO_ARCH}.list.disabled"
      fi
    else
      printf '  [DRY-RUN] Pin the NVIDIA userspace to %s (/etc/apt/preferences.d/keystone-nvidia-userspace), apt-get install nvidia-driver-pinning-580, then %s (%s repo), check the %s GSP firmware, then apt-mark hold them\n' \
        "$nv_version" "${nv_userspace[*]}" "$cuda_distro" "$nv_version"
      if [ -n "${APT_SEQUOIA_DEFAULT:-}" ] && [ -f "$APT_SEQUOIA_DEFAULT" ]; then
        printf '  [DRY-RUN] Accept the SHA-1 signature on the key of that repository for this step, and switch the repository off behind it\n'
      fi
    fi
  else
    ok "NVIDIA userspace (nvidia-smi) already installed"
  fi
}

# Nothing holds the NVIDIA userspace on Arch: the next `pacman -Syu` replaces nvidia-utils with the release the
# repository carries then, and nvidia_rs boots the GSP firmware of the releases it has a profile for only.
# It is said and not done: /etc/pacman.conf is the owner's.
warn_arch_userspace_not_held() {
  local nv_pkg="" nv_ver="" held
  # pacman answers with the package that provides the name: that one is the package to hold
  read -r nv_pkg nv_ver < <(pacman -Q nvidia-utils 2>/dev/null) || true
  nv_pkg="${nv_pkg:-nvidia-utils}"
  held="$(pacman-conf IgnorePkg 2>/dev/null || true)"   # one name a line; read whole before it is searched
  if grep -qxF "$nv_pkg" <<<"$held"; then
    ok "${nv_pkg} ${nv_ver:-(version not known)} is held by the IgnorePkg line in /etc/pacman.conf"
    return 0
  fi
  warn "${nv_pkg} ${nv_ver:-(version not known)} is not held: a later 'pacman -Syu' replaces it, and nvidia_rs may have no firmware profile for the new release. To hold it, add the line 'IgnorePkg = ${nv_pkg}' to /etc/pacman.conf"
}

install_os_packages_arch() {
  say "Installing Arch Linux / Omarchy toolchain, kernel headers, Docker, NVIDIA userspace & CDI toolkit..."
  local hdr_pkg="linux-headers" krel kpkg
  krel="$(uname -r)"
  if command -v pacman >/dev/null 2>&1; then
    # The package that owns the running kernel names its headers (linux-lts, linux-zen, linux-omarchy, ...)
    if kpkg="$(pacman -Qqo "/usr/lib/modules/${krel}/vmlinuz" 2>/dev/null)"; then
      hdr_pkg="${kpkg}-headers"
    elif [ "$DRY_RUN" = "1" ]; then
      # A dry run prints the whole plan; it says here what would stop the real run
      warn "No installed package owns the running kernel ${krel} (kernel upgraded since boot?): a real run stops here until the machine is rebooted"
    else
      die "No installed package owns the running kernel ${krel} (kernel upgraded since boot?): reboot and re-run"
    fi
  else
    # Only reached by a dry run on a host without pacman
    case "$krel" in
      *-lts*)     hdr_pkg="linux-lts-headers" ;;
      *-zen*)     hdr_pkg="linux-zen-headers" ;;
      *-cachyos*) hdr_pkg="linux-cachyos-headers" ;;
    esac
  fi
  write_pre_blacklist_for_nvdriver
  # No -y: refreshing the database without -u upgrades the listed packages alone (a partial upgrade),
  # and -Syu would replace the kernel and the NVIDIA userspace underneath a running appliance.
  # An installed nvidia-utils is not named again: named, pacman replaces it with the release its database knows
  # by then, also against an IgnorePkg line (--noconfirm answers "Install anyway?" with yes).
  local -a nv_userspace=(nvidia-utils)
  if [ "$DRY_RUN" != "1" ] && pacman -Qq nvidia-utils >/dev/null 2>&1; then nv_userspace=(); fi
  run_cmd pacman -S --needed --noconfirm \
    base-devel dkms git curl python python-yaml binutils kmod zstd mokutil openssl \
    alsa-utils ufw jq iproute2 pciutils docker docker-compose \
    "${nv_userspace[@]}" nvidia-container-toolkit "$hdr_pkg" \
    || die "pacman could not install the packages: run 'pacman -Syu', reboot and re-run"
  if [ "$DRY_RUN" != "1" ] && [ ! -d "/usr/lib/modules/${krel}/build" ]; then
    die "Headers for the running kernel ${krel} are missing: run 'pacman -Syu', reboot and re-run"
  fi
  if [ "$DRY_RUN" != "1" ]; then
    warn_arch_userspace_not_held
  else
    printf '  [DRY-RUN] Name the installed nvidia-utils release and the pacman.conf line that would hold it (IgnorePkg = nvidia-utils); pacman.conf is not edited\n'
  fi
}

say "Phase 2/6: Installing OS Packages, Docker CE, NVIDIA Userspace & Headless Target"
case "$DISTRO_FAMILY" in
  debian|ubuntu) install_os_packages_apt ;;
  arch)          install_os_packages_arch ;;
esac

check_secure_boot_mok

say "Configuring headless multi-user.target boot (0 MiB GUI VRAM overhead) & Docker CDI runtime..."
run_cmd systemctl set-default multi-user.target
run_cmd systemctl enable --now docker.service
run_cmd nvidia-ctk runtime configure --runtime=docker
if [ "$DRY_RUN" != "1" ]; then
  systemctl reload-or-restart docker.service || true
fi

# ------------------------------------------------------------------------------
# Phase 3: Clean-Room Rust Open-Source Driver (`nvdriver` / `nvidia_rs.ko`)
# ------------------------------------------------------------------------------
say "Phase 3/6: Building & Activating Open-Source Rust GPU Driver (nvdriver / nvidia_rs)"

install_nvdriver_helpers() {
  run_cmd install -d -m 0755 /usr/local/sbin
  for helper in nvdriver-bind-dev-nodes nvdriver-cdi-patch nvdriver-extract-gsp-boot-ucode; do
    if [ -f "${FILES_DIR}/sbin/${helper}" ]; then
      run_cmd install -m 0755 -o root -g root "${FILES_DIR}/sbin/${helper}" "/usr/local/sbin/${helper}"
    fi
  done
  run_cmd install -m 0644 -o root -g root "${FILES_DIR}/systemd/nvdriver-devnodes.service" /etc/systemd/system/nvdriver-devnodes.service
  run_cmd install -m 0644 -o root -g root "${FILES_DIR}/systemd/nvidia-cdi-refresh.service" /etc/systemd/system/nvidia-cdi-refresh.service
  if [ -f "${FILES_DIR}/systemd/nvidia-persistenced-nvdriver.conf" ]; then
    run_cmd install -d -m 0755 /etc/systemd/system/nvidia-persistenced.service.d
    run_cmd install -m 0644 -o root -g root "${FILES_DIR}/systemd/nvidia-persistenced-nvdriver.conf" \
      /etc/systemd/system/nvidia-persistenced.service.d/10-nvdriver.conf
  fi
}

# Stage NVIDIA 580.178.04 GSP boot microcode (ga102, ad102, gb202, gb20b) into /lib/firmware/nvidia
# from NVIDIA's signed 580.178.04 open-kernel RM object (without installing stock nvidia-open DKMS).
stage_nvdriver_gsp_boot_firmware() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '  [DRY-RUN] Stage NVIDIA 580.178.04 GSP boot ucode (ga102, ad102, gb202, gb20b) into /lib/firmware/nvidia\n'
    return 0
  fi
  if [ "$DISTRO_FAMILY" = "debian" ] && command -v dpkg >/dev/null 2>&1 && ! dpkg -s firmware-nvidia-graphics >/dev/null 2>&1; then
    if command -v apt-cache >/dev/null 2>&1 && apt-cache show firmware-nvidia-graphics >/dev/null 2>&1; then
      DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends firmware-nvidia-graphics \
        || warn "Could not install firmware-nvidia-graphics from Debian non-free-firmware"
    fi
  fi
  if compgen -G "/lib/firmware/nvidia/ga102/gsp/bootloader-580.bin*" >/dev/null \
    && compgen -G "/lib/firmware/nvidia/ad102/gsp/bootloader-580.bin*" >/dev/null \
    && compgen -G "/lib/firmware/nvidia/ad102/gsp/booter_load-580.bin*" >/dev/null \
    && compgen -G "/lib/firmware/nvidia/ad102/gsp/booter_unload-580.bin*" >/dev/null \
    && compgen -G "/lib/firmware/nvidia/ad102/gsp/scrubber-580.bin*" >/dev/null \
    && compgen -G "/lib/firmware/nvidia/gb202/gsp/bootloader-580.bin*" >/dev/null \
    && compgen -G "/lib/firmware/nvidia/gb202/gsp/fmc-580.bin*" >/dev/null \
    && compgen -G "/lib/firmware/nvidia/gb20b/gsp/fmc-580.bin*" >/dev/null; then
    ok "NVIDIA 580 GSP boot ucode (ga102/ad102/gb202/gb20b) already present in /lib/firmware/nvidia"
    return 0
  fi
  local extractor="${FILES_DIR}/sbin/nvdriver-extract-gsp-boot-ucode"
  [ -f "$extractor" ] || { warn "Missing ${extractor}; relying on nvdriver ./install.sh firmware staging"; return 0; }

  local nv_ver="580.178.04" open_deb_arch="amd64" expected_sha=""
  case "$ARCH_UNAME" in
    x86_64)  open_deb_arch="amd64"; expected_sha="43d59d125312df2cfed9231deb1b77a4dd17fa142470a1f9e46e08eff9a046e5" ;;
    aarch64) open_deb_arch="arm64"; expected_sha="991f92cb220eeb9d9015db17796e89fc0b9ec02b007ad336d07e1a19c9204969" ;;
    *)       return 0 ;;
  esac

  local fw_tmp rm_obj="" cand actual_sha=""
  fw_tmp="$(mktemp -d)"
  chmod 0700 "$fw_tmp"
  for cand in \
    "${SCRIPT_DIR}/vendor/nv-open-${nv_ver}-kernel.o_binary" \
    "/usr/src/nvidia-${nv_ver}/kernel-open/nvidia/nv-kernel.o_binary" \
    "/usr/src/nvidia-${nv_ver}/nvidia/nv-kernel.o_binary"; do
    if [ -r "$cand" ] && python3 -I "$extractor" --rm-object "$cand" --chip all --out-dir "${fw_tmp}/verify" >/dev/null 2>&1; then
      rm_obj="$cand"
      break
    fi
  done

  if [ -z "$rm_obj" ]; then
    say "Fetching NVIDIA ${nv_ver} open-kernel GSP boot ucode archive (~7.9 MB)..."
    local deb_url="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/${CUDA_REPO_ARCH}/nvidia-kernel-source-580-open_${nv_ver}-1ubuntu1_${open_deb_arch}.deb"
    if curl -fsSL --retry 3 "$deb_url" -o "${fw_tmp}/open-src.deb" 2>/dev/null; then
      mkdir -p "${fw_tmp}/deb"
      if ( cd "${fw_tmp}/deb" && ar x "${fw_tmp}/open-src.deb" && tar -xf data.tar.* ); then
        cand="${fw_tmp}/deb/usr/src/nvidia-${nv_ver}/nvidia/nv-kernel.o_binary"
        if [ -r "$cand" ]; then
          actual_sha="$(sha256sum "$cand" | awk '{print $1}')"
          if [ "$actual_sha" = "$expected_sha" ]; then
            rm_obj="$cand"
          else
            warn "SHA-256 mismatch on ${deb_url} nv-kernel.o_binary (got ${actual_sha}, expected ${expected_sha})"
          fi
        fi
      fi
    fi
  fi

  if [ -z "$rm_obj" ]; then
    local run_url="https://us.download.nvidia.com/XFree86/Linux-${ARCH_UNAME}/${nv_ver}/NVIDIA-Linux-${ARCH_UNAME}-${nv_ver}.run"
    say "Falling back to official NVIDIA ${nv_ver} archive for open-kernel GSP boot ucode..."
    if curl -fsSL --retry 3 "$run_url" -o "${fw_tmp}/nv.run" 2>/dev/null; then
      local skip
      skip="$(head -n 40 "${fw_tmp}/nv.run" | sed -n 's/^skip=\([0-9][0-9]*\)$/\1/p' | head -n 1)"
      if [ -n "$skip" ] && tail -n +"$skip" "${fw_tmp}/nv.run" | zstd -dc | tar -x -C "$fw_tmp" --no-same-owner "kernel-open/nvidia/nv-kernel.o_binary" 2>/dev/null; then
        cand="${fw_tmp}/kernel-open/nvidia/nv-kernel.o_binary"
        if [ -r "$cand" ]; then
          actual_sha="$(sha256sum "$cand" | awk '{print $1}')"
          [ "$actual_sha" = "$expected_sha" ] && rm_obj="$cand"
        fi
      fi
    fi
  fi

  if [ -n "$rm_obj" ]; then
    install -d -m 0755 /lib/firmware/nvidia
    if python3 -I "$extractor" --rm-object "$rm_obj" --chip all --out-dir /lib/firmware/nvidia >/dev/null; then
      ok "Staged SHA-256-verified NVIDIA ${nv_ver} GSP boot ucode (ga102, ad102, gb202, gb20b)"
    else
      warn "Could not extract NVIDIA ${nv_ver} GSP boot ucode into /lib/firmware/nvidia"
    fi
  else
    warn "Could not fetch NVIDIA ${nv_ver} open-kernel RM object for GSP boot ucode extraction"
  fi
  rm -rf "$fw_tmp"
}

try_unload_nouveau_for_nvdriver() {
  [ "$DRY_RUN" != "1" ] || return 0
  if grep -q '^nouveau ' /proc/modules 2>/dev/null; then
    if modprobe -r nouveau 2>/dev/null && ! grep -q '^nouveau ' /proc/modules 2>/dev/null; then
      ok "Unloaded conflicting nouveau module before activating nvidia_rs"
    else
      warn "nouveau currently holds the boot framebuffer (fb0); blacklisting nouveau in GRUB & initramfs for next boot"
    fi
  fi
}

configure_boot_nouveau_blacklist_and_initramfs() {
  if [ "$DRY_RUN" = "1" ]; then
    printf '  [DRY-RUN] Blacklist nouveau in /etc/default/grub (if present) and rebuild initramfs for nvdriver\n'
    return 0
  fi
  install -d -m 0755 /etc/modprobe.d
  if [ ! -f /etc/modprobe.d/keystone-blacklist-nouveau.conf ]; then
    cat > /etc/modprobe.d/keystone-blacklist-nouveau.conf <<'EOF'
# Managed by Keystone AI Appliance — keep nouveau out of early boot & initramfs
blacklist nouveau
blacklist lbm-nouveau
options nouveau modeset=0
alias nouveau off
alias lbm-nouveau off
install nouveau /bin/false
EOF
  fi
  if [ ! -f /etc/modprobe.d/zz-nvdriver-fbdev.conf ]; then
    cat > /etc/modprobe.d/zz-nvdriver-fbdev.conf <<'EOF'
# Enable DRM fbdev console emulation & simpledrm/efifb handoff for native monitor tty1/tty8 resolution
options nvidia_rs_drm modeset=1 fbdev=1
EOF
  fi
  if [ -f /etc/default/grub ] && ! grep -q 'modprobe\.blacklist=nouveau' /etc/default/grub; then
    sed -i 's/^\(GRUB_CMDLINE_LINUX_DEFAULT="[^"]*\)"/\1 nouveau.modeset=0 modprobe.blacklist=nouveau"/' /etc/default/grub
    if command -v update-grub >/dev/null 2>&1; then
      update-grub >/dev/null 2>&1 || warn "update-grub failed; run 'sudo update-grub' manually before rebooting"
    elif command -v grub-mkconfig >/dev/null 2>&1 && [ -d /boot/grub ]; then
      grub-mkconfig -o /boot/grub/grub.cfg >/dev/null 2>&1 || true
    fi
  fi
  if command -v update-initramfs >/dev/null 2>&1; then
    say "Rebuilding initramfs so nouveau blacklist & nvidia_rs autoload apply in early boot..."
    update-initramfs -u || warn "update-initramfs -u reported an error"
  elif command -v mkinitcpio >/dev/null 2>&1; then
    say "Rebuilding Arch initramfs (mkinitcpio -P) for nvdriver..."
    mkinitcpio -P || warn "mkinitcpio -P reported an error"
  elif command -v dracut >/dev/null 2>&1; then
    say "Rebuilding dracut initramfs for nvdriver..."
    dracut --force --regenerate-all || warn "dracut --force reported an error"
  fi
}

# Names of the running containers on the nvidia runtime, whatever they are called: they hold /dev/nvidia*
running_gpu_containers() {
  local c
  docker ps --format '{{.Names}}' 2>/dev/null | while read -r c; do
    if [ "$(docker inspect -f '{{.HostConfig.Runtime}}' "$c" 2>/dev/null)" = "nvidia" ]; then
      printf '%s\n' "$c"
    fi
  done
}

# install.sh unloads nvidia_rs in one attempt, and that fails while anything holds /dev/nvidia*. The tty1
# console is one of those: it polls nvidia-smi. Phase 6 and the last line of this script start it all again.
stop_gpu_users_for_driver_swap() {
  local others
  local -a left=()
  if systemctl is-active --quiet keystone-tty1.service; then TTY1_STOPPED=1; fi
  if systemctl is-active --quiet keystone.service; then WAS_RUNNING=1; STACK_STOPPED=1; fi
  systemctl stop keystone-tty1.service 2>/dev/null || true
  systemctl stop keystone.service 2>/dev/null || true
  # What still runs on the nvidia runtime now is not managed by keystone.service (further AI Ports)
  mapfile -t GPU_CONTAINERS < <(running_gpu_containers)
  [ "${#GPU_CONTAINERS[@]}" -eq 0 ] || docker stop "${GPU_CONTAINERS[@]}" >/dev/null 2>&1 || true
  # The stops are not trusted (a unit that is not loaded fails its stop, too). What counts is that nothing is
  # left on the GPUs: install.sh would unbind them and then fail to unload the module.
  mapfile -t left < <(running_gpu_containers)
  [ "${#left[@]}" -eq 0 ] || die "Still running on the nvidia runtime: ${left[*]}. nvidia_rs was not touched; stop them and run the installer again."
  others="${GPU_CONTAINERS[*]}"
  warn "Stopped to replace nvidia_rs: keystone-tty1.service, keystone.service${others:+, ${others}}. Phase 6 starts them again. Should the installer be killed before that, run: systemctl start keystone.service${others:+ && docker start ${others}}"
}

# Whatever ends the installer after that stop and before its last line (a failed driver install, a failed
# later phase, Ctrl+C), tty1 must not stay dark and the stack must not stay down. Starting the console also
# starts keystone.service (Wants=).
restart_tty1_console_on_exit() {
  # A dropped session ends the installer with its terminal, or the `| tee` behind it, gone. Neither a second
  # signal nor a message that cannot be written (errexit, SIGPIPE) may end this handler before the starts below.
  trap '' HUP INT TERM PIPE
  set +e
  local others="${GPU_CONTAINERS[*]}"
  if [ -n "${NV_STAGE_KEPT:-}" ] && [ -n "${NV_STAGE_DIR:-}" ] && [ -d "$NV_STAGE_KEPT" ]; then
    # The new source was not fetched or did not build: DKMS keeps the tree of the driver that is loaded.
    # -T: never into a folder that could not be removed
    rm -rf "$NV_STAGE_DIR"
    mv -T "$NV_STAGE_KEPT" "$NV_STAGE_DIR"
  fi
  if [ "$TTY1_STOPPED" = "1" ]; then
    warn "The installer ended early: starting the tty1 console again, and with it keystone.service"
    systemctl --no-block start keystone-tty1.service 2>/dev/null || true
  elif [ "$STACK_STOPPED" = "1" ]; then
    # No console was running that would pull the stack in
    warn "The installer ended early: starting keystone.service again"
    systemctl --no-block start keystone.service 2>/dev/null || true
  fi
  if [ -n "$others" ]; then
    # Only named: they need the CDI spec that the start of keystone.service regenerates, and that start is not awaited
    warn "Not started again by the installer: ${others}. Once keystone.service is up, run: docker start ${others}"
  fi
  # Once: a signal trap has run this by the time the EXIT trap comes to it
  TTY1_STOPPED=0
  STACK_STOPPED=0
  GPU_CONTAINERS=()
}
trap restart_tty1_console_on_exit EXIT
# A session that drops sends SIGHUP twice within moments (the kernel, then the login shell), and a bash that is
# ending on one signal ends at once on the next: the handler would never get to its starts. As traps the signals
# are taken behind the command that is running, and each runs the handler to its end before it leaves: also when
# it arrives while the handler is already running for another reason (a failed command, a closed pipe).
end_on_signal() {
  restart_tty1_console_on_exit
  exit "$1"
}
trap 'end_on_signal 129' HUP
trap 'end_on_signal 130' INT
trap 'end_on_signal 143' TERM

# DKMS rebuilds nvidia_rs at a kernel update, also from jobs that have neither HOME nor root's PATH
# (unattended-upgrades). The driver's Makefile finds cargo, rustc and rustup on PATH or under $HOME/.cargo/bin only.
link_rust_tools_for_dkms() {
  local cargo_home="${CARGO_HOME:-/root/.cargo}" tool dest
  if [ "$DRY_RUN" = "1" ]; then
    printf '  [DRY-RUN] Link cargo, rustc and rustup from %s/bin into /usr/local/bin for the DKMS rebuilds, where no program of that name is\n' "$cargo_home"
    return 0
  fi
  for tool in cargo rustc rustup; do
    dest="/usr/local/bin/${tool}"
    # Never over a program of that name that somebody else put there; a link that leads nowhere is replaced
    if [ -x "${cargo_home}/bin/${tool}" ] && [ ! -e "$dest" ]; then
      ln -sfn "${cargo_home}/bin/${tool}" "$dest"
    fi
  done
}

# Also expose CARGO_HOME, RUSTUP_HOME, and /usr/local/bin through DKMS's build_environment hook (DKMS 3.3.0+) AND
# link fallback shims into /usr/bin where absent (for the DKMS 3.0 and 3.2 of Debian 12, Ubuntu 24.04 and Debian 13,
# which ignore build_environment) so kernel postinst jobs with stripped PATH=/usr/sbin:/usr/bin:/sbin:/bin still
# find rustc.
configure_dkms_rust_env() {
  local cargo_home="${CARGO_HOME:-/root/.cargo}" rustup_home="${RUSTUP_HOME:-/root/.rustup}" tool dest
  if [ "$DRY_RUN" = "1" ]; then
    [ "$DISTRO_FAMILY" = "arch" ] || printf '  [DRY-RUN] Link cargo, rustc and rustup from %s/bin into /usr/bin, where no program of that name is: apt gives DKMS a PATH without /usr/local/bin\n' "$cargo_home"
    printf '  [DRY-RUN] With rustc in %s/bin, write /etc/dkms/keystone-nvdriver-build.env and set it as build_environment= of DKMS (3.3.0 and later), unless another is set\n' "$cargo_home"
    return 0
  fi
  [ -x "${cargo_home}/bin/rustc" ] || return 0
  for tool in cargo rustc rustup; do
    dest="/usr/bin/${tool}"
    # Not on Arch: its DKMS reads build_environment, and pacman refuses to install its rust or rustup package
    # over a file that no package owns
    if [ "$DISTRO_FAMILY" != "arch" ] && [ -x "${cargo_home}/bin/${tool}" ] && [ ! -e "$dest" ]; then
      ln -sfn "${cargo_home}/bin/${tool}" "$dest"
    fi
  done
  install -d -m 0755 /etc/dkms/framework.conf.d
  cat > /etc/dkms/keystone-nvdriver-build.env <<EOF
export CARGO_HOME="\${CARGO_HOME:-${cargo_home}}"
export RUSTUP_HOME="\${RUSTUP_HOME:-${rustup_home}}"
case ":\${PATH:-}:" in
  *:/usr/local/bin:*) ;;
  *) export PATH="/usr/local/bin:\${PATH:-/usr/sbin:/usr/bin:/sbin:/bin}" ;;
esac
case ":\${PATH}:" in
  *:${cargo_home}/bin:*) ;;
  *) export PATH="${cargo_home}/bin:\${PATH}" ;;
esac
EOF
  chmod 0644 /etc/dkms/keystone-nvdriver-build.env
  if ! grep -qs '^[[:space:]]*build_environment=' /etc/dkms/framework.conf /etc/dkms/framework.conf.d/*.conf 2>/dev/null; then
    printf 'build_environment="/etc/dkms/keystone-nvdriver-build.env"\n' \
      > /etc/dkms/framework.conf.d/keystone-nvdriver-env.conf
    chmod 0644 /etc/dkms/framework.conf.d/keystone-nvdriver-env.conf
  fi
}

# Rebuilding unbinds the GPUs and unloads nvidia_rs, which fails under running GPU containers.
if [ "$SKIP_NVDRIVER" != "1" ] && [ "$REINSTALL_NVDRIVER" != "1" ] && [ -d "$NVIDIA_RS_SYSFS" ]; then
  ok "nvidia_rs is already loaded; keeping the running driver (--reinstall-nvdriver rebuilds it and stops the AI stack)"
  if [ -n "$NVDRIVER_SRC" ] || [ "$GSP_PROFILE" != "auto" ]; then
    warn "--nvdriver-src and --gsp-profile are ignored while nvidia_rs is loaded; add --reinstall-nvdriver to apply them"
  fi
  link_rust_tools_for_dkms
  SKIP_NVDRIVER=1
  configure_dkms_rust_env
fi

if [ "$SKIP_NVDRIVER" = "1" ]; then
  ok "Skipping nvdriver build; installing CDI & devnode systemd units"
  install_nvdriver_helpers
else
  stage_nvdriver_gsp_boot_firmware
  try_unload_nouveau_for_nvdriver
  # Resolve bundled vendor archive/dir if --nvdriver-src was not explicitly given
  if [ -z "$NVDRIVER_SRC" ]; then
    if [ -f "${SCRIPT_DIR}/vendor/nvdriver.tar.zst" ]; then
      NVDRIVER_SRC="${SCRIPT_DIR}/vendor/nvdriver.tar.zst"
    elif [ -d "${SCRIPT_DIR}/vendor/nvdriver" ]; then
      NVDRIVER_SRC="${SCRIPT_DIR}/vendor/nvdriver"
    else
      NVDRIVER_SRC="$NVDRIVER_GIT_URL"
    fi
  fi

  # Ensure Rust bare-metal toolchain (rustup) is available for root build
  export CARGO_HOME="${CARGO_HOME:-/root/.cargo}"
  export RUSTUP_HOME="${RUSTUP_HOME:-/root/.rustup}"
  export PATH="${CARGO_HOME}/bin:${PATH}"
  if ! command -v rustup >/dev/null 2>&1; then
    say "Installing rustup bare-metal compiler toolchain..."
    if [ "$DRY_RUN" != "1" ]; then
      curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    else
      printf '  [DRY-RUN] Install rustup minimal toolchain into %s\n' "$RUSTUP_HOME"
    fi
  fi
  configure_dkms_rust_env
  link_rust_tools_for_dkms

  NV_STAGE_DIR="/usr/src/nvdriver-0.4.0"
  # Where --reinstall-nvdriver sets the tree of the loaded driver aside. Hidden: at a kernel update pacman's DKMS
  # hook on Arch builds every visible folder beside this one that holds a dkms.conf as a driver of its own.
  NV_STAGE_ASIDE="${NV_STAGE_DIR%/*}/.${NV_STAGE_DIR##*/}.kept"
  say "Staging nvdriver source (${NVDRIVER_SRC}) -> ${NV_STAGE_DIR} ..."
  if [ "$DRY_RUN" != "1" ]; then
    if [ "$REINSTALL_NVDRIVER" = "1" ]; then
      # DKMS rebuilds the loaded driver from this tree at a kernel update: it is set aside until the new source
      # has built, and the exit handler puts it back. A tree that a killed run left set aside is that one.
      NV_STAGE_KEPT="$NV_STAGE_ASIDE"
      [ -d "$NV_STAGE_KEPT" ] || [ ! -f "${NV_STAGE_DIR}/dkms.conf" ] || mv "$NV_STAGE_DIR" "$NV_STAGE_KEPT"
    fi
    rm -rf "$NV_STAGE_DIR"
    mkdir -p "$NV_STAGE_DIR"
    if [ -d "$NVDRIVER_SRC" ]; then
      cp -a "${NVDRIVER_SRC}/." "$NV_STAGE_DIR/"
    elif [ -f "$NVDRIVER_SRC" ]; then
      tar -I zstd -xf "$NVDRIVER_SRC" -C "$NV_STAGE_DIR" --no-same-owner
    else
      git clone --depth 1 "$NVDRIVER_SRC" "$NV_STAGE_DIR"
    fi
    # root builds from this tree now and DKMS again at every kernel upgrade: no other account may own it
    # (cp -a and the bundle keep the uid of whoever built the bundle).
    chown -hR root:root "$NV_STAGE_DIR"
    # Nor may another account write to it: cp -a and tar also keep the mode bits, world-writable ones included
    chmod -R go-w "$NV_STAGE_DIR"

    (
      cd "$NV_STAGE_DIR"
      rustup target add "$RUST_BARE_TARGET"
      if [ -f tools/install_preflight.py ]; then
        python3 tools/install_preflight.py || true
      fi
      if [ "$REINSTALL_NVDRIVER" = "1" ]; then
        # The build install.sh starts with (a plain `make modules`). Done here it runs while the AI stack is
        # still up, install.sh then finds it finished, and a failed build ends the installer with nothing stopped.
        make modules || die "nvdriver did not build; nothing was stopped and the running driver is untouched"
      fi
    )
    if [ "$REINSTALL_NVDRIVER" = "1" ]; then
      # It built: from here on DKMS has the new tree, whatever becomes of the vendor script. The old one is renamed
      # and forgotten before it is removed: a removal that is cut short must not leave half a tree that the exit
      # handler, or the next --reinstall-nvdriver, puts back over the new one.
      rm -rf "${NV_STAGE_ASIDE}.gone" \
        || die "${NV_STAGE_ASIDE}.gone, left by an earlier run, cannot be removed: remove it by hand and run the installer again. Nothing was stopped and the running driver is untouched"
      [ ! -d "$NV_STAGE_KEPT" ] || mv -T "$NV_STAGE_KEPT" "${NV_STAGE_ASIDE}.gone"
      NV_STAGE_KEPT=""
      rm -rf "${NV_STAGE_ASIDE}.gone" || true
      stop_gpu_users_for_driver_swap
    fi
    (
      cd "$NV_STAGE_DIR"
      LOAD_DESKTOP_KMS="${NV_LOAD_KMS:-0}" \
      BUILD_BRIDGES=0 \
      AUTOLOAD=1 \
      CONFIGURE_MODPROBE=1 \
      CONFIGURE_UDEV=1 \
      BIND_DEV_NODES=1 \
      SKIP_VOLTA_FOREVER=1 \
      MODPROBE_ARGS="uvm_sysfs_compat=1 runtime_engines=1 pci_target=* ga10x_gsp_rm=${GSP_PROFILE}" \
      ./install.sh
    )
    # The driver of this tree is installed now. A tree that a killed --reinstall-nvdriver left set aside belonged
    # to the one it replaced: a later run must not put that back. Renamed before it is removed, as above: half of
    # it under the name of the tree to keep is what the next --reinstall-nvdriver would put back. And so is the
    # whole of it: where it cannot be renamed (a leftover that stays) its removal is tried under its own name.
    # Only there can a part of it stay under that name, when that removal fails part way or is cut short: the
    # driver is installed, so the run goes on and says what is left, unless the signal ended the run as well.
    rm -rf "${NV_STAGE_ASIDE}.gone" || true
    [ ! -d "$NV_STAGE_ASIDE" ] || mv -T "$NV_STAGE_ASIDE" "${NV_STAGE_ASIDE}.gone" || rm -rf "$NV_STAGE_ASIDE" || true
    rm -rf "${NV_STAGE_ASIDE}.gone" || true
    [ ! -d "$NV_STAGE_ASIDE" ] || warn "${NV_STAGE_ASIDE}, left by an earlier run, could not be removed. Remove it by hand: the next --reinstall-nvdriver would take it for the source tree of the loaded driver"

    if command -v dkms >/dev/null 2>&1 && [ -f "${NV_STAGE_DIR}/dkms.conf" ]; then
      dkms add -m nvdriver -v 0.4.0 2>/dev/null || true
      # `dkms add` also fails for a tree that is registered already: what counts is what DKMS lists. Read whole
      # before it is searched: grep -q leaves at the first line, and DKMS, with a line per kernel still to write,
      # would end on the closed pipe and fail the pipeline.
      nv_dkms_listed="$(dkms status nvdriver/0.4.0 2>/dev/null || true)"
      if grep -q '^nvdriver' <<<"$nv_dkms_listed"; then
        ok "Registered nvdriver 0.4.0 with DKMS for automatic security kernel rebuilds"
      else
        warn "nvdriver 0.4.0 is NOT registered with DKMS: a kernel update will come up without nvidia_rs until 'dkms add -m nvdriver -v 0.4.0' works or this installer is run again with --reinstall-nvdriver"
      fi
    fi
  else
    printf '  [DRY-RUN] Stage %s -> %s, add target %s, run ./install.sh (ga10x_gsp_rm=%s), and register DKMS\n' \
      "$NVDRIVER_SRC" "$NV_STAGE_DIR" "$RUST_BARE_TARGET" "$GSP_PROFILE"
    if [ "$REINSTALL_NVDRIVER" = "1" ]; then
      printf '  [DRY-RUN] Before ./install.sh: make modules, then stop keystone-tty1.service, keystone.service and every running container on the nvidia runtime; Phase 6 starts them again\n'
    fi
  fi

  install_nvdriver_helpers
fi

configure_boot_nouveau_blacklist_and_initramfs

if [ "$DRY_RUN" != "1" ]; then
  systemctl daemon-reload
  systemctl reset-failed nvidia-persistenced.service 2>/dev/null || true
  if grep -q '^nouveau ' /proc/modules 2>/dev/null && [ ! -c /dev/nvidia-rs-rmapi-ctl ]; then
    systemctl enable nvdriver-devnodes.service nvidia-cdi-refresh.service nvidia-persistenced.service || true
    warn "nouveau is still bound to the GPU on this boot; nvdriver-devnodes, CDI refresh & nvidia-persistenced are enabled and will start cleanly on reboot"
  else
    systemctl enable --now nvdriver-devnodes.service || true
    systemctl enable --now nvidia-cdi-refresh.service || true
    systemctl enable --now nvidia-persistenced.service || true
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L || warn "nvidia-smi did not list GPUs yet (a reboot may be required if switching from nouveau/stock driver)"
  fi
else
  printf '  [DRY-RUN] Enable nvdriver-devnodes.service, nvidia-cdi-refresh.service, nvidia-persistenced.service\n'
fi

# ------------------------------------------------------------------------------
# Phase 4: Deploy Keystone Appliance Files into /opt/keystone
# ------------------------------------------------------------------------------
say "Phase 4/6: Deploying Keystone CUDA Appliance Stack into ${INSTALL_DIR}"

run_cmd install -d -m 0755 "${INSTALL_DIR}" "${INSTALL_DIR}/gpu_all" "${INSTALL_DIR}/scripts" "${INSTALL_DIR}/sounds" "${INSTALL_DIR}/ollama"
# Created once and never re-moded: PostgreSQL does not start on a data directory that is not 0700 or 0750
[ -d "${INSTALL_DIR}/pgdata" ] || run_cmd install -d -m 0755 "${INSTALL_DIR}/pgdata"
# The Whisper (speaches) container runs as uid 1000 without capabilities and downloads into this bind mount
run_cmd install -d -m 0755 -o 1000 -g 1000 "${INSTALL_DIR}/whisper-cache"
run_cmd install -d -m 0700 -o 10001 -g 10001 "${INSTALL_DIR}/state" "${INSTALL_DIR}/state/models" "${INSTALL_DIR}/state/aiport" "${INSTALL_DIR}/state/interview" "${INSTALL_DIR}/state-aiport-2"
run_cmd install -d -m 0700 "${APPLIANCE_ETC}"
run_cmd install -d -m 0755 /usr/local/lib/keystone-appliance /usr/local/bin

for cf in docker-compose.yml docker-compose.cuda.yml docker-compose.whisper.yml docker-compose.ollama.yml docker-compose.aiport.yml docker-compose.mediamtx.yml config.default.yaml; do
  run_cmd install -m 0644 -o root -g root "${FILES_DIR}/compose/${cf}" "${INSTALL_DIR}/${cf}"
done

run_cmd install -m 0644 -o root -g root "${FILES_DIR}/gpu_all/sitecustomize.py" "${INSTALL_DIR}/gpu_all/sitecustomize.py"
for wav in shutdown-voice.wav beep-tick.wav; do
  run_cmd install -m 0644 -o root -g root "${FILES_DIR}/sounds/${wav}" "${INSTALL_DIR}/sounds/${wav}"
done

# Optional air-gapped model cache copy if vendor/models-cache was bundled
if [ -d "${SCRIPT_DIR}/vendor/models-cache" ]; then
  say "Restoring bundled offline AI model caches..."
  if [ "$DRY_RUN" != "1" ]; then
    [ -d "${SCRIPT_DIR}/vendor/models-cache/onnx" ] && cp -a "${SCRIPT_DIR}/vendor/models-cache/onnx/." "${INSTALL_DIR}/state/models/"
    [ -d "${SCRIPT_DIR}/vendor/models-cache/whisper-cache" ] && cp -a "${SCRIPT_DIR}/vendor/models-cache/whisper-cache/." "${INSTALL_DIR}/whisper-cache/"
    [ -d "${SCRIPT_DIR}/vendor/models-cache/ollama" ] && cp -a "${SCRIPT_DIR}/vendor/models-cache/ollama/." "${INSTALL_DIR}/ollama/"
    chown -R 10001:10001 "${INSTALL_DIR}/state"
    # cp -a carries over whatever owner the bundle was extracted with
    chown -hR 1000:1000 "${INSTALL_DIR}/whisper-cache"
  else
    printf '  [DRY-RUN] Copy offline bundled model caches into %s\n' "$INSTALL_DIR"
  fi
fi

# Install appliance libraries and executables
run_cmd install -m 0644 -o root -g root "${FILES_DIR}/lib/keystone_config_lib.py" /usr/local/lib/keystone-appliance/keystone_config_lib.py
run_cmd install -m 0644 -o root -g root "${FILES_DIR}/lib/keystone_network_lib.py" /usr/local/lib/keystone-appliance/keystone_network_lib.py
run_cmd install -m 0644 -o root -g root "${FILES_DIR}/lib/interview_report_lib.py" /usr/local/lib/keystone-appliance/interview_report_lib.py
run_cmd install -m 0644 -o root -g root "${FILES_DIR}/lib/interview_report_lib.py" "${INSTALL_DIR}/scripts/interview_report_lib.py"
run_cmd install -m 0644 -o root -g root "${FILES_DIR}/lib/mediamtx_hub_lib.py"     /usr/local/lib/keystone-appliance/mediamtx_hub_lib.py
run_cmd install -m 0644 -o root -g root "${FILES_DIR}/lib/mediamtx_hub_lib.py"     "${INSTALL_DIR}/scripts/mediamtx_hub_lib.py"
run_cmd install -m 0644 -o root -g root "${FILES_DIR}/lib/web_console_lib.py"      /usr/local/lib/keystone-appliance/web_console_lib.py
run_cmd install -m 0644 -o root -g root "${FILES_DIR}/lib/web_console_lib.py"      "${INSTALL_DIR}/scripts/web_console_lib.py"
run_cmd install -m 0755 -o root -g root "${FILES_DIR}/bin/gpu-autoconfig.py"       /usr/local/bin/keystone-gpu-autoconfig
run_cmd install -m 0755 -o root -g root "${FILES_DIR}/bin/vram-warmup.py"          /usr/local/bin/keystone-vram-warmup
run_cmd install -m 0755 -o root -g root "${FILES_DIR}/bin/prefetch-models.py"      /usr/local/bin/keystone-prefetch-models
run_cmd install -m 0755 -o root -g root "${FILES_DIR}/bin/keystone-config-ctl.py"  /usr/local/bin/keystone-config-ctl
run_cmd install -m 0755 -o root -g root "${FILES_DIR}/bin/keystone-tty1-console.py" /usr/local/bin/keystone-tty1-console
run_cmd install -m 0755 -o root -g root "${FILES_DIR}/bin/keystone-powerbtn.py"    /usr/local/bin/keystone-powerbtn
run_cmd install -m 0755 -o root -g root "${FILES_DIR}/bin/keystone-interview-portal.py" /usr/local/bin/keystone-interview-portal
run_cmd install -m 0755 -o root -g root "${FILES_DIR}/bin/keystone-interview-ctl.py"    /usr/local/bin/keystone-interview-ctl

# The network managers tty1 may change settings through. Without the option the file is left as it is.
if [ -n "$NETWORK_BACKENDS" ]; then
  if [ "$DRY_RUN" != "1" ]; then
    printf '%s\n' "${NETWORK_BACKENDS//,/$'\n'}" > "${APPLIANCE_ETC}/network-backends"
    chown root:root "${APPLIANCE_ETC}/network-backends"
    chmod 0644 "${APPLIANCE_ETC}/network-backends"
  else
    printf '  [DRY-RUN] Write %s/network-backends: %s\n' "$APPLIANCE_ETC" "$NETWORK_BACKENDS"
  fi
fi

# Initialize .env, config.yaml, and appliance.json (preserving existing settings on re-runs)
# An appliance.json from an earlier run: what tty1 shows afterwards is decided by it, not by this command line
WAS_INSTALLED=0
if [ -f "${APPLIANCE_ETC}/appliance.json" ]; then WAS_INSTALLED=1; fi
INIT_ARGS=(--keystone-dir "$INSTALL_DIR" init)
if [ -n "$CONTROLLER_IP" ]; then
  INIT_ARGS+=(--controller-ip "$CONTROLLER_IP" --mark-configured)
fi
if [ -n "$ADVERTISE_IP" ]; then
  INIT_ARGS+=(--advertise-ip "$ADVERTISE_IP")
fi
if [ "$DRY_RUN" != "1" ]; then
  /usr/bin/python3 /usr/local/bin/keystone-config-ctl "${INIT_ARGS[@]}"
  chown root:10001 "${INSTALL_DIR}/config.yaml" || true
  chmod 0640 "${INSTALL_DIR}/config.yaml"
  if [ -n "$INITIAL_PIN" ]; then
    /usr/bin/python3 /usr/local/bin/keystone-config-ctl pin --set "$INITIAL_PIN"
  fi
  /usr/bin/python3 /usr/local/bin/keystone-gpu-autoconfig --keystone-dir "$INSTALL_DIR" || true
  /usr/bin/python3 /usr/local/lib/keystone-appliance/mediamtx_hub_lib.py --keystone-dir "$INSTALL_DIR" ensure || true
  sed "s#/opt/keystone#${INSTALL_DIR}#g" "${FILES_DIR}/systemd/keystone-mediamtx.service" > /etc/systemd/system/keystone-mediamtx.service
  sed "s#/opt/keystone#${INSTALL_DIR}#g" "${FILES_DIR}/systemd/keystone-interview.service" > /etc/systemd/system/keystone-interview.service
  systemctl daemon-reload
  systemctl enable keystone-mediamtx.service keystone-interview.service 2>/dev/null || true
  systemctl restart keystone-mediamtx.service 2>/dev/null || warn "keystone-mediamtx.service did not start (see: journalctl -u keystone-mediamtx)"
  systemctl restart keystone-interview.service 2>/dev/null || warn "keystone-interview.service did not start (see: journalctl -u keystone-interview)"
else
  printf '  [DRY-RUN] keystone-config-ctl %s\n' "${INIT_ARGS[*]}"
  [ -n "$INITIAL_PIN" ] && printf '  [DRY-RUN] Set initial tty1 Admin PIN\n'
  printf '  [DRY-RUN] keystone-gpu-autoconfig --keystone-dir %s\n' "$INSTALL_DIR"
  printf '  [DRY-RUN] Install & enable keystone-mediamtx.service (MediaMTX Video Stream Hub)\n'
  printf '  [DRY-RUN] Install & enable keystone-interview.service (:8090 Interview Room Report Portal)\n'
fi

# ------------------------------------------------------------------------------
# Phase 5: Pull Containers & Pre-Download/Verify All 15 AI Models
# ------------------------------------------------------------------------------
say "Phase 5/6: Pulling Containers & Pre-Downloading All Keystone, Whisper & Ollama Models"

COMPOSE_CMD=(
  docker compose --project-directory "$INSTALL_DIR"
  -f "${INSTALL_DIR}/docker-compose.yml"
  -f "${INSTALL_DIR}/docker-compose.cuda.yml"
  -f "${INSTALL_DIR}/docker-compose.ollama.yml"
  -f "${INSTALL_DIR}/docker-compose.whisper.yml"
)

# With the database up, reconcile makes it follow this unit's .env (admin key, Protect access rule). It runs here,
# before Phase 6 starts or reloads keystone.service, and it always exits 0.
# 1: the GPU containers did not start, so the AI models are still to be downloaded (the last lines say it again)
MODELS_PENDING=0
if [ "$DRY_RUN" != "1" ]; then
  "${COMPOSE_CMD[@]}" pull
  if [ "$SKIP_MODEL_PREFETCH" = "1" ]; then
    warn "Skipped AI model pre-download (--skip-model-prefetch); models can be downloaded anytime from tty1 [6.Models]"
  elif ! "${COMPOSE_CMD[@]}" up -d postgres whisper ollama; then
    # Before the first reboot the GPUs may not be usable yet. The install goes on: the units and tty1 are still
    # to come, and Phase 6 reports a stack that does not start.
    MODELS_PENDING=1
    warn "The GPU containers did not start (GPU or driver not ready before a reboot?): skipped the AI model pre-download"
  fi
  if [ "$SKIP_MODEL_PREFETCH" = "1" ] || [ "$MODELS_PENDING" = "1" ]; then
    "${COMPOSE_CMD[@]}" up -d postgres || warn "The database did not start; keystone.service checks it again at its own start"
    /usr/bin/python3 /usr/local/bin/keystone-config-ctl --keystone-dir "$INSTALL_DIR" reconcile || true
  else
    /usr/bin/python3 /usr/local/bin/keystone-config-ctl --keystone-dir "$INSTALL_DIR" reconcile || true
    PREFETCH_FLAGS=(--keystone-dir "$INSTALL_DIR")
    [ "$INCLUDE_TURBO" = "1" ] && PREFETCH_FLAGS+=(--include-turbo)
    [ "$ALL_VLM" = "1" ] && PREFETCH_FLAGS+=(--all-vlm)
    /usr/bin/python3 /usr/local/bin/keystone-prefetch-models "${PREFETCH_FLAGS[@]}"
  fi
else
  printf '  [DRY-RUN] %s pull\n' "${COMPOSE_CMD[*]}"
  if [ "$SKIP_MODEL_PREFETCH" != "1" ]; then
    printf '  [DRY-RUN] Start postgres/whisper/ollama & run keystone-prefetch-models --keystone-dir %s --include-turbo --all-vlm\n' "$INSTALL_DIR"
  else
    printf '  [DRY-RUN] %s up -d postgres\n' "${COMPOSE_CMD[*]}"
  fi
  printf '  [DRY-RUN] /usr/bin/python3 /usr/local/bin/keystone-config-ctl --keystone-dir %s reconcile || true\n' "$INSTALL_DIR"
fi

# ------------------------------------------------------------------------------
# Phase 6: Systemd Services, 1-Second Voice Power Button & tty1 Monitor/Wizard
# ------------------------------------------------------------------------------
say "Phase 6/6: Enabling Systemd Units, 1s Voice Power Button & No-Login tty1 Console"

STACK_STATE="running"
if [ "$DRY_RUN" != "1" ]; then
  # The power key belongs to keystone-powerbtn. A keyboard's sleep, hibernate and restart keys would stop the
  # appliance without any confirmation, so logind ignores those as well.
  install -d -m 0755 /etc/systemd/logind.conf.d
  cat > /etc/systemd/logind.conf.d/10-ignore-power-button.conf <<'CONF'
[Login]
HandlePowerKey=ignore
HandlePowerKeyLongPress=ignore
HandleSuspendKey=ignore
HandleSuspendKeyLongPress=ignore
HandleHibernateKey=ignore
HandleHibernateKeyLongPress=ignore
HandleRebootKey=ignore
HandleRebootKeyLongPress=ignore
CONF

  # Ctrl+Alt+Del would reboot the appliance from the kiosk keyboard without a confirmation; 7 presses within
  # 2 s would force a reboot (systemd's preset can have linked the target to reboot.target, needing --force)
  systemctl mask ctrl-alt-del.target 2>/dev/null \
    || systemctl mask --force ctrl-alt-del.target \
    || warn "ctrl-alt-del.target could not be masked: Ctrl+Alt+Del still reboots the appliance"
  install -d -m 0755 /etc/systemd/system.conf.d
  printf '[Manager]\nCtrlAltDelBurstAction=none\n' > /etc/systemd/system.conf.d/10-keystone-ctrl-alt-del.conf

  # Render systemd units parameterized to INSTALL_DIR
  sed "s#/opt/keystone#${INSTALL_DIR}#g" "${FILES_DIR}/systemd/keystone.service"      > /etc/systemd/system/keystone.service
  sed "s#/opt/keystone#${INSTALL_DIR}#g" "${FILES_DIR}/systemd/keystone-tty1.service" > /etc/systemd/system/keystone-tty1.service
  sed "s#/opt/keystone#${INSTALL_DIR}#g" "${FILES_DIR}/systemd/keystone-powerbtn.service" > /etc/systemd/system/keystone-powerbtn.service

  systemctl daemon-reload

  # Enable all three units before anything is started or taken away: a failed start below then still
  # leaves the appliance enabled for the next boot, and the tty1 login prompt stays until the hand-over.
  systemctl enable keystone.service keystone-powerbtn.service keystone-tty1.service
  # On a re-run the daemon already runs, with the script it was started from: only a restart loads the new one
  systemctl try-restart keystone-powerbtn.service || true
  systemctl start keystone-powerbtn.service || warn "keystone-powerbtn.service did not start (see: journalctl -u keystone-powerbtn)"
  # logind stops handling the power key only when the daemon replacing it runs: without it nothing would
  if systemctl is-active --quiet keystone-powerbtn.service; then
    systemctl reload-or-restart systemd-logind.service 2>/dev/null || true
  else
    warn "keystone-powerbtn.service is not running, so systemd-logind was not reloaded: the power key keeps its present action until the next boot. Once the daemon runs, switch over with: sudo systemctl reload-or-restart systemd-logind.service"
  fi
  if systemctl is-active --quiet keystone.service; then
    # Re-run on a running appliance: a start would do nothing, the reload applies the new settings and files
    WAS_RUNNING=1
    systemctl reload keystone.service || { STACK_STATE="installed but NOT reloaded"; warn "keystone.service did not reload (see: journalctl -u keystone)"; }
  else
    systemctl start keystone.service || { STACK_STATE="installed but NOT started"; warn "keystone.service did not start (GPU or driver not ready?); it is enabled and starts on the next boot"; }
  fi
  # From here on the exit handler has nothing of the stack left to bring back
  STACK_STOPPED=0
  if [ "${#GPU_CONTAINERS[@]}" -gt 0 ]; then
    # The GPU containers --reinstall-nvdriver stopped itself: keystone.service does not manage them. They come
    # after its start, which regenerates the CDI spec for the new driver (keystone-gpu-autoconfig).
    docker start "${GPU_CONTAINERS[@]}" >/dev/null 2>&1 || warn "Not every GPU container came back; start them with: docker start ${GPU_CONTAINERS[*]}"
    GPU_CONTAINERS=()
  fi

  # Replace getty@tty1 while keeping tty2..tty6 available for local emergency root login. Only disabled
  # here: stopping it is left to the hand-over at the very end of this script.
  systemctl disable getty@tty1.service 2>/dev/null || true
else
  printf '  [DRY-RUN] Configure /etc/systemd/logind.conf.d/10-ignore-power-button.conf (logind ignores the power, sleep, hibernate and restart keys)\n'
  printf '  [DRY-RUN] systemctl mask ctrl-alt-del.target; write /etc/systemd/system.conf.d/10-keystone-ctrl-alt-del.conf (CtrlAltDelBurstAction=none)\n'
  printf '  [DRY-RUN] Install & enable keystone.service, keystone-powerbtn.service, keystone-tty1.service; (re)start keystone-powerbtn.service; start keystone.service, or reload it when it already runs; disable getty@tty1.service\n'
fi

say "Installation Complete!"
if [ -n "$CONTROLLER_IP" ]; then
  ok "Keystone AI Appliance is ${STACK_STATE} and pre-configured for Protect Console ${CONTROLLER_IP}."
  ok "Physical monitor tty1 now switches to the Live GPU & 15-Model NOC Dashboard ([4 / C] to Configure)."
elif [ "$WAS_RUNNING" = "1" ] || [ "$WAS_INSTALLED" = "1" ]; then
  # What tty1 shows after a re-run depends on the setup state on disk, not on this command line
  ok "Keystone AI Appliance is ${STACK_STATE}; this was a re-run, and every setting not given on the command line was kept."
  ok "Physical monitor tty1 now restarts its console with those settings."
elif [ -n "$INITIAL_PIN" ]; then
  ok "Physical monitor tty1 now switches to the Live Monitor with the line 'SETUP NOT FINISHED'."
  ok "Plug in a keyboard + monitor, press 4 or C and enter the admin PIN to open the First-Boot Guided Setup Wizard."
else
  ok "Physical monitor tty1 now switches to the First-Boot Guided Setup Wizard!"
  ok "Plug in a keyboard + monitor to configure Protect IP, AI Models, and optional PIN directly on tty1; the last line says what tty1 can do about the network."
fi
case "$STACK_STATE" in
  *"NOT started")  warn "The AI stack is ${STACK_STATE}. It starts on the next boot, or now with: sudo systemctl start keystone.service" ;;
  *"NOT reloaded") warn "The AI stack is ${STACK_STATE}: the new settings and files are not in effect yet. Apply them with: sudo systemctl reload keystone.service" ;;
esac
if [ "${MODELS_PENDING:-0}" = "1" ]; then
  warn "The AI models were not checked or downloaded in this run: the GPU containers did not start. Once the GPUs are usable (after a reboot, as a rule), download what is missing from tty1 [6.Models] or run this installer again."
fi

# Read-only: the installer never touches the network itself, it says whether tty1 can
if [ "$DRY_RUN" != "1" ]; then
  /usr/bin/python3 /usr/local/bin/keystone-config-ctl --keystone-dir "$INSTALL_DIR" net-status --line || true
else
  printf '  [DRY-RUN] Report which network manager configures the default-route interface (read-only)\n'
fi

# Hand tty1 over. This must stay the last command and must not wait: (re)starting keystone-tty1.service
# stops getty@tty1.service (Conflicts=), and when this script runs from a login on tty1 that hangs up
# the session it is running in. The unit switches to VT 1 itself (ExecStartPost). `restart` starts a
# console that is not running and, on a re-run, replaces one that still runs the previous script.
TTY1_STOPPED=0
run_cmd systemctl --no-block restart keystone-tty1.service
