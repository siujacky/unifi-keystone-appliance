#!/usr/bin/env bash
# ==============================================================================
# Keystone AI Appliance — First-Boot Unattended Stage-2 Provisioner (runs on tty1)
# ==============================================================================
set -euo pipefail

STAGE="/opt/keystone-installer"
INSTALLER_DIR="${STAGE}/keystone-appliance-installer"
SEED_FILE="${STAGE}/keystone-seed.conf"
LOG_FILE="/var/log/keystone-unattended-install.log"

mkdir -p "$(dirname "$LOG_FILE")" /etc/keystone-appliance
exec > >(tee -a "$LOG_FILE") 2>&1

printf '\033[2J\033[H'
echo "=============================================================================="
echo "  KEYSTONE AI APPLIANCE — ZERO-TOUCH FIRST-BOOT PROVISIONING (STAGE 2/2)"
echo "  Log: ${LOG_FILE}"
echo "=============================================================================="

# Refresh seed file from USB KS_SEED partition if still plugged in
cfg_part="$(blkid -L KS_SEED 2>/dev/null || true)"
if [ -n "$cfg_part" ] && [ -b "$cfg_part" ]; then
  mp="$(mktemp -d)"
  if mount -o ro "$cfg_part" "$mp" 2>/dev/null; then
    if [ -f "${mp}/keystone-seed.conf" ]; then
      tr -d '\r' < "${mp}/keystone-seed.conf" > "$SEED_FILE"
      chmod 0600 "$SEED_FILE"
    fi
    if [ -d "${mp}/backups" ]; then
      mkdir -p "${STAGE}/backups"
      cp -a "${mp}/backups/"*.tar.zst "${STAGE}/backups/" 2>/dev/null || true
    fi
    umount "$mp" || true
  fi
  rmdir "$mp" 2>/dev/null || true
fi

KEYSTONE_SEED_HOSTNAME="keystone-ai"
KEYSTONE_SEED_CONTROLLER_IP=""
KEYSTONE_SEED_ADVERTISE_IP=""
KEYSTONE_SEED_ADMIN_PIN=""
KEYSTONE_SEED_AIPORT2_ENABLED="false"
KEYSTONE_SEED_AIPORT2_IP=""
KEYSTONE_SEED_AIPORT2_HOSTNAME="keystone-aiport-2"
KEYSTONE_SEED_SSH_PASSWORD=""
KEYSTONE_SEED_TIMEZONE="UTC"
KEYSTONE_SEED_INSTALL_EXTRA_ARGS=""

if [ -f "$SEED_FILE" ]; then
  # Parse only known KEYSTONE_SEED_*="value" assignments safely
  while IFS='=' read -r raw_k raw_v; do
    k="$(echo "$raw_k" | tr -d ' \t')"
    case "$k" in
      KEYSTONE_SEED_HOSTNAME|KEYSTONE_SEED_CONTROLLER_IP|KEYSTONE_SEED_ADVERTISE_IP|\
      KEYSTONE_SEED_ADMIN_PIN|KEYSTONE_SEED_AIPORT2_ENABLED|KEYSTONE_SEED_AIPORT2_IP|\
      KEYSTONE_SEED_AIPORT2_HOSTNAME|KEYSTONE_SEED_SSH_PASSWORD|KEYSTONE_SEED_TIMEZONE|\
      KEYSTONE_SEED_INSTALL_EXTRA_ARGS)
        v="${raw_v#"${raw_v%%[![:space:]]*}"}"
        v="${v%"${v##*[![:space:]]}"}"
        if [[ "$v" == \"*\" && "$v" == *\" ]]; then
          v="${v:1:${#v}-2}"
        elif [[ "$v" == \'*\' && "$v" == *\' ]]; then
          v="${v:1:${#v}-2}"
        fi
        printf -v "$k" '%s' "$v"
        ;;
    esac
  done < <(grep -E '^[[:space:]]*KEYSTONE_SEED_[A-Z0-9_]+=' "$SEED_FILE" || true)
fi

if [ -n "$KEYSTONE_SEED_TIMEZONE" ] && [ -f "/usr/share/zoneinfo/${KEYSTONE_SEED_TIMEZONE}" ]; then
  timedatectl set-timezone "$KEYSTONE_SEED_TIMEZONE" || true
fi

if [ -n "$KEYSTONE_SEED_HOSTNAME" ]; then
  hostnamectl set-hostname "$KEYSTONE_SEED_HOSTNAME" || echo "$KEYSTONE_SEED_HOSTNAME" > /etc/hostname
  if grep -q '^127\.0\.1\.1' /etc/hosts; then
    sed -i "s/^127\.0\.1\.1.*/127.0.1.1\t${KEYSTONE_SEED_HOSTNAME}/" /etc/hosts || true
  fi
fi

if [ -n "$KEYSTONE_SEED_SSH_PASSWORD" ] && id keystone >/dev/null 2>&1; then
  printf 'keystone:%s\n' "$KEYSTONE_SEED_SSH_PASSWORD" | chpasswd
  # Scrub clear-text SSH password from seed copy on disk immediately
  sed -i 's/^[[:space:]]*KEYSTONE_SEED_SSH_PASSWORD=.*/KEYSTONE_SEED_SSH_PASSWORD=""/' "$SEED_FILE" 2>/dev/null || true
fi

# Wait up to 45s for switch STP / DHCP default route + DNS resolution
echo "==> Waiting for network link & DHCP (up to 45s for UniFi switch STP)..."
for _i in $(seq 1 45); do
  if ip -4 route show default 2>/dev/null | grep -q '^default' && getent hosts deb.debian.org >/dev/null 2>&1; then
    echo "[OK] Network & DNS online."
    break
  fi
  sleep 1
done

ARGS=(--network-backends ifupdown)
[ -n "$KEYSTONE_SEED_CONTROLLER_IP" ] && ARGS+=(--controller-ip "$KEYSTONE_SEED_CONTROLLER_IP")
[ -n "$KEYSTONE_SEED_ADVERTISE_IP" ]  && ARGS+=(--advertise-ip "$KEYSTONE_SEED_ADVERTISE_IP")
[ -n "$KEYSTONE_SEED_ADMIN_PIN" ]     && ARGS+=(--pin "$KEYSTONE_SEED_ADMIN_PIN")
if [ -n "$KEYSTONE_SEED_INSTALL_EXTRA_ARGS" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($KEYSTONE_SEED_INSTALL_EXTRA_ARGS)
  ARGS+=("${EXTRA_ARR[@]}")
fi

echo "==> Running install-appliance.sh ${ARGS[*]} ..."
if ! "${INSTALLER_DIR}/install-appliance.sh" "${ARGS[@]}"; then
  echo ""
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
  echo "  ERROR: First-boot provisioning did not complete (check network / GPU)."
  echo "  Inspect log: ${LOG_FILE}"
  echo "  It will retry automatically on next reboot, or run manually via SSH:"
  echo "    sudo ${INSTALLER_DIR}/install-appliance.sh ${ARGS[*]}"
  echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
  systemctl --no-block start getty@tty1.service || true
  exit 1
fi

# If an NVIDIA GPU is installed and nouveau was still holding fb0 on this boot (for example on an
# image booted before initramfs carried the nouveau blacklist), reboot once automatically now that
# GRUB + initramfs + nvdriver are installed so Stage 2 finishes GPU container/model warmup cleanly.
if lspci -n -d 10de: 2>/dev/null | grep -qE ' 030[02]:' \
  && grep -q '^nouveau ' /proc/modules 2>/dev/null \
  && [ ! -f /etc/keystone-appliance/.nouveau-handoff-rebooted ]; then
  date -u +"%Y-%m-%dT%H:%M:%SZ" > /etc/keystone-appliance/.nouveau-handoff-rebooted
  sync
  echo "==> Rebooting once to hand GPU over from nouveau to nvidia_rs and complete AI model warmup..."
  systemctl --no-block reboot
  exit 0
fi

# Optional: Restore a pre-supplied 11 KB Protect adoption identity archive from USB backups/
latest_bkp="$(ls -1t "${STAGE}/backups/"*.tar.zst 2>/dev/null | head -n 1 || true)"
if [ -n "$latest_bkp" ] && [ -x /usr/local/bin/keystone-config-ctl ]; then
  echo "==> Restoring pre-supplied Protect adoption identity: $(basename "$latest_bkp") ..."
  /usr/local/bin/keystone-config-ctl restore --yes "$latest_bkp" || true
fi

# Optional: Pre-enable 2nd Virtual AI Port (shared-VRAM in-process mode)
case "$(echo "$KEYSTONE_SEED_AIPORT2_ENABLED" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on)
    if [ -n "$KEYSTONE_SEED_AIPORT2_IP" ] && [ -x /usr/local/bin/keystone-config-ctl ]; then
      echo "==> Enabling 2nd Virtual AI Port (${KEYSTONE_SEED_AIPORT2_HOSTNAME:-keystone-aiport-2} @ ${KEYSTONE_SEED_AIPORT2_IP})..."
      /usr/local/bin/keystone-config-ctl set \
        "aiport2_enabled=true" \
        "aiport2_ip=${KEYSTONE_SEED_AIPORT2_IP}" \
        "aiport2_hostname=${KEYSTONE_SEED_AIPORT2_HOSTNAME:-keystone-aiport-2}" || true
      systemctl reload keystone.service || true
    fi
    ;;
esac

echo "==> Cleaning up staging directory ${STAGE} ..."
rm -rf "$STAGE"
systemctl disable keystone-firstboot-install.service || true
rm -f /etc/systemd/system/keystone-firstboot-install.service /etc/systemd/system/multi-user.target.wants/keystone-firstboot-install.service
systemctl daemon-reload || true
systemctl restart keystone-tty1.service || true

echo "[OK] Zero-touch Keystone AI Appliance provisioning complete!"
exit 0
