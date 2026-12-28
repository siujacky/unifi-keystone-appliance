#!/bin/sh
# Runs inside debian-installer preseed/late_command right before reboot into Debian 13.
# Stages the Keystone installer bundle, offline cached AI models (if present on USB),
# answer/seed config, anti-wipe-loop marker, and first-boot tty1 provisioner service.
set -eu

STAGE="/target/opt/keystone-installer"
mkdir -p "$STAGE" /target/etc/keystone-appliance /target/usr/local/sbin

cp /cdrom/keystone/keystone-nvdriver-appliance.tar.zst "$STAGE/bundle.tar.zst"
in-target tar -I zstd -xf /opt/keystone-installer/bundle.tar.zst -C /opt/keystone-installer
rm -f "$STAGE/bundle.tar.zst"

cp /cdrom/keystone/keystone-seed.conf "$STAGE/keystone-seed.conf"
cp /cdrom/keystone/keystone-firstboot-install.sh /target/usr/local/sbin/keystone-firstboot-install
chmod 0755 /target/usr/local/sbin/keystone-firstboot-install

# Check optional writable FAT32 seed partition (LABEL=KS_SEED) on the USB stick
cfg_part="$(chroot /target blkid -L KS_SEED 2>/dev/null || true)"
if [ -n "$cfg_part" ] && [ -b "$cfg_part" ]; then
  mkdir -p /target/mnt/usb-cfg
  if mount -o ro "$cfg_part" /target/mnt/usb-cfg 2>/dev/null; then
    if [ -f /target/mnt/usb-cfg/keystone-seed.conf ]; then
      tr -d '\r' < /target/mnt/usb-cfg/keystone-seed.conf > "$STAGE/keystone-seed.conf"
    fi
    if [ -d /target/mnt/usb-cfg/backups ]; then
      mkdir -p "$STAGE/backups"
      cp -a /target/mnt/usb-cfg/backups/*.tar.zst "$STAGE/backups/" 2>/dev/null || true
    fi
    umount /target/mnt/usb-cfg || true
  fi
  rmdir /target/mnt/usb-cfg 2>/dev/null || true
fi

# Check optional offline model cache partition (LABEL=KS_CACHE) on the USB stick
cache_part="$(chroot /target blkid -L KS_CACHE 2>/dev/null || true)"
if [ -n "$cache_part" ] && [ -b "$cache_part" ]; then
  mkdir -p /target/mnt/usb-cache
  if mount -o ro "$cache_part" /target/mnt/usb-cache 2>/dev/null; then
    if [ -d /target/mnt/usb-cache/models-cache ]; then
      logger -t keystone-late "Copying pre-cached 15 AI models from USB KS_CACHE to NVMe..."
      mkdir -p "$STAGE/keystone-appliance-installer/vendor/models-cache"
      cp -a /target/mnt/usb-cache/models-cache/. "$STAGE/keystone-appliance-installer/vendor/models-cache/"
    fi
    umount /target/mnt/usb-cache || true
  fi
  rmdir /target/mnt/usb-cache 2>/dev/null || true
fi

chmod 0600 "$STAGE/keystone-seed.conf"

cat > /target/etc/systemd/system/keystone-firstboot-install.service <<'EOF'
[Unit]
Description=Keystone AI Appliance First-Boot Zero-Touch Provisioner (nvdriver + CUDA + 15 AI Models)
After=local-fs.target network-online.target
Wants=network-online.target
Before=getty@tty1.service
ConditionPathExists=/opt/keystone-installer/keystone-appliance-installer/install-appliance.sh

[Service]
Type=oneshot
ExecStart=/usr/local/sbin/keystone-firstboot-install
StandardInput=null
StandardOutput=journal+tty
StandardError=journal+tty
TTYPath=/dev/tty1
TTYReset=yes
TTYVHangup=yes
TimeoutStartSec=0
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

mkdir -p /target/etc/systemd/system/multi-user.target.wants
ln -sf /etc/systemd/system/keystone-firstboot-install.service \
  /target/etc/systemd/system/multi-user.target.wants/keystone-firstboot-install.service

# Blacklist nouveau in modprobe.d, GRUB kernel cmdline, and Debian 13 initramfs BEFORE the very
# first reboot so nouveau never claims the NVIDIA GPU or fb0 ahead of nvidia_rs in Stage 2.
mkdir -p /target/etc/modprobe.d
cat > /target/etc/modprobe.d/keystone-blacklist-nouveau.conf <<'EOF'
# Managed by Keystone AI Appliance — keep nouveau out of early boot & initramfs
blacklist nouveau
blacklist lbm-nouveau
options nouveau modeset=0
alias nouveau off
alias lbm-nouveau off
install nouveau /bin/false
EOF

cat > /target/etc/modprobe.d/zz-nvdriver-fbdev.conf <<'EOF'
# Enable DRM fbdev console emulation & simpledrm/efifb handoff for native monitor tty1 resolution
options nvidia_rs_drm modeset=1 fbdev=1
EOF

if [ -f /target/etc/default/grub ]; then
  if ! grep -q 'modprobe\.blacklist=nouveau' /target/etc/default/grub; then
    sed -i 's/^\(GRUB_CMDLINE_LINUX_DEFAULT="[^"]*\)"/\1 nouveau.modeset=0 modprobe.blacklist=nouveau"/' /target/etc/default/grub
  fi
  in-target update-grub || true
fi
in-target update-initramfs -u -k all || true

# Anti-wipe-loop marker checked by the USB's GRUB menu so leaving the USB plugged in
# across the reboot boots the newly installed internal disk instead of wiping again.
date -u +"%Y-%m-%dT%H:%M:%SZ" > /target/etc/keystone-appliance/.os-installed
chmod 0644 /target/etc/keystone-appliance/.os-installed

sync
exit 0
