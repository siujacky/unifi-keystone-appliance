#!/bin/sh
# Auto-select the primary non-USB internal disk (NVMe -> VirtIO -> SATA/SAS)
# and clear old partition/LVM/RAID signatures so partman never prompts or touches the USB stick.
set -eu

cd_src=""
while read -r dev mp _rest; do
  if [ "$mp" = "/cdrom" ]; then
    cd_src="$(basename "$dev")"
    break
  fi
done < /proc/mounts

cd_disk="$cd_src"
case "$cd_disk" in
  nvme*n*p[0-9]*|mmcblk*p[0-9]*) cd_disk="${cd_disk%p[0-9]*}" ;;
  *[a-z][0-9]*)                  cd_disk="$(echo "$cd_disk" | sed 's/[0-9]*$//')" ;;
esac

chosen=""
for pattern in "nvme*n*" "vd[a-z]*" "sd[a-z]*" "mmcblk*"; do
  for sysd in /sys/block/$pattern; do
    [ -e "$sysd" ] || continue
    b="$(basename "$sysd")"
    [ "$b" != "$cd_disk" ] || continue
    case "$b" in
      loop*|ram*|sr*|zram*|fd*|dm-*|md*) continue ;;
    esac
    rem="$(cat "$sysd/removable" 2>/dev/null || echo 0)"
    [ "$rem" = "0" ] || continue
    phys="$(readlink "$sysd" 2>/dev/null || true)"
    case "$phys" in
      */usb[0-9]/*) continue ;;
    esac
    sz="$(cat "$sysd/size" 2>/dev/null || echo 0)"
    # Require >= 16 GiB (33554432 512-byte sectors)
    [ "$sz" -ge 33554432 ] || continue
    chosen="/dev/$b"
    break 2
  done
done

if [ -z "$chosen" ]; then
  logger -t keystone-early-disk "FATAL: No internal non-USB disk >= 16 GiB found (USB disk=${cd_disk:-none})"
  exit 1
fi

logger -t keystone-early-disk "Selected target internal disk: $chosen (skipping USB=${cd_disk:-none})"

# Zero first & last 16 MiB so stale GPT/LVM/MD/ZFS metadata never triggers an interactive confirmation
dd if=/dev/zero of="$chosen" bs=1M count=16 >/dev/null 2>&1 || true
disk_sectors="$(cat "/sys/block/$(basename "$chosen")/size" 2>/dev/null || echo 0)"
if [ "$disk_sectors" -gt 65536 ]; then
  seek_mb=$(( (disk_sectors / 2048) - 16 ))
  if [ "$seek_mb" -gt 16 ]; then
    dd if=/dev/zero of="$chosen" bs=1M seek="$seek_mb" count=16 >/dev/null 2>&1 || true
  fi
fi

debconf-set partman-auto/disk "$chosen"
debconf-set grub-installer/bootdev "$chosen"
exit 0
