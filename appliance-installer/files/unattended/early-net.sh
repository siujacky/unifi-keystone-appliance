#!/bin/sh
# Auto-select the first wired Ethernet NIC with active link carrier on multi-NIC servers
# so debian-installer never stops to ask which network card to use.
set -eu

chosen=""
first_wired=""
for netd in /sys/class/net/*; do
  [ -e "$netd" ] || continue
  ifname="$(basename "$netd")"
  case "$ifname" in
    lo|wlan*|wl*|wwan*|sit*|tun*|tap*) continue ;;
  esac
  [ -d "$netd/wireless" ] && continue
  [ -z "$first_wired" ] && first_wired="$ifname"
  ip link set "$ifname" up >/dev/null 2>&1 || true
done

# Give PHY link auto-negotiation up to 3 seconds to report carrier
i=0
while [ "$i" -lt 3 ]; do
  for netd in /sys/class/net/*; do
    [ -e "$netd" ] || continue
    ifname="$(basename "$netd")"
    case "$ifname" in
      lo|wlan*|wl*|wwan*|sit*|tun*|tap*) continue ;;
    esac
    [ -d "$netd/wireless" ] && continue
    if [ "$(cat "$netd/carrier" 2>/dev/null || echo 0)" = "1" ]; then
      chosen="$ifname"
      break 2
    fi
  done
  i=$((i + 1))
  sleep 1
done

[ -z "$chosen" ] && chosen="$first_wired"
if [ -n "$chosen" ]; then
  logger -t keystone-early-net "Auto-selected primary network interface: $chosen"
  debconf-set netcfg/choose_interface "$chosen" || true
fi
exit 0
