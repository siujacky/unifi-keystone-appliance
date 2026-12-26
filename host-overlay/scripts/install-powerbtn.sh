#!/usr/bin/env bash
set -euo pipefail

install -m 0755 -o root -g root \
  /opt/keystone/scripts/keystone-powerbtn.py \
  /usr/local/bin/keystone-powerbtn

install -m 0755 -o root -g root \
  /opt/keystone/scripts/keystone-console.py \
  /usr/local/bin/keystone-console

install -m 0644 -o root -g root \
  /opt/keystone/scripts/keystone-powerbtn.service \
  /etc/systemd/system/keystone-powerbtn.service

# Ensure systemd-logind ignores raw KEY_POWER so keystone-powerbtn handles the 1s hold + voice cleanly.
# A keyboard's sleep, hibernate and restart keys would stop this machine without the kiosk's confirmation.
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

# Ctrl+Alt+Del would reboot without the kiosk's confirmation; 7 presses within 2 s would force a reboot
# --force: systemd's own preset can have linked the target to reboot.target, and a plain mask refuses then
systemctl mask --force ctrl-alt-del.target || echo '[WARN] ctrl-alt-del.target not masked; Ctrl+Alt+Del still reboots this machine' >&2
install -d -m 0755 /etc/systemd/system.conf.d
printf '[Manager]\nCtrlAltDelBurstAction=none\n' > /etc/systemd/system.conf.d/10-keystone-ctrl-alt-del.conf

systemctl daemon-reload
# logind reads its configuration only at start or on reload; until then a tap still powers off
systemctl reload-or-restart systemd-logind.service || echo '[WARN] systemd-logind not reloaded; the power key policy applies after the next boot' >&2
# On a re-run the daemon already runs, with the script it was started from: only a restart loads the new one
systemctl try-restart keystone-powerbtn.service || true
systemctl enable --now keystone-powerbtn.service
# The tty8 console's unit is not installed by this script; without it there is nothing to restart
if systemctl cat keystone-console.service >/dev/null 2>&1; then
  systemctl restart keystone-console.service
else
  echo '[WARN] keystone-console.service is not installed; the tty8 console was not restarted' >&2
fi

echo "[OK] keystone-powerbtn.service enabled and active!"
systemctl status --no-pager -l keystone-powerbtn.service
