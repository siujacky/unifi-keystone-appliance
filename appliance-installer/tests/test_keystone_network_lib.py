#!/usr/bin/env python3
"""Sandbox tests for keystone_network_lib, the network-apply back end of the appliance installer.

Every command the module sends is answered by a fake box. The fake `ifup`, `nmcli connection up` and
`networkctl reconfigure` re-read the sandbox files with their own readers and set a fake kernel state, and the
fake systemd-networkd applies the documented first-match rule, so a test passes only when what the module wrote
is right. Every command of every test is checked against an allowlist.

Real processes started here: `sh`, `cat` and `sleep` (runner tests), `nmcli --offline` (contacts no daemon) and,
in one test, read-only queries of this host behind a guard that raises on anything else.
"""

from __future__ import annotations

import ast
import errno
import fcntl
import fnmatch
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

INSTALLER_ROOT = Path(os.environ.get("KEYSTONE_INSTALLER_ROOT") or Path(__file__).resolve().parents[1])
LIB_DIR = INSTALLER_ROOT / "files" / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import keystone_network_lib as nl  # noqa: E402

ALL = frozenset(nl.BACKENDS)
UUID = "0a1b2c3d-1111-4222-8333-444455556666"
GW_MAC = "aa:bb:cc:00:00:01"

DEBIAN_DHCP = """# This file describes the network interfaces available on your system
# and how to activate them. For more information, see interfaces(5).

source /etc/network/interfaces.d/*

# The loopback network interface
auto lo
iface lo inet loopback

# The primary network interface
allow-hotplug enp3s0
iface enp3s0 inet dhcp
\thostname keystone-ai
# This is an autoconfigured IPv6 interface
iface enp3s0 inet6 auto
"""

DEBIAN_STATIC = """source /etc/network/interfaces.d/*

auto lo
iface lo inet loopback

# The primary network interface
auto enp3s0
iface enp3s0 inet static
\taddress 192.168.50.9/24
\tgateway 192.168.50.1
\t# dns-* options are implemented by the resolvconf package, if installed
\tdns-nameservers 192.168.50.1
\tdns-search lan
"""

NETPLAN_DHCP = """[Match]
Name=enp3s0

[Network]
DHCP=ipv4
LinkLocalAddressing=ipv6

[DHCP]
RouteMetric=100
UseMTU=true
"""

NETPLAN_STATIC = """[Match]
Name=enp3s0

[Network]
LinkLocalAddressing=ipv6
Address=192.168.50.9/24
DNS=192.168.50.1
Domains=lan

[Route]
Destination=0.0.0.0/0
Gateway=192.168.50.1
"""

ARCHINSTALL_MANUAL = "[Match]\nName=enp3s0\n\n[Network]\nAddress=192.168.50.9/24\nGateway=192.168.50.1\nDNS=192.168.50.1\n\n"
WIRED_ETHER = "[Match]\nType=ether\nKind=!*\n\n[Network]\nDHCP=yes\n"

# The installer ISO's 20-ethernet.network (archiso, configs/releng).
ARCH_ISO = """[Match]
Type=ether
# Exclude virtual Ethernet interfaces
Kind=!*

[Link]
RequiredForOnline=routable

[Network]
DHCP=yes
MulticastDNS=yes

# systemd-networkd does not set per-interface-type default route metrics
# https://github.com/systemd/systemd/issues/17698
# Explicitly set route metric, so that Ethernet is preferred over Wi-Fi and Wi-Fi is preferred over mobile broadband.
# Use values from NetworkManager. From nm_device_get_route_metric_default in
# https://gitlab.freedesktop.org/NetworkManager/NetworkManager/-/blob/main/src/core/devices/nm-device.c
[DHCPv4]
RouteMetric=100

[IPv6AcceptRA]
RouteMetric=100
"""

DUAL_STACK = """[Match]
MACAddress=aa:bb:cc:dd:ee:ff

[Link]
MTUBytes=9000

[Network]
Address=192.168.50.9/24
Address=2001:db8::5/64
Gateway=192.168.50.1
Gateway=2001:db8::1
DNS=192.168.50.1 2001:db8::53
MulticastDNS=yes
"""

LEGACY_FILE = (
    "# Managed by Keystone tty1 Appliance Configurator\n[Match]\nName=enp3s0\n\n[Network]\nDHCP=no\n"
    "Address=192.168.50.25/24\nGateway=192.168.50.1\n"
)

STATIC = nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", ("1.1.1.1", "9.9.9.9"))
DHCP = nl.NetRequest("enp3s0", "dhcp")
# the four ipv4 properties of the fake NetworkManager profile, as nmcli -g prints them
NM_DHCP = {"method": "auto", "addresses": "", "gateway": "", "dns": ""}
NM_STATIC = {"method": "manual", "addresses": "192.168.50.25/24", "gateway": "192.168.50.1", "dns": "1.1.1.1,9.9.9.9"}

# ---------------------------------------------------------------------------
# The allowlist over every command emitted in all tests
# ---------------------------------------------------------------------------

_IF = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,14}")  # every name the module accepts
_IP4 = re.compile(r"\d{1,3}(\.\d{1,3}){3}")
_UNIT = re.compile(r"[A-Za-z0-9@_.-]+\.service")
_ID = re.compile(r"[0-9a-f-]{36}")
_ANY = re.compile(r".*", re.S)
_SCOPE = ["systemd-run", "--scope", "--quiet", "--collect", "--"]

ALLOWLIST: list[list[object]] = [
    ["ip", "-j", "-4", "addr", "show", "dev", _IF],
    ["ip", "-j", "-4", "addr", "show"],
    ["ip", "-j", "-4", "route", "show", "default"],
    ["ip", "-j", "-4", "neigh", "show", "to", _IP4, "dev", _IF],
    ["systemctl", "is-active", _UNIT],
    ["systemctl", "is-enabled", _UNIT],
    ["networkctl", "--json=short", "status", _IF],
    ["networkctl", "reload"],
    ["networkctl", "reconfigure", _IF],
    ["nmcli", "-t", "-f", "GENERAL.STATE,GENERAL.CON-UUID", "device", "show", _IF],
    ["nmcli", "-g", "ipv4.method,ipv4.addresses,ipv4.gateway,ipv4.dns", "connection", "show", "uuid", _ID],
    ["nmcli", "-g", "connection.autoconnect", "connection", "show", "uuid", _ID],
    ["nmcli", "-t", "-f", "UUID,FILENAME", "connection", "show"],
    ["nmcli", "connection", "modify", "uuid", _ID, "ipv4.method", re.compile("auto|manual"),
     "ipv4.addresses", _ANY, "ipv4.gateway", _ANY, "ipv4.dns", _ANY],
    ["nmcli", "--wait", "60", "connection", "up", "uuid", _ID, "ifname", _IF],
    [*_SCOPE, "ifdown", "--force", _IF],
    [*_SCOPE, "ifup", _IF],
    ["ifquery", _IF],
]
EMITTED: list[list[str]] = []


def on_allowlist(argv: list[str]) -> bool:
    for shape in ALLOWLIST:
        if len(shape) == len(argv) and all(
            part.fullmatch(arg) if isinstance(part, re.Pattern) else part == arg for part, arg in zip(shape, argv)
        ):
            return True
    return False


def tearDownModule() -> None:
    """Every command any test emitted is on the allowlist, and the forbidden ones never appear at all.
    (FakeBox.run also raises at once on a command that is not on the list.)"""
    for argv in EMITTED:
        assert on_allowlist(argv), f"command not on the allowlist: {argv}"
        words = [w for w in argv if w != "--"]
        assert "netplan" not in words[0], argv
        assert not (words[0] == "systemctl" and words[1] not in ("is-active", "is-enabled")), argv
        assert not ({"start", "stop", "restart", "enable", "disable", "delete", "add", "down"} & set(words[:4])), argv


def tree_hash(top: Path) -> str:
    """Hash of every folder, file (path, mode, content) and symbolic link under a folder."""
    digest = hashlib.sha256()
    for folder, dirs, files in os.walk(top, followlinks=False):
        dirs.sort()
        for name in sorted(dirs + files):
            path = Path(folder) / name
            info = path.lstat()
            rel = path.relative_to(top)
            if path.is_symlink():
                digest.update(f"L {rel} -> {os.readlink(path)}\n".encode())
            elif path.is_dir():
                digest.update(f"D {rel} {info.st_mode:o}\n".encode())
            else:
                digest.update(f"F {rel} {info.st_mode:o} {hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def ipv4_view(text: str) -> tuple[bool, list[str], list[str]]:
    """Independent reader used by the fake networkd: (DHCPv4 on, IPv4 addresses, IPv4 gateways)."""
    dhcp, addrs, gws = False, [], []
    for key, value in re.findall(r"^(DHCP|Address|Gateway)=(.*)$", text, re.M):
        value = value.strip()
        if key == "DHCP":
            dhcp = value in ("yes", "ipv4", "true")
        elif ":" not in value and value:
            (addrs if key == "Address" else gws).append(value)
    return dhcp, addrs, gws


class PowerLoss(BaseException):
    """Raised by a fake command to model the box losing power in the middle of a change."""


class FakeBox:
    """Stateful stand-in for one machine. It answers the commands on the allowlist and nothing else."""

    def __init__(self, root: Path, tools: set[str]) -> None:
        self.root, self.tools = root, set(tools)
        self.calls: list[list[str]] = []
        self.timeouts: dict[str, float] = {}  # "ifup", "nmcli up", ... -> the timeout the module asked for
        self.pokes: list[tuple[str, str]] = []
        self.slept = 0.0
        self.power_loss = None  # callable(argv) -> bool
        # kernel
        self.addrs: dict[str, list[tuple[str, bool]]] = {}
        self.gw: dict[str, str] = {}
        self.neigh: dict[str, tuple[str, str]] = {}  # ip -> (state, mac)
        # DHCP on the segment
        self.dhcp_server = True
        self.dhcp_lease = "192.168.50.77/24"
        self.dhcp_gw = "192.168.50.1"
        self.dhcp_dns = "192.168.50.1"
        # ifupdown
        self.ifup_rc: int | None = None
        self.ifup_lies = 0  # how many times ifup exits 0 without configuring anything
        self.dhcp_hook = False  # the DHCP client's hook owns the nameserver lines of a plain resolv.conf
        # NetworkManager
        self.nm: dict[str, str] | None = None  # method / addresses / gateway / dns of the one profile
        self.nm_state = "100 (connected)"
        self.nm_uuid = UUID
        self.nm_file = "/run/NetworkManager/system-connections/Wired connection 1.nmconnection"
        self.nm_saves = True
        self.nm_up_fails = False
        self.nm_forgets = False  # the activation works, but the profile reads back as it was before
        self.nm_autoconnect = "yes"
        self.nm_enabled = True
        # systemd
        self.netd_active = False
        self.netd_enabled = True
        self.resolved_active = True
        self.active_units: set[str] = set()
        self.types: dict[str, str] = {"enp3s0": "ether"}
        self.netfile: dict[str, str] = {}
        self.admin: dict[str, str] = {}
        self.seen: dict[str, tuple[str, str]] = {}
        self.reconf: dict[str, int] = {}
        self.reload_rc = 0
        self.status_wrapped = False
        self.static_stays_configuring = False  # networkd waits for an IPv6 router that never answers
        self.static_gets_no_address = False
        self.dhcp_stays_configuring = False  # the lease is in the kernel, but networkd does not say "configured"

    # --- the runner interface -------------------------------------------------------------------
    def which(self, name: str) -> str | None:
        return f"/usr/sbin/{name}" if name in self.tools else None

    def sleep(self, seconds: float) -> None:
        self.slept += seconds

    def poke(self, iface: str, ip: str) -> None:
        self.pokes.append((iface, ip))

    def run(self, argv: list[str], timeout: float = 20.0, stdin_text: str | None = None) -> nl.CmdResult:
        argv = list(argv)
        EMITTED.append(argv)
        self.calls.append(argv)
        if not on_allowlist(argv):
            raise AssertionError(f"command not on the allowlist: {argv}")
        if self.power_loss is not None and self.power_loss(argv):
            raise PowerLoss()
        if argv[0] not in self.tools:
            return nl.CmdResult(127, "", f"{argv[0]}: not found")
        inner = argv[argv.index("--") + 1:] if argv[0] == "systemd-run" else argv
        if inner[0] not in self.tools:
            return nl.CmdResult(127, "", f"{inner[0]}: not found")
        verb = next((word for word in ("modify", "up", "reload", "reconfigure") if word in inner[1:5]), "")
        self.timeouts[(inner[0] + " " + verb).strip()] = timeout
        return getattr(self, "_" + inner[0])(inner)

    def changed(self) -> list[str]:
        """The commands that change something, in order."""
        out = []
        for call in self.calls:
            inner = call[call.index("--") + 1:] if call[0] == "systemd-run" else call
            if inner[0] in ("ifup", "ifdown"):
                out.append(" ".join(inner))
            elif inner[0] == "nmcli" and ("modify" in inner or "up" in inner):
                out.append("nmcli connection " + ("modify" if "modify" in inner else "up"))
            elif inner[0] == "networkctl" and inner[1] in ("reload", "reconfigure"):
                out.append(" ".join(inner))
        return out

    # --- ip -------------------------------------------------------------------------------------
    def _links(self) -> list[str]:
        return sorted(p.name for p in (self.root / "sys/class/net").iterdir())

    def _addr_json(self, iface: str) -> dict[str, object]:
        info = [
            {"family": "inet", "local": a.split("/")[0], "prefixlen": int(a.split("/")[1]), "scope": "global", "dynamic": dyn}
            for a, dyn in self.addrs.get(iface, [])
        ]
        return {"ifname": iface, "addr_info": info}

    def _ip(self, argv: list[str]) -> nl.CmdResult:
        if argv[3] == "addr" and len(argv) == 5:
            return nl.CmdResult(0, json.dumps([self._addr_json(i) for i in self._links()]))
        if argv[3] == "addr":
            if argv[-1] not in self._links():
                return nl.CmdResult(1, "", f'Device "{argv[-1]}" does not exist.')
            return nl.CmdResult(0, json.dumps([self._addr_json(argv[-1])]))
        if argv[3] == "route":
            return nl.CmdResult(0, json.dumps([{"dst": "default", "gateway": g, "dev": d} for d, g in self.gw.items() if g]))
        state = self.neigh.get(argv[6])
        if state is None:
            return nl.CmdResult(0, "[]")
        row: dict[str, object] = {"dst": argv[6], "state": [state[0]]}
        if state[1]:
            row["lladdr"] = state[1]
        return nl.CmdResult(0, json.dumps([row]))

    # --- ifupdown: an independent reader of the sandbox files ---------------------------------------
    def _stanza(self, iface: str) -> tuple[str, dict[str, str]] | None:
        files = [self.root / "etc/network/interfaces", *sorted((self.root / "etc/network/interfaces.d").glob("*"))]
        text = "\n".join(p.read_text() for p in files if p.is_file())
        match = re.search(rf"^iface {re.escape(iface)} inet (\w+)[ \t]*\n((?:[ \t]+.*\n?|#.*\n?)*)", text, re.M)
        if not match:
            return None
        lines = [ln for ln in match.group(2).splitlines() if ln.strip() and not ln.strip().startswith("#")]
        return match.group(1), dict(ln.split(None, 1) for ln in lines if len(ln.split(None, 1)) == 2)

    def _resolv(self, text: str) -> None:
        path = self.root / "etc/resolv.conf"
        if self.dhcp_hook and not path.is_symlink():
            path.write_text(text)

    def _ifquery(self, argv: list[str]) -> nl.CmdResult:
        return nl.CmdResult(0 if self._stanza(argv[-1]) else 1)

    def _ifdown(self, argv: list[str]) -> nl.CmdResult:
        iface = argv[-1]
        stanza = self._stanza(iface)
        if stanza and stanza[0] == "dhcp":
            self._resolv("# Generated by dhcpcd\n")  # the hook takes its nameserver lines out again
        self.addrs[iface], self.gw[iface] = [], ""
        return nl.CmdResult(0)

    def _ifup(self, argv: list[str]) -> nl.CmdResult:
        iface = argv[-1]
        if self.ifup_rc is not None:
            return nl.CmdResult(self.ifup_rc, "", f"ifup: failed to bring up {iface}")
        if self.ifup_lies > 0:
            self.ifup_lies -= 1
            return nl.CmdResult(0)
        stanza = self._stanza(iface)
        if stanza is None:
            return nl.CmdResult(1, "", f"ifup: unknown interface {iface}")
        method, options = stanza
        if method == "static":
            self.addrs[iface], self.gw[iface] = [(options["address"], False)], options.get("gateway", "")
            return nl.CmdResult(0)
        if not self.dhcp_server:
            return nl.CmdResult(1, "", "dhcpcd: timed out")
        self.addrs[iface], self.gw[iface] = [(self.dhcp_lease, True)], self.dhcp_gw
        self._resolv(f"# Generated by dhcpcd from {iface}.dhcp\nnameserver {self.dhcp_dns}\n")
        return nl.CmdResult(0)

    # --- NetworkManager -------------------------------------------------------------------------
    def _nmcli(self, argv: list[str]) -> nl.CmdResult:
        if self.nm is None:
            return nl.CmdResult(8, "", "Error: NetworkManager is not running.")
        if "device" in argv:
            return nl.CmdResult(0, f"GENERAL.STATE:{self.nm_state}\nGENERAL.CON-UUID:{self.nm_uuid}\n")
        if "-g" in argv and argv[2] == "connection.autoconnect":
            return nl.CmdResult(0, self.nm_autoconnect + "\n")
        if "-g" in argv:
            return nl.CmdResult(0, "\n".join(self.nm[k] for k in ("method", "addresses", "gateway", "dns")) + "\n")
        if "FILENAME" in argv[3]:
            other = "99999999-aaaa-4bbb-8ccc-dddddddddddd:/etc/NetworkManager/system-connections/other.nmconnection"
            return nl.CmdResult(0, f"{other}\n{self.nm_uuid}:{self.nm_file}\n")
        if "modify" in argv:
            if argv[4] != self.nm_uuid:
                return nl.CmdResult(10, "", f"Error: unknown connection '{argv[4]}'.")
            given = dict(zip(argv[5::2], argv[6::2]))
            if given["ipv4.method"] == "manual" and not given["ipv4.addresses"]:
                return nl.CmdResult(2, "", "Error: ipv4.addresses: this property cannot be empty for 'method=manual'.")
            self.nm_before = dict(self.nm)
            self.nm = {
                "method": given["ipv4.method"],
                "addresses": given["ipv4.addresses"],
                "gateway": given["ipv4.gateway"],
                "dns": ",".join(given["ipv4.dns"].split()),
            }
            if self.nm_saves:
                self.nm_file = "/etc/NetworkManager/system-connections/Wired connection 1.nmconnection"
            return nl.CmdResult(0)
        iface = argv[-1]  # connection up
        if self.nm["method"] == "manual":
            if self.nm_up_fails:
                return nl.CmdResult(4, "", "Error: Connection activation failed.")
            self.addrs[iface], self.gw[iface] = [(self.nm["addresses"], False)], self.nm["gateway"]
            if self.nm_forgets:
                self.nm, self.nm_forgets = dict(self.nm_before), False
            return nl.CmdResult(0)
        if not self.dhcp_server:
            self.addrs[iface], self.gw[iface] = [], ""
            return nl.CmdResult(4, "", "Error: Connection activation failed: IP configuration could not be reserved.")
        self.addrs[iface], self.gw[iface] = [(self.dhcp_lease, True)], self.dhcp_gw
        return nl.CmdResult(0)

    # --- systemd-networkd: first match in file-name order, /etc over /run over /usr/lib ---------------
    def _files(self) -> list[tuple[str, str, str]]:
        by_name: dict[str, tuple[str, str]] = {}
        for folder in ("usr/lib/systemd/network", "run/systemd/network", "etc/systemd/network"):
            for path in sorted((self.root / folder).glob("*.network")):
                by_name[path.name] = ("/" + folder + "/" + path.name, path.read_text(errors="surrogateescape"))
        return [(name, *by_name[name]) for name in sorted(by_name)]

    def _matches(self, text: str, iface: str) -> bool:
        match = re.search(r"\[Match\]\n((?:[^\[\n].*\n?|\n)*)", text)
        keys = dict(ln.split("=", 1) for ln in (match.group(1) if match else "").splitlines() if "=" in ln and not ln.startswith("#"))
        if "Name" in keys and not any(fnmatch.fnmatch(iface, pattern) for pattern in keys["Name"].split()):
            return False
        if "Type" in keys and keys["Type"] != self.types.get(iface, "ether"):
            return False
        return "MACAddress" not in keys

    def _pick(self, iface: str) -> tuple[str, str]:
        for _, path, text in self._files():
            if self._matches(text, iface):
                return path, text
        return "", ""

    def _configure(self, iface: str) -> None:
        path, text = self._pick(iface)
        self.seen[iface] = (path, text)
        self.reconf[iface] = self.reconf.get(iface, 0) + 1
        self.netfile[iface] = path
        if not path:
            self.admin[iface] = "unmanaged"
            return
        dhcp, addrs, gws = ipv4_view(text)
        if dhcp and self.dhcp_server:
            self.addrs[iface], self.gw[iface] = [(self.dhcp_lease, True)], self.dhcp_gw
            self.admin[iface] = "configuring" if self.dhcp_stays_configuring else "configured"
        elif dhcp:
            self.addrs[iface], self.gw[iface], self.admin[iface] = [], "", "configuring"
        else:
            self.addrs[iface] = [] if self.static_gets_no_address else [(a, False) for a in addrs]
            self.gw[iface] = gws[0] if gws and not self.static_gets_no_address else ""
            self.admin[iface] = "configuring" if self.static_stays_configuring and addrs else "configured"

    def boot(self) -> None:
        for iface in self.types:
            self._configure(iface)
        self.reconf = {}

    def _networkctl(self, argv: list[str]) -> nl.CmdResult:
        if not self.netd_active:
            text = "Failed to connect to network service /run/systemd/netif/io.systemd.Network: No such file or directory"
            return nl.CmdResult(1, "", text)
        if "status" in argv:
            iface = argv[-1]
            data: dict[str, object] = {"Name": iface, "AdministrativeState": self.admin.get(iface, "unmanaged")}
            if self.netfile.get(iface):
                data["NetworkFile"] = self.netfile[iface]
            return nl.CmdResult(0, json.dumps({"Interfaces": [{"Name": "lo"}, data]} if self.status_wrapped else data))
        if argv[1] == "reload":
            if self.reload_rc:
                return nl.CmdResult(self.reload_rc, "", "Failed to reload network settings: Access denied")
            for iface in self.types:
                if self._pick(iface) != self.seen.get(iface, ("", "")):
                    self._configure(iface)
            return nl.CmdResult(0)
        self._configure(argv[-1])  # reconfigure
        return nl.CmdResult(0)

    def _systemctl(self, argv: list[str]) -> nl.CmdResult:
        unit = argv[-1]
        if argv[1] == "is-enabled":
            on = {"systemd-networkd.service": self.netd_enabled, "NetworkManager.service": self.nm_enabled}.get(unit, False)
            return nl.CmdResult(0 if on else 1, "enabled\n" if on else "disabled\n")
        on = {"systemd-networkd.service": self.netd_active, "systemd-resolved.service": self.resolved_active}.get(
            unit, unit in self.active_units
        )
        return nl.CmdResult(0 if on else 3, "active\n" if on else "inactive\n")


DEBIAN_TOOLS = {"ifup", "ifdown", "ifquery", "ip", "systemd-run", "systemctl", "networkctl"}
NETWORKD_TOOLS = {"systemctl", "networkctl", "ip"}


class BoxCase(unittest.TestCase):
    """A sandbox root, a state folder beside it, and builders for the boxes of the plan."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.top = Path(self._td.name)
        self.root = self.top / "rootfs"
        self.state = self.top / "etc/keystone-appliance"
        for folder in (
            "etc/systemd/network", "run/systemd/network", "usr/lib/systemd/network", "etc/network/interfaces.d",
            "sys/class/net/enp3s0", "sys/class/net/lo",
        ):
            (self.root / folder).mkdir(parents=True)
        self.state.mkdir(parents=True)
        (self.root / "sys/class/net/enp3s0/carrier").write_text("1\n")
        self.ours = self.root / nl.NETWORKD_FILE.lstrip("/")
        self.interfaces = self.root / "etc/network/interfaces"
        self.resolv = self.root / "etc/resolv.conf"

    def env(self, box: object = None, enabled: frozenset[str] | None = ALL) -> nl.NetEnv:
        return nl.NetEnv(self.root, self.state, box, enabled)

    def go(self, box: FakeBox, want: nl.NetRequest, enabled: frozenset[str] | None = ALL, **kw: object) -> nl.NetReport:
        return nl.apply_network(self.env(box, enabled), want, **kw)

    def backups(self) -> list[Path]:
        folder = self.state / nl.BACKUP_DIR_NAME
        return sorted(folder.iterdir()) if folder.is_dir() else []

    def unwritable(self, name: str, allowed: int = 0) -> object:
        """While this patch is on, a file of that name cannot be replaced once `allowed` writes of it have gone
        through (chattr +i, a read-only /etc, a full disk). A patch and not a chmod, which does not stop root."""
        real, count = nl._atomic_write, [0]

        def refuse(host: Path, data: bytes, **kw: object) -> None:
            if host.name == name:
                count[0] += 1
                if count[0] > allowed:
                    raise PermissionError(errno.EACCES, "Permission denied", str(host))
            real(host, data, **kw)  # type: ignore[arg-type]

        return mock.patch.object(nl, "_atomic_write", refuse)

    def stub_resolver(self, absolute: bool = False) -> None:
        """systemd-resolved's stub file behind /etc/resolv.conf: a relative link (Ubuntu) or an absolute one (Arch)."""
        (self.root / "run/systemd/resolve").mkdir(parents=True, exist_ok=True)
        (self.root / "run/systemd/resolve/stub-resolv.conf").write_text("nameserver 127.0.0.53\noptions edns0 trust-ad\n")
        self.resolv.symlink_to(("/" if absolute else "../") + "run/systemd/resolve/stub-resolv.conf")

    def debian(self, text: str = DEBIAN_DHCP, *, live: tuple[str, bool] = ("192.168.50.77/24", True)) -> FakeBox:
        """Debian 13 netinst: ifupdown, a plain /etc/resolv.conf; networkctl exists but networkd does not run."""
        self.interfaces.write_text(text)
        self.resolv.write_text("search lan\nnameserver 192.168.50.1\n")
        box = FakeBox(self.root, set(DEBIAN_TOOLS))
        box.addrs["enp3s0"], box.gw["enp3s0"] = [live], "192.168.50.1"
        box.neigh["192.168.50.1"] = ("REACHABLE", GW_MAC)
        return box

    def ubuntu(self, text: str = NETPLAN_DHCP) -> FakeBox:
        """Ubuntu Server 24.04: netplan renders to /run/systemd/network, networkd and resolved run."""
        (self.root / "run/systemd/network/10-netplan-enp3s0.network").write_text(text)
        (self.root / "etc/netplan").mkdir(parents=True, exist_ok=True)
        (self.root / "etc/netplan/50-cloud-init.yaml").write_text("network: {version: 2}\n")
        if not self.resolv.is_symlink():
            self.stub_resolver()
        box = FakeBox(self.root, set(NETWORKD_TOOLS) | {"netplan"})
        box.netd_active = True
        box.boot()
        box.neigh["192.168.50.1"] = ("REACHABLE", GW_MAC)
        return box

    def arch(self, files: dict[str, str]) -> FakeBox:
        """Arch with systemd-networkd files in /etc/systemd/network."""
        for name, text in files.items():
            (self.root / "etc/systemd/network" / name).write_text(text)
        if not self.resolv.is_symlink():
            self.stub_resolver(absolute=True)
        box = FakeBox(self.root, set(NETWORKD_TOOLS))
        box.netd_active = True
        box.boot()
        box.neigh["192.168.50.1"] = ("REACHABLE", GW_MAC)
        return box

    def omarchy(self) -> FakeBox:
        """Omarchy 4 or Arch with NetworkManager: networkctl exists, networkd does not run."""
        self.stub_resolver(absolute=True)
        box = FakeBox(self.root, {"nmcli", "ip", "systemctl", "networkctl"})
        box.nm = {"method": "auto", "addresses": "", "gateway": "", "dns": ""}
        box.addrs["enp3s0"], box.gw["enp3s0"] = [(box.dhcp_lease, True)], box.dhcp_gw
        box.neigh["192.168.50.1"] = ("REACHABLE", GW_MAC)
        return box


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------

class WordingTests(unittest.TestCase):
    def test_messages_are_the_texts_of_the_plan(self) -> None:
        self.assertEqual(
            nl.busy_message("ifupdown"),
            "APPLYING NETWORK through ifupdown: this screen will not update for up to 2 minutes. Do not power off.",
        )
        self.assertEqual(
            nl.MSG_APPLIED_STATIC,
            "NETWORK APPLIED through {manager}: {iface} = {address}, gateway {gateway} answers. Saved for reboot.",
        )
        self.assertEqual(nl.MSG_APPLIED_DHCP, "NETWORK APPLIED through {manager}: {iface} = {address} from DHCP. Saved for reboot.")
        self.assertEqual(
            nl.MSG_APPLIED_WARN.format(warning=nl.WARN_GATEWAY_SILENT.format(gateway="10.0.0.1"), iface="eth0", address="10.0.0.5/24"),
            "NETWORK APPLIED, BUT gateway 10.0.0.1 does not answer. eth0 = 10.0.0.5/24. Keep it, or use [ Revert Last Network "
            "Change ].",
        )
        self.assertEqual(nl.WARN_NO_DNS, "no DNS server is configured")
        self.assertEqual(nl.WARN_RESOLVED_OFF, "DNS servers saved but not in use: systemd-resolved is not running")
        self.assertEqual(nl.WARN_OTHER_DEFAULT_ROUTE, "another default route exists through {other}")
        self.assertEqual(nl.WARN_DNS_KEPT, "no DNS server was given; the previous ones were kept")
        self.assertEqual(nl.MSG_UNCHANGED, "NETWORK UNCHANGED: {iface} already uses {config} ({manager}).")
        self.assertEqual(nl.MSG_NOT_CHANGED, "NETWORK NOT CHANGED: {reason}")
        self.assertEqual(nl.REASON_NO_LINK, "no link on {iface} - connect the cable and apply again")
        self.assertEqual(
            nl.REASON_ADDRESS_IN_USE,
            "{address} is already used by the device with MAC {mac}. Apply again to use it anyway.",
        )
        self.assertEqual(nl.REASON_FOREIGN, "{iface} is configured by {manager}, which this console cannot drive")
        self.assertEqual(nl.REASON_TWO_MANAGERS, "{managers} both configure {iface}")
        self.assertEqual(
            nl.REASON_NOT_CONFIGURED,
            "{iface} is not configured by NetworkManager, systemd-networkd or ifupdown on this box",
        )
        self.assertEqual(nl.REASON_UNKNOWN_MANAGER, "{iface} already has {address} from a network manager this console cannot drive")
        self.assertEqual(
            nl.REASON_WIFI_IFUPDOWN,
            "{iface} is a Wi-Fi interface configured by ifupdown; this console only changes wired interfaces there",
        )
        self.assertEqual(
            nl.REASON_NM_NETPLAN,
            "the NetworkManager profile for {iface} is generated by netplan; change it in /etc/netplan",
        )
        self.assertEqual(nl.REASON_NM_NO_PROFILE, "NetworkManager manages {iface} but no connection profile is active on it")
        self.assertEqual(nl.REASON_UNSUPPORTED, "{file} sets {setting}, which this console does not manage")
        self.assertEqual(nl.REASON_NO_AUTO, "{iface} has no auto or allow-hotplug line, so ifupdown would not bring it up at boot")
        self.assertEqual(
            nl.REASON_NETWORKD_NOT_ENABLED,
            "systemd-networkd is running but not enabled, so its settings would not survive a reboot",
        )
        self.assertEqual(nl.REASON_BUSY, "another network change is in progress")
        self.assertEqual(
            nl.MSG_ROLLED_BACK,
            "NETWORK NOT APPLIED through {manager}: {cause}. Previous settings are back and confirmed ({iface} = {address}).",
        )
        self.assertEqual(
            nl.MSG_BROKEN,
            "NETWORK NOT APPLIED AND THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED: {cause}. {iface} now has {addresses}. "
            "Backup: {folder}. Use [ Revert Last Network Change ] or log in on tty2.",
        )
        self.assertEqual(nl.MSG_NOT_WORKING, "NETWORK NOT WORKING: {cause}. The settings are saved but not live.")
        self.assertEqual(nl.MSG_INTERRUPTED_OK, "A NETWORK CHANGE WAS INTERRUPTED. {iface} matches the new settings.")
        self.assertEqual(
            nl.MSG_INTERRUPTED_BAD,
            "A NETWORK CHANGE WAS INTERRUPTED and {iface} does not match the saved settings. Use [ Revert Last Network Change ].",
        )
        self.assertEqual(nl.help_text("ifupdown"), "Applies through ifupdown and checks the result; UFW rules scoped to Protect IP")
        self.assertEqual(
            nl.MSG_STATUS_OK,
            "Network: {iface} is configured by {manager} ({config}). The tty1 Network step changes it through {manager}.",
        )
        self.assertEqual(
            nl.MSG_STATUS_OFF,
            "Network: {iface} is configured by {manager} ({config}). The tty1 Network step cannot change it yet: {reason}",
        )
        self.assertEqual(
            nl.MSG_STATUS_WARNING,
            "Network: WARNING - {reason}. The tty1 Network step cannot change the address on this box.",
        )
        self.assertEqual(
            nl.MSG_STATUS_NO_ROUTE,
            "Network: WARNING - no interface carries a default route. Pick the interface with Enter in the tty1 Network step; "
            "it shows how that card is configured.",
        )
        self.assertEqual(nl.BACKENDS, ("ifupdown", "networkmanager", "networkd"))
        self.assertEqual(nl.STATUSES, ("applied", "applied_warn", "unchanged", "refused", "rolled_back", "broken", "planned"))


class ValidationTests(unittest.TestCase):
    def test_the_three_refusals_of_the_plan(self) -> None:
        outside = nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.60.1")
        self.assertEqual(nl.validate_request(outside), ["Gateway 192.168.60.1 is not inside 192.168.50.0/24"])
        same = nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.25")
        self.assertEqual(nl.validate_request(same), ["Gateway and address are the same"])
        for address in ("192.168.50.0/24", "192.168.50.255/24"):
            errs = nl.validate_request(nl.NetRequest("enp3s0", "static", address, "192.168.50.1"))
            self.assertEqual(errs, [f"{address.split('/')[0]} is the network or broadcast address of 192.168.50.0/24"])
        # a /31 has neither a network nor a broadcast address
        self.assertEqual(nl.validate_request(nl.NetRequest("enp3s0", "static", "10.0.0.0/31", "10.0.0.1")), [])
        self.assertEqual(nl.validate_request(STATIC), [])
        self.assertEqual(nl.validate_request(DHCP), [])

    def test_shape_errors(self) -> None:
        def errors(*args: object, **kw: object) -> str:
            return " | ".join(nl.validate_request(nl.NetRequest(*args, **kw)))  # type: ignore[arg-type]

        self.assertIn("Select a network interface", errors("", "dhcp"))
        for name in ("--all", "eth0;reboot", "eth 0", "a" * 16, "../x", "eth0/1"):
            self.assertIn("Invalid network interface name", errors(name, "dhcp"), name)
        self.assertIn("Network mode must be", errors("enp3s0", "bridge"))
        self.assertIn("Invalid Static IPv4/CIDR", errors("enp3s0", "static", "192.168.50.25", "192.168.50.1"))
        self.assertIn("Invalid Static IPv4/CIDR", errors("enp3s0", "static", "192.168.50.256/24", "192.168.50.1"))
        self.assertIn("prefix should be", errors("enp3s0", "static", "192.168.50.25/32", "192.168.50.25"))
        self.assertIn("prefix should be", errors("enp3s0", "static", "192.168.50.25/0", "192.168.50.1"))
        self.assertIn("Invalid Static Gateway IPv4", errors("enp3s0", "static", "192.168.50.25/24", "gw"))
        self.assertIn("Invalid Static Gateway IPv4", errors("enp3s0", "static", "192.168.50.25/24", ""))
        self.assertIn("Invalid DNS server IPv4: 'ns1'", errors("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", ("ns1",)))
        self.assertIn("DNS servers must be given as a list", errors("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", "1.1.1.1"))
        self.assertIn("not an address a host can use", errors("enp3s0", "static", "127.0.0.5/8", "127.0.0.1"))
        self.assertIn("not an address a host can use", errors("enp3s0", "static", "169.254.3.4/16", "169.254.0.1"))
        self.assertIn("not an address a host can use", errors("enp3s0", "static", "0.0.0.5/8", "0.0.0.1"))
        self.assertIn("not an address a host can use", errors("enp3s0", "static", "224.0.0.5/24", "224.0.0.1"))
        edge = errors("enp3s0", "static", "192.168.50.25/24", "192.168.50.255")
        self.assertIn("Gateway 192.168.50.255 is the network or broadcast", edge)

    def test_odd_requests_are_refused_and_never_raise(self) -> None:
        req = nl.NetRequest
        odd = (
            None, {"iface": "enp3s0", "mode": "dhcp"}, "enp3s0",
            req(None, None), req(123, "dhcp"), req("enp3s0", 5),  # type: ignore[arg-type]
            req("enp3s0", "static", 5, 6, 7), req("enp3s0", "static", None, None, None),  # type: ignore[arg-type]
            req("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", (None, 5, b"1.1.1.1")),  # type: ignore[arg-type]
            req("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", {"1.1.1.1": 1}),  # type: ignore[arg-type]
        )
        with tempfile.TemporaryDirectory() as td:
            env = nl.NetEnv(Path(td) / "rootfs", Path(td) / "state")
            for request in odd:
                errs = nl.validate_request(request)  # type: ignore[arg-type]
                if request == req(123, "dhcp"):
                    self.assertEqual(errs, [])  # "123" is a possible interface name; the probe says it does not exist
                else:
                    self.assertTrue(errs, request)
                for dry_run in (True, False):
                    res = nl.apply_network(env, request, dry_run=dry_run)  # type: ignore[arg-type]
                    self.assertEqual(res.status, "refused", request)
                    self.assertTrue(res.headline.startswith("NETWORK NOT CHANGED: "))
            self.assertEqual(list(Path(td).iterdir()), [])
        self.assertEqual(nl.validate_request(None), ["Not a network request"])  # type: ignore[arg-type]
        self.assertEqual(nl.apply_network(env, req("../../etc", "dhcp")).iface, "")
        # what was typed is shown on one line, printable and cut short
        typed = nl.validate_request(req("enp3s0", "static", "192.168.50.25/24\nup reboot\x1b[2J", "192.168.50.1" + "9" * 80))
        self.assertEqual(typed[0], "Invalid Static IPv4/CIDR (expected e.g. 192.168.1.50/24): '192.168.50.25/24?up reboot?[2J'")
        self.assertEqual(typed[1], "Invalid Static Gateway IPv4: '192.168.50.1" + "9" * 45 + "...'")
        for server in ("0.0.0.0", "224.0.0.251", "255.255.255.255", "1.1.1.1\nDNS=6.6.6.6"):
            errs = nl.validate_request(req("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", (server,)))
            self.assertEqual(len(errs), 1, server)
            self.assertTrue(errs[0].startswith("Invalid DNS server IPv4: '"), server)
            self.assertNotIn("\n", errs[0])
        self.assertEqual(nl.validate_request(req(" enp3s0\n", "static", " 192.168.50.25/24 ", "192.168.50.1", ["127.0.0.53"])), [])
        self.assertEqual(nl.make_request(None, None, None, None, None), req("", ""))  # type: ignore[arg-type]

    def test_make_request_reads_form_fields(self) -> None:
        req = nl.make_request(" enp3s0 ", "static", " 192.168.50.25/24", "192.168.50.1 ", "1.1.1.1, 9.9.9.9")
        self.assertEqual(req, STATIC)
        self.assertEqual(nl.make_request("enp3s0", "dhcp", "192.168.50.25/24", "192.168.50.1", "1.1.1.1"), DHCP)
        self.assertEqual(nl.make_request("enp3s0", "static", "10.0.0.5/8", "10.0.0.1", ["10.0.0.1"]).dns, ("10.0.0.1",))

    def test_reports_and_probes_are_json_serialisable(self) -> None:
        report = nl.NetReport(
            "applied", "ifupdown", "x", ["w"], ["s"], DHCP, STATIC, "/b", "enp3s0", "ifupdown", ("192.168.50.25/24",), "192.168.50.1"
        )
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["current"]["dns"], ["1.1.1.1", "9.9.9.9"])
        self.assertEqual(data["previous"]["mode"], "dhcp")
        self.assertEqual((data["status"], data["addresses"]), ("applied", ["192.168.50.25/24"]))
        self.assertTrue(report.ok)
        self.assertEqual(report.lines(), ["x", "Warning: w"])
        probe = nl.NetProbe("ifupdown", "", STATIC, ("192.168.50.25/24",), "192.168.50.1", "enp3s0", "ifupdown")
        data = json.loads(json.dumps(probe.to_dict()))
        self.assertEqual((data["manager"], data["drivable"], data["saved"]["address"]), ("ifupdown", True, "192.168.50.25/24"))
        self.assertIsNone(json.loads(json.dumps(nl.NetProbe("", "why", None).to_dict()))["saved"])


    def test_the_prefix_rule_is_the_one_its_message_states(self) -> None:
        # 192.168.50.25/2 is what a mistyped /24 looks like; its "subnet" would hold the gateway and a quarter of the Internet
        for prefix in (1, 2, 7):
            errs = nl.validate_request(nl.NetRequest("enp3s0", "static", f"192.168.50.25/{prefix}", "192.168.50.1"))
            self.assertEqual(errs, ["Static IPv4 CIDR prefix should be /8../31 (e.g. 192.168.1.50/24)"], prefix)
        self.assertEqual(nl.validate_request(nl.NetRequest("enp3s0", "static", "10.0.0.5/8", "10.0.0.1")), [])
        self.assertEqual(nl.validate_request(nl.NetRequest("enp3s0", "static", "10.0.0.0/31", "10.0.0.1")), [])


class DerivedFileTests(unittest.TestCase):
    """Pure text functions of the systemd-networkd back end."""

    SOURCES = {
        "netplan dhcp": NETPLAN_DHCP, "netplan static": NETPLAN_STATIC, "archinstall manual": ARCHINSTALL_MANUAL,
        "arch iso": ARCH_ISO, "wired ether": WIRED_ETHER, "dual stack": DUAL_STACK,
    }

    def test_reader_understands_netplan_archinstall_and_arch_iso_files(self) -> None:
        self.assertEqual(nl.read_network_file(NETPLAN_DHCP, "enp3s0"), (DHCP, ""))
        was = nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1", ("192.168.50.1",))
        self.assertEqual(nl.read_network_file(NETPLAN_STATIC, "enp3s0"), (was, ""))
        self.assertEqual(nl.read_network_file(ARCHINSTALL_MANUAL, "enp3s0"), (was, ""))
        self.assertEqual(nl.read_network_file(ARCH_ISO, "enp3s0"), (DHCP, ""))
        self.assertEqual(nl.read_network_file(DUAL_STACK, "enp3s0"), (was, ""))
        self.assertEqual(nl.read_network_file("[Match]\nName=enp3s0\n\n[Network]\nDHCP=ipv6\n", "enp3s0"), (None, ""))

    def test_reader_refuses_shapes_the_console_does_not_manage(self) -> None:
        for extra, word in (
            ("Bridge=br0", "Bridge=br0"), ("VLAN=vlan10", "VLAN=vlan10"), ("Bond=bond0", "Bond"), ("VRF=blue", "VRF"),
            ("IPMasquerade=ipv4", "IPMasquerade"), ("IPv4Forwarding=yes", "IPv4Forwarding"), ("DHCPServer=yes", "DHCPServer"),
            ("Address=10.0.0.2/24", "2 IPv4 addresses"), ("DHCP=yes", "DHCP and a static IPv4 address together"),
            ("Gateway=192.168.50.254", "2 IPv4 default gateways"),
        ):
            reason = nl.read_network_file(ARCHINSTALL_MANUAL.replace("[Network]\n", "[Network]\n" + extra + "\n"), "enp3s0")[1]
            self.assertIn(word, reason, extra)
        route = "\n[Route]\nDestination=10.9.0.0/16\nGateway=192.168.50.254\n"
        self.assertIn("an extra static IPv4 route (10.9.0.0/16)", nl.read_network_file(NETPLAN_STATIC + route, "enp3s0")[1])
        rule = "\n[RoutingPolicyRule]\nFrom=192.168.50.9\nTable=7\n"
        self.assertIn("[RoutingPolicyRule]", nl.read_network_file(NETPLAN_STATIC + rule, "enp3s0")[1])
        continued = NETPLAN_STATIC.replace("DNS=192.168.50.1", "DNS=192.168.50.1 \\\n 1.1.1.1")
        self.assertIn("backslash", nl.read_network_file(continued, "enp3s0")[1])
        # an IPv6 route and IPv6 addresses are not the console's business and are no reason to refuse
        v6 = "\n[Route]\nDestination=2001:db8:1::/48\nGateway=2001:db8::1\n"
        self.assertEqual(nl.read_network_file(NETPLAN_STATIC + v6, "enp3s0")[1], "")

    def test_derived_file_round_trips_for_every_source_and_both_modes(self) -> None:
        for name, source in self.SOURCES.items():
            for want in (STATIC, DHCP):
                out = nl.derive_network_file(source, "/x/" + name, "enp3s0", want)
                self.assertEqual(nl.read_network_file(out, "enp3s0"), (want, ""), f"{name} -> {want.mode}\n{out}")
                expect = (True, [], []) if want.mode == "dhcp" else (False, [want.address], [want.gateway])
                self.assertEqual(ipv4_view(out), expect, name)
                self.assertEqual(out.count("[Match]"), 1)
                self.assertIn("[Match]\nName=enp3s0\n", out)
                self.assertNotIn("Type=ether", out)
                self.assertNotIn("MACAddress=aa", out)
                again = nl.derive_network_file(out, nl.NETWORKD_FILE, "enp3s0", want)
                self.assertEqual(again, out, f"not stable: {name} -> {want.mode}")
                self.assertIn(f"# Derived from /x/{name}: only the IPv4 address", again)
                # and from our own file to the other mode and back: the same bytes again
                other = DHCP if want is STATIC else STATIC
                there = nl.derive_network_file(out, nl.NETWORKD_FILE, "enp3s0", other)
                self.assertEqual(nl.derive_network_file(there, nl.NETWORKD_FILE, "enp3s0", want), out, name)

    def test_derived_file_header_is_the_one_of_the_plan(self) -> None:
        out = nl.derive_network_file(NETPLAN_DHCP, "/run/systemd/network/10-netplan-enp3s0.network", "enp3s0", STATIC)
        self.assertEqual(out.splitlines()[:7], [
            "# Managed by the Keystone appliance console (tty1 > Network). Do not edit by hand.",
            "# Derived from /run/systemd/network/10-netplan-enp3s0.network: only the IPv4 address, gateway, DNS and DHCP "
            "switch are set here; every other line was copied from that file.",
            "# The name sorts first on purpose: systemd-networkd applies the first matching file.",
            "# To hand the interface back: delete this file and run networkctl reload. The interface then follows the next",
            "# matching .network file; without one systemd-networkd stops configuring it.",
            "[Match]",
            "Name=enp3s0",
        ])
        self.assertIn("[Network]\nDHCP=no\nAddress=192.168.50.25/24\nGateway=192.168.50.1\nDNS=1.1.1.1\nDNS=9.9.9.9\n", out)

    def test_derived_file_keeps_everything_that_is_not_ipv4_addressing(self) -> None:
        out = nl.derive_network_file(NETPLAN_DHCP, "/run/systemd/network/10-netplan-enp3s0.network", "enp3s0", STATIC)
        for kept in ("LinkLocalAddressing=ipv6", "[DHCP]", "RouteMetric=100", "UseMTU=true"):
            self.assertIn(kept, out)
        out = nl.derive_network_file(NETPLAN_STATIC, "/run/x", "enp3s0", DHCP)
        self.assertIn("Domains=lan", out)
        self.assertNotIn("[Route]", out)
        self.assertNotIn("192.168.50", out)
        out = nl.derive_network_file(ARCH_ISO, "/etc/systemd/network/20-ethernet.network", "enp3s0", STATIC)
        for kept in ("MulticastDNS=yes", "[DHCPv4]", "[IPv6AcceptRA]", "RequiredForOnline=routable", "DHCP=ipv6", "issues/17698"):
            self.assertIn(kept, out)
        back = nl.derive_network_file(out, nl.NETWORKD_FILE, "enp3s0", DHCP)
        self.assertIn("DHCP=yes", back)  # DHCPv6 was on before the console touched the file and is on again
        self.assertIn("MulticastDNS=yes", back)
        out = nl.derive_network_file(DUAL_STACK, "/etc/systemd/network/10-enp3s0.network", "enp3s0", STATIC)
        for kept in ("Address=2001:db8::5/64", "Gateway=2001:db8::1", "DNS=2001:db8::53", "MTUBytes=9000", "MulticastDNS=yes"):
            self.assertIn(kept, out)
        self.assertNotIn("192.168.50.9", out)

    def test_no_source_gives_a_minimal_file(self) -> None:
        out = nl.derive_network_file(None, "", "enp3s0", STATIC)
        self.assertEqual(nl.read_network_file(out, "enp3s0"), (STATIC, ""))
        self.assertNotIn("Derived from", out)


    def test_sections_whose_other_settings_would_be_lost_are_refused(self) -> None:
        # the console's file names address and gateway in [Network]: a metric or a label of the old section has no place there
        self.assertEqual(nl.read_network_file(NETPLAN_STATIC + "Metric=100\n", "enp3s0"), (None, "Metric=100 on its IPv4 default route"))
        for extra in ("Table=7", "GatewayOnLink=yes", "PreferredSource=192.168.50.9"):
            reason = nl.read_network_file(NETPLAN_STATIC + extra + "\n", "enp3s0")[1]
            self.assertEqual(reason, extra + " on its IPv4 default route")
        section = "[Match]\nName=enp3s0\n\n[Network]\nGateway=192.168.50.1\n\n[Address]\nAddress=192.168.50.9/24\n"
        was = nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1")
        self.assertEqual(nl.read_network_file(section, "enp3s0"), (was, ""))
        self.assertEqual(nl.read_network_file(section + "Label=enp3s0:0\n", "enp3s0"), (None, "Label=enp3s0:0 for its IPv4 address"))
        reason = nl.read_network_file(section + "Peer=192.168.50.2/24\n", "enp3s0")[1]
        self.assertEqual(reason, "Peer=192.168.50.2/24 for its IPv4 address")
        # what belongs to IPv6 is copied as it is and is no reason to refuse
        v6 = "\n[Route]\nGateway=2001:db8::1\nMetric=50\n\n[Address]\nAddress=2001:db8::5/64\nLabel=x\n"
        self.assertEqual(nl.read_network_file(NETPLAN_STATIC + v6, "enp3s0")[1], "")
        out = nl.derive_network_file(NETPLAN_STATIC + v6, "/run/x", "enp3s0", STATIC)
        self.assertIn("[Route]\nGateway=2001:db8::1\nMetric=50\n\n[Address]\nAddress=2001:db8::5/64\nLabel=x\n", out)

    def test_match_names_lists_what_the_match_sections_name(self) -> None:
        self.assertEqual(nl._match_names(NETPLAN_DHCP), {"enp3s0"})
        self.assertEqual(nl._match_names(nl.derive_network_file(ARCH_ISO, "/x", "enp4s0", DHCP)), {"enp4s0"})
        self.assertEqual(nl._match_names(ARCH_ISO), set())  # matched by type: no name at all
        self.assertEqual(nl._match_names("[Match]\n# Name=eth9\nName = en* eth0\n\n[Network]\nName=bogus\n"), {"en*", "eth0"})


class InterfacesFileTests(unittest.TestCase):
    """Pure text functions of the ifupdown back end."""

    def test_dhcp_to_static_and_back_gives_the_same_bytes(self) -> None:
        static = nl.rewrite_interfaces_stanza(DEBIAN_DHCP, "enp3s0", STATIC)
        expected = DEBIAN_DHCP.replace(
            "iface enp3s0 inet dhcp\n",
            "iface enp3s0 inet static\n\taddress 192.168.50.25/24\n\tgateway 192.168.50.1\n\tdns-nameservers 1.1.1.1 9.9.9.9\n",
        )
        self.assertEqual(static, expected)
        self.assertEqual(nl.rewrite_interfaces_stanza(static, "enp3s0", DHCP), DEBIAN_DHCP)

    def test_static_to_dhcp_removes_only_the_addressing_lines(self) -> None:
        out = nl.rewrite_interfaces_stanza(DEBIAN_STATIC, "enp3s0", DHCP)
        expected = (
            DEBIAN_STATIC.replace("inet static", "inet dhcp")
            .replace("\taddress 192.168.50.9/24\n", "")
            .replace("\tgateway 192.168.50.1\n", "")
            .replace("\tdns-nameservers 192.168.50.1\n", "")
        )
        self.assertEqual(out, expected)
        self.assertIn("\tdns-search lan\n", out)
        self.assertIn("resolvconf package", out)  # a comment is not ours to remove

    def test_static_to_static_replaces_each_line_where_it_stands(self) -> None:
        same = nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1", ("192.168.50.1",))
        self.assertEqual(nl.rewrite_interfaces_stanza(DEBIAN_STATIC, "enp3s0", same), DEBIAN_STATIC)
        out = nl.rewrite_interfaces_stanza(DEBIAN_STATIC, "enp3s0", STATIC)
        expected = (
            DEBIAN_STATIC.replace("address 192.168.50.9/24", "address 192.168.50.25/24")
            .replace("dns-nameservers 192.168.50.1", "dns-nameservers 1.1.1.1 9.9.9.9")
        )
        self.assertEqual(out, expected)
        # a gateway line that was not there before goes right after the address
        bare = "auto enp3s0\niface enp3s0 inet static\n  mtu 1400\n  address 192.168.50.9/24\n  up /bin/true\n"
        self.assertEqual(
            nl.rewrite_interfaces_stanza(bare, "enp3s0", STATIC),
            "auto enp3s0\niface enp3s0 inet static\n  mtu 1400\n  address 192.168.50.25/24\n  gateway 192.168.50.1\n"
            "  dns-nameservers 1.1.1.1 9.9.9.9\n  up /bin/true\n",
        )

    def test_old_style_lines_spacing_and_line_ends_survive(self) -> None:
        text = (
            "auto eth0\r\niface  eth0   inet   static\r\n    address 10.0.0.2\r\n    netmask 255.0.0.0\r\n"
            "    broadcast 10.255.255.255\r\n    mtu 9000\r\n"
        )
        out = nl.rewrite_interfaces_stanza(text, "eth0", nl.NetRequest("eth0", "static", "10.0.0.9/8", "10.0.0.1"))
        expected = "auto eth0\r\niface  eth0   inet   static\r\n    address 10.0.0.9/8\r\n    gateway 10.0.0.1\r\n    mtu 9000\r\n"
        self.assertEqual(out, expected)
        tail = "iface eth0 inet dhcp"  # last line of a file without a final newline
        out = nl.rewrite_interfaces_stanza("auto eth0\n" + tail, "eth0", nl.NetRequest("eth0", "dhcp"))
        self.assertEqual(out, "auto eth0\n" + tail + "\n")

    def test_static_without_dns_keeps_the_servers_the_stanza_names_and_ipv6_servers_stay(self) -> None:
        no_dns = nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1")
        self.assertIn("\tdns-nameservers 192.168.50.1\n", nl.rewrite_interfaces_stanza(DEBIAN_STATIC, "enp3s0", no_dns))
        mixed = DEBIAN_STATIC.replace("dns-nameservers 192.168.50.1", "dns-nameservers 192.168.50.1 2001:db8::53")
        self.assertIn("\tdns-nameservers 1.1.1.1 9.9.9.9 2001:db8::53\n", nl.rewrite_interfaces_stanza(mixed, "enp3s0", STATIC))

    def test_a_second_stanza_is_never_added(self) -> None:
        with self.assertRaises(ValueError):
            nl.rewrite_interfaces_stanza("auto lo\niface lo inet loopback\n", "enp3s0", STATIC)
        with self.assertRaises(ValueError):
            nl.rewrite_interfaces_stanza(DEBIAN_DHCP + "iface enp3s0 inet static\n\taddress 10.0.0.2/24\n", "enp3s0", STATIC)

    def test_resolv_conf_keeps_every_line_that_is_not_an_ipv4_nameserver(self) -> None:
        text = "# made by hand\nsearch lan\nnameserver 192.168.50.1\nnameserver 2001:db8::53\noptions edns0\n"
        out = nl.rewrite_resolv_conf(text, ("1.1.1.1", "9.9.9.9"))
        self.assertEqual(out.count("nameserver 1.1.1.1\nnameserver 9.9.9.9\n"), 1)
        for kept in ("# made by hand\n", "search lan\n", "nameserver 2001:db8::53\n", "options edns0\n"):
            self.assertIn(kept, out)
        self.assertNotIn("192.168.50.1", out)
        self.assertEqual(nl.rewrite_resolv_conf(out, ("1.1.1.1", "9.9.9.9")), out)  # stable
        self.assertEqual(nl.rewrite_resolv_conf("search lan", ("1.1.1.1",)).splitlines()[0], "search lan")


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------

class RunnerTests(unittest.TestCase):
    def test_returns_at_once_when_a_child_keeps_the_output_open(self) -> None:
        started = time.monotonic()
        result = nl.SystemRunner().run(["sh", "-c", "sleep 3 & echo started; echo oops >&2; exit 7"], timeout=2)
        self.assertEqual((result.rc, result.out.strip(), result.err.strip()), (7, "started", "oops"))
        self.assertLess(time.monotonic() - started, 1.5)

    def test_timeout_is_124_and_takes_the_process_group_down(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pidfile = Path(td) / "pid"
            started = time.monotonic()
            result = nl.SystemRunner().run(["sh", "-c", f"sleep 30 & echo $! > {pidfile}; wait"], timeout=0.4)
            self.assertEqual(result.rc, 124)
            self.assertIn("timed out", result.err)
            self.assertLess(time.monotonic() - started, 3)
            pid = int(pidfile.read_text())
            for _ in range(40):
                try:
                    gone = Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] == "Z"
                except OSError:
                    gone = True
                if gone:
                    break
                time.sleep(0.05)
            self.assertTrue(gone, "the child of a timed-out command is still running")

    def test_missing_tool_is_127_and_the_search_path_is_fixed(self) -> None:
        runner = nl.SystemRunner()
        self.assertEqual(runner.run(["/nonexistent/tool"], timeout=1).rc, 127)
        self.assertEqual(runner.run(["no-such-tool-of-keystone"], timeout=1).rc, 127)
        self.assertEqual(runner.run([], timeout=1).rc, 127)
        with tempfile.NamedTemporaryFile() as plain:  # exists, but is not executable: OSError is 127 as well
            self.assertEqual(runner.run([plain.name], timeout=1).rc, 127)
        self.assertEqual(nl.TOOL_PATH, "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        found = runner.which("sh")
        self.assertTrue(found and os.path.dirname(found) in nl.TOOL_PATH.split(":"), found)
        self.assertIsNone(runner.which("no-such-tool-of-keystone"))

    def test_stdin_is_dev_null_unless_text_is_given_and_the_locale_is_c(self) -> None:
        runner = nl.SystemRunner()
        self.assertEqual(runner.run(["cat"], 5), nl.CmdResult(0, "", ""))
        self.assertEqual(runner.run(["cat"], 5, stdin_text="one\ntwo\n").out, "one\ntwo\n")
        self.assertEqual(runner.run(["sh", "-c", "echo $LC_ALL:$PATH"], 5).out.strip(), "C:" + nl.TOOL_PATH)
        self.assertEqual(runner.run(["sh", "-c", "kill -TERM $$"], 5).rc, 128 + 15)

    def test_poke_sends_one_empty_datagram_to_port_9_out_of_the_interface(self) -> None:
        with mock.patch.object(nl.socket, "socket") as factory:
            sock = factory.return_value.__enter__.return_value
            nl.SystemRunner().poke("enp3s0", "192.168.50.1")
            factory.assert_called_once_with(nl.socket.AF_INET, nl.socket.SOCK_DGRAM)
            sock.setsockopt.assert_called_once_with(nl.socket.SOL_SOCKET, nl.socket.SO_BINDTODEVICE, b"enp3s0\0")
            sock.sendto.assert_called_once_with(b"", ("192.168.50.1", 9))
            sock.sendto.side_effect = OSError("Network is unreachable")
            nl.SystemRunner().poke("enp3s0", "192.168.50.1")  # errors are ignored: the neighbour table is the answer
            factory.side_effect = PermissionError("Operation not permitted")
            nl.SystemRunner().poke("enp3s0", "192.168.50.1")

    def test_null_runner_runs_nothing(self) -> None:
        runner = nl.NullRunner()
        self.assertIsNone(runner.which("ip"))
        self.assertEqual(runner.run(["ip", "-j", "-4", "addr", "show"], 5).rc, 127)
        started = time.monotonic()
        runner.sleep(30)
        runner.poke("enp3s0", "192.168.50.1")
        self.assertLess(time.monotonic() - started, 1)

    def test_only_system_runner_run_starts_a_process(self) -> None:
        source = (LIB_DIR / "keystone_network_lib.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        uses: list[str] = []
        forbidden: list[str] = []

        def walk(node: ast.AST, where: str) -> None:
            for child in ast.iter_child_nodes(node):
                inner = where
                if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    inner = f"{where}.{child.name}" if where else child.name
                if isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
                    if child.value.id == "subprocess":
                        uses.append(f"{where}:{child.attr}")
                    if child.value.id == "os" and re.match(r"system|popen|exec|spawn|fork|posix_spawn|startfile", child.attr):
                        forbidden.append(f"{where}:os.{child.attr}")
                if isinstance(child, ast.ImportFrom) and child.module in ("subprocess", "os", "keystone_config_lib"):
                    forbidden.append(f"from {child.module} import")
                if isinstance(child, ast.Import):
                    for alias in child.names:
                        if alias.name in ("pty", "multiprocessing", "asyncio", "ctypes", "keystone_config_lib", "importlib"):
                            forbidden.append(f"import {alias.name}")
                if isinstance(child, ast.Name) and child.id in ("eval", "exec", "__import__"):
                    forbidden.append(f"{where}:{child.id}")
                walk(child, inner)

        walk(tree, "")
        self.assertEqual(forbidden, [])
        self.assertTrue(uses)
        self.assertEqual({u.split(":")[0] for u in uses}, {"SystemRunner.run"}, uses)
        self.assertEqual(sorted(u.split(":")[1] for u in uses), ["DEVNULL", "Popen", "TimeoutExpired"])
        self.assertEqual(source.count("Popen("), 1)
        # netplan is named in messages and in the generator link only: never as a command, never as a path to write
        self.assertNotIn('"netplan"', source)
        self.assertNotIn("'netplan'", source)

    def test_a_tool_is_looked_up_on_the_fixed_path_and_never_on_the_callers(self) -> None:
        runner = nl.SystemRunner()
        with tempfile.TemporaryDirectory() as td:
            tool = Path(td) / "keystone-test-tool"
            tool.write_text("#!/bin/sh\necho ran\n")
            tool.chmod(0o755)
            with mock.patch.dict(os.environ, {"PATH": td}):
                self.assertIsNone(runner.which("keystone-test-tool"))
                result = runner.run(["keystone-test-tool"], 5)
                self.assertEqual((result.rc, result.out), (127, ""))
                self.assertEqual(result.err, "keystone-test-tool: not found in " + nl.TOOL_PATH)
                # and a real tool is found although the caller's PATH does not lead to it
                self.assertEqual(runner.run(["sh", "-c", "echo $LC_ALL:$PATH"], 5).out.strip(), "C:" + nl.TOOL_PATH)

    @unittest.skipUnless(nl.SystemRunner().which("nmcli"), "nmcli is not installed")
    def test_real_nmcli_offline_accepts_the_exact_argument_lists(self) -> None:
        """`nmcli --offline` contacts no daemon and saves nothing: it reads a profile on stdin and prints the result."""
        runner = nl.SystemRunner()

        def offline(args: list[str], stdin_text: str | None = None) -> str:
            result = runner.run(["nmcli", "--offline", "connection", *args], 15, stdin_text)
            self.assertEqual(result.rc, 0, result.err)
            return result.out

        def ipv4(profile: str) -> list[str]:
            return sorted(profile.split("[ipv4]")[1].split("[")[0].split())

        base = offline(["add", "type", "ethernet", "ifname", "eth9", "con-name", "t", "ipv4.method", "auto"])
        want = nl.NetRequest("eth9", "static", "192.0.2.25/24", "192.0.2.1", ("1.1.1.1", "9.9.9.9"))
        to_static = nl.nm_request_args(UUID, want)
        self.assertEqual(to_static[:5], ["nmcli", "connection", "modify", "uuid", UUID])
        static = offline(["modify", *to_static[5:]], base)
        self.assertEqual(ipv4(static), ["address1=192.0.2.25/24", "dns=1.1.1.1;9.9.9.9;", "gateway=192.0.2.1", "method=manual"])
        to_dhcp = nl.nm_request_args(UUID, nl.NetRequest("eth9", "dhcp"))
        self.assertEqual(to_dhcp[5:], ["ipv4.method", "auto", "ipv4.addresses", "", "ipv4.gateway", "", "ipv4.dns", ""])
        self.assertEqual(ipv4(offline(["modify", *to_dhcp[5:]], static)), ["method=auto"])
        # why the three empty values are needed: "ipv4.method auto" alone keeps the static address in the profile
        self.assertIn("address1=192.0.2.25/24", ipv4(offline(["modify", "ipv4.method", "auto"], static)))
        # a static request without DNS servers, and the undo of a static profile from its four saved values
        no_dns = nl.nm_request_args(UUID, nl.NetRequest("eth9", "static", "192.0.2.26/24", "192.0.2.1"))
        bare = offline(["modify", *no_dns[5:]], static)
        self.assertEqual(ipv4(bare), ["address1=192.0.2.26/24", "gateway=192.0.2.1", "method=manual"])
        undo = nl.nm_modify_args(UUID, "manual", "192.0.2.25/24", "192.0.2.1", "1.1.1.1 9.9.9.9")
        self.assertEqual(ipv4(offline(["modify", *undo[5:]], bare)), ipv4(static))
        # why the gateway is validated before nmcli sees it: nmcli accepts one outside the subnet
        outside = offline(["modify", "ipv4.method", "manual", "ipv4.addresses", "192.0.2.25/24", "ipv4.gateway", "198.51.100.1"], base)
        self.assertIn("gateway=198.51.100.1", ipv4(outside))


# ---------------------------------------------------------------------------
# Debian 13: ifupdown
# ---------------------------------------------------------------------------

class IfupdownTests(BoxCase):
    def test_dhcp_to_static_to_dhcp_with_the_rest_of_the_file_byte_identical(self) -> None:
        box = self.debian()
        os.chmod(self.interfaces, 0o640)
        probe = nl.probe_network(self.env(box), "enp3s0")
        self.assertEqual((probe.manager, probe.backend, probe.reason, probe.saved), ("ifupdown", "ifupdown", "", DHCP))
        self.assertEqual((probe.addresses, probe.gateway), (("192.168.50.77/24",), "192.168.50.1"))
        self.assertEqual(box.changed(), [])

        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.manager, res.backend, res.warnings), ("applied", "ifupdown", "ifupdown", []), res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED through ifupdown: enp3s0 = 192.168.50.25/24, gateway 192.168.50.1 answers. Saved for reboot.",
        )
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifup enp3s0"])
        expected = DEBIAN_DHCP.replace(
            "iface enp3s0 inet dhcp\n",
            "iface enp3s0 inet static\n\taddress 192.168.50.25/24\n\tgateway 192.168.50.1\n\tdns-nameservers 1.1.1.1 9.9.9.9\n",
        )
        self.assertEqual(self.interfaces.read_text(), expected)
        self.assertEqual(self.interfaces.stat().st_mode & 0o777, 0o640)  # mode kept
        self.assertEqual(self.resolv.read_text().count("nameserver"), 3)  # our comment line and the two servers
        self.assertIn("search lan\n", self.resolv.read_text())
        self.assertIn("nameserver 1.1.1.1\nnameserver 9.9.9.9\n", self.resolv.read_text())
        self.assertEqual((res.previous, res.current), (DHCP, STATIC))
        self.assertEqual((res.addresses, res.gateway), (("192.168.50.25/24",), "192.168.50.1"))
        # every ifup and ifdown runs in its own systemd scope, so a DHCP client never lands in the console's cgroup
        wrapped = [c for c in box.calls if "ifup" in c or "ifdown" in c]
        self.assertTrue(wrapped and all(c[:5] == ["systemd-run", "--scope", "--quiet", "--collect", "--"] for c in wrapped))
        # the order: ifdown with the OLD stanza on disk, then the file, then ifquery, then ifup
        steps = [s for s in res.steps if s.startswith(("ran:", "wrote"))]
        self.assertEqual([s.split(" -> ")[0] for s in steps], [
            "ran: systemd-run --scope --quiet --collect -- ifdown --force enp3s0",
            "wrote /etc/network/interfaces (the 'iface enp3s0 inet' stanza)",
            "wrote /etc/resolv.conf (nameserver lines)",
            "ran: ifquery enp3s0",
            "ran: systemd-run --scope --quiet --collect -- ifup enp3s0",
        ])
        self.assertTrue(all(s.endswith("-> exit 0") for s in steps if s.startswith("ran:")))

        # ifup may wait for a lease, so it gets the long timeout; a DHCP client it leaves behind does not hold the call
        self.assertEqual((box.timeouts["ifdown"], box.timeouts["ifup"], box.timeouts["ifquery"]), (45, 90, 10))
        self.assertEqual(self.go(box, STATIC).status, "unchanged")
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(res.headline, "NETWORK APPLIED through ifupdown: enp3s0 = 192.168.50.77/24 from DHCP. Saved for reboot.")
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])

    def test_the_untouched_request_is_unchanged_and_runs_no_changing_command(self) -> None:
        box = self.debian()
        before = tree_hash(self.top)
        res = self.go(box, DHCP)
        self.assertEqual((res.status, res.headline), ("unchanged", "NETWORK UNCHANGED: enp3s0 already uses DHCP (ifupdown)."))
        self.assertEqual(box.changed(), [])
        self.assertEqual(box.pokes, [])
        self.assertEqual(tree_hash(self.top), before)
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        same = nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1", ("192.168.50.1",))
        res = self.go(box, same)
        self.assertEqual(res.headline, "NETWORK UNCHANGED: enp3s0 already uses 192.168.50.9/24 via 192.168.50.1 (ifupdown).")
        self.assertEqual((res.status, res.warnings, box.changed()), ("unchanged", [], []))
        # the same request without DNS servers keeps the ones in use, so it is unchanged as well
        self.assertEqual(self.go(box, nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1")).status, "unchanged")
        self.assertEqual(box.changed(), [])

    def test_exit_status_zero_with_the_wrong_kernel_state_is_rolled_back(self) -> None:
        box = self.debian()
        box.ifup_lies = 1  # ifup exits 0 and configures nothing, once
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through ifupdown: enp3s0 has no IPv4 address and its default route goes through nothing. "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertEqual(self.resolv.read_text(), "search lan\nnameserver 192.168.50.1\n")
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifup enp3s0", "ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual((res.previous, res.current), (DHCP, DHCP))
        self.assertFalse(nl.revert_available(self.env(box)))  # an attempt that was undone leaves nothing to revert

    def test_ifup_failure_rolls_back_the_file_resolv_conf_and_the_live_state(self) -> None:
        box = self.debian()
        real, calls = box._ifup, []

        def first_ifup_fails(argv: list[str]) -> nl.CmdResult:
            calls.append(argv)
            if len(calls) == 1:
                return nl.CmdResult(1, "", "RTNETLINK answers: File exists\nifup: failed to bring up enp3s0\n")
            return real(argv)

        box._ifup = first_ifup_fails  # type: ignore[method-assign]
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through ifupdown: ifup: failed to bring up enp3s0. "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertEqual(self.resolv.read_text(), "search lan\nnameserver 192.168.50.1\n")
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
        self.assertIn("ran: systemd-run --scope --quiet --collect -- ifup enp3s0 -> exit 1", res.steps)
        journal = json.loads((self.state / "network-last-apply.json").read_text())
        self.assertEqual((journal["state"], journal["report"]["status"]), ("done", "rolled_back"))
        self.assertEqual(json.loads((self.backups()[0] / "previous.json").read_text())["state"], "rolled-back")

    def test_when_the_previous_settings_cannot_be_confirmed_the_report_says_so(self) -> None:
        box = self.debian()
        box.ifup_lies = 99
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED AND THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED: enp3s0 has no IPv4 address and its default "
            f"route goes through nothing. enp3s0 now has no IPv4 address. Backup: {self.backups()[0]}. "
            "Use [ Revert Last Network Change ] or log in on tty2.",
        )
        self.assertEqual(res.backup_dir, str(self.backups()[0]))
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)  # the file is back even though the kernel is not
        # the one-key revert tries again, and this time ifup works
        self.assertTrue(nl.revert_available(self.env(box)))
        box.ifup_lies = 0
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK REVERTED through ifupdown: previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertFalse(nl.revert_available(self.env(box)))

    def test_no_dhcp_server_rolls_back_and_confirms(self) -> None:
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        box.dhcp_server = False
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through ifupdown: dhcpcd: timed out. Previous settings are back and confirmed (enp3s0 = "
            "192.168.50.9/24).",
        )
        self.assertEqual(self.interfaces.read_text(), DEBIAN_STATIC)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.9/24", False)])

    def test_a_169_254_address_is_not_a_lease(self) -> None:
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        box.dhcp_lease, box.dhcp_gw = "169.254.7.7/16", ""  # dhcpcd's IPv4LL fallback: ifup exits 0
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("no DHCP lease within 60 s", res.headline)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.9/24", False)])
        self.assertEqual(self.interfaces.read_text(), DEBIAN_STATIC)

    def test_the_lease_window_counts_from_the_start_of_the_activation(self) -> None:
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        box.dhcp_lease, box.dhcp_gw = "169.254.7.7/16", ""
        ticks = [1000.0, 1025.0]  # ifdown and ifup took 25 s of the 60

        def clock() -> float:
            return ticks.pop(0) if len(ticks) > 1 else ticks[0]

        with mock.patch.object(nl.time, "monotonic", clock):
            res = self.go(box, DHCP)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("no DHCP lease within 60 s", res.headline)
        self.assertEqual(box.slept, 34.0)  # 35 looks at the kernel, one second apart; the static address is back at once

    def test_dhcp_lease_equal_to_the_old_static_address_is_accepted(self) -> None:
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        box.dhcp_lease = "192.168.50.9/24"
        self.assertEqual(self.go(box, DHCP).status, "applied")

    def test_silent_gateway_warns_at_the_console_and_rolls_back_from_the_command_line(self) -> None:
        typo = nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.11")
        box = self.debian()
        box.neigh["192.168.50.11"] = ("FAILED", "")
        res = self.go(box, typo)
        self.assertEqual(res.status, "applied_warn", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED, BUT gateway 192.168.50.11 does not answer. enp3s0 = 192.168.50.25/24. Keep it, or use [ Revert Last "
            "Network Change ].",
        )
        self.assertEqual(res.warnings[0], "gateway 192.168.50.11 does not answer")
        self.assertIn(("enp3s0", "192.168.50.11"), box.pokes)
        # applying the same again is "unchanged", and the warning is repeated, not dropped
        again = self.go(box, typo)
        self.assertEqual((again.status, again.warnings), ("unchanged", ["gateway 192.168.50.11 does not answer"]))
        # the command line rolls back
        box = self.debian()
        res = self.go(box, typo, gateway_policy="rollback")  # nothing in the neighbour table at all
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through ifupdown: gateway 192.168.50.11 does not answer. "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        with self.assertRaises(ValueError):
            self.go(box, typo, gateway_policy="ignore")

    def test_validation_refusals_run_nothing(self) -> None:
        def static(address: str, gateway: str) -> nl.NetRequest:
            return nl.NetRequest("enp3s0", "static", address, gateway)

        box = self.debian()
        before = tree_hash(self.top)
        for bad, text in (
            (static("192.168.50.25/24", "192.168.60.1"), "NETWORK NOT CHANGED: Gateway 192.168.60.1 is not inside 192.168.50.0/24"),
            (static("192.168.50.25/24", "192.168.50.25"), "NETWORK NOT CHANGED: Gateway and address are the same"),
            (static("192.168.50.255/24", "192.168.50.1"),
             "NETWORK NOT CHANGED: 192.168.50.255 is the network or broadcast address of 192.168.50.0/24"),
        ):
            res = self.go(box, bad)
            self.assertEqual((res.status, res.headline), ("refused", text))
        self.assertEqual(box.calls, [])
        self.assertEqual(tree_hash(self.top), before)

    def test_static_without_dns_keeps_the_previous_servers_and_says_so(self) -> None:
        box = self.debian()
        box.dhcp_hook = True  # ifdown of the DHCP stanza takes the nameserver lines out of resolv.conf
        res = self.go(box, nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1"))
        self.assertEqual(res.status, "applied_warn", res.headline)
        self.assertEqual(res.warnings, ["no DNS server was given; the previous ones were kept"])
        self.assertIn("nameserver 192.168.50.1\n", self.resolv.read_text())
        self.assertNotIn("dns-nameservers", self.interfaces.read_text())
        self.assertEqual(res.current, nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", ("192.168.50.1",)))
        # and back: the DHCP client's hook writes the file again, the console leaves it alone
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(self.resolv.read_text(), "# Generated by dhcpcd from enp3s0.dhcp\nnameserver 192.168.50.1\n")

    def test_resolv_conf_is_left_alone_when_resolvconf_or_resolved_owns_it(self) -> None:
        box = self.debian()
        box.tools.add("resolvconf")
        before = self.resolv.read_bytes()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertEqual(self.resolv.read_bytes(), before)
        self.assertIn("dns-nameservers 1.1.1.1 9.9.9.9", self.interfaces.read_text())

    def test_rollback_puts_resolv_conf_back_byte_for_byte(self) -> None:
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        self.resolv.write_text("# by the installer\nsearch lan\nnameserver 192.168.50.1\n")
        os.chmod(self.resolv, 0o644)
        box.dhcp_hook, box.dhcp_server = True, False
        res = self.go(box, DHCP)  # the failed attempt empties resolv.conf on its way down
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(self.resolv.read_text(), "# by the installer\nsearch lan\nnameserver 192.168.50.1\n")
        self.assertIn("restored /etc/resolv.conf", res.steps)
        self.assertIn("restored /etc/network/interfaces", res.steps)

    def test_a_dhcp_client_left_running_after_a_static_apply_is_a_failure(self) -> None:
        box = self.debian()
        (self.root / "proc/812").mkdir(parents=True)
        (self.root / "proc/812/cmdline").write_bytes(b"/usr/sbin/dhcpcd\0-4\0-q\0enp3s0\0")
        (self.root / "proc/77").mkdir()
        (self.root / "proc/77/cmdline").write_bytes(b"dhcpcd: enp4s0 [ip4]")  # another interface: not ours
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("a DHCP client is still running on enp3s0: dhcpcd (pid 812)", res.headline)
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        # the DHCPv6 client of the inet6 stanza is no left-over of the IPv4 settings; a renamed process title counts
        (self.root / "proc/812/cmdline").write_bytes(b"/sbin/dhclient\0-6\0-pf\0/run/dhclient6.enp3s0.pid\0enp3s0\0")
        (self.root / "proc/77/cmdline").write_bytes(b"dhcpcd: enp3s0 [ip6]")
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertEqual(self.go(box, DHCP).status, "applied")
        (self.root / "proc/77/cmdline").write_bytes(b"dhcpcd: [BPF ARP] enp3s0 192.168.50.77")
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("dhcpcd (pid 77)", res.headline)

    def test_saved_but_not_live_is_activated_again_and_failure_is_called_not_working(self) -> None:
        text = DEBIAN_STATIC.replace("192.168.50.9/24", "192.168.50.25/24")
        text = text.replace("dns-nameservers 192.168.50.1", "dns-nameservers 1.1.1.1 9.9.9.9")
        box = self.debian(text, live=("192.168.50.77/24", True))
        self.resolv.write_text("search lan\nnameserver 1.1.1.1\nnameserver 9.9.9.9\n")
        box.addrs["enp3s0"], box.gw["enp3s0"] = [], ""  # the stanza says static .25, but the interface has no address
        self.assertEqual(nl.probe_network(self.env(box), "enp3s0").saved, STATIC)
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual(self.interfaces.read_text(), text)  # nothing to rewrite: both files are left alone
        self.assertEqual(self.resolv.read_text(), "search lan\nnameserver 1.1.1.1\nnameserver 9.9.9.9\n")
        self.assertFalse(any(s.startswith("wrote") for s in res.steps), res.steps)
        box.addrs["enp3s0"], box.gw["enp3s0"] = [], ""
        box.ifup_rc = 1
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(res.headline, "NETWORK NOT WORKING: ifup: failed to bring up enp3s0. The settings are saved but not live.")

    def test_a_previous_static_address_that_stays_on_the_interface_is_a_failure(self) -> None:
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        real = box._ifup

        def ifup_keeping_the_old_address(argv: list[str]) -> nl.CmdResult:
            result = real(argv)
            if box.addrs["enp3s0"] == [("192.168.50.25/24", False)]:
                box.addrs["enp3s0"].append(("192.168.50.9/24", False))
            return result

        box._ifup = ifup_keeping_the_old_address  # type: ignore[method-assign]
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("the old address 192.168.50.9 is still there", res.headline)
        self.assertEqual(self.interfaces.read_text(), DEBIAN_STATIC)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.9/24", False)])

    def test_string_paths_and_a_request_without_a_dns_value_work(self) -> None:
        box = self.debian()
        env = nl.NetEnv(str(self.root), str(self.state), box, ALL)  # type: ignore[arg-type]
        no_dns = nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", None)  # type: ignore[arg-type]
        res = nl.apply_network(env, no_dns)
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["no DNS server was given; the previous ones were kept"]))
        self.assertEqual(json.loads(json.dumps(res.to_dict()))["current"]["dns"], ["192.168.50.1"])

    def test_no_link_is_refused_and_an_unreadable_carrier_is_not(self) -> None:
        box = self.debian()
        carrier = self.root / "sys/class/net/enp3s0/carrier"
        carrier.write_text("0\n")
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: no link on enp3s0 - connect the cable and apply again"),
        )
        self.assertEqual(box.changed(), [])
        self.assertEqual(tree_hash(self.top), before)
        self.assertEqual(self.go(box, STATIC, dry_run=True).status, "planned")  # a plan does not need the cable
        carrier.unlink()  # reading it fails when the interface is administratively down
        self.assertEqual(self.go(box, STATIC).status, "applied")

    def test_address_already_in_use_is_refused_until_the_operator_insists(self) -> None:
        box = self.debian()
        box.neigh["192.168.50.25"] = ("REACHABLE", "aa:bb:cc:00:11:22")
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            (
                "refused",
                "NETWORK NOT CHANGED: 192.168.50.25 is already used by the device with MAC aa:bb:cc:00:11:22. Apply again to use "
                "it anyway.",
            ),
        )
        self.assertEqual(box.pokes, [("enp3s0", "192.168.50.25")])
        self.assertEqual(box.changed(), [])
        self.assertEqual(tree_hash(self.top), before)
        self.assertEqual(self.go(box, STATIC, allow_address_in_use=True).status, "applied")
        # an address in another subnet cannot be asked for from here, and one of our own is not "in use"
        box = self.debian()
        box.neigh["10.9.9.9"] = ("REACHABLE", "aa:bb:cc:00:11:22")
        box.neigh["10.9.9.1"] = ("REACHABLE", GW_MAC)
        self.assertEqual(self.go(box, nl.NetRequest("enp3s0", "static", "10.9.9.9/24", "10.9.9.1", ("10.9.9.1",))).status, "applied")
        self.assertNotIn(("enp3s0", "10.9.9.9"), box.pokes)

    def test_shapes_the_console_does_not_manage_are_refused_and_nothing_is_touched(self) -> None:
        cases = (
            (
                DEBIAN_DHCP.replace("inet dhcp", "inet manual"),
                "/etc/network/interfaces sets 'iface enp3s0 inet manual', which this console does not manage",
            ),
            (
                DEBIAN_DHCP + "iface enp3s0 inet static\n\taddress 10.0.0.2/24\n",
                "/etc/network/interfaces has 2 'iface enp3s0 inet' stanzas",
            ),
            (DEBIAN_DHCP + "mapping enp3*\n\tscript /bin/true\n", "a mapping stanza that matches enp3s0"),
            (DEBIAN_DHCP.replace("inet dhcp", "inet dhcp inherits base"), "'inherits base' on the iface enp3s0 line"),
            (
                DEBIAN_DHCP.replace("\thostname keystone-ai", "\tup ip route add 10.0.0.0/8 \\\n\t\tvia 192.168.50.254"),
                "a line continued with a backslash",
            ),
            (DEBIAN_DHCP + "auto enp3s0.100\niface enp3s0.100 inet dhcp\n", "a stanza for enp3s0.100 on top of enp3s0"),
            (DEBIAN_DHCP + "iface enp3s0:1 inet static\n\taddress 10.0.0.2/24\n", "a stanza for enp3s0:1 on top of enp3s0"),
            (DEBIAN_DHCP + "iface vlan7 inet manual\n\tvlan-raw-device enp3s0\n", "sets vlan-raw-device enp3s0 for vlan7"),
            (DEBIAN_DHCP + "iface br0 inet dhcp\n\tbridge_ports enp3s0 enp4s0\n", "sets bridge_ports enp3s0 for br0"),
            (DEBIAN_DHCP + "iface bond0 inet dhcp\n\tbond-slaves enp3s0 enp4s0\n", "sets bond-slaves enp3s0 for bond0"),
            (
                DEBIAN_DHCP.replace("allow-hotplug enp3s0\n", ""),
                "enp3s0 has no auto or allow-hotplug line, so ifupdown would not bring it up at boot",
            ),
            (DEBIAN_DHCP.replace("allow-hotplug enp3s0", "auto /enp*/=wired"), "a pattern in 'auto /enp*/=wired'"),
            (
                DEBIAN_STATIC.replace("address 192.168.50.9/24", "address 192.168.50.9"),
                "an address for enp3s0 that this console cannot read",
            ),
        )
        for text, needle in cases:
            box = self.debian(text)
            before = tree_hash(self.top)
            res = self.go(box, STATIC)
            self.assertEqual(res.status, "refused", needle)
            self.assertIn(needle, res.headline)
            self.assertTrue(res.headline.startswith("NETWORK NOT CHANGED: "))
            self.assertEqual(box.changed(), [])
            self.assertEqual(tree_hash(self.top), before, needle)
            self.assertEqual(nl.probe_network(self.env(box), "enp3s0").manager, "ifupdown")
        # a mapping for another interface is nobody's problem
        self.assertEqual(self.go(self.debian(DEBIAN_DHCP + "mapping wlan*\n\tscript /bin/true\n"), STATIC).status, "applied")

    def test_stanza_in_an_included_file_is_rewritten_where_it_lives(self) -> None:
        main = "source /etc/network/interfaces.d/*\n\nauto lo\niface lo inet loopback\n"
        box = self.debian(main)
        drop = self.root / "etc/network/interfaces.d/enp3s0"
        drop.write_text("auto enp3s0\niface enp3s0 inet dhcp\n")
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(self.interfaces.read_text(), main)
        self.assertEqual(
            drop.read_text(),
            "auto enp3s0\niface enp3s0 inet static\n\taddress 192.168.50.25/24\n\tgateway 192.168.50.1\n"
            "\tdns-nameservers 1.1.1.1 9.9.9.9\n",
        )
        self.assertIn("wrote /etc/network/interfaces.d/enp3s0 (the 'iface enp3s0 inet' stanza)", res.steps)

    def test_ifupdown2_wifi_and_a_missing_systemd_run_are_refused(self) -> None:
        box = self.debian()
        box.tools.add("ifreload")
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.headline), ("refused", "NETWORK NOT CHANGED: " + nl.REASON_IFUPDOWN2))
        box = self.debian()
        box.tools.discard("systemd-run")
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.headline), ("refused", "NETWORK NOT CHANGED: " + nl.REASON_NO_SYSTEMD_RUN))
        self.assertEqual(box.changed(), [])
        # Wi-Fi under ifupdown: association after ifup is asynchronous, so the first version does not drive it
        self.interfaces.write_text("auto wlan0\niface wlan0 inet dhcp\n\twpa-ssid lab\n\twpa-psk secret\n")
        (self.root / "sys/class/net/wlan0/wireless").mkdir(parents=True)
        box = FakeBox(self.root, set(DEBIAN_TOOLS))
        before = tree_hash(self.top)
        res = self.go(box, nl.NetRequest("wlan0", "static", "192.168.50.25/24", "192.168.50.1"))
        self.assertEqual(
            (res.status, res.headline),
            (
                "refused",
                "NETWORK NOT CHANGED: wlan0 is a Wi-Fi interface configured by ifupdown; this console only changes wired "
                "interfaces there",
            ),
        )
        self.assertEqual(box.changed(), [])
        self.assertEqual(tree_hash(self.top), before)

    def test_ifquery_rejecting_the_new_file_is_undone_before_ifup(self) -> None:
        box = self.debian()
        real = box._ifquery
        answers = iter([nl.CmdResult(1, "", "ifquery: unknown interface enp3s0")])
        box._ifquery = lambda argv: next(answers, None) or real(argv)  # type: ignore[method-assign]
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("ifquery: unknown interface enp3s0", res.headline)
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)


    def test_a_file_that_cannot_be_replaced_stops_the_change_and_the_interface_comes_back_up(self) -> None:
        # resolv.conf cannot be replaced: by then the stanza is rewritten and the interface is down
        box = self.debian()
        with self.unwritable("resolv.conf"):
            res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through ifupdown: a file could not be written (Permission denied). "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertIn("restored /etc/network/interfaces", res.steps)
        self.assertFalse(any("resolv.conf" in step for step in res.steps), res.steps)  # it never changed: nothing to put back
        # the interfaces file itself cannot be replaced: nothing was written at all
        box = self.debian()
        with self.unwritable("interfaces"):
            res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
        self.assertFalse(any(step.startswith(("wrote", "restored", "could not")) for step in res.steps), res.steps)
        self.assertFalse(nl.revert_available(self.env(box)))

    def test_an_undo_that_cannot_put_a_file_back_brings_the_interface_up_and_is_not_called_confirmed(self) -> None:
        box = self.debian()
        box.ifup_lies = 1  # the change fails its kernel check, and then resolv.conf cannot be put back
        with self.unwritable("resolv.conf", allowed=1):
            res = self.go(box, STATIC)
        folder = self.backups()[0]
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED AND THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED: enp3s0 has no IPv4 address and its default "
            "route goes through nothing; the undo was not complete (Permission denied). enp3s0 now has 192.168.50.77/24. "
            f"Backup: {folder}. Use [ Revert Last Network Change ] or log in on tty2.",
        )
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifup enp3s0", "ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual(res.steps[-4:], [
            "restored /etc/network/interfaces",
            "could not put /etc/resolv.conf back: Permission denied",
            "ran: systemd-run --scope --quiet --collect -- ifup enp3s0 -> exit 0",
            "the undo was not complete: Permission denied",
        ])
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertIn("nameserver 1.1.1.1\n", self.resolv.read_text())  # the one thing that is not as it was
        self.assertEqual(json.loads((self.state / "network-last-apply.json").read_text())["state"], "done")
        # the revert that the report offers finishes the job
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(self.resolv.read_text(), "search lan\nnameserver 192.168.50.1\n")

    def test_a_revert_that_cannot_put_one_file_back_still_brings_the_interface_up(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        folder = self.backups()[0]
        box.calls.clear()
        with self.unwritable("resolv.conf"):
            res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK REVERT NOT CONFIRMED through ifupdown: the undo was not complete (Permission denied). "
            f"enp3s0 now has 192.168.50.77/24. Backup: {folder}. Log in on tty2.",
        )
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertIn("could not put /etc/resolv.conf back: Permission denied", res.steps)
        # a second revert finds the stanza already put back, which is not "edited since", and finishes the job
        self.assertTrue(nl.revert_available(self.env(box)))
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(self.resolv.read_text(), "search lan\nnameserver 192.168.50.1\n")
        self.assertNotIn("restored /etc/network/interfaces", res.steps)  # it was as the backup has it
        self.assertFalse(nl.revert_available(self.env(box)))

    def test_a_file_that_cannot_be_put_back_does_not_stop_the_files_after_it(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        applied = self.interfaces.read_text()
        folder = self.backups()[0]
        box.calls.clear()
        with self.unwritable("interfaces"):  # the first file of the backup
            res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK REVERT NOT CONFIRMED through ifupdown: the undo was not complete (Permission denied). "
            f"enp3s0 now has 192.168.50.25/24. Backup: {folder}. Log in on tty2.",
        )
        self.assertEqual(res.steps[-4:], [
            "could not put /etc/network/interfaces back: Permission denied",
            "restored /etc/resolv.conf",
            "ran: systemd-run --scope --quiet --collect -- ifup enp3s0 -> exit 0",
            "the undo was not complete: Permission denied",
        ])
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual(self.interfaces.read_text(), applied)
        self.assertEqual(self.resolv.read_text(), "search lan\nnameserver 192.168.50.1\n")
        res = nl.revert_network(self.env(box))  # and once the file can be written the same revert goes through
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)

    def test_restoring_leaves_a_file_alone_only_when_content_mode_and_owner_are_as_saved(self) -> None:
        env = self.env(self.debian())
        self.interfaces.chmod(0o640)
        snap = nl._Snapshot([nl._snapshot_file(env, "/etc/network/interfaces"), nl._snapshot_file(env, "/etc/resolv.conf")], {})
        steps: list[str] = []
        with mock.patch.object(nl, "_atomic_write", side_effect=AssertionError("nothing differs: nothing to write")):
            nl._restore_files(env, snap, steps)
        self.assertEqual(steps, [])
        self.interfaces.chmod(0o600)  # the same bytes under another mode are not "as saved"
        nl._restore_files(env, snap, steps)
        self.assertEqual(steps, ["restored /etc/network/interfaces"])
        self.assertEqual(stat.S_IMODE(self.interfaces.stat().st_mode), 0o640)
        self.interfaces.write_text(DEBIAN_STATIC)
        self.resolv.unlink()
        nl._restore_files(env, snap, steps)
        self.assertEqual(steps[1:], ["restored /etc/network/interfaces", "restored /etc/resolv.conf"])
        self.assertEqual((self.interfaces.read_text(), self.resolv.read_text()), (DEBIAN_DHCP, "search lan\nnameserver 192.168.50.1\n"))

    def test_an_error_nobody_expected_in_the_undo_is_reported_and_the_interface_is_not_left_down(self) -> None:
        box = self.debian()
        box.ifup_lies = 1
        with mock.patch.object(nl, "_restore_files", side_effect=RuntimeError("boom")):
            res = self.go(box, STATIC)
        self.assertEqual(res.status, "broken", res.headline)
        self.assertIn("; the undo was not complete (RuntimeError: boom). enp3s0 now has 192.168.50.25/24.", res.headline)
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifup enp3s0", "ifdown --force enp3s0", "ifup enp3s0"])
        self.assertEqual(json.loads((self.state / "network-last-apply.json").read_text())["state"], "done")
        self.assertIsNone(nl.interrupted_change(self.env(box)))
        self.assertTrue(nl.revert_available(self.env(box)))

    def test_an_address_without_the_requested_default_route_is_rolled_back(self) -> None:
        for wrong in ("192.168.50.254", ""):
            box = self.debian()
            real = box._ifup

            def ifup(argv: list[str], real: object = real, box: FakeBox = box, wrong: str = wrong) -> nl.CmdResult:
                result = real(argv)  # type: ignore[operator]
                if box.addrs["enp3s0"] == [("192.168.50.25/24", False)]:
                    box.gw["enp3s0"] = wrong  # the address is there, the default route is not the one asked for
                return result

            box._ifup = ifup  # type: ignore[method-assign]
            res = self.go(box, STATIC)
            self.assertEqual(res.status, "rolled_back", res.headline)
            self.assertIn(f"enp3s0 has 192.168.50.25/24 and its default route goes through {wrong or 'nothing'}.", res.headline)
            self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
            self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])

    def test_topology_settings_in_the_interfaces_own_stanza_and_an_heir_are_refused(self) -> None:
        cases = (
            (DEBIAN_DHCP.replace("\thostname keystone-ai", "\tbridge_ports enp4s0"), "sets bridge_ports for enp3s0"),
            (DEBIAN_DHCP.replace("\thostname keystone-ai", "\tbond-slaves enp4s0 enp5s0"), "sets bond-slaves for enp3s0"),
            (DEBIAN_DHCP.replace("\thostname keystone-ai", "\tvlan-raw-device enp4s0"), "sets vlan-raw-device for enp3s0"),
            (DEBIAN_STATIC.replace("\tgateway", "\taddress 10.0.0.2/24\n\tgateway"), "sets more than one address for enp3s0"),
            (DEBIAN_DHCP + "iface backup inet dhcp inherits enp3s0\n", "has a stanza for backup that inherits from enp3s0"),
        )
        for text, needle in cases:
            box = self.debian(text)
            before = tree_hash(self.top)
            res = self.go(box, STATIC)
            self.assertEqual(res.status, "refused", needle)
            self.assertEqual(res.headline, f"NETWORK NOT CHANGED: /etc/network/interfaces {needle}, which this console does not manage")
            self.assertEqual(box.changed(), [])
            self.assertEqual(tree_hash(self.top), before, needle)

    def test_a_stanza_behind_a_symbolic_link_or_outside_etc_network_is_refused(self) -> None:
        main = "source /etc/network/interfaces.d/*\n\nauto lo\niface lo inet loopback\n"
        box = self.debian(main)
        (self.root / "srv").mkdir()
        (self.root / "srv/enp3s0").write_text("auto enp3s0\niface enp3s0 inet dhcp\n")
        link = self.root / "etc/network/interfaces.d/enp3s0"
        link.symlink_to("/srv/enp3s0")
        for where in ("/etc/network/interfaces.d/enp3s0", "/srv/enp3s0"):
            before = tree_hash(self.top)
            res = self.go(box, STATIC)
            why = f"NETWORK NOT CHANGED: {where} is a symbolic link or outside /etc/network, which this console does not rewrite"
            self.assertEqual((res.status, res.headline), ("refused", why))
            self.assertEqual((res.manager, box.changed()), ("ifupdown", []))
            self.assertEqual(tree_hash(self.top), before)
            link.unlink(missing_ok=True)  # second round: the same file, named by a source line
            self.interfaces.write_text("source /srv/enp3s0\n" + main)
        self.assertEqual((self.root / "srv/enp3s0").read_text(), "auto enp3s0\niface enp3s0 inet dhcp\n")

    def test_a_resolv_conf_that_is_a_link_is_never_replaced_and_a_request_without_dns_says_so(self) -> None:
        box = self.debian()
        self.resolv.unlink()
        self.stub_resolver()  # systemd-resolved on Debian: the stanza's dns-nameservers line is what reaches it
        stub = self.root / "run/systemd/resolve/stub-resolv.conf"
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.warnings), ("applied", []), res.headline)
        self.assertTrue(self.resolv.is_symlink())
        self.assertEqual(stub.read_text(), "nameserver 127.0.0.53\noptions edns0 trust-ad\n")
        self.assertIn("dns-nameservers 1.1.1.1 9.9.9.9", self.interfaces.read_text())
        self.assertFalse(any("resolv.conf" in step for step in res.steps), res.steps)
        saved = json.loads((self.backups()[0] / "previous.json").read_text())["files"]
        self.assertEqual([item["path"] for item in saved], ["/etc/network/interfaces"])
        # back to DHCP and then static without a DNS server: the stanza names none, and the stub would not show that
        self.assertEqual(self.go(box, DHCP).status, "applied")
        res = self.go(box, nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1"))
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["no DNS server is configured"]), res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED, BUT no DNS server is configured. enp3s0 = 192.168.50.25/24. Keep it, or use [ Revert Last Network "
            "Change ].",
        )
        # a dns-nameservers line the stanza already has is kept, and then that is what the report says
        self.assertEqual(self.go(box, STATIC).warnings, [])
        res = self.go(box, nl.NetRequest("enp3s0", "static", "192.168.50.26/24", "192.168.50.1"))
        self.assertEqual(res.warnings, ["no DNS server was given; the previous ones were kept"])
        self.assertTrue(self.resolv.is_symlink())
        self.assertEqual(stub.read_text(), "nameserver 127.0.0.53\noptions edns0 trust-ad\n")

    def test_a_stale_neighbour_entry_with_a_mac_address_is_not_an_answer(self) -> None:
        box = self.debian()
        box.neigh["192.168.50.1"] = ("FAILED", GW_MAC)  # the kernel still remembers the MAC of a device that is gone
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["gateway 192.168.50.1 does not answer"]), res.headline)
        # and an address nobody answers for any more is not "already in use"
        for state in ("INCOMPLETE", "FAILED"):
            box = self.debian()
            box.neigh["192.168.50.25"] = (state, "aa:bb:cc:00:11:22")
            self.assertEqual(self.go(box, STATIC).status, "applied", state)

    def test_an_address_this_box_already_holds_is_not_in_use_by_another_device(self) -> None:
        (self.root / "sys/class/net/enp4s0").mkdir()
        box = self.debian()
        box.addrs["enp4s0"] = [("192.168.50.25/24", False)]  # the requested address sits on the second NIC of this box
        box.neigh["192.168.50.25"] = ("REACHABLE", "aa:bb:cc:00:11:22")
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertNotIn(("enp3s0", "192.168.50.25"), box.pokes)

    def test_nothing_is_changed_or_reverted_while_the_addresses_cannot_be_read(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        real, failed = box._ip, nl.CmdResult(1, "", "Cannot open netlink socket")
        box._ip = lambda argv: failed if "addr" in argv else real(argv)  # type: ignore[method-assign]
        box.calls.clear()
        before = tree_hash(self.top)
        why = "NETWORK NOT CHANGED: the addresses of enp3s0 cannot be read with the ip tool, so a change could not be checked"
        res = self.go(box, DHCP)
        self.assertEqual((res.status, res.headline), ("refused", why))
        res = nl.revert_network(self.env(box))
        self.assertEqual((res.status, res.headline), ("refused", why))
        self.assertEqual(box.changed(), [])
        self.assertEqual(tree_hash(self.top), before)

    def test_a_dry_run_of_settings_that_are_in_place_sends_nothing(self) -> None:
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        same = nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1", ("192.168.50.1",))
        self.assertEqual(self.go(box, same, dry_run=True).status, "unchanged")
        self.assertEqual(box.pokes, [])
        self.assertEqual(self.go(box, same).status, "unchanged")
        self.assertEqual(box.pokes, [("enp3s0", "192.168.50.1")])


# ---------------------------------------------------------------------------
# Ubuntu Server 24.04 and Arch: systemd-networkd
# ---------------------------------------------------------------------------

class NetworkdTests(BoxCase):
    def netplan_bytes(self) -> bytes:
        return b"".join(p.read_bytes() for p in sorted((self.root / "etc/netplan").iterdir()))

    def test_ubuntu_dhcp_to_static_to_dhcp_through_the_05_file_without_touching_netplan(self) -> None:
        box = self.ubuntu()
        netplan, generated = self.netplan_bytes(), tree_hash(self.root / "run/systemd/network")
        probe = nl.probe_network(self.env(box), "enp3s0")
        self.assertEqual((probe.manager, probe.backend, probe.reason, probe.saved), ("systemd-networkd", "networkd", "", DHCP))
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.manager, res.warnings), ("applied", "systemd-networkd", []), res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED through systemd-networkd: enp3s0 = 192.168.50.25/24, gateway 192.168.50.1 answers. Saved for reboot.",
        )
        self.assertEqual(box.netfile["enp3s0"], nl.NETWORKD_FILE)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
        self.assertEqual(self.ours.stat().st_mode & 0o777, 0o644)
        self.assertIn("RouteMetric=100", self.ours.read_text())  # netplan's DHCP settings travel with the file
        self.assertEqual(box.changed(), ["networkctl reload", "networkctl reconfigure enp3s0"])
        self.assertEqual(self.go(box, STATIC).status, "unchanged")
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED through systemd-networkd: enp3s0 = 192.168.50.77/24 from DHCP. Saved for reboot.",
        )
        self.assertEqual(box.addrs["enp3s0"], [(box.dhcp_lease, True)])
        self.assertIn("RouteMetric=100", self.ours.read_text())
        self.assertIn("# Derived from /run/systemd/network/10-netplan-enp3s0.network:", self.ours.read_text())
        self.assertFalse(any("netplan" in c[0] for c in box.calls))
        self.assertEqual(self.netplan_bytes(), netplan)
        self.assertEqual(sorted(p.name for p in (self.root / "etc/netplan").iterdir()), ["50-cloud-init.yaml"])
        self.assertEqual(tree_hash(self.root / "run/systemd/network"), generated)

    def test_ubuntu_installed_static_can_be_changed(self) -> None:
        # the case a second netplan file cannot handle: address and route lists would be concatenated
        box = self.ubuntu(NETPLAN_STATIC)
        netplan = self.netplan_bytes()
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
        self.assertIn("Domains=lan", self.ours.read_text())
        self.assertEqual(res.previous, nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1", ("192.168.50.1",)))
        self.assertFalse(any("netplan" in c[0] for c in box.calls))
        self.assertEqual(self.netplan_bytes(), netplan)

    def test_the_untouched_request_is_unchanged_and_runs_no_changing_command(self) -> None:
        box = self.ubuntu()
        before = tree_hash(self.top)
        res = self.go(box, DHCP)
        self.assertEqual((res.status, res.headline), ("unchanged", "NETWORK UNCHANGED: enp3s0 already uses DHCP (systemd-networkd)."))
        self.assertEqual(box.changed(), [])
        self.assertFalse(self.ours.exists())
        self.assertEqual(tree_hash(self.top), before)

    def test_a_file_without_ipv4_settings_is_taken_over_and_its_ipv6_settings_stay(self) -> None:
        box = self.arch({"20-v6.network": "[Match]\nName=enp3s0\n\n[Network]\nDHCP=ipv6\nIPv6AcceptRA=yes\n"})
        probe = nl.probe_network(self.env(box), "enp3s0")
        self.assertEqual((probe.manager, probe.reason, probe.saved, probe.addresses), ("systemd-networkd", "", None, ()))
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.previous, res.current), ("applied", None, STATIC), res.headline)
        network = "[Network]\nDHCP=ipv6\nAddress=192.168.50.25/24\nGateway=192.168.50.1\nDNS=1.1.1.1\nDNS=9.9.9.9\nIPv6AcceptRA=yes\n"
        self.assertIn(network, self.ours.read_text())
        # with nothing saved before, "previous settings are back" means: the interface has no IPv4 address again
        real = box._networkctl

        def address_stays(argv: list[str]) -> nl.CmdResult:
            result = real(argv)
            if argv[1] == "reconfigure":
                box.addrs["enp3s0"] = [("192.168.50.25/24", False)]
            return result

        box._networkctl = address_stays  # type: ignore[method-assign]
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK REVERT NOT CONFIRMED through systemd-networkd: the previous settings are not both saved and live. "
            f"enp3s0 now has 192.168.50.25/24. Backup: {self.backups()[0]}. Log in on tty2.",
        )
        box._networkctl = real  # type: ignore[method-assign]
        self.assertTrue(nl.revert_available(self.env(box)))
        self.assertEqual(nl.revert_network(self.env(box)).status, "rolled_back")
        self.assertEqual((box.addrs["enp3s0"], self.ours.exists()), ([], False))

    def test_static_settings_count_while_networkd_still_waits_for_another_protocol(self) -> None:
        # an IPv4-only LAN: networkd keeps the link in "configuring" because no IPv6 router answers
        box = self.arch({"20-ethernet.network": ARCH_ISO})
        box.static_stays_configuring = True
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertIn("systemd-networkd still reports enp3s0 as configuring; the kernel has the address and route", res.steps)
        self.assertEqual(box.admin["enp3s0"], "configuring")
        self.assertLess(box.slept, 10)  # five readings in a row, not the whole 45 s
        self.assertEqual(self.go(box, STATIC).status, "unchanged")

    def test_configuring_without_the_address_in_the_kernel_is_a_failure(self) -> None:
        box = self.arch({"20-ethernet.network": ARCH_ISO})
        box.static_stays_configuring = box.static_gets_no_address = True
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through systemd-networkd: systemd-networkd did not finish configuring enp3s0 within 45 s "
            "(state configuring). Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertGreaterEqual(box.slept, 45)
        self.assertFalse(self.ours.exists())
        self.assertEqual(box.netfile["enp3s0"], "/etc/systemd/network/20-ethernet.network")

    def test_networkctl_status_inside_an_interfaces_list_is_understood(self) -> None:
        box = self.ubuntu()
        box.status_wrapped = True
        self.assertEqual(nl.probe_network(self.env(box), "enp3s0").manager, "systemd-networkd")
        self.assertEqual(self.go(box, STATIC).status, "applied")

    def test_no_dhcp_server_rolls_back_to_the_previous_file(self) -> None:
        box = self.ubuntu(NETPLAN_STATIC)
        box.dhcp_server = False
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through systemd-networkd: no DHCP lease within 45 s "
            "(systemd-networkd reports enp3s0 as configuring). "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.9/24).",
        )
        self.assertFalse(self.ours.exists())
        self.assertEqual(box.netfile["enp3s0"], "/run/systemd/network/10-netplan-enp3s0.network")
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.9/24", False)])
        self.assertIn(f"removed {nl.NETWORKD_FILE}", res.steps)

    def test_rollback_restores_our_own_previous_file(self) -> None:
        box = self.ubuntu()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        text = self.ours.read_text()
        box.dhcp_server = False
        self.assertEqual(self.go(box, DHCP).status, "rolled_back")
        self.assertEqual(self.ours.read_text(), text)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])

    def test_a_file_sorting_before_ours_is_reported_by_name(self) -> None:
        box = self.ubuntu()
        (self.root / "etc/systemd/network/00-admin.network").write_text(WIRED_ETHER)
        box.boot()
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through systemd-networkd: systemd-networkd applies /etc/systemd/network/00-admin.network to enp3s0, "
            "not the console's file. Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertFalse(self.ours.exists())  # our file is removed again

    def test_reload_failure_is_a_failure(self) -> None:
        box = self.ubuntu()
        box.reload_rc = 1
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("Failed to reload network settings: Access denied", res.headline)
        self.assertEqual(box.addrs["enp3s0"], [(box.dhcp_lease, True)])
        self.assertFalse(self.ours.exists())

    def test_networkd_not_enabled_is_refused_unless_netplans_generator_link_exists(self) -> None:
        box = self.ubuntu()
        box.netd_enabled = False
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            (
                "refused",
                "NETWORK NOT CHANGED: systemd-networkd is running but not enabled, so its settings would not survive a reboot",
            ),
        )
        self.assertEqual(box.changed(), [])
        self.assertFalse(self.ours.exists())
        self.assertEqual(tree_hash(self.top), before)
        link = self.root / "run/systemd/generator/multi-user.target.wants"
        link.mkdir(parents=True)
        (link / "systemd-networkd.service").symlink_to("/usr/lib/systemd/system/systemd-networkd.service")
        self.assertEqual(self.go(box, STATIC).status, "applied")

    def test_a_dns_server_named_twice_is_saved_once(self) -> None:
        box = self.ubuntu()
        twice = nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1", ("1.1.1.1", "9.9.9.9", "1.1.1.1", " 9.9.9.9 "))
        res = self.go(box, twice)
        self.assertEqual((res.status, res.current), ("applied", STATIC))
        saved = [line for line in self.ours.read_text().splitlines() if line.startswith("DNS=")]
        self.assertEqual(saved, ["DNS=1.1.1.1", "DNS=9.9.9.9"])
        self.assertEqual(self.go(box, twice).status, "unchanged")

    def test_static_dns_without_resolved_is_a_warning(self) -> None:
        box = self.ubuntu()
        box.resolved_active = False
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied_warn", res.headline)
        self.assertEqual(res.warnings, ["DNS servers saved but not in use: systemd-resolved is not running"])
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED, BUT DNS servers saved but not in use: systemd-resolved is not running. enp3s0 = 192.168.50.25/24. "
            "Keep it, or use [ Revert Last Network Change ].",
        )

    def test_no_name_server_and_a_second_default_route_are_warnings(self) -> None:
        box = self.ubuntu()
        (self.root / "run/systemd/resolve/stub-resolv.conf").write_text("# no servers\n")
        (self.root / "sys/class/net/enp4s0").mkdir()
        box.gw["enp4s0"] = "10.20.0.1"
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied_warn", res.headline)
        self.assertEqual(res.warnings, ["no DNS server is configured", "another default route exists through enp4s0"])
        self.assertEqual(res.lines()[1:], ["Warning: another default route exists through enp4s0"])

    def test_drop_in_files_and_bridge_ports_are_refused(self) -> None:
        box = self.ubuntu()
        folder = self.root / "etc/systemd/network/10-netplan-enp3s0.network.d"
        folder.mkdir()
        (folder / "override.conf").write_text("[Network]\nDomains=corp\n")
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "refused")
        self.assertIn("has drop-in files in /etc/systemd/network/10-netplan-enp3s0.network.d", res.headline)
        (folder / "override.conf").unlink()
        (self.root / "run/systemd/network/10-netplan-enp3s0.network").write_text("[Match]\nName=enp3s0\n\n[Network]\nBridge=br0\n")
        box.boot()
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "refused")
        self.assertIn("/run/systemd/network/10-netplan-enp3s0.network sets Bridge=br0", res.headline)
        self.assertEqual(box.changed(), [])
        self.assertFalse(self.ours.exists())

    def test_arch_iso_file_is_outranked_and_its_other_settings_are_kept(self) -> None:
        box = self.arch({"20-ethernet.network": ARCH_ISO})
        # what the old code wrote sorts after 20-ethernet.network: both commands exit 0 and nothing changes
        legacy = self.root / "etc/systemd/network/20-keystone-appliance.network"
        legacy.write_text(LEGACY_FILE)
        self.assertEqual(box.run(["networkctl", "reload"]).rc, 0)
        self.assertEqual(box.run(["networkctl", "reconfigure", "enp3s0"]).rc, 0)
        self.assertEqual(box.netfile["enp3s0"], "/etc/systemd/network/20-ethernet.network")
        self.assertEqual(box.addrs["enp3s0"], [(box.dhcp_lease, True)])
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(box.netfile["enp3s0"], nl.NETWORKD_FILE)
        text = self.ours.read_text()
        for kept in ("MulticastDNS=yes", "[DHCPv4]", "RouteMetric=100", "[IPv6AcceptRA]", "RequiredForOnline=routable", "DHCP=ipv6"):
            self.assertIn(kept, text)
        self.assertEqual((self.root / "etc/systemd/network/20-ethernet.network").read_text(), ARCH_ISO)
        # the inert file of the old code is moved into the backup folder
        self.assertFalse(legacy.exists())
        self.assertEqual((self.backups()[-1] / "legacy-20-keystone-appliance.network").read_text(), LEGACY_FILE)
        self.assertTrue(any(s.startswith("moved /etc/systemd/network/20-keystone-appliance.network to ") for s in res.steps))

    def test_legacy_file_that_is_in_force_is_the_source_and_stays(self) -> None:
        legacy = LEGACY_FILE.replace("192.168.50.25", "192.168.50.9")
        box = self.arch({"20-keystone-appliance.network": legacy, "20-wired.network": WIRED_ETHER})
        self.assertEqual(box.netfile["enp3s0"], "/etc/systemd/network/20-keystone-appliance.network")
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertTrue((self.root / "etc/systemd/network/20-keystone-appliance.network").exists())
        self.assertIn("# Derived from /etc/systemd/network/20-keystone-appliance.network:", self.ours.read_text())

    def test_second_nic_is_never_reconfigured(self) -> None:
        (self.root / "sys/class/net/enp4s0").mkdir()
        box = self.arch({"20-ethernet.network": WIRED_ETHER})
        box.types["enp4s0"] = "ether"
        box.boot()
        res = self.go(box, STATIC)
        # the second NIC keeps its own DHCP default route, which the report mentions and nothing else
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["another default route exists through enp4s0"]), res.headline)
        self.assertEqual(box.reconf.get("enp4s0", 0), 0)
        self.assertEqual(box.netfile["enp4s0"], "/etc/systemd/network/20-ethernet.network")
        self.assertEqual(box.addrs["enp4s0"], [(box.dhcp_lease, True)])
        named = {c[-1] for c in box.calls if c[0] == "networkctl" and c[1] in ("reconfigure", "--json=short")}
        self.assertEqual(named, {"enp3s0"})

    def wifi(self, files: dict[str, str]) -> FakeBox:
        (self.root / "sys/class/net/wlan0/wireless").mkdir(parents=True)
        for name, text in files.items():
            (self.root / "etc/systemd/network" / name).write_text(text)
        self.stub_resolver()
        box = FakeBox(self.root, set(NETWORKD_TOOLS))
        box.types = {"wlan0": "wlan"}
        box.netd_active = True
        box.boot()
        return box

    def test_iwd_doing_its_own_addressing_is_refused_by_name(self) -> None:
        # archinstall "standalone iwd": networkd runs for wired NICs only, iwd leases the Wi-Fi address itself
        box = self.wifi({"20-wired.network": WIRED_ETHER})
        box.addrs["wlan0"] = [("192.168.50.60/24", True)]
        want = nl.NetRequest("wlan0", "static", "192.168.50.25/24", "192.168.50.1")
        res = self.go(box, want)
        self.assertEqual(res.status, "refused")
        self.assertEqual(
            res.headline, "NETWORK NOT CHANGED: wlan0 already has 192.168.50.60/24 from a network manager this console cannot drive"
        )
        (self.root / "etc/iwd").mkdir(parents=True)
        (self.root / "etc/iwd/main.conf").write_text("[General]\nEnableNetworkConfiguration=true\n")
        box.active_units.add("iwd.service")
        before = tree_hash(self.top)
        res = self.go(box, want)
        self.assertEqual(
            (res.status, res.headline),
            (
                "refused",
                "NETWORK NOT CHANGED: wlan0 is configured by iwd (EnableNetworkConfiguration=true), which this console cannot "
                "drive",
            ),
        )
        # even when a networkd file also matches the Wi-Fi NIC, iwd is named and nothing is written
        (self.root / "etc/systemd/network/20-wlan.network").write_text("[Match]\nName=wl*\n\n[Network]\nDHCP=yes\n")
        box.boot()
        res = self.go(box, want)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: systemd-networkd and iwd (EnableNetworkConfiguration=true) both configure wlan0"),
        )
        self.assertEqual(box.changed(), [])
        self.assertFalse(self.ours.exists())
        (self.root / "etc/systemd/network/20-wlan.network").unlink()
        self.assertEqual(tree_hash(self.top), before)

    def test_wifi_addressed_by_networkd_is_driven_like_a_wired_nic(self) -> None:
        # the ISO's configuration copied to the installation: iwd only associates, networkd does the addressing
        box = self.wifi({"20-wlan.network": "[Match]\nName=wl*\n\n[Network]\nDHCP=yes\n\n[DHCPv4]\nRouteMetric=600\n"})
        box.neigh["192.168.50.1"] = ("REACHABLE", GW_MAC)
        box.active_units.add("iwd.service")
        (self.root / "etc/iwd").mkdir(parents=True)
        (self.root / "etc/iwd/main.conf").write_text("[General]\n#EnableNetworkConfiguration=true\nEnableNetworkConfiguration=false\n")
        res = self.go(box, nl.NetRequest("wlan0", "static", "192.168.50.25/24", "192.168.50.1", ("192.168.50.1",)))
        self.assertEqual((res.status, res.manager), ("applied", "systemd-networkd"), res.headline)
        self.assertIn("RouteMetric=600", self.ours.read_text())

    def test_an_interface_nobody_configures_is_refused_and_never_adopted(self) -> None:
        box = self.arch({})  # networkd runs, no .network file matches: unmanaged
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: enp3s0 is not configured by NetworkManager, systemd-networkd or ifupdown on this box"),
        )
        box.addrs["enp3s0"] = [("192.168.50.60/24", True)]
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: enp3s0 already has 192.168.50.60/24 from a network manager this console cannot drive"),
        )
        self.assertEqual((res.manager, res.addresses), ("", ("192.168.50.60/24",)))
        res = self.go(box, nl.NetRequest("enp9s9", "dhcp"))
        self.assertEqual((res.status, res.headline), ("refused", "NETWORK NOT CHANGED: enp9s9 does not exist on this box"))
        self.assertEqual(box.changed(), [])
        self.assertFalse(self.ours.exists())
        self.assertEqual(tree_hash(self.top), before)

    def test_the_reported_defect_networkd_not_running_writes_nothing(self) -> None:
        # networkctl exists, networkd is not running, and nothing else is recognised here
        box = FakeBox(self.root, set(NETWORKD_TOOLS))
        box.addrs["enp3s0"] = [("192.168.50.60/24", True)]
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "refused")
        self.assertIn("cannot drive", res.headline)
        self.assertEqual(sorted(p.name for p in (self.root / "etc/systemd/network").iterdir()), [])
        self.assertEqual(box.changed(), [])

    def test_bridges_bonds_and_their_ports_are_refused(self) -> None:
        box = self.ubuntu()
        sysfs = self.root / "sys/class/net/enp3s0"
        (sysfs / "master").symlink_to("../br0")
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: enp3s0 is a port of a bridge or bond, which this console does not manage"),
        )
        (sysfs / "master").unlink()
        (sysfs / "uevent").write_text("DEVTYPE=bridge\nINTERFACE=enp3s0\nIFINDEX=2\n")
        self.assertIn("enp3s0 is a bridge device", self.go(box, STATIC).headline)
        (sysfs / "uevent").write_text("INTERFACE=enp3s0\nIFINDEX=2\n")
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertEqual(box.changed(), ["networkctl reload", "networkctl reconfigure enp3s0"])


    def two_nics(self, files: dict[str, str]) -> FakeBox:
        (self.root / "sys/class/net/enp4s0").mkdir()
        (self.root / "sys/class/net/enp4s0/carrier").write_text("1\n")
        box = self.arch(files)
        box.types["enp4s0"] = "ether"
        box.boot()
        box.neigh["10.9.0.1"] = ("REACHABLE", GW_MAC)
        return box

    def test_the_consoles_file_of_another_interface_is_never_overwritten(self) -> None:
        # the console set enp4s0 earlier: its one file is enp4s0's, and enp3s0 has a file of its own
        other = nl.NetRequest("enp4s0", "static", "10.9.0.5/24", "10.9.0.1", ("10.9.0.1",))
        source = "[Match]\nName=enp4s0\n\n[Network]\nDHCP=yes\n"
        self.ours.write_text(nl.derive_network_file(source, "/etc/systemd/network/20-enp4s0.network", "enp4s0", other))
        box = self.two_nics({"10-enp3s0.network": ARCHINSTALL_MANUAL})
        self.assertEqual(box.netfile, {"enp3s0": "/etc/systemd/network/10-enp3s0.network", "enp4s0": nl.NETWORKD_FILE})
        before = tree_hash(self.top)
        reason = (
            "/etc/systemd/network/05-keystone-appliance.network holds the settings of enp4s0; "
            "this console keeps only one interface under systemd-networkd"
        )
        for want, kw in ((STATIC, {}), (STATIC, {"dry_run": True}), (DHCP, {})):
            res = self.go(box, want, **kw)
            self.assertEqual((res.status, res.headline), ("refused", "NETWORK NOT CHANGED: " + reason))
        probe = nl.probe_network(self.env(box), "enp3s0")
        self.assertEqual((probe.manager, probe.reason, probe.drivable), ("systemd-networkd", reason, False))
        self.assertIn("WARNING - " + reason, nl.network_status_line(self.env(box), "enp3s0"))
        self.assertEqual((box.changed(), box.reconf), ([], {}))
        self.assertEqual(tree_hash(self.top), before)
        self.assertEqual((box.netfile["enp4s0"], box.addrs["enp4s0"]), (nl.NETWORKD_FILE, [("10.9.0.5/24", False)]))
        # the interface the file belongs to is still changed through it, and the other one is not touched
        self.assertEqual(nl.probe_network(self.env(box), "enp4s0").reason, "")
        res = self.go(box, nl.NetRequest("enp4s0", "static", "10.9.0.6/24", "10.9.0.1", ("10.9.0.1",)))
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["another default route exists through enp3s0"]), res.headline)
        self.assertEqual((box.addrs["enp4s0"], box.reconf.get("enp3s0", 0)), ([("10.9.0.6/24", False)], 0))
        # a file of that name without a Name= line matches by other means: not this interface's alone either
        self.ours.write_text("[Match]\nType=ether\n\n[Network]\nDHCP=yes\n")
        box.boot()
        self.assertIn("holds the settings of another interface;", self.go(box, STATIC).headline)

    def test_revert_leaves_the_consoles_file_alone_once_it_is_another_interfaces(self) -> None:
        box = self.ubuntu()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        (self.root / "sys/class/net/enp4s0").mkdir()
        by_hand = self.ours.read_text().replace("Name=enp3s0", "Name=enp4s0")
        self.ours.write_text(by_hand)
        box.types["enp4s0"] = "ether"
        box.run(["networkctl", "reload"])
        self.assertEqual(box.netfile["enp4s0"], nl.NETWORKD_FILE)
        calls = len(box.changed())
        res = nl.revert_network(self.env(box))
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: /etc/systemd/network/05-keystone-appliance.network holds the settings of enp4s0; "
                        "this console keeps only one interface under systemd-networkd"),
        )
        self.assertEqual((self.ours.read_text(), len(box.changed())), (by_hand, calls))

    def test_a_byte_that_is_not_utf8_in_the_file_in_force_is_copied_through(self) -> None:
        comment = b"# caf\xe9 (a comment in Latin-1)\n"
        (self.root / "etc/systemd/network/10-enp3s0.network").write_bytes(ARCHINSTALL_MANUAL.encode() + comment)
        box = self.arch({})
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertIn(b"\n" + comment, self.ours.read_bytes())
        self.assertEqual(json.loads((self.state / "network-last-apply.json").read_text())["state"], "done")
        self.assertIsNone(nl.interrupted_change(self.env(box)))
        self.assertEqual(self.go(box, STATIC).status, "unchanged")
        self.assertEqual(self.go(box, DHCP).status, "applied")
        self.assertIn(b"\n" + comment, self.ours.read_bytes())

    def test_an_error_nobody_expected_is_undone_and_reported_and_the_journal_is_closed(self) -> None:
        box = self.ubuntu()
        with mock.patch.object(nl, "derive_network_file", side_effect=RuntimeError("boom\nsecond line")):
            res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through systemd-networkd: an internal error stopped the change (RuntimeError: boom second line). "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertFalse(self.ours.exists())
        self.assertEqual(json.loads((self.state / "network-last-apply.json").read_text())["state"], "done")
        self.assertIsNone(nl.interrupted_change(self.env(box)))
        self.assertFalse(nl.revert_available(self.env(box)))

    def test_a_legacy_file_of_another_interface_or_without_the_old_mark_stays(self) -> None:
        legacy = self.root / "etc/systemd/network/20-keystone-appliance.network"
        other = LEGACY_FILE.replace("Name=enp3s0", "Name=enp4s0").replace("192.168.50.25/24", "10.9.0.5/24")
        other = other.replace("=192.168.50.1", "=10.9.0.1")
        box = self.two_nics({"10-enp3s0.network": ARCHINSTALL_MANUAL, legacy.name: other})
        self.assertEqual(box.netfile["enp4s0"], "/etc/systemd/network/20-keystone-appliance.network")
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied_warn", res.headline)  # the other default route, nothing else
        self.assertEqual(legacy.read_text(), other)
        self.assertFalse(any(step.startswith("moved ") for step in res.steps), res.steps)
        box.run(["networkctl", "reload"])  # what a reboot would do
        self.assertEqual(box.netfile["enp4s0"], "/etc/systemd/network/20-keystone-appliance.network")
        self.assertEqual(box.admin["enp4s0"], "configured")
        self.assertEqual(box.reconf.get("enp4s0", 0), 0)
        # a file of that name that an administrator wrote (no mark in its first line) is not the console's to move either
        by_hand = "# site file\n[Match]\nName=enp3s0\n\n[Network]\nDHCP=yes\n"
        legacy.write_text(by_hand)
        self.assertTrue(self.go(box, DHCP).ok)
        self.assertEqual(legacy.read_text(), by_hand)

    def test_static_without_dns_servers_is_a_warning_behind_the_stub_resolver(self) -> None:
        no_dns = nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1")
        box = self.ubuntu(NETPLAN_STATIC)
        res = self.go(box, no_dns)
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["no DNS server is configured"]), res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED, BUT no DNS server is configured. enp3s0 = 192.168.50.25/24. Keep it, or use [ Revert Last Network "
            "Change ].",
        )
        self.assertNotIn("DNS=", self.ours.read_text())
        # where the resolver file names real servers it is the file that tells
        self.resolv.unlink()
        self.resolv.write_text("nameserver 192.168.50.1\n")
        res = self.go(box, nl.NetRequest("enp3s0", "static", "192.168.50.26/24", "192.168.50.1"))
        self.assertEqual((res.status, res.warnings), ("applied", []), res.headline)
        # an IPv6 server of the file in force is copied into the console's file: then a server is configured
        self.setUp()
        box = self.arch({"10-enp3s0.network": DUAL_STACK.replace("MACAddress=aa:bb:cc:dd:ee:ff", "Name=enp3s0")})
        res = self.go(box, no_dns)
        self.assertEqual((res.status, res.warnings), ("applied", []), res.headline)
        self.assertEqual([ln for ln in self.ours.read_text().splitlines() if ln.startswith("DNS=")], ["DNS=2001:db8::53"])

    def test_a_default_route_with_a_metric_is_refused_and_nothing_is_touched(self) -> None:
        box = self.ubuntu(NETPLAN_STATIC + "Metric=100\n")
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: /run/systemd/network/10-netplan-enp3s0.network sets Metric=100 on its IPv4 default "
                        "route, which this console does not manage"),
        )
        self.assertEqual((box.changed(), self.ours.exists()), ([], False))
        self.assertEqual(tree_hash(self.top), before)

    def test_a_dhcp_request_is_not_accepted_while_networkd_is_still_configuring(self) -> None:
        box = self.ubuntu(NETPLAN_STATIC)
        box.dhcp_stays_configuring = True  # "the kernel has it" ends the wait for static settings only
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("no DHCP lease within 45 s (systemd-networkd reports enp3s0 as configuring)", res.headline)
        self.assertGreaterEqual(box.slept, 45)
        self.assertFalse(self.ours.exists())
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.9/24", False)])

    def test_a_bridge_or_a_bond_itself_is_refused(self) -> None:
        box = self.ubuntu()
        sysfs = self.root / "sys/class/net/enp3s0"
        for folder, kind in (("bridge", "bridge"), ("bonding", "bond")):
            (sysfs / folder).mkdir()
            res = self.go(box, STATIC)
            self.assertEqual(
                (res.status, res.headline),
                ("refused", f"NETWORK NOT CHANGED: enp3s0 is a {kind}, which this console does not manage"),
            )
            (sysfs / folder).rmdir()
        self.assertEqual(box.changed(), [])

    def test_iwd_that_is_set_up_but_not_running_is_no_claim(self) -> None:
        box = self.wifi({"20-wlan.network": "[Match]\nName=wl*\n\n[Network]\nDHCP=yes\n"})
        (self.root / "etc/iwd").mkdir(parents=True)
        (self.root / "etc/iwd/main.conf").write_text("[General]\nEnableNetworkConfiguration=true\n")
        probe = nl.probe_network(self.env(box), "wlan0")  # iwd.service is not active: its file configures nothing
        self.assertEqual((probe.manager, probe.reason), ("systemd-networkd", ""))
        box.active_units.add("iwd.service")
        self.assertEqual(
            nl.probe_network(self.env(box), "wlan0").reason,
            "systemd-networkd and iwd (EnableNetworkConfiguration=true) both configure wlan0",
        )

    def test_revert_refuses_a_backup_that_names_another_file_than_the_consoles(self) -> None:
        box = self.ubuntu()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        (self.root / "etc/hosts").write_text("127.0.0.1 localhost\n")
        meta_path = self.backups()[0] / "previous.json"
        meta = json.loads(meta_path.read_text())
        calls = len(box.changed())
        before = tree_hash(self.root)
        # the record says "did not exist before": putting that back means removing the file it names
        for files in (
            [dict(meta["files"][0], path="/etc/hosts")],
            [dict(meta["files"][0], path="/etc/systemd/network/00-admin.network")],
            [meta["files"][0], dict(meta["files"][0], path="/etc/hosts")],
            [],
        ):
            meta_path.write_text(json.dumps(dict(meta, files=files)))
            res = nl.revert_network(self.env(box))
            self.assertEqual(
                (res.status, res.headline),
                ("refused", "NETWORK NOT CHANGED: the backup does not hold the console's networkd file"),
            )
        self.assertEqual((tree_hash(self.root), len(box.changed())), (before, calls))


# ---------------------------------------------------------------------------
# Omarchy 4 and Arch with NetworkManager
# ---------------------------------------------------------------------------

class NetworkManagerTests(BoxCase):
    def test_dhcp_to_static_to_dhcp_with_the_exact_nmcli_argument_lists(self) -> None:
        box = self.omarchy()
        probe = nl.probe_network(self.env(box), "enp3s0")
        self.assertEqual((probe.manager, probe.backend, probe.reason, probe.saved), ("NetworkManager", "networkmanager", "", DHCP))
        before = tree_hash(self.top)
        res = self.go(box, DHCP)
        self.assertEqual((res.status, res.headline), ("unchanged", "NETWORK UNCHANGED: enp3s0 already uses DHCP (NetworkManager)."))
        self.assertEqual(box.changed(), [])
        self.assertEqual(tree_hash(self.top), before)

        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.manager), ("applied", "NetworkManager"), res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED through NetworkManager: enp3s0 = 192.168.50.25/24, gateway 192.168.50.1 answers. Saved for reboot.",
        )
        self.assertEqual(box.nm, NM_STATIC)
        changing = [c for c in box.calls if "modify" in c or "up" in c]
        self.assertEqual(changing, [
            ["nmcli", "connection", "modify", "uuid", UUID, "ipv4.method", "manual", "ipv4.addresses", "192.168.50.25/24",
             "ipv4.gateway", "192.168.50.1", "ipv4.dns", "1.1.1.1 9.9.9.9"],
            ["nmcli", "--wait", "60", "connection", "up", "uuid", UUID, "ifname", "enp3s0"],
        ])
        self.assertEqual(box.timeouts["nmcli up"], 75)  # nmcli waits 60 s itself; the runner gives it a little longer
        self.assertFalse(self.ours.exists())  # no inert networkd file any more
        self.assertEqual(sorted(p.name for p in (self.root / "etc").iterdir()), ["network", "resolv.conf", "systemd"])
        self.assertEqual(self.go(box, STATIC).status, "unchanged")

        box.calls.clear()
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED through NetworkManager: enp3s0 = 192.168.50.77/24 from DHCP. Saved for reboot.",
        )
        # the three empty values are required: with "ipv4.method auto" alone the static address stays in the profile
        self.assertIn(
            ["nmcli", "connection", "modify", "uuid", UUID, "ipv4.method", "auto",
             "ipv4.addresses", "", "ipv4.gateway", "", "ipv4.dns", ""],
            box.calls,
        )
        self.assertEqual(box.nm, {"method": "auto", "addresses": "", "gateway": "", "dns": ""})

    def test_a_profile_left_under_run_is_rolled_back(self) -> None:
        box = self.omarchy()
        box.nm_saves = False  # the profile stays under /run: it would be lost at reboot
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through NetworkManager: NetworkManager did not save the profile to disk "
            "(/run/NetworkManager/system-connections/Wired connection 1.nmconnection). "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertEqual(box.nm["method"], "auto")
        self.assertEqual(box.changed(), ["nmcli connection modify", "nmcli connection up"] * 2)

    def test_an_undo_that_fails_is_never_reported_as_confirmed(self) -> None:
        box = self.omarchy()
        box.nm_saves = False
        real, count = box._nmcli, {"modify": 0}

        def second_modify_fails(argv: list[str]) -> nl.CmdResult:
            if "modify" in argv:
                count["modify"] += 1
                if count["modify"] == 2:
                    return nl.CmdResult(2, "", "Error: failed to modify ipv4.method: boom.")
            return real(argv)

        box._nmcli = second_modify_fails  # type: ignore[method-assign]
        res = self.go(box, STATIC)
        # the kernel has an address, but it is the one that was being applied, and the profile still holds it
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED AND THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED: NetworkManager did not save the profile to disk "
            "(/run/NetworkManager/system-connections/Wired connection 1.nmconnection). enp3s0 now has 192.168.50.25/24. "
            f"Backup: {self.backups()[0]}. Use [ Revert Last Network Change ] or log in on tty2.",
        )
        self.assertEqual((res.previous, res.current, res.addresses), (DHCP, STATIC, ("192.168.50.25/24",)))
        self.assertTrue(res.steps[-1].endswith("-> exit 2"), res.steps)
        self.assertFalse(res.ok)
        # the one-key revert works once nmcli does
        res = nl.revert_network(self.env(box))
        self.assertEqual((res.status, box.nm["method"]), ("rolled_back", "auto"), res.headline)

    def test_settings_that_do_not_read_back_from_the_profile_are_undone(self) -> None:
        box = self.omarchy()
        box.nm_forgets = True  # exit 0 twice and the kernel has the address, but the profile still says DHCP
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through NetworkManager: NetworkManager did not keep the requested settings. "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertEqual((box.nm, box.addrs["enp3s0"]), (NM_DHCP, [("192.168.50.77/24", True)]))

    def test_an_absolute_link_is_followed_inside_the_root_like_in_a_chroot(self) -> None:
        box = self.omarchy()
        (self.root / "run/kt-resolver").mkdir()
        (self.root / "run/kt-resolver/resolv.conf").write_text("nameserver 10.1.2.3\n")  # exists only in the sandbox
        self.resolv.unlink()
        self.resolv.symlink_to("/run/kt-resolver/resolv.conf")
        self.assertEqual(self.go(box, STATIC).warnings, [])
        self.resolv.unlink()
        self.resolv.symlink_to("/proc/self/mounts")  # exists on the host that runs the test, not in the sandbox
        res = self.go(box, DHCP)
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["no DNS server is configured"]))

    def test_a_netplan_generated_profile_is_refused(self) -> None:
        box = self.omarchy()
        box.nm_file = "/run/NetworkManager/system-connections/netplan-enp3s0.nmconnection"
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            (
                "refused",
                "NETWORK NOT CHANGED: the NetworkManager profile for enp3s0 is generated by netplan; change it in /etc/netplan",
            ),
        )
        self.assertEqual(box.changed(), [])
        self.assertEqual(tree_hash(self.top), before)

    def test_static_then_failed_dhcp_restores_the_profile(self) -> None:
        box = self.omarchy()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        box.dhcp_server = False
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("Error: Connection activation failed: IP configuration could not be reserved", res.headline)
        self.assertEqual(box.nm, NM_STATIC)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
        self.assertEqual((res.previous, res.current), (STATIC, STATIC))

    def test_activation_that_exits_zero_without_a_lease_is_rolled_back(self) -> None:
        box = self.omarchy()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        box.dhcp_lease, box.dhcp_gw = "169.254.9.9/16", ""  # ipv4.may-fail: activation succeeds without a lease
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("no DHCP lease within 60 s", res.headline)
        self.assertEqual(box.nm["method"], "manual")

    def test_unmanaged_and_externally_connected_devices_are_no_claim(self) -> None:
        box = self.omarchy()
        for state in ("10 (unmanaged)", "100 (connected (externally))"):
            box.nm_state = state
            res = self.go(box, STATIC)
            self.assertEqual(res.status, "refused", state)
            self.assertEqual(
                res.headline,
                "NETWORK NOT CHANGED: enp3s0 already has 192.168.50.77/24 from a network manager this console cannot drive",
            )
            self.assertEqual((res.manager, box.changed()), ("", []))
        box.addrs["enp3s0"], box.gw["enp3s0"] = [], ""
        res = self.go(box, STATIC)
        self.assertEqual(
            res.headline,
            "NETWORK NOT CHANGED: enp3s0 is not configured by NetworkManager, systemd-networkd or ifupdown on this box",
        )
        self.assertEqual(box.changed(), [])

    def test_profiles_the_console_does_not_manage_are_refused(self) -> None:
        cases = (
            ({"nm_uuid": ""}, "NetworkManager manages enp3s0 but no connection profile is active on it"),
            ({"nm": dict(NM_DHCP, method="shared")}, "the NetworkManager profile for enp3s0 sets ipv4.method shared"),
            ({"nm": dict(NM_DHCP, method="manual", addresses="10.0.0.2/24, 10.0.1.2/24")}, "sets 2 IPv4 addresses"),
            ({"nm": dict(NM_DHCP, addresses="10.0.0.2/24")}, "sets DHCP and a static IPv4 address together"),
            ({"nm_enabled": False}, "NetworkManager is running but not enabled, so its settings would not survive a reboot"),
            ({"nm_autoconnect": "no"}, "the NetworkManager profile for enp3s0 has autoconnect off, so it would not come up at boot"),
        )
        self.stub_resolver()
        for change, needle in cases:
            box = FakeBox(self.root, {"nmcli", "ip", "systemctl", "networkctl"})
            box.nm = {"method": "auto", "addresses": "", "gateway": "", "dns": ""}
            box.addrs["enp3s0"], box.gw["enp3s0"] = [(box.dhcp_lease, True)], box.dhcp_gw
            for key, value in change.items():
                setattr(box, key, value)
            before = tree_hash(self.top)
            res = self.go(box, STATIC)
            self.assertEqual(res.status, "refused", needle)
            self.assertIn(needle, res.headline)
            self.assertEqual(res.manager, "NetworkManager")
            self.assertEqual(box.changed(), [])
            self.assertEqual(tree_hash(self.top), before)

    def test_nmcli_refusing_the_modify_is_a_failure_and_the_profile_is_put_back(self) -> None:
        box = self.omarchy()
        box.nm_up_fails = True
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("Error: Connection activation failed", res.headline)
        self.assertEqual(box.nm["method"], "auto")
        self.assertEqual(box.addrs["enp3s0"], [(box.dhcp_lease, True)])


    def test_static_without_dns_servers_is_a_warning_behind_the_stub_resolver(self) -> None:
        box = self.omarchy()
        res = self.go(box, nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.50.1"))
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["no DNS server is configured"]), res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK APPLIED, BUT no DNS server is configured. enp3s0 = 192.168.50.25/24. Keep it, or use [ Revert Last Network "
            "Change ].",
        )
        self.assertEqual(box.nm["dns"], "")
        # with servers the same change is green; and a resolver file that names real servers is believed
        self.assertEqual(self.go(box, STATIC).warnings, [])
        self.resolv.unlink()
        self.resolv.write_text("nameserver 192.168.50.1\n")
        res = self.go(box, nl.NetRequest("enp3s0", "static", "192.168.50.26/24", "192.168.50.1"))
        self.assertEqual((res.status, res.warnings), ("applied", []), res.headline)

    def test_a_pulled_cable_is_reported_as_no_link_and_not_as_a_missing_profile(self) -> None:
        box = self.omarchy()
        box.nm_uuid, box.nm_state = "", "20 (unavailable)"  # NetworkManager took the profile off the interface
        box.addrs["enp3s0"], box.gw["enp3s0"] = [], ""
        (self.root / "sys/class/net/enp3s0/carrier").write_text("0\n")
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: no link on enp3s0 - connect the cable and apply again"),
        )
        self.assertEqual((res.manager, box.changed()), ("NetworkManager", []))
        self.assertEqual(tree_hash(self.top), before)
        # a Wi-Fi interface that is not connected has no cable to connect: it keeps the other reason
        (self.root / "sys/class/net/enp3s0/wireless").mkdir()
        self.assertEqual(
            self.go(box, STATIC).headline,
            "NETWORK NOT CHANGED: NetworkManager manages enp3s0 but no connection profile is active on it",
        )

    def test_previous_settings_that_are_live_but_not_saved_again_are_not_called_confirmed(self) -> None:
        box = self.omarchy()
        box.nm_saves = False  # the change is undone because the profile stays under /run ...
        real, count = box._nmcli, {"modify": 0}

        def undo_saves_nothing(argv: list[str]) -> nl.CmdResult:
            if "modify" in argv:
                count["modify"] += 1
                if count["modify"] == 2:
                    return nl.CmdResult(0)  # ... the undo's modify exits 0 and leaves the profile as it is ...
            if "up" in argv and count["modify"] == 2:
                box.addrs["enp3s0"], box.gw["enp3s0"] = [(box.dhcp_lease, True)], box.dhcp_gw  # ... and a lease comes back
                return nl.CmdResult(0)
            return real(argv)

        box._nmcli = undo_saves_nothing  # type: ignore[method-assign]
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "broken", res.headline)
        self.assertIn("THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED", res.headline)
        self.assertIn("enp3s0 now has 192.168.50.77/24.", res.headline)
        self.assertEqual((res.previous, res.current, res.addresses), (DHCP, STATIC, ("192.168.50.77/24",)))


# ---------------------------------------------------------------------------
# The owner decision across managers
# ---------------------------------------------------------------------------

class OwnerTests(BoxCase):
    def test_two_managers_on_one_interface_are_refused_and_both_are_named(self) -> None:
        self.interfaces.write_text(DEBIAN_DHCP)
        box = self.ubuntu()
        box.tools |= {"ifup", "ifdown", "ifquery", "systemd-run"}
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: systemd-networkd and ifupdown both configure enp3s0"),
        )
        self.assertEqual((res.manager, box.changed()), ("", []))
        box.tools.add("nmcli")
        box.nm = {"method": "auto", "addresses": "", "gateway": "", "dns": ""}
        res = self.go(box, STATIC)
        self.assertEqual(res.headline, "NETWORK NOT CHANGED: NetworkManager and systemd-networkd and ifupdown both configure enp3s0")
        self.assertEqual(tree_hash(self.top), before)

    def test_dhcpcd_service_and_connman_are_refused_by_name(self) -> None:
        box = self.debian()
        box.active_units.add("dhcpcd.service")
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: ifupdown and dhcpcd.service both configure enp3s0"),
        )
        self.assertEqual(box.changed(), [])
        self.interfaces.write_text("auto lo\niface lo inet loopback\n")  # dhcpcd alone, the Raspberry Pi OS way of old
        for unit in ("dhcpcd.service", "dhcpcd@enp3s0.service", "connman.service"):
            box.active_units = {unit}
            res = self.go(box, STATIC)
            self.assertEqual(
                (res.status, res.headline),
                ("refused", f"NETWORK NOT CHANGED: enp3s0 is configured by {unit}, which this console cannot drive"),
            )
        self.assertEqual(box.changed(), [])
        self.interfaces.write_text(DEBIAN_DHCP)
        self.assertEqual(tree_hash(self.top), before)

    def test_debian_ifupdown_is_chosen_even_though_networkctl_and_nmcli_exist(self) -> None:
        box = self.debian()
        box.tools.add("nmcli")
        box.nm, box.nm_state = {"method": "auto", "addresses": "", "gateway": "", "dns": ""}, "10 (unmanaged)"
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.manager), ("applied", "ifupdown"), res.headline)
        self.assertFalse(self.ours.exists())

    def test_a_second_nic_without_a_stanza_is_not_adopted(self) -> None:
        (self.root / "sys/class/net/enp4s0").mkdir()
        (self.root / "sys/class/net/enp4s0/carrier").write_text("1\n")
        box = self.debian()
        before = tree_hash(self.top)
        res = self.go(box, nl.NetRequest("enp4s0", "static", "192.168.50.26/24", "192.168.50.1"))
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: enp4s0 is not configured by NetworkManager, systemd-networkd or ifupdown on this box"),
        )
        self.assertEqual(box.changed(), [])
        self.assertEqual(list((self.root / "etc/network/interfaces.d").iterdir()), [])
        self.assertEqual(tree_hash(self.top), before)

    def test_status_line_for_the_installer(self) -> None:
        box = self.debian()
        self.assertEqual(
            nl.network_status_line(self.env(box), "enp3s0"),
            "Network: enp3s0 is configured by ifupdown (DHCP). The tty1 Network step changes it through ifupdown.",
        )
        # The default build has every back end switched off and tty1 refuses an edit: the line must not promise one.
        off = (
            "Network: enp3s0 is configured by ifupdown (DHCP). The tty1 Network step cannot change it yet: changing an "
            "interface managed by ifupdown is switched off in this build until it has passed a test on that OS. To switch it "
            f'on, add the line "ifupdown" to {self.state}/network-backends'
        )
        for enabled in (frozenset(), None, frozenset({"networkd", "networkmanager"})):  # None: there is no switch file
            self.assertEqual(nl.network_status_line(self.env(box, enabled), "enp3s0"), off, enabled)
            self.assertEqual(nl.network_status_line(self.env(box, enabled)), off, enabled)
        self.assertIn("changes it through ifupdown.", nl.network_status_line(self.env(box, frozenset({"ifupdown"})), "enp3s0"))
        # without a name: the interface that carries the default route
        self.assertEqual(nl.network_status_line(self.env(box), ""), nl.network_status_line(self.env(box), "enp3s0"))
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        self.assertEqual(
            nl.network_status_line(self.env(box), "enp3s0"),
            "Network: enp3s0 is configured by ifupdown (192.168.50.9/24). The tty1 Network step changes it through ifupdown.",
        )
        box.active_units.add("connman.service")
        self.assertEqual(
            nl.network_status_line(self.env(box), "enp3s0"),
            "Network: WARNING - ifupdown and connman.service both configure enp3s0. The tty1 Network step cannot change the "
            "address on this box.",
        )
        box.gw.clear()
        self.assertEqual(
            nl.network_status_line(self.env(box)),
            "Network: WARNING - no interface carries a default route. Pick the interface with Enter in the tty1 Network step; "
            "it shows how that card is configured.",
        )
        # No claim about what tty1 can or cannot do: no card is known here, and tty1 lets the operator name one.
        self.assertNotIn("cannot change", nl.network_status_line(self.env(box)))
        self.assertNotIn("cannot change", nl.network_status_line(self.env(box, frozenset({"ifupdown"}))))
        self.assertEqual(box.changed(), [])

    def test_netplan_folders_and_networkds_generated_folder_are_never_written(self) -> None:
        env = self.env(FakeBox(self.root, set()))
        before = tree_hash(self.top)
        for path in (
            "/etc/netplan/60-keystone.yaml", "/run/systemd/network/05-keystone-appliance.network", "/run/netplan/x.yaml",
            "/lib/netplan/00-x.yaml", "/etc/network/../netplan/x.yaml", "//etc//netplan/x.yaml", "etc/netplan/x.yaml",
        ):
            with self.assertRaises(PermissionError, msg=path):
                nl._write_box_file(env, path, b"network: {}\n")
            with self.assertRaises(PermissionError, msg=path):
                nl._restore_files(env, nl._Snapshot([nl._SavedFile(path, b"x")], {}), [])
        self.assertEqual(tree_hash(self.top), before)
        # and '..' never leads out of the sandbox root
        nl._write_box_file(env, "/../../etc/systemd/network/x.network", b"[Match]\n")
        self.assertEqual((self.root / "etc/systemd/network/x.network").read_bytes(), b"[Match]\n")
        self.assertEqual(sorted(p.name for p in self.top.iterdir()), ["etc", "rootfs"])

    def test_no_spelling_of_a_path_of_the_box_leads_out_of_the_root(self) -> None:
        env = self.env(FakeBox(self.root, set()))
        for path in ("/../../etc/hostname", "../../../etc/hostname", "/etc/network/../../../etc/hostname", "//etc//./hostname"):
            self.assertEqual(nl._host_path(env, path), self.root / "etc/hostname", path)  # reads go through here too

    def test_sandbox_root_without_a_runner_executes_nothing_and_leaves_the_tree_identical(self) -> None:
        self.interfaces.write_text(DEBIAN_DHCP)
        (self.root / "run/systemd/network/10-netplan-enp3s0.network").write_text(NETPLAN_DHCP)
        shutil.rmtree(self.root / "run")  # the lock's folder does not even exist
        (self.state / nl.SWITCH_FILE_NAME).write_text("all\n")
        env = nl.NetEnv(self.root, self.state)
        before = tree_hash(self.top)
        probe = nl.probe_network(env, "enp3s0")
        self.assertEqual((probe.manager, probe.saved, probe.addresses), ("", None, ()))
        self.assertIn("enp3s0 is not configured by", probe.reason)
        for kw in ({}, {"dry_run": True}):
            res = nl.apply_network(env, STATIC, **kw)
            self.assertEqual(res.status, "refused")
            self.assertIn("enp3s0 is not configured by", res.headline)
        self.assertEqual(nl.revert_network(env).headline, "NETWORK NOT CHANGED: there is no network change to revert")
        self.assertIsNone(nl.interrupted_change(env))
        self.assertIn("WARNING", nl.network_status_line(env, "enp3s0"))
        self.assertIn("WARNING", nl.network_status_line(env))
        self.assertEqual(tree_hash(self.top), before)

    def test_real_commands_are_never_combined_with_a_test_root(self) -> None:
        class Real(nl.SystemRunner):
            def which(self, name: str) -> str | None:
                raise AssertionError(f"looked for {name} on the real box")

            def run(self, argv: list[str], timeout: float = 20.0, stdin_text: str | None = None) -> nl.CmdResult:
                raise AssertionError(f"would have run {argv[:3]} on the real box")

        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")  # so that there is something to revert
        before = tree_hash(self.top)
        env = nl.NetEnv(self.root, self.state, Real(), ALL)
        why = f"NETWORK NOT CHANGED: real commands cannot be combined with the test root {self.root}"
        self.assertEqual(nl.apply_network(env, DHCP).headline, why)
        self.assertEqual((nl.revert_network(env).status, nl.revert_network(env).headline), ("refused", why))
        self.assertEqual(tree_hash(self.top), before)

    @unittest.skipIf(os.geteuid() == 0, "needs a caller that is not root")
    def test_on_the_real_root_only_root_may_change_and_nothing_runs_before_that_is_known(self) -> None:
        class Trap:
            def __getattr__(self, name: str) -> object:
                raise AssertionError(f"the runner was used ({name}) although the caller is not root")

        env = nl.NetEnv(Path("/"), self.state, Trap(), ALL)
        self.assertEqual(nl.apply_network(env, STATIC).headline, "NETWORK NOT CHANGED: network settings can only be changed by root")
        self.assertEqual(nl.revert_network(env).headline, "NETWORK NOT CHANGED: network settings can only be changed by root")
        self.assertEqual(list(self.state.iterdir()), [])


    def test_probe_and_status_line_refuse_what_is_not_an_interface_name(self) -> None:
        box = self.debian()
        for name in ("../../etc", "..", "a/b", "enp3s0;reboot", "-a", "x" * 16, "enp3s0 --all", "$(reboot)", "eth0\x1b[2J"):
            probe = nl.probe_network(self.env(box), name)
            self.assertEqual((probe.manager, probe.drivable, probe.saved), ("", False, None), name)
            self.assertTrue(probe.reason.endswith("' is not a network interface name"), probe.reason)
            self.assertTrue(probe.reason.isprintable(), name)
            line = nl.network_status_line(self.env(box), name)
            self.assertTrue(line.startswith("Network: WARNING - '") and "is not a network interface name" in line, line)
        self.assertEqual(nl.probe_network(self.env(box), " ").reason, "no network interface was chosen")
        self.assertEqual(box.calls, [])


# ---------------------------------------------------------------------------
# The switch (release gate), dry run and the tree hash
# ---------------------------------------------------------------------------

class SwitchTests(BoxCase):
    def boxes(self) -> list[tuple[str, str, object]]:
        return [
            ("ifupdown", "ifupdown", self.debian),
            ("networkd", "systemd-networkd", self.ubuntu),
            ("networkmanager", "NetworkManager", self.omarchy),
        ]

    def test_with_nothing_enabled_every_changing_request_is_refused_with_the_message(self) -> None:
        for key, manager, build in self.boxes():
            self.setUp()
            box = build()  # type: ignore[operator]
            before = tree_hash(self.top)
            for enabled in (frozenset(), None, ALL - {key}):  # None: no network-backends file exists
                res = self.go(box, STATIC, enabled)
                self.assertEqual(res.status, "refused", key)
                self.assertEqual(
                    res.headline,
                    f"NETWORK NOT CHANGED: changing an interface managed by {manager} is switched off in this build until it has "
                    f'passed a test on that OS. To switch it on, add the line "{key}" to {self.state}/network-backends',
                )
                self.assertEqual((res.manager, res.backend, res.previous), (manager, key, DHCP))
            self.assertEqual(box.changed(), [])
            self.assertEqual(box.pokes, [])
            self.assertEqual(tree_hash(self.top), before, key)
            # unchanged and planned still work
            res = self.go(box, DHCP, frozenset())
            self.assertEqual((res.status, res.manager), ("unchanged", manager))
            res = self.go(box, STATIC, frozenset(), dry_run=True)
            self.assertEqual((res.status, res.manager), ("planned", manager))
            self.assertEqual(
                res.headline,
                f"NETWORK PLAN: enp3s0 would be set to 192.168.50.25/24 via 192.168.50.1 through {manager}. Nothing was changed.",
            )
            # the plan says that this build would not carry it out
            self.assertEqual(res.warnings, [nl.switched_off_reason(self.env(box), key)])
            self.assertTrue(res.warnings[0].startswith(f"changing an interface managed by {manager} is switched off in this build"))
            self.assertTrue(res.steps and all(s.startswith("would ") for s in res.steps), res.steps)
            # the probe never depends on the switch; the status line says what this build does
            self.assertEqual(nl.probe_network(self.env(box, frozenset()), "enp3s0").reason, "")
            for enabled in (frozenset(), None, ALL - {key}):
                line = nl.network_status_line(self.env(box, enabled), "enp3s0")
                self.assertTrue(line.startswith(f"Network: enp3s0 is configured by {manager} ("), line)
                self.assertTrue(line.endswith(f". The tty1 Network step cannot change it yet: {res.warnings[0]}"), line)
            self.assertIn(f"changes it through {manager}.", nl.network_status_line(self.env(box, frozenset({key})), "enp3s0"))
            self.assertEqual(box.changed(), [])
            self.assertEqual(tree_hash(self.top), before, key)
            # switched on: the same request goes through, and the plan carries no warning
            self.assertEqual(self.go(box, STATIC, frozenset({key}), dry_run=True).warnings, [])
            self.assertEqual(self.go(box, STATIC, frozenset({key})).status, "applied", key)
            self._td.cleanup()

    def test_saved_but_not_live_is_refused_too_when_the_back_end_is_off(self) -> None:
        box = self.debian()
        box.addrs["enp3s0"], box.gw["enp3s0"] = [], ""  # DHCP is saved, but there is no lease
        res = self.go(box, DHCP, frozenset())
        self.assertEqual(res.status, "refused")
        self.assertIn("switched off in this build", res.headline)
        self.assertEqual(box.changed(), [])

    def test_the_switch_file(self) -> None:
        env = nl.NetEnv(self.root, self.state)
        self.assertEqual(nl.enabled_backends(env), frozenset())  # a missing file means none
        switch = self.state / nl.SWITCH_FILE_NAME
        switch.write_text("# release gate\nifupdown\n  networkd , bogus  # passed on Ubuntu 24.04\n#networkmanager\n")
        self.assertEqual(nl.enabled_backends(env), frozenset({"ifupdown", "networkd"}))
        switch.write_text("IfUpDown\n")
        self.assertEqual(nl.enabled_backends(env), frozenset({"ifupdown"}))
        switch.write_text("all  # every back end\n")
        self.assertEqual(nl.enabled_backends(env), ALL)
        switch.write_text("# all\n")
        self.assertEqual(nl.enabled_backends(env), frozenset())
        # the value in the environment wins over the file
        switch.write_text("all\n")
        self.assertEqual(nl.enabled_backends(nl.NetEnv(self.root, self.state, None, frozenset())), frozenset())
        self.assertEqual(nl.enabled_backends(nl.NetEnv(self.root, self.state, None, frozenset({"all"}))), ALL)
        box = self.debian()
        self.assertEqual(self.go(box, STATIC, None).status, "applied")  # read from the file
        switch.write_text("networkd\n")
        self.assertEqual(self.go(box, DHCP, None).status, "refused")

    def test_dry_run_refused_and_unchanged_leave_the_whole_tree_byte_identical(self) -> None:
        for key, manager, build in self.boxes():
            self.setUp()
            box = build()  # type: ignore[operator]
            before = tree_hash(self.top)
            results = [
                self.go(box, STATIC, dry_run=True),
                self.go(box, DHCP, dry_run=True),
                self.go(box, DHCP),
                self.go(box, STATIC, frozenset()),
                self.go(box, nl.NetRequest("enp3s0", "static", "192.168.50.25/24", "192.168.60.1")),
                self.go(box, nl.NetRequest("nosuch0", "dhcp")),
            ]
            self.assertEqual([r.status for r in results], ["planned", "unchanged", "unchanged", "refused", "refused", "refused"], key)
            nl.probe_network(self.env(box), "enp3s0")
            nl.network_status_line(self.env(box), "enp3s0")
            self.assertIsNone(nl.interrupted_change(self.env(box)))
            self.assertFalse(nl.revert_available(self.env(box)))
            self.assertEqual(nl.revert_network(self.env(box)).status, "refused")
            self.assertEqual(box.changed(), [], key)
            self.assertEqual(tree_hash(self.top), before, key)
            self.assertFalse((self.root / nl.LOCK_FILE.lstrip("/")).exists())
            self._td.cleanup()

    def test_dry_run_names_the_commands_that_would_run(self) -> None:
        res = self.go(self.debian(), STATIC, dry_run=True)
        self.assertEqual(res.steps, [
            "would run: systemd-run --scope --quiet --collect -- ifdown --force enp3s0",
            "would rewrite the 'iface enp3s0 inet' stanza in /etc/network/interfaces",
            "would rewrite the nameserver lines of /etc/resolv.conf",
            "would run: ifquery enp3s0",
            "would run: systemd-run --scope --quiet --collect -- ifup enp3s0",
        ])
        self.setUp()
        res = self.go(self.ubuntu(), STATIC, dry_run=True)
        self.assertEqual(res.steps, [
            "would write /etc/systemd/network/05-keystone-appliance.network (derived from "
            "/run/systemd/network/10-netplan-enp3s0.network)",
            "would run: networkctl reload",
            "would run: networkctl reconfigure enp3s0",
        ])
        self.setUp()
        res = self.go(self.omarchy(), DHCP.__class__("enp3s0", "static", "192.168.50.25/24", "192.168.50.1"), dry_run=True)
        self.assertEqual(res.steps, [
            f"would run: nmcli connection modify uuid {UUID} ipv4.method manual ipv4.addresses 192.168.50.25/24 ipv4.gateway "
            "192.168.50.1 ipv4.dns ''",
            f"would run: nmcli --wait 60 connection up uuid {UUID} ifname enp3s0",
        ])


# ---------------------------------------------------------------------------
# Lock, backups, journal, revert and the interrupted change
# ---------------------------------------------------------------------------

class JournalTests(BoxCase):
    def test_another_change_in_progress_is_refused_before_anything_is_looked_at(self) -> None:
        box = self.debian()
        lock = self.root / nl.LOCK_FILE.lstrip("/")
        with open(lock, "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            res = self.go(box, STATIC)
            self.assertEqual((res.status, res.headline), ("refused", "NETWORK NOT CHANGED: another network change is in progress"))
            self.assertEqual(nl.revert_network(self.env(box)).headline, "NETWORK NOT CHANGED: another network change is in progress")
            self.assertEqual(self.go(box, STATIC, dry_run=True).status, "planned")  # a plan takes no lock
            self.assertEqual(box.changed(), [])
            self.assertTrue(lock.exists())  # somebody else's lock is not ours to remove
        lock.unlink()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertFalse(lock.exists())

    def test_backup_folder_holds_what_was_there_with_tight_modes(self) -> None:
        box = self.debian()
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied")
        folders = self.backups()
        self.assertEqual(len(folders), 1)
        folder = folders[0]
        self.assertEqual(res.backup_dir, str(folder))
        self.assertRegex(folder.name, r"^\d{8}T\d{6}Z-ifupdown$")
        self.assertEqual(folder.parent, self.state / "network-backup")
        self.assertEqual(folder.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        for path in folder.rglob("*"):
            self.assertEqual(path.stat().st_mode & 0o777, 0o700 if path.is_dir() else 0o600, path)
        meta = json.loads((folder / "previous.json").read_text())
        found = (meta["state"], meta["iface"], meta["backend"], meta["manager"])
        self.assertEqual(found, ("applied", "enp3s0", "ifupdown", "ifupdown"))
        self.assertEqual((meta["previous"]["mode"], meta["request"]["address"]), ("dhcp", "192.168.50.25/24"))
        self.assertEqual(meta["kernel"], {"addresses": ["192.168.50.77/24"], "gateways": ["192.168.50.1"]})
        stored = {item["path"]: (folder / item["stored"]).read_text() for item in meta["files"]}
        self.assertEqual(stored, {"/etc/network/interfaces": DEBIAN_DHCP, "/etc/resolv.conf": "search lan\nnameserver 192.168.50.1\n"})
        journal = json.loads((self.state / "network-last-apply.json").read_text())
        found = (journal["state"], journal["op"], journal["report"]["status"], journal["backup_dir"])
        self.assertEqual(found, ("done", "apply", "applied", str(folder)))
        self.assertEqual((self.state / "network-last-apply.json").stat().st_mode & 0o777, 0o600)
        self.assertTrue(nl.revert_available(self.env(box)))
        # NetworkManager: the four property values and the profile file name
        self.setUp()
        box = self.omarchy()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        meta = json.loads((self.backups()[0] / "previous.json").read_text())
        self.assertEqual(meta["values"], {
            "uuid": UUID, "method": "auto", "addresses": "", "gateway": "", "dns": "",
            "filename": "/run/NetworkManager/system-connections/Wired connection 1.nmconnection",
        })
        self.assertEqual(meta["files"], [])

    def test_the_ten_newest_backups_are_kept(self) -> None:
        box = self.ubuntu()
        for round_ in range(7):
            self.assertEqual(self.go(box, STATIC).status, "applied", round_)
            self.assertEqual(self.go(box, DHCP).status, "applied", round_)
        folders = self.backups()
        self.assertEqual(len(folders), 10)
        seqs = sorted(json.loads((f / "previous.json").read_text())["seq"] for f in folders)
        self.assertEqual(seqs, list(range(5, 15)))
        # a stray folder and a stray file beside them are never removed
        (self.state / "network-backup/keep-me").mkdir()
        (self.state / "network-backup/notes.txt").write_text("x")
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertTrue((self.state / "network-backup/keep-me").is_dir())
        self.assertTrue((self.state / "network-backup/notes.txt").is_file())
        self.assertEqual(len(self.backups()), 12)

    def test_revert_puts_the_previous_settings_back_for_every_manager(self) -> None:
        for key, build, original in (
            ("ifupdown", self.debian, lambda: self.interfaces.read_text() == DEBIAN_DHCP),
            ("networkd", self.ubuntu, lambda: not self.ours.exists()),
            ("networkmanager", self.omarchy, lambda: True),
        ):
            self.setUp()
            box = build()
            env = self.env(box)
            self.assertFalse(nl.revert_available(env))
            self.assertEqual(self.go(box, STATIC).status, "applied", key)
            self.assertTrue(nl.revert_available(env))
            self.assertEqual(nl.revert_network(self.env(box, frozenset())).status, "refused")  # the switch gates the revert as well
            self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
            box.calls.clear()
            res = nl.revert_network(env)
            self.assertEqual(res.status, "rolled_back", res.headline)
            self.assertEqual(
                res.headline,
                f"NETWORK REVERTED through {nl.MANAGER_NAMES[key]}: previous settings are back and confirmed (enp3s0 = "
                "192.168.50.77/24).",
            )
            self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
            self.assertTrue(original(), key)
            self.assertEqual((res.previous, res.current), (STATIC, DHCP))
            self.assertTrue(box.changed())
            self.assertEqual(json.loads((self.state / "network-last-apply.json").read_text())["op"], "revert")
            # reverted once: there is nothing left to revert, and nothing runs
            self.assertFalse(nl.revert_available(env))
            box.calls.clear()
            res = nl.revert_network(env)
            self.assertEqual((res.status, res.headline), ("refused", "NETWORK NOT CHANGED: there is no network change to revert"))
            self.assertEqual(box.calls, [])
            self._td.cleanup()

    def test_revert_goes_back_over_the_last_change_that_took_effect(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        box.dhcp_server = False
        self.assertEqual(self.go(box, DHCP).status, "rolled_back")  # this attempt left nothing behind
        box.dhcp_server = True
        (self.state / "network-backup/20990101T000000Z-ifupdown").mkdir()  # a folder without a record
        (self.state / "network-backup/20990101T000001Z-ifupdown").mkdir()  # and one with half a record that sorts newest
        (self.state / "network-backup/20990101T000001Z-ifupdown/previous.json").write_text('{"seq": 99, "state": "half"}')
        self.assertTrue(nl.revert_available(self.env(box)))
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])

    def test_revert_refuses_when_the_interfaces_file_was_edited_since(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        with open(self.interfaces, "a") as handle:
            handle.write("\nauto enp4s0\niface enp4s0 inet dhcp\n")
        edited = self.interfaces.read_text()
        box.calls.clear()
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "refused")
        folder = self.backups()[0]
        self.assertIn(f"/etc/network/interfaces was edited after the last network change; put it back by hand from {folder}", res.headline)
        self.assertEqual(box.changed(), [])
        self.assertEqual(self.interfaces.read_text(), edited)

    def test_revert_refuses_when_the_owner_changed_or_the_backup_was_tampered_with(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        box.active_units.add("connman.service")
        res = nl.revert_network(self.env(box))
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: enp3s0 is no longer configured by ifupdown alone"),
        )
        box.active_units.clear()
        # the same when another manager this console can drive has taken the interface over since
        (self.root / "etc/systemd/network/20-wired.network").write_text(WIRED_ETHER)
        tools, box.tools = set(box.tools), box.tools - {"ifup", "ifdown", "ifquery"}
        box.netd_active = True
        box.boot()
        self.assertEqual(nl.probe_network(self.env(box), "enp3s0").manager, "systemd-networkd")
        calls = len(box.changed())
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.headline, "NETWORK NOT CHANGED: enp3s0 is no longer configured by ifupdown alone")
        self.assertEqual((res.status, len(box.changed())), ("refused", calls))
        (self.root / "etc/systemd/network/20-wired.network").unlink()
        box.netd_active, box.tools = False, tools
        box.addrs["enp3s0"], box.gw["enp3s0"] = [("192.168.50.25/24", False)], "192.168.50.1"
        meta_path = self.backups()[0] / "previous.json"
        meta = json.loads(meta_path.read_text())
        meta["files"][0].pop("after", None)
        for path, needle in (
            ("/etc/passwd", "the backup does not hold an ifupdown configuration this console can put back"),
            ("/etc/network/../passwd", f"the backup in {self.backups()[0]} is incomplete"),
            ("/etc/network/../netplan/01-x.yaml", f"the backup in {self.backups()[0]} is incomplete"),
        ):
            meta["files"][0]["path"] = path
            meta_path.write_text(json.dumps(meta))
            res = nl.revert_network(self.env(box))
            self.assertEqual(res.status, "refused", path)
            self.assertIn(needle, res.headline)
        self.assertFalse((self.root / "etc/passwd").exists())
        self.assertFalse((self.root / "etc/netplan").exists())
        self.assertEqual(box.changed()[2:], [])  # only the apply's own ifdown and ifup ever ran

    def test_a_backup_record_of_the_wrong_shape_is_refused_and_never_raises(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        meta_path = self.backups()[0] / "previous.json"
        good = meta_path.read_text()
        before = tree_hash(self.root)

        def refused(change: object) -> str:
            meta = json.loads(good)
            change(meta)  # type: ignore[operator]
            meta_path.write_text(json.dumps(meta))
            res = nl.revert_network(self.env(box))
            self.assertEqual(res.status, "refused", res.headline)
            json.dumps(res.to_dict())
            return res.headline

        incomplete = f"NETWORK NOT CHANGED: the backup in {self.backups()[0]} is incomplete"
        wrong_files = "NETWORK NOT CHANGED: the backup does not hold an ifupdown configuration this console can put back"
        for field, bad in (
            ("mode", -1), ("mode", 0o10000), ("mode", "0644"), ("mode", True), ("mode", None), ("mode", 1.5),
            ("uid", -5), ("uid", 2 ** 40), ("gid", -5), ("gid", "0"), ("gid", [0]),
            ("path", 5), ("path", None), ("path", "etc/network/interfaces"), ("path", "/etc//network/interfaces"),
            ("stored", "files/9"), ("stored", "../previous.json"), ("stored", "files/"), ("stored", 7),
        ):
            self.assertEqual(refused(lambda meta: meta["files"][0].__setitem__(field, bad)), incomplete, (field, bad))
        for bad in (5, "x", {"a": 1}, [5], ["x"], [[]], True):
            self.assertEqual(refused(lambda meta: meta.__setitem__("files", bad)), incomplete, bad)
        for bad in (5, "x", [1], {"uuid": 5}, True):
            self.assertEqual(refused(lambda meta: meta.__setitem__("values", bad)), incomplete, bad)
        for bad in ("x", None, 5, "networkd; reboot", ["ifupdown"]):
            self.assertEqual(refused(lambda meta: meta.__setitem__("backend", bad)), incomplete, bad)
        for bad in ("../../etc", "", None, ["enp3s0"], "enp3s0 --all"):
            self.assertEqual(refused(lambda meta: meta.__setitem__("iface", bad)), incomplete, bad)
        # only the file the stanza lives in and resolv.conf are ever put back: no hook script, no third file, no missing stanza file
        self.assertEqual(refused(lambda meta: meta["files"][0].__setitem__("path", "/etc/network/if-up.d/zz-hook")), wrong_files)
        self.assertEqual(refused(lambda meta: meta["files"].append(dict(meta["files"][1], path="/etc/hosts"))), wrong_files)
        self.assertEqual(refused(lambda meta: meta["files"].append(dict(meta["files"][1]))), wrong_files)
        self.assertEqual(refused(lambda meta: meta["files"][0].__setitem__("stored", None)), wrong_files)
        self.assertEqual(refused(lambda meta: meta.__setitem__("files", [])), wrong_files)
        self.assertEqual(refused(lambda meta: meta.__setitem__("files", meta["files"][1:])), wrong_files)
        # a stored file that is a symbolic link is not read
        stored = self.backups()[0] / "files/0"
        kept = stored.read_bytes()
        stored.unlink()
        stored.symlink_to("/etc/hostname")
        self.assertEqual(refused(lambda meta: None), incomplete)
        stored.unlink()
        stored.write_bytes(kept)
        self.assertEqual((tree_hash(self.root), box.changed()[2:]), (before, []))
        # what the kernel showed before is only used to confirm the result: any shape of it is survived
        for bad in (5, "x", [[]], True, {"addresses": 7}, None):
            meta = json.loads(good)
            meta["kernel"] = bad
            meta_path.write_text(json.dumps(meta))
            self.assertTrue(nl.revert_available(self.env(box)))
        self.assertEqual(nl.revert_network(self.env(box)).status, "rolled_back")
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)

    def test_revert_leaves_a_resolv_conf_alone_that_has_become_a_link_since(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertIn("nameserver 1.1.1.1\n", self.resolv.read_text())
        self.resolv.unlink()  # systemd-resolved was installed after the change
        self.stub_resolver()
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertIn("left /etc/resolv.conf alone: it is a symbolic link now", res.steps)
        self.assertTrue(self.resolv.is_symlink())
        self.assertEqual(self.resolv.read_text(), "nameserver 127.0.0.53\noptions edns0 trust-ad\n")
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)

    def test_revert_touches_only_the_networkmanager_profile_that_was_changed(self) -> None:
        box = self.omarchy()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        meta_path = self.backups()[0] / "previous.json"
        good = meta_path.read_text()
        calls = len(box.changed())
        # another profile is active on the interface now: the old one may belong to a second interface by now
        mine, box.nm_uuid = box.nm_uuid, "99999999-aaaa-4bbb-8ccc-dddddddddddd"
        res = nl.revert_network(self.env(box))
        self.assertEqual(
            (res.status, res.headline),
            ("refused", "NETWORK NOT CHANGED: enp3s0 now uses another NetworkManager profile than the one "
                        "the last network change was made in"),
        )
        box.nm_uuid = mine
        # values nmcli itself would never have printed are not handed back to it
        unusable = "NETWORK NOT CHANGED: the backup does not hold a NetworkManager profile this console can put back"
        for key, bad in (
            ("method", "shared"), ("method", ""), ("addresses", "192.168.50.9/24, 10.0.0.9/8"), ("addresses", "ipv6.method"),
            ("gateway", "ipv4.never-default"), ("gateway", "192.168.50.1 connection.autoconnect no"), ("dns", "1.1.1.1 x"),
            ("dns", "fd00::53"), ("addresses", "192.168.50.9/24"),
        ):
            meta = json.loads(good)
            meta["values"][key] = bad
            meta_path.write_text(json.dumps(meta))
            res = nl.revert_network(self.env(box))
            self.assertEqual((res.status, res.headline), ("refused", unusable), (key, bad))
        for bad in ("", "x y", "-h", "uuid; reboot"):
            meta = json.loads(good)
            meta["values"]["uuid"] = bad
            meta_path.write_text(json.dumps(meta))
            res = nl.revert_network(self.env(box))
            self.assertEqual(res.headline, "NETWORK NOT CHANGED: the backup does not name a NetworkManager profile", bad)
        self.assertEqual(len(box.changed()), calls)
        # with no profile active at all (the state a failed change can leave behind) the revert is what brings one back
        meta_path.write_text(good)
        box.nm_uuid, box.nm_state = "", "30 (disconnected)"
        real = box._nmcli

        def profile_comes_back(argv: list[str]) -> nl.CmdResult:
            if "modify" in argv or "up" in argv:
                box.nm_uuid, box.nm_state = mine, "100 (connected)"
            return real(argv)

        box._nmcli = profile_comes_back  # type: ignore[method-assign]
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual((box.nm, box.addrs["enp3s0"]), (NM_DHCP, [("192.168.50.77/24", True)]))

    def test_power_loss_in_the_middle_is_reported_at_the_next_start_and_nothing_is_changed_automatically(self) -> None:
        box = self.debian()
        self.assertIsNone(nl.interrupted_change(self.env(box)))
        box.power_loss = lambda argv: "ifup" in argv
        with self.assertRaises(PowerLoss):
            self.go(box, STATIC)
        box.power_loss = None
        self.assertFalse((self.root / nl.LOCK_FILE.lstrip("/")).exists())
        self.assertEqual(json.loads((self.state / "network-last-apply.json").read_text())["state"], "in-progress")
        box.calls.clear()
        before = tree_hash(self.top)
        res = nl.interrupted_change(self.env(box, frozenset()))  # does not depend on the switch
        self.assertIsNotNone(res)
        self.assertEqual(res.status, "broken")
        self.assertEqual(
            res.headline,
            "A NETWORK CHANGE WAS INTERRUPTED and enp3s0 does not match the saved settings. Use [ Revert Last Network Change ].",
        )
        self.assertEqual((res.manager, res.previous, res.backup_dir), ("ifupdown", DHCP, str(self.backups()[0])))
        self.assertEqual(box.changed(), [])
        self.assertEqual(tree_hash(self.top), before)  # read-only: the journal still says in-progress
        # while a change is running in another process the journal is not "interrupted"
        with open(self.root / nl.LOCK_FILE.lstrip("/"), "w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertIsNone(nl.interrupted_change(self.env(box)))
        (self.root / nl.LOCK_FILE.lstrip("/")).unlink()
        # the offered revert puts the DHCP stanza back
        self.assertTrue(nl.revert_available(self.env(box)))
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertIsNone(nl.interrupted_change(self.env(box)))

    def test_interrupted_after_the_change_took_effect_says_that_it_matches(self) -> None:
        for build in (self.debian, self.ubuntu, self.omarchy):
            self.setUp()
            box = build()
            # everything is applied; the power goes while the gateway is being checked
            box.power_loss = lambda argv: "neigh" in argv and "192.168.50.1" in argv
            with self.assertRaises(PowerLoss):
                self.go(box, STATIC)
            box.power_loss = None
            res = nl.interrupted_change(self.env(box))
            self.assertEqual(
                (res.status, res.headline),
                ("applied_warn", "A NETWORK CHANGE WAS INTERRUPTED. enp3s0 matches the new settings."),
            )
            self.assertEqual(res.current, STATIC)
            # a dry run does not close the journal; applying the same settings again finds them in place and does
            self.assertEqual(self.go(box, STATIC, dry_run=True).status, "unchanged")
            self.assertIsNotNone(nl.interrupted_change(self.env(box)))
            box.calls.clear()
            self.assertEqual(self.go(box, STATIC, frozenset()).status, "unchanged")
            self.assertEqual(box.changed(), [])
            self.assertIsNone(nl.interrupted_change(self.env(box)))
            journal = json.loads((self.state / "network-last-apply.json").read_text())
            self.assertEqual((journal["state"], journal["report"]["status"]), ("done", "unchanged"))
            self._td.cleanup()

    def test_a_backup_that_cannot_be_written_stops_the_change_before_it_starts(self) -> None:
        box = self.debian()
        (self.state / "network-backup").write_text("not a folder")
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "refused")
        self.assertIn("the backup could not be written under", res.headline)
        self.assertEqual(box.changed(), [])
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        # the same when the journal cannot be written: no command runs and no backup is left to "revert"
        (self.state / "network-backup").unlink()
        (self.state / "network-last-apply.json").mkdir()
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "refused")
        self.assertIn("the backup could not be written under", res.headline)
        self.assertEqual((box.changed(), self.backups()), ([], []))
        self.assertFalse(nl.revert_available(self.env(box)))
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)


    def test_attempts_that_were_undone_never_push_out_the_backup_a_revert_needs(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        needed = self.backups()[0]
        box.dhcp_server = False
        for _ in range(nl.BACKUPS_KEPT + 2):
            self.assertEqual(self.go(box, DHCP).status, "rolled_back")
        self.assertIn(needed, self.backups())
        self.assertEqual(len(self.backups()), nl.BACKUPS_KEPT + 1)  # the ten newest and the one a revert would use
        self.assertTrue(nl.revert_available(self.env(box)))
        box.dhcp_server = True
        res = nl.revert_network(self.env(box))
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        # once it was used it is an old folder like any other
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertNotIn(needed, self.backups())
        self.assertEqual(len(self.backups()), nl.BACKUPS_KEPT)

    def test_a_state_file_of_nothing_but_brackets_is_treated_as_unreadable(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        deep = "[" * 200000  # json.loads gives up on it with RecursionError, which is not a ValueError
        (self.state / nl.JOURNAL_FILE_NAME).write_text(deep)
        self.assertIsNone(nl.interrupted_change(self.env(box)))
        self.assertEqual(self.go(box, STATIC).status, "unchanged")
        (self.backups()[0] / "previous.json").write_text(deep)
        self.assertFalse(nl.revert_available(self.env(box)))
        self.assertEqual(nl.revert_network(self.env(box)).headline, "NETWORK NOT CHANGED: there is no network change to revert")
        self.assertEqual(self.go(box, DHCP).status, "applied")

    def test_older_changes_are_not_offered_once_the_last_one_was_reverted(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        second = nl.NetRequest("enp3s0", "static", "192.168.50.26/24", "192.168.50.1", ("1.1.1.1",))
        self.assertEqual(self.go(box, second).status, "applied")
        self.assertEqual(nl.revert_network(self.env(box)).status, "rolled_back")
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
        box.calls.clear()
        self.assertFalse(nl.revert_available(self.env(box)))  # the first change is not offered in its place
        res = nl.revert_network(self.env(box))
        self.assertEqual((res.status, res.headline), ("refused", "NETWORK NOT CHANGED: there is no network change to revert"))
        self.assertEqual(box.calls, [])

    def test_an_interrupted_change_that_cannot_be_checked_is_reported_as_not_matching(self) -> None:
        box = self.debian()
        box.power_loss = lambda argv: "neigh" in argv and "192.168.50.1" in argv  # everything is applied by then
        with self.assertRaises(PowerLoss):
            self.go(box, STATIC)
        box.power_loss = None
        journal_path = self.state / nl.JOURNAL_FILE_NAME
        good = json.loads(journal_path.read_text())
        applied = self.interfaces.read_text()
        bad = "A NETWORK CHANGE WAS INTERRUPTED and enp3s0 does not match the saved settings. Use [ Revert Last Network Change ]."

        def answer(**changes: object) -> tuple[str, str]:
            journal_path.write_text(json.dumps(dict(good, **changes)))
            res = nl.interrupted_change(self.env(box))
            assert res is not None
            return res.status, res.headline

        self.assertEqual(answer(), ("applied_warn", "A NETWORK CHANGE WAS INTERRUPTED. enp3s0 matches the new settings."))
        # a request in the journal that this module would not have written
        self.assertEqual(answer(request=None), ("broken", bad))
        self.assertEqual(answer(request=dict(good["request"], dns=["not-an-address"])), ("broken", bad))
        # a journal of another manager than the one that configures the interface now
        self.assertEqual(answer(backend="networkd"), ("broken", bad))
        # the kernel has what was being applied, but something else is saved
        self.interfaces.write_text(DEBIAN_DHCP)
        self.assertEqual(answer(), ("broken", bad))
        self.interfaces.write_text(applied)
        # the interface cannot be changed from here any more
        box.tools.discard("systemd-run")
        self.assertEqual(nl.probe_network(self.env(box), "enp3s0").reason, nl.REASON_NO_SYSTEMD_RUN)
        self.assertEqual(answer(), ("broken", bad))
        box.tools.add("systemd-run")
        self.assertEqual(answer()[0], "applied_warn")
        self.assertEqual(box.changed(), ["ifdown --force enp3s0", "ifup enp3s0"])  # the apply's own: the check changes nothing

    def test_a_backup_that_fails_half_way_leaves_no_folder_behind(self) -> None:
        box = self.debian()
        real = nl._write_json

        def no_record(path: Path, payload: dict[str, object]) -> None:
            if path.name == "previous.json":  # the saved files are already in the folder by now
                raise OSError(errno.ENOSPC, "No space left on device")
            real(path, payload)

        with mock.patch.object(nl, "_write_json", no_record):
            res = self.go(box, STATIC)
        self.assertEqual(res.status, "refused")
        self.assertIn("the backup could not be written under", res.headline)
        self.assertIn("(No space left on device)", res.headline)
        self.assertEqual((box.changed(), self.backups()), ([], []))
        self.assertFalse((self.state / nl.JOURNAL_FILE_NAME).exists())

    def test_the_journal_and_the_backup_are_on_disk_with_their_names_before_the_first_command(self) -> None:
        kinds: list[str] = []
        real_fsync = os.fsync

        def fsync(fd: int) -> None:
            kinds.append("folder" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
            real_fsync(fd)

        with mock.patch.object(nl.os, "fsync", fsync):
            nl._write_json(self.state / "x.json", {"a": 1})
        self.assertEqual(kinds, ["file", "folder"])  # the content, then the rename that put it in place

        def no_folder_sync(fd: int) -> None:  # some file systems refuse to sync a folder: that is not a failed write
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(errno.EINVAL, "Invalid argument")
            real_fsync(fd)

        with mock.patch.object(nl.os, "fsync", no_folder_sync):
            nl._write_json(self.state / "x.json", {"a": 2})
        self.assertEqual(json.loads((self.state / "x.json").read_text()), {"a": 2})
        (self.state / "x.json").unlink()
        # in an apply: the journal, the backup folder and what is in it, all before the first changing command
        box = self.debian()
        seen: list[tuple[Path, int]] = []
        real_sync = nl._sync_dir

        def sync_dir(folder: Path) -> None:
            seen.append((Path(folder), len(box.changed())))
            real_sync(folder)

        with mock.patch.object(nl, "_sync_dir", sync_dir):
            self.assertEqual(self.go(box, STATIC).status, "applied")
        folder = self.backups()[0]
        early = [where for where, ran in seen if ran == 0]
        for where in (folder / "files", folder, folder.parent, self.state):
            self.assertIn(where, early)
        self.assertLess(early.index(folder.parent), early.index(self.state))  # the journal is written last


# ---------------------------------------------------------------------------
# Second repair: a change towards DHCP that was interrupted, errors nobody expected after the change, refusals
# that leave nothing behind
# ---------------------------------------------------------------------------

INTERRUPTED_BAD = "A NETWORK CHANGE WAS INTERRUPTED and enp3s0 does not match the saved settings. Use [ Revert Last Network Change ]."
INTERRUPTED_OK = "A NETWORK CHANGE WAS INTERRUPTED. enp3s0 matches the new settings."
# the changing commands of one apply, per manager; an undo sends the same ones once more
CHANGING = {
    "ifupdown": ["ifdown --force enp3s0", "ifup enp3s0"],
    "systemd-networkd": ["networkctl reload", "networkctl reconfigure enp3s0"],
    "NetworkManager": ["nmcli connection modify", "nmcli connection up"],
}


def power_cut_after(is_last: object) -> object:
    """A FakeBox.power_loss: the command `is_last` recognises still runs, the power goes at the next one."""
    seen = [False]

    def loss(argv: list[str]) -> bool:
        if seen[0]:
            return True
        seen[0] = bool(is_last(argv))  # type: ignore[operator]
        return False

    return loss


class SecondRepairCase(BoxCase):
    def managers(self) -> tuple[tuple[str, object], ...]:
        return (("ifupdown", self.debian), ("systemd-networkd", self.ubuntu), ("NetworkManager", self.omarchy))

    def journal(self) -> dict[str, object]:
        return json.loads((self.state / nl.JOURNAL_FILE_NAME).read_text())  # type: ignore[no-any-return]


class InterruptedTowardsDhcpTests(SecondRepairCase):
    """Power is lost after DHCP was saved and before it was activated: the old static address is still on the
    interface. That is not a lease, the interface does not match, and the same request again has work to do."""

    def not_matching(self, box: FakeBox) -> None:
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
        res = nl.interrupted_change(self.env(box))
        assert res is not None
        self.assertEqual((res.status, res.headline), ("broken", INTERRUPTED_BAD))
        self.assertEqual((res.previous, res.current, res.addresses), (STATIC, DHCP, ("192.168.50.25/24",)))

    def activates(self, box: FakeBox, commands: list[str]) -> None:
        self.assertEqual(self.go(box, DHCP, dry_run=True).status, "planned")  # not `unchanged`: there is work to do
        box.calls.clear()
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertEqual(box.changed(), commands)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
        self.assertEqual(self.journal()["state"], "done")
        self.assertIsNone(nl.interrupted_change(self.env(box)))

    def test_networkmanager_change_to_dhcp_cut_between_modify_and_up_does_not_match_and_is_activated_again(self) -> None:
        box = self.omarchy()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        box.power_loss = lambda argv: argv[0] == "nmcli" and "up" in argv
        with self.assertRaises(PowerLoss):
            self.go(box, DHCP)
        box.power_loss = None
        self.assertEqual(box.nm, NM_DHCP)  # `connection modify` went through: the profile says DHCP
        self.assertEqual((self.journal()["state"], self.journal()["op"]), ("in-progress", "apply"))
        self.not_matching(box)
        self.activates(box, CHANGING["NetworkManager"])

    def test_networkd_change_to_dhcp_cut_before_the_reload_does_not_match_and_is_activated_again(self) -> None:
        box = self.ubuntu()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        box.power_loss = lambda argv: argv[:2] == ["networkctl", "reload"]
        with self.assertRaises(PowerLoss):
            self.go(box, DHCP)
        box.power_loss = None
        self.assertEqual(ipv4_view(self.ours.read_text()), (True, [], []))  # the file was written: it says DHCP
        self.assertEqual((self.journal()["state"], self.journal()["op"]), ("in-progress", "apply"))
        self.not_matching(box)
        self.activates(box, CHANGING["systemd-networkd"])

    def test_a_revert_to_dhcp_cut_between_modify_and_up_does_not_match_and_is_activated_again(self) -> None:
        for again in ("the same settings", "the revert"):
            self.setUp()
            box = self.omarchy()
            self.assertEqual(self.go(box, STATIC).status, "applied")
            box.power_loss = lambda argv: argv[0] == "nmcli" and "up" in argv
            with self.assertRaises(PowerLoss):
                nl.revert_network(self.env(box))
            box.power_loss = None
            self.assertEqual(box.nm, NM_DHCP)
            journal = self.journal()
            self.assertEqual((journal["state"], journal["op"]), ("in-progress", "revert"))
            self.assertEqual((journal["request"]["mode"], journal["previous"]["address"]), ("dhcp", "192.168.50.25/24"))  # type: ignore[index]
            self.not_matching(box)
            if again == "the same settings":
                self.activates(box, CHANGING["NetworkManager"])
            else:
                box.calls.clear()
                res = nl.revert_network(self.env(box))
                self.assertEqual(res.status, "rolled_back", res.headline)
                self.assertEqual(box.changed(), CHANGING["NetworkManager"])
                self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
                self.assertIsNone(nl.interrupted_change(self.env(box)))
            self._td.cleanup()

    def test_a_lease_that_took_the_place_of_the_static_address_still_matches(self) -> None:
        # the other side of the same check: once the lease is there the interrupted change is called matching
        box = self.omarchy()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        box.power_loss = power_cut_after(lambda argv: argv[0] == "nmcli" and "up" in argv)
        with self.assertRaises(PowerLoss):
            self.go(box, DHCP)
        box.power_loss = None
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
        res = nl.interrupted_change(self.env(box))
        assert res is not None
        self.assertEqual((res.status, res.headline, res.previous, res.current), ("applied_warn", INTERRUPTED_OK, STATIC, DHCP))
        box.calls.clear()
        self.assertEqual(self.go(box, DHCP).status, "unchanged")
        self.assertEqual((box.changed(), self.journal()["state"]), ([], "done"))

    def test_only_a_change_that_was_interrupted_is_asked_what_it_was_moving_away_from(self) -> None:
        box = self.omarchy()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertEqual(self.go(box, DHCP).status, "applied")
        journal = self.journal()
        self.assertEqual((journal["state"], journal["previous"]["address"]), ("done", "192.168.50.25/24"))  # type: ignore[index]
        # later the DHCP server hands out the address that used to be the static one, and nothing marks it as a lease
        box.addrs["enp3s0"] = [("192.168.50.25/24", False)]
        box.calls.clear()
        self.assertEqual(self.go(box, DHCP).status, "unchanged")  # the known limit, as before: no change is forced
        self.assertEqual(box.changed(), [])
        # and a journal of another interface says nothing about this one
        journal.update({"state": "in-progress", "iface": "enp4s0"})
        (self.state / nl.JOURNAL_FILE_NAME).write_text(json.dumps(journal))
        self.assertEqual(self.go(box, DHCP).status, "unchanged")
        self.assertEqual((box.changed(), self.journal()["state"]), ([], "in-progress"))


class ChecksAfterTheChangeTests(SecondRepairCase):
    """Whatever stops the checks after the change, the change is undone or kept, a report comes back and the
    journal is closed; and no output of a query tool makes the module raise."""

    def closed(self, box: FakeBox, state: str) -> None:
        journal = self.journal()
        self.assertEqual((journal["state"], journal["report"]["status"]), ("done", state))  # type: ignore[index]
        self.assertIsNone(nl.interrupted_change(self.env(box)))
        self.assertFalse((self.root / nl.LOCK_FILE.lstrip("/")).exists())

    def test_a_neighbour_row_whose_state_is_not_a_list_is_read_without_an_error(self) -> None:
        for manager, build in self.managers():
            self.setUp()
            box = build()  # type: ignore[operator]
            real = box._ip

            def ip(argv: list[str], real: object = real) -> nl.CmdResult:
                if argv[3] == "neigh" and argv[6] == "192.168.50.1":  # the gateway's row only: the check after the change
                    return nl.CmdResult(0, json.dumps([{"dst": "192.168.50.1", "state": 2, "lladdr": GW_MAC}]))
                return real(argv)  # type: ignore[operator, no-any-return]

            box._ip = ip  # type: ignore[method-assign]
            res = self.go(box, STATIC)
            self.assertEqual((res.status, res.warnings), ("applied", []), f"{manager}: {res.headline}")
            self.assertEqual(box.changed(), CHANGING[manager])
            self.closed(box, "applied")
            self.assertEqual(self.go(box, STATIC).status, "unchanged")  # the same check runs there too
            self._td.cleanup()

    def test_every_shape_of_a_neighbour_state_is_understood(self) -> None:
        box = self.debian()
        rows: list[object] = []
        box._ip = lambda argv: nl.CmdResult(0, json.dumps(rows))  # type: ignore[method-assign]
        for state, answers in (
            (["REACHABLE"], True), (["STALE"], True), (["FAILED"], False), (["INCOMPLETE"], False),
            ("REACHABLE", True), ("FAILED", False), ("INCOMPLETE", False),  # a name instead of a list of names
            (2, True), (0, True), (None, True), (True, True), ([32, None], True),  # no name at all: the address decides
        ):
            rows[:] = ["not a row", 7, None, {"dst": "192.168.50.1", "state": state, "lladdr": GW_MAC}]
            self.assertEqual(nl._neighbour(self.env(box), "enp3s0", "192.168.50.1", 1), (GW_MAC, answers), repr(state))
        for out in ('{"state": ["REACHABLE"], "lladdr": "x"}', "7", '"text"', "null", "[" * 200000, "not json"):
            box._ip = lambda argv, out=out: nl.CmdResult(0, out)  # type: ignore[method-assign, misc]
            self.assertEqual(nl._neighbour(self.env(box), "enp3s0", "192.168.50.1", 1), ("", False), out[:20])

    def test_an_error_nobody_expected_in_a_check_after_the_change_is_undone_and_reported_and_the_journal_is_closed(self) -> None:
        for helper in ("_has_nameserver", "_gateway_answers"):
            for manager, build in self.managers():
                self.setUp()
                box = build()  # type: ignore[operator]
                with mock.patch.object(nl, helper, side_effect=RuntimeError("boom\nsecond line")):
                    res = self.go(box, STATIC)
                self.assertEqual(res.status, "rolled_back", f"{helper} {manager}: {res.headline}")
                self.assertEqual(
                    res.headline,
                    f"NETWORK NOT APPLIED through {manager}: an internal error stopped the checks (RuntimeError: boom second "
                    "line). Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
                )
                self.assertEqual(box.changed(), CHANGING[manager] * 2)  # the change, and one undo
                self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
                self.assertEqual((res.previous, res.current), (DHCP, DHCP))
                self.closed(box, "rolled_back")
                self.assertEqual(json.loads((self.backups()[0] / "previous.json").read_text())["state"], "rolled-back")
                self.assertFalse(nl.revert_available(self.env(box)))
                self._td.cleanup()

    def test_an_error_in_the_kernel_check_is_undone_and_reported_and_broken_when_the_check_after_the_undo_stops_too(self) -> None:
        for manager, build in self.managers():
            # the check after the change stops; the one after the undo works
            self.setUp()
            box = build()  # type: ignore[operator]
            real, calls = nl._wait_kernel, [0]

            def first_stops(*args: object, real: object = real, calls: list[int] = calls, **kw: object) -> object:
                calls[0] += 1
                if calls[0] == 1:
                    raise RuntimeError("boom")
                return real(*args, **kw)  # type: ignore[operator]

            with mock.patch.object(nl, "_wait_kernel", first_stops):
                res = self.go(box, STATIC)
            self.assertEqual(res.status, "rolled_back", f"{manager}: {res.headline}")
            self.assertIn("an internal error stopped the checks (RuntimeError: boom). Previous settings are back", res.headline)
            self.assertEqual(box.changed(), CHANGING[manager] * 2)
            self.closed(box, "rolled_back")
            self._td.cleanup()
            # both stop: the undo ran once, nothing is called confirmed, and the report still comes back
            self.setUp()
            box = build()  # type: ignore[operator]
            with mock.patch.object(nl, "_wait_kernel", side_effect=RuntimeError("boom")):
                res = self.go(box, STATIC)
            folder = self.backups()[0]
            self.assertEqual(res.status, "broken", f"{manager}: {res.headline}")
            self.assertEqual(
                res.headline,
                "NETWORK NOT APPLIED AND THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED: an internal error stopped the checks "
                "(RuntimeError: boom); the check after the undo stopped (RuntimeError: boom). enp3s0 now has addresses that "
                f"could not be read. Backup: {folder}. Use [ Revert Last Network Change ] or log in on tty2.",
            )
            self.assertEqual(res.steps[-1], "the check after the undo stopped: RuntimeError: boom")
            self.assertEqual(box.changed(), CHANGING[manager] * 2)
            self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])  # the undo itself went through
            self.assertEqual((res.backup_dir, res.previous), (str(folder), DHCP))
            self.closed(box, "broken")
            self.assertEqual(json.loads((folder / "previous.json").read_text())["state"], "broken")
            self.assertTrue(nl.revert_available(self.env(box)))
            res = nl.revert_network(self.env(box))  # the revert the report offers confirms what the undo did
            self.assertEqual(res.status, "rolled_back", res.headline)
            self._td.cleanup()

    def test_an_error_in_the_check_after_an_undo_keeps_the_first_cause_and_does_not_undo_twice(self) -> None:
        # the change failed in its own way (hard check, or the apply sequence itself); then the confirmation stops
        for manager, build, spoil, cause in (
            ("ifupdown", self.debian, lambda box: setattr(box, "ifup_lies", 1),
             "enp3s0 has no IPv4 address and its default route goes through nothing"),
            ("NetworkManager", self.omarchy, lambda box: setattr(box, "nm_up_fails", True), "Error: Connection activation failed"),
        ):
            self.setUp()
            box = build()
            spoil(box)
            with mock.patch.object(nl, "_confirm_previous", side_effect=RuntimeError("boom")):
                res = self.go(box, STATIC)
            self.assertEqual(res.status, "broken", f"{manager}: {res.headline}")
            self.assertIn(f": {cause}; the check after the undo stopped (RuntimeError: boom). enp3s0 now has addresses", res.headline)
            self.assertEqual(box.changed(), CHANGING[manager] * 2)
            self.closed(box, "broken")
            self._td.cleanup()

    def test_an_error_while_the_result_is_recorded_does_not_undo_a_change_that_passed_its_checks(self) -> None:
        for manager, build in self.managers():
            self.setUp()
            box = build()  # type: ignore[operator]
            with mock.patch.object(nl, "_close_backup", side_effect=RuntimeError("boom")):
                res = self.go(box, STATIC)
            self.assertEqual(res.status, "applied", f"{manager}: {res.headline}")
            self.assertEqual(res.steps[-1], f"the result could not be recorded in {self.state} (RuntimeError: boom)")
            self.assertEqual(box.changed(), CHANGING[manager])  # no undo
            self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
            # the journal could not be closed: the next start checks the interface and finds the change in place
            report = nl.interrupted_change(self.env(box))
            assert report is not None
            self.assertEqual((report.status, report.headline), ("applied_warn", INTERRUPTED_OK))
            self._td.cleanup()

    def test_output_of_nothing_but_brackets_from_a_query_tool_raises_nothing(self) -> None:
        deep = "[" * 200000  # json.loads gives up on it with RecursionError, which is not a ValueError
        no_view = "NETWORK NOT CHANGED: the addresses of enp3s0 cannot be read with the ip tool, so a change could not be checked"
        unknown = "enp3s0 already has 192.168.50.77/24 from a network manager this console cannot drive"
        for which, kind, planned, applied in (
            ("addr", "debian", "planned", ("refused", no_view)),
            ("route", "debian", "planned", ("refused", no_view)),
            ("addr", "omarchy", "planned", ("refused", no_view)),
            ("route", "ubuntu", "planned", ("refused", no_view)),
            ("status", "ubuntu", "refused", ("refused", "NETWORK NOT CHANGED: " + unknown)),
            ("every address", "debian", "planned", ("applied", "")),
            ("neigh", "debian", "planned", ("applied_warn", "")),
        ):
            self.setUp()
            box = getattr(self, kind)()
            real_ip, real_networkctl = box._ip, box._networkctl

            def ip(argv: list[str], which: str = which, real: object = real_ip) -> nl.CmdResult:
                bad = argv[3] == which or (which == "every address" and argv[3] == "addr" and len(argv) == 5)
                return nl.CmdResult(0, deep) if bad else real(argv)  # type: ignore[operator, no-any-return]

            def networkctl(argv: list[str], which: str = which, real: object = real_networkctl) -> nl.CmdResult:
                return nl.CmdResult(0, deep) if which in argv else real(argv)  # type: ignore[operator, no-any-return]

            box._ip, box._networkctl = ip, networkctl  # type: ignore[method-assign]
            env, label = self.env(box), f"{which} on {kind}"
            probe = nl.probe_network(env, "enp3s0")
            if which in ("addr", "route"):
                self.assertEqual((probe.addresses, probe.gateway, probe.reason), ((), "", ""), label)
            if which == "status":
                self.assertEqual((probe.manager, probe.reason), ("", unknown))
            line = nl.network_status_line(env)
            self.assertTrue(line.startswith("Network: "), label)
            if which == "route":
                self.assertIn("WARNING - no interface carries a default route", line)
            self.assertTrue(nl.network_status_line(env, "enp3s0").startswith("Network: "), label)
            self.assertEqual(nl.default_route_iface(env), "" if which == "route" else "enp3s0", label)
            before = tree_hash(self.top)
            self.assertEqual(self.go(box, STATIC, dry_run=True).status, planned, label)
            self.assertEqual(tree_hash(self.top), before, label)
            res = self.go(box, STATIC)
            self.assertEqual(res.status, applied[0], f"{label}: {res.headline}")
            if applied[0] == "refused":
                self.assertEqual((res.headline, box.changed()), (applied[1], []), label)
                self.assertEqual(tree_hash(self.top), before, label)
                self.assertEqual(nl.revert_network(env).status, "refused", label)
            else:
                self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)], label)
                self.assertEqual(nl.revert_network(env).status, "rolled_back", label)
            self.assertIsNone(nl.interrupted_change(env), label)
            self._td.cleanup()


class RefusalLeavesNothingTests(SecondRepairCase):
    def refused_for_the_backup(self, box: FakeBox) -> None:
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "refused")
        self.assertIn("the backup could not be written under", res.headline)
        self.assertEqual(box.changed(), [])

    def test_a_refusal_for_a_backup_that_cannot_be_written_leaves_no_new_folder(self) -> None:
        box = self.debian()
        (self.state / nl.JOURNAL_FILE_NAME).mkdir()  # the journal cannot be written: a folder sits at its path
        before = tree_hash(self.top)
        self.refused_for_the_backup(box)
        self.assertFalse((self.state / nl.BACKUP_DIR_NAME).exists())
        self.assertEqual(tree_hash(self.top), before)
        # a backup folder that was there before stays, empty or not: only what this attempt made is taken away
        (self.state / nl.BACKUP_DIR_NAME).mkdir(mode=0o700)
        for name in ("", "keep-me"):
            if name:
                (self.state / nl.BACKUP_DIR_NAME / name).mkdir()
            before = tree_hash(self.top)
            self.refused_for_the_backup(box)
            self.assertTrue((self.state / nl.BACKUP_DIR_NAME).is_dir())
            self.assertEqual(tree_hash(self.top), before)

    def test_a_state_folder_made_for_a_backup_that_then_failed_is_removed_again(self) -> None:
        box = self.debian()
        shutil.rmtree(self.state)
        before = tree_hash(self.top)
        with mock.patch.object(nl, "_open_journal", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            self.refused_for_the_backup(box)
        self.assertFalse(self.state.exists())
        self.assertTrue(self.state.parent.is_dir())  # it was there before and is not this change's to remove
        self.assertEqual(tree_hash(self.top), before)

    @unittest.skipIf(os.geteuid() == 0, "a mode does not stop root")
    def test_an_interfaces_file_in_a_folder_that_is_not_writable_is_refused_before_ifdown(self) -> None:
        box = self.debian()
        folder = self.root / "etc/network"
        os.chmod(folder, 0o555)
        self.addCleanup(os.chmod, folder, 0o755)
        before = tree_hash(self.top)
        why = "NETWORK NOT CHANGED: a file could not be written (Permission denied)"
        for kw in ({}, {"dry_run": True}):
            res = self.go(box, STATIC, **kw)
            self.assertEqual((res.status, res.headline), ("refused", why), kw)
            self.assertEqual(res.steps, ["/etc/network/interfaces cannot be replaced: Permission denied"])
            self.assertEqual((res.manager, res.previous, res.current, res.addresses), ("ifupdown", DHCP, DHCP, ("192.168.50.77/24",)))
        self.assertFalse(any("ifdown" in call or "ifup" in call for call in box.calls), box.calls)
        self.assertEqual(box.changed(), [])
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])
        self.assertEqual((self.backups(), (self.state / nl.JOURNAL_FILE_NAME).exists()), ([], False))
        self.assertEqual(tree_hash(self.top), before)
        # the switch is asked first, as for every other refusal of a real run; the plan names the file all the same
        res = self.go(box, STATIC, frozenset())
        self.assertEqual(res.headline, nl.switched_off_message(self.env(box, frozenset()), "ifupdown"))
        self.assertEqual(self.go(box, STATIC, frozenset(), dry_run=True).headline, why)
        # settings that are in place need no write, so they are still `unchanged`
        self.assertEqual(self.go(box, DHCP).status, "unchanged")
        # a caller who may not change anything here is not told about a file only root could replace
        with mock.patch.object(nl, "_may_not_change", return_value=nl.REASON_NOT_ROOT):
            self.assertEqual(self.go(box, STATIC, dry_run=True).status, "planned")
        self.assertEqual(tree_hash(self.top), before)
        # with the folder writable again the change goes through as it always did
        os.chmod(folder, 0o755)
        res = self.go(box, STATIC)
        self.assertEqual((res.status, box.changed()), ("applied", ["ifdown --force enp3s0", "ifup enp3s0"]), res.headline)

    def immutable(self, asked: list[int]) -> object:
        """While this patch is on, the interfaces file cannot be opened for writing (chattr +i: that stops root too,
        as it stops the rename of a new copy over the file). Every attempt is noted with its flags."""
        real = os.open

        def refuse(path: object, flags: int, *args: object, **kw: object) -> int:
            if isinstance(path, (str, Path)) and Path(path) == self.interfaces and flags & os.O_ACCMODE != os.O_RDONLY:
                asked.append(flags)
                raise PermissionError(errno.EPERM, "Operation not permitted", str(path))
            return real(path, flags, *args, **kw)  # type: ignore[arg-type]

        return mock.patch.object(nl.os, "open", refuse)

    def test_an_interfaces_file_that_refuses_to_be_opened_for_writing_is_refused_before_ifdown(self) -> None:
        box = self.debian()
        asked: list[int] = []
        before = tree_hash(self.top)
        why = "NETWORK NOT CHANGED: a file could not be written (Operation not permitted)"
        with self.immutable(asked):  # type: ignore[attr-defined]
            for kw in ({}, {"dry_run": True}):
                res = self.go(box, STATIC, **kw)
                self.assertEqual((res.status, res.headline), ("refused", why), kw)
                self.assertEqual(res.steps, ["/etc/network/interfaces cannot be replaced: Operation not permitted"])
        self.assertEqual((box.changed(), self.backups()), ([], []))
        self.assertEqual(tree_hash(self.top), before)
        # the question was put without creating, truncating or appending, and not through a link
        self.assertEqual(len(asked), 2)
        for flags in asked:
            self.assertEqual(flags & os.O_ACCMODE, os.O_WRONLY)
            self.assertEqual(flags & (os.O_CREAT | os.O_TRUNC | os.O_APPEND), 0)
            self.assertTrue(flags & os.O_NOFOLLOW)

    def test_the_question_whether_a_file_can_be_replaced_changes_nothing(self) -> None:
        box = self.debian()
        os.utime(self.interfaces, ns=(10**18, 10**18))
        before = (tree_hash(self.top), self.interfaces.stat().st_mtime_ns)
        self.assertEqual(nl._cannot_replace(self.interfaces), "")
        self.assertEqual(nl._cannot_replace(self.root / "etc/network/interfaces.d/not-there-yet"), "")  # a new file could be made
        self.assertEqual(nl._Ifupdown(self.env(box), "enp3s0").unwritable(STATIC), None)
        self.assertEqual(self.go(box, STATIC, dry_run=True).status, "planned")
        self.assertEqual((tree_hash(self.top), self.interfaces.stat().st_mtime_ns), before)
        # a link is not followed: what it points to is not the file the stanza was read from
        target = self.top / "elsewhere"
        target.write_text("x")
        link = self.root / "etc/network/interfaces.d/link"
        link.symlink_to(target)
        self.assertEqual(nl._cannot_replace(link), os.strerror(errno.ELOOP))
        self.assertEqual(nl._cannot_replace(self.root / "no-such-folder/file"), os.strerror(errno.ENOENT))
        self.assertEqual(target.read_text(), "x")
        # a folder that takes no new file: the reason is the mount's when the mount is read-only
        asked: list[tuple[object, int]] = []
        for flag, reason in ((0, "Permission denied"), (os.ST_RDONLY, "Read-only file system")):
            mount = mock.Mock(f_flag=flag | os.ST_NOSUID)
            with mock.patch.object(nl.os, "access", lambda path, mode: asked.append((path, mode)) or False), \
                    mock.patch.object(nl.os, "statvfs", return_value=mount):
                self.assertEqual(nl._cannot_replace(self.interfaces), reason)
        self.assertEqual(asked, [(self.interfaces.parent, os.W_OK | os.X_OK)] * 2)  # the folder, for write and search
        # the other two back ends write no file while the interface is down: they have nothing to ask
        self.setUp()
        self.assertIsNone(nl._Networkd(self.env(self.ubuntu()), "enp3s0").unwritable(STATIC))
        self.setUp()
        self.assertIsNone(nl._NetworkManager(self.env(self.omarchy()), "enp3s0").unwritable(STATIC))

    def test_settings_that_are_saved_but_not_live_are_activated_even_when_the_file_could_not_be_replaced(self) -> None:
        text = DEBIAN_STATIC.replace("192.168.50.9/24", "192.168.50.25/24")
        text = text.replace("dns-nameservers 192.168.50.1", "dns-nameservers 1.1.1.1 9.9.9.9")
        box = self.debian(text)
        self.resolv.write_text("search lan\nnameserver 1.1.1.1\nnameserver 9.9.9.9\n")
        box.addrs["enp3s0"], box.gw["enp3s0"] = [], ""
        asked: list[int] = []
        with self.immutable(asked):  # type: ignore[attr-defined]
            self.assertEqual(self.go(box, STATIC, dry_run=True).status, "planned")
            res = self.go(box, STATIC)  # nothing has to be written, so the file is not asked about
        self.assertEqual((res.status, box.changed()), ("applied", ["ifdown --force enp3s0", "ifup enp3s0"]), res.headline)
        self.assertEqual((asked, self.interfaces.read_text()), ([], text))


# ---------------------------------------------------------------------------
# What the second check found right and no test pinned (its `untested` list, entry by entry)
# ---------------------------------------------------------------------------

class KernelCheckTests(SecondRepairCase):
    """Entries 1, 2, 3, 11 and 12: what the kernel has to show after a change and after an undo."""

    def test_the_requested_address_must_be_there_even_when_the_default_route_already_is(self) -> None:
        lease = nl._Kernel(True, (("192.168.50.77/24", True),), ("192.168.50.1",), ())
        there = "enp3s0 has 192.168.50.77/24 and its default route goes through 192.168.50.1"
        self.assertEqual(nl._kernel_agrees(lease, STATIC, None), (False, there))
        self.assertEqual(nl._kernel_agrees(nl._NO_KERNEL, STATIC, None), (False, "the addresses of enp3s0 could not be read"))
        self.assertEqual(nl._kernel_agrees(nl._NO_KERNEL, DHCP, None), (False, "the addresses of enp3s0 could not be read"))
        # NetworkManager: `connection up` exits 0 and changes nothing; the lease and its route, through the gateway that
        # was asked for, stay where they are
        box = self.omarchy()
        real = box._nmcli
        box._nmcli = lambda argv: nl.CmdResult(0) if "up" in argv else real(argv)  # type: ignore[method-assign]
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            f"NETWORK NOT APPLIED through NetworkManager: {there}. Previous settings are back and confirmed (enp3s0 = "
            "192.168.50.77/24).",
        )
        self.assertEqual((box.nm, box.changed()), (NM_DHCP, CHANGING["NetworkManager"] * 2))

    def test_a_lease_beside_the_previous_static_address_is_not_a_dhcp_change_that_worked(self) -> None:
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        box._ifdown = lambda argv: nl.CmdResult(0)  # type: ignore[method-assign]  # ifdown leaves the address where it is
        real = box._ifup

        def ifup_beside_the_old_address(argv: list[str]) -> nl.CmdResult:
            old = list(box.addrs["enp3s0"])
            result = real(argv)
            if box._stanza("enp3s0")[0] == "dhcp":  # type: ignore[index]
                box.addrs["enp3s0"] = old + box.addrs["enp3s0"]
            return result

        box._ifup = ifup_beside_the_old_address  # type: ignore[method-assign]
        res = self.go(box, DHCP)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through ifupdown: no DHCP lease within 60 s; the old address 192.168.50.9 is still there. "
            "Previous settings are back and confirmed (enp3s0 = 192.168.50.9/24).",
        )
        self.assertEqual(self.interfaces.read_text(), DEBIAN_STATIC)

    def test_after_an_undo_the_address_that_was_being_applied_must_be_gone(self) -> None:
        box = self.omarchy()
        del box.neigh["192.168.50.1"]  # a silent gateway and the command line's policy: the undo follows a change that worked
        real = box._nmcli

        def up_keeps_the_tried_address(argv: list[str]) -> nl.CmdResult:
            result = real(argv)
            if "up" in argv and box.nm["method"] == "auto":  # type: ignore[index]
                box.addrs["enp3s0"] = [(box.dhcp_lease, True), ("192.168.50.25/24", False)]
            return result

        box._nmcli = up_keeps_the_tried_address  # type: ignore[method-assign]
        res = self.go(box, STATIC, gateway_policy="rollback")
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED AND THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED: gateway 192.168.50.1 does not answer. enp3s0 "
            f"now has 192.168.50.77/24, 192.168.50.25/24. Backup: {self.backups()[0]}. Use [ Revert Last Network Change ] or log "
            "in on tty2.",
        )
        self.assertEqual((res.current, res.addresses), (DHCP, ("192.168.50.77/24", "192.168.50.25/24")))

    def test_a_failing_route_query_is_cannot_read_the_kernel_and_not_no_default_route(self) -> None:
        why = "NETWORK NOT CHANGED: the addresses of enp3s0 cannot be read with the ip tool, so a change could not be checked"
        for manager, build in self.managers():
            self.setUp()
            box = build()  # type: ignore[operator]
            real, failed = box._ip, nl.CmdResult(2, "", "Cannot open netlink socket: Protocol not supported")
            box._ip = lambda argv, real=real: failed if "route" in argv else real(argv)  # type: ignore[method-assign, misc]
            probe = nl.probe_network(self.env(box), "enp3s0")
            self.assertEqual((probe.manager, probe.reason, probe.addresses, probe.gateway), (manager, "", (), ""))
            before = tree_hash(self.top)
            res = self.go(box, STATIC)
            self.assertEqual((res.status, res.headline), ("refused", why), manager)
            self.assertEqual((box.changed(), tree_hash(self.top)), ([], before), manager)
            self._td.cleanup()

    def test_a_static_address_that_shows_up_a_few_seconds_late_is_waited_for_and_ten_looks_are_the_limit(self) -> None:
        for shows_up_at, status in ((4, "applied"), (10, "applied"), (11, "rolled_back")):
            box = self.omarchy()
            real_nmcli, real_ip, late, looks = box._nmcli, box._ip, [], [0]

            def up_returns_early(argv: list[str]) -> nl.CmdResult:
                result = real_nmcli(argv)
                if "up" in argv and box.nm["method"] == "manual":  # type: ignore[index]
                    late.append((box.addrs["enp3s0"], box.gw["enp3s0"]))  # the address is not on the interface yet
                    box.addrs["enp3s0"], box.gw["enp3s0"] = [], ""
                return result

            def ip(argv: list[str]) -> nl.CmdResult:
                if late and argv[3] == "addr" and len(argv) == 7 and box.nm["method"] == "manual":  # type: ignore[index]
                    looks[0] += 1
                    if looks[0] == shows_up_at:
                        box.addrs["enp3s0"], box.gw["enp3s0"] = late.pop()
                return real_ip(argv)

            box._nmcli, box._ip = up_returns_early, ip  # type: ignore[method-assign]
            res = self.go(box, STATIC)
            self.assertEqual(res.status, status, f"look {shows_up_at}: {res.headline}")
            self.assertEqual(looks[0], min(shows_up_at, 10))
            self.setUp()


class InterruptedAndJournalTests(SecondRepairCase):
    """Entries 4 and 5: what the check of an interrupted change asks for, and whose journal a result closes."""

    def test_an_interrupted_change_whose_profile_is_not_saved_for_the_next_boot_does_not_match(self) -> None:
        box = self.omarchy()
        box.nm_saves = False  # the profile stays under /run
        box.power_loss = power_cut_after(lambda argv: argv[0] == "nmcli" and "up" in argv)
        with self.assertRaises(PowerLoss):
            self.go(box, STATIC)
        box.power_loss = None
        # saved and live, both as requested: only the boot evidence is missing
        self.assertEqual((box.nm, box.addrs["enp3s0"]), (NM_STATIC, [("192.168.50.25/24", False)]))
        res = nl.interrupted_change(self.env(box))
        assert res is not None
        self.assertEqual((res.status, res.headline, res.current), ("broken", INTERRUPTED_BAD, STATIC))
        # the same change with the profile on disk is called matching
        self.setUp()
        box = self.omarchy()
        box.power_loss = power_cut_after(lambda argv: argv[0] == "nmcli" and "up" in argv)
        with self.assertRaises(PowerLoss):
            self.go(box, STATIC)
        box.power_loss = None
        res = nl.interrupted_change(self.env(box))
        assert res is not None
        self.assertEqual((res.status, res.headline), ("applied_warn", INTERRUPTED_OK))

    def test_an_interrupted_revert_that_had_finished_matches_without_the_boot_evidence_of_an_apply(self) -> None:
        box = self.ubuntu()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        box.power_loss = power_cut_after(lambda argv: argv[:2] == ["networkctl", "reconfigure"])
        with self.assertRaises(PowerLoss):
            nl.revert_network(self.env(box))
        box.power_loss = None
        journal = self.journal()
        self.assertEqual((journal["state"], journal["op"]), ("in-progress", "revert"))
        # netplan's file is in force again: the console's own file is gone, which is what the revert was for
        self.assertEqual((self.ours.exists(), box.netfile["enp3s0"]), (False, "/run/systemd/network/10-netplan-enp3s0.network"))
        self.assertTrue(nl._Networkd(self.env(box), "enp3s0").evidence())  # an apply would be asked for this; a revert is not
        res = nl.interrupted_change(self.env(box))
        assert res is not None
        self.assertEqual((res.status, res.headline), ("applied_warn", INTERRUPTED_OK))
        self.assertEqual((res.previous, res.current, res.addresses), (STATIC, DHCP, ("192.168.50.77/24",)))
        self.assertEqual(res.backup_dir, str(self.backups()[0]))
        # the settings the revert was putting back are in place: asking for them closes the journal
        box.calls.clear()
        self.assertEqual(self.go(box, DHCP).status, "unchanged")
        self.assertEqual((box.changed(), self.journal()["state"]), ([], "done"))
        self.assertIsNone(nl.interrupted_change(self.env(box)))

    def test_an_unchanged_result_for_another_interface_does_not_close_the_journal(self) -> None:
        (self.root / "sys/class/net/enp4s0").mkdir()
        (self.root / "sys/class/net/enp4s0/carrier").write_text("1\n")
        box = self.debian(DEBIAN_DHCP + "\nauto enp4s0\niface enp4s0 inet dhcp\n")
        box.addrs["enp4s0"], box.gw["enp4s0"] = [("10.1.1.5/24", True)], "10.1.1.1"
        box.power_loss = lambda argv: "ifup" in argv
        with self.assertRaises(PowerLoss):
            self.go(box, STATIC)
        box.power_loss = None
        before = tree_hash(self.top)
        res = self.go(box, nl.NetRequest("enp4s0", "dhcp"))
        self.assertEqual((res.status, res.headline), ("unchanged", "NETWORK UNCHANGED: enp4s0 already uses DHCP (ifupdown)."))
        self.assertEqual(tree_hash(self.top), before)
        self.assertEqual((self.journal()["state"], self.journal()["iface"]), ("in-progress", "enp3s0"))
        report = nl.interrupted_change(self.env(box))
        assert report is not None
        self.assertEqual((report.status, report.headline), ("broken", INTERRUPTED_BAD))


class NetworkdOwnFileTests(SecondRepairCase):
    """Entries 6, 9 and 10: the console's one file under systemd-networkd."""

    def test_a_console_file_that_names_this_interface_and_another_one_is_refused(self) -> None:
        (self.root / "sys/class/net/enp4s0").mkdir()
        (self.root / "sys/class/net/enp4s0/carrier").write_text("1\n")
        both = "[Match]\nName=enp3s0 enp4s0\n\n[Network]\nDHCP=yes\n"
        box = self.arch({"05-keystone-appliance.network": both})
        box.types["enp4s0"] = "ether"
        box.boot()
        self.assertEqual(box.netfile, {"enp3s0": nl.NETWORKD_FILE, "enp4s0": nl.NETWORKD_FILE})
        before = tree_hash(self.top)
        why = (
            "NETWORK NOT CHANGED: /etc/systemd/network/05-keystone-appliance.network holds the settings of enp4s0; "
            "this console keeps only one interface under systemd-networkd"
        )
        for kw in ({}, {"dry_run": True}):
            res = self.go(box, STATIC, **kw)
            self.assertEqual((res.status, res.headline), ("refused", why), kw)
        self.assertEqual((box.changed(), box.reconf), ([], {}))  # the other interface keeps its settings
        self.assertEqual(self.ours.read_text(), both)
        self.assertEqual(tree_hash(self.top), before)

    def test_an_address_section_that_holds_the_ipv4_address_is_dropped_from_the_derived_file(self) -> None:
        source = (
            "[Match]\nName=enp3s0\n\n[Network]\nDNS=192.168.50.1\nIPv6AcceptRA=no\n\n[Address]\nAddress=192.168.50.9/24\n\n"
            "[Address]\nAddress=2001:db8::5/64\n\n[Route]\nGateway=192.168.50.1\n"
        )
        was = nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1", ("192.168.50.1",))
        self.assertEqual(nl.read_network_file(source, "enp3s0"), (was, ""))
        for want, view in ((STATIC, (False, ["192.168.50.25/24"], ["192.168.50.1"])), (DHCP, (True, [], []))):
            out = nl.derive_network_file(source, "/etc/systemd/network/20-wired.network", "enp3s0", want)
            self.assertNotIn("192.168.50.9", out)
            self.assertEqual(ipv4_view(out), view)
            self.assertEqual(out.count("[Address]"), 1)  # the IPv6 one is not the console's to remove
            self.assertIn("[Address]\nAddress=2001:db8::5/64\n", out)
            self.assertEqual(nl.read_network_file(out, "enp3s0"), (want, ""))
        # on a box: the old address does not come back beside the new one, so the change is not rolled back
        box = self.arch({"20-wired.network": source})
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.9/24", False)])
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.previous), ("applied", was), res.headline)
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.25/24", False)])
        self.assertEqual(self.go(box, DHCP).status, "applied")
        self.assertEqual(box.addrs["enp3s0"], [("192.168.50.77/24", True)])

    def test_a_symbolic_link_at_the_path_of_the_consoles_file_is_refused_by_name_and_never_written_through(self) -> None:
        why = (
            "NETWORK NOT CHANGED: /etc/systemd/network has a symbolic link named 05-keystone-appliance.network, which this "
            "console does not manage"
        )
        # the link leads to a file for another interface, or to one that configures this very interface
        for name, files in (("enp9s9", {"20-ethernet.network": ARCH_ISO}), ("enp3s0", {})):
            self.setUp()
            text = f"[Match]\nName={name}\n\n[Network]\nDHCP=yes\n"
            (self.root / "srv").mkdir()
            (self.root / "srv/elsewhere.network").write_text(text)
            self.ours.symlink_to("../../../srv/elsewhere.network")
            box = self.arch(files)
            probe = nl.probe_network(self.env(box), "enp3s0")
            self.assertEqual((probe.manager, "NETWORK NOT CHANGED: " + probe.reason), ("systemd-networkd", why), name)
            before = tree_hash(self.top)
            for want, kw in ((STATIC, {}), (STATIC, {"dry_run": True}), (DHCP, {})):
                res = self.go(box, want, **kw)
                self.assertEqual((res.status, res.headline), ("refused", why), f"{name} {want.mode} {kw}")
            self.assertEqual((box.changed(), tree_hash(self.top)), ([], before), name)
            self.assertTrue(self.ours.is_symlink())
            self.assertEqual((self.root / "srv/elsewhere.network").read_text(), text)
            self._td.cleanup()


class LockTests(SecondRepairCase):
    """Entry 7: no lock, no change."""

    def not_taken(self, error: int) -> str:
        return f"NETWORK NOT CHANGED: the lock /run/keystone-appliance-network.lock could not be taken ({os.strerror(error)})"

    def test_a_lock_file_that_cannot_be_opened_refuses_the_change_and_the_revert(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")  # so that there is something to revert
        lock = self.root / nl.LOCK_FILE.lstrip("/")
        lock.mkdir()  # whatever sits at the path, it is not a file that can be locked
        box.calls.clear()
        before = tree_hash(self.top)
        res = self.go(box, DHCP)
        self.assertEqual((res.status, res.headline, res.iface), ("refused", self.not_taken(errno.EISDIR), "enp3s0"))
        res = nl.revert_network(self.env(box))
        self.assertEqual((res.status, res.headline), ("refused", self.not_taken(errno.EISDIR)))
        self.assertEqual(box.calls, [])  # refused before anything is looked at
        self.assertEqual(tree_hash(self.top), before)
        self.assertEqual(self.go(box, DHCP, dry_run=True).status, "planned")  # a plan takes no lock
        lock.rmdir()
        self.assertEqual(self.go(box, DHCP).status, "applied")

    @unittest.skipIf(os.geteuid() == 0, "a mode does not stop root")
    def test_a_lock_file_that_cannot_be_created_refuses_the_change(self) -> None:
        box = self.debian()
        run = self.root / "run"
        os.chmod(run, 0o555)
        self.addCleanup(os.chmod, run, 0o755)
        before = tree_hash(self.top)
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.headline), ("refused", self.not_taken(errno.EACCES)))
        self.assertEqual((box.calls, tree_hash(self.top)), ([], before))

    def test_a_link_at_the_path_of_the_lock_file_is_not_followed(self) -> None:
        box = self.debian()
        lock, target = self.root / nl.LOCK_FILE.lstrip("/"), self.top / "somebody-elses-file"
        for exists in (False, True):
            if exists:
                target.write_text("x")
            lock.symlink_to(target)
            res = self.go(box, STATIC)
            self.assertEqual((res.status, res.headline), ("refused", self.not_taken(errno.ELOOP)), exists)
            self.assertEqual(box.calls, [])
            self.assertTrue(lock.is_symlink())  # not ours: it is neither followed nor removed
            self.assertEqual(target.exists(), exists)  # and nothing was created at the far end
            self.assertFalse(nl._lock_is_held(self.env(box)))
            lock.unlink()
        self.assertEqual(target.read_text(), "x")

    def test_the_lock_that_counts_is_the_one_on_the_file_at_the_path(self) -> None:
        box = self.debian()
        env, lock = self.env(box), self.root / nl.LOCK_FILE.lstrip("/")
        real, calls, held = fcntl.flock, [0], []

        def the_holder_before_us_removes_its_file(fd: int, operation: int) -> None:
            real(fd, operation)
            calls[0] += 1
            if calls[0] == 1:
                lock.unlink()  # between our open and our lock: what we locked is no longer the file at the path

        def look(argv: list[str]) -> bool:
            held.append(nl._lock_is_held(env))  # what another process would find while this change runs
            return False

        box.power_loss = look  # type: ignore[assignment]
        with mock.patch.object(nl.fcntl, "flock", the_holder_before_us_removes_its_file):
            res = self.go(box, STATIC)
        self.assertEqual(res.status, "applied", res.headline)
        self.assertTrue(held and all(held), held)
        self.assertFalse(lock.exists())


class InterfacesIncludeTests(SecondRepairCase):
    """Entries 8 and 13: what ifupdown reads, and what the ifupdown back end compares and checks."""

    MAIN = "auto lo\niface lo inet loopback\n\n"
    STANZA = "auto enp3s0\niface enp3s0 inet dhcp\n"

    def test_source_directory_is_followed_from_an_absolute_and_from_a_relative_name(self) -> None:
        for line in ("source-directory /etc/network/interfaces.d\n", "source-directory interfaces.d\n"):
            self.setUp()
            box = self.debian(self.MAIN + line)
            drop = self.root / "etc/network/interfaces.d/enp3s0"
            drop.write_text(self.STANZA)
            probe = nl.probe_network(self.env(box), "enp3s0")
            self.assertEqual((probe.manager, probe.reason, probe.saved), ("ifupdown", "", DHCP), line)
            res = self.go(box, STATIC)
            self.assertEqual(res.status, "applied", res.headline)
            self.assertIn("wrote /etc/network/interfaces.d/enp3s0 (the 'iface enp3s0 inet' stanza)", res.steps)
            self.assertEqual(self.interfaces.read_text(), self.MAIN + line)
            self.assertIn("iface enp3s0 inet static\n\taddress 192.168.50.25/24\n", drop.read_text())
            self._td.cleanup()

    def test_source_directory_reads_only_the_file_names_ifupdown_reads(self) -> None:
        # letters, digits, '_' and '-': ifupdown skips enp3s0.bak, so a stanza in it configures nothing
        box = self.debian(self.MAIN + "source-directory /etc/network/interfaces.d\n")
        skipped = self.root / "etc/network/interfaces.d/enp3s0.bak"
        skipped.write_text(self.STANZA)
        probe = nl.probe_network(self.env(box), "enp3s0")
        self.assertEqual((probe.manager, probe.saved), ("", None))
        self.assertEqual(probe.reason, "enp3s0 already has 192.168.50.77/24 from a network manager this console cannot drive")
        # and a stanza in such a file is not a second stanza beside the one ifupdown does read
        self.interfaces.write_text(self.MAIN + self.STANZA + "source-directory /etc/network/interfaces.d\n")
        old = "iface enp3s0 inet static\n\taddress 10.9.9.9/24\n"
        skipped.write_text(old)
        probe = nl.probe_network(self.env(box), "enp3s0")
        self.assertEqual((probe.manager, probe.reason, probe.saved), ("ifupdown", "", DHCP))
        self.assertEqual(self.go(box, STATIC).status, "applied")
        self.assertEqual(skipped.read_text(), old)
        for name in ("eth_0", "10-lan", "UPPER"):
            (self.root / "etc/network/interfaces.d" / name).write_text(f"iface {name} inet manual\n")
        (self.root / "etc/network/interfaces.d/dotted.conf").write_text("iface dotted inet manual\n")
        names = {stanza.name for stanza in nl._Interfaces(self.env(box)).stanzas}
        self.assertEqual(names, {"lo", "enp3s0", "eth_0", "10-lan", "UPPER"})

    def test_a_file_that_includes_itself_is_read_once(self) -> None:
        real, reads = nl._read_text, []

        def counted(env: nl.NetEnv, path: str) -> str | None:
            reads.append(path)
            return real(env, path)

        box = self.debian("source /etc/network/interfaces\n" + self.MAIN + self.STANZA)
        with mock.patch.object(nl, "_read_text", counted):
            cfg = nl._Interfaces(self.env(box))
        self.assertEqual(reads, ["/etc/network/interfaces"])
        self.assertEqual([(s.name, s.method) for s in cfg.stanzas], [("lo", "loopback"), ("enp3s0", "dhcp")])
        # two files that include each other
        self.interfaces.write_text("source /etc/network/interfaces.d/*\n" + self.MAIN + self.STANZA)
        (self.root / "etc/network/interfaces.d/loop").write_text("source /etc/network/interfaces\n")
        reads.clear()
        with mock.patch.object(nl, "_read_text", counted):
            cfg = nl._Interfaces(self.env(box))
        self.assertEqual(reads, ["/etc/network/interfaces", "/etc/network/interfaces.d/loop"])
        self.assertEqual([(s.name, s.method) for s in cfg.stanzas], [("lo", "loopback"), ("enp3s0", "dhcp")])
        probe = nl.probe_network(self.env(box), "enp3s0")
        self.assertEqual((probe.manager, probe.reason, probe.saved), ("ifupdown", "", DHCP))
        self.assertEqual(self.go(box, STATIC).status, "applied")

    def test_a_request_that_differs_in_the_gateway_only_is_a_change_and_not_settings_to_activate_again(self) -> None:
        other = nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.254", ("192.168.50.1",))
        same = nl.NetRequest("enp3s0", "static", "192.168.50.9/24", "192.168.50.1", ("192.168.50.1",))
        box = self.debian(DEBIAN_STATIC, live=("192.168.50.9/24", False))
        backend = nl._Ifupdown(self.env(box), "enp3s0")
        self.assertEqual((backend.same(same, backend.saved()), backend.same(other, backend.saved())), (True, False))
        # so when the change fails and the undo fails too, the report does not claim that the settings are saved
        box.ifup_rc = 1
        res = self.go(box, other)
        self.assertEqual(res.status, "broken", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED AND THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED: ifup: failed to bring up enp3s0. enp3s0 now "
            f"has no IPv4 address. Backup: {self.backups()[0]}. Use [ Revert Last Network Change ] or log in on tty2.",
        )
        self.assertEqual(self.interfaces.read_text(), DEBIAN_STATIC)

    def test_the_boot_evidence_is_read_from_the_file_as_it_is_after_the_write(self) -> None:
        box = self.debian()
        real = box._ifquery

        def the_auto_line_goes_missing(argv: list[str]) -> nl.CmdResult:
            # something else rewrites the file while the interface is down: nothing starts it at boot any more
            self.interfaces.write_text(self.interfaces.read_text().replace("allow-hotplug enp3s0\n", ""))
            return real(argv)

        box._ifquery = the_auto_line_goes_missing  # type: ignore[method-assign]
        res = self.go(box, STATIC)
        self.assertEqual(res.status, "rolled_back", res.headline)
        self.assertEqual(
            res.headline,
            "NETWORK NOT APPLIED through ifupdown: enp3s0 has no auto or allow-hotplug line, so ifupdown would not bring it up "
            "at boot. Previous settings are back and confirmed (enp3s0 = 192.168.50.77/24).",
        )
        self.assertEqual(self.interfaces.read_text(), DEBIAN_DHCP)
        self.assertEqual(box.changed(), CHANGING["ifupdown"] * 2)


class SmallerPinnedTests(SecondRepairCase):
    """Entries 14 and 15."""

    def test_only_settings_that_are_in_force_as_requested_are_ok(self) -> None:
        self.assertEqual(
            {status: nl.NetReport(status).ok for status in nl.STATUSES},
            {"applied": True, "applied_warn": True, "unchanged": True, "refused": False, "rolled_back": False, "broken": False,
             "planned": False},
        )
        box = self.debian()
        box.dhcp_server = False
        self.assertEqual(self.go(box, STATIC).status, "applied")
        res = self.go(box, DHCP)
        self.assertEqual((res.status, res.ok), ("rolled_back", False))  # the request is not in force: nothing to build on
        self.assertEqual((self.go(box, DHCP, dry_run=True).ok, self.go(box, STATIC).ok), (False, True))

    def test_a_neighbour_entry_without_a_mac_address_is_not_an_answer(self) -> None:
        box = self.debian()
        box.neigh["192.168.50.1"] = ("NOARP", "")  # an entry, in a state that is not a failure, and nobody behind it
        res = self.go(box, STATIC)
        self.assertEqual((res.status, res.warnings), ("applied_warn", ["gateway 192.168.50.1 does not answer"]), res.headline)
        self.assertEqual(nl._neighbour(self.env(box), "enp3s0", "192.168.50.1", 1), ("", False))

    def test_iwd_does_not_stand_in_the_way_of_a_wired_interface(self) -> None:
        for manager, build in self.managers():
            self.setUp()
            box = build()  # type: ignore[operator]
            (self.root / "etc/iwd").mkdir()
            (self.root / "etc/iwd/main.conf").write_text("[General]\nEnableNetworkConfiguration=true\n")
            box.active_units.add("iwd.service")  # it leases addresses for the Wi-Fi interface of this box, not for this one
            probe = nl.probe_network(self.env(box), "enp3s0")
            self.assertEqual((probe.manager, probe.reason), (manager, ""))
            self.assertEqual(self.go(box, STATIC).status, "applied", manager)
            self._td.cleanup()

    def test_a_backup_folder_that_is_a_symbolic_link_is_not_a_backup(self) -> None:
        box = self.debian()
        self.assertEqual(self.go(box, STATIC).status, "applied")
        folder, elsewhere = self.backups()[0], self.top / "elsewhere"
        folder.rename(elsewhere)
        folder.symlink_to(elsewhere, target_is_directory=True)
        self.assertTrue((folder / "previous.json").is_file())  # everything a revert reads is there, through the link
        box.calls.clear()
        self.assertFalse(nl.revert_available(self.env(box)))
        res = nl.revert_network(self.env(box))
        self.assertEqual((res.status, res.headline), ("refused", "NETWORK NOT CHANGED: there is no network change to revert"))
        self.assertEqual(box.calls, [])
        self.assertEqual(self.interfaces.read_text().count("address 192.168.50.25/24"), 1)
        # and it is never cleared away with the old backups
        self.assertEqual(self.go(box, DHCP).status, "applied")
        self.assertTrue(folder.is_symlink() and (elsewhere / "previous.json").is_file())

    def test_a_revert_to_settings_nobody_could_read_is_confirmed_by_the_addresses_the_backup_recorded(self) -> None:
        for comes_back, status in ((True, "rolled_back"), (False, "broken")):
            self.setUp()
            # networkd configures IPv6 only; the IPv4 address was put on the interface by other means
            box = self.arch({"20-v6.network": "[Match]\nName=enp3s0\n\n[Network]\nDHCP=ipv6\nIPv6AcceptRA=yes\n"})
            box.addrs["enp3s0"], box.gw["enp3s0"] = [("192.168.50.60/24", False)], "192.168.50.1"
            res = self.go(box, STATIC)
            self.assertEqual((res.status, res.previous), ("applied", None), res.headline)
            recorded = json.loads((self.backups()[0] / "previous.json").read_text())
            self.assertEqual((recorded["previous"], recorded["kernel"]["addresses"]), (None, ["192.168.50.60/24"]))
            real = box._networkctl

            def reconfigure(argv: list[str], real: object = real, box: FakeBox = box, comes_back: bool = comes_back) -> nl.CmdResult:
                result = real(argv)  # type: ignore[operator]
                if argv[1] == "reconfigure" and comes_back:
                    box.addrs["enp3s0"], box.gw["enp3s0"] = [("192.168.50.60/24", False)], "192.168.50.1"
                return result  # type: ignore[no-any-return]

            box._networkctl = reconfigure  # type: ignore[method-assign]
            res = nl.revert_network(self.env(box))
            self.assertEqual(res.status, status, res.headline)
            if comes_back:
                self.assertEqual(
                    res.headline,
                    "NETWORK REVERTED through systemd-networkd: previous settings are back and confirmed (enp3s0 = 192.168.50.60/24).",
                )
            else:
                self.assertIn("the previous settings are not both saved and live. enp3s0 now has no IPv4 address.", res.headline)
            self.assertFalse(self.ours.exists())
            self._td.cleanup()


# ---------------------------------------------------------------------------
# This host, read-only
# ---------------------------------------------------------------------------

CHANGING_WORDS = {"modify", "up", "reload", "reconfigure", "ifup", "ifdown"}
READ_ONLY = [shape for shape in ALLOWLIST if not any(isinstance(part, str) and part in CHANGING_WORDS for part in shape)]


def is_read_only(argv: list[str]) -> bool:
    return any(
        len(shape) == len(argv) and all(p.fullmatch(a) if isinstance(p, re.Pattern) else p == a for p, a in zip(shape, argv))
        for shape in READ_ONLY
    )


class GuardRunner(nl.SystemRunner):
    """Runs read-only queries of the real host and raises on anything else."""

    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def run(self, argv: list[str], timeout: float = 20.0, stdin_text: str | None = None) -> nl.CmdResult:
        argv = list(argv)
        if not is_read_only(argv) or stdin_text is not None:
            raise AssertionError(f"refusing to run a command that is not a known read-only query: {argv[:4]}")
        self.seen.append(argv)
        return super().run(argv, timeout)

    def poke(self, iface: str, ip: str) -> None:
        raise AssertionError("the probe must not send anything")

    def sleep(self, seconds: float) -> None:
        raise AssertionError("the probe must not wait")


class LiveReadOnlyProbe(unittest.TestCase):
    def test_guard_refuses_every_changing_command(self) -> None:
        guard = GuardRunner()
        for argv in (
            ["networkctl", "reload"], ["networkctl", "reconfigure", "eth0"], ["ifquery", "--state", "eth0"],
            ["nmcli", "--wait", "60", "connection", "up", "uuid", UUID, "ifname", "eth0"],
            nl.nm_modify_args(UUID, "auto", "", "", ""), ["systemd-run", "--scope", "--quiet", "--collect", "--", "ifup", "eth0"],
            ["systemctl", "restart", "NetworkManager.service"], ["ip", "addr", "add", "192.0.2.1/24", "dev", "eth0"],
            ["netplan", "apply"],
        ):
            with self.assertRaises(AssertionError):
                guard.run(argv, 5)
        self.assertEqual(guard.seen, [])

    def test_guard_knows_every_interface_name_the_module_accepts(self) -> None:
        for name in ("br-lan", "eth0.10", "enP4p65s0", "e", "wlp2s0", "veth_1a", "0abc", "x" * 15):
            self.assertEqual(nl.validate_request(nl.NetRequest(name, "dhcp")), [], name)
            for argv in (
                ["ip", "-j", "-4", "addr", "show", "dev", name],
                ["ip", "-j", "-4", "neigh", "show", "to", "192.0.2.1", "dev", name],
                ["networkctl", "--json=short", "status", name],
                ["nmcli", "-t", "-f", "GENERAL.STATE,GENERAL.CON-UUID", "device", "show", name],
            ):
                self.assertTrue(is_read_only(argv), argv)
                self.assertTrue(on_allowlist(argv), argv)
        for name in ("-a", "--all", "a/b", "eth0;reboot", "eth 0", "x" * 16, "", "eth0\n"):
            self.assertFalse(is_read_only(["ip", "-j", "-4", "addr", "show", "dev", name]), name)
            self.assertFalse(on_allowlist(["networkctl", "reconfigure", name]), name)

    @unittest.skipUnless(nl.SystemRunner().which("ip") and Path("/sys/class/net").is_dir(), "no ip tool on this host")
    def test_probe_of_this_host_runs_only_read_only_queries(self) -> None:
        guard = GuardRunner()
        with tempfile.TemporaryDirectory() as td:
            env = nl.NetEnv(Path("/"), Path(td), guard, frozenset())
            iface = nl.default_route_iface(env)
            if not iface:
                self.skipTest("this host has no default route")
            probe = nl.probe_network(env, iface)
            self.assertEqual(probe.iface, iface)
            self.assertTrue(probe.addresses)
            self.assertTrue(probe.reason or probe.manager in nl.MANAGER_NAMES.values())
            self.assertEqual(probe.drivable, bool(probe.manager) and not probe.reason)
            line = nl.network_status_line(env, iface)
            self.assertTrue(line.startswith("Network: "))
            self.assertEqual(os.listdir(td), [])
        self.assertTrue(guard.seen)
        self.assertTrue(all(argv[0] in ("ip", "systemctl", "networkctl", "nmcli") for argv in guard.seen))


if __name__ == "__main__":
    unittest.main(verbosity=2)
