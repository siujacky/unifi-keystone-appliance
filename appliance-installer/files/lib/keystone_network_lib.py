#!/usr/bin/env python3
"""Network apply back end for the Keystone AI Appliance: find the manager, drive it, check the result.

Used by (once wired in):
  - keystone_config_lib.apply_host_network_and_firewall  (the wrapper around hostname, network and firewall)
  - /usr/local/bin/keystone-tty1-console                 (Network step, revert action, interrupted-change banner)
  - /usr/local/bin/keystone-config-ctl                   (set --apply-network, net-status, net-revert)

The interface is changed through the one network manager that already configures it (ifupdown, NetworkManager
or systemd-networkd), in that manager's own saved configuration and with its own tool. A change is reported as
applied only when the saved configuration reads back as requested, it will be used at boot, and the kernel
shows the address and default route. Otherwise it is undone and the report says whether the previous settings
are confirmed back.

Rules kept in this file:
  - netplan is never run or written; nothing is written under /etc/netplan or /run/systemd/network;
  - no network manager is started, enabled, stopped or restarted;
  - every command names the one interface, so a second interface is never reconfigured;
  - a command's exit status alone never counts as success;
  - every path is built from NetEnv.root_prefix or NetEnv.state_dir;
  - SystemRunner.run is the only place that starts a process, and its output goes to a file, never a pipe;
  - a back end changes something only when it is switched on (NetEnv.enabled_backends or the file
    <state_dir>/network-backends); the probe and the reports never depend on that switch.

Zero third-party dependencies (Python 3.11+ standard library).
"""

from __future__ import annotations

import datetime as dt
import errno
import fcntl
import fnmatch
import glob
import hashlib
import ipaddress
import json
import os
import posixpath
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

__all__ = [
    "BACKENDS",
    "MANAGER_NAMES",
    "STATUSES",
    "CmdResult",
    "SystemRunner",
    "NullRunner",
    "NetEnv",
    "NetRequest",
    "NetReport",
    "NetProbe",
    "make_request",
    "validate_request",
    "probe_network",
    "apply_network",
    "revert_network",
    "revert_available",
    "interrupted_change",
    "network_status_line",
    "default_route_iface",
    "enabled_backends",
    "busy_message",
    "help_text",
    "switched_off_message",
    "switched_off_reason",
    "read_network_file",
    "derive_network_file",
    "rewrite_interfaces_stanza",
    "rewrite_resolv_conf",
    "nm_modify_args",
    "nm_request_args",
]

BACKENDS = ("ifupdown", "networkmanager", "networkd")
MANAGER_NAMES = {"ifupdown": "ifupdown", "networkmanager": "NetworkManager", "networkd": "systemd-networkd"}
STATUSES = ("applied", "applied_warn", "unchanged", "refused", "rolled_back", "broken", "planned")

TOOL_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
INTERFACES_FILE = "/etc/network/interfaces"
RESOLV_CONF = "/etc/resolv.conf"
NETWORKD_FILE = "/etc/systemd/network/05-keystone-appliance.network"
NETWORKD_DIRS = ("/etc/systemd/network", "/run/systemd/network", "/usr/local/lib/systemd/network", "/usr/lib/systemd/network")
NETWORKD_GENERATOR_LINK = "/run/systemd/generator/multi-user.target.wants/systemd-networkd.service"
LEGACY_NETWORKD_FILE = "/etc/systemd/network/20-keystone-appliance.network"
LEGACY_NETWORKD_MARK = "Managed by Keystone tty1 Appliance Configurator"
LOCK_FILE = "/run/keystone-appliance-network.lock"
SWITCH_FILE_NAME = "network-backends"
JOURNAL_FILE_NAME = "network-last-apply.json"
BACKUP_DIR_NAME = "network-backup"
BACKUPS_KEPT = 10

# ---------------------------------------------------------------------------
# Wording shown on tty1 and printed by the command line (plan step 12)
# ---------------------------------------------------------------------------

MSG_BUSY = "APPLYING NETWORK through {manager}: this screen will not update for up to 2 minutes. Do not power off."
MSG_APPLIED_STATIC = "NETWORK APPLIED through {manager}: {iface} = {address}, gateway {gateway} answers. Saved for reboot."
MSG_APPLIED_DHCP = "NETWORK APPLIED through {manager}: {iface} = {address} from DHCP. Saved for reboot."
MSG_APPLIED_WARN = "NETWORK APPLIED, BUT {warning}. {iface} = {address}. Keep it, or use [ Revert Last Network Change ]."
MSG_UNCHANGED = "NETWORK UNCHANGED: {iface} already uses {config} ({manager})."
MSG_NOT_CHANGED = "NETWORK NOT CHANGED: {reason}"
MSG_ROLLED_BACK = (
    "NETWORK NOT APPLIED through {manager}: {cause}. Previous settings are back and confirmed ({iface} = {address})."
)
MSG_BROKEN = (
    "NETWORK NOT APPLIED AND THE PREVIOUS SETTINGS COULD NOT BE CONFIRMED: {cause}. {iface} now has {addresses}. "
    "Backup: {folder}. Use [ Revert Last Network Change ] or log in on tty2."
)
MSG_NOT_WORKING = "NETWORK NOT WORKING: {cause}. The settings are saved but not live."
MSG_INTERRUPTED_OK = "A NETWORK CHANGE WAS INTERRUPTED. {iface} matches the new settings."
MSG_INTERRUPTED_BAD = (
    "A NETWORK CHANGE WAS INTERRUPTED and {iface} does not match the saved settings. Use [ Revert Last Network Change ]."
)
MSG_HELP = "Applies through {manager} and checks the result; UFW rules scoped to Protect IP"
MSG_SWITCHED_OFF = (
    "changing an interface managed by {manager} is switched off in this build until it has passed a test on that OS. "
    'To switch it on, add the line "{backend}" to {state_dir}/network-backends'
)
MSG_STATUS_OK = "Network: {iface} is configured by {manager} ({config}). The tty1 Network step changes it through {manager}."
MSG_STATUS_OFF = "Network: {iface} is configured by {manager} ({config}). The tty1 Network step cannot change it yet: {reason}"
MSG_STATUS_WARNING = "Network: WARNING - {reason}. The tty1 Network step cannot change the address on this box."
# No card is known yet, so nothing can be said about what tty1 can do: the operator names the card there.
MSG_STATUS_NO_ROUTE = (
    "Network: WARNING - no interface carries a default route. Pick the interface with Enter in the tty1 Network step; "
    "it shows how that card is configured."
)
# Not in the plan's list: a dry run and the revert action need a line of their own.
MSG_PLANNED = "NETWORK PLAN: {iface} would be set to {config} through {manager}. Nothing was changed."
MSG_REVERTED = "NETWORK REVERTED through {manager}: previous settings are back and confirmed ({iface} = {address})."
MSG_REVERT_FAILED = (
    "NETWORK REVERT NOT CONFIRMED through {manager}: {cause}. {iface} now has {addresses}. "
    "Backup: {folder}. Log in on tty2."
)

WARN_GATEWAY_SILENT = "gateway {gateway} does not answer"
WARN_NO_DNS = "no DNS server is configured"
WARN_RESOLVED_OFF = "DNS servers saved but not in use: systemd-resolved is not running"
WARN_OTHER_DEFAULT_ROUTE = "another default route exists through {other}"
WARN_DNS_KEPT = "no DNS server was given; the previous ones were kept"

REASON_GATEWAY_OUTSIDE = "Gateway {gateway} is not inside {network}"
REASON_GATEWAY_IS_ADDRESS = "Gateway and address are the same"
REASON_NETWORK_OR_BROADCAST = "{ip} is the network or broadcast address of {network}"
REASON_NO_LINK = "no link on {iface} - connect the cable and apply again"
REASON_ADDRESS_IN_USE = "{address} is already used by the device with MAC {mac}. Apply again to use it anyway."
REASON_FOREIGN = "{iface} is configured by {manager}, which this console cannot drive"
REASON_TWO_MANAGERS = "{managers} both configure {iface}"
REASON_NOT_CONFIGURED = "{iface} is not configured by NetworkManager, systemd-networkd or ifupdown on this box"
REASON_UNKNOWN_MANAGER = "{iface} already has {address} from a network manager this console cannot drive"
REASON_WIFI_IFUPDOWN = "{iface} is a Wi-Fi interface configured by ifupdown; this console only changes wired interfaces there"
REASON_NM_NETPLAN = "the NetworkManager profile for {iface} is generated by netplan; change it in /etc/netplan"
REASON_NM_NO_PROFILE = "NetworkManager manages {iface} but no connection profile is active on it"
REASON_UNSUPPORTED = "{file} sets {setting}, which this console does not manage"
REASON_NO_AUTO = "{iface} has no auto or allow-hotplug line, so ifupdown would not bring it up at boot"
REASON_NETWORKD_NOT_ENABLED = "systemd-networkd is running but not enabled, so its settings would not survive a reboot"
REASON_BUSY = "another network change is in progress"
# Refusals the plan does not word; they follow the same pattern.
REASON_HAS = "{file} has {thing}, which this console does not manage"
REASON_NOT_ROOT = "network settings can only be changed by root"
REASON_TEST_ROOT = "real commands cannot be combined with the test root {root}"
REASON_NO_IFACE = "{iface} does not exist on this box"
REASON_DEVICE_KIND = "{iface} is a {kind}, which this console does not manage"
REASON_IFUPDOWN2 = "this box uses ifupdown2 (ifreload is installed), which this console does not drive"
REASON_NO_SYSTEMD_RUN = "systemd-run is not installed, so ifup cannot be kept out of the console's own service"
REASON_NM_NOT_ENABLED = "NetworkManager is running but not enabled, so its settings would not survive a reboot"
REASON_NM_NO_AUTOCONNECT = "the NetworkManager profile for {iface} has autoconnect off, so it would not come up at boot"
REASON_NETWORKD_OTHER_IFACE = (
    "{file} holds the settings of {other}; this console keeps only one interface under systemd-networkd"
)
REASON_NO_KERNEL_VIEW = "the addresses of {iface} cannot be read with the ip tool, so a change could not be checked"
REASON_BACKUP_FAILED = "the backup could not be written under {folder} ({error})"
REASON_FILE_NOT_WRITABLE = "a file could not be written ({error})"
REASON_NOTHING_TO_REVERT = "there is no network change to revert"
REASON_BACKUP_UNUSABLE = "the backup in {folder} is incomplete"
REASON_OWNER_CHANGED = "{iface} is no longer configured by {manager} alone"
REASON_FILE_EDITED = "{file} was edited after the last network change; put it back by hand from {folder}"
REASON_PROFILE_CHANGED = "{iface} now uses another NetworkManager profile than the one the last network change was made in"


def busy_message(manager: str) -> str:
    """The line to show before an apply starts (the screen does not update while it runs)."""
    return MSG_BUSY.format(manager=manager)


def help_text(manager: str) -> str:
    """Help text of the apply action, naming the manager the probe found."""
    return MSG_HELP.format(manager=manager or "the network manager")


def switched_off_reason(env: "NetEnv", backend: str) -> str:
    """Why a back end that is not switched on in this build changes nothing, and how to switch it on."""
    return MSG_SWITCHED_OFF.format(manager=MANAGER_NAMES.get(backend, backend), backend=backend, state_dir=env.state_dir)


def switched_off_message(env: "NetEnv", backend: str) -> str:
    """The refusal headline for a back end that is not switched on in this build."""
    return MSG_NOT_CHANGED.format(reason=switched_off_reason(env, backend))


# ---------------------------------------------------------------------------
# Command runner
# ---------------------------------------------------------------------------

class CmdResult(NamedTuple):
    """Outcome of one command: exit status, standard output, standard error."""

    rc: int
    out: str = ""
    err: str = ""


_CAPTURE_LIMIT = 1 << 20  # bytes kept of each output stream


class SystemRunner:
    """Runs real commands on the box.

    Output is captured in temporary files, never in pipes: `ifup` leaves a DHCP client behind, and a client that
    keeps an inherited pipe open would hold the call until its timeout although `ifup` itself exited 0.
    """

    def which(self, name: str) -> str | None:
        """Absolute path of a tool on the fixed search path (root's PATH on Debian may lack /usr/sbin)."""
        return shutil.which(name, path=TOOL_PATH)

    def run(self, argv: list[str], timeout: float = 20.0, stdin_text: str | None = None) -> CmdResult:
        """Run one command. rc 124 = killed at the timeout, rc 127 = tool missing or could not be started."""
        if not argv:
            return CmdResult(127, "", "no command given")
        exe = argv[0] if "/" in argv[0] else self.which(argv[0])
        if not exe:
            return CmdResult(127, "", f"{argv[0]}: not found in {TOOL_PATH}")
        child_env = dict(os.environ, PATH=TOOL_PATH, LC_ALL="C", LANG="C")
        try:
            with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err, tempfile.TemporaryFile() as inp:
                if stdin_text is not None:
                    inp.write(stdin_text.encode("utf-8"))
                    inp.seek(0)
                proc = subprocess.Popen(
                    [exe, *argv[1:]],
                    stdin=inp if stdin_text is not None else subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    env=child_env,
                    start_new_session=True,
                )
                try:
                    rc = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self._kill(proc)
                    return CmdResult(124, self._text(out), f"timed out after {timeout:g} s")
                return CmdResult(rc if rc >= 0 else 128 - rc, self._text(out), self._text(err))
        except (OSError, ValueError) as exc:
            return CmdResult(127, "", str(exc))

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))

    def poke(self, iface: str, ip: str) -> None:
        """Send one empty UDP datagram to port 9 out of that interface, so the kernel looks up the neighbour."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, iface.encode("ascii") + b"\0")
                sock.setblocking(False)
                sock.sendto(b"", (ip, 9))
        except (OSError, ValueError):
            pass

    @staticmethod
    def _text(handle: Any) -> str:
        handle.seek(0)
        return handle.read(_CAPTURE_LIMIT).decode("utf-8", "replace")

    @staticmethod
    def _kill(proc: Any) -> None:
        """Stop a command that ran out of time, with whatever is still in its own process group."""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.kill()
        proc.wait()


class NullRunner:
    """The runner of a sandbox root: finds no tool, runs nothing, sends nothing and does not wait."""

    def which(self, name: str) -> str | None:
        return None

    def run(self, argv: list[str], timeout: float = 20.0, stdin_text: str | None = None) -> CmdResult:
        return CmdResult(127, "", "sandbox: command not run")

    def sleep(self, seconds: float) -> None:
        return None

    def poke(self, iface: str, ip: str) -> None:
        return None


@dataclass(frozen=True)
class NetEnv:
    """Where the network code works: the root of the box, the appliance state folder, the runner, the switch."""

    root_prefix: Path
    state_dir: Path  # the folder that holds appliance.json (/etc/keystone-appliance on a real box)
    runner: Any = None  # None = SystemRunner when root_prefix is '/', else NullRunner
    enabled_backends: frozenset[str] | None = None  # None = read <state_dir>/network-backends


def _runner(env: NetEnv) -> Any:
    if env.runner is not None:
        return env.runner
    return SystemRunner() if Path(env.root_prefix) == Path("/") else NullRunner()


def enabled_backends(env: NetEnv) -> frozenset[str]:
    """Back ends that may change something in this build (the release gate)."""
    names: set[str] = set()
    if env.enabled_backends is not None:
        names = {str(n).strip().lower() for n in env.enabled_backends}
    else:
        try:
            text = (Path(env.state_dir) / SWITCH_FILE_NAME).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        for line in text.splitlines():
            names.update(tok.lower() for tok in re.split(r"[,\s]+", line.split("#", 1)[0]) if tok)
    return frozenset(BACKENDS) if "all" in names else frozenset(n for n in names if n in BACKENDS)


# ---------------------------------------------------------------------------
# Request, report and probe types; validation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NetRequest:
    """IPv4 settings of one interface. The static fields mean nothing in DHCP mode."""

    iface: str
    mode: str  # dhcp | static
    address: str = ""  # a.b.c.d/nn
    gateway: str = ""
    dns: tuple[str, ...] = ()

    def describe(self) -> str:
        if self.mode == "dhcp":
            return "DHCP"
        return f"{self.address} via {self.gateway}" if self.gateway else f"{self.address} without a gateway"

    def to_dict(self) -> dict[str, Any]:
        return {"iface": self.iface, "mode": self.mode, "address": self.address, "gateway": self.gateway, "dns": list(self.dns)}


@dataclass
class NetReport:
    """What an apply, a revert or the interrupted-change check found and did."""

    status: str  # one of STATUSES
    manager: str = ""
    headline: str = ""
    warnings: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)  # every file written and every changing command with its exit status
    previous: NetRequest | None = None  # what the manager had saved before
    current: NetRequest | None = None  # what the manager has saved now
    backup_dir: str = ""
    iface: str = ""
    backend: str = ""  # key in BACKENDS, '' when no owner was found
    addresses: tuple[str, ...] = ()  # what the kernel shows on the interface now
    gateway: str = ""  # the kernel's default gateway through the interface now

    @property
    def ok(self) -> bool:
        """True when the requested settings are in force (applied, applied with a warning, or already there)."""
        return self.status in ("applied", "applied_warn", "unchanged")

    def lines(self) -> list[str]:
        """Headline first, then every warning the headline does not already carry."""
        return [self.headline] + [f"Warning: {w}" for w in self.warnings if w not in self.headline]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "manager": self.manager,
            "backend": self.backend,
            "iface": self.iface,
            "headline": self.headline,
            "warnings": list(self.warnings),
            "steps": list(self.steps),
            "previous": self.previous.to_dict() if self.previous else None,
            "current": self.current.to_dict() if self.current else None,
            "backup_dir": self.backup_dir,
            "addresses": list(self.addresses),
            "gateway": self.gateway,
        }


@dataclass(frozen=True)
class NetProbe:
    """Who configures an interface, what is saved there and what the kernel shows. Queries only."""

    manager: str  # ifupdown | NetworkManager | systemd-networkd | '' when there is no single owner
    reason: str  # why the console cannot change this interface; '' when it can
    saved: NetRequest | None  # the owner's saved configuration, when it could be read
    addresses: tuple[str, ...] = ()  # live IPv4 addresses, a.b.c.d/nn
    gateway: str = ""  # live default gateway through this interface
    iface: str = ""
    backend: str = ""  # key in BACKENDS

    @property
    def drivable(self) -> bool:
        return bool(self.manager) and not self.reason

    def to_dict(self) -> dict[str, Any]:
        return {
            "manager": self.manager,
            "backend": self.backend,
            "iface": self.iface,
            "reason": self.reason,
            "drivable": self.drivable,
            "saved": self.saved.to_dict() if self.saved else None,
            "addresses": list(self.addresses),
            "gateway": self.gateway,
        }


_IFACE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,14}")
_THIS_NETWORK = ipaddress.IPv4Network("0.0.0.0/8")


def make_request(iface: str, mode: str, address: str = "", gateway: str = "", dns: Any = "") -> NetRequest:
    """Build a request from form fields; DNS may be a comma or space separated string or a list."""
    servers = re.split(r"[,\s]+", dns) if isinstance(dns, str) else [str(d) for d in dns or ()]
    iface, mode = str(iface or "").strip(), str(mode or "").strip()
    if mode == "dhcp":
        return NetRequest(iface, "dhcp")
    found = tuple(s.strip() for s in servers if s.strip())
    return NetRequest(iface, mode, str(address or "").strip(), str(gateway or "").strip(), found)


def _quoted(value: Any) -> str:
    """A value as it was typed, for a message: in quotes, on one line, printable and not endless."""
    text = "".join(ch if ch.isprintable() else "?" for ch in str(value))
    return "'" + (text if len(text) <= 60 else text[:57] + "...") + "'"


def validate_request(request: NetRequest) -> list[str]:
    """Reasons to refuse a request before anything is looked at; an empty list means it is well formed."""
    if not isinstance(request, NetRequest):
        return ["Not a network request"]
    errs: list[str] = []
    iface = str(request.iface or "").strip()
    if not iface:
        errs.append("Select a network interface")
    elif not _IFACE_RE.fullmatch(iface):
        errs.append(f"Invalid network interface name: {_quoted(request.iface)}")
    mode = str(request.mode or "").strip()
    if mode not in ("dhcp", "static"):
        errs.append("Network mode must be 'dhcp' or 'static'")
    if mode != "static":
        return errs
    address: ipaddress.IPv4Interface | None = None
    gateway: ipaddress.IPv4Address | None = None
    try:
        if "/" not in str(request.address):
            raise ValueError("no prefix length")
        address = ipaddress.IPv4Interface(str(request.address).strip())
    except ValueError:
        errs.append(f"Invalid Static IPv4/CIDR (expected e.g. 192.168.1.50/24): {_quoted(request.address)}")
    try:
        gateway = ipaddress.IPv4Address(str(request.gateway).strip())
    except ValueError:
        errs.append(f"Invalid Static Gateway IPv4: {_quoted(request.gateway)}")
    if request.dns is not None and not isinstance(request.dns, (list, tuple)):
        errs.append("DNS servers must be given as a list")
    else:
        for server in request.dns or ():
            try:
                found = ipaddress.IPv4Address(str(server).strip())
                if found.is_multicast or found.is_reserved or found in _THIS_NETWORK:
                    raise ValueError("not a host")
            except ValueError:
                errs.append(f"Invalid DNS server IPv4: {_quoted(server)}")
    if address is None:
        return errs
    net = address.network
    if not 8 <= net.prefixlen <= 31:  # /1../7 is what a mistyped /24 looks like, not a LAN
        errs.append("Static IPv4 CIDR prefix should be /8../31 (e.g. 192.168.1.50/24)")
        return errs
    ip = address.ip
    unusable = ip.is_multicast or ip.is_loopback or ip.is_link_local or ip.is_reserved
    if unusable or ip in _THIS_NETWORK:
        errs.append(f"{ip} is not an address a host can use")
    edges = (net.network_address, net.broadcast_address) if net.prefixlen < 31 else ()
    if ip in edges:
        errs.append(REASON_NETWORK_OR_BROADCAST.format(ip=ip, network=net))
    if gateway is None:
        return errs
    # nmcli accepts a gateway outside the subnet and ifupdown adds the route with "onlink", so this is checked here.
    if gateway not in net:
        errs.append(REASON_GATEWAY_OUTSIDE.format(gateway=gateway, network=net))
    elif gateway == ip:
        errs.append(REASON_GATEWAY_IS_ADDRESS)
    elif gateway in edges:
        errs.append(f"Gateway {gateway} is the network or broadcast address of {net}")
    return errs


def _canonical(request: NetRequest) -> NetRequest:
    """The request with every address in its usual spelling. Only for a request validate_request accepted."""
    iface = str(request.iface).strip()
    if str(request.mode).strip() != "static":
        return NetRequest(iface, "dhcp")
    servers: list[str] = []
    for server in request.dns or ():
        spelled = str(ipaddress.IPv4Address(str(server).strip()))
        if spelled not in servers:  # a server named twice is saved once, as every manager would store it
            servers.append(spelled)
    return NetRequest(
        iface,
        "static",
        str(ipaddress.IPv4Interface(str(request.address).strip())),
        str(ipaddress.IPv4Address(str(request.gateway).strip())),
        tuple(servers),
    )


def _request_from_dict(data: Any) -> NetRequest | None:
    if not isinstance(data, dict) or data.get("mode") not in ("dhcp", "static"):
        return None
    dns = data.get("dns") if isinstance(data.get("dns"), list) else []
    return NetRequest(
        str(data.get("iface") or ""),
        str(data["mode"]),
        str(data.get("address") or ""),
        str(data.get("gateway") or ""),
        tuple(str(d) for d in dns),
    )


def _same_config(want: NetRequest, saved: NetRequest | None) -> bool:
    if saved is None or want.mode != saved.mode:
        return False
    return want.mode == "dhcp" or (want.address, want.gateway, tuple(want.dns)) == (saved.address, saved.gateway, tuple(saved.dns))


def _is_ipv4(token: str) -> bool:
    try:
        ipaddress.IPv4Address(token)
        return True
    except ValueError:
        return False


def _ip(cidr: str) -> str:
    return cidr.split("/", 1)[0]


# ---------------------------------------------------------------------------
# Files of the box (always under root_prefix)
# ---------------------------------------------------------------------------

_NEVER_WRITTEN = ("/etc/netplan/", "/run/netplan/", "/lib/netplan/", "/usr/lib/netplan/", "/run/systemd/network/")
_READ_LIMIT = 4 << 20


def _abs(path: str) -> str:
    """An absolute path of the box in one spelling: one leading slash, no '.', '..' or doubled slashes."""
    return "/" + posixpath.normpath("/" + str(path)).lstrip("/")


def _host_path(env: NetEnv, path: str) -> Path:
    """Where an absolute path of the box lives under root_prefix; '..' cannot climb out."""
    return Path(env.root_prefix) / _abs(path).lstrip("/")


def _follow(env: NetEnv, path: str) -> Path | None:
    """The file behind a path of the box, following a symbolic link the way a chroot would."""
    cur = _abs(path)
    for _ in range(16):
        host = _host_path(env, cur)
        if not host.is_symlink():
            return host
        try:
            target = os.readlink(host)
        except OSError:
            return None
        cur = _abs(target if target.startswith("/") else posixpath.join(posixpath.dirname(cur), target))
    return None


def _read_bytes(env: NetEnv, path: str) -> bytes | None:
    host = _follow(env, path)
    if host is None:
        return None
    try:
        if not stat.S_ISREG(os.lstat(host).st_mode):
            return None
        with open(host, "rb") as handle:
            return handle.read(_READ_LIMIT)
    except OSError:
        return None


def _read_text(env: NetEnv, path: str) -> str | None:
    data = _read_bytes(env, path)
    return None if data is None else data.decode("utf-8", "surrogateescape")


def _sync_dir(folder: Path) -> None:
    """Make the names in a folder durable (a new file, a rename). Best effort: an error changes nothing."""
    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write(host: Path, data: bytes, *, mode: int | None = None, keep_owner: bool = True) -> None:
    """Replace a file in one step and make that step durable; mode and owner of an existing file are kept unless
    told otherwise."""
    host.parent.mkdir(parents=True, exist_ok=True)
    try:
        prev: os.stat_result | None = os.stat(host)
    except OSError:
        prev = None
    fd, tmp = tempfile.mkstemp(dir=host.parent, prefix=f".{host.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if prev is not None and keep_owner:
            try:
                os.chown(tmp, prev.st_uid, prev.st_gid)
            except OSError:
                pass
        os.chmod(tmp, mode if mode is not None else (stat.S_IMODE(prev.st_mode) if prev is not None else 0o644))
        os.replace(tmp, host)
        _sync_dir(host.parent)  # the journal has to survive a power cut that follows at once
    finally:
        if os.path.lexists(tmp):
            os.unlink(tmp)


def _check_writable(path: str) -> str:
    path = _abs(path)
    if (path + "/").startswith(_NEVER_WRITTEN):
        raise PermissionError(f"{path} is never written by the appliance console")
    return path


def _write_box_file(env: NetEnv, path: str, data: bytes, *, mode: int | None = None, keep_owner: bool = True) -> None:
    """Write one file of the box atomically. netplan's folders and networkd's generated folder are never written."""
    _atomic_write(_host_path(env, _check_writable(path)), data, mode=mode, keep_owner=keep_owner)


def _cannot_replace(host: Path) -> str:
    """Why a file could not be replaced the way _atomic_write does it, in the system's words; '' when it could.
    Nothing is created or changed: the folder is asked for write and search access, and a file that exists is
    opened for writing, without truncating it, and closed again (chattr +i refuses that as it refuses the rename).
    The answer is root's: anybody else could still replace a read-only file in a folder of their own."""
    folder = host.parent
    try:
        if not os.access(folder, os.W_OK | os.X_OK):
            read_only = bool(os.statvfs(folder).f_flag & os.ST_RDONLY)
            return os.strerror(errno.EROFS if read_only else errno.EACCES)
        if os.path.lexists(host):
            os.close(os.open(host, os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC))
    except OSError as exc:
        return exc.strerror or str(exc)
    return ""


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write(path, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"), mode=0o600, keep_owner=False)


def _read_json(path: Path) -> Any:
    try:
        with open(path, "rb") as handle:
            return json.loads(handle.read(_READ_LIMIT).decode("utf-8", "replace"))
    except (OSError, ValueError, RecursionError):  # RecursionError: a damaged file of nothing but brackets
        return None


def _split_lines(text: str) -> list[str]:
    """Lines with their line ends, split at '\\n' only, so that joining them gives the same text back."""
    return re.findall(r"[^\n]*\n|[^\n]+", text)


def _sha256(data: bytes | None) -> str:
    return "" if data is None else hashlib.sha256(data).hexdigest()


@dataclass
class _SavedFile:
    """One file of the box as it was before a change (data None = it did not exist)."""

    path: str
    data: bytes | None
    mode: int = 0o644
    uid: int = 0
    gid: int = 0
    guard: bool = False  # an administrator's file: a later revert refuses if it was edited in between
    after: str | None = None  # sha256 after the change ('' = no file); None = not recorded


@dataclass
class _Snapshot:
    """Everything the owner's undo sequence needs to put the previous configuration back."""

    files: list[_SavedFile] = field(default_factory=list)
    values: dict[str, str] = field(default_factory=dict)


def _snapshot_file(env: NetEnv, path: str, *, guard: bool = False) -> _SavedFile:
    host = _host_path(env, path)
    try:
        info = os.lstat(host)
    except OSError:
        return _SavedFile(path, None, guard=guard)
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"{path} is not a regular file")
    return _SavedFile(path, host.read_bytes(), stat.S_IMODE(info.st_mode), info.st_uid, info.st_gid, guard)


def _is_as_saved(host: Path, saved: _SavedFile) -> bool:
    """True when a file of the box has the content, mode and owner of its snapshot (never changed, or put back)."""
    try:
        info = os.lstat(host)
        if not stat.S_ISREG(info.st_mode) or host.read_bytes() != saved.data:
            return False
    except OSError:
        return False
    return (stat.S_IMODE(info.st_mode), info.st_uid, info.st_gid) == (saved.mode, saved.uid, saved.gid)


def _restore_files(env: NetEnv, snap: _Snapshot, steps: list[str]) -> None:
    """Put every file of a snapshot back byte for byte; a file that did not exist is removed again. A file that
    is as it was is left alone. A file that cannot be put back does not stop the others: the first such error is
    raised when all of them have been tried."""
    failed: OSError | None = None
    for saved in snap.files:
        try:
            host = _host_path(env, _check_writable(saved.path))
            if host.is_symlink():  # somebody else looks after it now (resolv.conf under systemd-resolved, for one)
                steps.append(f"left {saved.path} alone: it is a symbolic link now")
                continue
            if saved.data is None:
                if os.path.lexists(host):
                    host.unlink()
                    steps.append(f"removed {saved.path}")
                continue
            if _is_as_saved(host, saved):
                continue
            _atomic_write(host, saved.data, mode=saved.mode, keep_owner=False)
            try:
                os.chown(host, saved.uid, saved.gid)
            except OSError:
                pass
            steps.append(f"restored {saved.path}")
        except OSError as exc:
            steps.append(f"could not put {saved.path} back: {exc.strerror or exc}")
            failed = failed or exc
    if failed is not None:
        raise failed


# ---------------------------------------------------------------------------
# What the kernel shows (read-only)
# ---------------------------------------------------------------------------

class _Kernel(NamedTuple):
    ok: bool  # both queries answered
    addrs: tuple[tuple[str, bool], ...]  # (a.b.c.d/nn, dynamic) of every global IPv4 address that is not 169.254.x.x
    gateways: tuple[str, ...]  # default gateways through this interface
    others: tuple[str, ...]  # other interfaces that carry a default route


_NO_KERNEL = _Kernel(False, (), (), ())


def _kernel(env: NetEnv, iface: str) -> _Kernel:
    run = _runner(env)
    shown = run.run(["ip", "-j", "-4", "addr", "show", "dev", iface], 5)
    if shown.rc != 0:
        return _NO_KERNEL
    addrs: list[tuple[str, bool]] = []
    gateways: list[str] = []
    others: list[str] = []
    try:
        for link in json.loads(shown.out or "[]"):
            for info in link.get("addr_info", []):
                if info.get("scope") != "global" or not info.get("local"):
                    continue
                if ipaddress.IPv4Address(info["local"]).is_link_local:
                    continue  # a 169.254.x.x fallback address is not a lease
                addrs.append((f"{info['local']}/{int(info['prefixlen'])}", bool(info.get("dynamic"))))
        routes = run.run(["ip", "-j", "-4", "route", "show", "default"], 5)
        if routes.rc != 0:
            return _NO_KERNEL
        for route in json.loads(routes.out or "[]"):
            dev = str(route.get("dev") or "")
            if dev == iface:
                if route.get("gateway"):
                    gateways.append(str(route["gateway"]))
            elif dev and dev not in others:
                others.append(dev)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):  # RecursionError: nothing but brackets
        return _NO_KERNEL
    return _Kernel(True, tuple(addrs), tuple(gateways), tuple(others))


def _addresses(kernel: _Kernel) -> tuple[str, ...]:
    return tuple(a for a, _ in kernel.addrs)


def _shown(kernel: _Kernel) -> str:
    return ", ".join(_addresses(kernel)) or "no IPv4 address"


def _kernel_agrees(kernel: _Kernel, want: NetRequest, previous: NetRequest | None) -> tuple[bool, str]:
    """(the kernel shows what was asked, what it shows instead)."""
    if not kernel.ok:
        return False, f"the addresses of {want.iface} could not be read"
    addrs = _addresses(kernel)
    stale = _ip(previous.address) if previous is not None and previous.mode == "static" and previous.address else ""
    if want.mode == "static":
        left = bool(stale) and stale != _ip(want.address) and any(_ip(a) == stale for a in addrs)
        if want.address in addrs and (not want.gateway or want.gateway in kernel.gateways) and not left:
            return True, ""
        via = ", ".join(kernel.gateways) or "nothing"
        text = f"{want.iface} has {_shown(kernel)} and its default route goes through {via}"
        return False, text + (f"; the old address {stale} is still there" if left else "")
    fresh = [a for a, dynamic in kernel.addrs if dynamic or _ip(a) != stale]
    stuck = bool(stale) and any(_ip(a) == stale and not dynamic for a, dynamic in kernel.addrs)
    if fresh and not stuck:
        return True, ""
    return False, "no DHCP lease" + (f"; the old address {stale} is still there" if stuck else "")


def _wait_kernel(
    env: NetEnv, want: NetRequest, previous: NetRequest | None, tries: int, also: Any = None, window: int = 0
) -> tuple[bool, str, _Kernel]:
    """Look once a second until the kernel agrees (and `also`, a further check, finds nothing)."""
    run = _runner(env)
    kernel, detail = _NO_KERNEL, ""
    for attempt in range(max(1, tries)):
        kernel = _kernel(env, want.iface)
        agrees, detail = _kernel_agrees(kernel, want, previous)
        if agrees and also is not None:
            detail = also()
            agrees = not detail
        if agrees:
            return True, "", kernel
        if attempt + 1 < tries:
            run.sleep(1.0)
    if want.mode == "dhcp" and detail.startswith("no DHCP lease"):
        detail = detail.replace("no DHCP lease", f"no DHCP lease within {window or max(1, tries)} s", 1)
    return False, detail, kernel


def _neighbour(env: NetEnv, iface: str, ip: str, tries: int) -> tuple[str, bool]:
    """(MAC address the kernel holds for ip on iface, whether that entry counts as an answer)."""
    run = _runner(env)
    mac = ""
    for attempt in range(max(1, tries)):
        shown = run.run(["ip", "-j", "-4", "neigh", "show", "to", ip, "dev", iface], 5)
        try:
            rows = json.loads(shown.out or "[]") if shown.rc == 0 else []
        except (ValueError, RecursionError):
            rows = []
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict):
                continue
            state = row.get("state")  # a list of names from iproute2; any other shape names no state
            states = {str(s) for s in state} if isinstance(state, list) else ({state} if isinstance(state, str) else set())
            mac = str(row.get("lladdr") or "")
            if mac and not states & {"FAILED", "INCOMPLETE"}:
                return mac, True
        if attempt + 1 < tries:
            run.sleep(0.5)
    return mac, False


def _gateway_answers(env: NetEnv, iface: str, gateway: str, *, poke: bool = True) -> bool:
    """One datagram towards the gateway, then the kernel's neighbour table for up to 3 s. No ping, no arping."""
    if poke:
        _runner(env).poke(iface, gateway)
    return _neighbour(env, iface, gateway, 6)[1]


def _address_in_use(env: NetEnv, want: NetRequest, kernel: _Kernel) -> str:
    """MAC address of another device that already holds the requested address, or ''."""
    run = _runner(env)
    wanted = ipaddress.IPv4Interface(want.address)
    mine = [ipaddress.IPv4Interface(a) for a in _addresses(kernel)]
    if not any(a.ip in wanted.network for a in mine):
        return ""  # nothing on this segment yet to ask from
    local = {str(a.ip) for a in mine}
    shown = run.run(["ip", "-j", "-4", "addr", "show"], 5)
    try:
        for link in json.loads(shown.out or "[]") if shown.rc == 0 else []:
            local.update(str(info.get("local")) for info in link.get("addr_info", []))
    except (ValueError, TypeError, AttributeError, RecursionError):
        pass
    if str(wanted.ip) in local:
        return ""
    run.poke(want.iface, str(wanted.ip))
    mac, answers = _neighbour(env, want.iface, str(wanted.ip), 4)
    return mac if answers else ""


def _has_nameserver(env: NetEnv, tries: int = 1) -> bool:
    """At least one nameserver line in the resolver file (a DHCP client writes it a moment after the lease)."""
    run = _runner(env)
    for attempt in range(max(1, tries)):
        text = _read_text(env, RESOLV_CONF) or ""
        if any(ln.split()[:1] == ["nameserver"] and len(ln.split()) >= 2 for ln in text.splitlines()):
            return True
        if attempt + 1 < tries:
            run.sleep(1.0)
    return False


def _only_local_resolver(env: NetEnv) -> bool:
    """True when the resolver file names nothing but a resolver on this box (systemd-resolved's 127.0.0.53, a
    local dnsmasq). The file then cannot show whether a DNS server is configured behind it."""
    text = _read_text(env, RESOLV_CONF) or ""
    named = [words[1] for words in (ln.split() for ln in text.splitlines()) if len(words) >= 2 and words[0] == "nameserver"]
    try:
        return bool(named) and all(ipaddress.ip_address(name.split("%", 1)[0]).is_loopback for name in named)
    except ValueError:
        return False


def _no_dns_behind_stub(env: NetEnv, want: NetRequest, saved: NetRequest | None) -> bool:
    """A static request that leaves the manager without a DNS server for the interface, on a box where the
    resolver file cannot show that (see _only_local_resolver)."""
    return want.mode == "static" and saved is not None and not saved.dns and _only_local_resolver(env)


def _no_link(env: NetEnv, iface: str) -> bool:
    """True when the kernel reports no carrier. A read error (interface administratively down) is not 'no link'."""
    try:
        return _host_path(env, f"/sys/class/net/{iface}/carrier").read_text(encoding="ascii", errors="replace").strip() == "0"
    except OSError:
        return False


def _unit_active(env: NetEnv, unit: str) -> bool:
    result = _runner(env).run(["systemctl", "is-active", unit], 5)
    return result.rc == 0 and result.out.strip() == "active"


def _last_line(result: CmdResult) -> str:
    """The last thing a command printed, as the cause of a failure."""
    for text in (result.err, result.out):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            return lines[-1][:200].rstrip(". ")
    return ""


def _why(exc: BaseException) -> str:
    """An error as a short cause on one line: the system's text for a file operation, else the error and its type."""
    if isinstance(exc, OSError):
        return exc.strerror or str(exc)
    return f"{type(exc).__name__}: {' '.join(str(exc).split())[:200]}"


def _step_run(env: NetEnv, argv: list[str], timeout: float, steps: list[str]) -> CmdResult:
    """Run one changing command and record it with its exit status."""
    result = _runner(env).run(argv, timeout)
    steps.append(f"ran: {shlex.join(argv)} -> exit {result.rc}")
    return result


# ---------------------------------------------------------------------------
# systemd-networkd back end: one first-sorting file derived from the file in force
# ---------------------------------------------------------------------------

_NETWORKD_TOPOLOGY_KEYS = frozenset({
    "Bond", "Bridge", "VLAN", "VRF", "MACVLAN", "MACVTAP", "IPVLAN", "IPVTAP", "VXLAN", "Tunnel", "BatmanAdvanced",
    "IPMasquerade", "IPForward", "IPv4Forwarding", "IPv6Forwarding", "IPv4ProxyARP", "DHCPServer", "Xfrm", "MACsec",
})
_NETWORKD_FOREIGN_SECTIONS = frozenset({
    "RoutingPolicyRule", "NextHop", "DHCPServer", "Bridge", "BridgeVLAN", "BridgeFDB", "BridgeMDB",
})
_TRUE = frozenset({"yes", "true", "1", "on"})
_NETWORKD_MARK = "# Managed by the Keystone appliance console (tty1 > Network). Do not edit by hand."
_NETWORKD_DERIVED = (
    "# Derived from {source}: only the IPv4 address, gateway, DNS and DHCP switch are set here; "
    "every other line was copied from that file."
)
_NETWORKD_DERIVED_RE = re.compile(r"# Derived from (.+): only the IPv4 address, gateway, DNS and DHCP switch are set here;.*")


def _v4_of(token: str) -> str:
    """The IPv4 address inside a networkd value such as 1.1.1.1, 1.1.1.1:53, 1.1.1.1%eth0#name or a.b.c.d/nn; else ''."""
    tok = token.strip()
    if tok == "_dhcp4":
        return tok
    if not tok or tok.startswith(("[", "_")) or tok.count(":") >= 2:
        return ""
    bare = tok.split("#")[0].split("%")[0].split(":")[0].split("/")[0]
    return bare if _is_ipv4(bare) else ""


def _sections(text: str) -> list[tuple[str, list[str]]]:
    """[(section name, raw lines)]; the lines before the first header come back under the name ''."""
    out: list[tuple[str, list[str]]] = [("", [])]
    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            out.append((stripped[1:-1], []))
        else:
            out[-1][1].append(raw)
    return out


def _key_value(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped[0] in "#;" or "=" not in stripped:
        return None
    key, value = stripped.split("=", 1)
    return key.strip(), value.strip()


def _match_names(text: str) -> set[str]:
    """The interface names (or patterns) that the [Match] sections of a .network file list under Name=."""
    return {
        word
        for name, lines in _sections(text) if name == "Match"
        for key, value in filter(None, map(_key_value, lines)) if key == "Name"
        for word in value.split()
    }


def _further(values: dict[str, str], *known: str) -> str:
    """'Key=value' of the first setting of a section beyond the known keys, or ''."""
    return next((f"{key}={value}" for key, value in values.items() if key not in known), "")


def _v4_default_route(pairs: dict[str, str]) -> bool | None:
    """True: the IPv4 default route. False: another IPv4 route. None: not an IPv4 route."""
    dest, gateway = pairs.get("Destination", ""), pairs.get("Gateway", "")
    if ":" in dest or (not dest and gateway and not _v4_of(gateway)):
        return None
    if dest in ("", "0.0.0.0/0", "default"):
        return True if (not gateway or _v4_of(gateway)) else None
    return False


def read_network_file(text: str, iface: str) -> tuple[NetRequest | None, str]:
    """(IPv4 settings of a .network file or None, the reason why the console must not take that file over)."""
    addresses: list[str] = []
    gateways: list[str] = []
    dns: list[str] = []
    dhcp4 = False
    if any(ln.rstrip().endswith("\\") for ln in text.splitlines() if not ln.lstrip().startswith(("#", ";"))):
        return None, "a line continued with a backslash"
    for name, lines in _sections(text):
        pairs = [p for p in map(_key_value, lines) if p]
        values = dict(pairs)
        if name in _NETWORKD_FOREIGN_SECTIONS:
            return None, f"a [{name}] section"
        if name == "Network":
            for key, value in pairs:
                if key in _NETWORKD_TOPOLOGY_KEYS:
                    return None, f"{key}={value} (bridge, bond, VLAN, tunnel or routing set-up)"
                if key == "DHCP":
                    dhcp4 = value.lower() in _TRUE | {"ipv4", "both"}
                elif key == "Address" and _v4_of(value):
                    addresses.append(value)
                elif key == "Gateway" and _v4_of(value):
                    gateways.append(_v4_of(value))
                elif key == "DNS":
                    dns += [_v4_of(tok) for tok in value.split() if _v4_of(tok)]
        elif name == "Address" and _v4_of(values.get("Address", "")):
            # The console's file names the address in [Network]; what else the section sets would be lost.
            lost = _further(values, "Address")
            if lost:
                return None, f"{lost} for its IPv4 address"
            addresses.append(values["Address"])
        elif name == "Route":
            kind = _v4_default_route(values)
            if kind is False:
                return None, f"an extra static IPv4 route ({values.get('Destination')})"
            lost = _further(values, "Destination", "Gateway") if kind else ""
            if lost:  # a metric, a table: dropping it could move the default route to another interface
                return None, f"{lost} on its IPv4 default route"
            if kind and values.get("Gateway"):
                gateways.append(_v4_of(values["Gateway"]))
    if len(addresses) > 1:
        return None, f"{len(addresses)} IPv4 addresses"
    if len(set(gateways)) > 1:
        return None, f"{len(set(gateways))} IPv4 default gateways"
    if dhcp4 and addresses:
        return None, "DHCP and a static IPv4 address together"
    if dhcp4:
        return NetRequest(iface, "dhcp"), ""
    if not addresses:
        return None, ""  # no IPv4 configuration at all: nothing to compare with, nothing against taking it over
    try:
        address = str(ipaddress.IPv4Interface(addresses[0]))
    except ValueError:
        return None, f"Address={addresses[0]}"
    gateway = gateways[0] if gateways and _is_ipv4(gateways[0]) else ""
    return NetRequest(iface, "static", address, gateway, tuple(dns)), ""


def derive_network_file(source_text: str | None, source_path: str, iface: str, request: NetRequest) -> str:
    """The console's .network file: the file in force with [Match] narrowed to this interface and only the IPv4
    address, gateway, DNS and DHCP switch replaced. Every other line and section is copied unchanged."""
    origin = "" if source_path == NETWORKD_FILE else source_path
    body: list[tuple[str, list[str]]] = []
    dhcp6 = False
    for name, lines in _sections(source_text or ""):
        if name == "":
            for line in lines:  # derived from our own file: keep naming the file it first came from
                match = _NETWORKD_DERIVED_RE.fullmatch(line.strip())
                if match:
                    origin = match.group(1)
            continue
        if name == "Match":
            continue
        values = dict(p for p in map(_key_value, lines) if p)
        if name == "Address" and _v4_of(values.get("Address", "")):
            continue
        if name == "Route" and _v4_default_route(values):
            continue
        if name != "Network":
            body.append((name, list(lines)))
            continue
        kept: list[str] = []
        for line in lines:
            pair = _key_value(line)
            if pair is None:
                kept.append(line)
            elif pair[0] == "DHCP":
                dhcp6 = pair[1].lower() in _TRUE | {"ipv6", "both"}
            elif pair[0] in ("Address", "Gateway") and _v4_of(pair[1]):
                continue
            elif pair[0] == "DNS" and pair[1]:
                rest = [tok for tok in pair[1].split() if not _v4_of(tok)]
                if rest:
                    kept.append("DNS=" + " ".join(rest))
            else:
                kept.append(line)
        body.append((name, kept))
    if request.mode == "dhcp":
        ours = ["DHCP=" + ("yes" if dhcp6 else "ipv4")]
    else:
        ours = ["DHCP=" + ("ipv6" if dhcp6 else "no"), f"Address={request.address}", f"Gateway={request.gateway}"]
        ours += [f"DNS={server}" for server in request.dns]
    for index, (name, lines) in enumerate(body):
        if name == "Network":
            body[index] = (name, ours + lines)
            break
    else:
        body.insert(0, ("Network", ours))
    out = [_NETWORKD_MARK]
    if origin:
        out.append(_NETWORKD_DERIVED.format(source=origin))
    out += [
        "# The name sorts first on purpose: systemd-networkd applies the first matching file.",
        "# To hand the interface back: delete this file and run networkctl reload. The interface then follows the next",
        "# matching .network file; without one systemd-networkd stops configuring it.",
        "[Match]",
        f"Name={iface}",
    ]
    for name, lines in body:
        while lines and not lines[-1].strip():
            lines = lines[:-1]
        out += ["", f"[{name}]", *lines]
    return "\n".join(out) + "\n"


class _Networkd:
    key = "networkd"
    manager = MANAGER_NAMES[key]

    def __init__(self, env: NetEnv, iface: str) -> None:
        self.env, self.iface, self.run = env, iface, _runner(env)
        self.active, self.netfile, self.admin = False, "", ""
        if self.run.which("systemctl") and self.run.which("networkctl"):
            self.active = _unit_active(env, "systemd-networkd.service")
            if self.active:
                self.refresh()

    def fresh(self) -> "_Networkd":
        return _Networkd(self.env, self.iface)

    def refresh(self) -> None:
        """Ask networkd which file is in force for the interface and how far it got."""
        self.netfile, self.admin = "", ""
        status = self.run.run(["networkctl", "--json=short", "status", self.iface], 10)
        if status.rc != 0:
            return
        try:
            data = json.loads(status.out)
        except (ValueError, RecursionError):
            return
        if isinstance(data, dict) and isinstance(data.get("Interfaces"), list):
            data = next((x for x in data["Interfaces"] if isinstance(x, dict) and x.get("Name") == self.iface), {})
        if isinstance(data, dict) and data.get("Name", self.iface) == self.iface:
            self.admin = str(data.get("AdministrativeState") or "")
            self.netfile = str(data.get("NetworkFile") or "")

    def claims(self) -> bool:
        return self.active and bool(self.netfile) and self.admin != "unmanaged"

    def _source(self) -> str | None:
        if not self.netfile.startswith("/") or not self.netfile.endswith(".network"):
            return None
        return _read_text(self.env, self.netfile)

    def _taken(self) -> str:
        """Why the console's one file is not this interface's to write or remove: it is another interface's.
        Writing it for this interface would take that interface's settings away at the reload."""
        ours = _read_text(self.env, NETWORKD_FILE)
        names = _match_names(ours or "")
        if ours is None or names == {self.iface}:
            return ""
        other = ", ".join(sorted(n for n in names - {self.iface} if _IFACE_RE.fullmatch(n))[:3]) or "another interface"
        return REASON_NETWORKD_OTHER_IFACE.format(file=NETWORKD_FILE, other=other)

    def problem(self) -> str:
        text = self._source()
        if text is None:
            return f"{self.netfile} could not be read"
        name = posixpath.basename(self.netfile)
        for folder in NETWORKD_DIRS:
            dropins = _host_path(self.env, f"{folder}/{name}.d")
            if dropins.is_dir() and any(p.name.endswith(".conf") for p in dropins.iterdir()):
                return REASON_HAS.format(file=self.netfile, thing=f"drop-in files in {folder}/{name}.d")
        reason = read_network_file(text, self.iface)[1]
        if reason:
            return REASON_UNSUPPORTED.format(file=self.netfile, setting=reason)
        if _host_path(self.env, NETWORKD_FILE).is_symlink():
            return REASON_HAS.format(file="/etc/systemd/network", thing=f"a symbolic link named {posixpath.basename(NETWORKD_FILE)}")
        taken = self._taken()
        if taken:
            return taken
        # Boot condition, checked before anything is changed. netplan's generator link pulls networkd in at boot.
        enabled = self.run.run(["systemctl", "is-enabled", "systemd-networkd.service"], 5).rc == 0
        if not enabled and not os.path.lexists(_host_path(self.env, NETWORKD_GENERATOR_LINK)):
            return REASON_NETWORKD_NOT_ENABLED
        return ""

    def saved(self) -> NetRequest | None:
        text = self._source()
        return read_network_file(text, self.iface)[0] if text is not None else None

    def same(self, want: NetRequest, saved: NetRequest | None) -> bool:
        return _same_config(want, saved)

    def plan(self, want: NetRequest) -> list[str]:
        return [
            f"would write {NETWORKD_FILE} (derived from {self.netfile})",
            "would run: networkctl reload",
            f"would run: networkctl reconfigure {self.iface}",
        ]

    def unwritable(self, want: NetRequest) -> tuple[str, str] | None:
        return None  # the file is written before any command runs

    def snapshot(self) -> _Snapshot:
        return _Snapshot([_snapshot_file(self.env, NETWORKD_FILE)], {"network_file": self.netfile})

    def _reload(self, steps: list[str]) -> str:
        for argv in (["networkctl", "reload"], ["networkctl", "reconfigure", self.iface]):
            result = _step_run(self.env, argv, 15, steps)
            if result.rc != 0:
                return _last_line(result) or f"{' '.join(argv)} failed with exit status {result.rc}"
        return ""

    def apply(self, want: NetRequest, snap: _Snapshot, steps: list[str], notes: list[str]) -> str:
        text = derive_network_file(self._source(), self.netfile, self.iface, want)
        # surrogateescape: a byte of the source file that is not UTF-8 (in a comment, say) goes back out as it came in
        _write_box_file(self.env, NETWORKD_FILE, text.encode("utf-8", "surrogateescape"), mode=0o644, keep_owner=False)
        steps.append(f"wrote {NETWORKD_FILE} (derived from {self.netfile})")
        cause = self._reload(steps)
        if cause:
            return cause
        elsewhere = waiting = 0
        for _ in range(45):
            self.refresh()
            if self.netfile == NETWORKD_FILE and self.admin == "configured":
                return ""
            # Another file named a few times in a row is the answer; one early reading may still be the old state.
            elsewhere = elsewhere + 1 if self.netfile and self.netfile != NETWORKD_FILE else 0
            if elsewhere >= 5:
                return f"systemd-networkd applies {self.netfile} to {self.iface}, not the console's file"
            # networkd keeps a link in "configuring" for as long as a protocol copied from the source file (IPv6
            # router advertisements, DHCPv6) gets no answer. The static IPv4 settings are in force all the same,
            # so five readings in a row with the address and route in the kernel end the wait; the hard checks
            # of the transaction still decide.
            static_live = (
                want.mode == "static" and self.netfile == NETWORKD_FILE and self.admin == "configuring"
                and _kernel_agrees(_kernel(self.env, self.iface), want, None)[0]
            )
            waiting = waiting + 1 if static_live else 0
            if waiting >= 5:
                steps.append(f"systemd-networkd still reports {self.iface} as configuring; the kernel has the address and route")
                return ""
            self.run.sleep(1.0)
        if want.mode == "dhcp" and self.netfile == NETWORKD_FILE:
            return f"no DHCP lease within 45 s (systemd-networkd reports {self.iface} as {self.admin or 'unknown'})"
        return f"systemd-networkd did not finish configuring {self.iface} within 45 s (state {self.admin or 'unknown'})"

    def evidence(self) -> str:
        if self.netfile != NETWORKD_FILE:
            return f"systemd-networkd applies {self.netfile or 'no file'} to {self.iface}, not the console's file"
        return ""

    def left_over(self) -> str:
        return ""

    def warnings(self, want: NetRequest) -> list[str]:
        found: list[str] = []
        if want.mode == "static" and want.dns and not _unit_active(self.env, "systemd-resolved.service"):
            found.append(WARN_RESOLVED_OFF)
        if _no_dns_behind_stub(self.env, want, self.saved()):
            # The IPv4 DNS= lines are gone; a server is left only when a line copied from the source names one.
            pairs = [p for name, lines in _sections(self._source() or "") if name == "Network" for p in map(_key_value, lines) if p]
            if not any(key == "DNS" and value for key, value in pairs):
                found.append(WARN_NO_DNS)
        return found

    def undo_problem(self, snap: _Snapshot) -> str:
        if [f.path for f in snap.files] != [NETWORKD_FILE]:
            return "the backup does not hold the console's networkd file"
        if not self.active:
            return "systemd-networkd is not running"
        return self._taken()

    def undo(self, snap: _Snapshot, steps: list[str]) -> None:
        _restore_files(self.env, snap, steps)
        self._reload(steps)


# ---------------------------------------------------------------------------
# NetworkManager back end: nmcli connection modify, then connection up
# ---------------------------------------------------------------------------

def nm_modify_args(uuid: str, method: str, addresses: str, gateway: str, dns: str) -> list[str]:
    """The one `nmcli connection modify` command; the DNS list is a single argument, empty values clear a property."""
    return [
        "nmcli", "connection", "modify", "uuid", uuid,
        "ipv4.method", method, "ipv4.addresses", addresses, "ipv4.gateway", gateway, "ipv4.dns", dns,
    ]


def nm_request_args(uuid: str, request: NetRequest) -> list[str]:
    """`nmcli connection modify` for a request. DHCP needs the three empty values: with "ipv4.method auto" alone
    the static address stays in the profile."""
    if request.mode == "static":
        return nm_modify_args(uuid, "manual", request.address, request.gateway, " ".join(request.dns))
    return nm_modify_args(uuid, "auto", "", "", "")


def _tokens(value: str) -> list[str]:
    return [tok for tok in re.split(r"[,\s]+", value.strip()) if tok]


class _NetworkManager:
    key = "networkmanager"
    manager = MANAGER_NAMES[key]

    def __init__(self, env: NetEnv, iface: str) -> None:
        self.env, self.iface, self.run = env, iface, _runner(env)
        self.state, self.uuid = "", ""
        self._cached: list[str] | None = None
        if self.run.which("nmcli"):
            shown = self.run.run(["nmcli", "-t", "-f", "GENERAL.STATE,GENERAL.CON-UUID", "device", "show", iface], 10)
            if shown.rc == 0:  # exit 8: the daemon is not running, exit 10: it does not know the device
                for line in shown.out.splitlines():
                    key, _, value = line.partition(":")
                    if key == "GENERAL.STATE":
                        self.state = value.strip()
                    elif key == "GENERAL.CON-UUID" and re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z-]*", value.strip()):
                        self.uuid = value.strip()

    def fresh(self) -> "_NetworkManager":
        return _NetworkManager(self.env, self.iface)

    def claims(self) -> bool:
        return bool(self.state) and not self.state.startswith("10 ") and "externally" not in self.state

    def _values(self) -> list[str] | None:
        """ipv4.method, ipv4.addresses, ipv4.gateway and ipv4.dns of the active profile, one value per line."""
        if self._cached is None and self.uuid:
            fields = "ipv4.method,ipv4.addresses,ipv4.gateway,ipv4.dns"
            shown = self.run.run(["nmcli", "-g", fields, "connection", "show", "uuid", self.uuid], 10)
            if shown.rc == 0:
                self._cached = [v.strip() for v in (shown.out.splitlines() + ["", "", "", ""])[:4]]
        return self._cached

    def profile_file(self, uuid: str = "") -> str:
        """The file NetworkManager keeps the profile in (/etc/... when saved, /run/... when only in memory)."""
        listed = self.run.run(["nmcli", "-t", "-f", "UUID,FILENAME", "connection", "show"], 10)
        for line in listed.out.splitlines() if listed.rc == 0 else []:
            found, _, name = line.partition(":")
            if found == (uuid or self.uuid):
                return name.replace("\\:", ":").replace("\\\\", "\\")
        return ""

    def problem(self) -> str:
        if not self.uuid:
            # NetworkManager takes the profile off a wired interface when the cable is pulled: say that first.
            wired = not _host_path(self.env, f"/sys/class/net/{self.iface}/wireless").exists()
            if wired and _no_link(self.env, self.iface):
                return REASON_NO_LINK.format(iface=self.iface)
            return REASON_NM_NO_PROFILE.format(iface=self.iface)
        if posixpath.basename(self.profile_file()).startswith("netplan-"):
            return REASON_NM_NETPLAN.format(iface=self.iface)
        profile = f"the NetworkManager profile for {self.iface}"
        values = self._values()
        if values is None:
            return f"{profile} could not be read"
        method, addresses = values[0], _tokens(values[1])
        if method not in ("auto", "manual"):
            return REASON_UNSUPPORTED.format(file=profile, setting=f"ipv4.method {method or 'to nothing'}")
        if len(addresses) > 1:
            return REASON_UNSUPPORTED.format(file=profile, setting=f"{len(addresses)} IPv4 addresses")
        if method == "auto" and addresses:
            return REASON_UNSUPPORTED.format(file=profile, setting="DHCP and a static IPv4 address together")
        if method == "manual" and self.saved() is None:
            return REASON_UNSUPPORTED.format(file=profile, setting=f"ipv4.addresses {values[1] or 'to nothing'}")
        # Boot conditions, checked before anything is changed.
        if self.run.run(["systemctl", "is-enabled", "NetworkManager.service"], 5).rc != 0:
            return REASON_NM_NOT_ENABLED
        auto = self.run.run(["nmcli", "-g", "connection.autoconnect", "connection", "show", "uuid", self.uuid], 10)
        if auto.rc != 0 or auto.out.strip() != "yes":
            return REASON_NM_NO_AUTOCONNECT.format(iface=self.iface)
        return ""

    def saved(self) -> NetRequest | None:
        values = self._values()
        if values is None:
            return None
        method, addresses, gateway, dns = values[0], _tokens(values[1]), values[2], _tokens(values[3])
        if method == "auto" and not addresses:
            return NetRequest(self.iface, "dhcp")
        if method != "manual" or len(addresses) != 1:
            return None
        try:
            address = str(ipaddress.IPv4Interface(addresses[0]))
            gateway = str(ipaddress.IPv4Address(gateway)) if gateway else ""
        except ValueError:
            return None
        return NetRequest(self.iface, "static", address, gateway, tuple(d for d in dns if _is_ipv4(d)))

    def same(self, want: NetRequest, saved: NetRequest | None) -> bool:
        return _same_config(want, saved)

    def _up_args(self, uuid: str) -> list[str]:
        return ["nmcli", "--wait", "60", "connection", "up", "uuid", uuid, "ifname", self.iface]

    def plan(self, want: NetRequest) -> list[str]:
        return [f"would run: {shlex.join(nm_request_args(self.uuid, want))}", f"would run: {shlex.join(self._up_args(self.uuid))}"]

    def unwritable(self, want: NetRequest) -> tuple[str, str] | None:
        return None  # NetworkManager keeps the profile; the console writes no file

    def snapshot(self) -> _Snapshot:
        values = self._values() or ["", "", "", ""]
        return _Snapshot([], {
            "uuid": self.uuid,
            "method": values[0],
            "addresses": values[1],
            "gateway": values[2],
            "dns": values[3],
            "filename": self.profile_file(),
        })

    def _modify_and_up(self, argv: list[str], uuid: str, steps: list[str]) -> str:
        modified = _step_run(self.env, argv, 15, steps)
        if modified.rc != 0:  # 2 invalid input, 8 daemon not running, 10 no such profile
            return _last_line(modified) or f"nmcli connection modify failed with exit status {modified.rc}"
        raised = _step_run(self.env, self._up_args(uuid), 75, steps)
        if raised.rc != 0:  # 4 activation failed, 3 timeout
            return _last_line(raised) or f"nmcli connection up failed with exit status {raised.rc}"
        return ""

    def apply(self, want: NetRequest, snap: _Snapshot, steps: list[str], notes: list[str]) -> str:
        return self._modify_and_up(nm_request_args(self.uuid, want), self.uuid, steps)

    def evidence(self) -> str:
        name = self.profile_file()
        if name.startswith("/etc/"):
            return ""
        return f"NetworkManager did not save the profile to disk ({name or 'no file'})"

    def left_over(self) -> str:
        return ""

    def warnings(self, want: NetRequest) -> list[str]:
        # An empty ipv4.dns clears the servers of the profile; behind a stub resolver nothing else would show it.
        return [WARN_NO_DNS] if _no_dns_behind_stub(self.env, want, self.saved()) else []

    def undo_problem(self, snap: _Snapshot) -> str:
        values = snap.values
        addresses, gateway = _tokens(values.get("addresses", "")), values.get("gateway", "")
        try:
            for token in addresses:
                ipaddress.IPv4Interface(token)
            for token in ([gateway] if gateway else []) + _tokens(values.get("dns", "")):
                ipaddress.IPv4Address(token)
            shaped = values.get("method") in ("auto", "manual") and len(addresses) == (1 if values["method"] == "manual" else 0)
        except ValueError:
            shaped = False
        if snap.files or not shaped:
            return "the backup does not hold a NetworkManager profile this console can put back"
        if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z-]*", values.get("uuid", "")):
            return "the backup does not name a NetworkManager profile"
        if self.uuid and self.uuid != values["uuid"]:  # no active profile at all is the case a revert is for
            return REASON_PROFILE_CHANGED.format(iface=self.iface)
        return ""

    def undo(self, snap: _Snapshot, steps: list[str]) -> None:
        values = snap.values
        argv = nm_modify_args(
            values.get("uuid", ""),
            values.get("method", ""),
            ",".join(_tokens(values.get("addresses", ""))),
            values.get("gateway", ""),
            " ".join(_tokens(values.get("dns", ""))),
        )
        self._modify_and_up(argv, values.get("uuid", ""), steps)


# ---------------------------------------------------------------------------
# ifupdown back end: rewrite the one stanza in place, between ifdown and ifup
# ---------------------------------------------------------------------------

_IFUPDOWN_TOP = ("iface", "mapping", "auto", "source", "source-directory", "rename", "no-auto-down", "no-scripts")
_IFUPDOWN_ADDRESSING = ("address", "netmask", "broadcast", "gateway", "pointopoint")
_IFUPDOWN_DNS = ("dns-nameservers", "dns-nameserver")
_IFUPDOWN_TOPOLOGY = (
    "vlan-raw-device", "vlan_raw_device", "bridge_ports", "bridge-ports", "bond-slaves", "bond_slaves", "slaves",
    "bond-master", "bond_master",
)
_DHCP_CLIENTS = ("dhcpcd", "dhclient", "udhcpc")
_RESOLV_MARK = "# nameserver lines below were set by the Keystone appliance console (tty1 > Network)"


def _is_top(line: str) -> bool:
    words = line.split()
    return bool(words) and not words[0].startswith("#") and (words[0] in _IFUPDOWN_TOP or words[0].startswith("allow-"))


@dataclass
class _Stanza:
    path: str  # the file that holds it
    start: int  # index of the "iface" line
    end: int  # index after its last line
    name: str
    family: str
    method: str
    extra: tuple[str, ...]  # words after the method ("inherits ...")
    options: list[tuple[str, str]]


def _parse_stanzas(path: str, lines: list[str]) -> list[_Stanza]:
    out: list[_Stanza] = []
    index = 0
    while index < len(lines):
        words = lines[index].split()
        if len(words) < 2 or words[0] != "iface":
            index += 1
            continue
        end = index + 1
        while end < len(lines) and not _is_top(lines[end]):
            end += 1
        options: list[tuple[str, str]] = []
        for body in lines[index + 1:end]:
            parts = body.split(None, 1)
            if parts and not parts[0].startswith("#"):
                options.append((parts[0], parts[1].strip() if len(parts) > 1 else ""))
        family = words[2] if len(words) > 2 else ""
        method = words[3] if len(words) > 3 else ""
        out.append(_Stanza(path, index, end, words[1], family, method, tuple(words[4:]), options))
        index = end
    return out


def _rewrite_stanza(lines: list[str], stanza: _Stanza, request: NetRequest) -> list[str]:
    """The lines of a file with one stanza changed to the request; every other line is the same object as before.
    A new address, gateway or DNS line takes the place of the old one, so the same request gives the same bytes."""
    header = lines[stanza.start]
    bare = header.rstrip("\r\n")
    eol = header[len(bare):] or "\n"
    match = re.match(r"(\s*iface\s+\S+\s+inet\s+)(\S+)(.*)$", bare)
    if match is None:
        raise ValueError(f"not an 'iface ... inet' line: {bare!r}")
    body = lines[stanza.start + 1:stanza.end]
    # A static request without DNS servers keeps the ones the stanza already names.
    drop_dns = request.mode == "dhcp" or bool(request.dns)
    indent: str | None = None
    other_dns: list[str] = []  # servers that are not IPv4 are not the console's to remove
    for line in body:
        parts = line.split(None, 1)
        if not parts or parts[0].startswith("#"):
            continue
        if indent is None:
            indent = line[: len(line) - len(line.lstrip(" \t"))]
        if parts[0] in _IFUPDOWN_DNS and len(parts) > 1:
            other_dns += [tok for tok in parts[1].split() if not _is_ipv4(tok)]
    indent = "\t" if indent is None else indent
    new: dict[str, str] = {}
    if request.mode == "static":
        new["address"] = f"{indent}address {request.address}{eol}"
        new["gateway"] = f"{indent}gateway {request.gateway}{eol}"
        if request.dns:
            new["dns"] = f"{indent}dns-nameservers {' '.join([*request.dns, *other_dns])}{eol}"
    kept: list[str] = []
    where: dict[str, int] = {}
    for line in body:
        parts = line.split(None, 1)
        key = parts[0] if parts and not parts[0].startswith("#") else ""
        if key in _IFUPDOWN_ADDRESSING or (key in _IFUPDOWN_DNS and drop_dns):
            slot = "dns" if key in _IFUPDOWN_DNS else key
            if slot in new and slot not in where:
                where[slot] = len(kept)
                kept.append(new[slot])
            continue
        kept.append(line)
    position = 0  # a line that had no predecessor goes after the one before it, or to the top of the stanza
    for slot in ("address", "gateway", "dns"):
        if slot not in new:
            continue
        if slot not in where:
            kept.insert(position, new[slot])
            where = {name: index + (index >= position) for name, index in where.items()}
            where[slot] = position
        position = where[slot] + 1
    return lines[: stanza.start] + [match.group(1) + request.mode + match.group(3) + eol] + kept + lines[stanza.end:]


def rewrite_interfaces_stanza(text: str, iface: str, request: NetRequest) -> str:
    """An interfaces file with its one 'iface IFACE inet ...' stanza set to the request and every other byte kept.
    A second stanza is never added, because ifupdown would apply both."""
    lines = _split_lines(text)
    mine = [s for s in _parse_stanzas("", lines) if s.name == iface and s.family == "inet"]
    if len(mine) != 1:
        raise ValueError(f"expected one 'iface {iface} inet' stanza, found {len(mine)}")
    return "".join(_rewrite_stanza(lines, mine[0], request))


def _resolv_servers(text: str) -> tuple[str, ...]:
    words = (ln.split() for ln in text.splitlines())
    return tuple(w[1] for w in words if len(w) >= 2 and w[0] == "nameserver" and _is_ipv4(w[1]))


def rewrite_resolv_conf(text: str, servers: tuple[str, ...]) -> str:
    """A resolv.conf with its IPv4 nameserver lines replaced by the given servers; every other line is kept."""
    out: list[str] = []
    position: int | None = None
    for line in _split_lines(text):
        words = line.split()
        if len(words) >= 2 and words[0] == "nameserver" and _is_ipv4(words[1]):
            position = len(out) if position is None else position
            continue
        if line.strip() == _RESOLV_MARK:
            position = len(out) if position is None else position
            continue
        out.append(line)
    if out and not out[-1].endswith("\n"):
        out[-1] += "\n"
    block = [_RESOLV_MARK + "\n", *[f"nameserver {server}\n" for server in servers]] if servers else []
    position = len(out) if position is None else position
    return "".join(out[:position] + block + out[position:])


def _dhcp_client_on(env: NetEnv, iface: str) -> str:
    """'name (pid N)' of a DHCPv4 client process that names the interface, or ''."""
    proc = _host_path(env, "/proc")
    try:
        pids = sorted((p for p in os.listdir(proc) if p.isdigit()), key=int)
    except OSError:
        return ""
    for pid in pids:
        try:
            with open(proc / pid / "cmdline", "rb") as handle:
                raw = handle.read(4096)
        except OSError:
            continue
        words = [w for w in re.split(r"[\0\s]+", raw.decode("utf-8", "replace")) if w]
        name = posixpath.basename(words[0]).rstrip(":") if words else ""
        if not name.startswith(_DHCP_CLIENTS) or iface not in words[1:]:
            continue
        if "-6" in words or ("[ip6]" in words and "[ip4]" not in words):
            continue  # a DHCPv6 client of the inet6 stanza: not a left-over of the IPv4 settings
        return f"{name} (pid {pid})"
    return ""


class _Interfaces:
    """/etc/network/interfaces and every file it includes, as lines that join back to the same bytes."""

    def __init__(self, env: NetEnv) -> None:
        self.env = env
        self.lines: dict[str, list[str]] = {}
        self.linked: set[str] = set()  # files reached through a symbolic link
        self._load(INTERFACES_FILE, 0)
        self.stanzas = [s for path, lines in self.lines.items() for s in _parse_stanzas(path, lines)]

    def _load(self, path: str, depth: int) -> None:
        path = _abs(path)
        if path in self.lines or depth > 5:
            return
        text = _read_text(self.env, path)
        if text is None:
            return
        if _host_path(self.env, path).is_symlink():
            self.linked.add(path)
        lines = _split_lines(text)
        self.lines[path] = lines
        for line in lines:
            words = line.split()
            if len(words) >= 2 and words[0] == "source":
                for found in self._glob(self._absolute(words[1], path)):
                    self._load(found, depth + 1)
            elif len(words) >= 2 and words[0] == "source-directory":
                for found in self._glob(self._absolute(words[1], path) + "/*"):
                    if re.fullmatch(r"[a-zA-Z0-9_-]+", posixpath.basename(found)):
                        self._load(found, depth + 1)

    @staticmethod
    def _absolute(ref: str, including: str) -> str:
        return ref if ref.startswith("/") else posixpath.join(posixpath.dirname(including), ref)

    def _glob(self, pattern: str) -> list[str]:
        base = str(self.env.root_prefix).rstrip("/")
        hits = sorted(glob.glob(glob.escape(base) + _abs(pattern)))
        return [_abs(hit[len(base):]) for hit in hits if not os.path.isdir(hit)]

    def starts_at_boot(self, iface: str) -> bool:
        for lines in self.lines.values():
            for line in lines:
                words = line.split()
                if len(words) >= 2 and words[0] in ("auto", "allow-auto", "allow-hotplug") and iface in words[1:]:
                    return True
        return False


class _Ifupdown:
    key = "ifupdown"
    manager = MANAGER_NAMES[key]

    def __init__(self, env: NetEnv, iface: str) -> None:
        self.env, self.iface, self.run = env, iface, _runner(env)
        self.cfg = _Interfaces(env)
        self.mine = [s for s in self.cfg.stanzas if s.name == iface and s.family == "inet"]

    def fresh(self) -> "_Ifupdown":
        return _Ifupdown(self.env, self.iface)

    def claims(self) -> bool:
        return bool(self.mine) and all(self.run.which(tool) for tool in ("ifup", "ifdown", "ifquery"))

    def problem(self) -> str:
        iface = self.iface
        for path, lines in self.cfg.lines.items():
            for line in lines:
                words = line.split()
                if not words or words[0].startswith("#"):
                    continue
                if line.rstrip("\r\n").endswith("\\"):
                    return REASON_HAS.format(file=path, thing="a line continued with a backslash")
                if words[0] == "mapping" and any(fnmatch.fnmatchcase(iface, pattern) for pattern in words[1:]):
                    return REASON_HAS.format(file=path, thing=f"a mapping stanza that matches {iface}")
                if (words[0] == "auto" or words[0].startswith("allow-")) and any("/" in w or "=" in w for w in words[1:]):
                    return REASON_HAS.format(file=path, thing=f"a pattern in '{line.strip()}'")
        if len(self.mine) != 1:
            return REASON_HAS.format(file=self.mine[0].path, thing=f"{len(self.mine)} 'iface {iface} inet' stanzas")
        stanza = self.mine[0]
        if stanza.path in self.cfg.linked or not stanza.path.startswith("/etc/network/"):
            return f"{stanza.path} is a symbolic link or outside /etc/network, which this console does not rewrite"
        if stanza.extra:
            return REASON_UNSUPPORTED.format(file=stanza.path, setting=f"'{' '.join(stanza.extra)}' on the iface {iface} line")
        if stanza.method not in ("dhcp", "static"):
            return REASON_UNSUPPORTED.format(file=stanza.path, setting=f"'iface {iface} inet {stanza.method}'")
        keys = [key for key, _ in stanza.options]
        for key in _IFUPDOWN_TOPOLOGY:
            if key in keys:
                return REASON_UNSUPPORTED.format(file=stanza.path, setting=f"{key} for {iface}")
        if keys.count("address") > 1:
            return REASON_UNSUPPORTED.format(file=stanza.path, setting=f"more than one address for {iface}")
        if stanza.method == "static" and self._static(stanza) is None:
            return REASON_UNSUPPORTED.format(file=stanza.path, setting=f"an address for {iface} that this console cannot read")
        for other in self.cfg.stanzas:
            if other.name == iface:
                continue
            if other.name.startswith((iface + ".", iface + ":")):
                return REASON_HAS.format(file=other.path, thing=f"a stanza for {other.name} on top of {iface}")
            if "inherits" in other.extra and iface in other.extra:
                return REASON_HAS.format(file=other.path, thing=f"a stanza for {other.name} that inherits from {iface}")
            for key, value in other.options:
                if key in _IFUPDOWN_TOPOLOGY and iface in value.split():
                    return REASON_UNSUPPORTED.format(file=other.path, setting=f"{key} {iface} for {other.name}")
        if not self.cfg.starts_at_boot(iface):
            return REASON_NO_AUTO.format(iface=iface)
        # A DHCP client started inside keystone-tty1.service would be killed at the next console restart.
        if not self.run.which("systemd-run"):
            return REASON_NO_SYSTEMD_RUN
        return ""

    def _resolv_is_plain(self) -> bool:
        try:
            return stat.S_ISREG(os.lstat(_host_path(self.env, RESOLV_CONF)).st_mode)
        except OSError:
            return False

    def _static(self, stanza: _Stanza) -> NetRequest | None:
        options: dict[str, str] = {}
        for key, value in stanza.options:
            options.setdefault(key, value)
        address, netmask = options.get("address", ""), options.get("netmask", "")
        try:
            if "/" in address:
                interface = ipaddress.IPv4Interface(address)
            elif netmask:
                interface = ipaddress.IPv4Interface(f"{address}/{netmask}")
            else:
                return None
            gateway = str(ipaddress.IPv4Address(options["gateway"])) if options.get("gateway") else ""
        except ValueError:
            return None
        dns = tuple(tok for key, value in stanza.options if key in _IFUPDOWN_DNS for tok in value.split() if _is_ipv4(tok))
        if not dns and self._resolv_is_plain():
            dns = _resolv_servers(_read_text(self.env, RESOLV_CONF) or "")
        return NetRequest(self.iface, "static", str(interface), gateway, dns)

    def saved(self) -> NetRequest | None:
        if len(self.mine) != 1:
            return None
        stanza = self.mine[0]
        if stanza.method == "dhcp":
            return NetRequest(self.iface, "dhcp")
        return self._static(stanza) if stanza.method == "static" else None

    def same(self, want: NetRequest, saved: NetRequest | None) -> bool:
        """A static request without DNS servers keeps the ones in use, so it matches whatever is saved for them."""
        if saved is None or want.mode != saved.mode:
            return False
        if want.mode == "dhcp":
            return True
        return (want.address, want.gateway) == (saved.address, saved.gateway) and (not want.dns or want.dns == saved.dns)

    def _scoped(self, *argv: str) -> list[str]:
        return ["systemd-run", "--scope", "--quiet", "--collect", "--", *argv]

    def _writes_resolv_conf(self) -> bool:
        return self._resolv_is_plain() and not self.run.which("resolvconf")

    def plan(self, want: NetRequest) -> list[str]:
        stanza = self.mine[0]
        steps = [
            f"would run: {shlex.join(self._scoped('ifdown', '--force', self.iface))}",
            f"would rewrite the 'iface {self.iface} inet' stanza in {stanza.path}",
        ]
        if want.mode == "static" and self._writes_resolv_conf():
            steps.append(f"would rewrite the nameserver lines of {RESOLV_CONF}")
        return steps + [f"would run: ifquery {self.iface}", f"would run: {shlex.join(self._scoped('ifup', self.iface))}"]

    def _rewritten(self, want: NetRequest) -> str | None:
        """The stanza's file with the stanza set to the request; None when the file already reads so."""
        stanza = self.mine[0]
        lines = self.cfg.lines[stanza.path]
        text = "".join(_rewrite_stanza(lines, stanza, want))
        return None if text == "".join(lines) else text

    def unwritable(self, want: NetRequest) -> tuple[str, str] | None:
        """(file, the system's reason) when the stanza has to be rewritten and its file cannot be replaced. Asked
        before ifdown: the file is written while the interface is down, and an undo then costs a second bounce."""
        stanza = self.mine[0]
        try:
            if self._rewritten(want) is None:
                return None
        except Exception:  # a stanza that cannot be rewritten is apply()'s to report, as before
            return None
        error = _cannot_replace(_host_path(self.env, stanza.path))
        return (stanza.path, error) if error else None

    def snapshot(self) -> _Snapshot:
        files = [_snapshot_file(self.env, self.mine[0].path, guard=True)]
        if not _host_path(self.env, RESOLV_CONF).is_symlink():
            files.append(_snapshot_file(self.env, RESOLV_CONF))
        return _Snapshot(files, {})

    def apply(self, want: NetRequest, snap: _Snapshot, steps: list[str], notes: list[str]) -> str:
        stanza = self.mine[0]
        before = next((f.data for f in snap.files if f.path == RESOLV_CONF), None)
        servers_before = _resolv_servers((before or b"").decode("utf-8", "replace"))
        # (a) The old stanza is still on disk, so the old method's own down commands stop the old DHCP client.
        #     ifdown ignores failing commands: its exit status is recorded and not trusted.
        _step_run(self.env, self._scoped("ifdown", "--force", self.iface), 45, steps)
        # (b) The one stanza, in the file where it lives; mode and owner are kept.
        text = self._rewritten(want)
        if text is not None:  # the same settings again (saved but not live) leave the file alone
            _write_box_file(self.env, stanza.path, text.encode("utf-8", "surrogateescape"))
            steps.append(f"wrote {stanza.path} (the 'iface {self.iface} inet' stanza)")
        # (c) Nobody manages a plain /etc/resolv.conf on Debian; the installer writes it by hand, and so does this.
        kept_dns = any(key in _IFUPDOWN_DNS for key, _ in stanza.options)
        if want.mode == "static" and self._writes_resolv_conf():
            servers = tuple(want.dns) or servers_before
            current = _read_text(self.env, RESOLV_CONF) or ""
            if servers and _resolv_servers(current) != servers:
                _write_box_file(self.env, RESOLV_CONF, rewrite_resolv_conf(current, servers).encode("utf-8", "surrogateescape"))
                steps.append(f"wrote {RESOLV_CONF} (nameserver lines)")
            kept_dns = kept_dns or bool(servers)
        if want.mode == "static" and not want.dns and kept_dns:
            notes.append(WARN_DNS_KEPT)
        # (d) and (e)
        query = _step_run(self.env, ["ifquery", self.iface], 10, steps)
        if query.rc != 0:
            return _last_line(query) or f"ifquery does not accept the new settings for {self.iface}"
        raised = _step_run(self.env, self._scoped("ifup", self.iface), 90, steps)
        if raised.rc != 0:
            return _last_line(raised) or f"ifup {self.iface} failed with exit status {raised.rc}"
        return ""

    def evidence(self) -> str:
        return "" if self.cfg.starts_at_boot(self.iface) else REASON_NO_AUTO.format(iface=self.iface)

    def left_over(self) -> str:
        """After a static apply no DHCP client may still be running on the interface."""
        found = _dhcp_client_on(self.env, self.iface)
        return f"a DHCP client is still running on {self.iface}: {found}" if found else ""

    def warnings(self, want: NetRequest) -> list[str]:
        # No dns-nameservers line was given or kept, and /etc/resolv.conf is somebody else's stub.
        return [WARN_NO_DNS] if _no_dns_behind_stub(self.env, want, self.saved()) else []

    def undo_problem(self, snap: _Snapshot) -> str:
        stanza_files = [f for f in snap.files if f.path != RESOLV_CONF]
        known = len(stanza_files) == 1 and stanza_files[0].data is not None and stanza_files[0].path in self.cfg.lines
        if not known or len(snap.files) > 2:  # the one file the stanza lives in, and resolv.conf at most
            return "the backup does not hold an ifupdown configuration this console can put back"
        missing = [tool for tool in ("ifup", "ifdown", "systemd-run") if not self.run.which(tool)]
        return f"{missing[0]} is not installed" if missing else ""

    def undo(self, snap: _Snapshot, steps: list[str]) -> None:
        # The stanza on disk now is the one that was brought up, so its own down commands run.
        _step_run(self.env, self._scoped("ifdown", "--force", self.iface), 45, steps)
        try:
            _restore_files(self.env, snap, steps)
        finally:  # whatever could not be put back, the interface is not left down
            _step_run(self.env, self._scoped("ifup", self.iface), 90, steps)


# ---------------------------------------------------------------------------
# Read-only probe: who configures the interface
# ---------------------------------------------------------------------------

class _Found(NamedTuple):
    probe: NetProbe
    backend: Any  # the owner's back end, or None when there is no single owner
    kernel: _Kernel


def _device_kind(env: NetEnv, iface: str) -> str:
    """'bridge', 'bond', ... for a device the console does not drive; '' for a plain wired or Wi-Fi interface."""
    base = _host_path(env, f"/sys/class/net/{iface}")
    if (base / "bridge").is_dir():
        return "bridge"
    if (base / "bonding").is_dir():
        return "bond"
    if os.path.lexists(base / "master"):
        return "port of a bridge or bond"
    try:
        text = (base / "uevent").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    for line in text.splitlines():
        if line.startswith("DEVTYPE="):
            kind = line.split("=", 1)[1].strip()
            return "" if kind in ("", "wlan") else f"{kind} device"
    return ""


def _foreign_managers(env: NetEnv, iface: str, wireless: bool) -> list[str]:
    """Managers that configure addresses but that this console cannot drive."""
    found: list[str] = []
    if not _runner(env).which("systemctl"):
        return found
    for unit in ("dhcpcd.service", f"dhcpcd@{iface}.service", "connman.service"):
        if _unit_active(env, unit):
            found.append(unit)
    if wireless:
        pairs = filter(None, map(_key_value, (_read_text(env, "/etc/iwd/main.conf") or "").splitlines()))
        if any(key == "EnableNetworkConfiguration" and value.lower() in _TRUE for key, value in pairs):
            if _unit_active(env, "iwd.service"):
                found.append("iwd (EnableNetworkConfiguration=true)")
    return found


def _inspect(env: NetEnv, iface: str) -> _Found:
    """Decide the owner of an interface. Queries only: nothing here changes the box."""
    iface = str(iface or "").strip()
    kernel = _NO_KERNEL

    def answer(manager: str = "", reason: str = "", saved: NetRequest | None = None, backend: Any = None) -> _Found:
        key = backend.key if backend is not None else ""
        gateway = kernel.gateways[0] if kernel.gateways else ""
        return _Found(NetProbe(manager, reason, saved, _addresses(kernel), gateway, iface, key), backend, kernel)

    if not iface:
        return answer(reason="no network interface was chosen")
    if not _IFACE_RE.fullmatch(iface):
        return answer(reason=f"{_quoted(iface)} is not a network interface name")
    sysfs = _host_path(env, f"/sys/class/net/{iface}")
    if not sysfs.exists():
        return answer(reason=REASON_NO_IFACE.format(iface=iface))
    kernel = _kernel(env, iface)
    kind = _device_kind(env, iface)
    if kind:
        return answer(reason=REASON_DEVICE_KIND.format(iface=iface, kind=kind))
    wireless = (sysfs / "wireless").exists()
    claimants = [b for b in (_NetworkManager(env, iface), _Networkd(env, iface), _Ifupdown(env, iface)) if b.claims()]
    names = [b.manager for b in claimants] + _foreign_managers(env, iface, wireless)
    if len(names) > len(claimants):  # a manager this console cannot drive is at work
        if len(names) > 1:
            return answer(reason=REASON_TWO_MANAGERS.format(managers=" and ".join(names), iface=iface))
        return answer(reason=REASON_FOREIGN.format(iface=iface, manager=names[0]))
    if _runner(env).which("ifreload"):
        return answer(reason=REASON_IFUPDOWN2)
    if len(claimants) > 1:
        return answer(reason=REASON_TWO_MANAGERS.format(managers=" and ".join(names), iface=iface))
    if not claimants:  # the first version never adopts an interface nobody configures
        if kernel.addrs:
            return answer(reason=REASON_UNKNOWN_MANAGER.format(iface=iface, address=kernel.addrs[0][0]))
        return answer(reason=REASON_NOT_CONFIGURED.format(iface=iface))
    owner = claimants[0]
    if owner.key == "ifupdown" and wireless:  # association after ifup is asynchronous
        return answer(owner.manager, REASON_WIFI_IFUPDOWN.format(iface=iface), owner.saved(), owner)
    return answer(owner.manager, owner.problem(), owner.saved(), owner)


def probe_network(env: NetEnv, iface: str) -> NetProbe:
    """Who configures the interface, what that manager has saved and what the kernel shows. Queries only."""
    return _inspect(env, iface).probe


def default_route_iface(env: NetEnv) -> str:
    """The interface that carries the IPv4 default route, or ''."""
    routes = _runner(env).run(["ip", "-j", "-4", "route", "show", "default"], 5)
    try:
        for route in json.loads(routes.out or "[]") if routes.rc == 0 else []:
            if route.get("dev"):
                return str(route["dev"])
    except (ValueError, TypeError, AttributeError, RecursionError):
        pass
    return ""


def network_status_line(env: NetEnv, iface: str = "") -> str:
    """The one line the installer prints last; an empty iface means the default-route interface."""
    iface = str(iface or "").strip() or default_route_iface(env)
    if not iface:
        return MSG_STATUS_NO_ROUTE
    probe = probe_network(env, iface)
    if not probe.drivable:
        return MSG_STATUS_WARNING.format(reason=probe.reason)
    config = "DHCP" if probe.saved and probe.saved.mode == "dhcp" else (probe.saved.address if probe.saved else "no IPv4 settings")
    if probe.backend not in enabled_backends(env):  # the same test as apply_network: no promise that tty1 will not keep
        reason = switched_off_reason(env, probe.backend)
        return MSG_STATUS_OFF.format(iface=iface, manager=probe.manager, config=config, reason=reason)
    return MSG_STATUS_OK.format(iface=iface, manager=probe.manager, config=config)


# ---------------------------------------------------------------------------
# Lock, backups and journal
# ---------------------------------------------------------------------------

class _Lock:
    """Non-blocking flock on /run/keystone-appliance-network.lock. The file is removed again on release, so a
    refused or unchanged result leaves nothing behind."""

    def __init__(self, env: NetEnv) -> None:
        self.path = _host_path(env, LOCK_FILE)
        self.fd: int | None = None
        self.held = False
        self.error = ""
        self.made: list[Path] = []

    def __enter__(self) -> "_Lock":
        try:
            folder = self.path.parent
            while not folder.is_dir():
                self.made.append(folder)
                folder = folder.parent
            for folder in reversed(self.made):
                folder.mkdir()
            for _ in range(5):
                fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    return self
                try:  # the holder before us may have removed the file between our open and our lock
                    current = os.fstat(fd).st_ino == os.stat(self.path).st_ino
                except OSError:
                    current = False
                if current:
                    self.fd, self.held = fd, True
                    return self
                os.close(fd)
        except OSError as exc:
            self.error = f"the lock {LOCK_FILE} could not be taken ({exc.strerror or exc})"
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self.fd is not None:
            try:
                os.unlink(self.path)
            except OSError:
                pass
            os.close(self.fd)
            self.fd, self.held = None, False
        for folder in self.made:
            try:
                folder.rmdir()
            except OSError:
                pass


def _lock_is_held(env: NetEnv) -> bool:
    """True while another process is in the middle of a network change. Read-only."""
    try:
        fd = os.open(_host_path(env, LOCK_FILE), os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


_BACKUP_NAME_RE = re.compile(r"\d{8}T\d{6}Z-[a-z]+(-\d+)?")
_ID_MAX = 0xFFFFFFFE  # the largest user or group id


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _list_backups(env: NetEnv) -> list[tuple[Path, dict[str, Any]]]:
    """Backup folders with their previous.json, newest first."""
    base = Path(env.state_dir) / BACKUP_DIR_NAME
    try:
        names = os.listdir(base)
    except OSError:
        return []
    found: list[tuple[int, str, Path, dict[str, Any]]] = []
    for name in names:
        folder = base / name
        if not _BACKUP_NAME_RE.fullmatch(name) or folder.is_symlink() or not folder.is_dir():
            continue
        meta = _read_json(folder / "previous.json")
        meta = meta if isinstance(meta, dict) else {}
        found.append((meta["seq"] if isinstance(meta.get("seq"), int) else 0, name, folder, meta))
    found.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return [(folder, meta) for _, _, folder, meta in found]


def _write_backup(
    env: NetEnv, backend: Any, want: NetRequest, previous: NetRequest | None, kernel: _Kernel, snap: _Snapshot
) -> tuple[Path, dict[str, Any]]:
    """network-backup/<UTC time>-<manager>/ beside appliance.json: mode 0700, files 0600 (an interfaces file can
    hold a Wi-Fi key). Holds every file the owner will touch and previous.json."""
    base = Path(env.state_dir) / BACKUP_DIR_NAME
    base.mkdir(parents=True, exist_ok=True)
    os.chmod(base, 0o700)
    older = _list_backups(env)
    seq = max((meta["seq"] for _, meta in older if isinstance(meta.get("seq"), int)), default=0) + 1
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder = base / f"{stamp}-{backend.key}"
    count = 1
    while True:
        try:
            folder.mkdir(mode=0o700)
            break
        except FileExistsError:
            count += 1
            folder = base / f"{stamp}-{backend.key}-{count}"
    try:
        (folder / "files").mkdir(mode=0o700)
        listed: list[dict[str, Any]] = []
        for index, saved in enumerate(snap.files):
            stored = None
            if saved.data is not None:
                stored = f"files/{index}"
                _atomic_write(folder / stored, saved.data, mode=0o600, keep_owner=False)
            owner = {"mode": saved.mode, "uid": saved.uid, "gid": saved.gid}
            listed.append({"path": saved.path, "stored": stored, **owner, "guard": saved.guard})
        meta = _backup_record(backend, want, previous, kernel, snap, seq, listed)
        _write_json(folder / "previous.json", meta)
        _sync_dir(base)  # the folder's own name; its content was made durable file by file
    except OSError:
        shutil.rmtree(folder, ignore_errors=True)  # half a backup must not be offered for a revert
        raise
    return folder, meta


def _backup_record(
    backend: Any, want: NetRequest, previous: NetRequest | None, kernel: _Kernel, snap: _Snapshot, seq: int,
    listed: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "version": 1,
        "seq": seq,
        "created": _now(),
        "state": "open",  # open -> applied | rolled-back | broken | reverted
        "iface": want.iface,
        "backend": backend.key,
        "manager": backend.manager,
        "request": want.to_dict(),
        "previous": previous.to_dict() if previous else None,
        "kernel": {"addresses": list(_addresses(kernel)), "gateways": list(kernel.gateways)},
        "files": listed,
        "values": dict(snap.values),
    }


def _close_backup(env: NetEnv, folder: Path, meta: dict[str, Any], state: str) -> None:
    """Record how the change ended and what the touched files look like now; keep the ten newest folders, and
    the one a revert would use however old it is (ten attempts that were undone at once must not push it out)."""
    meta["state"] = state
    meta["finished"] = _now()
    for item in meta.get("files", []):
        item["after"] = _sha256(_read_bytes(env, str(item.get("path"))))
    _write_json(folder / "previous.json", meta)
    revertible = _revertible_backup(env)
    for old, _ in _list_backups(env)[BACKUPS_KEPT:]:
        if revertible is None or old != revertible[0]:
            shutil.rmtree(old, ignore_errors=True)


def _whole(value: Any, top: int) -> int:
    """A whole number of a backup record, 0..top; anything else makes the record unusable."""
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= top:
        raise ValueError("not a number this module wrote")
    return value


def _load_snapshot(folder: Path, meta: dict[str, Any]) -> _Snapshot | None:
    """The snapshot a backup folder holds, or None when any part of its record is not as this module writes it."""
    files: list[_SavedFile] = []
    try:
        listed, values = meta.get("files") or [], meta.get("values") or {}
        if not isinstance(listed, list) or not isinstance(values, dict):
            return None
        for item in listed:
            path, stored = item["path"], item.get("stored")
            if not isinstance(path, str) or _abs(path) != path:
                return None  # only absolute paths in their one spelling: no '..', no doubled slash
            data = None
            if stored is not None:
                kept = folder / "files" / posixpath.basename(str(stored))
                if not stat.S_ISREG(os.lstat(kept).st_mode):
                    return None
                data = kept.read_bytes()
            after = item.get("after") if isinstance(item.get("after"), str) else None
            mode = _whole(item.get("mode", 0o644), 0o7777)
            uid, gid = _whole(item.get("uid", 0), _ID_MAX), _whole(item.get("gid", 0), _ID_MAX)
            files.append(_SavedFile(path, data, mode, uid, gid, item.get("guard") is True, after))
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in values.items()):
            return None
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None
    return _Snapshot(files, dict(values))


def _revertible_backup(env: NetEnv) -> tuple[Path, dict[str, Any]] | None:
    """The newest backup whose change took effect, or was interrupted or left unconfirmed, and was not reverted."""
    for folder, meta in _list_backups(env):
        state = meta.get("state")
        if state in ("applied", "open", "broken"):
            return folder, meta
        if state == "reverted":
            return None  # the last change was already put back; older ones are not offered
        # "rolled-back": that attempt was undone at once. Anything else: a folder without a readable record.
    return None


def revert_available(env: NetEnv) -> bool:
    """True when [ Revert Last Network Change ] has something to put back. Read-only."""
    return _revertible_backup(env) is not None


def _journal_path(env: NetEnv) -> Path:
    return Path(env.state_dir) / JOURNAL_FILE_NAME


def _open_journal(
    env: NetEnv, op: str, backend: Any, target: NetRequest | None, previous: NetRequest | None, folder: Path
) -> dict[str, Any]:
    """Write the journal as in-progress. This happens before the first changing command of an apply or a revert."""
    journal = {
        "version": 1,
        "state": "in-progress",
        "op": op,
        "started": _now(),
        "pid": os.getpid(),
        "iface": backend.iface,
        "backend": backend.key,
        "manager": backend.manager,
        "request": target.to_dict() if target else None,
        "previous": previous.to_dict() if previous else None,
        "backup_dir": str(folder),
    }
    _write_json(_journal_path(env), journal)
    return journal


def _settle_journal(env: NetEnv, report: NetReport) -> None:
    """An interrupted change is over once its interface has passed the checks again: close a journal that still
    says in-progress. Without one (the usual case) nothing is written."""
    journal = _read_json(_journal_path(env))
    if isinstance(journal, dict) and journal.get("state") == "in-progress" and journal.get("iface") == report.iface:
        try:
            _close_journal(env, journal, report)
        except OSError:
            pass


def _left_by_interrupted_change(env: NetEnv, iface: str) -> NetRequest | None:
    """The settings an interrupted change of this interface was moving away from, or None. Their static address
    still on the interface means that what is saved now was never activated."""
    journal = _read_json(_journal_path(env))
    if isinstance(journal, dict) and journal.get("state") == "in-progress" and journal.get("iface") == iface:
        return _request_from_dict(journal.get("previous"))
    return None


def _close_journal(env: NetEnv, journal: dict[str, Any], report: NetReport) -> None:
    journal.update({"state": "done", "finished": _now(), "report": report.to_dict()})
    _write_json(_journal_path(env), journal)


# ---------------------------------------------------------------------------
# The transaction
# ---------------------------------------------------------------------------

def _may_not_change(env: NetEnv) -> str:
    """Why this caller may not change anything under this root; '' when it may."""
    if Path(env.root_prefix) == Path("/"):
        return REASON_NOT_ROOT if os.geteuid() != 0 else ""
    # Files of a test root together with commands of the real box would reconfigure the real interface.
    return REASON_TEST_ROOT.format(root=env.root_prefix) if isinstance(_runner(env), SystemRunner) else ""


def _refused(reason: str, **fields: Any) -> NetReport:
    return NetReport("refused", headline=MSG_NOT_CHANGED.format(reason=reason), **fields)


def _undo(backend: Any, snap: _Snapshot, steps: list[str]) -> str:
    """Run the owner's undo sequence. Returns '' or why it did not get through (a file could not be put back, or
    an error nobody expected); the previous settings are then never called confirmed."""
    try:
        backend.undo(snap, steps)
    except Exception as exc:
        steps.append(f"the undo was not complete: {_why(exc)}")
        return f"the undo was not complete ({_why(exc)})"
    return ""


def _confirm_previous(
    env: NetEnv, backend: Any, previous: NetRequest | None, before: tuple[str, ...], attempted: NetRequest | None
) -> tuple[bool, _Kernel, NetRequest | None]:
    """After an undo: (confirmed, what the kernel shows, what the manager has saved). The previous static settings
    must be back within 10 s or a previous DHCP lease within 60 s, the address that was being applied must be
    gone, and the manager must have the previous settings saved again."""
    if previous is not None:
        confirmed, _, kernel = _wait_kernel(env, previous, attempted, 60 if previous.mode == "dhcp" else 10)
    else:  # nothing readable was saved before: the interface must show the addresses it had
        confirmed, kernel = False, _NO_KERNEL
        for attempt in range(10):
            kernel = _kernel(env, backend.iface)
            confirmed = kernel.ok and _addresses(kernel) == tuple(before)
            if confirmed:
                break
            if attempt < 9:
                _runner(env).sleep(1.0)
    again = backend.fresh()
    current = again.saved()
    if previous is not None and not again.same(previous, current):
        confirmed = False
    return confirmed, kernel, current


def _retire_legacy_file(env: NetEnv, folder: Path, iface: str, in_force: tuple[str, ...], steps: list[str]) -> None:
    """Move the file older builds wrote for this interface (20-keystone-appliance.network) into the backup,
    unless networkd uses it. One that names another interface is not this change's to move."""
    host = _host_path(env, LEGACY_NETWORKD_FILE)
    if LEGACY_NETWORKD_FILE in in_force or host.is_symlink() or not host.is_file():
        return
    text = _read_text(env, LEGACY_NETWORKD_FILE) or ""
    if LEGACY_NETWORKD_MARK not in (text.splitlines() or [""])[0] or _match_names(text) != {iface}:
        return
    target = folder / ("legacy-" + posixpath.basename(LEGACY_NETWORKD_FILE))
    shutil.copyfile(host, target)
    os.chmod(target, 0o600)
    host.unlink()
    steps.append(f"moved {LEGACY_NETWORKD_FILE} to {target}")


def _transaction(env: NetEnv, want: NetRequest, dry_run: bool, gateway_policy: str, allow_address_in_use: bool) -> NetReport:
    found = _inspect(env, want.iface)
    probe, backend, kernel = found.probe, found.backend, found.kernel
    previous = probe.saved
    base: dict[str, Any] = {"manager": probe.manager, "iface": want.iface, "backend": probe.backend, "previous": previous}
    live: dict[str, Any] = {"addresses": probe.addresses, "gateway": probe.gateway}
    if backend is None or probe.reason:
        return _refused(probe.reason, current=previous, **base, **live)

    # (4) Nothing to do when the manager already has these settings and the kernel agrees. After an interrupted
    # change the kernel must also have let go of the static address that change was moving away from.
    reactivate = False
    if backend.same(want, previous):
        if _kernel_agrees(kernel, want, _left_by_interrupted_change(env, want.iface))[0]:
            warnings = []
            if want.mode == "static" and not _gateway_answers(env, want.iface, want.gateway, poke=not dry_run):
                warnings.append(WARN_GATEWAY_SILENT.format(gateway=want.gateway))
            headline = MSG_UNCHANGED.format(iface=want.iface, config=want.describe(), manager=backend.manager)
            report = NetReport("unchanged", headline=headline, warnings=warnings, current=previous, **base, **live)
            if not dry_run:
                _settle_journal(env, report)
            return report
        reactivate = True  # saved but not live: it has to be activated again

    def blocked() -> NetReport | None:
        """The refusal for a file the owner has to replace while the interface is down and cannot replace. Asked
        only of a caller who may change something here: a plan made without root rights is not refused for that."""
        stuck = None if _may_not_change(env) else backend.unwritable(want)
        if stuck is None:
            return None
        path, error = stuck
        reason = REASON_FILE_NOT_WRITABLE.format(error=error)
        return _refused(reason, steps=[f"{path} cannot be replaced: {error}"], current=previous, **base, **live)

    # (5) A dry run stops here, whether or not the back end is switched on.
    if dry_run:
        refusal = blocked()
        if refusal is not None:
            return refusal
        headline = MSG_PLANNED.format(iface=want.iface, config=want.describe(), manager=backend.manager)
        off = [] if backend.key in enabled_backends(env) else [switched_off_reason(env, backend.key)]
        return NetReport("planned", headline=headline, warnings=off, steps=backend.plan(want), current=previous, **base, **live)

    # The release gate: a back end changes something only when it is switched on.
    if backend.key not in enabled_backends(env):
        return NetReport("refused", headline=switched_off_message(env, backend.key), current=previous, **base, **live)
    refusal = blocked()
    if refusal is not None:
        return refusal
    if not kernel.ok:
        return _refused(REASON_NO_KERNEL_VIEW.format(iface=want.iface), current=previous, **base, **live)

    # (6) No link. A read error (interface administratively down) is not a refusal.
    if _no_link(env, want.iface):
        return _refused(REASON_NO_LINK.format(iface=want.iface), current=previous, **base, **live)

    # (7) Somebody else already answers for the requested address.
    if want.mode == "static" and not allow_address_in_use:
        mac = _address_in_use(env, want, kernel)
        if mac:
            return _refused(REASON_ADDRESS_IN_USE.format(address=_ip(want.address), mac=mac), current=previous, **base, **live)

    # (8) Snapshot and journal, before the first changing command.
    steps: list[str] = []
    folder = Path(env.state_dir) / BACKUP_DIR_NAME
    missing = [path for path in (folder, *folder.parents) if not path.exists()]  # deepest first
    made: Path | None = None
    try:
        snap = backend.snapshot()
        made, meta = _write_backup(env, backend, want, previous, kernel, snap)
        journal = _open_journal(env, "apply", backend, want, previous, made)
    except OSError as exc:
        if made is not None:
            shutil.rmtree(made, ignore_errors=True)
        for path in missing:  # a refusal leaves nothing behind, not even the empty folder made for the backups
            try:
                path.rmdir()
            except OSError:  # never made, or not empty: it stays
                pass
        reason = REASON_BACKUP_FAILED.format(folder=folder, error=exc.strerror or exc)
        return _refused(reason, current=previous, **base, **live)
    folder = made
    base["backup_dir"] = str(folder)
    in_force_before = getattr(backend, "netfile", "")

    def finish(report: NetReport, state: str) -> NetReport:
        report.steps = steps
        try:
            _close_backup(env, folder, meta, state)
            _close_journal(env, journal, report)
        except Exception as exc:  # the result stands, whatever stopped the record of it
            steps.append(f"the result could not be recorded in {env.state_dir} ({_why(exc)})")
        return report

    def not_confirmed(cause: str, shown: str, **fields: Any) -> NetReport:
        if reactivate:  # there was no earlier working state to go back to
            headline = MSG_NOT_WORKING.format(cause=cause)
        else:
            headline = MSG_BROKEN.format(cause=cause, iface=want.iface, addresses=shown, folder=folder)
        return finish(NetReport("broken", headline=headline, **base, **fields), "broken")

    def undo(cause: str) -> NetReport:
        """(11) Undo with the same tool, then confirm the previous state from the kernel."""
        cause = cause.strip().rstrip(".")
        failed = _undo(backend, snap, steps)
        try:
            confirmed, now, current = _confirm_previous(env, backend, previous, probe.addresses, want)
        except Exception as exc:  # an error nobody expected: nothing is confirmed and the interface was not read
            steps.append(f"the check after the undo stopped: {_why(exc)}")
            stopped = f"the check after the undo stopped ({_why(exc)})"
            return not_confirmed("; ".join(filter(None, (cause, failed, stopped))), "addresses that could not be read")
        if failed:
            confirmed, cause = False, f"{cause}; {failed}"
        after = {"addresses": _addresses(now), "gateway": now.gateways[0] if now.gateways else ""}
        if confirmed:
            headline = MSG_ROLLED_BACK.format(manager=backend.manager, cause=cause, iface=want.iface, address=_shown(now))
            return finish(NetReport("rolled_back", headline=headline, current=current, **base, **after), "rolled-back")
        return not_confirmed(cause, _shown(now), current=current, **after)

    # (9) The owner's apply sequence.
    started = time.monotonic()
    notes: list[str] = []
    try:
        cause = backend.apply(want, snap, steps, notes)
    except OSError as exc:
        cause = REASON_FILE_NOT_WRITABLE.format(error=exc.strerror or exc)
    except Exception as exc:  # an error nobody expected must not leave the change half done and the journal open
        cause = f"an internal error stopped the change ({_why(exc)})"
    if cause:
        return undo(cause)

    def checks() -> NetReport | str:
        """(10), (12) and (13): the report of a change that stays, or the cause for which it has to be undone."""
        # (10) Hard checks, all required. An exit status alone never counts as success.
        after_apply = backend.fresh()
        if not after_apply.same(want, after_apply.saved()):
            return f"{backend.manager} did not keep the requested settings"
        cause = after_apply.evidence()
        if cause:
            return cause
        if want.mode == "static":
            agrees, detail, now = _wait_kernel(env, want, previous, 10, also=after_apply.left_over)
        else:
            remaining = 60 - int(time.monotonic() - started)  # a lease counts until 60 s after activation started
            agrees, detail, now = _wait_kernel(env, want, previous, max(5, remaining), window=60)
        if not agrees:
            return detail

        # (12) Soft checks.
        warnings: list[str] = []
        if want.mode == "static" and not _gateway_answers(env, want.iface, want.gateway):
            if gateway_policy == "rollback":
                return WARN_GATEWAY_SILENT.format(gateway=want.gateway)
            warnings.append(WARN_GATEWAY_SILENT.format(gateway=want.gateway))
        warnings += notes + after_apply.warnings(want)
        if not _has_nameserver(env, 3 if want.mode == "dhcp" else 1):
            warnings.append(WARN_NO_DNS)
        if now.others:
            warnings.append(WARN_OTHER_DEFAULT_ROUTE.format(other=", ".join(now.others)))

        # (13) Finish.
        try:
            _retire_legacy_file(env, folder, want.iface, (in_force_before, getattr(after_apply, "netfile", "")), steps)
        except OSError as exc:
            steps.append(f"{LEGACY_NETWORKD_FILE} could not be moved away ({exc.strerror or exc})")
        address = want.address if want.mode == "static" else next((a for a, dyn in now.addrs if dyn), _shown(now))
        if warnings:
            headline = MSG_APPLIED_WARN.format(warning=warnings[0], iface=want.iface, address=address)
        elif want.mode == "static":
            headline = MSG_APPLIED_STATIC.format(manager=backend.manager, iface=want.iface, address=address, gateway=want.gateway)
        else:
            headline = MSG_APPLIED_DHCP.format(manager=backend.manager, iface=want.iface, address=address)
        after = {"addresses": _addresses(now), "gateway": now.gateways[0] if now.gateways else ""}
        status = "applied_warn" if warnings else "applied"
        report = NetReport(status, headline=headline, warnings=warnings, current=after_apply.saved(), **base, **after)
        return finish(report, "applied")

    try:
        outcome = checks()
    except Exception as exc:  # an error nobody expected in the checks must not leave the change without a report
        outcome = f"an internal error stopped the checks ({_why(exc)})"
    return outcome if isinstance(outcome, NetReport) else undo(outcome)


def apply_network(
    env: NetEnv,
    request: NetRequest,
    *,
    dry_run: bool = False,
    gateway_policy: str = "warn",
    allow_address_in_use: bool = False,
) -> NetReport:
    """Set one interface to DHCP or a static IPv4 address through the manager that owns it.

    gateway_policy 'warn' keeps a change whose gateway does not answer (applied_warn); 'rollback' undoes it.
    dry_run returns `planned` (or `unchanged` / `refused`) and changes nothing.
    """
    if gateway_policy not in ("warn", "rollback"):
        raise ValueError("gateway_policy must be 'warn' or 'rollback'")
    errors = validate_request(request)
    if errors:
        named = str(getattr(request, "iface", "") or "").strip()
        return _refused(errors[0], iface=named if _IFACE_RE.fullmatch(named) else "", steps=[f"not valid: {e}" for e in errors])
    want = _canonical(request)
    if dry_run:
        return _transaction(env, want, True, gateway_policy, allow_address_in_use)
    reason = _may_not_change(env)
    if reason:
        return _refused(reason, iface=want.iface)
    with _Lock(env) as lock:
        if not lock.held:
            return _refused(lock.error or REASON_BUSY, iface=want.iface)
        return _transaction(env, want, False, gateway_policy, allow_address_in_use)


def _revert(env: NetEnv) -> NetReport:
    entry = _revertible_backup(env)
    if entry is None:
        return _refused(REASON_NOTHING_TO_REVERT)
    folder, meta = entry
    iface, key = str(meta.get("iface") or ""), str(meta.get("backend") or "")
    manager = MANAGER_NAMES.get(key, key)
    previous = _request_from_dict(meta.get("previous"))
    base: dict[str, Any] = {"manager": manager, "iface": iface, "backend": key, "backup_dir": str(folder)}
    snap = _load_snapshot(folder, meta)
    if snap is None or key not in BACKENDS or not _IFACE_RE.fullmatch(iface):
        return _refused(REASON_BACKUP_UNUSABLE.format(folder=folder), **base)
    found = _inspect(env, iface)
    backend, kernel = found.backend, found.kernel
    live: dict[str, Any] = {"addresses": found.probe.addresses, "gateway": found.probe.gateway}
    if backend is None or backend.key != key:
        return _refused(REASON_OWNER_CHANGED.format(iface=iface, manager=manager), current=found.probe.saved, **base, **live)
    reason = backend.undo_problem(snap)
    if reason:
        return _refused(reason, current=found.probe.saved, **base, **live)
    if key not in enabled_backends(env):
        return NetReport("refused", headline=switched_off_message(env, key), current=found.probe.saved, **base, **live)
    if not kernel.ok:
        return _refused(REASON_NO_KERNEL_VIEW.format(iface=iface), current=found.probe.saved, **base, **live)
    for saved in snap.files:
        # As the change left it, or as the backup has it (an earlier revert got that far): anything else is an edit.
        known = (saved.after, _sha256(saved.data))
        if saved.guard and saved.after is not None and _sha256(_read_bytes(env, saved.path)) not in known:
            reason = REASON_FILE_EDITED.format(file=saved.path, folder=folder)
            return _refused(reason, current=found.probe.saved, **base, **live)
    seen = meta.get("kernel")
    listed = seen.get("addresses") if isinstance(seen, dict) else None
    before = tuple(str(a) for a in listed) if isinstance(listed, list) else ()
    steps: list[str] = []
    try:
        journal = _open_journal(env, "revert", backend, previous, found.probe.saved, folder)
    except OSError as exc:
        return _refused(REASON_BACKUP_FAILED.format(folder=env.state_dir, error=exc.strerror or exc), **base, **live)
    failed = _undo(backend, snap, steps)
    confirmed, now, current = _confirm_previous(env, backend, previous, before, _request_from_dict(meta.get("request")))
    confirmed = confirmed and not failed
    after = {"addresses": _addresses(now), "gateway": now.gateways[0] if now.gateways else ""}
    if confirmed:
        headline = MSG_REVERTED.format(manager=manager, iface=iface, address=_shown(now))
    else:
        cause = failed or "the previous settings are not both saved and live"
        headline = MSG_REVERT_FAILED.format(manager=manager, cause=cause, iface=iface, addresses=_shown(now), folder=folder)
    report = NetReport(
        "rolled_back" if confirmed else "broken", headline=headline, steps=steps, previous=found.probe.saved,
        current=current, **base, **after,
    )
    try:
        meta["state"] = "reverted" if confirmed else "broken"
        meta["reverted"] = _now()
        _write_json(folder / "previous.json", meta)
        _close_journal(env, journal, report)
    except OSError as exc:
        steps.append(f"the result could not be recorded in {env.state_dir} ({exc.strerror or exc})")
    return report


def revert_network(env: NetEnv) -> NetReport:
    """Put back what the newest backup holds, with the owner's undo sequence and the same confirmation.

    `rolled_back` means the previous settings are back and confirmed, `broken` that they could not be confirmed,
    `refused` that nothing was touched.
    """
    reason = _may_not_change(env)
    if reason:
        return _refused(reason)
    with _Lock(env) as lock:
        if not lock.held:
            return _refused(lock.error or REASON_BUSY)
        return _revert(env)


def interrupted_change(env: NetEnv) -> NetReport | None:
    """None unless the journal still says in-progress (power was lost in the middle of a change). Then the hard
    checks are run read-only and the report says whether the interface matches the settings that were being
    applied. Nothing is changed and the journal is left as it is."""
    journal = _read_json(_journal_path(env))
    if not isinstance(journal, dict) or journal.get("state") != "in-progress":
        return None
    if _lock_is_held(env):
        return None  # not interrupted: another process is applying right now
    target = _request_from_dict(journal.get("request"))
    iface = str(journal.get("iface") or (target.iface if target else ""))
    manager = str(journal.get("manager") or "")
    report = NetReport(
        "broken", manager, MSG_INTERRUPTED_BAD.format(iface=iface or "the interface"), iface=iface,
        backend=str(journal.get("backend") or ""), previous=_request_from_dict(journal.get("previous")),
        backup_dir=str(journal.get("backup_dir") or ""),
    )
    if target is None or validate_request(target):
        return report
    found = _inspect(env, iface)
    backend = found.backend
    report.current = found.probe.saved
    report.addresses, report.gateway = found.probe.addresses, found.probe.gateway
    if backend is None or found.probe.reason or backend.key != journal.get("backend"):
        return report
    target = _canonical(target)
    kept = journal.get("op") == "revert" or not backend.evidence()
    # The journal names the settings the change was moving away from: a static address left over from them is
    # not a lease, and not the new settings either.
    if kept and backend.same(target, found.probe.saved) and _kernel_agrees(found.kernel, target, report.previous)[0]:
        report.status, report.headline = "applied_warn", MSG_INTERRUPTED_OK.format(iface=iface)
    return report

