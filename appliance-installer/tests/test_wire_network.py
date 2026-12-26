#!/usr/bin/env python3
"""Tests for the network wiring: library, tty1 console, keystone-config-ctl, installer and advertise address.

Safety, as in test_review2_tty1_console.py and test_keystone_network_lib.py, whose harnesses this file reuses.
Every AppliancePaths has its root in a temporary directory and carries a fake runner that raises on a command it
does not know. The console and the command line are loaded with importlib and driven in this process, with
`subprocess` replaced by a stub that raises. The installer runs with --dry-run only, or as a fragment whose
commands are shell functions. Two tests start a real process: one loads keystone-config-ctl and calls only the
function that reads SSH_CONNECTION, the other loads the library in a session of its own and lets its command
runner start a one-line `sh` that hangs that session up.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_keystone_network_lib as boxes  # noqa: E402
import test_review2_installer as installer_tests  # noqa: E402
from test_appliance_installer import BIN_DIR, FILES_ROOT, INSTALLER_ROOT, cfg_lib, strip_ansi  # noqa: E402
from test_review2_installer import run_dry, run_fragment, script_text  # noqa: E402
from test_review2_tty1_console import CTRL_U, DOWN, ENTER, ESC, F10, Console, _FakeSubprocess, _Recorder  # noqa: E402
from test_wire_restore import RIGHT, Wired  # noqa: E402

try:
    import yaml as _yaml  # noqa: F401 - only to know whether the library can check config.yaml on this interpreter
except ImportError:  # the appliance installs it; a bare interpreter may not have it
    _yaml = None

nl = cfg_lib.netlib
SCREENS = ((80, 25), (100, 37), (128, 48), (160, 45))
IFACE = "enp3s0"
STATIC = {
    "network_iface": IFACE, "network_mode": "static", "static_ip_cidr": "192.168.50.25/24",
    "static_gateway": "192.168.50.1", "static_dns": "1.1.1.1, 9.9.9.9",
}
UFW_INACTIVE = "UFW INACTIVE - rules for Protect 192.168.50.1 staged, NOT ENFORCED"
DRAFT_ADVERTISE_HELP = "Blank = automatic (follows DHCP/static changes); type an address only to pin it"


class HostRunner:
    """A FakeBox for the network, plus hostnamectl and ufw. Anything else raises."""

    def __init__(self, box: boxes.FakeBox) -> None:
        self.box = box
        self.calls: list[list[str]] = []
        self.hostnamectl = cfg_lib.CmdResult(0, "", "")
        self.ufw_installed = True
        self.ufw_status = cfg_lib.CmdResult(0, "Status: active\n", "")
        self.ufw_rule: Any = lambda _rule: cfg_lib.CmdResult(0, "", "")
        self.sleep, self.poke = box.sleep, box.poke

    def which(self, name: str) -> str | None:
        if name == "ufw":
            return "/usr/sbin/ufw" if self.ufw_installed else None
        return self.box.which(name)

    def run(self, argv: list[str], timeout: float = 20.0, stdin_text: str | None = None) -> Any:
        argv = list(argv)
        self.calls.append(argv)
        assert timeout, f"no timeout: {argv}"
        if argv[:2] == ["hostnamectl", "set-hostname"]:
            if self.hostnamectl.rc == 0:
                (self.box.root / "proc/sys/kernel/hostname").write_text(argv[2] + "\n", encoding="utf-8")
            return self.hostnamectl
        if argv == ["env", "LC_ALL=C", "LANGUAGE=C", "/usr/sbin/ufw", "status"]:
            return self.ufw_status
        if argv[0] == "/usr/sbin/ufw":
            assert argv[1] in ("allow", "delete"), argv
            return self.ufw_rule(argv[1:])
        return self.box.run(argv, timeout, stdin_text)

    def changing(self) -> list[list[str]]:
        """What this run changed: network, hostname, firewall."""
        others = [c for c in self.calls if c[0] == "hostnamectl" or (c[0] == "/usr/sbin/ufw")]
        return [*others, *(cmd.split() for cmd in self.box.changed())]


class HostCase(boxes.BoxCase):
    """A sandboxed appliance on top of the network module's sandbox box."""

    def setUp(self) -> None:
        super().setUp()
        self.sp = _FakeSubprocess()
        patch = mock.patch.object(cfg_lib, "subprocess", self.sp)
        patch.start()
        self.addCleanup(patch.stop)
        self.kernel_name = self.root / "proc/sys/kernel/hostname"
        self.kernel_name.parent.mkdir(parents=True)
        self.kernel_name.write_text("debian\n", encoding="utf-8")

    def host(self, box: boxes.FakeBox | None = None, *, switched_on: str = "all") -> cfg_lib.AppliancePaths:
        kdir = self.top / "opt/keystone"
        (kdir / "state/aiport").mkdir(parents=True, exist_ok=True)
        for name in ("config.default.yaml", "config.yaml"):
            shutil.copy2(FILES_ROOT / "compose/config.default.yaml", kdir / name)
        self.runner = HostRunner(box or self.debian())
        paths = cfg_lib.AppliancePaths(
            keystone_dir=kdir, appliance_state_path=self.state / "appliance.json", root_prefix=self.root, runner=self.runner
        )
        if switched_on:
            (self.state / nl.SWITCH_FILE_NAME).write_text(switched_on + "\n", encoding="utf-8")
        cfg_lib.ensure_initial_env(paths, controller_ip="192.168.50.1")
        return paths

    def settings(self, paths: cfg_lib.AppliancePaths, **values: Any) -> cfg_lib.ApplianceSettings:
        s = cfg_lib.load_all_settings(paths)
        s.system_hostname = "keystone-ai"
        for name, value in values.items():
            self.assertTrue(hasattr(s, name), name)
            setattr(s, name, value)
        return s


# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------

class ApplyReportTests(HostCase):
    def test_the_three_steps_run_in_order_and_report_through_one_object(self) -> None:
        paths = self.host()
        report = cfg_lib.apply_host_network_and_firewall(paths, self.settings(paths, **STATIC))
        self.assertEqual(report.network.status, "applied", report.network.steps)
        self.assertEqual(
            report.lines(),
            [
                "NETWORK APPLIED through ifupdown: enp3s0 = 192.168.50.25/24, gateway 192.168.50.1 answers. Saved for reboot.",
                "hostname set to keystone-ai",
                "ufw synced for Protect 192.168.50.1",
            ],
        )
        self.assertFalse(report.has_warning)
        names = [c[0] for c in self.runner.calls]
        self.assertLess(names.index("hostnamectl"), names.index("ip"))
        self.assertLess(max(i for i, n in enumerate(names) if n == "ip"), names.index("/usr/sbin/ufw"))
        self.assertIn("address 192.168.50.25/24", self.interfaces.read_text(encoding="utf-8"))

    def test_nothing_is_switched_on_by_default(self) -> None:
        paths = self.host(switched_on="")
        before = self.interfaces.read_text(encoding="utf-8")
        report = cfg_lib.apply_network(paths, self.settings(paths, **STATIC))
        self.assertEqual(report.status, "refused")
        self.assertIn(f'add the line "ifupdown" to {self.state}/network-backends', report.headline)
        self.assertEqual(self.runner.box.changed(), [])
        self.assertEqual(self.interfaces.read_text(encoding="utf-8"), before)
        # An untouched request is not a change, and the queries work.
        same = self.settings(paths, network_iface=IFACE, network_mode="dhcp")
        self.assertEqual(cfg_lib.apply_network(paths, same).status, "unchanged")
        self.assertTrue(cfg_lib.probe_network(paths, IFACE).drivable)

    def test_dry_run_changes_nothing(self) -> None:
        paths = self.host()
        report = cfg_lib.apply_host_network_and_firewall(paths, self.settings(paths, **STATIC), dry_run=True)
        self.assertEqual(report.network.status, "planned")
        self.assertEqual(self.runner.changing(), [])
        self.assertFalse((self.root / "etc/hostname").exists())
        self.assertIn("ufw plan ready for Protect 192.168.50.1", report.lines())

    def test_a_module_that_raises_is_a_failed_change(self) -> None:
        report = cfg_lib.network_change_report(mock.Mock(side_effect=RuntimeError("two\nlines")))
        self.assertEqual((report.status, report.ok), ("broken", False))
        self.assertEqual(report.lines(), ["NETWORK CHANGE FAILED: two lines. Nothing was saved."])

    def test_probe_never_raises(self) -> None:
        paths = self.host()
        with mock.patch.object(nl, "probe_network", side_effect=RuntimeError("odd output")):
            probe = cfg_lib.probe_network(paths, IFACE)
        self.assertFalse(probe.drivable)
        self.assertIn("odd output", probe.reason)
        self.assertEqual(cfg_lib.probe_network(paths, "").reason, "no network interface is selected")

    def test_old_generators_are_gone(self) -> None:
        for name in ("render_systemd_networkd_unit", "render_netplan_yaml"):
            self.assertFalse(hasattr(cfg_lib, name), name)
        text = (FILES_ROOT / "lib/keystone_config_lib.py").read_text(encoding="utf-8")
        for word in ("20-keystone-appliance.network", "90-keystone-appliance.yaml", '"netplan"', '"networkctl"', "ufw enable"):
            self.assertNotIn(word, text)

    def test_static_prefix_rule_is_the_modules(self) -> None:
        paths = self.host()
        for cidr, gateway, good in (
            ("10.1.2.3/8", "10.0.0.1", True), ("10.0.0.2/31", "10.0.0.3", True),
            ("10.1.2.3/7", "10.0.0.1", False), ("10.1.2.3/32", "10.1.2.3", False), ("192.168.50.25/24", "192.168.51.1", False),
        ):
            s = self.settings(paths, **{**STATIC, "static_ip_cidr": cidr, "static_gateway": gateway})
            self.assertEqual(cfg_lib.validate_settings(s) == [], good, cidr)
            self.assertEqual(cfg_lib.validate_settings(s, check_network=False), [], cidr)

    def test_prefill_takes_what_the_manager_saved(self) -> None:
        paths = self.host(self.debian(boxes.DEBIAN_STATIC, live=("192.168.50.9/24", False)))
        s = self.settings(paths, network_iface=IFACE)
        cfg_lib.prefill_network(s, cfg_lib.probe_network(paths, IFACE))
        self.assertEqual(
            [getattr(s, name) for name in cfg_lib.NETWORK_FIELDS],
            [IFACE, "static", "192.168.50.9/24", "192.168.50.1", "192.168.50.1"],
        )

    def test_prefill_for_another_card_never_keeps_the_address_of_the_card_before(self) -> None:
        nothing = cfg_lib.NetProbe("systemd-networkd", "", None, iface="enp4s0", backend="networkd")
        dhcp = cfg_lib.NetProbe("ifupdown", "", nl.NetRequest("enp4s0", "dhcp"), iface="enp4s0", backend="ifupdown")
        static = cfg_lib.NetProbe(
            "ifupdown", "", nl.NetRequest("enp4s0", "static", "10.0.0.5/24", "10.0.0.1", ("10.0.0.1",)), iface="enp4s0", backend="ifupdown"
        )
        first_card = {k: v for k, v in STATIC.items() if k != "network_iface"}
        for probe, other_card, want in (
            (nothing, True, ["dhcp", "", "", "1.1.1.1, 9.9.9.9"]),  # nothing saved: DHCP, and no address of the card before
            (dhcp, True, ["dhcp", "", "", "1.1.1.1, 9.9.9.9"]),
            (static, True, ["static", "10.0.0.5/24", "10.0.0.1", "10.0.0.1"]),
            (static, False, ["static", "10.0.0.5/24", "10.0.0.1", "10.0.0.1"]),
            # The same card as before, with nothing saved: the fields are what was typed or saved for it.
            (nothing, False, ["static", "192.168.50.25/24", "192.168.50.1", "1.1.1.1, 9.9.9.9"]),
        ):
            s = cfg_lib.ApplianceSettings(network_iface="enp4s0", **first_card)
            cfg_lib.prefill_network(s, probe, other_card=other_card)
            self.assertEqual([getattr(s, name) for name in cfg_lib.NETWORK_FIELDS], ["enp4s0", *want], (probe.saved, other_card))
        s = cfg_lib.ApplianceSettings(network_iface="enp4s0", **first_card)
        cfg_lib.prefill_network(s, nothing)  # the default is the same card
        self.assertEqual(s.static_ip_cidr, "192.168.50.25/24")

    def test_revert_brings_the_settings_and_appliance_json_back(self) -> None:
        paths = self.host()
        self.assertFalse(cfg_lib.network_revert_available(paths))
        s = self.settings(paths, **STATIC)
        self.assertTrue(cfg_lib.apply_network(paths, s).ok)
        cfg_lib.save_all_settings(paths, s)
        self.assertTrue(cfg_lib.network_revert_available(paths))
        report = cfg_lib.revert_network(paths)
        self.assertEqual(report.status, "rolled_back", report.steps)
        meta = cfg_lib.load_appliance_meta(paths)
        self.assertEqual((meta.network_mode, meta.network_iface, meta.static_ip_cidr), ("dhcp", IFACE, ""))
        self.assertIn("iface enp3s0 inet dhcp", self.interfaces.read_text(encoding="utf-8"))

    def test_status_for_the_command_line(self) -> None:
        paths = self.host(switched_on="networkd")
        status = cfg_lib.network_status(paths)
        self.assertEqual((status["iface"], status["backend"], status["switched_on"]), (IFACE, "ifupdown", False))
        self.assertIsNone(status["last_apply"])
        self.assertEqual(
            cfg_lib.network_status_line(paths),
            "Network: enp3s0 is configured by ifupdown (DHCP). The tty1 Network step cannot change it yet: changing an "
            "interface managed by ifupdown is switched off in this build until it has passed a test on that OS. To switch it "
            f'on, add the line "ifupdown" to {self.state}/network-backends',
        )
        (self.state / nl.SWITCH_FILE_NAME).write_text("networkd\nifupdown\n", encoding="utf-8")
        self.assertEqual(cfg_lib.network_status(paths)["switched_on"], True)
        self.assertEqual(
            cfg_lib.network_status_line(paths),
            "Network: enp3s0 is configured by ifupdown (DHCP). The tty1 Network step changes it through ifupdown.",
        )
        self.assertEqual(self.runner.changing(), [])


class HostnameTests(HostCase):
    def test_success_names_the_new_name_and_keeps_debians_hosts_line_working(self) -> None:
        paths = self.host()
        (self.root / "etc/hostname").write_text("debian\n", encoding="utf-8")
        hosts = self.root / "etc/hosts"
        hosts.write_text("127.0.0.1\tlocalhost\n127.0.1.1\tdebian.lan\tdebian # debian\n10.0.0.1 debian-nas\n", encoding="utf-8")
        step = cfg_lib.apply_hostname(paths, self.settings(paths))
        self.assertEqual((step.lines, step.warning), (["hostname set to keystone-ai"], ""))
        self.assertEqual((self.root / "etc/hostname").read_text(encoding="utf-8"), "keystone-ai\n")
        self.assertEqual(
            hosts.read_text(encoding="utf-8"),
            "127.0.0.1\tlocalhost\n127.0.1.1\tkeystone-ai.lan\tkeystone-ai # debian\n10.0.0.1 debian-nas\n",
        )

    def test_without_hostnamed_the_kernel_is_told_directly(self) -> None:
        paths = self.host()
        self.runner.hostnamectl = cfg_lib.CmdResult(1, "", "Failed to connect to bus")
        step = cfg_lib.apply_hostname(paths, self.settings(paths))
        self.assertEqual((step.lines, step.warning), (["hostname set to keystone-ai"], ""))
        self.assertEqual(self.kernel_name.read_text(encoding="utf-8"), "keystone-ai\n")

    def test_a_name_that_is_not_active_is_a_warning_with_the_reason(self) -> None:
        paths = self.host()
        self.runner.hostnamectl = cfg_lib.CmdResult(1, "", "Failed to connect to bus")
        self.kernel_name.unlink()
        step = cfg_lib.apply_hostname(paths, self.settings(paths))
        self.assertEqual(step.lines, ["hostname saved for the next boot, not active now: Failed to connect to bus"])
        self.assertEqual(step.warning, step.lines[0])

    def test_a_command_that_only_claims_success_is_not_believed(self) -> None:
        paths = self.host()
        with mock.patch.object(self.runner, "run", return_value=cfg_lib.CmdResult(0, "", "")):
            step = cfg_lib.apply_hostname(paths, self.settings(paths))
        self.assertIn("the kernel still has debian", step.warning)

    def test_an_unwritable_file_says_not_changed_and_runs_nothing(self) -> None:
        paths = self.host()
        with mock.patch.object(cfg_lib, "_atomic_write_text", side_effect=PermissionError(13, "Permission denied")):
            step = cfg_lib.apply_hostname(paths, self.settings(paths))
        self.assertTrue(step.warning.startswith("hostname NOT CHANGED: "), step.warning)
        self.assertEqual(self.runner.calls, [])


class FirewallTests(HostCase):
    def test_the_first_failing_rule_is_named_and_the_rest_still_run(self) -> None:
        paths = self.host()
        self.runner.ufw_rule = lambda rule: cfg_lib.CmdResult(1, "", "ERROR: Bad port") if "443" in rule or "5432" in rule else cfg_lib.CmdResult(0, "", "")
        step = cfg_lib.apply_firewall(paths, self.settings(paths))
        self.assertEqual(step.lines, ["ufw rule failed: allow from 192.168.50.1 to any port 443 proto tcp (ERROR: Bad port)"])
        self.assertEqual(step.warning, step.lines[0])
        self.assertIn("allow 22/tcp", " ".join(" ".join(c) for c in self.runner.calls))

    def test_the_inactive_notice_comes_before_a_failed_rule_and_before_the_network(self) -> None:
        paths = self.host()
        self.runner.ufw_status = cfg_lib.CmdResult(0, "Status: inactive\n", "")
        self.runner.ufw_rule = lambda _rule: cfg_lib.CmdResult(1, "", "ERROR: no")
        report = cfg_lib.apply_host_network_and_firewall(paths, self.settings(paths, **STATIC))
        lines = report.lines()
        self.assertEqual(lines[0], UFW_INACTIVE)
        self.assertTrue(lines[1].startswith("ufw rule failed: "))
        self.assertTrue(lines[2].startswith("NETWORK APPLIED"))
        self.assertTrue(report.has_warning)
        self.assertFalse(any("enable" in c for c in self.runner.calls))

    def test_a_missing_ufw_is_a_warning(self) -> None:
        paths = self.host()
        self.runner.ufw_installed = False
        step = cfg_lib.apply_firewall(paths, self.settings(paths))
        self.assertEqual(step.warning, "UFW NOT INSTALLED - no firewall rules for Protect 192.168.50.1")

    def test_every_rule(self) -> None:
        paths = self.host()
        self.runner.calls.clear()
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="10.0.0.2, 10.0.0.3", ssh_enabled=False, web_lan_enabled=True))
        rules = [" ".join(c[1:]) for c in self.runner.calls if c[0] == "/usr/sbin/ufw"]
        want = [
            f"allow from {src} to any port {port} proto tcp comment {comment}"
            for src in ("192.168.50.1", "10.0.0.2", "10.0.0.3")
            for port, comment in (("8080", "Keystone AI Key adoption"), ("443", "Keystone AI Port adoption"), ("5432", "Keystone pgvector search"))
        ]
        want += ["allow from 192.168.50.0/24 to any port 10001 proto udp comment Keystone discovery"]
        self.assertEqual(rules, [*want, "delete allow 22/tcp", "allow 8088/tcp"])
        self.runner.calls.clear()
        cfg_lib.apply_firewall(paths, self.settings(paths, ssh_enabled=True, web_lan_enabled=False))
        rules = [" ".join(c[1:]) for c in self.runner.calls if c[0] == "/usr/sbin/ufw"]
        # The two peers are no longer named: what the sync before let in for them goes, after everything else.
        gone = [f"delete allow from {src} to any port {port} proto tcp" for src in ("10.0.0.2", "10.0.0.3") for port in ("8080", "443", "5432")]
        self.assertEqual(rules, [*want[:3], want[-1], "allow 22/tcp", "delete allow 8088/tcp", *gone])
        self.runner.calls.clear()
        cfg_lib.apply_firewall(paths, self.settings(paths, ssh_enabled=True, web_lan_enabled=False))
        rules = [" ".join(c[1:]) for c in self.runner.calls if c[0] == "/usr/sbin/ufw"]
        self.assertEqual(rules, [*want[:3], want[-1], "allow 22/tcp", "delete allow 8088/tcp"], "nothing is left to delete")

    def ufw(self) -> list[str]:
        """The rule commands since the last look, the allows without their comments."""
        rules = [" ".join(c[1 : c.index("comment")] if "comment" in c else c[1:]) for c in self.runner.calls if c[0] == "/usr/sbin/ufw"]
        self.runner.calls.clear()
        return rules

    def deleted(self) -> list[str]:
        return [rule for rule in self.ufw() if rule.startswith("delete allow from")]

    def record(self, paths: cfg_lib.AppliancePaths) -> Any:
        return json.loads((paths.appliance_state_path.parent / "firewall-synced.json").read_text(encoding="utf-8"))

    @staticmethod
    def three(*sources: str) -> list[str]:
        return [f"delete allow from {src} to any port {port} proto tcp" for src in sources for port in ("8080", "443", "5432")]

    def test_a_replaced_console_and_a_removed_peer_lose_their_rules_after_the_new_ones_are_in(self) -> None:
        paths = self.host()
        record = paths.appliance_state_path.parent / cfg_lib.FIREWALL_RECORD_NAME
        self.assertFalse(record.exists())
        first = self.settings(paths, trusted_peers=" 10.1.0.0/16, 10.2.0.5 ")
        self.assertEqual(cfg_lib.apply_firewall(paths, first).lines, ["ufw synced for Protect 192.168.50.1"])
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.50.1", "trusted_peers": "10.1.0.0/16, 10.2.0.5"})
        self.assertEqual((record.stat().st_mode & 0o777, record.read_text(encoding="utf-8")[-1]), (0o644, "\n"))
        self.assertEqual(self.deleted(), [], "the first sync knows of nothing older")
        step = cfg_lib.apply_firewall(paths, self.settings(paths, controller_ip="192.168.60.2", trusted_peers="10.2.0.5"))
        self.assertEqual((step.lines, step.warning), (["ufw synced for Protect 192.168.60.2"], ""))
        allows = [f"allow from {src} to any port {port} proto tcp" for src in ("192.168.60.2", "10.2.0.5") for port in ("8080", "443", "5432")]
        self.assertEqual(
            self.ufw(),
            [
                *allows, "allow from 192.168.60.0/24 to any port 10001 proto udp", "allow 22/tcp", "delete allow 8088/tcp",
                *self.three("192.168.50.1", "10.1.0.0/16"), "delete allow from 192.168.50.0/24 to any port 10001 proto udp",
            ],
        )
        self.assertIn("ufw delete allow from 192.168.50.1 to any port 8080 proto tcp: exit 0", step.steps)
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.60.2", "trusted_peers": "10.2.0.5"})

    def test_a_source_that_is_only_spelled_differently_is_not_deleted(self) -> None:
        # ufw stores 10.2.0.5/32 as 10.2.0.5 and 10.1.5.7/16 as 10.1.0.0/16: a deletion would take the rule just confirmed.
        paths = self.host()
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="10.2.0.5, 10.1.0.0/16"))
        self.ufw()
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="10.2.0.5/32,10.1.5.7/16"))
        self.assertEqual(self.deleted(), [])
        # A console that moved inside its network keeps the discovery rule of that network.
        cfg_lib.apply_firewall(paths, self.settings(paths, controller_ip="192.168.50.2", trusted_peers="10.2.0.5/32,10.1.5.7/16"))
        self.assertEqual(self.deleted(), self.three("192.168.50.1"))
        # A peer that became the console, and the other way round, are still named.
        cfg_lib.apply_firewall(paths, self.settings(paths, controller_ip="10.2.0.5", trusted_peers="192.168.50.2"))
        self.assertEqual(self.deleted(), [*self.three("10.1.5.7/16"), "delete allow from 192.168.50.0/24 to any port 10001 proto udp"])

    def test_a_removed_peer_that_was_the_consoles_own_network_keeps_the_discovery_rule(self) -> None:
        paths = self.host()
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="192.168.50.0/24"))
        self.ufw()
        cfg_lib.apply_firewall(paths, self.settings(paths))
        self.assertEqual(self.deleted(), self.three("192.168.50.0/24"))  # its three ports; the rule for discovery stays

    def test_a_sync_that_failed_is_not_recorded_so_the_next_one_still_deletes(self) -> None:
        paths = self.host()
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="10.0.0.2"))
        self.ufw()
        moved = self.settings(paths, controller_ip="192.168.60.2")
        ok, no = cfg_lib.CmdResult(0, "", ""), cfg_lib.CmdResult(1, "", "ERROR: no")
        for label, answer in (
            ("an allow", lambda rule: no if rule[:3] == ["allow", "from", "192.168.60.2"] else ok),
            ("a deletion", lambda rule: no if rule[0] == "delete" and "10.0.0.2" in rule else ok),
            ("the last deletion", lambda rule: no if rule[:4] == ["delete", "allow", "from", "192.168.50.0/24"] else ok),
            ("a hang", lambda _rule: cfg_lib.CmdResult(124, "", "timed out after 20s")),
        ):
            with self.subTest(failed=label):
                self.runner.ufw_rule = answer
                step = cfg_lib.apply_firewall(paths, moved)
                self.assertTrue(step.warning.startswith("ufw rule failed: "), step.warning)
                tried = [{"controller_ip": "192.168.60.2", "trusted_peers": ""}]  # what it may have let in, noted once
                self.assertEqual(
                    self.record(paths), {"controller_ip": "192.168.50.1", "trusted_peers": "10.0.0.2", "unfinished": tried}
                )
        # The address changes once more before a sync succeeds: the rules the failed ones did add go as well.
        self.ufw()
        self.runner.ufw_rule = lambda _rule: ok
        self.assertEqual(cfg_lib.apply_firewall(paths, self.settings(paths, controller_ip="192.168.70.3")).warning, "")
        self.assertEqual(
            self.deleted(),
            [
                *self.three("192.168.50.1", "10.0.0.2"), "delete allow from 192.168.50.0/24 to any port 10001 proto udp",
                *self.three("192.168.60.2"), "delete allow from 192.168.60.0/24 to any port 10001 proto udp",
            ],
        )
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.70.3", "trusted_peers": ""})
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="10.0.0.2"))
        self.ufw()
        self.runner.ufw_rule = lambda _rule: ok
        self.assertEqual(cfg_lib.apply_firewall(paths, moved).warning, "")
        self.assertEqual(
            self.deleted(), [*self.three("192.168.50.1", "10.0.0.2"), "delete allow from 192.168.50.0/24 to any port 10001 proto udp"]
        )
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.60.2", "trusted_peers": ""})

    def test_a_peer_ufw_refuses_is_not_noted_so_taking_it_out_again_ends_the_failure(self) -> None:
        # A ufw with IPV6=no refuses `allow from fd00::5` and `delete allow from fd00::5` alike.
        paths = self.host()
        ok, no = cfg_lib.CmdResult(0, "", ""), cfg_lib.CmdResult(1, "", "ERROR: IPv6 support not enabled")
        self.runner.ufw_rule = lambda rule: no if "fd00::5" in rule else ok
        cfg_lib.apply_firewall(paths, self.settings(paths))
        step = cfg_lib.apply_firewall(paths, self.settings(paths, controller_ip="192.168.60.2", trusted_peers="fd00::5, 10.0.0.2"))
        self.assertTrue(step.warning.startswith("ufw rule failed: allow from fd00::5 "), step.warning)
        noted = [{"controller_ip": "192.168.60.2", "trusted_peers": "10.0.0.2"}]  # the peer ufw took rules for, not the other
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.50.1", "trusted_peers": "", "unfinished": noted})
        self.ufw()
        step = cfg_lib.apply_firewall(paths, self.settings(paths, controller_ip="192.168.70.3"))
        self.assertEqual((step.lines, step.warning), (["ufw synced for Protect 192.168.70.3"], ""))
        self.assertEqual(
            self.deleted(),
            [
                *self.three("192.168.50.1"), "delete allow from 192.168.50.0/24 to any port 10001 proto udp",
                *self.three("192.168.60.2", "10.0.0.2"), "delete allow from 192.168.60.0/24 to any port 10001 proto udp",
            ],
        )
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.70.3", "trusted_peers": ""})
        # Without a record, a first sync that fails notes the same and no more.
        (paths.appliance_state_path.parent / cfg_lib.FIREWALL_RECORD_NAME).unlink()
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="fd00::5"))
        self.assertEqual(self.record(paths)["trusted_peers"], "")
        self.assertEqual(cfg_lib.apply_firewall(paths, self.settings(paths)).warning, "")

    def test_a_peer_whose_rule_ufw_stored_before_it_failed_goes_when_the_peer_is_taken_out_again(self) -> None:
        # ufw writes its rules file before it changes the running firewall: an allow that ends with exit 1 there, or
        # that the timeout cuts off, may have left the rule. Such a peer is noted, and its rules go with it.
        paths = self.host()
        ok = cfg_lib.CmdResult(0, "", "")
        cfg_lib.apply_firewall(paths, self.settings(paths))
        for late in (cfg_lib.CmdResult(1, "", "ERROR: problem running"), cfg_lib.CmdResult(124, "", "timed out after 20s")):
            with self.subTest(exit=late.rc):
                self.runner.ufw_rule = lambda rule, late=late: late if "10.0.0.2" in rule else ok
                step = cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="10.0.0.2"))
                self.assertTrue(step.warning.startswith("ufw rule failed: allow from 10.0.0.2 "), step.warning)
                self.assertEqual(self.record(paths)["unfinished"], [{"controller_ip": "192.168.50.1", "trusted_peers": "10.0.0.2"}])
                self.ufw()
                self.runner.ufw_rule = lambda _rule: ok
                self.assertEqual(cfg_lib.apply_firewall(paths, self.settings(paths)).warning, "")
                self.assertEqual(self.deleted(), self.three("10.0.0.2"))
                self.assertEqual(self.record(paths), {"controller_ip": "192.168.50.1", "trusted_peers": ""})

    def test_a_prefix_typed_with_a_leading_zero_reaches_ufw_in_plain_decimal(self) -> None:
        # iptables reads /024 as octal (a /20) and refuses /08; Python, pg_hba and the record read them as 24 and 8.
        paths = self.host()
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="10.20.30.0/024, 10.0.0.0/08, fd00::/064"))
        allowed = {rule.split()[2] for rule in self.ufw() if rule.startswith("allow from")}
        self.assertEqual(allowed, {"192.168.50.1", "192.168.50.0/24", "10.20.30.0/24", "10.0.0.0/8", "fd00::/64"})
        # Noted as typed when its allow failed, and deleted in plain decimal once it is taken out.
        ok = cfg_lib.CmdResult(0, "", "")
        self.runner.ufw_rule = lambda rule: cfg_lib.CmdResult(1, "", "ERROR: problem running") if "10.9.0.0/16" in rule else ok
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="10.9.0.0/016"))
        self.assertEqual(self.record(paths)["unfinished"], [{"controller_ip": "192.168.50.1", "trusted_peers": "10.9.0.0/016"}])
        self.ufw()
        self.runner.ufw_rule = lambda _rule: ok
        cfg_lib.apply_firewall(paths, self.settings(paths))
        self.assertEqual(self.deleted(), self.three("10.20.30.0/24", "10.0.0.0/8", "fd00::/64", "10.9.0.0/16"))
        # Only a prefix of one to three ASCII digits above zero is rewritten. Any other text of a record stays as
        # it is and raises nothing here: an error would make the whole record count as unreadable, and none of its
        # rules would go. Zero stays as well: as /0, a /000 written by hand would delete a rule for every source.
        as_typed = ("10.0.0.5", "10.0.0.5/32", "10.0.0.0/0024", "fd00::5/0x40", "10.0.0.0/", "10.0.0.0/\u00b2", "10.0.0.0/2 4")
        self.assertEqual([cfg_lib._ufw_source(src) for src in as_typed], list(as_typed))
        zero = ("10.0.0.0/0", "10.0.0.0/00", "10.0.0.0/000", "fd00::/000")
        self.assertEqual([cfg_lib._ufw_source(src) for src in zero], list(zero))
        self.assertEqual([cfg_lib._ufw_source(src) for src in ("10.0.0.0/008", "10.0.0.0/08", "fd00::/064")], ["10.0.0.0/8", "10.0.0.0/8", "fd00::/64"])

    def test_an_ipv6_peer_respelled_without_its_host_bits_loses_its_first_rules(self) -> None:
        # ufw drops the host bits of an IPv4 network only: fd00::5/64 and fd00::/64 are two rules there.
        paths = self.host()
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="fd00::5/64, 10.1.5.7/16"))
        self.ufw()
        step = cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="fd00::/64, 10.1.0.0/16"))
        self.assertEqual(step.warning, "")
        self.assertEqual(self.deleted(), self.three("fd00::5/64"), "the IPv4 peer is the same rule under another spelling")
        # One address written in other ways is one rule for ufw as well: nothing is deleted.
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="FD00:0::5"))
        self.ufw()
        for spelled in ("fd00::5/128", "fd00::5", "fd00:0:0::5"):
            cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers=spelled))
            self.assertEqual(self.deleted(), [], spelled)

    def test_every_failed_sync_is_noted_and_the_oldest_notes_give_way(self) -> None:
        # The settings may change several times before a sync succeeds: each failed one leaves its note, the last
        # eight are kept, and the sync that succeeds deletes what they name, once each, and drops them.
        paths = self.host()
        cfg_lib.apply_firewall(paths, self.settings(paths))
        ok, no = cfg_lib.CmdResult(0, "", ""), cfg_lib.CmdResult(1, "", "ERROR: no")
        self.runner.ufw_rule = lambda rule: no if rule[:2] == ["allow", "22/tcp"] else ok
        consoles = [f"192.168.{60 + n}.2" for n in range(10)]
        for console in consoles:
            step = cfg_lib.apply_firewall(paths, self.settings(paths, controller_ip=console, trusted_peers="10.0.0.2"))
            self.assertTrue(step.warning.startswith("ufw rule failed: allow 22/tcp"), step.warning)
        noted = [{"controller_ip": console, "trusted_peers": "10.0.0.2"} for console in consoles]
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.50.1", "trusted_peers": "", "unfinished": noted[-8:]})
        self.ufw()
        self.runner.ufw_rule = lambda _rule: ok
        self.assertEqual(cfg_lib.apply_firewall(paths, self.settings(paths)).warning, "")
        gone = self.deleted()
        self.assertEqual(sorted(gone), sorted(set(gone)), "one deletion a rule, however many notes name its source")
        want = [*self.three("10.0.0.2"), *self.three(*consoles[-8:])]
        want += [f"delete allow from 192.168.{60 + n}.0/24 to any port 10001 proto udp" for n in range(2, 10)]
        self.assertEqual(sorted(gone), sorted(want))
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.50.1", "trusted_peers": ""})

    def test_a_failed_sync_that_cannot_note_what_it_let_in_still_names_the_rule(self) -> None:
        paths = self.host()
        record = paths.appliance_state_path.parent / cfg_lib.FIREWALL_RECORD_NAME
        no = cfg_lib.CmdResult(1, "", "ERROR: no")
        self.runner.ufw_rule = lambda rule: no if rule[:2] == ["allow", "22/tcp"] else cfg_lib.CmdResult(0, "", "")
        s = self.settings(paths)
        for data in (
            b"not json", b"[]", b"7", b"\xff\xfe not text",
            b'{"controller_ip": "192.168.50.9", "trusted_peers": "", "unfinished": 5}',
        ):
            with self.subTest(record=data):
                record.write_bytes(data)
                step = cfg_lib.apply_firewall(paths, s)
                self.assertTrue(step.warning.startswith("ufw rule failed: allow 22/tcp"), step.warning)
                self.assertEqual(record.read_bytes(), data, "a record that is not this program's is left as it is")
        # A record that cannot be written (a folder is in its place): the failed rule is still what is reported.
        record.unlink()
        record.mkdir()
        step = cfg_lib.apply_firewall(paths, s)
        self.assertTrue(step.warning.startswith("ufw rule failed: allow 22/tcp"), step.warning)
        self.assertTrue(record.is_dir())

    def test_a_change_saved_without_a_firewall_step_is_caught_up_by_the_next_one(self) -> None:
        # `set controller_ip=` without --apply-network, or a restore: the rules of the console last synced go.
        paths = self.host()
        cfg_lib.apply_firewall(paths, self.settings(paths))
        self.ufw()
        cfg_lib.save_all_settings(paths, self.settings(paths, controller_ip="192.168.60.2"))  # no firewall step
        cfg_lib.save_all_settings(paths, self.settings(paths, controller_ip="192.168.70.3"))  # nor here
        self.assertEqual(self.ufw(), [])
        self.assertEqual(cfg_lib.apply_firewall(paths, self.settings(paths)).lines, ["ufw synced for Protect 192.168.70.3"])
        self.assertEqual(self.deleted(), [*self.three("192.168.50.1"), "delete allow from 192.168.50.0/24 to any port 10001 proto udp"])

    def test_a_record_that_cannot_be_used_deletes_nothing_and_is_replaced(self) -> None:
        paths = self.host()
        record = paths.appliance_state_path.parent / cfg_lib.FIREWALL_RECORD_NAME
        s = self.settings(paths)
        for text in (
            "", "not json", "[]", "{}", "7", '"192.168.50.9"', '{"controller_ip": "192.168.50.9"}', '{"trusted_peers": "10.9.9.9"}',
            '{"controller_ip": null, "trusted_peers": 5}', '{"controller_ip": "any", "trusted_peers": "0.0.0.0/0x, nonsense, --force"}',
            # Notes of failed syncs that are not what this program writes: the whole record is not believed.
            '{"controller_ip": "192.168.50.9", "trusted_peers": "", "unfinished": 5}',
            '{"controller_ip": "192.168.50.9", "trusted_peers": "", "unfinished": [5]}',
            '{"controller_ip": "192.168.50.9", "trusted_peers": "", "unfinished": [{}]}',
            '{"controller_ip": "192.168.50.9", "trusted_peers": "", "unfinished": "text"}',
        ):
            with self.subTest(record=text):
                record.write_text(text, encoding="utf-8")
                step = cfg_lib.apply_firewall(paths, s)
                self.assertEqual((step.warning, self.deleted()), ("", []))
                self.assertEqual(self.record(paths), {"controller_ip": "192.168.50.1", "trusted_peers": ""})
        record.write_bytes(b"\xff\xfe not text")
        self.assertEqual((cfg_lib.apply_firewall(paths, s).warning, self.deleted()), ("", []))
        # What is an address in a record is deleted, what is none is left out; the console's own network stays.
        record.write_text('{"controller_ip": "192.168.50.9", "trusted_peers": "nonsense, 10.9.9.9,, any"}', encoding="utf-8")
        cfg_lib.apply_firewall(paths, s)
        self.assertEqual(self.deleted(), self.three("192.168.50.9", "10.9.9.9"))
        # Settings that hold something that is no address are not checked here (ufw refuses it): the rest is compared as usual.
        record.write_text('{"controller_ip": "192.168.50.9", "trusted_peers": ""}', encoding="utf-8")
        cfg_lib.apply_firewall(paths, self.settings(paths, trusted_peers="nonsense"))
        self.assertEqual(self.deleted(), self.three("192.168.50.9"))

    def test_the_record_is_written_only_by_a_sync_that_ran(self) -> None:
        paths = self.host()
        record = paths.appliance_state_path.parent / cfg_lib.FIREWALL_RECORD_NAME
        s = self.settings(paths)
        cfg_lib.apply_firewall(paths, s, dry_run=True)
        self.assertFalse(record.exists())
        self.runner.ufw_installed = False
        cfg_lib.apply_firewall(paths, s)
        self.assertFalse(record.exists())
        self.runner.ufw_installed = True
        self.runner.ufw_status = cfg_lib.CmdResult(0, "Status: inactive\n", "")
        self.assertEqual(cfg_lib.apply_firewall(paths, s).lines, [UFW_INACTIVE])  # staged: ufw holds them for when it is switched on
        self.assertEqual(self.record(paths), {"controller_ip": "192.168.50.1", "trusted_peers": ""})
        record.unlink()
        paths.runner = None  # a sandbox: no runner, and a root that is not /
        self.assertEqual(cfg_lib.apply_firewall(paths, s).lines, ["ufw plan ready for Protect 192.168.50.1"])
        self.assertFalse(record.exists())

    def test_a_record_that_cannot_be_written_is_a_warning_after_the_rules_are_set(self) -> None:
        paths = self.host()
        record = paths.appliance_state_path.parent / cfg_lib.FIREWALL_RECORD_NAME
        s = self.settings(paths)
        self.runner.calls.clear()
        with mock.patch.object(cfg_lib, "_atomic_write_text", side_effect=OSError(28, "No space left on device")) as write:
            step = cfg_lib.apply_firewall(paths, s)
        self.assertEqual(step.lines, [f"ufw rules set, but {record} could not be written (No space left on device)"])
        self.assertEqual(step.warning, step.lines[0])
        self.assertEqual(len(self.ufw()), 6)
        self.assertEqual([call.args[0] for call in write.call_args_list], [record])
        self.assertTrue(cfg_lib.HostApplyReport(cfg_lib.HostStep(), None, step).has_warning)

    def test_ufw_is_found_without_sbin_on_the_path(self) -> None:
        paths = self.host()
        paths.runner = None  # the real box; nothing is run here, only looked up
        sbin = self.top / "sbin"
        sbin.mkdir()
        (sbin / "ufw").write_text("#!/bin/false\n", encoding="utf-8")
        (sbin / "ufw").chmod(0o755)
        self.assertIn("/usr/sbin", nl.TOOL_PATH.split(":"))
        with mock.patch.dict(os.environ, {"PATH": str(self.top)}):
            with mock.patch.object(nl, "TOOL_PATH", str(sbin)):
                self.assertEqual(cfg_lib._find_ufw(paths), str(sbin / "ufw"))
            with mock.patch.object(nl, "TOOL_PATH", str(self.top)):
                self.assertIsNone(cfg_lib._find_ufw(paths))

    def test_a_hanging_ufw_is_not_asked_again(self) -> None:
        paths = self.host()
        self.runner.ufw_rule = lambda _rule: cfg_lib.CmdResult(124, "", "timed out after 20s")
        step = cfg_lib.apply_firewall(paths, self.settings(paths))
        self.assertEqual(len([c for c in self.runner.calls if c[0] == "/usr/sbin/ufw"]), 1)
        self.assertIn("timed out after 20s", step.warning)


class HeldSignalTests(unittest.TestCase):
    def test_signals_are_caught_and_the_earlier_handlers_come_back(self) -> None:
        seen: list[int] = []
        earlier = {}
        for sig, handler in ((signal.SIGHUP, lambda num, _f: seen.append(num)), (signal.SIGINT, signal.SIG_IGN)):
            earlier[sig] = signal.signal(sig, handler)
            self.addCleanup(signal.signal, sig, earlier[sig])
        with cfg_lib.hold_signals() as arrived:
            for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
                self.assertTrue(callable(signal.getsignal(sig)), "an ignored signal would be inherited by a child")
                self.assertNotIn(sig, signal.pthread_sigmask(signal.SIG_BLOCK, []))
            os.kill(os.getpid(), signal.SIGHUP)
            os.kill(os.getpid(), signal.SIGINT)
            self.assertEqual(seen, [])
        self.assertEqual(sorted(arrived), sorted([signal.SIGHUP, signal.SIGINT]))
        self.assertEqual(signal.getsignal(signal.SIGINT), signal.SIG_IGN)
        cfg_lib.replay_signals(arrived)
        self.assertEqual(seen, [signal.SIGHUP])  # the ignored one stays ignored

    def test_a_hang_up_of_the_whole_process_group_does_not_stop_the_command(self) -> None:
        # A dropped SSH session signals every process of the foreground group, so holding the signal in this
        # process is not enough. The command hangs its caller's group up itself, so nothing depends on timing.
        code = """if True:
            import os, signal, sys, types
            from pathlib import Path
            sys.path.insert(0, sys.argv[1])
            import keystone_config_lib as lib
            lib.os.geteuid = lambda: 0  # in this process only: _run starts nothing for another user
            paths = types.SimpleNamespace(runner=None, root_prefix=Path("/"))
            with lib.hold_signals(signal.SIGTERM, signal.SIGHUP) as arrived:
                res = lib._run(paths, ["sh", "-c", f"kill -HUP -- -{os.getpgrp()}; sleep 0.2; echo finished"], 10)
            print(res.rc, res.out.strip(), [int(num) for num in arrived])
        """
        res = subprocess.run(
            [sys.executable, "-B", "-c", code, str(FILES_ROOT / "lib")],
            capture_output=True, text=True, timeout=30, start_new_session=True,  # a group of its own, not that of the tests
        )
        self.assertEqual((res.returncode, res.stdout, res.stderr), (0, "0 finished [1]\n", ""))

    def test_no_command_of_a_held_section_shares_the_process_group(self) -> None:
        tree = ast.parse((FILES_ROOT / "lib/keystone_config_lib.py").read_text(encoding="utf-8"))
        held = {"_run", "_write_identity_archive", "sync_postgres_protect_access"}  # what a restore, a reset and a save start
        funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in held]
        self.assertEqual({f.name for f in funcs}, held)
        for func in funcs:
            calls = [n for n in ast.walk(func) if isinstance(n, ast.Call) and ast.unparse(n.func) == "subprocess.run"]
            self.assertEqual(len(calls), 1, func.name)
            self.assertIn(("start_new_session", "True"), [(k.arg, ast.unparse(k.value)) for k in calls[0].keywords], func.name)


# ---------------------------------------------------------------------------
# tty1 console
# ---------------------------------------------------------------------------

def net_report(status: str, **kw: Any) -> Any:
    headline = {
        "applied": nl.MSG_APPLIED_STATIC.format(manager="ifupdown", iface="eth0", address="192.168.50.25/24", gateway="192.168.50.1"),
        "applied_warn": nl.MSG_APPLIED_WARN.format(warning="gateway 192.168.50.1 does not answer", iface="eth0", address="192.168.50.25/24"),
        "unchanged": nl.MSG_UNCHANGED.format(iface="eth0", config="192.168.50.25/24", manager="ifupdown"),
        "refused": nl.MSG_NOT_CHANGED.format(reason="no link on eth0 - connect the cable and apply again"),
        "rolled_back": nl.MSG_ROLLED_BACK.format(manager="ifupdown", cause="ifup exited 1", iface="eth0", address="192.168.50.77/24"),
        "broken": nl.MSG_BROKEN.format(cause="ifup exited 1", iface="eth0", addresses="no IPv4 address", folder="/x/network-backup/1"),
    }[status]
    warnings = ["gateway 192.168.50.1 does not answer"] if status == "applied_warn" else []
    return cfg_lib.NetReport(status, "ifupdown", headline, warnings, iface="eth0", backend="ifupdown", **kw)


class NetConsole(Console):
    """The console harness with a network result chosen by the test."""

    def __init__(self, case: unittest.TestCase, status: str = "applied", *, setup_completed: bool = True, **kw: Any) -> None:
        super().__init__(case, setup_completed=setup_completed, **kw)
        self.tui.get_live_term_size = lambda *_a, **_k: (160, 45)
        self.change_net.result = lambda *_a, **_k: net_report(status, steps=["wrote /etc/network/interfaces", "ifup eth0: exit 1"])

    def set_probe(self, **kw: Any) -> None:
        base = {"manager": "ifupdown", "reason": "", "saved": None, "backend": "ifupdown"}
        self.tui.probe_network = lambda _paths, iface: cfg_lib.NetProbe(**{**base, "iface": iface, **kw})

    def host_step(self, firewall: str = "stub ufw", warning: str = "") -> None:
        self.apply_net.result = lambda *_a, **_k: cfg_lib.HostApplyReport(
            cfg_lib.HostStep(["hostname set to stub"]), None, cfg_lib.HostStep([firewall], warning=warning)
        )

    def edited(self) -> Any:
        ctl = self.controller()
        for name, value in {**STATIC, "network_iface": "eth0"}.items():
            setattr(ctl.draft, name, value)
        ctl.dirty = True
        return ctl

    def on_disk(self) -> dict[str, bytes]:
        root = self.paths.keystone_dir.parents[1]
        return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def every_row(tui: Any, ctl: Any, cols: int, rows: int, wizard: bool) -> list[str]:
    frame = (tui.render_wizard_frame if wizard else tui.render_config_frame)(cols, rows, ctl)
    return [strip_ansi(ln) for ln in frame]


class ConsoleApplyTests(unittest.TestCase):
    GOOD = ("applied", "applied_warn", "unchanged")
    BAD = ("refused", "rolled_back", "broken")

    def test_banner_colour_text_and_saving_for_every_status(self) -> None:
        for action in ("act_apply_network", "save"):
            for status in (*self.GOOD, *self.BAD):
                with self.subTest(action=action, status=status):
                    con = NetConsole(self, status)
                    ctl = con.edited()
                    before = con.on_disk()
                    if action == "save":
                        done = con.tui.save_and_reload_stack(ctl, redraw_busy=con.busy.append)
                        self.assertEqual(done, status in self.GOOD)
                    else:
                        con.action(ctl, action)
                    style, text = ctl.banner
                    self.assertIn(net_report(status).headline, text)
                    good = status in self.GOOD
                    want = con.tui.BG_DANGER if not good else con.tui.BG_WARN if status == "applied_warn" else con.tui.BG_OK
                    self.assertEqual(style, want)
                    self.assertEqual(con.actions_run(), ["reload"] if good else [])
                    self.assertEqual(ctl.dirty, not good)
                    self.assertEqual(ctl.draft.static_ip_cidr, "192.168.50.25/24")  # typed values stay on screen
                    self.assertEqual(con.on_disk() == before, not good)
                    self.assertEqual(cfg_lib.load_appliance_meta(con.paths).static_ip_cidr, "192.168.50.25/24" if good else "")
                    if not good:
                        self.assertTrue(text.endswith("| Last step: ifup eth0: exit 1"), text)
                        self.assertEqual(con.apply_net.calls, [])  # neither hostname nor firewall
                    self.assertEqual(ctl.modal_title, "NETWORK RESULT" if status == "broken" else "")
                    self.assertIn("THIS CAN TAKE A FEW MINUTES - DO NOT POWER OFF", con.busy[0])
                    self.assertIn("KEYSTONE RESTARTS AFTERWARDS", con.busy[0])
                    self.assertTrue(con.busy[0].startswith(nl.busy_message("ifupdown")))

    def test_network_goes_before_the_save_and_the_reload_after_it(self) -> None:
        con = NetConsole(self)
        ctl = con.edited()
        order: list[str] = []
        con.change_net.side_effect = lambda *_a, **_k: order.append(
            "network, saved " + (cfg_lib.load_appliance_meta(con.paths).static_ip_cidr or "nothing")
        )
        con.apply_net.side_effect = lambda *_a, **_k: order.append("host, saved " + cfg_lib.load_appliance_meta(con.paths).static_ip_cidr)
        con.exec_action.side_effect = lambda *_a, **_k: order.append("reload")
        con.action(ctl, "act_apply_network")
        self.assertEqual(order, ["network, saved nothing", "host, saved 192.168.50.25/24", "reload"])
        self.assertEqual(con.apply_net.calls[0][1], {"network": False})

    def test_an_exception_is_a_red_banner_and_saves_nothing(self) -> None:
        con = NetConsole(self)
        ctl = con.edited()
        con.change_net.side_effect = mock.Mock(side_effect=OSError("disk gone"))
        before = con.on_disk()
        self.assertFalse(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(ctl.banner[0], con.tui.BG_DANGER)
        self.assertIn("NETWORK CHANGE FAILED: disk gone. Nothing was saved.", ctl.banner[1])
        self.assertEqual((con.on_disk(), ctl.dirty, con.actions_run()), (before, True, []))

    def test_a_save_that_fails_after_the_change_says_both_and_does_not_change_the_network_twice(self) -> None:
        con = NetConsole(self)
        ctl = con.edited()
        with mock.patch.object(con.tui, "save_all_settings", side_effect=OSError("disk full")):
            self.assertFalse(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(ctl.banner[0], con.tui.BG_DANGER)
        self.assertTrue(ctl.banner[1].startswith("SAVE ERROR: disk full | NETWORK APPLIED"), ctl.banner[1])
        self.assertEqual(ctl.banner_deadline - con.clock.now, con.tui.NET_RESULT_S)
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(len(con.change_net.calls), 1)
        self.assertEqual(cfg_lib.load_appliance_meta(con.paths).static_ip_cidr, "192.168.50.25/24")

    def test_the_interface_is_looked_at_again_after_a_failed_change(self) -> None:
        con = NetConsole(self, "broken")
        ctl = con.edited()
        con.change_net.side_effect = lambda *_a, **_k: con.set_probe(reason="two managers now", addresses=())
        con.tui.save_and_reload_stack(ctl)
        self.assertEqual(ctl.network_probe().reason, "two managers now")

    def test_a_save_without_a_network_edit_runs_no_network_step(self) -> None:
        con = NetConsole(self, "broken")
        ctl = con.controller()
        ctl.draft.detect_fps, ctl.dirty = 3.0, True
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(con.change_net.calls, [])
        self.assertEqual(cfg_lib.load_all_settings(con.paths).detect_fps, 3.0)

    def test_an_unusual_saved_configuration_does_not_block_other_settings(self) -> None:
        con = NetConsole(self)
        con.set_probe(saved=cfg_lib.netlib.NetRequest("eth0", "static", "10.0.0.5/32", "10.0.0.1", ()))
        ctl = con.controller()
        self.assertEqual(ctl.draft.static_ip_cidr, "10.0.0.5/32")
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(con.change_net.calls, [])

    def test_an_address_in_use_goes_through_on_the_second_apply_of_the_same_values_only(self) -> None:
        con = NetConsole(self)
        in_use = nl.MSG_NOT_CHANGED.format(reason=nl.REASON_ADDRESS_IN_USE.format(address="192.168.50.25", mac="aa:bb:cc:dd:ee:ff"))
        con.change_net.result = lambda *_a, **_k: cfg_lib.NetReport("refused", "ifupdown", in_use, iface="eth0")
        ctl = con.edited()
        allowed = lambda: [kw["allow_address_in_use"] for _args, kw in con.change_net.calls]  # noqa: E731
        con.action(ctl, "act_apply_network")
        ctl.draft.static_ip_cidr = "192.168.50.26/24"
        con.action(ctl, "act_apply_network")
        self.assertEqual(allowed(), [False, False])
        con.action(ctl, "act_apply_network")
        self.assertEqual(allowed(), [False, False, True])

    def test_only_the_address_in_use_can_be_overruled_and_only_while_the_form_is_open(self) -> None:
        in_use = nl.MSG_NOT_CHANGED.format(reason=nl.REASON_ADDRESS_IN_USE.format(address="192.168.50.25", mac="aa:bb:cc:dd:ee:ff"))
        for reason in (nl.REASON_BUSY, nl.REASON_NO_LINK.format(iface="eth0")):
            self.assertFalse(cfg_lib.is_address_in_use(cfg_lib.NetReport("refused", "ifupdown", nl.MSG_NOT_CHANGED.format(reason=reason))))
        for text, overruled in ((in_use, True), (net_report("refused").headline, False)):
            con = NetConsole(self)
            con.change_net.result = lambda *_a, text=text, **_k: cfg_lib.NetReport("refused", "ifupdown", text, iface="eth0")
            ctl = con.edited()
            con.action(ctl, "act_apply_network")
            con.action(ctl, "act_apply_network")
            con.tui.open_configure(ctl)  # left and opened again: the same values are a new question
            for name, value in {**STATIC, "network_iface": "eth0"}.items():
                setattr(ctl.draft, name, value)
            con.action(ctl, "act_apply_network")
            self.assertEqual([kw["allow_address_in_use"] for _args, kw in con.change_net.calls], [False, overruled, False])

    def test_a_refusal_nobody_asked_for_does_not_hold_the_other_settings_back(self) -> None:
        # Apply on a form whose network fields are as the manager has them.
        step = "/etc/network/interfaces cannot be replaced: Permission denied"
        no_gateway = nl.MSG_NOT_CHANGED.format(reason="Invalid Static Gateway IPv4: ''")
        for text, steps, shown in (
            (no_gateway, ["not valid: Invalid Static Gateway IPv4: ''"], no_gateway),  # not said twice
            ("NETWORK NOT CHANGED: a file could not be written (Permission denied)", [step],
             f"NETWORK NOT CHANGED: a file could not be written (Permission denied) | Last step: {step}"),
        ):
            con = NetConsole(self)
            con.host_step()
            con.change_net.result = lambda *_a, text=text, steps=steps, **_k: cfg_lib.NetReport("refused", "", text, steps=list(steps))
            ctl = con.controller()
            ctl.draft.detect_fps, ctl.dirty = 3.0, True
            con.action(ctl, "act_apply_network")
            self.assertEqual(ctl.banner[0], con.tui.BG_WARN)
            self.assertEqual(ctl.banner[1], f"{shown} | hostname set to stub | stub ufw | SAVED & APPLIED: STUB RELOAD DONE")
            self.assertEqual((len(con.apply_net.calls), con.actions_run(), ctl.dirty), (1, ["reload"], False))
            self.assertEqual(cfg_lib.load_all_settings(con.paths).detect_fps, 3.0)
        for status in ("rolled_back", "broken"):  # these did touch the interface
            con = NetConsole(self, status)
            ctl = con.controller()
            con.action(ctl, "act_apply_network")
            self.assertEqual((ctl.banner[0], con.actions_run()), (con.tui.BG_DANGER, []))

    def test_the_result_of_a_network_change_waits_on_the_monitor_too(self) -> None:
        def edit() -> None:
            con.ctl.draft.network_mode, con.ctl.draft.static_ip_cidr = "static", "192.168.50.25/24"
            con.ctl.draft.static_gateway, con.ctl.dirty = "192.168.50.1", True

        said = "NETWORK APPLIED, BUT gateway 192.168.50.1 does not answer"
        for arrow in (RIGHT, b"\x1b[D"):
            con = NetConsole(self, "applied_warn")
            seen: dict[str, str] = {}
            con.run_main(b"4", b"2", edit, ESC, b"s", 70.0, lambda: seen.update(late=con.frames[-1][-1]), arrow, 0.1)
            self.assertIn(said, seen["late"])
            self.assertIn("1/R: RELOAD MODELS", con.frames[-1][-1])  # an arrow key brings the row back that it moves on
        # After the wizard, when the change went through and the reload did not.
        for wizard_exit in ((F10,), (RIGHT, RIGHT, RIGHT, b"\x1b[A", ENTER)):
            con = NetConsole(self, setup_completed=False)
            con.exec_action.result = (con.tui.BG_DANGER, "RELOAD ERROR: boom")
            con.run_main(edit, *wizard_exit, 70.0, 0.1)
            self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", con.frames[-1][0])
            self.assertIn("RELOAD ERROR: boom", con.frames[-1][-1])

    def test_an_inactive_firewall_makes_the_banner_amber_and_comes_first(self) -> None:
        for edited in (True, False):
            con = NetConsole(self)
            con.host_step(UFW_INACTIVE, UFW_INACTIVE)
            ctl = con.edited() if edited else con.controller()
            con.action(ctl, "act_apply_network")
            self.assertEqual(ctl.banner[0], con.tui.BG_WARN)
            self.assertTrue(con.busy)
        # In the wizard too, where the result is shown on the monitor.
        con = NetConsole(self, setup_completed=False)
        con.host_step(UFW_INACTIVE, UFW_INACTIVE)
        seen: dict[str, Any] = {}
        con.run_main(F10, lambda: seen.update(line=con.frames[-1][-1], banner=con.ctl.banner), cols=80, rows=25)
        self.assertEqual(seen["banner"][0], con.tui.BG_WARN)
        self.assertTrue(seen["banner"][1].startswith(UFW_INACTIVE + " | SAVED & APPLIED: "), seen["banner"][1])
        self.assertIn(UFW_INACTIVE, seen["line"])
        self.assertTrue(seen["line"].rstrip().endswith("..."))

    def test_a_failed_reload_stays_red_and_first(self) -> None:
        con = NetConsole(self)
        con.exec_action.result = (con.tui.BG_DANGER, "RELOAD ERROR: boom")
        ctl = con.edited()
        con.action(ctl, "act_apply_network")
        self.assertEqual(ctl.banner[0], con.tui.BG_DANGER)
        self.assertTrue(ctl.banner[1].startswith("SAVED & APPLIED: RELOAD ERROR: boom | NETWORK APPLIED"), ctl.banner[1])

    def test_a_signal_during_the_change_is_answered_after_it(self) -> None:
        con = NetConsole(self)
        ctl = con.edited()
        order: list[str] = []
        self.addCleanup(signal.signal, signal.SIGHUP, signal.signal(signal.SIGHUP, lambda *_a: order.append("handler")))

        def hang_up(*_a: Any, **_k: Any) -> None:
            os.kill(os.getpid(), signal.SIGHUP)
            order.append("change finished")

        con.change_net.side_effect = hang_up
        con.action(ctl, "act_apply_network")
        self.assertEqual(order, ["change finished", "handler"])
        self.assertEqual(con.actions_run(), ["reload"])  # saved and reloaded all the same

    def test_revert(self) -> None:
        for status in ("rolled_back", "broken", "refused"):
            for running in (True, False):
                with self.subTest(status=status, running=running):
                    con = NetConsole(self, setup_completed=running)
                    label = "[ Revert Last Network Change ]"
                    ctl = con.controller()
                    for fields in (ctl.fields_for_tab(1), ctl.fields_for_wizard(0)):
                        self.assertNotIn(label, [f.label for f in fields])
                    con.tui.network_revert_available = lambda _paths: True
                    ctl = con.controller()
                    for fields in (ctl.fields_for_tab(1), ctl.fields_for_wizard(0)):
                        self.assertIn(label, [f.label for f in fields])
                    ctl.draft.detect_fps, ctl.draft.static_ip_cidr, ctl.dirty = 3.0, "10.9.9.9/24", True
                    said = nl.MSG_REVERTED.format(manager="ifupdown", iface="eth0", address="192.168.50.77/24")
                    revert = _Recorder(cfg_lib.NetReport(status, "ifupdown", said, steps=["ifup eth0: exit 0"]))
                    con.tui.revert_network = revert
                    con.action(ctl, "act_revert_network")
                    self.assertEqual(len(revert.calls), 1)
                    good = status == "rolled_back"
                    self.assertEqual(ctl.banner[0], con.tui.BG_OK if good else con.tui.BG_DANGER)
                    self.assertIn(said, ctl.banner[1])
                    self.assertEqual(con.actions_run(), ["reload"] if good and running else [])
                    self.assertEqual(ctl.draft.static_ip_cidr, "" if good else "10.9.9.9/24")
                    self.assertEqual((ctl.draft.detect_fps, ctl.dirty), (3.0, True))  # another unsaved edit

    def test_the_colour_of_a_revert_is_that_of_its_worst_part(self) -> None:
        for warnings, reload_style, want in (
            ([], "BG_OK", "BG_OK"), (["x"], "BG_OK", "BG_WARN"), ([], "BG_WARN", "BG_WARN"),
            ([], "BG_DANGER", "BG_DANGER"), (["x"], "BG_DANGER", "BG_DANGER"),
        ):
            con = NetConsole(self)
            con.tui.revert_network = _Recorder(cfg_lib.NetReport("rolled_back", "ifupdown", "NETWORK REVERTED", list(warnings), iface="eth0"))
            con.exec_action.result = (getattr(con.tui, reload_style), "RELOAD SAID")
            ctl = con.controller()
            con.action(ctl, "act_revert_network")
            self.assertEqual(ctl.banner[0], getattr(con.tui, want), (warnings, reload_style))
            self.assertIn("RELOAD SAID", ctl.banner[1])
            self.assertEqual(ctl.banner_deadline - con.clock.now, 20.0 if want == "BG_OK" else con.tui.NET_RESULT_S)

    def test_the_revert_row_appears_after_a_change_that_failed(self) -> None:
        for status in ("rolled_back", "broken"):
            con = NetConsole(self, status)
            ctl = con.edited()
            self.assertNotIn("act_revert_network", [f.key for f in ctl.fields_for_tab(1)])
            con.tui.network_revert_available = lambda _paths: True  # the change has left a backup
            con.action(ctl, "act_apply_network")
            for fields in (ctl.fields_for_tab(1), ctl.fields_for_wizard(0)):
                self.assertIn("act_revert_network", [f.key for f in fields])


class ConsoleWizardTests(unittest.TestCase):
    def test_an_untouched_wizard_finishes_without_a_network_step(self) -> None:
        con = NetConsole(self, "broken", setup_completed=False)
        con.run_main(F10)
        self.assertEqual(con.change_net.calls, [])
        self.assertTrue(con.meta().setup_completed)
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", con.frames[-1][0])  # the monitor

    def test_the_wizard_does_not_leave_on_red(self) -> None:
        for status in ConsoleApplyTests.BAD:
            with self.subTest(status=status):
                con = NetConsole(self, status, setup_completed=False)
                before: dict[str, bytes] = {}

                def edit() -> None:
                    con.ctl.draft.network_mode, con.ctl.draft.static_ip_cidr = "static", "192.168.50.25/24"
                    con.ctl.draft.static_gateway, con.ctl.wizard_step = "192.168.50.1", 3
                    con.ctl.wizard_pin, con.ctl.dirty = "2580", True
                    before.update(con.on_disk())

                report = (lambda: self.assertIn("NETWORK RESULT", " ".join(con.frames[-1])), ESC) if status == "broken" else ()
                con.run_main(edit, F10, *report, 0.1)
                self.assertIn("SETUP WIZARD", con.frames[-1][0])
                self.assertEqual(con.ctl.wizard_step, 0)
                self.assertEqual(con.ctl.banner[0], con.tui.BG_DANGER)
                self.assertEqual((con.ctl.draft.static_ip_cidr, con.ctl.wizard_pin, con.ctl.dirty), ("192.168.50.25/24", "2580", True))
                self.assertEqual(con.on_disk(), before)  # the PIN included
                self.assertFalse(con.meta().setup_completed)
                self.assertEqual(con.actions_run(), [])

    def test_a_warning_holds_the_wizard_once(self) -> None:
        con = NetConsole(self, "applied_warn", setup_completed=False)
        seen: dict[str, Any] = {}

        def edit() -> None:
            con.ctl.draft.network_mode, con.ctl.draft.static_ip_cidr = "static", "192.168.50.25/24"
            con.ctl.draft.static_gateway, con.ctl.wizard_step, con.ctl.dirty = "192.168.50.1", 3, True

        con.run_main(edit, F10, lambda: seen.update(head=con.frames[-1][0], banner=con.ctl.banner, step=con.ctl.wizard_step), F10)
        self.assertIn("SETUP WIZARD", seen["head"])
        self.assertEqual((seen["banner"][0], seen["step"]), (con.tui.BG_WARN, 0))
        self.assertIn("BUT gateway 192.168.50.1 does not answer", seen["banner"][1])
        self.assertNotIn("SETUP WIZARD", con.frames[-1][0])
        self.assertEqual(len(con.change_net.calls), 1)
        self.assertTrue(con.meta().setup_completed)

    def test_a_late_dhcp_answer_fills_an_untouched_wizard(self) -> None:
        con = NetConsole(self, setup_completed=False, controller_ip="192.168.1.1")
        route = {"now": ("", "", "")}
        con.tui.detect_default_route = lambda: route["now"]
        con.set_probe(saved=nl.NetRequest("eth0", "static", "192.168.10.50/24", "192.168.10.1", ("9.9.9.9",)))
        seen: dict[str, Any] = {}
        look = lambda key: lambda: seen.update({key: (con.ctl.draft.network_iface, con.ctl.draft.controller_ip)})  # noqa: E731
        con.run_main(
            0.1, look("before"), lambda: route.update(now=("eth0", "192.168.10.1", "192.168.10.50")), 6.0, 0.1, look("after"),
            lambda: (setattr(con.ctl.draft, "controller_ip", "10.1.1.1"), setattr(con.ctl, "dirty", True)),
            lambda: route.update(now=("eth9", "10.2.2.1", "10.2.2.2")), 6.0, 6.0, 0.1, look("typed"),
        )
        self.assertEqual(seen["before"], ("", "192.168.1.1"))
        self.assertEqual(seen["after"], ("eth0", "192.168.10.1"))
        self.assertEqual(seen["typed"], ("eth0", "10.1.1.1"))
        self.assertEqual(con.ctl.draft.static_ip_cidr, "192.168.10.50/24")
        self.assertEqual((con.change_net.calls, con.actions_run()), ([], []))

    def test_a_late_dhcp_answer_is_no_edit(self) -> None:
        con = NetConsole(self, "broken", setup_completed=False, controller_ip="192.168.1.1")
        route = {"now": ("", "", "")}
        con.tui.detect_default_route = lambda: route["now"]
        con.set_probe(saved=nl.NetRequest("eth0", "static", "192.168.10.50/24", "192.168.10.1", ("9.9.9.9",)))
        con.run_main(0.1, lambda: route.update(now=("eth0", "192.168.10.1", "192.168.10.50")), 6.0, 0.1, F10)
        self.assertEqual(con.change_net.calls, [])
        self.assertEqual((con.meta().setup_completed, con.meta().static_ip_cidr), (True, "192.168.10.50/24"))

    def test_a_late_dhcp_answer_leaves_a_restored_console_address_alone(self) -> None:
        # The console of the backup may have the very address that is the placeholder of a new unit.
        con = Wired(self, setup_completed=False, controller_ip="192.168.1.1")
        con.tui.detect_default_route = lambda: ("", "", "")
        con.stub_restore(apply=con.report(controller_ip="192.168.1.1"), controller_ip="192.168.1.1")
        con.run_main(
            RIGHT, b"\x1b[A", ENTER, b"y", ENTER,  # step 2, last row
            lambda: setattr(con.tui, "detect_default_route", lambda: ("eth0", "192.168.10.1", "192.168.10.50")), 6.0, 6.0, 0.1,
        )
        self.assertEqual(con.actions_run(), ["reload"])  # the restore did run
        self.assertEqual((con.ctl.draft.network_iface, con.ctl.draft.controller_ip), ("eth0", "192.168.1.1"))

    def test_finish_accepts_an_unusual_configuration_nobody_edited(self) -> None:
        con = NetConsole(self, setup_completed=False)
        con.set_probe(saved=nl.NetRequest("eth0", "static", "10.0.0.5/32", "10.0.0.1", ("10.0.0.1",)))
        self.assertEqual(con.action(con.controller(), "act_finish_wizard"), "exit_to_monitor")
        self.assertEqual(con.change_net.calls, [])

    def test_an_open_editor_is_not_disturbed(self) -> None:
        con = NetConsole(self, setup_completed=False, controller_ip="192.168.1.1")
        con.tui.detect_default_route = lambda: ("", "", "")
        con.run_main(
            ENTER, lambda: self.assertIsNotNone(con.ctl.edit_field),
            lambda: setattr(con.tui, "detect_default_route", lambda: ("eth0", "192.168.10.1", "")), 6.0, 6.0, 0.1,
            lambda: self.assertEqual(con.ctl.draft.controller_ip, "192.168.1.1"),
        )

    def test_an_interrupted_change_is_said(self) -> None:
        said = nl.MSG_INTERRUPTED_BAD.format(iface="eth0")
        for setup_completed in (False, True):
            con = NetConsole(self, setup_completed=setup_completed)
            con.tui.interrupted_network_change = lambda _paths: cfg_lib.NetReport("broken", "ifupdown", said, iface="eth0")
            seen: dict[str, Any] = {}
            if setup_completed:  # the monitor waits for the interface to come up
                con.run_main(1.0, lambda: seen.update(early=" ".join(con.frames[-1])), 70.0, 0.1, cols=160, rows=45)
                self.assertNotIn("INTERRUPTED", seen["early"])
            else:
                con.run_main(0.1, cols=160, rows=45)
            self.assertIn(said, " ".join(" ".join(con.frames[-1]).split()))
            ctl = con.controller()
            con.tui.open_configure(ctl)
            self.assertEqual(ctl.banner, (con.tui.BG_DANGER, said))


class ConsoleFormTests(unittest.TestCase):
    SAVED = nl.NetRequest("eth0", "static", "192.168.50.25/24", "192.168.50.1", ("1.1.1.1", "9.9.9.9"))

    def test_the_form_shows_what_the_manager_saved_and_that_is_no_edit(self) -> None:
        con = NetConsole(self)
        con.set_probe(saved=self.SAVED)
        ctl = con.controller()
        self.assertEqual(
            [getattr(ctl.draft, n) for n in cfg_lib.NETWORK_FIELDS],
            ["eth0", "static", "192.168.50.25/24", "192.168.50.1", "1.1.1.1, 9.9.9.9"],
        )
        self.assertFalse(ctl.network_edited())
        self.assertFalse(ctl.dirty)

    def test_picking_another_interface_shows_its_settings(self) -> None:
        con = NetConsole(self)
        other = nl.NetRequest("eth1", "static", "10.0.0.5/24", "10.0.0.1", ("10.0.0.1",))
        saved = {"eth0": self.SAVED, "eth1": other}
        con.tui.probe_network = lambda _p, iface: cfg_lib.NetProbe("ifupdown", "", saved[iface], iface=iface, backend="ifupdown")
        con.tui.list_network_interfaces = lambda: [{"name": n, "carrier": True, "ipv4": [], "mac": ""} for n in saved]
        ctl = con.controller()
        field = next(f for f in ctl.fields_for_tab(1) if f.key == "network_iface")
        con.tui.toggle_or_begin_edit(ctl, field)
        self.assertEqual((ctl.draft.network_iface, ctl.draft.static_ip_cidr), ("eth1", "10.0.0.5/24"))
        self.assertTrue(ctl.network_edited())
        con.tui.toggle_or_begin_edit(ctl, field)
        self.assertFalse(ctl.network_edited())

    def test_picking_an_interface_with_nothing_saved_shows_dhcp_and_not_the_address_of_the_other(self) -> None:
        con = NetConsole(self)
        saved = {"eth0": self.SAVED, "eth1": None}
        con.tui.probe_network = lambda _p, iface: cfg_lib.NetProbe("ifupdown", "", saved[iface], iface=iface, backend="ifupdown")
        con.tui.list_network_interfaces = lambda: [{"name": n, "carrier": True, "ipv4": [], "mac": ""} for n in saved]
        ctl = con.controller()
        field = next(f for f in ctl.fields_for_tab(1) if f.key == "network_iface")
        con.tui.toggle_or_begin_edit(ctl, field)
        self.assertEqual(ctl.network_values(), ["eth1", "dhcp", "", "", "1.1.1.1, 9.9.9.9"])
        self.assertTrue(ctl.network_edited())
        con.tui.toggle_or_begin_edit(ctl, field)  # and back: the first card as it is saved
        self.assertEqual(ctl.network_values(), ["eth0", "static", "192.168.50.25/24", "192.168.50.1", "1.1.1.1, 9.9.9.9"])
        self.assertFalse(ctl.network_edited())

    def test_naming_a_card_with_nothing_saved_on_a_box_without_a_default_route_is_no_edit(self) -> None:
        con = NetConsole(self)
        con.tui.detect_default_route = lambda: ("", "", "")
        con.set_probe(saved=None)
        meta = cfg_lib.load_appliance_meta(con.paths)  # an address from an earlier life of the unit, and no interface
        meta.network_iface, meta.network_mode, meta.static_ip_cidr, meta.static_gateway = "", "static", "192.168.50.25/24", "192.168.50.1"
        cfg_lib.save_appliance_meta(con.paths, meta)
        ctl = con.controller()
        self.assertEqual(ctl.network_values()[:3], ["", "static", "192.168.50.25/24"])
        field = next(f for f in ctl.fields_for_tab(1) if f.key == "network_iface")
        con.tui.toggle_or_begin_edit(ctl, field)
        self.assertEqual(ctl.network_values(), ["eth0", "dhcp", "", "", "1.1.1.1, 8.8.8.8"])  # as that card is set now
        self.assertFalse(ctl.network_edited(), "naming the card changes nothing on it")

    def test_enter_on_the_interface_undoes_a_refused_edit(self) -> None:
        # Most boxes have one interface: without this the old values had to be typed again from memory.
        for saved in (self.SAVED, nl.NetRequest("eth0", "dhcp")):
            for still_drivable in (True, False):
                con = NetConsole(self, "refused", setup_completed=False)
                con.set_probe(saved=saved)
                ctl = con.controller()
                before = ctl.network_values()
                for name, value in {**STATIC, "network_iface": "eth0", "static_ip_cidr": "192.168.50.31/24", "static_dns": "8.8.4.4"}.items():
                    setattr(ctl.draft, name, value)
                self.assertIsNone(con.action(ctl, "act_finish_wizard"))
                if not still_drivable:
                    con.set_probe(saved=None, reason="two managers now")
                    ctl.probe = None
                row = next(f for f in ctl.fields_for_wizard(0) if f.key == "network_iface")
                con.tui.toggle_or_begin_edit(ctl, row)
                self.assertEqual(ctl.network_values(), before)
                self.assertIn("undoes network edits", row.help_text)
                self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor")
                self.assertEqual(len(con.change_net.calls), 1)

    def test_an_interface_that_cannot_be_driven_is_read_only(self) -> None:
        reason = nl.REASON_NETWORKD_OTHER_IFACE.format(file="/etc/systemd/network/05-keystone-appliance.network", other="enp4s0f1np1")
        con = NetConsole(self, "refused", setup_completed=False)
        con.set_probe(manager="systemd-networkd", backend="networkd", reason=reason, addresses=("192.168.50.77/24",), gateway="192.168.50.1")
        ctl = con.controller()
        self.assertEqual(con.tui.CONFIG_TABS[1][0], "network")
        ctl.tab_idx = 1
        before = [getattr(ctl.draft, n) for n in cfg_lib.NETWORK_FIELDS]
        for wizard, fields in ((True, ctl.fields_for_wizard(0)), (False, ctl.fields_for_tab(1))):
            for f in fields:
                if f.key in ("network_mode", "static_ip_cidr", "static_gateway", "static_dns"):
                    self.assertEqual(f.kind, "info", f.key)
                    self.assertFalse(con.tui.toggle_or_begin_edit(ctl, f))
                    self.assertIsNone(ctl.edit_field)
                    self.assertEqual(ctl.banner, (con.tui.BG_WARN, "NETWORK NOT CHANGED: " + reason))
            for cols, rows in SCREENS:
                ctl.banner = None
                text = " ".join(" ".join(every_row(con.tui, ctl, cols, rows, wizard)).split())
                self.assertIn(f"Network settings are read-only: {reason}. eth0 now has 192.168.50.77/24.", text)
                self.assertIn("192.168.50.77/24", text.split("CIDR", 1)[1])
        self.assertEqual([getattr(ctl.draft, n) for n in cfg_lib.NETWORK_FIELDS], before)
        self.assertFalse(ctl.dirty)
        # The rest of the action still works: hostname and firewall, no network step.
        con.action(ctl, "act_apply_network")
        self.assertEqual((len(con.apply_net.calls), con.change_net.calls), (1, []))

    def test_a_pin_set_or_cleared_is_saved_and_no_unsaved_edit(self) -> None:
        con = NetConsole(self)
        ctl = con.controller()
        row = next(f for f in ctl.fields_for_tab(1) if f.key == "network_iface")
        ctl.edit_field, ctl.edit_buf = con.tui.MenuField("__new_pin__", "New PIN", "secret"), "4321"
        con.tui.commit_inline_edit(ctl)
        self.assertEqual((ctl.draft.pin_enabled, ctl.saved_copy.pin_enabled, ctl.dirty), (True, True, False))
        self.assertTrue(cfg_lib.load_appliance_meta(con.paths).pin_enabled)
        con.tui.toggle_or_begin_edit(ctl, row)  # Enter on the only interface works the flag out from the two copies
        self.assertEqual((ctl.dirty, ctl.draft == ctl.saved_copy), (False, True))
        con.action(ctl, "act_clear_pin")
        self.assertEqual((ctl.draft.pin_enabled, ctl.saved_copy.pin_enabled), (False, False))
        self.assertFalse(cfg_lib.load_appliance_meta(con.paths).pin_enabled)
        con.tui.toggle_or_begin_edit(ctl, row)
        self.assertEqual((ctl.dirty, ctl.draft == ctl.saved_copy), (False, True))
        # A PIN that is refused changes neither copy.
        ctl.edit_field, ctl.edit_buf = con.tui.MenuField("__new_pin__", "New PIN", "secret"), "12"
        con.tui.commit_inline_edit(ctl)
        self.assertEqual((ctl.draft.pin_enabled, ctl.saved_copy.pin_enabled, ctl.banner[0]), (False, False, con.tui.BG_DANGER))

    def test_what_the_tools_say_about_a_card_is_drawn_as_text(self) -> None:
        control = re.compile(r"[\x00-\x1f\x7f-\x9f]")
        colour = re.compile(r"\x1b\[[0-9;]*m")  # the console's own colours; any other sequence must not reach a row
        hostile = "10.0.0.9/24\x1b[2J\x1b[H\rBOO\x07"
        con = NetConsole(self)
        con.set_probe(manager="", backend="", reason="another program configures it", addresses=(hostile,))
        ctl = con.controller()
        ctl.tab_idx = 1
        for cols in (80, 100, 160):
            note = ctl.network_note(cols)
            self.assertTrue(note)
            for line in note:
                self.assertIsNone(control.search(colour.sub("", line)), line)
            self.assertIn("eth0 now has 10.0.0.9/24", " ".join(strip_ansi(line).strip() for line in note))
        name = "en\x1b[2Jp3\x07"
        con.tui.list_network_interfaces = lambda: [{"name": name, "carrier": True, "ipv4": ["10.0.0.9/24\x1b[H"], "mac": ""}]
        ctl = con.controller()
        ctl.tab_idx = 1
        for cols, rows in SCREENS:
            frame = con.tui.render_config_frame(cols, rows, ctl)
            for line in frame:
                self.assertIsNone(control.search(colour.sub("", line)), line)
            self.assertIn("Detected NICs:", " ".join(strip_ansi(line) for line in frame))

    def test_every_message_is_shown_whole_on_every_screen(self) -> None:
        folder = "/etc/keystone-appliance/network-backup/20261224-113000-enp3s0"
        switched_off = nl.MSG_SWITCHED_OFF.format(manager="systemd-networkd", backend="networkd", state_dir="/etc/keystone-appliance")
        texts = (
            nl.busy_message("systemd-networkd") + " THIS CAN TAKE A FEW MINUTES - DO NOT POWER OFF. KEYSTONE RESTARTS AFTERWARDS.",
            nl.MSG_NOT_CHANGED.format(reason=switched_off),
            nl.MSG_BROKEN.format(cause="ifup exited 1: Failed to bring up enp3s0", iface="enp3s0", addresses="no IPv4 address", folder=folder)
            + " | Last step: ifup enp3s0: exit 1",
            net_report("applied_warn").headline + f" | hostname set to keystone-ai | {UFW_INACTIVE} | SAVED & APPLIED: STUB RELOAD DONE",
        )
        con = NetConsole(self)
        con.set_probe(saved=self.SAVED)
        con.tui.network_revert_available = lambda _paths: True
        ctl = con.controller()
        ctl.tab_idx = 1
        for text in texts:
            for cols, rows in SCREENS:
                for wizard in (True, False):
                    fields = ctl.fields_for_wizard(0) if wizard else ctl.fields_for_tab(1)
                    for ctl.row_idx in range(len(fields)):
                        ctl.set_banner(con.tui.BG_WARN, text, 600)
                        plain = every_row(con.tui, ctl, cols, rows, wizard)
                        self.assertEqual((len(plain), {len(ln) for ln in plain}), (rows, {cols}))
                        shown = " ".join(" ".join(plain).split())
                        self.assertIn(text, shown)
                        self.assertIn(fields[ctl.row_idx].help_text, shown)  # wrapped, never cut
                        for f in fields:
                            self.assertIn(f.label[:30], shown)


class ConsoleAdvertiseTests(unittest.TestCase):
    def advertise(self, con: Console) -> tuple[str, str]:
        env = cfg_lib.read_env_map(con.paths.env_path)
        return env.get("KEYSTONE_DEVICE_ADVERTISE_IP", ""), env.get("KEYSTONE_DEVICE_ADVERTISE_IP_AUTO", "")

    def test_the_form_does_not_fill_the_address_in(self) -> None:
        for setup_completed in (True, False):
            con = NetConsole(self, setup_completed=setup_completed)
            ctl = con.controller()
            self.assertEqual(ctl.draft.advertise_ip, "")
            helps = [f.help_text for f in (*ctl.fields_for_tab(0), *ctl.fields_for_wizard(0)) if f.key == "advertise_ip"]
            self.assertEqual(helps, [DRAFT_ADVERTISE_HELP] * 2)

    def test_a_later_save_does_not_put_an_address_of_before_the_reload_back(self) -> None:
        con = NetConsole(self)

        def reload_follows_the_lease(*_a: Any, **_k: Any) -> None:
            cfg_lib.update_env_file(
                con.paths.env_path, {"KEYSTONE_DEVICE_ADVERTISE_IP": "192.168.50.99", "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO": "1"}
            )

        con.exec_action.side_effect = reload_follows_the_lease
        ctl = con.controller()
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        # Blank while gpu-autoconfig chooses it, whatever the reload has just written.
        self.assertEqual((ctl.draft.advertise_ip, ctl.saved_copy.advertise_ip, ctl.dirty), ("", "", False))
        self.assertEqual(self.advertise(con), ("192.168.50.99", "1"))
        con.exec_action.side_effect = None
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(self.advertise(con), ("192.168.50.99", "1"))  # still automatic

    def test_an_address_moved_since_the_form_was_opened_is_not_pinned_to_the_old_one(self) -> None:
        # At boot keystone.service runs gpu-autoconfig while the wizard is already open.
        for setup_completed in (True, False):
            con = NetConsole(self, setup_completed=setup_completed)
            auto = {"KEYSTONE_DEVICE_ADVERTISE_IP": "192.168.50.77", "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO": "1"}
            cfg_lib.update_env_file(con.paths.env_path, auto)
            ctl = con.controller()
            cfg_lib.update_env_file(con.paths.env_path, {**auto, "KEYSTONE_DEVICE_ADVERTISE_IP": "192.168.50.99"})
            self.assertTrue(con.tui.save_and_reload_stack(ctl))
            self.assertEqual(self.advertise(con), ("192.168.50.99", "1"))

    def test_a_refused_save_does_not_make_the_address_of_that_moment_a_typed_one(self) -> None:
        # The address moves twice while the form is open, and the save in between is refused for another field.
        for setup_completed in (True, False):
            con = NetConsole(self, setup_completed=setup_completed)
            self.follow(con, "192.168.50.40")
            ctl = con.controller()
            self.follow(con, "192.168.50.77")
            good, ctl.draft.controller_ip, ctl.dirty = ctl.draft.controller_ip, "not an address", True
            self.assertFalse(con.tui.save_and_reload_stack(ctl))
            self.assertIn("VALIDATION ERROR", ctl.banner[1])
            self.follow(con, "192.168.50.99")
            ctl.draft.controller_ip = good
            self.assertTrue(con.tui.save_and_reload_stack(ctl))
            self.assertEqual(self.advertise(con), ("192.168.50.99", "1"))  # still automatic, and the newest one

    def test_an_address_typed_before_a_refused_save_is_still_pinned_by_the_next(self) -> None:
        con = NetConsole(self)
        self.follow(con, "192.168.50.40")
        ctl = con.controller()
        good = ctl.draft.controller_ip
        ctl.draft.advertise_ip, ctl.draft.controller_ip, ctl.dirty = "192.168.50.60", "not an address", True
        self.assertFalse(con.tui.save_and_reload_stack(ctl))
        self.follow(con, "192.168.50.99")
        ctl.draft.controller_ip = good
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(self.advertise(con), ("192.168.50.60", "0"))

    def follow(self, con: Console, address: str) -> None:
        """What the gpu-autoconfig of a reload writes when the lease has changed."""
        cfg_lib.update_env_file(
            con.paths.env_path, {"KEYSTONE_DEVICE_ADVERTISE_IP": address, "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO": "1"}
        )

    def test_a_restore_keeps_what_was_typed_and_not_an_older_automatic_address(self) -> None:
        for setup_completed in (True, False):
            con = Wired(self, setup_completed=setup_completed)
            self.follow(con, "192.168.50.40")
            con.tui.detect_default_route = lambda: ("", "", "")
            ctl = con.controller()
            self.assertEqual((ctl.draft.advertise_ip, ctl.draft.network_iface), ("", ""))
            ctl.draft.system_hostname, ctl.dirty = "typed-host", True

            def reload(*_a: Any, **_k: Any) -> None:
                self.follow(con, "192.168.50.99")
                con.tui.detect_default_route = lambda: ("eth0", "192.168.50.1", "192.168.50.99")

            con.exec_action.side_effect = reload
            con.stub_restore()
            con.action(ctl, "act_usb_restore")
            con.tui.run_usb_restore(ctl, con.busy.append)
            self.assertEqual(
                (ctl.draft.advertise_ip, ctl.draft.network_iface, ctl.draft.system_hostname, ctl.dirty),
                ("", "eth0", "typed-host", True),
            )
            self.assertTrue(con.tui.save_and_reload_stack(ctl))
            self.assertEqual(self.advertise(con), ("192.168.50.99", "1"))

    def test_a_restore_on_an_untouched_form_with_a_new_lease_leaves_no_edit_behind(self) -> None:
        con = Wired(self, setup_completed=True)
        self.follow(con, "192.168.50.40")
        con.exec_action.side_effect = lambda *_a, **_k: self.follow(con, "192.168.50.99")
        con.stub_restore()
        seen: dict[str, Any] = {}
        con.run_main(b"4", b"7", b"\x1b[B", b"\x1b[B", ENTER, b"y", ENTER, lambda: seen.update(head=con.frames[-1][0]), b"s", 0.1)
        self.assertNotIn("UNSAVED EDITS", seen["head"])
        self.assertEqual(con.actions_run(), ["reload", "reload"])  # the restore's and the save's
        self.assertEqual(self.advertise(con), ("192.168.50.99", "1"))

    def test_the_form_follows_the_reload_after_an_adoption_reset(self) -> None:
        con = NetConsole(self)
        ctl = con.controller()
        con.tui.factory_reset_adoption_identity = _Recorder(None)

        def reload(*_a: Any, **_k: Any) -> None:  # its gpu-autoconfig follows a new lease and moves the GPU assignment
            self.follow(con, "192.168.50.99")
            cfg_lib.update_env_file(con.paths.env_path, {"KEYSTONE_GPU_PIN_MODE": "manual", "KEYSTONE_VISIBLE_DEVICES": "GPU-after-reload"})

        con.exec_action.side_effect = reload
        con.tui.run_adoption_reset(ctl, con.busy.append)
        self.assertEqual((ctl.draft.advertise_ip, ctl.saved_copy.advertise_ip, ctl.dirty), ("", "", False))  # automatic: blank
        self.assertEqual((ctl.draft.keystone_gpu_uuid, ctl.saved_copy.keystone_gpu_uuid), ("GPU-after-reload", "GPU-after-reload"))
        self.assertEqual(self.advertise(con), ("192.168.50.99", "1"))

    def test_typing_the_address_that_is_automatic_now_pins_it(self) -> None:
        for setup_completed in (True, False):
            con = NetConsole(self, setup_completed=setup_completed)
            self.follow(con, "192.168.50.40")
            ctl = con.controller()
            self.assertEqual(ctl.draft.advertise_ip, "")
            ctl.draft.advertise_ip, ctl.dirty = "192.168.50.40", True
            self.assertTrue(con.tui.save_and_reload_stack(ctl))
            self.assertEqual(self.advertise(con), ("192.168.50.40", "0"))
            self.assertEqual((ctl.draft.advertise_ip, ctl.saved_copy.advertise_ip, ctl.dirty), ("192.168.50.40", "192.168.50.40", False))

    def test_typed_and_blanked(self) -> None:
        con = NetConsole(self)
        ctl = con.controller()
        ctl.draft.advertise_ip = "192.168.50.7"
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(self.advertise(con), ("192.168.50.7", "0"))
        ctl.draft.advertise_ip = ""
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(self.advertise(con)[0], "")


class ConsoleOnABoxTests(HostCase):
    """The console with the real library and network module on a fake box."""

    def console(self, box: boxes.FakeBox, **kw: Any) -> tuple[Console, cfg_lib.AppliancePaths]:
        paths = self.host(box)
        con = Console(self, **kw)
        con.paths = paths
        s = self.settings(paths, setup_completed=kw["setup_completed"], controller_ip="192.168.50.1")
        cfg_lib.save_all_settings(paths, s)
        for name in (
            "apply_network", "probe_network", "apply_host_network_and_firewall", "revert_network", "network_revert_available",
            "interrupted_network_change",
        ):
            setattr(con.tui, name, getattr(cfg_lib, name))
        con.tui.detect_default_route = lambda: (IFACE, "192.168.50.1", "")
        con.tui.list_network_interfaces = lambda: [{"name": IFACE, "carrier": True, "ipv4": [], "mac": ""}]
        self.runner.calls.clear()
        return con, paths

    def test_an_untouched_wizard_emits_no_changing_network_command(self) -> None:
        for box in (self.debian, lambda: self.debian(boxes.DEBIAN_STATIC, live=("192.168.50.9/24", False))):
            con, paths = self.console(box(), setup_completed=False)
            before = self.interfaces.read_text(encoding="utf-8")
            con.run_main(0.1, 6.0, 6.0, F10)
            self.assertEqual(self.runner.box.changed(), [])
            self.assertEqual(self.interfaces.read_text(encoding="utf-8"), before)
            self.assertTrue(cfg_lib.load_appliance_meta(paths).setup_completed)

    def test_apply_with_only_a_hostname_and_a_firewall_edit_on_a_box_without_a_gateway(self) -> None:
        text = boxes.DEBIAN_STATIC.replace("\tgateway 192.168.50.1\n", "")  # a closed camera network
        con, paths = self.console(self.debian(text, live=("192.168.50.9/24", False)), setup_completed=True)
        ctl = con.controller()
        self.assertEqual((ctl.draft.static_ip_cidr, ctl.draft.static_gateway), ("192.168.50.9/24", ""))
        ctl.draft.system_hostname, ctl.draft.ssh_enabled, ctl.dirty = "nvr-box", False, True
        con.action(ctl, "act_apply_network")
        self.assertEqual(ctl.banner[0], con.tui.BG_WARN)
        self.assertTrue(ctl.banner[1].startswith("NETWORK NOT CHANGED: Invalid Static Gateway IPv4: '' | hostname set to nvr-box"), ctl.banner[1])
        self.assertIn(["/usr/sbin/ufw", "delete", "allow", "22/tcp"], self.runner.calls)
        self.assertEqual((self.runner.box.changed(), con.actions_run(), ctl.dirty), ([], ["reload"], False))
        self.assertEqual(self.interfaces.read_text(encoding="utf-8"), text)
        self.assertFalse(cfg_lib.load_all_settings(paths).ssh_enabled)
        # The same form with an edited address is refused as before.
        ctl.draft.static_ip_cidr = "192.168.50.31/24"
        self.assertFalse(con.tui.save_and_reload_stack(ctl, apply_net=True, network_action=True))
        self.assertEqual((ctl.banner[0], cfg_lib.load_appliance_meta(paths).static_ip_cidr), (con.tui.BG_DANGER, "192.168.50.9/24"))

    def host_commands(self) -> list[str]:
        """hostnamectl and the ufw rules since the last look (the allows without their comments)."""
        seen = [
            " ".join(c[1 : c.index("comment")] if "comment" in c else c[1:]) if c[0] == "/usr/sbin/ufw" else " ".join(c)
            for c in self.runner.calls if c[0] in ("hostnamectl", "/usr/sbin/ufw")
        ]
        self.runner.calls.clear()
        return seen

    @staticmethod
    def allows(console: str = "192.168.50.1", *peers: str) -> list[str]:
        rules = [f"allow from {src} to any port {port} proto tcp" for src in (console, *peers) for port in ("8080", "443", "5432")]
        return [*rules, f"allow from {console.rsplit('.', 1)[0]}.0/24 to any port 10001 proto udp"]

    def test_s_on_the_tabs_applies_an_edited_hostname_firewall_switch_console_or_peer(self) -> None:
        # Tab 2 rows: hostname, interface, mode, address, gateway, DNS, SSH, LAN web. Tab 1: Protect address first.
        on, off = ["allow 22/tcp", "delete allow 8088/tcp"], ["delete allow 22/tcp", "delete allow 8088/tcp"]
        for label, keys, hostname, rules, synced in (
            ("SSH off", (b"2", DOWN * 6, ENTER), "debian", [*self.allows(), *off], "192.168.50.1"),
            ("LAN web on", (b"2", DOWN * 7, ENTER), "debian", [*self.allows(), "allow 22/tcp", "allow 8088/tcp"], "192.168.50.1"),
            ("hostname", (b"2", ENTER, CTRL_U, b"nvr-new", ENTER), "nvr-new", [*self.allows(), *on], "192.168.50.1"),
            ("Protect address", (b"1", ENTER, CTRL_U, b"192.168.60.2", ENTER), "debian", [*self.allows("192.168.60.2"), *on], "192.168.60.2"),
        ):
            for at_the_discard_question in (False, True):
                with self.subTest(edit=label, at_the_discard_question=at_the_discard_question):
                    self.doCleanups()
                    self.setUp()
                    (self.root / "etc").mkdir(exist_ok=True)
                    (self.root / "etc/hostname").write_text("debian\n", encoding="utf-8")
                    con, paths = self.console(self.debian(), setup_completed=True)
                    save = (ESC, 0.3, b"s") if at_the_discard_question else (b"s",)
                    con.run_main(0.1, b"4", *keys, *save, 0.1)
                    self.assertEqual(self.host_commands(), [f"hostnamectl set-hostname {hostname}", *rules])
                    self.assertEqual(
                        con.ctl.banner[1],
                        f"SAVED & APPLIED: STUB RELOAD DONE | hostname set to {hostname} | ufw synced for Protect {synced}",
                    )
                    self.assertEqual((self.root / "etc/hostname").read_text(encoding="utf-8").strip(), hostname)
                    self.assertEqual(self.kernel_name.read_text(encoding="utf-8").strip(), hostname)
                    self.assertEqual((con.ctl.draft.system_hostname, con.ctl.dirty), (hostname, False))
                    self.assertEqual(con.actions_run(), ["reload"])
                    self.assertEqual(self.runner.box.changed(), [], "no network command for a save without a network edit")

    def test_a_save_without_such_an_edit_runs_no_hostname_or_firewall_command(self) -> None:
        (self.root / "etc").mkdir(exist_ok=True)
        (self.root / "etc/hostname").write_text("debian\n", encoding="utf-8")
        con, paths = self.console(self.debian(), setup_completed=True)
        ctl = con.controller()
        self.assertTrue(con.tui.save_and_reload_stack(ctl))  # nothing edited
        ctl.draft.device_enabled, ctl.draft.advertise_ip, ctl.dirty = not ctl.draft.device_enabled, "192.168.50.77", True
        self.assertTrue(con.tui.save_and_reload_stack(ctl))  # edits the hostname and firewall step does not work from
        self.assertEqual((self.host_commands(), ctl.banner[1]), ([], "SAVED & APPLIED: STUB RELOAD DONE"))
        self.assertEqual(con.tui.HOST_STEP_FIELDS, ("system_hostname", "controller_ip", "trusted_peers", "ssh_enabled", "web_lan_enabled"))
        for name in con.tui.HOST_STEP_FIELDS:  # each of them alone is enough
            ctl = con.controller()
            value = getattr(ctl.draft, name)
            edited = {"system_hostname": "nvr-two", "controller_ip": "192.168.50.2", "trusted_peers": "10.0.0.2"}.get(name, not value)
            setattr(ctl.draft, name, edited)
            ctl.dirty = True
            self.assertTrue(con.tui.save_and_reload_stack(ctl), name)
            self.assertTrue(self.host_commands(), name)

    def test_a_replaced_console_loses_its_rules_at_the_save_that_replaces_it(self) -> None:
        (self.root / "etc").mkdir(exist_ok=True)
        (self.root / "etc/hostname").write_text("debian\n", encoding="utf-8")
        con, paths = self.console(self.debian(), setup_completed=True)
        ctl = con.controller()
        con.action(ctl, "act_apply_network")  # the unit's firewall as the Apply row leaves it
        self.host_commands()
        ctl.draft.controller_ip, ctl.draft.trusted_peers, ctl.dirty = "192.168.60.2", "10.0.0.2", True
        self.assertTrue(con.tui.save_and_reload_stack(ctl))
        self.assertEqual(
            self.host_commands(),
            [
                "hostnamectl set-hostname debian", *self.allows("192.168.60.2", "10.0.0.2"), "allow 22/tcp", "delete allow 8088/tcp",
                *(f"delete allow from 192.168.50.1 to any port {port} proto tcp" for port in ("8080", "443", "5432")),
                "delete allow from 192.168.50.0/24 to any port 10001 proto udp",
            ],
        )

    def test_an_unedited_address_that_another_device_has_can_still_be_taken_over(self) -> None:
        # Saved static, but not live, and somebody else answers for it.
        box = self.debian(boxes.DEBIAN_STATIC)
        box.neigh["192.168.50.9"] = ("REACHABLE", "aa:bb:cc:dd:ee:ff")
        con, _paths = self.console(box, setup_completed=True)
        ctl = con.controller()
        con.action(ctl, "act_apply_network")
        self.assertIn("Apply again to use it anyway.", ctl.banner[1])
        self.assertEqual((ctl.banner[0], box.changed()), (con.tui.BG_WARN, []))
        con.action(ctl, "act_apply_network")
        self.assertEqual(box.addrs[IFACE], [("192.168.50.9/24", False)], ctl.banner[1])

    def test_change_and_revert_from_the_network_tab(self) -> None:
        con, paths = self.console(self.debian(), setup_completed=True)
        ctl = con.controller()
        self.assertEqual((ctl.draft.network_iface, ctl.draft.network_mode), (IFACE, "dhcp"))
        for name, value in STATIC.items():
            setattr(ctl.draft, name, value)
        ctl.dirty = True
        con.action(ctl, "act_apply_network")
        self.assertEqual(ctl.banner[0], con.tui.BG_OK, ctl.banner[1])
        self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.25/24", False)])
        self.assertEqual(ctl.draft.static_ip_cidr, "192.168.50.25/24")
        self.assertFalse(ctl.network_edited())
        self.assertTrue(ctl.can_revert_network)
        con.action(ctl, "act_revert_network")
        self.assertEqual(ctl.banner[0], con.tui.BG_OK, ctl.banner[1])
        self.assertEqual(ctl.draft.network_mode, "dhcp")
        self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.77/24", True)])


# ---------------------------------------------------------------------------
# keystone-config-ctl
# ---------------------------------------------------------------------------

class CommandLineTests(HostCase):
    def setUp(self) -> None:
        super().setUp()
        saved_path = list(sys.path)  # the script puts the installed library's directory in front
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), saved_path))
        spec = importlib.util.spec_from_file_location("keystone_config_ctl_wire_network", BIN_DIR / "keystone-config-ctl.py")
        assert spec and spec.loader
        self.ctl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ctl)
        self.assertIs(self.ctl.apply_network, cfg_lib.apply_network)

    def run_ctl(self, paths: cfg_lib.AppliancePaths, *args: str, ssh: str = "") -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        # Without SSH_CONNECTION the script looks at its parents, and the tests may well run in an SSH session.
        env = {"SSH_CONNECTION": f"10.9.9.9 50000 {ssh or '203.0.113.1'} 22"}
        with mock.patch.object(self.ctl, "AppliancePaths", lambda: paths), mock.patch.dict(os.environ, env):
            with mock.patch.object(sys, "argv", ["keystone-config-ctl", *args]):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    try:
                        rc = self.ctl.main()
                    except SystemExit as exc:
                        rc = exc.code if isinstance(exc.code, int) else 1
                        if isinstance(exc.code, str):
                            err.write(exc.code + "\n")
        return rc, out.getvalue(), err.getvalue()

    SET = ("set", *(f"{k}={v}" for k, v in STATIC.items()))

    def disk(self) -> dict[str, bytes]:
        return {str(p): p.read_bytes() for p in sorted(self.top.rglob("*")) if p.is_file() and not p.is_symlink()}

    def test_a_second_card_with_nothing_saved_gets_dhcp_and_not_the_address_of_the_first(self) -> None:
        # systemd-networkd: enp3s0 static 192.168.50.9/24; enp4s0 has a .network file without IPv4 settings.
        (self.root / "sys/class/net/enp4s0").mkdir(parents=True)
        (self.root / "sys/class/net/enp4s0/carrier").write_text("1\n", encoding="utf-8")
        box = boxes.FakeBox(self.root, set(boxes.NETWORKD_TOOLS))
        second = "[Match]\nName=enp4s0\n\n[Network]\nLinkLocalAddressing=ipv6\n"
        for name, text in {"20-wired.network": boxes.ARCHINSTALL_MANUAL, "30-second.network": second}.items():
            (self.root / "etc/systemd/network" / name).write_text(text, encoding="utf-8")
        self.stub_resolver(absolute=True)
        box.types["enp4s0"] = "ether"
        box.netd_active = True
        box.boot()
        box.neigh["192.168.50.1"] = ("REACHABLE", boxes.GW_MAC)
        paths = self.host(box)
        probe = cfg_lib.probe_network(paths, "enp4s0")
        self.assertEqual((probe.drivable, probe.saved), (True, None))
        s = self.settings(paths, network_iface=IFACE, setup_completed=True)
        cfg_lib.prefill_network(s, cfg_lib.probe_network(paths, IFACE))
        self.assertEqual(s.static_ip_cidr, "192.168.50.9/24")
        cfg_lib.save_all_settings(paths, s)
        rc, out, _err = self.run_ctl(paths, "set", "network_iface=enp4s0", "--apply-network", "--yes")
        self.assertEqual(rc, 3, out)  # applied, with the warning that the first card still has its default route
        self.assertEqual(box.addrs, {IFACE: [("192.168.50.9/24", False)], "enp4s0": [("192.168.50.77/24", True)]})
        meta = cfg_lib.load_appliance_meta(paths)
        self.assertEqual([getattr(meta, name) for name in cfg_lib.NETWORK_FIELDS], ["enp4s0", "dhcp", "", "", "192.168.50.1"])
        ours = (self.root / nl.NETWORKD_FILE.lstrip("/")).read_text(encoding="utf-8")
        self.assertIn("Name=enp4s0", ours)
        self.assertNotIn("192.168.50.9", ours)

    def test_network_fields_are_not_stored_without_being_applied(self) -> None:
        paths = self.host()
        before = self.disk()
        rc, out, err = self.run_ctl(paths, *self.SET, "detect_fps=3.0")
        self.assertEqual((rc, out), (2, ""))
        self.assertEqual(
            err, "Network settings are stored only after they have been applied and confirmed; add --apply-network.\n"
        )
        self.assertEqual(self.disk(), before)
        self.assertEqual(self.run_ctl(paths, "set", "detect_fps=3.0")[0], 0)
        self.assertEqual(cfg_lib.load_all_settings(paths).detect_fps, 3.0)

    def test_validation_errors_are_one_line(self) -> None:
        paths = self.host()
        for pair, said in (
            ("detect_fps=abc", "detect_fps must be a number, got 'abc'"),
            ("face_det_size=1.5", "face_det_size must be a whole number, got '1.5'"),
            ("static_ip_cidr=10.0.0.5/32", None),
            ("controller_ip=nonsense", None),
        ):
            before = self.disk()
            args = ["set", pair, *(["network_mode=static", "static_gateway=10.0.0.1", "--apply-network"] if "cidr" in pair else [])]
            rc, out, err = self.run_ctl(paths, *args)
            self.assertEqual((rc, out), (1, ""), pair)
            self.assertEqual(len(err.splitlines()), 1, err)
            self.assertNotIn("Traceback", err)
            if said:
                self.assertEqual(err, said + "\n")
            self.assertEqual(self.disk(), before)
        self.assertEqual(self.runner.changing(), [])

    def test_exit_status_and_saving(self) -> None:
        cases = (
            ("applied", (), 0, True), ("gateway silent", (), 1, False), ("gateway silent", ("--keep-unreachable",), 3, True),
            ("switched off", (), 1, False), ("address in use", (), 1, False), ("address in use", ("--allow-address-in-use",), 0, True),
        )
        for what, extra, status, saved in cases:
            with self.subTest(what=what, extra=extra):
                box = self.debian()
                paths = self.host(box, switched_on="none" if what == "switched off" else "all")
                (self.state / "appliance.json").unlink(missing_ok=True)
                if what == "gateway silent":
                    box.neigh = {"192.168.50.1": ("FAILED", "")}
                if what == "address in use":
                    box.neigh["192.168.50.25"] = ("REACHABLE", "aa:bb:cc:dd:ee:ff")
                rc, out, err = self.run_ctl(paths, *self.SET, "detect_fps=3.0", "--apply-network", *extra)
                self.assertEqual((rc, err), (status, ""), out)
                self.assertEqual("Saved settings successfully." in out, saved)
                self.assertEqual(cfg_lib.load_appliance_meta(paths).static_ip_cidr, "192.168.50.25/24" if saved else "")
                if not saved:
                    self.assertTrue(out.startswith("NETWORK NOT "), out)
                    self.assertFalse(any(c[0] == "hostnamectl" for c in self.runner.calls))
                if what == "gateway silent" and not saved:
                    self.assertGreater(out.count("\nStep: "), 1)  # every step, not only the last
                if what == "address in use" and not saved:
                    self.assertIn("repeat with --allow-address-in-use", out)

    def test_json(self) -> None:
        paths = self.host()
        rc, out, _err = self.run_ctl(paths, *self.SET, "--apply-network", "--json")
        result = json.loads(out)
        self.assertEqual((rc, result["status"], result["saved"], result["iface"]), (0, "applied", True, IFACE))
        self.assertEqual(result["firewall"], ["ufw synced for Protect 192.168.50.1"])

    def test_apply_without_a_network_field_leaves_the_network_alone(self) -> None:
        paths = self.host()
        rc, out, _err = self.run_ctl(paths, "set", "system_hostname=nvr-box", "--apply-network")
        self.assertEqual((rc, self.runner.box.changed()), (0, []))
        self.assertIn("hostname set to nvr-box", out)

    def test_a_session_through_the_interface_needs_yes(self) -> None:
        paths = self.host()
        before = self.disk()
        rc, out, err = self.run_ctl(paths, *self.SET, "--apply-network", ssh="192.168.50.77")
        self.assertEqual((rc, out), (2, ""))
        self.assertIn(f"This session arrives through {IFACE}.", err)
        self.assertIn(str(self.state / "network-last-apply.json"), err)
        self.assertEqual((self.runner.changing(), self.disk()), ([], before))
        # Nothing would change: no question. The IPv6-mapped form names the same address.
        self.assertEqual(self.run_ctl(paths, "set", "network_mode=dhcp", "--apply-network", ssh="192.168.50.77")[0], 0)
        self.assertEqual(self.run_ctl(paths, *self.SET, "--apply-network", ssh="::ffff:192.168.50.77")[0], 2)
        self.assertEqual(self.run_ctl(paths, *self.SET, "--apply-network", "--yes", ssh="192.168.50.77")[0], 0)

    def test_a_session_over_ipv6_needs_yes_too(self) -> None:
        paths = self.host()
        table = self.root / "proc/net/if_inet6"
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text(
            "00000000000000000000000000000001 01 80 10 80       lo\n"
            f"fe80000000000000be2411fffe000001 02 40 20 80   {IFACE}\n"
            f"20010db8000000000000000000000025 02 40 00 80   {IFACE}\n"
            "20010db8000000010000000000000025 03 40 00 80   enp4s0\n", encoding="ascii",
        )
        for ssh in (f"fe80::be24:11ff:fe00:1%{IFACE}", "2001:db8::25"):
            rc, _out, err = self.run_ctl(paths, *self.SET, "--apply-network", ssh=ssh)
            self.assertEqual((rc, self.runner.changing()), (2, []), ssh)
            self.assertIn(f"This session arrives through {IFACE}.", err)
        self.assertEqual(self.run_ctl(paths, *self.SET, "--apply-network", ssh="2001:db8:0:1::25")[0], 0)  # through another one

    def test_no_question_about_a_change_that_is_refused_anyway(self) -> None:
        paths = self.host(switched_on="networkd")
        rc, out, err = self.run_ctl(paths, *self.SET, "--apply-network", ssh="192.168.50.77")
        self.assertEqual((rc, err), (1, ""))
        self.assertIn("switched off", out)

    def test_a_save_that_fails_after_the_change_says_both(self) -> None:
        for as_json in (False, True):
            paths = self.host()
            with mock.patch.object(self.ctl, "save_all_settings", side_effect=OSError(28, "No space left on device")):
                rc, out, err = self.run_ctl(paths, *self.SET, "--apply-network", *(["--json"] if as_json else []))
            self.assertEqual((rc, err), (1, ""))
            self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.25/24", False)])
            self.assertFalse(any(c[0] == "hostnamectl" for c in self.runner.calls))
            if as_json:
                result = json.loads(out)
                self.assertEqual((result["status"], result["saved"]), ("applied", False))
                self.assertIn("No space left on device", result["save_error"])
            else:
                self.assertTrue(out.startswith("NETWORK APPLIED through ifupdown"), out)
                self.assertIn("\nSAVE ERROR: [Errno 28] No space left on device\n", out)
                self.assertNotIn("Saved settings", out)

    def test_a_save_that_fails_in_a_way_nobody_listed_still_reports_the_network(self) -> None:
        class Damaged(Exception):  # like PyYAML's error for a config.yaml damaged by hand: no OSError, no ValueError
            pass

        said = "while scanning a quoted scalar found unexpected end of stream"
        for as_json in (False, True):
            paths = self.host()
            failure = Damaged("while scanning a quoted scalar\nfound unexpected end of stream")
            with mock.patch.object(self.ctl, "save_all_settings", side_effect=failure):
                rc, out, err = self.run_ctl(paths, *self.SET, "--apply-network", *(["--json"] if as_json else []))
            self.assertEqual((rc, err), (1, ""))
            self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.25/24", False)])
            self.assertFalse(any(c[0] == "hostnamectl" for c in self.runner.calls))
            if as_json:
                result = json.loads(out)
                self.assertEqual((result["status"], result["saved"], result["save_error"]), ("applied", False, said))
            else:
                self.assertTrue(out.startswith("NETWORK APPLIED through ifupdown"), out)
                self.assertIn(f"\nSAVE ERROR: {said}\n", out)
                self.assertNotIn("Saved settings", out)

    @unittest.skipIf(_yaml is None, "PyYAML not installed: the library cannot check config.yaml")
    def test_a_config_yaml_damaged_by_hand_does_not_hide_the_network_change(self) -> None:
        paths = self.host()
        with paths.config_path.open("a", encoding="utf-8") as config:
            config.write('\nleft_open: "no closing quote\n')
        rc, out, err = self.run_ctl(paths, *self.SET, "--apply-network")
        self.assertEqual((rc, err), (1, ""))
        self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.25/24", False)])  # in force all the same
        self.assertTrue(out.startswith("NETWORK APPLIED through ifupdown"), out)
        self.assertEqual(len([line for line in out.splitlines() if line.startswith("SAVE ERROR: ")]), 1, out)
        self.assertNotIn("Saved settings", out)
        self.assertEqual(cfg_lib.load_appliance_meta(paths).network_mode, "dhcp")  # and nothing of it was saved

    def test_net_revert_says_so_when_the_pinned_address_has_left_the_box(self) -> None:
        warning = "Warning: Advertise IP 192.168.50.25 is not an address of this box"
        paths = self.host()
        rc, out, _err = self.run_ctl(paths, *self.SET, "advertise_ip=192.168.50.25", "--apply-network")
        self.assertEqual(rc, 0, out)
        self.assertNotIn(warning, out)  # here it is the box's own address
        rc, out, _err = self.run_ctl(paths, "net-revert")
        self.assertEqual(rc, 0, out)
        self.assertTrue(out.startswith("NETWORK REVERTED through ifupdown"), out)
        self.assertIn(warning, out.splitlines())
        env = cfg_lib.read_env_map(paths.env_path)
        self.assertEqual((env["KEYSTONE_DEVICE_ADVERTISE_IP"], env["KEYSTONE_DEVICE_ADVERTISE_IP_AUTO"]), ("192.168.50.25", "0"))

    def test_net_status_sends_an_account_that_cannot_read_the_state_folder_to_sudo(self) -> None:
        if os.geteuid() == 0:
            self.skipTest("root reads every folder")
        paths = self.host(switched_on="ifupdown")
        self.assertIn("The tty1 Network step changes it through ifupdown.", self.run_ctl(paths, "net-status", "--line")[1])
        # The installer keeps the folder at 0700 root: to another account the switch file reads as empty, and the
        # status would say "switched off" of a back end that is on, and name the line to add that is already there.
        # A unit that has no state folder yet is not sent to sudo: there is nothing that root could read either.
        aside = self.state.with_name(self.state.name + ".aside")
        self.state.rename(aside)
        try:
            rc, out, err = self.run_ctl(paths, "net-status", "--line")
        finally:
            aside.rename(self.state)
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("tty1", out)
        self.addCleanup(self.state.chmod, 0o755)
        # No access at all, a folder that can be listed and not entered, and one that can be entered and not listed
        for mode in (0o000, 0o444, 0o111):
            self.state.chmod(mode)
            for args in (("net-status",), ("net-status", "--line"), ("net-status", "--json")):
                with self.subTest(mode=oct(mode), args=args):
                    rc, out, err = self.run_ctl(paths, *args)
                    self.assertEqual((rc, out), (1, ""))
                    self.assertEqual(err, f"{self.state} can only be read as root: run sudo keystone-config-ctl net-status\n")
        self.state.chmod(0o755)
        self.assertEqual(self.run_ctl(paths, "net-status", "--line")[0], 0)
        self.assertEqual(self.runner.changing(), [])

    def test_the_line_for_the_installer_does_not_promise_what_this_build_refuses(self) -> None:
        paths = self.host(switched_on="")  # the default build: no switch file
        rc, out, _err = self.run_ctl(paths, "net-status", "--line")
        self.assertEqual((rc, len(out.splitlines())), (0, 1))
        self.assertTrue(out.startswith("Network: enp3s0 is configured by ifupdown (DHCP). The tty1 Network step cannot change it yet: "), out)
        self.assertTrue(out.rstrip("\n").endswith(f'To switch it on, add the line "ifupdown" to {self.state}/network-backends'), out)
        self.assertNotIn("changes it through", out)
        self.assertIn("Changes through it: switched off in this build", self.run_ctl(paths, "net-status")[1].splitlines())
        rc, out, _err = self.run_ctl(paths, *self.SET, "--apply-network")  # and that is what happens
        self.assertEqual(rc, 1)
        self.assertIn("switched off in this build", out)
        (self.state / nl.SWITCH_FILE_NAME).write_text("ifupdown\n", encoding="utf-8")
        self.assertIn("The tty1 Network step changes it through ifupdown.", self.run_ctl(paths, "net-status", "--line")[1])
        self.assertEqual(self.runner.changing(), [])

    def test_a_change_names_the_reload_that_announces_the_new_address(self) -> None:
        hint = "Keystone announces the new address only after: systemctl reload keystone.service"
        paths = self.host()
        self.assertIn(hint, self.run_ctl(paths, *self.SET, "--apply-network")[1].splitlines())
        self.assertNotIn(hint, self.run_ctl(paths, *self.SET, "--apply-network")[1])  # unchanged
        self.assertIn(hint, self.run_ctl(paths, "net-revert")[1].splitlines())
        self.assertNotIn(hint, self.run_ctl(paths, "net-revert")[1])  # nothing to revert
        self.assertEqual(self.run_ctl(paths, "set", "advertise_ip=192.168.50.25")[0], 0)  # pinned: no reload moves it
        self.assertNotIn(hint, self.run_ctl(paths, *self.SET, "--apply-network")[1])

    def test_what_is_not_given_is_taken_from_the_manager_of_the_interface(self) -> None:
        text = boxes.DEBIAN_STATIC + "\nauto enp4s0\niface enp4s0 inet static\n\taddress 10.0.0.5/24\n\tgateway 10.0.0.1\n"
        (self.root / "sys/class/net/enp4s0").mkdir()
        for args, want in (
            (("static_dns=9.9.9.9",), (IFACE, "static", "192.168.50.9/24", "192.168.50.1", "9.9.9.9")),
            (("network_iface=enp4s0", "static_dns=9.9.9.9"), ("enp4s0", "static", "10.0.0.5/24", "10.0.0.1", "9.9.9.9")),
        ):
            box = self.debian(text, live=("192.168.50.9/24", False))
            box.addrs["enp4s0"] = [("10.0.0.5/24", False)]
            box.neigh["10.0.0.1"] = ("REACHABLE", "aa:bb:cc:dd:ee:01")
            paths = self.host(box)
            (self.state / "appliance.json").unlink(missing_ok=True)
            self.assertEqual(cfg_lib.load_appliance_meta(paths).static_ip_cidr, "")  # appliance.json knows none of it
            rc, out, _err = self.run_ctl(paths, "set", *args, "--apply-network")
            self.assertIn(rc, (0, 3), out)
            meta = cfg_lib.load_appliance_meta(paths)
            self.assertEqual(tuple(getattr(meta, name) for name in cfg_lib.NETWORK_FIELDS), want)

    def test_the_session_is_found_when_sudo_has_dropped_the_variable(self) -> None:
        code = (
            "import importlib.util, sys; s = importlib.util.spec_from_file_location('ctl', sys.argv[1]); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(m._ssh_server_address())"
        )
        # The shell keeps the variable and stays the parent, as the login shell does above sudo.
        script = 'env -u SSH_CONNECTION "$0" -B -c "$1" "$2"; exit $?'
        res = subprocess.run(
            ["sh", "-c", script, sys.executable, code, str(BIN_DIR / "keystone-config-ctl.py")],
            capture_output=True, text=True, env={**os.environ, "SSH_CONNECTION": "10.9.9.9 50000 192.168.50.77 22"},
        )
        self.assertEqual((res.returncode, res.stdout, res.stderr), (0, "192.168.50.77\n", ""))

    def test_a_hang_up_during_the_change_does_not_lose_the_record(self) -> None:
        paths = self.host()
        real = self.runner.box._ifup

        def ifup(argv: list[str]) -> Any:
            os.kill(os.getpid(), signal.SIGHUP)  # the change has just dropped the session
            return real(argv)

        self.runner.box._ifup = ifup
        self.addCleanup(signal.signal, signal.SIGHUP, signal.signal(signal.SIGHUP, lambda *_a: self.fail("not held")))
        rc, _out, _err = self.run_ctl(paths, *self.SET, "--apply-network")
        self.assertEqual(rc, 128 + signal.SIGHUP)
        self.assertEqual(cfg_lib.load_appliance_meta(paths).static_ip_cidr, "192.168.50.25/24")

    def test_net_status_and_net_revert(self) -> None:
        paths = self.host()
        rc, out, _err = self.run_ctl(paths, "net-status")
        self.assertEqual(rc, 0)
        for line in ("Interface: enp3s0", "Network manager: ifupdown", "Changes through it: switched on", "Saved: DHCP", "Last change: none"):
            self.assertIn(line, out.splitlines())
        rc, out, _err = self.run_ctl(paths, "net-status", "--line")
        self.assertEqual((rc, len(out.splitlines())), (0, 1))
        self.assertTrue(out.startswith("Network: enp3s0 is configured by ifupdown (DHCP)."))
        self.assertEqual(self.runner.changing(), [])
        rc, out, _err = self.run_ctl(paths, "net-revert")
        self.assertEqual((rc, out.splitlines()[0]), (1, "NETWORK NOT CHANGED: there is no network change to revert"))
        self.assertEqual(self.run_ctl(paths, *self.SET, "--apply-network")[0], 0)
        rc, out, _err = self.run_ctl(paths, "net-status", "--json")
        status = json.loads(out)
        self.assertEqual((rc, status["revert_available"], status["saved"]["address"]), (0, True, "192.168.50.25/24"))
        self.assertIn("NETWORK APPLIED", self.run_ctl(paths, "net-status")[1].split("Last change: ", 1)[1])
        rc, out, _err = self.run_ctl(paths, "net-revert")
        self.assertEqual(rc, 0, out)
        self.assertTrue(out.startswith("NETWORK REVERTED through ifupdown"))
        self.assertEqual(cfg_lib.load_appliance_meta(paths).network_mode, "dhcp")

    def test_init_checks_the_addresses_before_it_writes(self) -> None:
        paths = self.host()
        before = self.disk()
        for option in ("--controller-ip", "--advertise-ip"):
            rc, out, err = self.run_ctl(paths, "init", option, "300.1.1.1")
            self.assertEqual((rc, out, len(err.splitlines())), (1, "", 1), err)
            self.assertEqual(self.disk(), before)
        self.assertEqual(self.run_ctl(paths, "init", "--advertise-ip", "192.168.50.7")[0], 0)
        env = cfg_lib.read_env_map(paths.env_path)
        self.assertEqual((env["KEYSTONE_DEVICE_ADVERTISE_IP"], env["KEYSTONE_DEVICE_ADVERTISE_IP_AUTO"]), ("192.168.50.7", "0"))

    def test_a_hang_up_during_a_restore_waits_for_the_reload(self) -> None:
        paths = self.host()
        order: list[str] = []
        self.addCleanup(signal.signal, signal.SIGHUP, signal.signal(signal.SIGHUP, lambda *_a: order.append("HANGUP HANDLER")))

        def apply_restore(_paths: Any, _inspected: Any) -> dict[str, Any]:
            order.append("restore")
            os.kill(os.getpid(), signal.SIGHUP)
            order.append("restore done")
            return {}

        def reload(_paths: Any) -> tuple[str, str]:
            order.append("reload")
            return "done", "Keystone reloaded."

        with mock.patch.object(self.ctl, "inspect_identity_archive", lambda *_a: {}), \
             mock.patch.object(self.ctl, "apply_identity_restore", apply_restore), \
             mock.patch.object(self.ctl, "format_identity_restore_report", lambda _r: ["restored"]), \
             mock.patch.object(self.ctl, "reload_keystone_service", reload):
            rc, out, _err = self.run_ctl(paths, "restore", "/nonexistent.tar.zst")
        self.assertEqual(order, ["restore", "restore done", "reload"])
        self.assertEqual((rc, out.splitlines()), (128 + signal.SIGHUP, ["restored", "Keystone reloaded."]))

    @contextlib.contextmanager
    def restore_stubs(self, apply_restore: Any) -> Any:
        reload = _Recorder(("done", "Keystone reloaded."))
        with mock.patch.object(self.ctl, "inspect_identity_archive", lambda *_a: {}), \
             mock.patch.object(self.ctl, "apply_identity_restore", apply_restore), \
             mock.patch.object(self.ctl, "format_identity_restore_report", lambda _r: ["restored"]), \
             mock.patch.object(self.ctl, "reload_keystone_service", reload):
            yield reload

    def test_a_dead_terminal_does_not_stop_a_restore_before_the_reload(self) -> None:
        paths = self.host()
        with tempfile.TemporaryFile() as tty:

            class HungUp(io.StringIO):
                def write(self, _text: str) -> int:
                    raise OSError(5, "Input/output error")

                def fileno(self) -> int:
                    return tty.fileno()

            with self.restore_stubs(lambda *_a: {}) as reload, mock.patch.object(contextlib, "redirect_stdout") as redirect:
                redirect.side_effect = lambda _out: mock.patch.object(sys, "stdout", HungUp())
                rc, _out, _err = self.run_ctl(paths, "restore", "/nonexistent.tar.zst")
        self.assertEqual((rc, len(reload.calls)), (0, 1))

    def test_a_restore_that_brings_another_console_names_the_command_for_the_firewall(self) -> None:
        paths = self.host()
        hint = (
            "Firewall: the ufw rules are not updated for 192.168.10.1. Update them with: "
            "keystone-config-ctl set controller_ip=192.168.10.1 --apply-network"
        )
        for report, expected in (
            ({"controller_ip": "192.168.10.1", "controller_ip_before": "192.168.50.1"}, True),
            ({"controller_ip": "192.168.10.1", "controller_ip_before": ""}, True),
            ({"controller_ip": "192.168.10.1"}, True),
            ({"controller_ip": "192.168.10.1", "controller_ip_before": "192.168.10.1"}, False),
            ({"controller_ip": "", "controller_ip_before": "192.168.50.1"}, False),
            ({}, False),
        ):
            with self.restore_stubs(lambda *_a, _report=report: _report) as reload:
                rc, out, _err = self.run_ctl(paths, "restore", "/nonexistent.tar.zst")
            want = ["restored", *([hint] if expected else []), "Keystone reloaded."]
            self.assertEqual((rc, out.splitlines(), len(reload.calls)), (0, want, 1), report)
        self.assertEqual(self.runner.calls, [], "the restore itself runs no firewall command")
        # The command it names is one this program accepts, and it runs the firewall step.
        (self.root / "etc").mkdir(exist_ok=True)
        (self.root / "etc/hostname").write_text("debian\n", encoding="utf-8")
        rc, out, _err = self.run_ctl(paths, *hint.rpartition("keystone-config-ctl ")[2].split())
        self.assertEqual((rc, "ufw synced for Protect 192.168.10.1" in out.splitlines()), (0, True), out)

    def test_a_restore_that_brings_other_peers_or_another_lan_web_setting_names_the_command_too(self) -> None:
        # The console is the same, but the firewall step reads more than its address: what the backup's .env and
        # config.yaml brought is compared with what was there before.
        paths = self.host()
        same = {"controller_ip": "192.168.50.1", "controller_ip_before": "192.168.50.1"}
        hint = (
            "Firewall: the ufw rules are still those from before the restore. Update them with: "
            "keystone-config-ctl set controller_ip=192.168.50.1 --apply-network"
        )
        good_env = paths.env_path.read_bytes()

        def peers(value: str) -> None:
            cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_CONTROLLER_TRUSTED_PEERS": value})

        def lan_web(host: str) -> None:
            yml = cfg_lib.YamlConfigEditor(paths.config_path)
            yml.set("web", "bind_host", host)
            yml.save()

        for label, brought, expected in (
            ("nothing else", lambda: None, False),
            ("a peer", lambda: peers("10.0.0.9"), True),
            ("the same peer again", lambda: peers("10.0.0.9"), False),
            ("no peers", lambda: peers(""), True),
            ("LAN web on", lambda: lan_web("0.0.0.0"), True),
            ("LAN web still on", lambda: lan_web("0.0.0.0"), False),
            ("LAN web off", lambda: lan_web("127.0.0.1"), True),
            # Settings that cannot be read afterwards: no note, and nothing keeps the reload from being asked for.
            ("an .env that is not UTF-8", lambda: paths.env_path.write_bytes(good_env + b"NOTE=caf\xe9\n"), False),
            # Not readable before, readable now: whether they moved is not known, so the command is named.
            ("a readable .env after one that was not", lambda: paths.env_path.write_bytes(good_env), True),
        ):

            def apply_restore(*_a: Any, _brought: Any = brought) -> dict[str, Any]:
                _brought()
                return same

            with self.restore_stubs(apply_restore) as reload:
                rc, out, _err = self.run_ctl(paths, "restore", "/nonexistent.tar.zst")
            want = ["restored", *([hint] if expected else []), "Keystone reloaded."]
            self.assertEqual((rc, out.splitlines(), len(reload.calls)), (0, want, 1), label)
        self.assertEqual(self.runner.calls, [], "the restore itself runs no firewall command")

    def test_ctrl_c_during_a_restore_is_the_librarys(self) -> None:
        # It answers by putting the previous identity back; only the hang-up and the stop are held.
        # A runner started in the background (sh -c '... &', nohup) hands Ctrl-C down as ignored: nothing would be raised.
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        paths = self.host()

        def interrupted(*_a: Any) -> dict[str, Any]:
            os.kill(os.getpid(), signal.SIGINT)
            self.fail("Ctrl-C was held back")

        with self.restore_stubs(interrupted) as reload, self.assertRaises(KeyboardInterrupt):
            self.run_ctl(paths, "restore", "/nonexistent.tar.zst")
        self.assertEqual(reload.calls, [])

    def test_ctrl_c_after_a_restore_or_a_reset_is_held_until_the_reload(self) -> None:
        # Keystone is stopped by then: an interrupt must not come between the stop and the reload.
        paths = self.host()
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        asked: list[str] = []

        def reload(_paths: Any) -> tuple[str, str]:
            os.kill(os.getpid(), signal.SIGINT)  # while systemctl is asked
            asked.append("reload")
            return "reloaded", "RELOADED"

        def run(*args: str) -> tuple[int, list[str]]:
            try:
                with mock.patch.object(self.ctl, "reload_keystone_service", reload):
                    rc, out, _err = self.run_ctl(paths, *args)
            except KeyboardInterrupt:
                self.fail("Ctrl-C was not held: the reload was never asked for")
            return rc, out.splitlines()

        with self.restore_stubs(lambda *_a: {}):
            self.assertEqual(run("restore", "/nonexistent.tar.zst"), (128 + signal.SIGINT, ["restored", "RELOADED"]))
        with mock.patch.object(self.ctl, "factory_reset_adoption_identity", lambda _paths, **_options: "rollback.tar.zst"):
            self.assertEqual(run("reset-adoption")[0], 128 + signal.SIGINT)
        self.assertEqual(asked, ["reload", "reload"])
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler, "handed back afterwards")

    def test_a_key_line_written_by_hand_stops_neither_set_nor_init(self) -> None:
        # A re-run of the installer ends in `init` under `set -e`: a key that somebody wrote into .env with a comment
        # behind it is not this command's to judge, and its line stays as it is.
        paths = self.host()
        line = "KEYSTONE_CONTROLLER_API_KEY=abc123   # made in Protect\n"
        kept = [ln for ln in paths.env_path.read_text(encoding="utf-8").splitlines(True) if not ln.startswith("KEYSTONE_CONTROLLER_API_KEY=")]
        paths.env_path.write_text("".join(kept) + line, encoding="utf-8")
        for args in (("set", "detect_fps=3.0"), ("init",), ("init", "--controller-ip", "192.168.60.2", "--mark-configured")):
            rc, _out, err = self.run_ctl(paths, *args)
            self.assertEqual((rc, err), (0, ""), args)
            self.assertIn(line, paths.env_path.read_text(encoding="utf-8"), args)
        self.assertEqual(cfg_lib.read_env_map(paths.env_path)["KEYSTONE_CONTROLLER_IP"], "192.168.60.2")
        # Typed on the command line, such a text is this command's to write, and is refused.
        rc, out, err = self.run_ctl(paths, "set", "controller_api_key=abc 123")
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("Protect API key must not contain", err)
        self.assertIn(line, paths.env_path.read_text(encoding="utf-8"))

    def test_the_ai_key_switch_named_on_the_command_line_is_written_on_a_line_compose_expands(self) -> None:
        # Such a line reads as off here whatever Keystone gets: a save cannot tell that it was switched.
        paths = self.host()
        for stored in ("${AIKEY:-true}", "$AIKEY"):
            for args in (("set", "device_enabled=false"), ("set", "device_enabled=false", "--apply-network")):
                cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_DEVICE_ENABLED": stored})
                rc, _out, err = self.run_ctl(paths, "set", "detect_fps=3.0")
                self.assertEqual((rc, err), (0, ""))
                self.assertEqual(cfg_lib.read_env_map(paths.env_path)["KEYSTONE_DEVICE_ENABLED"], stored, "not named: left alone")
                rc, _out, err = self.run_ctl(paths, *args)
                self.assertEqual((rc, err), (0, ""), args)
                self.assertEqual(cfg_lib.read_env_map(paths.env_path)["KEYSTONE_DEVICE_ENABLED"], "false", (stored, args))

    def test_init_takes_the_placeholder_when_neither_file_names_an_ipv4_console(self) -> None:
        # An installer re-run ends in `init` under `set -e`: a blank or a host name in config.yaml, with no console in
        # .env, is the state of a first install and not a reason to stop.
        paths = self.host()
        text = paths.config_path.read_text(encoding="utf-8")
        for host in ("protect.local", '""', "", '"fd00::1"'):
            cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_CONTROLLER_IP": ""})
            paths.config_path.write_text(re.sub(r"(?m)^  host:.*$", f"  host: {host}".rstrip(), text, count=1), encoding="utf-8")
            rc, _out, err = self.run_ctl(paths, "init")
            self.assertEqual((rc, err), (0, ""), host)
            self.assertEqual(cfg_lib.read_env_map(paths.env_path)["KEYSTONE_CONTROLLER_IP"], "192.168.1.1", host)
        # An address there is kept, and one in .env that is none is still refused.
        cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_CONTROLLER_IP": ""})
        paths.config_path.write_text(re.sub(r"(?m)^  host:.*$", "  host: 192.168.60.9", text, count=1), encoding="utf-8")
        self.assertEqual(self.run_ctl(paths, "init")[0], 0)
        self.assertEqual(cfg_lib.read_env_map(paths.env_path)["KEYSTONE_CONTROLLER_IP"], "192.168.60.9")
        cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_CONTROLLER_IP": "protect.local"})
        rc, _out, err = self.run_ctl(paths, "init")
        self.assertEqual((rc, err), (1, "Invalid UniFi Protect IPv4 address: 'protect.local'\n"))
        # Nor does the placeholder stand in for an address given on the command line that is none.
        cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_CONTROLLER_IP": ""})
        before = paths.env_path.read_text(encoding="utf-8")
        rc, _out, err = self.run_ctl(paths, "init", "--controller-ip", "protect.local")
        self.assertEqual((rc, err), (1, "Invalid UniFi Protect IPv4 address: 'protect.local'\n"))
        self.assertEqual(paths.env_path.read_text(encoding="utf-8"), before, "nothing was written")

    def test_an_env_that_is_not_utf8_ends_backup_and_reset_adoption_on_one_line(self) -> None:
        paths = self.host()
        with paths.env_path.open("ab") as fh:
            fh.write(b"NOTE=caf\xe9\n")
        at = len(paths.env_path.read_bytes()) - 2
        target = self.top / "identity.tar.zst"
        rc, out, err = self.run_ctl(paths, "backup", str(target))
        self.assertEqual((rc, out), (1, ""))
        self.assertEqual(
            err.splitlines(),
            [f"{paths.env_path} is not UTF-8 text (invalid continuation byte at byte {at}); no backup was made. Correct the file by hand."],
        )
        self.assertFalse(target.exists())

        # reset-adoption: the library has started Keystone again by the time it raises; the line says what was not done.
        def undecodable(_paths: Any, **_options: Any) -> None:
            raise UnicodeDecodeError("utf-8", b"caf\xe9", 3, 4, "invalid continuation byte")

        reload = _Recorder(("done", "Keystone reloaded."))
        with mock.patch.object(self.ctl, "factory_reset_adoption_identity", undecodable), \
             mock.patch.object(self.ctl, "reload_keystone_service", reload):
            rc, out, err = self.run_ctl(paths, "reset-adoption")
        self.assertEqual((rc, out, reload.calls), (1, "", []))
        self.assertEqual(
            err.splitlines(),
            [f"{paths.env_path} is not UTF-8 text (invalid continuation byte at byte 3); nothing was reset. Correct the file by hand."],
        )

    def test_the_reload_hint_is_given_when_env_cannot_be_read(self) -> None:
        paths = self.host()
        hint = ["Keystone announces the new address only after: systemctl reload keystone.service"]
        self.assertEqual(self.ctl._reload_hint(paths), hint)
        for error in (UnicodeDecodeError("utf-8", b"\xe9", 0, 1, "bad"), OSError(13, "Permission denied")):
            with mock.patch.object(self.ctl, "read_env_map", side_effect=error):
                self.assertEqual(self.ctl._reload_hint(paths), hint, type(error).__name__)
        cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_DEVICE_ADVERTISE_IP": "192.168.50.25", "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO": "0"})
        self.assertEqual(self.ctl._reload_hint(paths), [], "a pinned address stays as typed")

    def test_a_hostname_given_without_the_apply_step_is_said_to_be_unchanged(self) -> None:
        paths = self.host()
        note = "The hostname was not changed: it is set only together with --apply-network.\n"
        current = cfg_lib.load_all_settings(paths).system_hostname
        self.assertNotEqual(current, "nvr-new")
        rc, out, err = self.run_ctl(paths, "set", "system_hostname=nvr-new", "detect_fps=3.0")
        self.assertEqual((rc, out, err), (0, "Saved settings successfully.\n", note))
        self.assertEqual(cfg_lib.load_all_settings(paths).detect_fps, 3.0, "the other value is saved")
        self.assertEqual(cfg_lib.load_all_settings(paths).system_hostname, current)
        self.assertEqual(self.runner.changing(), [], "no hostname step ran")
        # The name the box has already is no change, and neither is a save that does not name it.
        self.assertEqual(self.run_ctl(paths, "set", f"system_hostname= {current} ", "detect_fps=2.0")[::2], (0, ""))
        self.assertEqual(self.run_ctl(paths, "set", "detect_fps=1.0")[::2], (0, ""))
        # With the step the name is set, and nothing is said about it not being changed.
        rc, out, err = self.run_ctl(paths, "set", "system_hostname=nvr-new", "--apply-network")
        self.assertEqual((rc, err), (0, ""), out)
        self.assertTrue(any(c[:2] == ["hostnamectl", "set-hostname"] and c[-1] == "nvr-new" for c in self.runner.changing()))

    def test_net_revert_and_reset_adoption_hold_signals_too(self) -> None:
        paths = self.host()
        self.assertEqual(self.run_ctl(paths, *self.SET, "--apply-network")[0], 0)
        for sig in (signal.SIGHUP, signal.SIGTERM):
            self.addCleanup(signal.signal, sig, signal.signal(sig, lambda *_a: self.fail("not held")))
        real = self.ctl.revert_network

        def revert(where: Any) -> Any:
            for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
                os.kill(os.getpid(), sig)
            return real(where)

        with mock.patch.object(self.ctl, "revert_network", revert):
            rc, out, _err = self.run_ctl(paths, "net-revert")
        self.assertEqual(rc, 128 + signal.SIGHUP)
        self.assertTrue(out.startswith("NETWORK REVERTED"), out)

        asked: list[dict[str, Any]] = []

        def reset(_paths: Any, **options: Any) -> str:
            asked.append(options)
            os.kill(os.getpid(), signal.SIGTERM)
            return "rollback.tar.zst"

        def reload(_paths: Any) -> tuple[str, str]:
            return "reloaded", "RELOADED"

        with mock.patch.object(self.ctl, "factory_reset_adoption_identity", reset), \
                mock.patch.object(self.ctl, "reload_keystone_service", reload):
            rc, out, _err = self.run_ctl(paths, "reset-adoption")
        self.assertEqual(asked, [{"stop_keystone": True}], "the command line has the library stop Keystone first")
        # The signal that arrived during the reset is held until Keystone, stopped by then, has been reloaded.
        self.assertEqual(
            (rc, out), (128 + signal.SIGTERM, "Protect adoption reset complete (rollback archive: rollback.tar.zst)\nRELOADED\n")
        )


# ---------------------------------------------------------------------------
# Advertise address
# ---------------------------------------------------------------------------

class AdvertiseAddressTests(HostCase):
    """From the installer's pin through gpu-autoconfig to a save, on one .env."""

    def setUp(self) -> None:
        super().setUp()
        spec = importlib.util.spec_from_file_location("gpu_autoconfig_wire_network", BIN_DIR / "gpu-autoconfig.py")
        assert spec and spec.loader
        self.ga = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ga)
        self.lan_ip = "192.168.50.77"
        self.ga.detect_lan_ip_toward = lambda target: self.lan_ip if target else ""

    def autoconfig(self, paths: cfg_lib.AppliancePaths) -> tuple[str, str]:
        """What one reload's gpu-autoconfig does to the address."""
        self.ga.update_env_vars(paths.env_path, self.ga.advertise_updates(self.ga.read_env_map(paths.env_path)))
        env = cfg_lib.read_env_map(paths.env_path)
        return env.get("KEYSTONE_DEVICE_ADVERTISE_IP", ""), env.get("KEYSTONE_DEVICE_ADVERTISE_IP_AUTO", "")

    def test_an_address_given_at_install_time_is_pinned(self) -> None:
        paths = self.host()
        cfg_lib.ensure_initial_env(paths, advertise_ip="192.168.50.7")
        self.assertEqual(self.autoconfig(paths), ("192.168.50.7", "0"))
        cfg_lib.save_all_settings(paths, self.settings(paths))
        self.assertEqual(self.autoconfig(paths), ("192.168.50.7", "0"))

    def test_an_automatic_address_follows_static_changes_and_leases(self) -> None:
        paths = self.host()
        self.assertEqual(self.autoconfig(paths), ("192.168.50.77", "1"))
        cfg_lib.save_all_settings(paths, self.settings(paths))  # a save of the detected address does not pin it
        self.lan_ip = "192.168.50.25"
        self.assertEqual(self.autoconfig(paths), ("192.168.50.25", "1"))
        self.lan_ip = ""  # the network is not up yet: nothing is known, nothing changes
        self.assertEqual(self.autoconfig(paths), ("192.168.50.25", "1"))
        self.lan_ip = "192.168.50.99"
        self.assertEqual(self.autoconfig(paths), ("192.168.50.99", "1"))

    def test_typed_then_blanked(self) -> None:
        paths = self.host()
        self.autoconfig(paths)
        cfg_lib.save_all_settings(paths, self.settings(paths, advertise_ip="10.0.0.9"))
        self.assertEqual(self.autoconfig(paths), ("10.0.0.9", "0"))
        cfg_lib.save_all_settings(paths, self.settings(paths, advertise_ip=""))
        self.assertEqual(self.autoconfig(paths), ("192.168.50.77", "1"))

    def test_both_branches_of_the_script_write_it_and_a_dry_run_does_not(self) -> None:
        paths = self.host()
        gpu = {
            "index": 0, "name": "RTX", "uuid": "GPU-1", "vram_mib": 24000.0, "bus_id": "0",
            "gen_cur": "4", "gen_max": "4", "width_cur": 16, "width_max": 16,
        }
        self.ga.subprocess = _FakeSubprocess()  # raises: nothing may be run
        self.ga.query_installed_gpus = lambda: [dict(gpu)]
        self.ga.refresh_cdi = lambda **_k: None
        self.ga.maybe_auto_enable_vision = lambda *_a, **_k: False
        pins = {"KEYSTONE_GPU_PIN_MODE": "manual", **dict.fromkeys(("KEYSTONE_VISIBLE_DEVICES", "OLLAMA_VISIBLE_DEVICES", "WHISPER_VISIBLE_DEVICES"), "GPU-1")}
        for branch, mode in ((pins, "manual-pinned"), ({"KEYSTONE_GPU_PIN_MODE": "auto"}, "single-gpu-shared")):
            for old, flag, lan, want in (
                ("192.168.50.40", "1", "192.168.50.77", ("192.168.50.77", "1")), ("192.168.50.40", "0", "192.168.50.77", ("192.168.50.40", "0")),
                ("", "0", "192.168.50.77", ("192.168.50.77", "1")), ("192.168.50.40", "1", "", ("192.168.50.40", "1")),
            ):
                cfg_lib.update_env_file(paths.env_path, {**branch, "KEYSTONE_DEVICE_ADVERTISE_IP": old, "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO": flag})
                self.lan_ip = lan
                before = paths.env_path.read_bytes()
                for dry in (True, False):
                    argv = ["gpu-autoconfig", "--keystone-dir", str(paths.keystone_dir), *(["--dry-run"] if dry else [])]
                    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out:
                        self.assertEqual(self.ga.main(), 0)
                    self.assertIn(mode, out.getvalue())
                    if dry:
                        self.assertEqual(paths.env_path.read_bytes(), before)
                env = cfg_lib.read_env_map(paths.env_path)
                self.assertEqual((env["KEYSTONE_DEVICE_ADVERTISE_IP"], env["KEYSTONE_DEVICE_ADVERTISE_IP_AUTO"]), want, (mode, old, flag, lan))

    def test_a_pin_that_is_not_an_address_of_the_box_is_a_warning(self) -> None:
        warning = "Advertise IP 10.0.0.9 is not an address of this box"
        paths = self.host()
        cfg_lib.save_all_settings(paths, self.settings(paths, advertise_ip="10.0.0.9"))
        report = cfg_lib.apply_host_network_and_firewall(paths, self.settings(paths, **STATIC))
        self.assertEqual(report.network.status, "applied")
        self.assertIn(f"Warning: {warning}", report.lines())
        self.assertTrue(report.has_warning)
        self.assertEqual(cfg_lib.network_advertise_warning(paths, self.settings(paths, advertise_ip="192.168.50.25")), "")
        cfg_lib.save_all_settings(paths, self.settings(paths, advertise_ip=""))
        self.assertEqual(cfg_lib.network_advertise_warning(paths, self.settings(paths)), "")
        self.assertEqual(self.autoconfig(paths), ("192.168.50.77", "1"))  # automatic again: it follows the box
        self.assertEqual(cfg_lib.load_all_settings(paths).advertise_ip, "")
        self.assertEqual(cfg_lib.network_advertise_warning(paths, self.settings(paths)), "")

    def test_a_revert_does_not_warn_about_an_automatic_address_of_before_it(self) -> None:
        paths = self.host()
        s = self.settings(paths, **STATIC)
        self.assertTrue(cfg_lib.apply_network(paths, s).ok)
        cfg_lib.save_all_settings(paths, s)
        self.lan_ip = "192.168.50.25"
        self.assertEqual(self.autoconfig(paths), ("192.168.50.25", "1"))  # the reload after the change followed it
        report = cfg_lib.revert_network(paths)
        self.assertEqual((report.status, report.warnings), ("rolled_back", []))  # and the next reload follows it back
        self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.77/24", True)])

    def test_the_form_is_blank_while_the_address_is_automatic_and_typing_that_address_pins_it(self) -> None:
        paths = self.host()
        self.assertEqual(self.autoconfig(paths), ("192.168.50.77", "1"))
        self.assertEqual(cfg_lib.load_all_settings(paths).advertise_ip, "")  # "Blank = automatic", as the form says
        cfg_lib.save_all_settings(paths, self.settings(paths, advertise_ip="192.168.50.77"))  # typed, though the same
        self.assertEqual(self.autoconfig(paths), ("192.168.50.77", "0"))
        self.assertEqual(cfg_lib.load_all_settings(paths).advertise_ip, "192.168.50.77")
        self.lan_ip = "192.168.50.25"
        self.assertEqual(self.autoconfig(paths), ("192.168.50.77", "0"))  # pinned: it no longer follows
        cfg_lib.save_all_settings(paths, self.settings(paths))  # a save that leaves it alone keeps the pin
        self.assertEqual(self.autoconfig(paths), ("192.168.50.77", "0"))

    def test_what_counts_as_pinned(self) -> None:
        ip, flag = "KEYSTONE_DEVICE_ADVERTISE_IP", "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO"
        for env, want in (
            ({}, ""), ({flag: "1"}, ""), ({ip: "10.0.0.9", flag: "1"}, ""),
            ({ip: "10.0.0.9", flag: "0"}, "10.0.0.9"),
            ({ip: "10.0.0.9"}, "10.0.0.9"),  # written by hand or by an older build: gpu-autoconfig leaves it alone too
            ({ip: "10.0.0.9", flag: "true"}, "10.0.0.9"), ({ip: "", flag: "0"}, ""),
        ):
            self.assertEqual(cfg_lib.pinned_advertise_ip(env), want, env)
            follows = not (env.get(ip) and env.get(flag) != "1")  # the test of gpu-autoconfig's advertise_updates
            self.assertEqual(cfg_lib.pinned_advertise_ip(env) == "", follows, env)
        source = (BIN_DIR / "gpu-autoconfig.py").read_text(encoding="utf-8")
        self.assertIn('if cur_env.get("KEYSTONE_DEVICE_ADVERTISE_IP") and cur_env.get("KEYSTONE_DEVICE_ADVERTISE_IP_AUTO") != "1":', source)

    def test_the_command_line_pins_a_typed_address_that_is_the_automatic_one(self) -> None:
        paths = self.host()
        self.autoconfig(paths)
        spec = importlib.util.spec_from_file_location("keystone_config_ctl_advertise", BIN_DIR / "keystone-config-ctl.py")
        assert spec and spec.loader
        saved_path = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), saved_path))
        ctl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ctl)
        (self.root / "etc").mkdir(exist_ok=True)
        (self.root / "etc/hostname").write_text("debian\n", encoding="utf-8")
        for argv, want in ((["show"], None), (["set", "advertise_ip=192.168.50.77"], ("192.168.50.77", "0"))):
            out = io.StringIO()
            with mock.patch.object(ctl, "AppliancePaths", lambda: paths), mock.patch.object(sys, "argv", ["keystone-config-ctl", *argv]):
                with contextlib.redirect_stdout(out):
                    self.assertEqual(ctl.main(), 0)
            if want is None:
                self.assertEqual(json.loads(out.getvalue())["advertise_ip"], "")  # automatic is shown as blank here too
            else:
                env = cfg_lib.read_env_map(paths.env_path)
                self.assertEqual((env["KEYSTONE_DEVICE_ADVERTISE_IP"], env["KEYSTONE_DEVICE_ADVERTISE_IP_AUTO"]), want)

    def test_a_revert_that_takes_a_pinned_address_off_the_box_says_so(self) -> None:
        warning = "Advertise IP 192.168.50.25 is not an address of this box"
        paths = self.host()
        s = self.settings(paths, **STATIC, advertise_ip="192.168.50.25")
        self.assertTrue(cfg_lib.apply_network(paths, s).ok)
        cfg_lib.save_all_settings(paths, s)
        self.assertEqual(cfg_lib.network_advertise_warning(paths, s), "")  # pinned to the address the box has now
        report = cfg_lib.revert_network(paths)
        self.assertEqual((report.status, report.warnings), ("rolled_back", [warning]))
        self.assertEqual(report.lines()[1:], [f"Warning: {warning}"])
        self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.77/24", True)])

    def test_a_revert_has_no_such_warning_for_an_address_that_is_automatic_or_still_there(self) -> None:
        for pinned in ("", "192.168.50.77"):  # automatic; pinned to the address the revert brings back
            paths = self.host()
            cfg_lib.save_all_settings(paths, self.settings(paths, network_mode="dhcp", advertise_ip=pinned))
            s = self.settings(paths, **STATIC)
            self.assertTrue(cfg_lib.apply_network(paths, s).ok)
            cfg_lib.save_all_settings(paths, s)
            report = cfg_lib.revert_network(paths)
            self.assertEqual((report.status, report.warnings), ("rolled_back", []), pinned)

    def test_what_fails_after_a_revert_went_through_is_a_warning_on_its_report(self) -> None:
        def unreadable(*_a: Any, **_k: Any) -> Any:
            raise UnicodeDecodeError("utf-8", b"\xe9", 0, 1, "invalid continuation byte")

        for label, target, error, said in (
            ("no permission", "save_appliance_meta", OSError(13, "Permission denied"), "Permission denied"),
            ("damaged", "save_appliance_meta", ValueError("appliance.json\nis damaged"), "appliance.json is damaged"),
            ("cannot be read", "load_appliance_meta", TypeError(), "TypeError"),
        ):
            with self.subTest(case=label):
                paths = self.host()
                s = self.settings(paths, **STATIC)
                self.assertTrue(cfg_lib.apply_network(paths, s).ok)
                cfg_lib.save_all_settings(paths, s)
                with mock.patch.object(cfg_lib, target, side_effect=error), \
                        mock.patch.object(cfg_lib, "network_advertise_warning", unreadable):
                    report = cfg_lib.network_change_report(lambda: cfg_lib.revert_network(paths))
                # Not "NETWORK CHANGE FAILED ... Nothing was saved": the network is back as it was.
                self.assertEqual(report.status, "rolled_back", report.headline)
                self.assertEqual(report.warnings, [f"{paths.appliance_state_path} could not be written ({said})"])
                self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.77/24", True)])
                shutil.rmtree(self.top / "opt")

    def test_an_advertise_warning_that_cannot_be_worked_out_does_not_fail_an_applied_change(self) -> None:
        paths = self.host()
        s = self.settings(paths, **STATIC)
        with mock.patch.object(cfg_lib, "network_advertise_warning", side_effect=UnicodeDecodeError("utf-8", b"\xe9", 0, 1, "bad")):
            report = cfg_lib.network_change_report(lambda: cfg_lib.apply_network(paths, s))
        self.assertEqual((report.status, report.warnings), ("applied", []), report.headline)
        self.assertEqual(self.runner.box.addrs[IFACE], [("192.168.50.25/24", False)])

    def test_a_revert_that_did_not_go_through_adds_no_warning_of_its_own(self) -> None:
        paths = self.host()
        cfg_lib.save_all_settings(paths, self.settings(paths, advertise_ip="10.0.0.9"))  # pinned, and not on this box
        report = cfg_lib.revert_network(paths)  # there is nothing to revert
        self.assertEqual((report.status, report.warnings), ("refused", []))


# ---------------------------------------------------------------------------
# Installer and README
# ---------------------------------------------------------------------------

class InstallerTests(unittest.TestCase):
    REPORT = "  [DRY-RUN] Report which network manager configures the default-route interface (read-only)"
    HAND_OVER = "  [DRY-RUN] systemctl --no-block restart keystone-tty1.service"

    def dry(self, *args: str) -> tuple[Any, str, str]:
        with tempfile.TemporaryDirectory() as td:
            res, out, err, calls = run_dry(Path(td), "debian", "--skip-nvdriver", *args)
        self.assertEqual(calls, "")
        return res, out, err

    def test_report_line_comes_after_the_closing_text_and_before_the_hand_over(self) -> None:
        res, out, err = self.dry()
        self.assertEqual(res.returncode, 0, err)
        lines = out.rstrip("\n").splitlines()
        self.assertEqual(lines[-1], self.HAND_OVER)
        self.assertEqual(lines[-2].strip(), self.REPORT.strip())
        self.assertGreater(lines.index(self.REPORT), next(i for i, ln in enumerate(lines) if "Installation Complete" in ln))
        self.assertIn("/usr/local/lib/keystone-appliance/keystone_network_lib.py", out)
        self.assertNotIn("network-backends", out)  # no option, no file

    def test_a_status_report_that_fails_does_not_stop_the_hand_over(self) -> None:
        harness = installer_tests.HandOverTests("test_s1_03_run_from_a_tty1_login_completes_and_hands_over_last")
        with tempfile.TemporaryDirectory() as td:
            for rc in ("0", "1"):
                res, log, sandbox = harness._run_phase6(Path(td), CONFIG_CTL_RC=rc)
                self.assertEqual(res.returncode, 0, res.stderr)
                report = log.index(f"config-ctl --keystone-dir {sandbox}/srv/keystone net-status --line")
                self.assertGreater(report, log.index("SAY Installation Complete!"))
                self.assertEqual(log[report + 1 :], [harness.HAND_OVER, "END"])

    def test_network_backends_option(self) -> None:
        for value in (*nl.BACKENDS, "all", ",".join(nl.BACKENDS)):
            res, out, err = self.dry("--network-backends", value)
            self.assertEqual(res.returncode, 0, err)
            self.assertIn(f"  [DRY-RUN] Write /etc/keystone-appliance/network-backends: {value}\n", out)
        for value in ("netplan", "ifupdown,netplan", "ifupdown networkd", "ifupdown,", ",", "all;reboot", "ifupdown\nx"):
            res, out, err = self.dry("--network-backends", value)
            self.assertNotEqual(res.returncode, 0, value)
            self.assertIn("--network-backends takes ifupdown, networkmanager, networkd (comma-separated) or all", err)
            self.assertNotIn("Phase 1/6", out)

    def test_the_file_the_option_writes_is_what_the_module_reads(self) -> None:
        text = script_text()
        block = text[text.index('if [ -n "$NETWORK_BACKENDS" ]; then') :].split("\nfi\n", 1)[0] + "\nfi\n"
        stubs = 'chown() { printf "chown %s\\n" "$*" >> "$LOG"; }\nchmod() { printf "chmod %s\\n" "$*" >> "$LOG"; }\n'
        for value, names in (("ifupdown", {"ifupdown"}), ("networkd,networkmanager", {"networkd", "networkmanager"}), ("all", set(nl.BACKENDS)), ("", set())):
            with tempfile.TemporaryDirectory() as td:
                res, log = run_fragment(Path(td), stubs + "DRY_RUN=0\n" + block, env={"NETWORK_BACKENDS": value, "APPLIANCE_ETC": td})
                self.assertEqual(res.returncode, 0, res.stderr)
                target = Path(td) / nl.SWITCH_FILE_NAME
                self.assertEqual(target.exists(), bool(value))
                self.assertEqual(log, [f"chown root:root {target}", f"chmod 0644 {target}"] if value else [])
                self.assertEqual(nl.enabled_backends(nl.NetEnv(Path(td), Path(td))), names)

    def test_the_installer_never_changes_the_network(self) -> None:
        text = script_text()
        for words in ("ifup", "ifdown", "nmcli connection", "netplan apply", "enable systemd-networkd", "start systemd-networkd"):
            # "ifupdown" is the name of a back end, not a call of ifup.
            self.assertIsNone(re.search(rf"(?<![\w-]){re.escape(words)}(?![\w-])", text), words)
        self.assertNotRegex(text, r"\b(apt|apt-get|pacman)\b.*\b(ifupdown|network-manager|networkmanager|netplan\.io)\b")

    def test_readme_matches_the_module(self) -> None:
        readme = (INSTALLER_ROOT / "README.md").read_text(encoding="utf-8")
        for text in (*nl.BACKENDS, nl.NETWORKD_FILE, nl.SWITCH_FILE_NAME, nl.BACKUP_DIR_NAME, nl.JOURNAL_FILE_NAME, "--network-backends"):
            self.assertIn(text, readme)
        self.assertNotIn("atomic IP updates", readme)
        self.assertEqual(nl.BACKUPS_KEPT, 10)  # "the newest ten"


# ---------------------------------------------------------------------------
# What the second check of the wiring found
# ---------------------------------------------------------------------------

class FormWithoutADefaultRouteTests(unittest.TestCase):
    """A closed camera network, or no DHCP answer yet: the form opens with no interface on it."""

    SAVED = (
        nl.NetRequest("eth0", "dhcp"),
        nl.NetRequest("eth0", "static", "192.168.50.9/24", "", ()),  # a closed network has no gateway
        None,  # a card that has no settings yet
    )
    TYPED = {"network_mode": "static", "static_ip_cidr": "192.168.50.31/24", "static_gateway": "192.168.50.1", "static_dns": "8.8.4.4"}

    def form(self, saved: Any) -> tuple[NetConsole, Any, Any]:
        con = NetConsole(self, "refused", setup_completed=False)
        con.tui.detect_default_route = lambda: ("", "", "")
        con.set_probe(saved=saved)
        ctl = con.controller()
        self.assertEqual(ctl.draft.network_iface, "")
        return con, ctl, next(f for f in ctl.fields_for_wizard(0) if f.key == "network_iface")

    def test_naming_the_card_is_no_network_edit(self) -> None:
        for saved in self.SAVED:
            con, ctl, row = self.form(saved)
            con.tui.toggle_or_begin_edit(ctl, row)
            self.assertEqual((ctl.draft.network_iface, ctl.network_edited()), ("eth0", False), saved)
            self.assertEqual(ctl.saved_copy.network_iface, "")  # asking is no change: the saved copy is what is on disk
            self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor", ctl.banner)
            self.assertEqual(con.change_net.calls, [])  # no network command for a card that was only named
            self.assertEqual((con.meta().setup_completed, con.meta().network_iface), (True, "eth0"))

    def test_what_is_typed_after_naming_the_card_is_an_edit(self) -> None:
        for saved in self.SAVED:
            for name, value in self.TYPED.items():
                con, ctl, row = self.form(saved)
                con.tui.toggle_or_begin_edit(ctl, row)
                setattr(ctl.draft, name, "dhcp" if value == getattr(ctl.draft, name) else value)
                self.assertTrue(ctl.network_edited(), (saved, name))
                self.assertIsNone(con.action(ctl, "act_finish_wizard"), (saved, name))  # refused: nothing is saved
                self.assertFalse(con.meta().setup_completed)

    def test_enter_on_the_interface_leads_back_from_a_refused_edit(self) -> None:
        for saved in self.SAVED:
            con, ctl, row = self.form(saved)
            con.tui.toggle_or_begin_edit(ctl, row)
            named = ctl.network_values()
            for name, value in self.TYPED.items():
                setattr(ctl.draft, name, value)
            ctl.dirty = True
            self.assertIsNone(con.action(ctl, "act_finish_wizard"))
            self.assertEqual((len(con.change_net.calls), con.meta().setup_completed), (1, False))
            con.tui.toggle_or_begin_edit(ctl, row)  # the help text of the row: "undoes network edits"
            self.assertEqual(ctl.network_values(), named, saved)
            self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor", ctl.banner)
            self.assertEqual(len(con.change_net.calls), 1)

    def test_picking_the_other_card_shows_it_as_it_is_set_now(self) -> None:
        # Two cards, the default route through the first: what was typed for the first does not move to the second.
        con = NetConsole(self, setup_completed=False)
        con.tui.list_network_interfaces = lambda: [{"name": n, "carrier": True, "ipv4": [], "mac": ""} for n in ("eth0", "eth1")]
        saved = {"eth0": nl.NetRequest("eth0", "dhcp"), "eth1": nl.NetRequest("eth1", "dhcp")}
        con.tui.probe_network = lambda _paths, iface: cfg_lib.NetProbe("ifupdown", "", saved.get(iface), iface=iface, backend="ifupdown")
        ctl = con.controller()
        row = next(f for f in ctl.fields_for_wizard(0) if f.key == "network_iface")
        self.assertEqual(row.choices, ("eth0", "eth1"))
        suggestion = ctl.draft.static_dns
        ctl.draft.static_dns, ctl.dirty = "8.8.4.4", True
        con.tui.toggle_or_begin_edit(ctl, row)
        self.assertEqual(ctl.network_values(), ["eth1", "dhcp", "", "", suggestion])
        self.assertTrue(ctl.network_edited())  # another card than the saved one is an edit, and stays one
        self.assertTrue(ctl.dirty)


class FirstBootWithoutARouteTests(HostCase):
    """The same through the keyboard, with the real library and network module on a fake box."""

    console = ConsoleOnABoxTests.console

    def first_boot(self, box: boxes.FakeBox, *, switched_on: bool) -> tuple[Console, cfg_lib.AppliancePaths]:
        box.gw.clear()
        con, paths = self.console(box, setup_completed=False)
        con.tui.detect_default_route = lambda: ("", "", "")
        if not switched_on:
            (self.state / nl.SWITCH_FILE_NAME).unlink()  # the default build
        return con, paths

    def test_a_closed_camera_network_with_a_static_address_and_no_gateway(self) -> None:
        text = boxes.DEBIAN_STATIC.replace("\tgateway 192.168.50.1\n", "")
        con, paths = self.first_boot(self.debian(text, live=("192.168.50.9/24", False)), switched_on=True)
        con.run_main(0.1, DOWN, ENTER, F10)
        meta = cfg_lib.load_appliance_meta(paths)
        self.assertEqual(
            (meta.setup_completed, meta.network_iface, meta.network_mode, meta.static_ip_cidr, meta.static_gateway),
            (True, IFACE, "static", "192.168.50.9/24", ""),
        )
        self.assertEqual(self.runner.box.changed(), [])
        self.assertEqual(self.interfaces.read_text(encoding="utf-8"), text)

    def test_no_dhcp_answer_yet_in_the_default_build(self) -> None:
        box = self.debian()
        box.addrs[IFACE] = []
        con, paths = self.first_boot(box, switched_on=False)
        before = self.interfaces.read_text(encoding="utf-8")
        con.run_main(0.1, DOWN, ENTER, F10)
        meta = cfg_lib.load_appliance_meta(paths)
        self.assertEqual((meta.setup_completed, meta.network_iface, meta.network_mode), (True, IFACE, "dhcp"))
        self.assertEqual(self.runner.box.changed(), [])
        self.assertEqual(self.interfaces.read_text(encoding="utf-8"), before)


class InterfaceRowTests(unittest.TestCase):
    """Enter on the interface row of a form nobody has edited changes nothing, so it is no edit either."""

    def test_enter_on_an_untouched_form_is_no_edit(self) -> None:
        for setup_completed in (False, True):
            con = NetConsole(self, setup_completed=setup_completed)
            ctl = con.controller()
            fields = ctl.fields_for_tab(1) if setup_completed else ctl.fields_for_wizard(0)
            con.tui.toggle_or_begin_edit(ctl, next(f for f in fields if f.key == "network_iface"))
            self.assertEqual((ctl.dirty, ctl.draft == ctl.saved_copy), (False, True), setup_completed)

    def test_the_form_stays_edited_when_something_else_is(self) -> None:
        con = NetConsole(self, setup_completed=False)
        ctl = con.controller()
        row = next(f for f in ctl.fields_for_wizard(0) if f.key == "network_iface")
        ctl.draft.system_hostname, ctl.dirty = "typed-host", True
        con.tui.toggle_or_begin_edit(ctl, row)
        self.assertTrue(ctl.dirty)
        ctl.draft.system_hostname = ctl.saved_copy.system_hostname
        ctl.wizard_pin = "2468"  # typed in the wizard; only Finish stores it
        con.tui.toggle_or_begin_edit(ctl, row)
        self.assertTrue(ctl.dirty)
        ctl.wizard_pin = ""
        con.tui.toggle_or_begin_edit(ctl, row)
        self.assertFalse(ctl.dirty)

    def test_an_untouched_wizard_still_follows_the_route_after_enter_on_the_interface(self) -> None:
        con = NetConsole(self, setup_completed=False, controller_ip="192.168.1.1")
        seen: dict[str, Any] = {}
        con.run_main(
            0.1, DOWN, ENTER, lambda: seen.update(before=con.ctl.draft.controller_ip),
            lambda: setattr(con.tui, "detect_default_route", lambda: ("eth0", "192.168.50.1", "192.168.50.77")), 6.0, 0.1,
        )
        self.assertEqual(seen["before"], "192.168.10.1")  # the first guess, from the route of that moment
        self.assertEqual((con.ctl.dirty, con.ctl.draft.controller_ip), (False, "192.168.50.1"))


class ProtectAddressGuessTests(unittest.TestCase):
    """While setup is unfinished, 192.168.1.1 is the installer's placeholder and the form shows the gateway in its
    place. Once a backup has brought the address it is the operator's, for as long as this console runs."""

    GATEWAY = ("eth0", "192.168.50.1", "192.168.50.77")
    PUT_BACK = "Restore failed, previous identity put back: disk full"

    def unit(self, route: tuple[str, str, str], **kw: Any) -> tuple[Wired, Any]:
        con = Wired(self, setup_completed=False, controller_ip="192.168.1.1", **kw)
        con.tui.detect_default_route = lambda: route
        return con, con.controller()

    def restore(self, con: Wired, ctl: Any, outcome: Any) -> None:
        con.stub_restore(apply=outcome, controller_ip="192.168.1.1")
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)

    def test_a_later_restore_that_fails_does_not_bring_the_guess_back(self) -> None:
        con, ctl = self.unit(self.GATEWAY)
        self.assertEqual(ctl.draft.controller_ip, "192.168.50.1")  # the guess
        self.restore(con, ctl, con.report(controller_ip="192.168.1.1"))
        self.assertEqual((ctl.draft.controller_ip, ctl.saved_copy.controller_ip), ("192.168.1.1", "192.168.1.1"))
        self.restore(con, ctl, RuntimeError(self.PUT_BACK))
        self.assertEqual((ctl.draft.controller_ip, ctl.saved_copy.controller_ip), ("192.168.1.1", "192.168.1.1"))
        ctl.follow_default_route()  # and a DHCP answer that comes late leaves it alone as well
        self.assertEqual(ctl.draft.controller_ip, "192.168.1.1")

    def test_the_form_opened_again_keeps_the_address_from_the_backup(self) -> None:
        con, ctl = self.unit(self.GATEWAY, pin="2468")  # install --pin: this wizard can be left with Esc
        self.assertEqual(con.tui.open_configure(ctl), "wizard")
        self.assertEqual(ctl.draft.controller_ip, "192.168.50.1")  # opening it does not end the guess
        self.restore(con, ctl, con.report(controller_ip="192.168.1.1"))
        self.assertEqual(con.tui.open_configure(ctl), "wizard")
        self.assertEqual((ctl.draft.controller_ip, ctl.saved_copy.controller_ip), ("192.168.1.1", "192.168.1.1"))

    def test_a_restore_that_brought_no_address_leaves_the_guess_on(self) -> None:
        for outcome in ("failed", "refused", "nothing applied"):
            con, ctl = self.unit(("", "", ""))
            self.assertEqual(ctl.draft.controller_ip, "192.168.1.1")  # no gateway yet to put in its place
            self.restore(con, ctl, {
                "failed": RuntimeError(self.PUT_BACK),
                "refused": ValueError("Refusing identity archive: sha256 mismatch"),
                "nothing applied": con.report(settings_applied=[]),
            }[outcome])
            con.tui.detect_default_route = lambda: self.GATEWAY
            ctl.follow_default_route()
            self.assertEqual(ctl.draft.controller_ip, "192.168.50.1", outcome)


class DiscardQuestionTests(unittest.TestCase):
    """Esc on the tabs with unsaved edits asks first. Y discards and S saves; on a kiosk, Enter is no answer."""

    def ask(self, *keys: bytes) -> tuple[Console, dict[str, Any], bool]:
        con = Console(self, setup_completed=True)
        files = (con.paths.env_path, con.paths.config_path, con.paths.appliance_state_path)
        before = [p.read_bytes() for p in files]
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", DOWN, DOWN, DOWN, b" ",  # toggle "Virtual AI Key": an unsaved edit
            ESC, lambda: seen.update(asked=con.ctl.confirm_discard), 0.1, *keys,
            lambda: seen.update(asking=con.ctl.confirm_discard, dirty=con.ctl.dirty, head=con.frames[-1][0], footer=con.frames[-1][-1]),
            0.1,
        )
        self.assertTrue(seen["asked"])
        return con, seen, [p.read_bytes() for p in files] == before

    def test_enter_and_the_keys_next_to_it_are_no_answer(self) -> None:
        for key in (ENTER, b"\n", b" ", DOWN, b"\x7f", b"\t", F10, b"4", b"x"):
            con, seen, untouched = self.ask(key)
            self.assertEqual((seen["asking"], seen["dirty"], untouched), (True, True, True), key)
            self.assertIn("DISCARD UNSAVED CHANGES", seen["footer"], key)
            self.assertIn("CONFIGURATION CENTER", seen["head"], key)
            self.assertEqual(con.actions_run(), [], key)

    def test_y_discards_and_n_or_esc_go_back_to_the_form(self) -> None:
        for key in (b"y", b"Y"):
            con, seen, untouched = self.ask(key)
            self.assertEqual((seen["asking"], seen["dirty"], untouched), (False, False, True), key)
            self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", seen["head"], key)  # the monitor
            self.assertEqual(con.actions_run(), [], key)
        for key in (b"n", b"N", ESC):
            con, seen, untouched = self.ask(key)
            self.assertEqual((seen["asking"], seen["dirty"], untouched), (False, True, True), key)
            self.assertIn("CONFIGURATION CENTER", seen["head"], key)  # the form, with the edit still on it
            self.assertEqual(con.actions_run(), [], key)

    def test_s_saves_from_the_question(self) -> None:
        con, seen, untouched = self.ask(b"s")
        self.assertEqual((seen["asking"], seen["dirty"], untouched), (False, False, False))
        self.assertEqual(con.actions_run(), ["reload"])


class ToolTextOnTheScreenTests(unittest.TestCase):
    """What a network tool or the probe says is drawn as text: no escape sequence, bell or carriage return of it
    reaches the terminal, neither in the banner nor in the form nor in the report viewer."""

    HOSTILE = "ifup: \x1b[2J\x1b[Hfailed\x07\ragain"
    AS_TEXT = "ifup: ?[2J?[Hfailed??again"

    def assert_text_only(self, lines: list[str], what: Any) -> None:
        drawn = "\n".join(lines)
        for sequence in ("\x1b[2J", "\x1b[H", "\x07", "\r"):
            self.assertNotIn(sequence, drawn, what)

    def test_a_failed_change_is_reported_as_text(self) -> None:
        for status in ("refused", "rolled_back", "broken"):
            con = NetConsole(self, status)
            con.change_net.result = lambda *_a, status=status, **_k: cfg_lib.NetReport(
                status, "ifupdown", f"NETWORK NOT APPLIED: {self.HOSTILE}", [f"warned {self.HOSTILE}"],
                steps=[f"first {self.HOSTILE}", f"last {self.HOSTILE}"], iface="eth0", backend="ifupdown",
            )
            ctl = con.edited()
            ctl.tab_idx = 1
            con.action(ctl, "act_apply_network")
            self.assertEqual(ctl.banner[0], con.tui.BG_DANGER, status)
            for part in (f"NETWORK NOT APPLIED: {self.AS_TEXT}", f"Warning: warned {self.AS_TEXT}", f"Last step: last {self.AS_TEXT}"):
                self.assertIn(part, ctl.banner[1], status)
            self.assertEqual(ctl.modal_title, "NETWORK RESULT" if status == "broken" else "", status)
            if status == "broken":  # the report viewer lists every step
                plain = [strip_ansi(line) for line in ctl.modal_lines]
                self.assertEqual(plain[1:], [f"Step: first {self.AS_TEXT}", f"Step: last {self.AS_TEXT}"])
                self.assertTrue(plain[0].startswith(f"NETWORK NOT APPLIED: {self.AS_TEXT}"), plain[0])
            self.assert_text_only([ctl.banner[1], *ctl.modal_lines], status)
            for cols, rows in SCREENS:
                self.assert_text_only(con.tui.render_config_frame(cols, rows, ctl), (status, cols, rows))

    def test_the_reason_for_read_only_fields_is_drawn_as_text(self) -> None:
        for setup_completed in (True, False):
            con = NetConsole(self, setup_completed=setup_completed)
            con.set_probe(manager="", backend="", reason=f"two managers, says {self.HOSTILE}", addresses=("192.168.10.50/24",))
            ctl = con.controller()
            ctl.tab_idx = 1
            render = con.tui.render_config_frame if setup_completed else con.tui.render_wizard_frame
            for cols, rows in SCREENS:
                frame = render(cols, rows, ctl)
                shown = " ".join(" ".join(strip_ansi(line).split()) for line in frame)
                self.assertIn(f"Network settings are read-only: two managers, says {self.AS_TEXT}. eth0 now has 192.168.10.50/24.", shown)
                self.assert_text_only(frame, (setup_completed, cols, rows))
            fields = ctl.fields_for_tab(1) if setup_completed else ctl.fields_for_wizard(0)
            con.tui.toggle_or_begin_edit(ctl, next(f for f in fields if f.kind == "info"))  # Enter on a read-only row
            self.assertEqual(ctl.banner[1], f"NETWORK NOT CHANGED: two managers, says {self.AS_TEXT}")
            self.assert_text_only(render(160, 45, ctl), setup_completed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
