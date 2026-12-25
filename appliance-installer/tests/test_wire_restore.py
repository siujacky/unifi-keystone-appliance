#!/usr/bin/env python3
"""Tests for the restore, reconcile and reset wiring of the tty1 console and the installer (stdlib unittest only).

Safety, as in test_review2_tty1_console.py, whose harness this file reuses. The console is never started as a
process: its module is loaded with importlib and `run_privileged`, `execute_appliance_action`, `subprocess` and
every library function that mounts, archives or stops a container are replaced before anything is called. What
has no stub raises. Every AppliancePaths lives in a temporary directory and carries a fake runner. The tests
that use the real library let tar and zstd through and nothing else. The installer runs with --dry-run only,
on a PATH without a tool that changes the machine; its real Phase 5 lines run as a fragment in which docker
and python3 are recording shell functions.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import importlib.util
import io
import json
import os
import re
import shlex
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

from test_appliance_installer import BIN_DIR, cfg_lib, strip_ansi  # noqa: E402
from test_identity_restore import (  # noqa: E402
    A_PORTABLE,
    PG_KEY,
    FakeRunner,
    host_values,
    init_pgdata,
    make_unit,
    old_style_archive,
    snapshot,
    write_identity,
)
from test_review2_installer import run_dry, run_fragment, script_text  # noqa: E402
from test_review2_tty1_console import DOWN, ENTER, ESC, Console, _FakeSubprocess, _Recorder  # noqa: E402

RIGHT = b"\x1b[C"
BACKSPACE = b"\x7f"
USB = {"path": "/dev/sdz1", "mountpoint": "", "fstype": "vfat", "label": "BACKUP", "size": "58G"}
TEST_08_VIEWPORTS = ((80, 25), (100, 37), (120, 34), (175, 45))
SCREENS = ((80, 25), (100, 37), (128, 48), (160, 45))  # every new screen text is looked at in these sizes
HAVE_ARCHIVE_TOOLS = bool(shutil.which("tar") and shutil.which("zstd"))
PROMPT_END = "[Y] = Restore   [N / Esc] = Cancel"
BUSY_RESTORE = "RESTORING PROTECT IDENTITY - CAMERA DETECTION PAUSES FOR ABOUT A MINUTE..."
TAKEOVER = "This unit takes over that Protect pairing. If the backup came from another unit, power that unit off first."
KEPT = "Kept from this unit: database key, GPU assignment, network address."
FIREWALL_LINE = "Firewall: ufw rules still name the previous console. [ Apply Network & Firewall Rules Now ] on tab 2 updates them."
NINE_FIELDS = {
    "system_hostname": "typed-host",
    "network_iface": "enp9s0",
    "network_mode": "static",
    "static_ip_cidr": "10.20.30.40/24",
    "static_gateway": "10.20.30.1",
    "static_dns": "10.20.30.2",
    "advertise_ip": "10.20.30.40",
    "ssh_enabled": False,
    "powerbtn_hold_seconds": 1.7,
}


class RefusingRunner:
    """The runner of a sandbox whose library calls are all stubs: reaching it means a stub is missing."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(self, argv: list[str], timeout: float, stdin_text: str | None = None) -> cfg_lib.CmdResult:
        self.calls.append(list(argv))
        raise AssertionError(f"a library command reached the runner without a stub: {argv!r}")


@contextlib.contextmanager
def helper_scripts(present: bool):  # type: ignore[no-untyped-def]
    """Make the two optional helpers of the reload look installed, or not, whatever this host has."""
    names = {"/usr/local/bin/keystone-gpu-autoconfig", "/usr/local/bin/keystone-vram-warmup"}
    real = Path.is_file

    def is_file(self: Path, *args: Any, **kwargs: Any) -> bool:
        return present if str(self) in names else real(self, *args, **kwargs)

    with mock.patch.object(Path, "is_file", is_file):
        yield


def no_clock(frame: list[str]) -> list[str]:
    """A monitor frame without the wall clock of its first row, so that two renders can be compared."""
    return [re.sub(r"(\d{4}-\d\d-\d\d )?\d\d:\d\d:\d\d", "CLOCK", frame[0]), *frame[1:]]


def assert_frame(case: unittest.TestCase, frame: list[str], cols: int, rows: int) -> list[str]:
    """Every frame fills the screen exactly; returns its rows without colour codes."""
    case.assertEqual(len(frame), rows)
    plain = [strip_ansi(ln) for ln in frame]
    for ln in plain:
        case.assertEqual(len(ln), cols, ln)
    return plain


class Wired(Console):
    """The console harness with a USB stick plugged in and a runner that refuses every command."""

    def __init__(self, case: unittest.TestCase, **kwargs: Any) -> None:
        super().__init__(case, **kwargs)
        self.root = self.paths.keystone_dir.parents[1]
        self.paths.runner = RefusingRunner()
        self.tui.list_removable_usb_partitions = lambda: [dict(USB)]
        self.tui.get_live_term_size = lambda *_a, **_k: (120, 34)

    def inspected(self, **changes: Any) -> dict[str, Any]:
        """What inspect_latest_identity_on_usb returns, with its private copy on disk."""
        stage = Path(tempfile.mkdtemp(prefix=".identity-inspect-", dir=self.paths.keystone_dir))
        (stage / "files").mkdir()
        (stage / "files" / "config.yaml").write_text("staged\n", encoding="utf-8")
        result: dict[str, Any] = {
            "archive": "keystone-identity-old-unit-20261224-010203.tar.zst",
            "format": 2,
            "created": "2026-12-24T01:02:03+00:00",
            "source_host": "old-unit",
            "files": ["config.yaml", "state/device.crt", "state/device.key"],
            "settings": {"KEYSTONE_CONTROLLER_IP": "192.168.10.1"},
            "ignored_keys": [],
            "controller_ip": "192.168.10.1",
            "local_controller_ip": "192.168.50.1",
            "warnings": [],
            "sha256": {},
            "exact_settings": False,
            "absent_files": [],
            "stage_dir": str(stage),
        }
        result.update(changes)
        return result

    def report(self, **changes: Any) -> dict[str, Any]:
        """What apply_identity_restore returns for a backup in the current format."""
        result: dict[str, Any] = {
            "archive": "keystone-identity-old-unit-20261224-010203.tar.zst",
            "format": 2,
            "created": "2026-12-24T01:02:03+00:00",
            "source_host": "old-unit",
            "files_restored": ["config.yaml", "state/device.crt", "state/device.key"],
            "files_removed": [],
            "settings_applied": ["KEYSTONE_CONTROLLER_IP", "KEYSTONE_CONTROLLER_API_KEY"],
            "settings_kept_local": ["COMPOSE_FILE", "KEYSTONE_DEVICE_ADVERTISE_IP", PG_KEY],
            "ignored_keys": [],
            "controller_ip_before": "192.168.50.1",
            "controller_ip": "192.168.10.1",
            "rollback_path": "/etc/keystone-appliance/identity-rollback/pre-restore-20261224-010203.tar.zst",
            "keystone_stopped": True,
            "warnings": [],
        }
        result.update(changes)
        return result

    def stub_restore(self, *, apply: Any = None, **inspect_changes: Any) -> tuple[_Recorder, _Recorder, dict[str, Any]]:
        """Stubs for the two library calls of a restore; `apply` is a report, or an exception to raise."""
        inspected = self.inspected(**inspect_changes)
        inspect_stub = _Recorder(inspected)
        self.tui.inspect_latest_identity_on_usb = inspect_stub
        outcome = self.report() if apply is None else apply

        def applied(_paths: Any, _inspected: Any) -> dict[str, Any]:
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        apply_stub = _Recorder(applied)
        self.tui.apply_identity_restore = apply_stub
        self.tui.discard_inspected_identity = cfg_lib.discard_inspected_identity  # only removes the private copy
        return inspect_stub, apply_stub, inspected

    def write_status(self, *, age: float = 0.0, **checks: tuple[str, str]) -> None:
        """reconcile-status.json as the library records it; a check is name=(state, message)."""
        stamp = dt.datetime.fromtimestamp(self.clock.time() - age, dt.timezone.utc).isoformat(timespec="seconds")
        doc = {"updated": stamp, "checks": {name: {"state": st, "message": msg} for name, (st, msg) in checks.items()}}
        path = cfg_lib.reconcile_status_path(self.paths)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def all_ok(self) -> None:
        self.write_status(
            protect_access=("ok", "Database access rule matches Protect console 192.168.10.1."),
            db_admin=("ok", cfg_lib._MSG_DB_OK),
        )

    def reload_records(self, **checks: tuple[str, str]) -> None:
        """The stubbed reload records a reconcile result, as the real one does; without checks: everything is fine."""

        def record(*_args: Any, **_kwargs: Any) -> None:
            self.clock.now += 40.0  # a reload takes its time, so the record is newer than any before it
            self.write_status(**checks) if checks else self.all_ok()

        self.exec_action.side_effect = record

    def allow_archive_tools(self) -> None:
        """For the tests that run the real library: tar and zstd run, sync is answered, every other command raises."""

        def run(argv: list[str], **kwargs: Any) -> Any:
            if argv == ["sync"]:
                return subprocess.CompletedProcess(argv, 0, "", "")
            if argv[0] not in ("tar", "zstd"):
                self.sp.unexpected.append(list(argv))
                raise AssertionError(f"unstubbed subprocess.run: {argv!r}")
            return subprocess.run(argv, **kwargs)

        def popen(argv: list[str], *args: Any, **kwargs: Any) -> Any:
            if argv[0] != "zstd":
                self.sp.unexpected.append(list(argv))
                raise AssertionError(f"unstubbed subprocess.Popen: {argv!r}")
            return subprocess.Popen(argv, *args, **kwargs)

        self.sp.canned = run
        self.sp.Popen = popen  # type: ignore[method-assign]
        for name in ("inspect_latest_identity_on_usb", "apply_identity_restore", "discard_inspected_identity",
                     "identity_backup_warnings", "backup_identity_to_usb", "factory_reset_adoption_identity"):
            setattr(self.tui, name, getattr(cfg_lib, name))
        self.paths.runner = FakeRunner()

    def privileged(self) -> list[tuple[list[str], Any]]:
        return [(list(args[0]), kwargs.get("timeout")) for args, kwargs in self.run_priv.calls]

    def modal_rows(self, ctl: Any, cols: int, rows: int) -> list[str]:
        """The viewer's body as drawn on a screen of this size, with the frame's geometry checked."""
        plain = assert_frame(self.case, self.tui.render_config_frame(cols, rows, ctl), cols, rows)
        return [ln.rstrip() for ln in plain[4 : rows - 2]]


def compose(kdir: str, *verb: str) -> list[str]:
    return [
        "/usr/bin/docker", "compose", "--project-directory", kdir,
        "-f", f"{kdir}/docker-compose.yml", "-f", f"{kdir}/docker-compose.cuda.yml",
        "-f", f"{kdir}/docker-compose.ollama.yml", "-f", f"{kdir}/docker-compose.whisper.yml",
        *verb,
    ]


def reconcile_argv(kdir: str) -> list[str]:
    return ["/usr/bin/python3", "/usr/local/bin/keystone-config-ctl", "--keystone-dir", kdir, "reconcile"]


# ----------------------------------------------------------------------------------------------------------------------
# 0. Library
# ----------------------------------------------------------------------------------------------------------------------
class LibraryTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = make_unit(Path(tmp.name))
        self.paths.runner = RefusingRunner()
        self.hba = init_pgdata(self.paths) / "pg_hba.conf"
        sp = _FakeSubprocess()  # the library may start nothing here: any command raises and is recorded
        guard = mock.patch.object(cfg_lib, "subprocess", sp)
        guard.start()
        self.addCleanup(guard.stop)
        self.addCleanup(lambda: self.assertEqual(sp.calls, [], "the library started a command"))

    def rules(self) -> list[str]:
        return [ln.split()[3] for ln in self.hba.read_text(encoding="utf-8").splitlines() if ln.startswith("hostssl")]

    def test_access_rules_judge_an_ipv4_mapped_peer_by_the_address_as_typed(self) -> None:
        # ::ffff:10.0.0.1/64 masks to ::/64, which would admit every address of that IPv6 /64.
        for wide in ("::ffff:10.0.0.1/64", "::ffff:10.0.0.1/96", "::ffff:a00:1/1", "::ffff:10.0.0.0/95"):
            self.assertTrue(cfg_lib.sync_postgres_protect_access(self.paths, "192.168.50.1", f"10.9.9.9, {wide}"), wide)
            self.assertEqual(self.rules(), ["192.168.50.1/32", "10.9.9.9/32"], wide)
            self.hba.write_text(self.hba.read_text(encoding="utf-8").replace("192.168.50.1/32", "192.168.1.1/32"), encoding="utf-8")
        # What was accepted before still is: mapped and narrower than /96 becomes the IPv4 network.
        cfg_lib.sync_postgres_protect_access(self.paths, "192.168.50.1", "::ffff:10.0.0.7, ::ffff:10.1.0.9/120, fd00::/64")
        self.assertEqual(self.rules(), ["192.168.50.1/32", "10.0.0.7/32", "10.1.0.0/24", "fd00::/64"])

    def test_a_mapped_console_address_wider_than_96_never_replaces_the_rule(self) -> None:
        before = self.hba.read_text(encoding="utf-8")
        self.assertFalse(cfg_lib.sync_postgres_protect_access(self.paths, "::ffff:10.0.0.1/64", ""))
        self.assertEqual(self.hba.read_text(encoding="utf-8"), before)

    def test_a_console_address_that_gives_no_rule_is_not_reported_as_matching(self) -> None:
        before = self.hba.read_text(encoding="utf-8")
        for wide in ("::ffff:10.0.0.1/64", "::ffff:10.0.0.1/96", "::ffff:a00:1/1", "10.0.0.1/0"):
            result = cfg_lib._reconcile_protect_access(self.paths, {"KEYSTONE_CONTROLLER_IP": wide})
            self.assertEqual(result, ("failed", cfg_lib._MSG_HBA_BAD_CONSOLE), wide)
            self.assertEqual(self.hba.read_text(encoding="utf-8"), before, "the old rule stays")
        for good, rule in (
            ("::ffff:10.0.0.7", "10.0.0.7/32"), ("::ffff:10.1.0.9/120", "10.1.0.0/24"), ("fd00::5", "fd00::5/128"),
            ("::ffff:10.1.0.9/97", "0.0.0.0/1"),
        ):
            state, _message = cfg_lib._reconcile_protect_access(self.paths, {"KEYSTONE_CONTROLLER_IP": good})
            self.assertEqual((state, self.rules()), ("repaired", [rule]), good)
            state, _message = cfg_lib._reconcile_protect_access(self.paths, {"KEYSTONE_CONTROLLER_IP": good})
            self.assertEqual(state, "ok", good)

    def test_restore_wrapper_returns_the_files_that_were_written(self) -> None:
        checked = {"archive": "keystone-identity-x.tar.zst", "files": ["config.yaml", "state/device.crt", "state/device.key"]}
        applied = {"archive": "keystone-identity-x.tar.zst", "files_restored": ["state/device.crt"]}
        with mock.patch.object(cfg_lib, "inspect_latest_identity_on_usb", return_value=checked) as inspect, \
                mock.patch.object(cfg_lib, "apply_identity_restore", return_value=applied) as apply:
            got = cfg_lib.restore_latest_identity_from_usb(self.paths, USB)
        self.assertEqual(got, ("keystone-identity-x.tar.zst", ["state/device.crt"]))
        inspect.assert_called_once_with(self.paths, USB)
        apply.assert_called_once_with(self.paths, checked)


# ----------------------------------------------------------------------------------------------------------------------
# 1. Reload
# ----------------------------------------------------------------------------------------------------------------------
class ReloadActionTests(unittest.TestCase):
    def reload(self, con: Wired) -> tuple[str, str]:
        return con.real_execute_action(con.paths, "reload")

    def test_reload_brings_the_database_up_and_reconciles_before_the_recreate(self) -> None:
        con = Wired(self, setup_completed=True)
        kdir = str(con.paths.keystone_dir)
        with helper_scripts(True):
            result = self.reload(con)
        self.assertEqual(
            con.privileged(),
            [
                (["/usr/bin/python3", "/usr/local/bin/keystone-gpu-autoconfig", "--keystone-dir", kdir], 30),
                (compose(kdir, "up", "-d", "postgres"), 120),
                (reconcile_argv(kdir), 120),
                (compose(kdir, "up", "-d", "--force-recreate", "keystone", "ollama", "whisper"), 240),
                (["/usr/bin/python3", "/usr/local/bin/keystone-vram-warmup", "--keystone-dir", kdir], 120),
            ],
        )
        self.assertEqual(result, (con.tui.BG_OK, "ALL AI MODELS & CONTAINERS RELOADED & PRE-WARMED IN VRAM"))

        con.run_priv.calls.clear()
        with helper_scripts(False):
            self.reload(con)
        self.assertEqual(
            [argv for argv, _ in con.privileged()],
            [
                compose(kdir, "up", "-d", "postgres"),
                reconcile_argv(kdir),
                compose(kdir, "up", "-d", "--force-recreate", "keystone", "ollama", "whisper"),
            ],
        )

    def test_exit_codes_of_database_start_and_reconcile_are_ignored(self) -> None:
        con = Wired(self, setup_completed=True)

        def answer(argv: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
            failed = argv[-1] in ("postgres", "reconcile")
            return subprocess.CompletedProcess(argv, 1 if failed else 0, "", "boom" if failed else "")

        con.run_priv.result = answer
        with helper_scripts(True):
            result = self.reload(con)
        self.assertEqual([argv[-1] for argv, _ in con.privileged()][1:4], ["postgres", "reconcile", "whisper"])
        self.assertEqual(result[0], con.tui.BG_OK)

    def test_reload_is_amber_when_a_database_check_is_deferred_or_failed(self) -> None:
        amber = "RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)"
        ok = ("ok", cfg_lib._MSG_DB_OK)
        cases = (
            ({"db_admin": ("deferred", cfg_lib._MSG_DB_NOT_RUNNING), "protect_access": ok}, True),
            ({"db_admin": ok, "protect_access": ("failed", cfg_lib._MSG_HBA_BAD_CONSOLE)}, True),
            ({"db_admin": ("failed", cfg_lib._MSG_DB_REFUSED), "protect_access": ("deferred", "x")}, True),
            ({"db_admin": ok, "protect_access": ok}, False),
            ({"db_admin": ("repaired", cfg_lib._MSG_DB_REPAIRED), "protect_access": ok}, False),
            ({"db_admin": ("waiting", cfg_lib._MSG_DB_WAITING), "protect_access": ("waiting", cfg_lib._MSG_HBA_WAITING)}, False),
        )
        for checks, attention in cases:
            con = Wired(self, setup_completed=True)
            # The status is written by the reconcile call itself: the result must be read after it, not before.
            con.run_priv.side_effect = lambda argv, timeout=180, c=con, k=checks: (
                c.write_status(**k) if argv[-1] == "reconcile" else None
            )
            with helper_scripts(True):
                style, msg = self.reload(con)
            with self.subTest(checks=checks):
                self.assertEqual((style, msg) == (con.tui.BG_WARN, amber), attention, msg)
                self.assertEqual(style == con.tui.BG_OK, not attention)
                self.assertLessEqual(len(f" SAVED & APPLIED: {msg} "), 80)

    def test_a_failed_recreate_or_warm_up_keeps_its_own_result(self) -> None:
        con = Wired(self, setup_completed=True)
        con.write_status(db_admin=("failed", cfg_lib._MSG_DB_REFUSED), protect_access=("ok", "fine"))
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 1 if "--force-recreate" in argv else 0, "", "no such service: keystone"
        )
        with helper_scripts(True):
            self.assertEqual(self.reload(con), (con.tui.BG_DANGER, "RELOAD ERROR: no such service: keystone"))
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 1 if argv[1].endswith("vram-warmup") else 0, "", ""
        )
        with helper_scripts(True):
            style, msg = self.reload(con)
        self.assertEqual(style, con.tui.BG_WARN)
        self.assertIn("VRAM PRE-WARM DID NOT FINISH", msg)

    def test_no_status_file_leaves_the_reload_green(self) -> None:
        con = Wired(self, setup_completed=True)
        with helper_scripts(False):
            self.assertEqual(self.reload(con)[0], con.tui.BG_OK)

    def test_a_recreate_that_fails_without_a_printed_line_still_gives_a_result(self) -> None:
        con = Wired(self, setup_completed=True)
        for out, err in (("", "\n"), ("", "   "), ("\n\n \n", ""), ("", ""), (None, None), (" \n", "\t\n")):
            con.run_priv.result = lambda argv, timeout=180, out=out, err=err: subprocess.CompletedProcess(
                argv, 1 if "--force-recreate" in argv else 0, out, err
            )
            with self.subTest(out=out, err=err), helper_scripts(False):
                self.assertEqual(self.reload(con), (con.tui.BG_DANGER, "RELOAD ERROR: reload failed"))
        # The last printed line is still the one shown, and a blank line after it does not hide it.
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 1 if "--force-recreate" in argv else 0, "", "pulling\nno such service: keystone\n \n"
        )
        with helper_scripts(False):
            self.assertEqual(self.reload(con), (con.tui.BG_DANGER, "RELOAD ERROR: no such service: keystone"))
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 1 if "--force-recreate" in argv else 0, "written to stdout\n", "\n"
        )
        with helper_scripts(False):
            self.assertEqual(self.reload(con), (con.tui.BG_DANGER, "RELOAD ERROR: written to stdout"))

    def test_reload_error_cannot_draw_on_the_terminal(self) -> None:
        con = Wired(self, setup_completed=True)
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 1 if "--force-recreate" in argv else 0, "", "daemon \x1b[2J\x07said\tno"
        )
        with helper_scripts(False):
            self.assertEqual(self.reload(con), (con.tui.BG_DANGER, "RELOAD ERROR: daemon ?[2J?said?no"))


# ----------------------------------------------------------------------------------------------------------------------
# 2. USB restore, with the library calls stubbed
# ----------------------------------------------------------------------------------------------------------------------
class RestoreFlowTests(unittest.TestCase):
    TO_RESTORE_ROW = (b"4", b"7", DOWN, DOWN)  # Configure, tab 7, "Restore Latest Protect Identity"

    def test_refused_archive_changes_nothing_and_stops_nothing(self) -> None:
        refusals = (
            (ValueError("Refusing identity archive: its files do not match its manifest"),
             "USB RESTORE REFUSED: its files do not match its manifest"),
            (ValueError("Backup archive is damaged or is not an identity backup"),
             "USB RESTORE REFUSED: Backup archive is damaged or is not an identity backup"),
            (FileNotFoundError("No keystone-identity-*.tar.zst found on /dev/sdz1"),
             "USB RESTORE REFUSED: No keystone-identity-*.tar.zst found on /dev/sdz1"),
            (OSError("Could not mount /dev/sdz1 (mount exit code 32)"),
             "USB RESTORE REFUSED: Could not mount /dev/sdz1 (mount exit code 32)"),
        )
        for error, banner in refusals:
            con = Wired(self, setup_completed=True)
            ctl = con.controller()
            before = snapshot(con.root)

            def refuse(*_args: Any, exc: BaseException = error) -> None:
                raise exc

            con.tui.inspect_latest_identity_on_usb = _Recorder(refuse)
            with self.subTest(error=str(error)):
                self.assertIsNone(con.action(ctl, "act_usb_restore"))
                self.assertEqual(ctl.banner, (con.tui.BG_DANGER, banner))
                self.assertLessEqual(len(banner) + 2, 80)
                self.assertIsNone(ctl.confirm_usb_restore)
                self.assertEqual(ctl.modal_title, "")
                self.assertEqual(con.busy, ["CHECKING THE NEWEST BACKUP ON /dev/sdz1..."])
                self.assertEqual(con.run_priv.calls, [], "Keystone keeps running")
                self.assertEqual(con.exec_action.calls, [], "nothing is reloaded")
                self.assertEqual(con.paths.runner.calls, [])
                self.assertEqual(snapshot(con.root), before)

    def test_a_long_refusal_is_cut_after_a_word_on_80_columns(self) -> None:
        con = Wired(self, setup_completed=True)
        con.tui.get_live_term_size = lambda *_a, **_k: (80, 25)
        ctl = con.controller()

        def refuse(*_args: Any) -> None:
            raise ValueError("Refusing identity archive: state/aiport/device-state.json is larger than an identity file can be")

        con.tui.inspect_latest_identity_on_usb = _Recorder(refuse)
        con.action(ctl, "act_usb_restore")
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "USB RESTORE REFUSED: state/aiport/device-state.json is larger than an..."))
        self.assertLessEqual(len(ctl.banner[1]) + 2, 80)

    def test_no_usb_stick_asks_for_one(self) -> None:
        con = Wired(self, setup_completed=True)
        con.tui.list_removable_usb_partitions = lambda: []
        ctl = con.controller()
        con.action(ctl, "act_usb_restore")
        self.assertEqual(ctl.banner[0], con.tui.BG_WARN)
        self.assertIn("No removable USB partition detected", ctl.banner[1])
        self.assertIsNone(ctl.confirm_usb_restore)

    def test_enter_does_not_confirm_and_y_does(self) -> None:
        con = Wired(self, setup_completed=True)
        con.reload_records()
        inspect_stub, apply_stub, inspected = con.stub_restore()
        seen: dict[str, Any] = {}
        frames = con.run_main(
            *self.TO_RESTORE_ROW,
            ENTER,  # inspects and opens the confirmation
            lambda: seen.update(opened=con.frames[-1], asked=con.ctl.confirm_usb_restore),
            ENTER, b" ", b"\n", BACKSPACE, b"x", b"s", DOWN,  # none of these answers it
            lambda: seen.update(still=con.frames[-1], applied=len(apply_stub.calls), mode=con.frames[-1][0]),
            b"y",
            0.1,
        )
        self.assertEqual(len(inspect_stub.calls), 1)
        self.assertEqual(inspect_stub.calls[0][0], (con.paths, USB))
        self.assertIs(seen["asked"], inspected)
        self.assertTrue(seen["opened"][-1].rstrip().endswith(PROMPT_END), seen["opened"][-1])
        self.assertEqual(seen["still"], seen["opened"], "a key other than Y, N or Esc changed the confirmation")
        self.assertEqual(seen["applied"], 0, "Enter, Space or Backspace confirmed the restore")
        self.assertEqual(len(apply_stub.calls), 1)
        self.assertIs(apply_stub.calls[0][0][1], inspected, "the inspect result goes to the library unchanged")
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertEqual(con.run_priv.calls, [])
        busy = [fr[-1] for fr in frames if BUSY_RESTORE in fr[-1]]
        self.assertEqual(len(busy), 1, "the busy line is drawn once, before the restore starts")
        self.assertIn("RESTORE REPORT", frames[-1][3])
        self.assertIn("RESTORED & RELOADED", frames[-1][4])
        self.assertEqual(con.ctl.banner, (con.tui.BG_OK, "RESTORED & RELOADED"))
        self.assertIsNone(con.ctl.confirm_usb_restore)

    def test_upper_case_y_confirms_too(self) -> None:
        con = Wired(self, setup_completed=True)
        _inspect_stub, apply_stub, _ = con.stub_restore()
        con.run_main(*self.TO_RESTORE_ROW, ENTER, b"Y", 0.1)
        self.assertEqual(len(apply_stub.calls), 1)

    def test_keys_typed_while_the_backup_is_checked_cannot_confirm(self) -> None:
        con = Wired(self, setup_completed=True)
        inspect_stub, apply_stub, _ = con.stub_restore()
        inspect_stub.side_effect = lambda *_a: os.write(con.master, b"yY")  # typed during the mount and the check
        frames = con.run_main(*self.TO_RESTORE_ROW, ENTER, 0.1)
        self.assertEqual(apply_stub.calls, [])
        self.assertTrue(frames[-1][-1].rstrip().endswith(PROMPT_END))

    def test_keys_typed_during_the_restore_do_not_close_the_report(self) -> None:
        con = Wired(self, setup_completed=True)
        con.stub_restore()
        con.type_during_actions(ENTER + ESC)
        frames = con.run_main(*self.TO_RESTORE_ROW, ENTER, b"y", 0.1)
        self.assertIn("RESTORE REPORT", frames[-1][3])

    def test_n_or_esc_cancels_and_removes_the_temporary_copy(self) -> None:
        for key in (b"n", b"N", ESC):
            con = Wired(self, setup_completed=True)
            _inspect_stub, apply_stub, inspected = con.stub_restore()
            stage = Path(inspected["stage_dir"])
            seen: dict[str, Any] = {}
            frames = con.run_main(
                *self.TO_RESTORE_ROW, ENTER,
                lambda: seen.update(staged=stage.is_dir()),
                key,
                0.1,
            )
            with self.subTest(key=key):
                self.assertTrue(seen["staged"])
                self.assertFalse(stage.exists(), "the private copy of the backup is still on disk")
                self.assertEqual(apply_stub.calls, [])
                self.assertEqual(con.actions_run(), [])
                self.assertEqual(con.run_priv.calls, [])
                self.assertIsNone(con.ctl.confirm_usb_restore)
                self.assertIn("CONFIGURATION CENTER", frames[-1][0], "Esc answered the question and left Configure too")
                self.assertIn("USB RESTORE CANCELLED - NOTHING WAS CHANGED", frames[-1][-1])

    def test_a_console_stopped_with_the_question_open_removes_the_temporary_copy(self) -> None:
        con = Wired(self, setup_completed=True)
        _inspect_stub, apply_stub, inspected = con.stub_restore()
        con.run_main(*self.TO_RESTORE_ROW, ENTER)  # the script ends here: the harness stops main() as systemd does
        self.assertFalse(Path(inspected["stage_dir"]).exists())
        self.assertEqual(apply_stub.calls, [])

    def test_reload_runs_even_when_apply_raises(self) -> None:
        put_back = "Restore failed, previous identity put back: [Errno 28] No space left on device"
        not_back = (
            "Restore failed ([Errno 5] Input/output error) and the previous identity could not be put back "
            "(no rollback copy of state/device.key). Rollback copy: /etc/keystone-appliance/identity-rollback/pre-restore-x.tar.zst"
        )
        no_copy = "Could not save a rollback copy of the current identity ([Errno 28] No space left on device). Nothing was changed."
        cases = (
            (RuntimeError(put_back), "RESTORE FAILED: [Errno 28] No space left on device. PREVIOUS IDENTITY PUT BACK."),
            (RuntimeError(not_back), "RESTORE FAILED - PREVIOUS IDENTITY NOT PUT BACK, SEE REPORT"),
            (RuntimeError(no_copy), "RESTORE FAILED: NO ROLLBACK COPY COULD BE SAVED. NOTHING WAS CHANGED."),
            (OSError("[Errno 30] Read-only file system"), "RESTORE FAILED: [Errno 30] Read-only file system - SEE REPORT"),
        )
        for error, banner in cases:
            con = Wired(self, setup_completed=True)
            con.reload_records()
            ctl = con.controller()
            _inspect_stub, apply_stub, inspected = con.stub_restore(apply=error)
            con.action(ctl, "act_usb_restore")
            con.tui.run_usb_restore(ctl, con.busy.append)
            with self.subTest(error=str(error)):
                self.assertEqual(len(apply_stub.calls), 1)
                self.assertEqual(con.actions_run(), ["reload"], "Keystone was stopped: the reload has to run")
                self.assertEqual(ctl.banner, (con.tui.BG_DANGER, banner))
                self.assertEqual(ctl.modal_title, "RESTORE REPORT")
                report = [strip_ansi(ln) for ln in ctl.modal_lines]
                self.assertEqual(report[0], banner)
                said, _, copy = str(error).partition(" Rollback copy: ")
                self.assertEqual(report[1], said, "the report holds the library's whole text")
                self.assertTrue(ctl.modal_lines[1].startswith(con.tui.RED))
                if copy:
                    # The path the operator has to type is never split in the middle on a narrow screen.
                    self.assertEqual(report[2], "Rollback copy: pre-restore-x.tar.zst in /etc/keystone-appliance/identity-rollback")
                self.assertEqual(report[-1], "Reload: STUB RELOAD DONE")
                for cols, rows in SCREENS:
                    rows_drawn = con.modal_rows(ctl, cols, rows)
                    drawn = " ".join(ln.strip() for ln in rows_drawn)
                    self.assertNotIn("~", drawn)
                    for line in report:
                        self.assertIn(" ".join(line.split()), drawn, f"cut at {cols}x{rows}")
                    if copy and cols == 80:
                        self.assertIn("     /etc/keystone-appliance/identity-rollback", rows_drawn)

    def test_failed_restore_with_a_failed_reload_says_both(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        con.stub_restore(apply=RuntimeError("Restore failed, previous identity put back: disk full"))
        con.exec_action.result = (con.tui.BG_DANGER, "RELOAD ERROR: no such service: keystone")
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESTORE FAILED AND RELOAD FAILED - SEE REPORT"))
        report = [strip_ansi(ln) for ln in ctl.modal_lines]
        self.assertIn("Restore failed, previous identity put back: disk full", report)
        self.assertEqual(report[-1], "Reload: RELOAD ERROR: no such service: keystone")

    def test_a_long_reason_never_pushes_the_put_back_notice_off_an_80_column_screen(self) -> None:
        con = Wired(self, setup_completed=True)
        con.tui.get_live_term_size = lambda *_a, **_k: (80, 25)
        ctl = con.controller()
        reason = "[Errno 28] No space left on device: '/opt/keystone/state/.device-state.json.restore-tmp'"
        con.stub_restore(apply=RuntimeError(f"Restore failed, previous identity put back: {reason}"))
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        style, text = ctl.banner
        self.assertEqual(style, con.tui.BG_DANGER)
        self.assertLessEqual(len(text) + 2, 80)
        self.assertEqual(text, "RESTORE FAILED: [Errno 28] No space left on... PREVIOUS IDENTITY PUT BACK.")
        ctl.modal_title = ""
        footer = strip_ansi(con.tui.render_config_frame(80, 25, ctl)[-1])
        self.assertEqual(footer.strip(), text)

    def test_a_put_back_notice_without_a_copy_says_none(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        con.stub_restore(apply=RuntimeError(
            "Restore failed (disk full) and the previous identity could not be put back (disk full). Rollback copy: none"
        ))
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        report = [strip_ansi(ln) for ln in ctl.modal_lines]
        self.assertEqual(report[1], "Restore failed (disk full) and the previous identity could not be put back (disk full).")
        self.assertEqual(report[2], "Rollback copy: none (there was no identity before)")

    def test_a_refusal_after_y_reloads_nothing_and_shows_the_library_text_as_it_is(self) -> None:
        for text in (
            "Another restore is running on this unit. Nothing was changed.",
            "Keystone could not be stopped (docker stop exit code 1). Nothing was changed.",
            "This backup check is no longer valid. Inspect the backup again.",
        ):
            con = Wired(self, setup_completed=True)
            ctl = con.controller()
            ctl.draft.detector_variant = "yolox_s"  # an unsaved edit: a refusal must not reload the draft
            ctl.dirty = True
            con.stub_restore(apply=ValueError(text))
            con.action(ctl, "act_usb_restore")
            con.tui.run_usb_restore(ctl, con.busy.append)
            with self.subTest(text=text):
                self.assertEqual(ctl.banner, (con.tui.BG_DANGER, f"USB RESTORE REFUSED: {text}"))
                self.assertEqual(con.actions_run(), [], "nothing was written and Keystone was not stopped")
                self.assertEqual(con.run_priv.calls, [])
                self.assertEqual(ctl.draft.detector_variant, "yolox_s")
                self.assertTrue(ctl.dirty)
                self.assertIsNone(ctl.confirm_usb_restore)
                for cols, rows in SCREENS:
                    drawn = " ".join(ln.strip() for ln in con.modal_rows(ctl, cols, rows))
                    self.assertIn(f"USB RESTORE REFUSED: {text}", drawn)

    def test_settings_that_no_longer_load_do_not_cost_the_operator_the_report(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        not_back = (
            "Restore failed (disk full) and the previous identity could not be put back (disk full). "
            "Rollback copy: /etc/keystone-appliance/identity-rollback/pre-restore-x.tar.zst"
        )
        con.stub_restore(apply=RuntimeError(not_back))
        con.action(ctl, "act_usb_restore")
        con.paths.config_path.write_bytes(b"\xff\xfe half a file")  # what load_all_settings cannot read
        with self.assertRaises(UnicodeDecodeError):
            cfg_lib.load_all_settings(con.paths)
        ctl.draft.detector_variant = "yolox_s"  # an unsaved edit of the draft that cannot be replaced
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESTORE FAILED - PREVIOUS IDENTITY NOT PUT BACK, SEE REPORT"))
        self.assertEqual(
            strip_ansi(ctl.modal_lines[3]), "Rollback copy: pre-restore-x.tar.zst in /etc/keystone-appliance/identity-rollback"
        )
        # The draft is still the one from before the restore, and the report says so: saving it would write it back.
        self.assertEqual(ctl.draft.detector_variant, "yolox_s")
        stale = "Settings on screen are from before the restore (they could not be read again): do not save them."
        self.assertEqual(strip_ansi(ctl.modal_lines[1]), stale)
        self.assertTrue(ctl.modal_lines[1].startswith(con.tui.RED))
        self.assertEqual(strip_ansi(ctl.modal_lines[-1]), "Reload: STUB RELOAD DONE")
        for cols, rows in SCREENS:
            drawn = " ".join(ln.strip() for ln in con.modal_rows(ctl, cols, rows))
            self.assertIn(stale, drawn, f"cut at {cols}x{rows}")

    def test_interrupts_are_not_swallowed(self) -> None:
        for interrupt in (KeyboardInterrupt(), SystemExit(3)):
            con = Wired(self, setup_completed=True)
            ctl = con.controller()
            con.stub_restore(apply=interrupt)
            con.action(ctl, "act_usb_restore")
            with self.assertRaises(type(interrupt)):
                con.tui.run_usb_restore(ctl, con.busy.append)
            self.assertIsNone(ctl.confirm_usb_restore)

    def test_a_busy_line_that_cannot_be_drawn_leaves_no_private_copy_behind(self) -> None:
        for error in (OSError(5, "Input/output error"), KeyboardInterrupt()):
            con = Wired(self, setup_completed=True)
            ctl = con.controller()
            _inspect_stub, apply_stub, inspected = con.stub_restore()
            con.action(ctl, "act_usb_restore")
            stage = Path(inspected["stage_dir"])
            self.assertTrue(stage.is_dir())

            def no_screen(_msg: str, exc: BaseException = error) -> None:
                raise exc

            with self.subTest(error=type(error).__name__):
                with self.assertRaises(type(error)):
                    con.tui.run_usb_restore(ctl, no_screen)
                self.assertFalse(stage.exists(), "main()'s clean-up no longer knows this copy: it has to go here")
                self.assertEqual(apply_stub.calls, [])
                self.assertEqual(con.actions_run(), [])
                self.assertEqual(con.run_priv.calls, [])

    def test_a_reload_that_fails_without_a_printed_line_still_opens_the_report(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        con.stub_restore()
        con.tui.execute_appliance_action = con.real_execute_action  # the real reload; run_privileged stays the stub
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 1 if "--force-recreate" in argv else 0, "", "\n"
        )
        con.action(ctl, "act_usb_restore")
        with helper_scripts(False):
            con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESTORED BUT RELOAD FAILED: reload failed"))
        self.assertEqual(ctl.modal_title, "RESTORE REPORT")
        self.assertEqual(strip_ansi(ctl.modal_lines[-1]), "Reload: RELOAD ERROR: reload failed")
        # The factory reset calls the same reload.
        con.tui.factory_reset_adoption_identity = _Recorder(None)
        with helper_scripts(False):
            con.tui.run_adoption_reset(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESET DONE - RELOAD ERROR: reload failed"))

    def test_wizard_shows_the_console_address_the_backup_brought_not_the_first_boot_guess(self) -> None:
        # On a unit that is not set up, reload_from_disk takes 192.168.1.1 for the installer's placeholder and shows
        # the default gateway in its place. After a restore 192.168.1.1 can be the address of the restored pairing.
        for own in ("192.168.1.1", "192.168.50.1"):
            con = Wired(self, setup_completed=False, controller_ip=own)
            ctl = con.controller()

            def applied(paths: Any, _inspected: Any, own: str = own) -> dict[str, Any]:
                cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_CONTROLLER_IP": "192.168.1.1"})
                return con.report(controller_ip_before=own, controller_ip="192.168.1.1")

            con.stub_restore()
            con.tui.apply_identity_restore = _Recorder(applied)
            con.action(ctl, "act_usb_restore")
            con.tui.run_usb_restore(ctl, con.busy.append)
            with self.subTest(own=own):
                self.assertEqual(ctl.draft.controller_ip, "192.168.1.1", "the wizard shows the gateway, the report the backup's address")
                self.assertIn("Protect console: 192.168.1.1", " ".join(strip_ansi(ln) for ln in ctl.modal_lines))
                self.assertFalse(ctl.dirty, "the draft holds what is on disk")

        # A backup without a console address leaves the placeholder in .env: the guess is still what the wizard shows.
        con = Wired(self, setup_completed=False, controller_ip="192.168.1.1")
        ctl = con.controller()
        self.assertEqual(ctl.draft.controller_ip, "192.168.10.1")
        con.stub_restore(apply=con.report(
            settings_applied=["KEYSTONE_CONTROLLER_API_KEY"], controller_ip_before="192.168.1.1", controller_ip="192.168.1.1",
        ))
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(ctl.draft.controller_ip, "192.168.10.1")

    HOSTILE = "bad\x1b[2J\x07\n\x1bcname"  # clears the screen, rings the bell, breaks the line, resets the terminal

    def assert_cannot_draw(self, con: Wired, ctl: Any) -> None:
        """Nothing in the banner, the report or the frames drawn from them reaches the terminal as a control code."""
        drawn = [ctl.banner[1], *ctl.modal_lines]
        for cols, rows in SCREENS:
            drawn += con.tui.render_config_frame(cols, rows, ctl)
        for text in drawn:
            self.assertNotIn("\x1b[2J", text)
            self.assertTrue(strip_ansi(text).isprintable(), repr(text))  # what is left besides the console's own colours
        self.assertIn("bad?[2J???cname", " ".join(drawn), "the text is shown, with its control characters replaced")

    def test_text_of_a_refusal_or_a_failure_cannot_draw_on_the_terminal(self) -> None:
        bad = self.HOSTILE
        con = Wired(self, setup_completed=True)
        ctl = con.controller()

        def refuse(*_args: Any) -> None:
            raise ValueError(f"Refusing identity archive: {bad}")

        con.tui.inspect_latest_identity_on_usb = _Recorder(refuse)
        con.action(ctl, "act_usb_restore")
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "USB RESTORE REFUSED: bad?[2J???cname"))
        self.assert_cannot_draw(con, ctl)

        for error in (
            ValueError(f"Another restore ({bad}) is running on this unit. Nothing was changed."),
            RuntimeError(f"Restore failed, previous identity put back: {bad}"),
            RuntimeError(
                f"Restore failed ({bad}) and the previous identity could not be put back ({bad}). "
                f"Rollback copy: /etc/keystone-appliance/{bad}/pre-restore-x.tar.zst"
            ),
            OSError(bad),
        ):
            con = Wired(self, setup_completed=True)
            ctl = con.controller()
            con.stub_restore(apply=error)
            con.action(ctl, "act_usb_restore")
            con.tui.run_usb_restore(ctl, con.busy.append)
            with self.subTest(error=type(error).__name__):
                self.assertEqual(ctl.modal_title, "RESTORE REPORT")
                self.assert_cannot_draw(con, ctl)

    def test_text_of_a_report_cannot_draw_on_the_terminal(self) -> None:
        bad = self.HOSTILE
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        con.stub_restore(apply=con.report(warnings=[f"warned {bad}"], controller_ip_before=f"before {bad}", controller_ip=f"after {bad}"))
        con.exec_action.result = (con.tui.BG_WARN, f"reloaded {bad}")
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        report = [strip_ansi(ln) for ln in ctl.modal_lines]
        self.assertIn("Warning: warned bad?[2J???cname", report)
        self.assertIn("Protect console: after bad?[2J???cname (was before bad?[2J???cname)", report)
        self.assertEqual(report[-1], "Reload: reloaded bad?[2J???cname")
        self.assert_cannot_draw(con, ctl)

        # What docker prints when the reload fails goes into the banner: the reload itself hands it on clean.
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        con.stub_restore()
        con.tui.execute_appliance_action = con.real_execute_action  # the real reload; run_privileged stays the stub
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 1 if "--force-recreate" in argv else 0, "", bad.replace("\n", " ")
        )
        con.action(ctl, "act_usb_restore")
        with helper_scripts(False):
            con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESTORED BUT RELOAD FAILED: bad?[2J? ?cname"))
        con.tui.factory_reset_adoption_identity = _Recorder(None)
        with helper_scripts(False):
            con.tui.run_adoption_reset(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESET DONE - RELOAD ERROR: bad?[2J? ?cname"))

    def test_wizard_keeps_the_nine_draft_fields(self) -> None:
        con = Wired(self, setup_completed=False)
        ctl = con.controller()
        on_disk = {name: getattr(ctl.draft, name) for name in NINE_FIELDS}
        for name, value in NINE_FIELDS.items():
            self.assertNotEqual(on_disk[name], value, name)
            setattr(ctl.draft, name, value)
        ctl.draft.controller_ip = "10.99.99.99"  # typed in step 2: the backup's console address replaces it
        ctl.draft.detector_variant = "yolox_s"
        advertised = cfg_lib.read_env_map(con.paths.env_path).get("KEYSTONE_DEVICE_ADVERTISE_IP")

        def applied(paths: Any, _inspected: Any) -> dict[str, Any]:
            cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_CONTROLLER_IP": "192.168.10.1"})  # what a restore writes
            return con.report()

        con.stub_restore()
        con.tui.apply_identity_restore = _Recorder(applied)
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual({name: getattr(ctl.draft, name) for name in NINE_FIELDS}, NINE_FIELDS)
        self.assertTrue(ctl.dirty)
        self.assertEqual(ctl.draft.controller_ip, "192.168.10.1")
        self.assertNotEqual(ctl.draft.detector_variant, "yolox_s")
        self.assertEqual(sorted(con.tui.RESTORE_KEEPS_DRAFT), sorted(NINE_FIELDS))
        # The typed address stays in the draft; the console itself writes no advertise address during a restore.
        self.assertEqual(cfg_lib.read_env_map(con.paths.env_path).get("KEYSTONE_DEVICE_ADVERTISE_IP"), advertised)

    def test_each_kept_field_alone_marks_the_draft_dirty(self) -> None:
        for name, value in NINE_FIELDS.items():
            con = Wired(self, setup_completed=False)
            ctl = con.controller()
            setattr(ctl.draft, name, value)
            con.stub_restore()
            con.action(ctl, "act_usb_restore")
            con.tui.run_usb_restore(ctl, con.busy.append)
            with self.subTest(field=name):
                self.assertEqual(getattr(ctl.draft, name), value)
                self.assertTrue(ctl.dirty)

    def test_tab_7_is_not_marked_dirty_when_nothing_differs(self) -> None:
        con = Wired(self, setup_completed=True)
        con.reload_records()
        con.stub_restore()
        frames = con.run_main(b"4", b"7", DOWN, DOWN, ENTER, b"y", ENTER, 0.1)
        self.assertFalse(con.ctl.dirty)
        self.assertNotIn("UNSAVED EDITS", frames[-1][0])
        self.assertIn("RESTORED & RELOADED", frames[-1][-1], "the banner is still there when the report is closed")

    def test_wizard_asks_restores_and_reports_through_its_own_renderer(self) -> None:
        con = Wired(self, setup_completed=False)
        con.reload_records()
        _inspect_stub, apply_stub, _ = con.stub_restore()
        seen: dict[str, Any] = {}
        frames = con.run_main(
            RIGHT, DOWN, DOWN, DOWN, DOWN, DOWN,  # step 2, "Optional: Import Existing 11 KB Identity From USB"
            ENTER,
            lambda: seen.update(asked=con.frames[-1]),
            ENTER,
            lambda: seen.update(applied=len(apply_stub.calls)),
            b"y",
            lambda: seen.update(report=con.frames[-1]),
            ENTER,
            0.1,
        )
        self.assertIn("FIRST-BOOT SETUP WIZARD", seen["asked"][0])
        self.assertIn("RESTORE PROTECT IDENTITY FROM USB", seen["asked"][3])
        self.assertTrue(seen["asked"][-1].rstrip().endswith(PROMPT_END))
        self.assertEqual(seen["applied"], 0)
        self.assertEqual(len(apply_stub.calls), 1)
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertTrue(any(BUSY_RESTORE in fr[-1] and "SETUP WIZARD" in fr[0] for fr in frames))
        self.assertIn("RESTORE REPORT", seen["report"][3])
        self.assertIn("FIRST-BOOT SETUP WIZARD", frames[-1][0], "closing the report returns to the wizard")
        self.assertIn("STEP 2/4", frames[-1][0])
        self.assertIn("RESTORED & RELOADED", frames[-1][-1])

    def test_each_banner(self) -> None:
        ok = ("ok", cfg_lib._MSG_DB_OK)
        access_ok = ("ok", "Database access rule matches Protect console 192.168.10.1.")
        green_reload = ("BG_OK", "ALL AI MODELS & CONTAINERS RELOADED & PRE-WARMED IN VRAM")
        warm_up = ("BG_WARN", "AI MODELS & CONTAINERS RELOADED — VRAM PRE-WARM DID NOT FINISH")
        db_amber = ("BG_WARN", "RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)")
        cases = (
            ({"protect_access": access_ok, "db_admin": ok}, green_reload, "BG_OK", "RESTORED & RELOADED"),
            ({"protect_access": ("repaired", "DATABASE ACCESS RULE UPDATED FOR PROTECT CONSOLE 192.168.10.1"),
              "db_admin": ("repaired", cfg_lib._MSG_DB_REPAIRED)}, green_reload, "BG_OK", "RESTORED & RELOADED"),
            ({"protect_access": ("waiting", cfg_lib._MSG_HBA_WAITING), "db_admin": ("waiting", cfg_lib._MSG_DB_WAITING)},
             green_reload, "BG_OK", "RESTORED & RELOADED"),
            ({"protect_access": access_ok, "db_admin": ("deferred", cfg_lib._MSG_DB_STARTING)}, db_amber,
             "BG_WARN", "RESTORED - 1 ITEM(S) STILL PENDING, SEE REPORT"),
            ({"protect_access": ("failed", cfg_lib._MSG_HBA_BAD_CONSOLE), "db_admin": ("deferred", cfg_lib._MSG_DB_NOT_RUNNING)},
             db_amber, "BG_WARN", "RESTORED - 2 ITEM(S) STILL PENDING, SEE REPORT"),
            ({"protect_access": access_ok, "db_admin": ok}, warm_up, "BG_WARN", "RESTORED - 1 ITEM(S) STILL PENDING, SEE REPORT"),
            ({"protect_access": access_ok, "db_admin": ("failed", cfg_lib._MSG_DB_REFUSED)}, warm_up,
             "BG_WARN", "RESTORED - 2 ITEM(S) STILL PENDING, SEE REPORT"),
            ({"protect_access": access_ok, "db_admin": ok}, db_amber, "BG_WARN", "RESTORED - 1 ITEM(S) STILL PENDING, SEE REPORT"),
            ({}, green_reload, "BG_WARN", "RESTORED - 2 ITEM(S) STILL PENDING, SEE REPORT"),
            ({"protect_access": access_ok, "db_admin": ok}, ("BG_DANGER", "RELOAD ERROR: no such service: keystone"),
             "BG_DANGER", "RESTORED BUT RELOAD FAILED: no such service: keystone"),
            ({"protect_access": access_ok, "db_admin": ("deferred", cfg_lib._MSG_DB_STARTING)},
             ("BG_DANGER", "RELOAD ERROR: timed out after 240s"), "BG_DANGER", "RESTORED BUT RELOAD FAILED: timed out after 240s"),
        )
        for checks, (reload_style, reload_msg), style, text in cases:
            con = Wired(self, setup_completed=True)
            ctl = con.controller()
            if checks:
                con.reload_records(**checks)
            con.stub_restore()
            con.exec_action.result = (getattr(con.tui, reload_style), reload_msg)
            con.action(ctl, "act_usb_restore")
            con.tui.run_usb_restore(ctl, con.busy.append)
            with self.subTest(checks=checks, reload=reload_msg):
                self.assertEqual(ctl.banner, (getattr(con.tui, style), text))
                self.assertLessEqual(len(text) + 2, 80)
                self.assertEqual(strip_ansi(ctl.modal_lines[0]), text, "the report opens with the same verdict")
                self.assertEqual(strip_ansi(ctl.modal_lines[-1]), f"Reload: {reload_msg}")
                self.assertEqual(con.busy[-1], BUSY_RESTORE)

    def test_the_firewall_line_is_there_when_the_backup_brought_other_peers_or_another_lan_web_setting(self) -> None:
        # The ufw rules are made from the Protect address, the trusted peers and the LAN switch of the web interface.
        # A backup of the same console can bring the last two, and no later save runs the firewall step by itself.
        stale = "Firewall: ufw rules are still those from before the restore. [ Apply Network & Firewall Rules Now ] on tab 2 updates them."

        def other_peers(paths: Any) -> None:
            cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_CONTROLLER_TRUSTED_PEERS": "192.168.50.7"})

        def lan_web(paths: Any) -> None:
            yml = cfg_lib.YamlConfigEditor(paths.config_path, fallback_template=paths.default_config_path)
            yml.set("web", "bind_host", "0.0.0.0")
            yml.save()

        for brought, setup_completed, expected in (
            (other_peers, True, True),
            (lan_web, True, True),
            (None, True, False),
            (other_peers, False, False),  # the wizard's last step sets the rules
        ):
            with self.subTest(brought=getattr(brought, "__name__", "nothing"), setup_completed=setup_completed):
                con = Wired(self, setup_completed=setup_completed)
                con.reload_records()
                ctl = con.controller()
                con.stub_restore()
                report = con.report(controller_ip="192.168.50.1")  # the same console as before

                def applied(paths: Any, _inspected: Any, brought: Any = brought, report: Any = report) -> dict[str, Any]:
                    if brought:
                        brought(paths)  # as the restore writes what the backup holds
                    return report

                con.tui.apply_identity_restore = applied
                con.action(ctl, "act_usb_restore")
                con.tui.run_usb_restore(ctl, con.busy.append)
                lines = [strip_ansi(ln) for ln in ctl.modal_lines]
                self.assertIn("Protect console: 192.168.50.1 (unchanged)", lines)
                self.assertEqual([ln for ln in lines if ln.startswith("Firewall:")], [stale] if expected else [], lines)
                if expected:
                    self.assertTrue(ctl.modal_lines[lines.index(stale)].startswith(con.tui.YLW), "the operator's to do: amber")
                    self.assertEqual(ctl.banner, (con.tui.BG_OK, "RESTORED & RELOADED"), "and not a failed part of the restore")
        # Another console and other peers: one line, in the words for the console.
        con = Wired(self, setup_completed=True)
        con.reload_records()
        ctl = con.controller()
        con.stub_restore()
        report = con.report()

        def both(paths: Any, _inspected: Any) -> dict[str, Any]:
            other_peers(paths)
            return report

        con.tui.apply_identity_restore = both
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual([strip_ansi(ln) for ln in ctl.modal_lines if "Firewall:" in ln], [FIREWALL_LINE])

    def test_the_firewall_line_is_there_when_a_finished_unit_got_another_console(self) -> None:
        for setup_completed, changes, reread, expected in (
            (True, {}, True, True),
            (False, {}, True, False),  # the wizard's last step sets the rules
            (True, {"controller_ip": "192.168.50.1"}, True, False),  # the same console as before
            (True, {"controller_ip_before": ""}, True, True),
            (True, {}, False, False),  # the settings could not be read again: whether the unit is finished is not known
        ):
            with self.subTest(setup_completed=setup_completed, changes=changes, reread=reread):
                con = Wired(self, setup_completed=setup_completed)
                con.reload_records()
                ctl = con.controller()
                con.stub_restore(apply=con.report(**changes))
                con.action(ctl, "act_usb_restore")
                if not reread:
                    ctl.reload_from_disk = mock.Mock(side_effect=ValueError("config.yaml is not valid YAML"))
                con.tui.run_usb_restore(ctl, con.busy.append)
                lines = [strip_ansi(ln) for ln in ctl.modal_lines]
                self.assertEqual(FIREWALL_LINE in lines, expected, lines)
                if expected:
                    at = lines.index(FIREWALL_LINE)
                    self.assertTrue(lines[at - 1].startswith("Protect console: 192.168.10.1 (was "), lines[at - 1])
                    self.assertTrue(ctl.modal_lines[at].startswith(con.tui.YLW), "it is the operator's to do: amber")
                    self.assertEqual(ctl.banner, (con.tui.BG_OK, "RESTORED & RELOADED"), "and not a failed part of the restore")
        self.assertIn("[ Apply Network & Firewall Rules Now ]", [f.label for f in ctl.fields_for_tab(1)])
        self.assertEqual(con.tui.CONFIG_TABS[1][0], "network")  # "tab 2"
        # A restore that failed says nothing about the firewall: the previous identity is back, or the report says what is.
        outcome = con.tui.restore_outcome({}, "Restore failed, previous identity put back: disk full", {}, (con.tui.BG_OK, "x"), finished_unit=True)
        self.assertFalse([ln for ln in outcome[1] if "Firewall" in ln])

    def test_report_lines_for_a_new_backup(self) -> None:
        con = Wired(self, setup_completed=True)
        con.reload_records(
            protect_access=("repaired", "DATABASE ACCESS RULE UPDATED FOR PROTECT CONSOLE 192.168.10.1"),
            db_admin=("ok", cfg_lib._MSG_DB_OK),
        )
        ctl = con.controller()
        con.stub_restore(apply=con.report(files_removed=["state/aiport/device.key"]))
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(ctl.modal_title, "RESTORE REPORT")
        self.assertEqual(
            [strip_ansi(ln) for ln in ctl.modal_lines],
            [
                "RESTORED & RELOADED",
                "Backup: keystone-identity-old-unit-20261224-010203.tar.zst (format 2, from old-unit 2026-12-24T01:02:03+00:00)",
                "Restored files (3): config.yaml, state/device.crt, state/device.key",
                "Restored settings (2): KEYSTONE_CONTROLLER_IP, KEYSTONE_CONTROLLER_API_KEY",
                "Removed files (not part of the saved identity): state/aiport/device.key",
                "Protect console: 192.168.10.1 (was 192.168.50.1)",
                FIREWALL_LINE,
                KEPT,
                "Database access for the console: UPDATED",
                "Database key: OK",
                "Rollback copy: pre-restore-20261224-010203.tar.zst in /etc/keystone-appliance/identity-rollback",
                "Reload: STUB RELOAD DONE",
            ],
        )
        self.assertEqual(ctl.modal_scroll, 0, "a report is read from its first line")
        for cols, rows in SCREENS:
            drawn = con.modal_rows(ctl, cols, rows)
            self.assertNotIn("~", "".join(drawn), f"a report line is cut at {cols}x{rows}")
            self.assertEqual(drawn[0].strip(), "RESTORED & RELOADED")
            joined = " ".join(ln.strip() for ln in drawn)
            for line in ctl.modal_lines:
                self.assertIn(" ".join(strip_ansi(line).split()), joined, f"{cols}x{rows}")
            if cols == 80:
                # The rollback copy wraps between the file name and the folder, never inside the path.
                self.assertIn("     /etc/keystone-appliance/identity-rollback", drawn)

    def test_report_lines_for_an_old_backup_and_a_database_left_open(self) -> None:
        old_warning = (
            "This backup was made by older software and contains the old unit's database key. "
            "Make a new backup now and erase the old one."
        )
        self.assertEqual(cfg_lib._OLD_BACKUP_WARNING, old_warning)
        con = Wired(self, setup_completed=True)
        con.reload_records(
            protect_access=("failed", cfg_lib._MSG_HBA_UNWRITABLE),
            db_admin=("deferred", cfg_lib._MSG_DB_STARTING),
        )
        ctl = con.controller()
        report = con.report(
            archive="keystone-identity-a.tar.zst", format=1, created="", source_host="", controller_ip_before="192.168.10.1",
            ignored_keys=["COMPOSE_FILE", "KEYSTONE_DEVICE_ADVERTISE_IP", PG_KEY], warnings=[old_warning], rollback_path="",
        )
        con.stub_restore(apply=report)
        con.exec_action.result = (con.tui.BG_WARN, "RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)")
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(
            [strip_ansi(ln) for ln in ctl.modal_lines],
            [
                "RESTORED - 2 ITEM(S) STILL PENDING, SEE REPORT",
                "Backup: keystone-identity-a.tar.zst (old format)",
                "Restored files (3): config.yaml, state/device.crt, state/device.key",
                "Restored settings (2): KEYSTONE_CONTROLLER_IP, KEYSTONE_CONTROLLER_API_KEY",
                "Protect console: 192.168.10.1 (unchanged)",
                KEPT,
                f"Ignored in the old backup: COMPOSE_FILE, KEYSTONE_DEVICE_ADVERTISE_IP, {PG_KEY}",
                f"Warning: {old_warning}",
                "Database access for the console: FAILED: DATABASE ACCESS RULE COULD NOT BE WRITTEN - see journalctl -u keystone",
                "Database key: NOT CHECKED: DATABASE IS STILL STARTING - checked again automatically at the next start or reload",
                "Rollback copy: none (there was no identity before)",
                "Reload: RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)",
            ],
        )
        tui = con.tui
        colours = {strip_ansi(ln).split(":")[0]: ln[: len(ln) - len(ln.lstrip("\x1b[0123456789;m"))] for ln in ctl.modal_lines}
        self.assertEqual(colours["Warning"], tui.YLW)
        self.assertEqual(colours["Database access for the console"], tui.RED)
        self.assertEqual(colours["Database key"], tui.YLW)
        self.assertEqual(colours["Reload"], tui.YLW)
        self.assertEqual(colours["Backup"], "")
        for cols, rows in SCREENS:
            drawn = con.modal_rows(ctl, cols, rows)
            self.assertNotIn("~", "".join(drawn), f"a report line is cut at {cols}x{rows}")
            joined = " ".join(ln.strip() for ln in drawn)
            for line in ctl.modal_lines:
                self.assertIn(" ".join(strip_ansi(line).split()), joined, f"{cols}x{rows}")

    def test_a_result_recorded_before_the_restore_is_not_shown_as_its_check(self) -> None:
        con = Wired(self, setup_completed=True)
        con.all_ok()  # from the last start; the stubbed reload below records nothing, like a reconcile that did not run
        ctl = con.controller()
        con.stub_restore()
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_WARN, "RESTORED - 2 ITEM(S) STILL PENDING, SEE REPORT"))
        report = [strip_ansi(ln) for ln in ctl.modal_lines]
        not_checked = "NOT CHECKED: no result recorded - checked again automatically at the next start or reload"
        self.assertIn(f"Database access for the console: {not_checked}", report)
        self.assertIn(f"Database key: {not_checked}", report)
        self.assertNotIn("Database key: OK", report)

    def test_a_check_that_was_never_recorded_reads_as_not_checked(self) -> None:
        con = Wired(self, setup_completed=True)
        line, needs = con.tui.restore_check_line("Database key", {}, "db_admin")
        self.assertEqual(
            strip_ansi(line),
            "Database key: NOT CHECKED: no result recorded - checked again automatically at the next start or reload",
        )
        self.assertTrue(needs)
        repaired = {"checks": {"db_admin": {"state": "repaired", "message": cfg_lib._MSG_DB_REPAIRED}}}
        self.assertEqual(con.tui.restore_check_line("Database key", repaired, "db_admin"), ("Database key: RE-MATCHED TO THIS UNIT", False))
        waiting = {"checks": {"db_admin": {"state": "waiting", "message": cfg_lib._MSG_DB_WAITING}}}
        self.assertEqual(
            con.tui.restore_check_line("Database key", waiting, "db_admin"), (f"Database key: {cfg_lib._MSG_DB_WAITING}", False)
        )

    def test_a_long_report_scrolls_and_wraps_without_losing_a_line(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        keys = [f"KEYSTONE_HOST_SETTING_{idx:02d}" for idx in range(64)]
        con.stub_restore(apply=con.report(format=1, ignored_keys=keys))
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        seen = ""
        first = con.modal_rows(ctl, 80, 25)
        self.assertEqual(first[0].strip(), ctl.banner[1])
        for _ in range(12):
            seen += " ".join(ln.strip() for ln in con.modal_rows(ctl, 80, 25)) + " "
            ctl.modal_scroll += 12  # PgDn; the renderer clamps it at the end
        for key in keys:
            self.assertIn(key, seen)
        self.assertIn("Reload: STUB RELOAD DONE", seen)


class ConfirmationScreenTests(unittest.TestCase):
    WARNINGS = [
        cfg_lib._OLD_BACKUP_WARNING,
        cfg_lib._ROLLBACK_ELSEWHERE_WARNING,
        "This unit's KEYSTONE_CONTROLLER_API_KEY cannot be kept in the rollback copy. Restoring replaces it for good: note it down first.",
    ]

    def frames(self, con: Wired, ctl: Any, cols: int, rows: int) -> list[tuple[str, list[str], list[str]]]:
        out = []
        for name, render in (("config", con.tui.render_config_frame), ("wizard", con.tui.render_wizard_frame)):
            raw = render(cols, rows, ctl)
            out.append((name, raw, assert_frame(self, raw, cols, rows)))
        return out

    def test_confirmation_names_the_backup_and_what_the_restore_does(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        ctl.confirm_usb_restore = con.inspected()
        for cols, rows in (*SCREENS, *TEST_08_VIEWPORTS):
            for name, _raw, plain in self.frames(con, ctl, cols, rows):
                with self.subTest(screen=f"{cols}x{rows}", renderer=name):
                    body = [ln.strip() for ln in plain[4 : rows - 2]]
                    self.assertIn("RESTORE PROTECT IDENTITY FROM USB - NOTHING HAS BEEN CHANGED YET", plain[3])
                    self.assertEqual(body[0], "Backup file: keystone-identity-old-unit-20261224-010203.tar.zst")
                    self.assertEqual(body[1], "Made: 2026-12-24T01:02:03+00:00")
                    self.assertEqual(body[2], "Source host: old-unit")
                    self.assertEqual(body[3], "Protect console in backup: 192.168.10.1 (this unit now: 192.168.50.1)")
                    self.assertIn(TAKEOVER, " ".join(body), "the sentence is wrapped, never cut")
                    self.assertIn(KEPT, body)
                    self.assertNotIn("~", "".join(plain[3:]), "a line of the question is cut")
                    self.assertTrue(plain[-1].rstrip().endswith(PROMPT_END), plain[-1])
                    self.assertIn("RESTORE THIS BACKUP ONTO THIS UNIT?", plain[-1])
                    self.assertIn("-" * cols, plain[-2])
                    head = "FIRST-BOOT SETUP WIZARD" if name == "wizard" else "CONFIGURATION CENTER"
                    self.assertIn(head, plain[0])

    def test_an_old_backup_and_an_unset_console_are_named_as_such(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        ctl.confirm_usb_restore = con.inspected(format=1, created="", source_host="", controller_ip="", local_controller_ip="")
        plain = assert_frame(self, con.tui.render_config_frame(80, 25, ctl), 80, 25)
        body = [ln.strip() for ln in plain[4:23]]
        self.assertEqual(body[1], "Made: not recorded (backup made by older software)")
        self.assertEqual(body[2], "Source host: not recorded")
        self.assertEqual(body[3], "Protect console in backup: not set (this unit now: not set)")

    def test_warnings_on_the_confirmation_screen(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        ctl.confirm_usb_restore = con.inspected(warnings=list(self.WARNINGS))
        for cols, rows in (*SCREENS, *TEST_08_VIEWPORTS):
            for name, raw, plain in self.frames(con, ctl, cols, rows):
                with self.subTest(screen=f"{cols}x{rows}", renderer=name):
                    kept_at = next(idx for idx, ln in enumerate(plain) if ln.strip() == KEPT)
                    drawn = [(raw[idx], plain[idx]) for idx in range(kept_at + 2, rows - 2) if plain[idx].strip()]
                    for raw_line, _ in drawn:
                        self.assertTrue(raw_line.startswith(" " + con.tui.YLW), "a warning is drawn in the warning colour")
                    # Every warning is there whole, in order, from its first word to its last: what it asks the
                    # operator to do before the restore is at its end.
                    self.assertEqual(" ".join(ln.strip() for _, ln in drawn), " ".join(self.WARNINGS))
                    starts = [ln for _, ln in drawn if not ln.startswith("     ")]
                    self.assertEqual(len(starts), len(self.WARNINGS), "a wrapped warning goes on indented, so each one stands apart")
                    self.assertNotIn("~", "".join(plain[3:]), "a line of the question is cut")
                    self.assertTrue(plain[-1].rstrip().endswith(PROMPT_END))

    def test_a_warning_that_does_not_fit_whole_is_left_out_whole(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        short = [f"Short warning number {idx}." for idx in range(8)]
        # 80x25 leaves ten rows under the fixed text. Exactly full: eight short warnings and a long one in two rows.
        ctl.confirm_usb_restore = con.inspected(warnings=[*short, self.WARNINGS[0]])
        for name, _raw, plain in self.frames(con, ctl, 80, 25):
            with self.subTest(renderer=name):
                body = [ln.strip() for ln in plain[4:23] if ln.strip()]
                self.assertEqual(" ".join(body[-10:]), " ".join([*short, self.WARNINGS[0]]))
                self.assertTrue(plain[-1].rstrip().endswith(PROMPT_END))
        # One more than fits: the last row counts what is missing, and no warning is shown in part.
        ctl.confirm_usb_restore = con.inspected(warnings=[*short, *self.WARNINGS])
        for name, raw, plain in self.frames(con, ctl, 80, 25):
            with self.subTest(renderer=name, more=3):
                body = [ln.strip() for ln in plain[4:23] if ln.strip()]
                self.assertEqual(body[-9:], [*short, "... and 3 more warning(s), listed in the report after the restore"])
                self.assertTrue(raw[22].startswith(" " + con.tui.YLW) or raw[21].startswith(" " + con.tui.YLW))
                self.assertTrue(plain[-1].rstrip().endswith(PROMPT_END))
        # Room for the first long one but not for the others.
        ctl.confirm_usb_restore = con.inspected(warnings=[*short[:7], *self.WARNINGS])
        for name, _raw, plain in self.frames(con, ctl, 80, 25):
            with self.subTest(renderer=name, more=2):
                body = [ln.strip() for ln in plain[4:23] if ln.strip()]
                self.assertEqual(
                    " ".join(body[-10:]),
                    " ".join([*short[:7], self.WARNINGS[0], "... and 2 more warning(s), listed in the report after the restore"]),
                )
        # And a screen too small for any of them draws the question and does not trip.
        ctl.confirm_usb_restore = con.inspected(warnings=[*self.WARNINGS])
        for rows in range(8, 25):
            for name, _raw, plain in self.frames(con, ctl, 80, rows):
                self.assertTrue(plain[-1].rstrip().endswith(PROMPT_END), f"{name} at 80x{rows}")

    def test_unsaved_edits_are_named_before_the_restore_drops_them(self) -> None:
        line = "Unsaved edits are dropped, except appliance hostname/IP, SSH and power button."
        con = Wired(self, setup_completed=True)
        self.assertEqual(con.tui.RESTORE_DROPS_EDITS, line)
        ctl = con.controller()
        ctl.confirm_usb_restore = con.inspected(warnings=[self.WARNINGS[0]])
        for cols, rows in SCREENS:
            for name, _raw, plain in self.frames(con, ctl, cols, rows):
                self.assertNotIn(line, [ln.strip() for ln in plain], "nothing is unsaved: nothing to say")
        ctl.draft.detector_variant = "yolox_s"
        ctl.dirty = True
        for cols, rows in SCREENS:
            for name, raw, plain in self.frames(con, ctl, cols, rows):
                with self.subTest(screen=f"{cols}x{rows}", renderer=name):
                    at = [idx for idx, ln in enumerate(plain) if ln.strip() == line]
                    self.assertEqual(len(at), 1, "the line is there once and whole")
                    self.assertTrue(raw[at[0]].startswith(" " + con.tui.YLW))
                    self.assertEqual(plain[at[0] - 2].strip(), KEPT, "it is the first of the warnings")
                    self.assertTrue(plain[at[0] + 1].strip().startswith("This backup was made by older software"))
                    self.assertTrue(plain[-1].rstrip().endswith(PROMPT_END))

    def test_main_draws_the_unsaved_edits_line_in_both_modes(self) -> None:
        line = "Unsaved edits are dropped, except appliance hostname/IP, SSH and power button."
        con = Wired(self, setup_completed=True)
        con.stub_restore()
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"7", DOWN, DOWN, ENTER, lambda: seen.update(clean=con.frames[-1]), b"n",
            b"1", DOWN, DOWN, DOWN, ENTER,  # tab 1, "Virtual AI Key": an unsaved edit of a field a restore does not keep
            b"7", DOWN, DOWN, ENTER, lambda: seen.update(edited=con.frames[-1]), b"n",
            0.1,
        )
        self.assertTrue(con.ctl.dirty)
        self.assertNotIn(line, [ln.strip() for ln in seen["clean"]])
        self.assertIn(line, [ln.strip() for ln in seen["edited"]])
        self.assertTrue(seen["edited"][-1].rstrip().endswith(PROMPT_END))

        con = Wired(self, setup_completed=False)
        con.stub_restore()
        con.run_main(
            RIGHT, DOWN, DOWN, ENTER,  # step 2, "Enable Virtual AI Key": typed, and not among what a restore keeps
            DOWN, DOWN, DOWN, ENTER, lambda: seen.update(wizard=con.frames[-1]), b"n",
            0.1,
        )
        self.assertIn("FIRST-BOOT SETUP WIZARD", seen["wizard"][0])
        self.assertIn(line, [ln.strip() for ln in seen["wizard"]])

    def test_on_a_short_screen_the_first_warnings_win(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        many = [f"Warning number {idx:02d} of a backup that has a great many of them." for idx in range(40)]
        ctl.confirm_usb_restore = con.inspected(warnings=many)
        for name, _raw, plain in self.frames(con, ctl, 80, 25):
            with self.subTest(renderer=name):
                body = [ln.strip() for ln in plain[4:23]]
                shown = [ln for ln in body if ln.startswith("Warning number")]
                self.assertEqual(shown, many[: len(shown)])
                self.assertGreaterEqual(len(shown), 8)
                self.assertLess(len(shown), len(many))
                self.assertIn(f"... and {len(many) - len(shown)} more warning(s), listed in the report after the restore", body)
                self.assertIn(KEPT, body)
                self.assertTrue(plain[-1].rstrip().endswith(PROMPT_END), "the question itself is never pushed off")

    def test_text_from_the_stick_cannot_draw_on_the_terminal(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        ctl.confirm_usb_restore = con.inspected(local_controller_ip="10.0.0.1\x1b[2J\x07", warnings=["bad\x1b[31m\nline"])
        raw = "".join(con.tui.render_config_frame(100, 37, ctl))
        self.assertNotIn("\x1b[2J", raw)
        self.assertNotIn("\x07", raw)
        self.assertNotIn("\n", raw)


# ----------------------------------------------------------------------------------------------------------------------
# 2h. USB backup
# ----------------------------------------------------------------------------------------------------------------------
class BackupWarningTests(unittest.TestCase):
    DEST = Path("/dev/sdz1:/keystone-identity-unit-20261224-010203.tar.zst")
    LINES = [
        "The backup does not hold KEYSTONE_CONTROLLER_API_KEY: its value cannot be stored in a backup. Note it down separately.",
        "The backup does not hold config.yaml: it is a symbolic link or not a regular file.",
    ]

    def test_backup_without_warnings_keeps_its_banner(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        backup = _Recorder(self.DEST)
        con.tui.backup_identity_to_usb = backup
        asked = _Recorder([])
        con.tui.identity_backup_warnings = asked
        con.action(ctl, "act_usb_backup")
        self.assertEqual(backup.calls[0][0], (con.paths, USB))
        self.assertEqual(asked.calls[0][0], (con.paths,))
        self.assertEqual(ctl.banner, (con.tui.BG_OK, f"BACKUP SAVED TO USB: {self.DEST}"))
        self.assertEqual(ctl.modal_title, "")

    def test_backup_with_warnings_says_so_and_opens_the_viewer(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        con.tui.backup_identity_to_usb = _Recorder(self.DEST)
        con.tui.identity_backup_warnings = _Recorder(list(self.LINES))
        for cols, shown in (
            (175, self.LINES[0]),
            (160, self.LINES[0]),
            (128, "The backup does not hold KEYSTONE_CONTROLLER_API_KEY: its value cannot be stored in a..."),
            (100, "The backup does not hold KEYSTONE_CONTROLLER_API_KEY: its value..."),
            (80, "The backup does not hold..."),  # never half a key name
        ):
            con.tui.get_live_term_size = lambda *_a, c=cols, **_k: (c, 40)
            con.action(ctl, "act_usb_backup")
            self.assertEqual(ctl.banner, (con.tui.BG_WARN, f"BACKUP SAVED WITH 2 WARNING(S): {shown}"))
            self.assertLessEqual(len(ctl.banner[1]) + 2, cols)
        self.assertEqual(ctl.modal_title, "USB BACKUP SAVED WITH WARNINGS")
        self.assertEqual(ctl.modal_lines, [f"Saved to: {self.DEST}", *self.LINES])
        for cols, rows in SCREENS:
            drawn = con.modal_rows(ctl, cols, rows)
            self.assertEqual(drawn[0].strip(), f"Saved to: {self.DEST}")
            self.assertNotIn("~", "".join(drawn))
            joined = " ".join(ln.strip() for ln in drawn)
            for line in self.LINES:
                self.assertIn(line, joined, f"{cols}x{rows}")
        ctl.modal_title = ""
        for cols, rows in SCREENS:
            footer = assert_frame(self, con.tui.render_config_frame(cols, rows, ctl), cols, rows)[-1]
            self.assertEqual(footer.strip(), "BACKUP SAVED WITH 2 WARNING(S): The backup does not hold...")

    def test_failed_backup_asks_for_no_warnings(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()

        def fail(*_args: Any) -> None:
            raise OSError("Could not mount /dev/sdz1 (mount exit code 32)")

        con.tui.backup_identity_to_usb = _Recorder(fail)
        asked = _Recorder(list(self.LINES))
        con.tui.identity_backup_warnings = asked
        con.action(ctl, "act_usb_backup")
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "USB BACKUP FAILED: Could not mount /dev/sdz1 (mount exit code 32)"))
        self.assertEqual(ctl.modal_title, "")
        self.assertEqual(asked.calls, [], "nothing was saved, so there is nothing to warn about")

    def test_a_failing_look_at_what_was_left_out_is_not_a_failed_backup(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        con.tui.backup_identity_to_usb = _Recorder(self.DEST)

        def fail(*_args: Any) -> None:
            raise OSError("[Errno 5] Input/output error")

        con.tui.identity_backup_warnings = _Recorder(fail)
        con.action(ctl, "act_usb_backup")
        self.assertEqual(ctl.banner, (con.tui.BG_OK, f"BACKUP SAVED TO USB: {self.DEST}"))


# ----------------------------------------------------------------------------------------------------------------------
# 2g / signals
# ----------------------------------------------------------------------------------------------------------------------
class KeyAndSignalTests(unittest.TestCase):
    def test_backspace_on_an_action_row_does_nothing(self) -> None:
        con = Wired(self, setup_completed=True)  # every action of tab 7 is a stub that raises when reached
        frames = con.run_main(
            b"4", b"7",
            BACKSPACE, b"\x08",  # Rescan
            DOWN, BACKSPACE, b"\x08",  # Backup
            DOWN, BACKSPACE, b"\x08",  # Restore
            DOWN, BACKSPACE, b"\x08",  # Factory reset
            0.1,
        )
        self.assertEqual(con.termios.flushes, [con.termios.flushes[0]], "only Configure itself ran something")
        self.assertFalse(con.ctl.confirm_reset_adoption)
        self.assertIsNone(con.ctl.confirm_usb_restore)
        self.assertIsNone(con.ctl.banner)
        self.assertEqual(con.run_priv.calls, [])
        self.assertIn("Left/Right", frames[-1][-1])

    def test_backspace_does_not_finish_the_wizard_and_still_steps_a_choice_back(self) -> None:
        con = Wired(self, setup_completed=False)
        con.run_main(
            RIGHT, RIGHT, RIGHT, DOWN, DOWN,  # step 4, "SAVE, APPLY FIREWALL & START", with a draft a finish would accept
            BACKSPACE, b"\x08",
            0.1,
        )
        self.assertEqual(con.ctl.wizard_step, 3)
        self.assertEqual(con.ctl.fields_for_wizard(3)[con.ctl.row_idx].key, "act_finish_wizard")
        self.assertIsNone(con.ctl.banner, "the finish row was not run, not even as far as its validation")
        self.assertEqual(con.actions_run(), [])
        self.assertEqual(con.apply_net.calls, [])
        self.assertFalse(cfg_lib.load_appliance_meta(con.paths).setup_completed)
        # The same keys with Enter do finish: the draft above was one a finish accepts.
        con = Wired(self, setup_completed=False)
        con.run_main(RIGHT, RIGHT, RIGHT, DOWN, DOWN, ENTER, 0.1)
        self.assertTrue(cfg_lib.load_appliance_meta(con.paths).setup_completed)

        con = Wired(self, setup_completed=False)
        con.run_main(DOWN, DOWN, BACKSPACE, 0.1)  # step 1, "IPv4 Mode": dhcp -> static, backwards through its two choices
        self.assertEqual(con.ctl.draft.network_mode, "static")

    def test_backspace_on_the_wizards_restore_row_checks_no_backup(self) -> None:
        con = Wired(self, setup_completed=False)  # inspect_latest_identity_on_usb is a stub that raises when reached
        con.run_main(RIGHT, DOWN, DOWN, DOWN, DOWN, DOWN, BACKSPACE, b"\x08", 0.1)
        self.assertEqual(con.ctl.fields_for_wizard(1)[con.ctl.row_idx].key, "act_usb_restore")
        self.assertIsNone(con.ctl.confirm_usb_restore)
        self.assertIsNone(con.ctl.banner)

    def test_enter_still_runs_an_action_row(self) -> None:
        con = Wired(self, setup_completed=True)
        tui = con.tui
        row = tui.MenuField("act_scan_usb", "[ Rescan ]", "action")
        ctl = con.controller()
        self.assertTrue(tui.toggle_or_begin_edit(ctl, row))
        self.assertFalse(tui.toggle_or_begin_edit(ctl, row, reverse=True))

    def test_sighup_sets_the_stop_flag(self) -> None:
        con = Wired(self, setup_completed=True)
        fired: list[str] = []

        def hang_up() -> None:
            # From here on the harness's own way of ending the script does nothing: only SIGHUP can stop main().
            hup = con.signals.handlers[signal.SIGHUP]
            con.signals.handlers[signal.SIGTERM] = lambda *_a: fired.append("harness stop ignored")
            hup(signal.SIGHUP, None)

        con.run_main(1.0, hang_up)  # returns only because the loop saw the flag; otherwise the harness raises
        self.assertEqual(fired, ["harness stop ignored"])

    def test_sighup_and_sigterm_share_one_handler(self) -> None:
        con = Wired(self, setup_completed=True)
        con.run_main(0.1)
        self.assertIs(con.signals.handlers[signal.SIGHUP], con.signals.handlers[signal.SIGTERM])
        self.assertIs(con.signals.handlers[signal.SIGINT], signal.SIG_IGN, "the kiosk still ignores Ctrl+C")

    def test_sighup_is_handled_without_the_kiosk_switch_too(self) -> None:
        con = Wired(self, setup_completed=True)
        con.run_main(0.1, kiosk=False)
        handler = con.signals.handlers[signal.SIGTERM]
        self.assertIs(con.signals.handlers[signal.SIGHUP], handler)
        self.assertIs(con.signals.handlers[signal.SIGINT], handler, "outside the kiosk Ctrl+C ends it cleanly")


# ----------------------------------------------------------------------------------------------------------------------
# 3. Factory reset
# ----------------------------------------------------------------------------------------------------------------------
class FactoryResetTests(unittest.TestCase):
    TO_RESET = (b"4", b"7", DOWN, DOWN, DOWN, ENTER)
    BACKUP = Path("/etc/keystone-appliance/identity-rollback/pre-reset-identity-20261224-010203.tar.zst")

    def test_reset_stops_keystone_first_then_resets_then_reloads(self) -> None:
        con = Wired(self, setup_completed=True)
        order: list[str] = []
        con.run_priv.side_effect = lambda argv, timeout=180: order.append(f"stop:{timeout}" if argv[-2:] == ["stop", "keystone"] else "?")
        reset = _Recorder(self.BACKUP)
        reset.side_effect = lambda *_a: order.append("reset")
        con.tui.factory_reset_adoption_identity = reset
        con.exec_action.side_effect = lambda *_a: order.append("reload")
        seen: dict[str, Any] = {}
        frames = con.run_main(*self.TO_RESET, lambda: seen.update(asked=con.frames[-1][-1]), b"y", 0.1)
        self.assertIn("FACTORY-RESET PROTECT ADOPTION CERTS?", seen["asked"], "the reset keeps its confirmation")
        self.assertEqual(order, ["stop:60", "reset", "reload"])
        self.assertEqual(con.privileged(), [(compose(str(con.paths.keystone_dir), "stop", "keystone"), 60)])
        self.assertEqual(reset.calls[0][0], (con.paths,))
        self.assertTrue(any("RESETTING PROTECT ADOPTION - CAMERA DETECTION PAUSES" in fr[-1] for fr in frames))
        self.assertIn("Protect adoption reset & reloaded (backup saved in identity-rollback)", frames[-1][-1])
        self.assertEqual(con.ctl.banner[0], con.tui.BG_OK)

    def test_enter_does_not_confirm_the_reset(self) -> None:
        con = Wired(self, setup_completed=True)  # factory_reset_adoption_identity is a stub that raises
        con.run_main(*self.TO_RESET, ENTER, b" ", 0.1)
        self.assertTrue(con.ctl.confirm_reset_adoption)
        self.assertEqual(con.run_priv.calls, [])
        self.assertEqual(con.actions_run(), [])

    def test_aborted_stop_changes_nothing(self) -> None:
        for rc in (1, 124, 127):
            con = Wired(self, setup_completed=True)  # factory_reset_adoption_identity is a stub that raises
            (con.paths.state_dir / "device.key").write_text("KEY", encoding="utf-8")
            con.run_priv.result = lambda argv, timeout=180, rc=rc: subprocess.CompletedProcess(argv, rc, "", "cannot stop")
            before = snapshot(con.root)
            frames = con.run_main(*self.TO_RESET, b"y", 0.1)
            with self.subTest(rc=rc):
                self.assertEqual(len(con.run_priv.calls), 1)
                self.assertEqual(con.actions_run(), [], "nothing was stopped, so nothing is reloaded")
                self.assertEqual(snapshot(con.root), before)
                self.assertEqual(con.ctl.banner, (con.tui.BG_DANGER, "RESET ABORTED: could not stop Keystone"))
                self.assertIn("RESET ABORTED: could not stop Keystone", frames[-1][-1])
                self.assertFalse(con.ctl.confirm_reset_adoption)

    def test_failed_reset_still_reloads(self) -> None:
        cases = (
            (OSError("[Errno 28] No space left on device"), "RESET FAILED: [Errno 28] No space left on device"),
            (subprocess.CalledProcessError(2, ["tar"]), "RESET FAILED: Command '['tar']' returned non-zero exit status 2."),
            (ValueError("A restore is running on this unit. Nothing was changed."),
             "RESET REFUSED: A restore is running on this unit. Nothing was changed."),
        )
        for error, banner in cases:
            con = Wired(self, setup_completed=True)
            ctl = con.controller()

            def fail(*_args: Any, exc: BaseException = error) -> None:
                raise exc

            con.tui.factory_reset_adoption_identity = _Recorder(fail)
            con.tui.run_adoption_reset(ctl, con.busy.append)
            with self.subTest(error=str(error)):
                self.assertEqual(con.actions_run(), ["reload"], "Keystone was stopped: it has to come back")
                self.assertEqual(ctl.banner, (con.tui.BG_DANGER, banner))
                self.assertLessEqual(len(banner) + 2, 80)

    def test_banner_shows_the_real_reload_result(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        con.tui.factory_reset_adoption_identity = _Recorder(self.BACKUP)
        for reload_result, style, text in (
            (("BG_DANGER", "RELOAD ERROR: no such service: keystone"), "BG_DANGER", "RESET DONE - RELOAD ERROR: no such service: keystone"),
            (("BG_WARN", "RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)"), "BG_WARN",
             "RESET DONE - RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)"),
            (("BG_WARN", "AI MODELS & CONTAINERS RELOADED — VRAM PRE-WARM DID NOT FINISH"), "BG_WARN",
             "RESET DONE - AI MODELS & CONTAINERS RELOADED — VRAM PRE-WARM DID NOT FINISH"),
        ):
            con.exec_action.result = (getattr(con.tui, reload_result[0]), reload_result[1])
            con.tui.run_adoption_reset(ctl, con.busy.append)
            self.assertEqual(ctl.banner, (getattr(con.tui, style), text))
            self.assertLessEqual(len(text) + 2, 80)
        # Nothing to back up (a unit that was never adopted) is said, not shown as "backup: None".
        con.exec_action.result = (con.tui.BG_OK, "STUB RELOAD DONE")
        con.tui.factory_reset_adoption_identity = _Recorder(None)
        con.tui.run_adoption_reset(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_OK, "Protect adoption reset & reloaded (there was no identity to back up)"))

    def test_failed_reset_with_a_failed_reload_names_both_on_every_screen(self) -> None:
        # A docker error as the reload hands it on: its last line, up to 64 characters.
        docker_error = "Error response from daemon: driver failed programming external connectivity"[:64]
        refused = "RESET REFUSED: A restore is running on this unit. Nothing was changed."
        no_space = "RESET FAILED: [Errno 28] No space left on device"
        cases = (
            (ValueError("A restore is running on this unit. Nothing was changed."), docker_error, 80,
             "RESET REFUSED: A restore is running on this unit... - RELOAD FAILED TOO"),
            (OSError("[Errno 28] No space left on device"), docker_error, 80, f"{no_space} - RELOAD FAILED TOO"),
            (OSError("[Errno 28] No space left on device"), docker_error, 128, f"{no_space} - RELOAD FAILED TOO"),
            (OSError("[Errno 28] No space left on device"), "no such service", 80, f"{no_space} - RELOAD FAILED TOO"),
            # Where both fit they are shown whole.
            (OSError("[Errno 28] No space left on device"), docker_error, 160, f"{no_space} - RELOAD ERROR: {docker_error}"),
            (ValueError("A restore is running on this unit. Nothing was changed."), docker_error, 160,
             f"{refused} - RELOAD ERROR: {docker_error}"),
            (OSError("[Errno 28] No space left on device"), "no such service", 100, f"{no_space} - RELOAD ERROR: no such service"),
        )
        for error, reload_error, cols, banner in cases:
            con = Wired(self, setup_completed=True)
            con.tui.get_live_term_size = lambda *_a, c=cols, **_k: (c, 40)
            ctl = con.controller()

            def fail(*_args: Any, exc: BaseException = error) -> None:
                raise exc

            con.tui.factory_reset_adoption_identity = _Recorder(fail)
            con.exec_action.result = (con.tui.BG_DANGER, f"RELOAD ERROR: {reload_error}")
            con.tui.run_adoption_reset(ctl, con.busy.append)
            with self.subTest(error=str(error), cols=cols):
                self.assertEqual(ctl.banner, (con.tui.BG_DANGER, banner))
                self.assertLessEqual(len(banner) + 2, cols)
                footer = assert_frame(self, con.tui.render_config_frame(cols, 40, ctl), cols, 40)[-1]
                self.assertEqual(footer.strip(), banner, "the reset's own failure is on screen, uncut")

    def test_a_failed_reset_with_a_reload_that_only_warns_shows_the_failure_alone(self) -> None:
        con = Wired(self, setup_completed=True)
        con.tui.get_live_term_size = lambda *_a, **_k: (80, 25)
        ctl = con.controller()

        def fail(*_args: Any) -> None:
            raise OSError("[Errno 28] No space left on device: '/etc/keystone-appliance/identity-rollback/pre-reset-identity-x.tar.zst'")

        con.tui.factory_reset_adoption_identity = _Recorder(fail)
        con.exec_action.result = (con.tui.BG_WARN, "RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)")
        con.tui.run_adoption_reset(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESET FAILED: [Errno 28] No space left on device:..."))

    def test_keys_typed_during_the_reset_do_not_leave_configure(self) -> None:
        con = Wired(self, setup_completed=True)
        con.tui.factory_reset_adoption_identity = _Recorder(self.BACKUP)
        con.type_during_actions(ESC + ENTER + b"y")
        frames = con.run_main(*self.TO_RESET, b"y", 0.1)
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertIn("CONFIGURATION CENTER", frames[-1][0])
        self.assertIn("Protect adoption reset & reloaded", frames[-1][-1])
        self.assertFalse(con.ctl.confirm_reset_adoption)

    def test_reset_failure_text_cannot_draw_on_the_terminal(self) -> None:
        for error in (OSError("disk\x1b[2J\x07\nfull"), ValueError("busy\x1b[2J\x07\nnow")):
            con = Wired(self, setup_completed=True)
            ctl = con.controller()

            def fail(*_args: Any, exc: BaseException = error) -> None:
                raise exc

            con.tui.factory_reset_adoption_identity = _Recorder(fail)
            con.tui.run_adoption_reset(ctl, con.busy.append)
            with self.subTest(error=type(error).__name__):
                self.assertTrue(ctl.banner[1].isprintable(), repr(ctl.banner[1]))
                self.assertIn("?[2J??", ctl.banner[1])


# ----------------------------------------------------------------------------------------------------------------------
# 4. The attention line of the monitor
# ----------------------------------------------------------------------------------------------------------------------
class AttentionLineTests(unittest.TestCase):
    def status(self, con: Wired, age: float = 0.0, **checks: tuple[str, str]) -> dict[str, Any]:
        con.write_status(age=age, **checks)
        return cfg_lib.load_reconcile_status(con.paths)

    def test_first_match_wins_failed_then_deferred_then_repaired(self) -> None:
        con = Wired(self, setup_completed=True)
        tui, now = con.tui, con.clock.time()
        failed = ("failed", cfg_lib._MSG_HBA_BAD_CONSOLE)
        deferred = ("deferred", cfg_lib._MSG_DB_NOT_RUNNING)
        repaired = ("repaired", cfg_lib._MSG_DB_REPAIRED)
        ok = ("ok", cfg_lib._MSG_DB_OK)
        waiting = ("waiting", cfg_lib._MSG_DB_WAITING)
        attention = lambda age=0.0, **checks: tui.monitor_attention(self.status(con, age, **checks), now)  # noqa: E731
        self.assertEqual(attention(db_admin=deferred, protect_access=failed), (tui.BG_DANGER, failed[1]))
        self.assertEqual(attention(db_admin=("failed", cfg_lib._MSG_DB_REFUSED), protect_access=repaired),
                         (tui.BG_DANGER, cfg_lib._MSG_DB_REFUSED))
        self.assertEqual(attention(db_admin=deferred, protect_access=repaired), (tui.BG_WARN, deferred[1]))
        self.assertEqual(attention(db_admin=repaired, protect_access=ok), (tui.BG_OK, repaired[1]))
        self.assertEqual(attention(age=599, db_admin=repaired, protect_access=ok), (tui.BG_OK, repaired[1]))
        self.assertIsNone(attention(age=601, db_admin=repaired, protect_access=ok), "a repair is news for ten minutes")
        self.assertEqual(attention(age=86400, db_admin=deferred, protect_access=ok), (tui.BG_WARN, deferred[1]))
        self.assertEqual(attention(age=86400, db_admin=ok, protect_access=failed), (tui.BG_DANGER, failed[1]))
        self.assertIsNone(attention(db_admin=ok, protect_access=ok))
        self.assertIsNone(attention(db_admin=waiting, protect_access=("waiting", cfg_lib._MSG_HBA_WAITING)))

    def test_missing_or_damaged_status_shows_nothing_and_never_raises(self) -> None:
        con = Wired(self, setup_completed=True)
        tui, now = con.tui, con.clock.time()
        self.assertIsNone(tui.monitor_attention({}, now))
        repaired = {"state": "repaired", "message": cfg_lib._MSG_DB_REPAIRED}
        for updated in ("", "yesterday", None, 17, "9999-99-99T00:00:00", "0001-01-01T00:00:00+00:00"):
            self.assertIsNone(tui.monitor_attention({"updated": updated, "checks": {"db_admin": repaired}}, now), updated)
        naive = dt.datetime.fromtimestamp(now, dt.timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        self.assertEqual(tui.monitor_attention({"updated": naive, "checks": {"db_admin": repaired}}, now)[0], tui.BG_OK)
        odd = {"checks": {
            "a": "failed", "b": None, "c": {"state": 7}, "d": {"state": "failed"},
            "e": {"state": "deferred", "message": "x\x1b[2Jy\n"},
        }}
        self.assertEqual(tui.monitor_attention(odd, now), (tui.BG_DANGER, "DATABASE CHECK FAILED - see journalctl -u keystone"))
        del odd["checks"]["d"]
        self.assertEqual(tui.monitor_attention(odd, now), (tui.BG_WARN, "x?[2Jy?"))
        self.assertIsNone(tui.monitor_attention({"checks": ["failed"]}, now))

    def test_attention_line_keeps_exact_row_counts(self) -> None:
        con = Wired(self, setup_completed=True)
        tui, snap = con.tui, con.gather.result
        lines = (
            (tui.BG_DANGER, cfg_lib._MSG_DB_REFUSED),
            (tui.BG_WARN, cfg_lib._MSG_DB_NOT_RUNNING),
            (tui.BG_OK, "DATABASE ACCESS RULE UPDATED FOR PROTECT CONSOLE 192.168.10.1"),
        )
        for cols, rows in (*TEST_08_VIEWPORTS, *SCREENS):
            plain_frame = tui.render_monitor_frame(cols, rows, "stub-cpu", 8, snap, 0, 3, None, None, None, "", True)
            base = no_clock(assert_frame(self, plain_frame, cols, rows))
            for style, text in lines:
                for setup_pending in (False, True):
                    raw = tui.render_monitor_frame(
                        cols, rows, "stub-cpu", 8, snap, 0, 3, None, None, None, "", True,
                        setup_pending=setup_pending, attention=(style, text),
                    )
                    with self.subTest(screen=f"{cols}x{rows}", text=text, setup_pending=setup_pending):
                        plain = no_clock(assert_frame(self, raw, cols, rows))
                        self.assertEqual(plain[2].strip(), text)
                        self.assertTrue(raw[2].startswith(style), "the line is drawn full width in its colour")
                        self.assertEqual(plain[:2], base[:2])
                        self.assertEqual(plain[-2:], base[-2:], "the footer stays where it is")
                        if setup_pending:
                            self.assertIn("SETUP NOT FINISHED", plain[3])
                        else:
                            self.assertEqual(plain[3], base[2], "the rule moves down one row")
            without = tui.render_monitor_frame(cols, rows, "stub-cpu", 8, snap, 0, 3, None, None, None, "", True, attention=None)
            self.assertEqual(no_clock(assert_frame(self, without, cols, rows)), base, "no line, no change")

    def test_attention_line_takes_its_row_from_the_body(self) -> None:
        # A unit with more cameras than fit: the camera table fills the body down to the footer and pages.
        con = Wired(self, setup_completed=True)
        tui = con.tui
        cams = [
            {"name": f"Camera {idx + 1}", "width": 1920, "height": 1080, "fps": 15, "framesAnalyzed": 1000 + idx}
            for idx in range(5000)
        ]
        snap = con.gather.result
        snap.ks = {"aiport": {"pairedCameras": cams, "connected": True}, "cameras": {}}

        def frame(cols: int, rows: int, attention: Any = None) -> list[str]:
            raw = tui.render_monitor_frame(cols, rows, "stub-cpu", 8, snap, 0, 3, None, None, None, "", True, attention=attention)
            return assert_frame(self, raw, cols, rows)

        for cols, rows in (*TEST_08_VIEWPORTS, *SCREENS):
            with self.subTest(screen=f"{cols}x{rows}"):
                with_line = frame(cols, rows, (tui.BG_WARN, cfg_lib._MSG_DB_NOT_RUNNING))
                shorter = frame(cols, rows - 1)  # the same screen, one row shorter and without the line
                self.assertIn("Camera", with_line[-3], "the camera table reaches the footer")
                self.assertRegex(" ".join(with_line), r"\[Page 1/\d+\]")
                self.assertEqual(with_line[1], shorter[1])
                self.assertEqual(with_line[2].strip(), cfg_lib._MSG_DB_NOT_RUNNING)
                self.assertEqual(with_line[3:], shorter[2:], "the body is laid out for one row less, not cut off at the footer")

    def test_every_library_message_reads_whole_or_as_its_headline(self) -> None:
        con = Wired(self, setup_completed=True)
        tui, snap = con.tui, con.gather.result
        # A check that is ok or waiting is never drawn; every other message the library can record is tried here.
        never_drawn = ("_MSG_DB_OK", "_MSG_DB_WAITING", "_MSG_HBA_WAITING", "_MSG_HBA_NOT_RENDERED")
        messages = [value for name, value in vars(cfg_lib).items() if name.startswith("_MSG_") and name not in never_drawn]
        messages += ["DATABASE CHECK STOPPED (Permission denied) - see journalctl -u keystone",
                     "DATABASE ACCESS RULE UPDATED FOR PROTECT CONSOLE 192.168.214.101, 192.168.214.102"]
        self.assertGreater(len(messages), 14)
        for cols, rows in (*TEST_08_VIEWPORTS, *SCREENS):
            for message in messages:
                raw = tui.render_monitor_frame(
                    cols, rows, "stub-cpu", 8, snap, 0, 3, None, None, None, "", True, attention=(tui.BG_WARN, message)
                )
                shown = assert_frame(self, raw, cols, rows)[2].strip()
                with self.subTest(screen=f"{cols}x{rows}", message=message):
                    self.assertNotIn("~", shown, "the line is cut mid-word")
                    if len(message) + 2 <= cols:
                        self.assertEqual(shown, message)
                    elif shown.endswith("..."):
                        # Neither a hint nor a detail to drop: it stops after a whole word and says that there is more.
                        self.assertTrue(message.startswith(shown[:-3] + " "), shown)
                        self.assertEqual(shown, "DATABASE ACCESS RULE UPDATED FOR PROTECT CONSOLE 192.168.214.101,...")
                    else:
                        self.assertTrue(message.startswith(shown), shown)
                        self.assertIn(message[len(shown):][:2], (" -", " ("), "it ends where a hint or a detail begins")
                        self.assertGreaterEqual(len(shown), 20)

    def test_monitor_shows_the_line_and_reads_the_status_once_per_sample(self) -> None:
        con = Wired(self, setup_completed=True)
        con.write_status(db_admin=("failed", cfg_lib._MSG_DB_REFUSED), protect_access=("ok", "fine"))
        loads = _Recorder(cfg_lib.load_reconcile_status)
        con.tui.load_reconcile_status = loads
        frames = con.run_main(2.0, b"x", b"x", b"x", 2.0, 0.1, 2.0, cols=100, rows=37)
        self.assertEqual(len(loads.calls), len(con.gather.calls) - 1, "one read of the status for each telemetry sample")
        self.assertLess(len(loads.calls), len(frames))
        for frame in frames:
            self.assertEqual([len(ln) for ln in frame], [100] * 37)
            self.assertEqual(frame[2].strip(), cfg_lib._MSG_DB_REFUSED)

    def test_line_follows_the_status_and_disappears_when_all_is_well(self) -> None:
        con = Wired(self, setup_completed=True)
        con.write_status(db_admin=("deferred", cfg_lib._MSG_DB_NOT_RUNNING), protect_access=("ok", "fine"))
        seen: dict[str, Any] = {}
        frames = con.run_main(
            2.0,
            lambda: seen.update(deferred=con.frames[-1][2]),
            lambda: con.write_status(db_admin=("repaired", cfg_lib._MSG_DB_REPAIRED), protect_access=("ok", "fine")),
            2.0, 2.0,
            lambda: seen.update(repaired=con.frames[-1][2]),
            700.0, 2.0,  # ten minutes later the repair is no longer news
            lambda: seen.update(later=con.frames[-1][2]),
            con.all_ok,
            2.0, 2.0,
        )
        self.assertEqual(seen["deferred"].strip(), cfg_lib._MSG_DB_NOT_RUNNING)
        self.assertEqual(seen["repaired"].strip(), cfg_lib._MSG_DB_REPAIRED)
        self.assertEqual(set(seen["later"].strip()), {"-"}, "the rule is back under the header")
        self.assertEqual(set(frames[-1][2].strip()), {"-"})

    def test_once_frame_shows_the_line(self) -> None:
        con = Wired(self, setup_completed=True)
        con.write_status(db_admin=("failed", cfg_lib._MSG_DB_DUPLICATE), protect_access=("ok", "fine"))
        frame = con.run_once(100, 30)
        self.assertEqual([len(ln) for ln in frame], [100] * 30)
        self.assertEqual(frame[2].strip(), cfg_lib._MSG_DB_DUPLICATE)

    def test_line_stays_while_an_action_runs_and_the_reload_result_points_at_it(self) -> None:
        con = Wired(self, setup_completed=True)
        con.write_status(db_admin=("deferred", cfg_lib._MSG_DB_NOT_RUNNING), protect_access=("ok", "fine"))
        con.exec_action.result = (con.tui.BG_WARN, "RELOADED - DATABASE CHECK NEEDS ATTENTION (MONITOR TOP LINE)")
        frames = con.run_main(2.0, b"1", b"y", 0.1)
        executing = [fr for fr in frames if "EXECUTING" in fr[-1]]
        self.assertEqual(len(executing), 1)
        self.assertEqual(executing[0][2].strip(), cfg_lib._MSG_DB_NOT_RUNNING)
        self.assertIn("MONITOR TOP LINE", frames[-1][-1])
        self.assertEqual(frames[-1][2].strip(), cfg_lib._MSG_DB_NOT_RUNNING)


# ----------------------------------------------------------------------------------------------------------------------
# 2. USB restore and factory reset against the real library (tar and zstd run, docker is a fake runner)
# ----------------------------------------------------------------------------------------------------------------------
@unittest.skipUnless(HAVE_ARCHIVE_TOOLS, "building an identity archive needs tar and zstd")
class RealLibraryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.con = Wired(self, setup_completed=True)
        self.con.allow_archive_tools()
        self.runner = self.con.paths.runner
        self.stick = self.con.root / "stick"
        self.stick.mkdir()
        self.usb = {"path": "/dev/sdz1", "mountpoint": str(self.stick), "fstype": "vfat", "label": "BACKUP", "size": "58G"}
        self.con.tui.list_removable_usb_partitions = lambda: [dict(self.usb)]
        self.unit_a = make_unit(self.con.root, "unit-a")
        self.unit_a.runner = RefusingRunner()
        write_identity(self.unit_a, "A")
        cfg_lib.update_env_file(self.unit_a.env_path, {**host_values("A"), **A_PORTABLE})
        for rel in ("state/device.crt", "state/device.key", "state/device-state.json"):
            (self.con.paths.keystone_dir / rel).write_text(f"B:{rel}\n", encoding="utf-8")
        self.own_key = cfg_lib.read_env_map(self.con.paths.env_path)[PG_KEY]

    def identity(self) -> dict[str, str]:
        state = self.con.paths.state_dir
        return {str(p.relative_to(state)): p.read_text(encoding="utf-8") for p in sorted(state.rglob("*")) if p.is_file()}

    def test_new_backup_is_checked_confirmed_restored_and_reported(self) -> None:
        con, tui = self.con, self.con.tui
        archive = self.stick / "keystone-identity-unit-a-20261224-010203.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a, archive)
        con.reload_records()
        ctl = con.controller()
        before = self.identity()
        own_env = cfg_lib.read_env_map(con.paths.env_path)
        host_before = {key: own_env.get(key) for key in cfg_lib.HOST_ENV_KEYS}
        self.assertIn("KEYSTONE_DEVICE_ADVERTISE_IP", host_before)
        con.action(ctl, "act_usb_restore")
        self.assertIsNotNone(ctl.confirm_usb_restore, ctl.banner)
        self.assertEqual(self.identity(), before, "checking the backup changes nothing")
        self.assertEqual(self.runner.calls, [], "Keystone keeps running until the operator says Y")
        self.assertEqual(con.actions_run(), [])
        for cols, rows in SCREENS:
            body = [ln.strip() for ln in assert_frame(self, tui.render_config_frame(cols, rows, ctl), cols, rows)[4 : rows - 2]]
            self.assertEqual(body[0], f"Backup file: {archive.name}")
            self.assertEqual(body[3], "Protect console in backup: 192.168.10.1 (this unit now: 192.168.50.1)")

        tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(con.busy[-1], BUSY_RESTORE)
        self.assertEqual(self.runner.verbs(), ["docker stop"])
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertEqual((con.paths.state_dir / "device.key").read_text(encoding="utf-8"), "A:state/device.key\n")
        env = cfg_lib.read_env_map(con.paths.env_path)
        self.assertEqual(env["KEYSTONE_CONTROLLER_IP"], "192.168.10.1")
        self.assertEqual(env[PG_KEY], self.own_key, "this unit keeps its own database key")
        self.assertEqual({key: env.get(key) for key in cfg_lib.HOST_ENV_KEYS}, host_before, "nothing of the unit itself changes")
        self.assertEqual(ctl.draft.controller_ip, "192.168.10.1")
        self.assertFalse(ctl.dirty)
        self.assertEqual(ctl.banner, (tui.BG_OK, "RESTORED & RELOADED"))
        report = [strip_ansi(ln) for ln in ctl.modal_lines]
        self.assertEqual(report[0], "RESTORED & RELOADED")
        self.assertRegex(report[1], rf"^Backup: {re.escape(archive.name)} \(format 2, from \S+ 20\d\d-\S+\)$")
        self.assertTrue(report[2].startswith("Restored files (13): config.yaml, state/device.crt, state/device.key, "), report[2])
        self.assertIn("state/controller-api.pem, state/controller-api.sha256", report[2])
        carried = [key for key in cfg_lib.PORTABLE_ENV_KEYS if A_PORTABLE.get(key)]
        self.assertEqual(report[3], f"Restored settings ({len(carried)}): {', '.join(carried)}")
        self.assertEqual(report[4], "Protect console: 192.168.10.1 (was 192.168.50.1)")
        self.assertEqual(report.pop(5), FIREWALL_LINE)  # a finished unit: nothing but the operator runs the firewall step
        self.assertEqual(report[5], KEPT)
        self.assertEqual(report[6:8], ["Database access for the console: OK", "Database key: OK"])
        rollback_dir = cfg_lib.reconcile_status_path(con.paths).parent / "identity-rollback"
        copies = list(rollback_dir.glob("pre-restore-*.tar.zst"))
        self.assertEqual(len(copies), 1)
        self.assertEqual(report[8], f"Rollback copy: {copies[0].name} in {rollback_dir}")
        self.assertEqual(report[9], "Reload: STUB RELOAD DONE")
        self.assertEqual(len(report), 10)
        self.assertEqual(list(con.paths.keystone_dir.glob(".identity-inspect-*")), [], "no private copy is left behind")

    def test_old_backup_names_the_ignored_keys_and_asks_for_a_new_backup(self) -> None:
        con, tui = self.con, self.con.tui
        old_style_archive(self.unit_a, self.stick / "keystone-identity-a.tar.zst")
        con.reload_records()
        ctl = con.controller()
        con.action(ctl, "act_usb_restore")
        self.assertIsNotNone(ctl.confirm_usb_restore, ctl.banner)
        asked = [ln.strip() for ln in assert_frame(self, tui.render_config_frame(160, 45, ctl), 160, 45)]
        self.assertIn("Made: not recorded (backup made by older software)", asked)
        self.assertIn(cfg_lib._OLD_BACKUP_WARNING, asked)
        tui.run_usb_restore(ctl, con.busy.append)
        report = [strip_ansi(ln) for ln in ctl.modal_lines]
        self.assertEqual(report[1], "Backup: keystone-identity-a.tar.zst (old format)")
        ignored = next(ln for ln in report if ln.startswith("Ignored in the old backup: "))
        for key in (PG_KEY, "COMPOSE_FILE", "KEYSTONE_DEVICE_ADVERTISE_IP"):
            self.assertIn(key, ignored)
        self.assertIn(f"Warning: {cfg_lib._OLD_BACKUP_WARNING}", report)
        self.assertEqual(cfg_lib.read_env_map(con.paths.env_path)[PG_KEY], self.own_key)
        self.assertNotIn(host_values("A")[PG_KEY], "\n".join(report), "a key name is shown, never a value")
        self.assertEqual(ctl.banner, (tui.BG_OK, "RESTORED & RELOADED"))

    def test_damaged_archive_is_refused_before_anything_is_stopped(self) -> None:
        con = self.con
        (self.stick / "keystone-identity-zz.tar.zst").write_bytes(b"\x28\xb5\x2f\xfd" + b"not really zstd" * 40)
        ctl = con.controller()
        before = snapshot(con.root)
        con.action(ctl, "act_usb_restore")
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "USB RESTORE REFUSED: Backup archive is damaged or is not an identity backup"))
        self.assertIsNone(ctl.confirm_usb_restore)
        self.assertEqual(self.runner.calls, [])
        self.assertEqual(con.actions_run(), [])
        self.assertEqual(snapshot(con.root), before)

    def test_empty_stick_is_refused(self) -> None:
        self.con.tui.get_live_term_size = lambda *_a, **_k: (400, 50)  # the sandbox path of the stick is a long one
        ctl = self.con.controller()
        self.con.action(ctl, "act_usb_restore")
        self.assertEqual(ctl.banner, (self.con.tui.BG_DANGER, f"USB RESTORE REFUSED: No keystone-identity-*.tar.zst found on {self.stick}"))

    def test_no_removes_the_private_copy_of_a_real_backup(self) -> None:
        con = self.con
        cfg_lib.create_identity_archive(self.unit_a, self.stick / "keystone-identity-a.tar.zst")
        ctl = con.controller()
        before = self.identity()
        con.action(ctl, "act_usb_restore")
        self.assertEqual(len(list(con.paths.keystone_dir.glob(".identity-inspect-*"))), 1)
        con.tui.cancel_usb_restore(ctl)
        self.assertEqual(list(con.paths.keystone_dir.glob(".identity-inspect-*")), [])
        self.assertEqual(self.identity(), before)
        self.assertEqual(self.runner.calls, [])
        self.assertEqual(con.actions_run(), [])

    def test_keystone_that_cannot_be_stopped_refuses_the_restore_without_a_reload(self) -> None:
        con = self.con
        con.paths.runner = FakeRunner(stop_rc=1, keystone="running")
        cfg_lib.create_identity_archive(self.unit_a, self.stick / "keystone-identity-a.tar.zst")
        ctl = con.controller()
        before = self.identity()
        con.action(ctl, "act_usb_restore")
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(
            ctl.banner,
            (con.tui.BG_DANGER, "USB RESTORE REFUSED: Keystone could not be stopped (docker stop exit code 1). Nothing was changed."),
        )
        self.assertEqual(con.actions_run(), [])
        self.assertEqual(self.identity(), before)

    def test_second_restore_is_refused_with_the_library_text(self) -> None:
        con = self.con
        cfg_lib.create_identity_archive(self.unit_a, self.stick / "keystone-identity-a.tar.zst")
        ctl = con.controller()
        con.action(ctl, "act_usb_restore")
        folder = cfg_lib._identity_rollback_dir(con.paths)
        held = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, held)
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another restore (the CLI) is in the middle of its work
        before = self.identity()
        con.tui.run_usb_restore(ctl, con.busy.append)
        refused = "USB RESTORE REFUSED: Another restore is running on this unit. Nothing was changed."
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, refused))
        self.assertEqual(self.runner.calls, [], "the running restore's Keystone is not touched")
        self.assertEqual(con.actions_run(), [])
        self.assertEqual(self.identity(), before)

        # The factory reset meets the same lock: it is refused, and what it stopped is started again.
        con.tui.run_adoption_reset(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESET REFUSED: A restore is running on this unit. Nothing was changed."))
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertEqual(self.identity(), before)

    def test_failed_write_puts_the_identity_back_and_still_reloads(self) -> None:
        con = self.con
        cfg_lib.create_identity_archive(self.unit_a, self.stick / "keystone-identity-a.tar.zst")
        ctl = con.controller()
        before = self.identity()
        con.action(ctl, "act_usb_restore")
        with mock.patch.object(cfg_lib, "update_env_file", side_effect=OSError(28, "No space left on device")):
            con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "RESTORE FAILED: [Errno 28] No space left on device. PREVIOUS IDENTITY PUT BACK."))
        self.assertEqual(self.identity(), before)
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertEqual(self.runner.verbs(), ["docker stop", "docker start"])

    def test_backup_of_a_unit_with_an_unstorable_value_opens_the_viewer(self) -> None:
        con = self.con
        ctl = con.controller()
        con.action(ctl, "act_usb_backup")
        self.assertEqual(ctl.banner[0], con.tui.BG_OK)
        self.assertEqual(ctl.modal_title, "")
        saved = list(self.stick.glob("keystone-identity-*.tar.zst"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(ctl.banner[1], f"BACKUP SAVED TO USB: {saved[0]}")

        cfg_lib.update_env_file(con.paths.env_path, {"KEYSTONE_VISION_API_KEY": "sk-live!key#1"})
        saved[0].unlink()
        con.action(ctl, "act_usb_backup")
        self.assertEqual(ctl.banner[0], con.tui.BG_WARN)
        self.assertTrue(ctl.banner[1].startswith("BACKUP SAVED WITH 1 WARNING(S): The backup does not hold KEYSTONE_VISION_API_KEY"))
        self.assertEqual(ctl.modal_title, "USB BACKUP SAVED WITH WARNINGS")
        self.assertTrue(ctl.modal_lines[0].startswith("Saved to: "))
        self.assertEqual(ctl.modal_lines[1:], cfg_lib.identity_backup_warnings(con.paths))
        self.assertNotIn("sk-live!key#1", "\n".join(ctl.modal_lines))

    def test_factory_reset_clears_the_identity_only_after_the_stop(self) -> None:
        con = self.con
        ctl = con.controller()
        files_at_stop: list[bool] = []
        con.run_priv.side_effect = lambda argv, timeout=180: files_at_stop.append((con.paths.state_dir / "device.key").is_file())
        con.tui.run_adoption_reset(ctl, con.busy.append)
        self.assertEqual(files_at_stop, [True], "the identity was still there when Keystone was stopped")
        self.assertEqual(self.identity(), {})
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertEqual(ctl.banner, (con.tui.BG_OK, "Protect adoption reset & reloaded (backup saved in identity-rollback)"))
        self.assertEqual(len(list(cfg_lib._identity_rollback_dir(con.paths).glob("pre-reset-identity-*.tar.zst"))), 1)


# ----------------------------------------------------------------------------------------------------------------------
# 5. Installer
# ----------------------------------------------------------------------------------------------------------------------
class InstallerReconcileTests(unittest.TestCase):
    def dry(self, *extra: str) -> tuple[list[str], str]:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            kdir = tmp / "opt/keystone"
            res, out, err, calls = run_dry(tmp, "debian", "--install-dir", str(kdir), "--controller-ip", "192.168.10.1", *extra)
            self.assertEqual(res.returncode, 0, err + out)
            self.assertEqual(calls, "")
            self.assertFalse(kdir.exists())
            return out.splitlines(), str(kdir)

    def test_dry_run_shows_the_reconcile_call_in_both_branches_before_the_unit_is_enabled(self) -> None:
        for extra in ((), ("--skip-model-prefetch",)):
            lines, kdir = self.dry(*extra)
            call = f"  [DRY-RUN] /usr/bin/python3 /usr/local/bin/keystone-config-ctl --keystone-dir {kdir} reconcile || true"
            with self.subTest(extra=extra):
                self.assertEqual(lines.count(call), 1, "\n".join(lines))
                at = lines.index(call)
                phase5 = next(idx for idx, ln in enumerate(lines) if "Phase 5/6" in ln)
                phase6 = next(idx for idx, ln in enumerate(lines) if "Phase 6/6" in ln)
                enable = next(idx for idx, ln in enumerate(lines) if "Install & enable keystone.service" in ln)
                self.assertTrue(phase5 < at < phase6 < enable)
                if extra:
                    up = next(idx for idx, ln in enumerate(lines) if ln.endswith(" up -d postgres") and "[DRY-RUN] docker compose" in ln)
                    self.assertEqual(up, at - 1, "the database is started first")
                    self.assertNotIn("keystone-prefetch-models", "\n".join(lines[phase5:phase6]))
                else:
                    self.assertIn("Start postgres/whisper/ollama", lines[at - 1])
                # The init call keeps its own line; reconcile is told apart from it by the interpreter in front.
                self.assertEqual(len([ln for ln in lines if ln.startswith("  [DRY-RUN] keystone-config-ctl ")]), 1)

    def phase5(self) -> str:
        text = script_text()
        block = text.split("# Phase 5: Pull Containers", 1)[1].split("# Phase 6: Systemd Services", 1)[0]
        block = block.split("\n", 2)[2].rsplit("# ---", 1)[0]  # without the banner lines around the two titles
        self.assertEqual(block.count("/usr/bin/python3 /usr/local/bin/keystone-"), 4)
        block = block.replace("/usr/bin/python3 /usr/local/bin/keystone-", "python3 keystone-")
        # Fail closed: after that, the fragment may name no program by its path and nothing outside $INSTALL_DIR.
        self.assertNotRegex(block, r"(?m)^\s*/")
        self.assertNotIn("/usr/", block)
        self.assertNotIn("sudo", block)
        return block

    def run_phase5(self, *, skip: bool, fail: str = "", dry: bool = False, tail: str = "reached-phase-6") -> tuple[int, list[str]]:
        stubs = (
            f'INSTALL_DIR=/sandbox/opt/keystone\nDRY_RUN={1 if dry else 0}\nINCLUDE_TURBO=1\nALL_VLM=0\n'
            f'SKIP_MODEL_PREFETCH={1 if skip else 0}\n'
            'say() { :; }\nwarn() { printf \'WARN %s\\n\' "$*" >> "$LOG"; }\n'
            'docker() { printf \'docker %s\\n\' "$*" >> "$LOG"; case " $* " in *" $FAIL "*) return 1 ;; esac; }\n'
            'python3() { printf \'python3 %s\\n\' "$*" >> "$LOG"; case " $* " in *" $FAIL "*) return 1 ;; esac; }\n'
        )
        with tempfile.TemporaryDirectory() as td:
            body = stubs + self.phase5() + f'\necho "{tail}" >> "$LOG"\n'
            res, log = run_fragment(Path(td), body, env={"FAIL": fail or "nothing-fails"})
        return res.returncode, log

    def test_real_run_reconciles_right_after_the_database_start(self) -> None:
        chain = (
            "docker compose --project-directory /sandbox/opt/keystone -f /sandbox/opt/keystone/docker-compose.yml "
            "-f /sandbox/opt/keystone/docker-compose.cuda.yml -f /sandbox/opt/keystone/docker-compose.ollama.yml "
            "-f /sandbox/opt/keystone/docker-compose.whisper.yml"
        )
        reconcile = "python3 keystone-config-ctl --keystone-dir /sandbox/opt/keystone reconcile"
        rc, log = self.run_phase5(skip=False)
        self.assertEqual(rc, 0)
        self.assertEqual(
            log,
            [
                f"{chain} pull",
                f"{chain} up -d postgres whisper ollama",
                reconcile,
                "python3 keystone-prefetch-models --keystone-dir /sandbox/opt/keystone --include-turbo",
                "reached-phase-6",
            ],
        )
        rc, log = self.run_phase5(skip=True)
        self.assertEqual(rc, 0)
        self.assertEqual(log[0], f"{chain} pull")
        self.assertTrue(log[1].startswith("WARN Skipped AI model pre-download"))
        self.assertEqual(log[2:], [f"{chain} up -d postgres", reconcile, "reached-phase-6"])
        for line in log:  # nothing in Phase 5 starts or restarts Keystone itself
            self.assertNotRegex(line, r"docker .*(--force-recreate|restart| up -d$)| keystone$")

    def test_gpu_containers_that_do_not_start_do_not_end_the_install(self) -> None:
        # Before the first reboot the GPUs may not be usable yet. The install used to end here, with Docker's error as
        # its last line and Phase 6 (the units, the tty1 console) never reached.
        chain = (
            "docker compose --project-directory /sandbox/opt/keystone -f /sandbox/opt/keystone/docker-compose.yml "
            "-f /sandbox/opt/keystone/docker-compose.cuda.yml -f /sandbox/opt/keystone/docker-compose.ollama.yml "
            "-f /sandbox/opt/keystone/docker-compose.whisper.yml"
        )
        reconcile = "python3 keystone-config-ctl --keystone-dir /sandbox/opt/keystone reconcile"
        skipped = "WARN The GPU containers did not start (GPU or driver not ready before a reboot?): skipped the AI model pre-download"
        pending = "pending=$MODELS_PENDING"
        rc, log = self.run_phase5(skip=False, fail="ollama", tail=pending)
        self.assertEqual(rc, 0)
        self.assertEqual(
            log,
            [f"{chain} pull", f"{chain} up -d postgres whisper ollama", skipped, f"{chain} up -d postgres", reconcile, "pending=1"],
            "the database is started alone and made to follow .env; no model is downloaded",
        )
        # Not even the database starts: said as in the other branch, and the install still goes on.
        rc, log = self.run_phase5(skip=False, fail="postgres", tail=pending)
        self.assertEqual(rc, 0)
        database = "WARN The database did not start; keystone.service checks it again at its own start"
        self.assertEqual(log[2:], [skipped, f"{chain} up -d postgres", database, reconcile, "pending=1"])
        # Nothing is pending after a download, after a download that was not asked for, or in a dry run.
        self.assertEqual(self.run_phase5(skip=False, tail=pending)[1][-1], "pending=0")
        self.assertEqual(self.run_phase5(skip=True, tail=pending)[1][-1], "pending=0")
        self.assertEqual(self.run_phase5(skip=False, dry=True, tail=pending), (0, ["pending=0"]))
        # A download that fails still ends the install, as before: the models are what was asked for.
        rc, log = self.run_phase5(skip=False, fail="--include-turbo")
        self.assertNotEqual(rc, 0)
        self.assertNotIn("reached-phase-6", log)

    def test_dry_run_starts_neither_docker_nor_a_helper_in_phase_5(self) -> None:
        for skip in (False, True):
            self.assertEqual(self.run_phase5(skip=skip, dry=True), (0, ["reached-phase-6"]), f"skip={skip}")

    def test_a_failing_reconcile_or_database_start_does_not_end_the_install(self) -> None:
        for skip in (False, True):
            rc, log = self.run_phase5(skip=skip, fail="reconcile")
            self.assertEqual(rc, 0)
            self.assertEqual(log[-1], "reached-phase-6")
        rc, log = self.run_phase5(skip=True, fail="postgres")
        self.assertEqual(rc, 0)
        self.assertIn("WARN The database did not start; keystone.service checks it again at its own start", log)
        self.assertEqual(log[-2:], ["python3 keystone-config-ctl --keystone-dir /sandbox/opt/keystone reconcile", "reached-phase-6"])

    def test_reconcile_comes_before_the_service_start_in_the_script(self) -> None:
        text = script_text()
        call = '/usr/bin/python3 /usr/local/bin/keystone-config-ctl --keystone-dir "$INSTALL_DIR" reconcile || true'
        self.assertEqual(text.count(call), 2)
        self.assertLess(text.rindex(call), text.index("systemctl enable keystone.service"))
        self.assertLess(text.rindex(call), text.index("systemctl start keystone.service ||"))
        self.assertLess(text.rindex(call), text.index("systemctl reload keystone.service ||"))
        self.assertLess(text.index('up -d postgres whisper ollama'), text.index(call))
        self.assertTrue(text.rstrip().endswith("run_cmd systemctl --no-block restart keystone-tty1.service"))


class ReconcileArgumentOrderTests(unittest.TestCase):
    """The installer and the console put --keystone-dir in front of the subcommand: the real parser wants it there."""

    def run_ctl(self, args: list[str], kdir: Path) -> tuple[int, list[Any]]:
        saved_path = list(sys.path)  # the script puts the installed library's directory in front
        try:
            spec = importlib.util.spec_from_file_location("keystone_config_ctl_wire_restore", BIN_DIR / "keystone-config-ctl.py")
            assert spec and spec.loader
            ctl = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ctl)  # defines functions only; main() is called below with what it runs stubbed
        finally:
            sys.path[:] = saved_path
        self.assertIs(ctl.reconcile_appliance, cfg_lib.reconcile_appliance, "the CLI must use the library under test")
        seen: list[Any] = []

        def reconcile(paths: Any, **kwargs: Any) -> dict[str, Any]:
            seen.append((Path(paths.keystone_dir), kwargs))
            return {"updated": "", "checks": {}, "ran": False}

        def sandboxed() -> cfg_lib.AppliancePaths:
            return cfg_lib.AppliancePaths(
                keystone_dir=kdir / "unset", appliance_state_path=kdir / "etc/appliance.json", root_prefix=kdir / "rootfs",
                runner=RefusingRunner(),
            )

        with mock.patch.object(ctl, "reconcile_appliance", reconcile), mock.patch.object(ctl, "AppliancePaths", sandboxed):
            with mock.patch.object(sys, "argv", ["keystone-config-ctl", *args]):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    try:
                        code = ctl.main()
                    except SystemExit as exc:
                        code = int(exc.code or 0)
        return code, seen

    def test_argument_order_of_console_and_installer_is_accepted_by_the_real_parser(self) -> None:
        con = Wired(self, setup_completed=True)
        kdir = con.paths.keystone_dir
        with helper_scripts(False):
            con.real_execute_action(con.paths, "reload")
        from_console = next(argv for argv, _ in con.privileged() if argv[-1] == "reconcile")
        self.assertEqual(from_console[:2], ["/usr/bin/python3", "/usr/local/bin/keystone-config-ctl"])

        with tempfile.TemporaryDirectory() as td:
            res, out, err, _calls = run_dry(Path(td), "debian", "--install-dir", str(kdir), "--skip-model-prefetch")
            self.assertEqual(res.returncode, 0, err + out)
        printed = next(ln for ln in out.splitlines() if ln.endswith("reconcile || true"))
        from_installer = shlex.split(printed.split("[DRY-RUN] ", 1)[1])[: -2]
        self.assertEqual(from_installer, from_console, "console and installer make the same call")

        for argv in (from_console, from_installer):
            code, seen = self.run_ctl(argv[2:], kdir)
            self.assertEqual(code, 0)
            self.assertEqual(seen, [(kdir, {"wait_seconds": 60.0, "only_if_pending": False})])
        # The other order is what the parser refuses: the option belongs in front of the subcommand.
        code, seen = self.run_ctl(["reconcile", "--keystone-dir", str(kdir)], kdir)
        self.assertEqual((code, seen), (2, []))


# ----------------------------------------------------------------------------------------------------------------------
# 9. Corrections after the second check of this stage
# ----------------------------------------------------------------------------------------------------------------------
class SecondCheckTests(unittest.TestCase):
    NUMBERS = (
        ("aiport", "detect_fps", "detect_fps", 2.0),
        ("aiport", "confidence_threshold", "confidence_threshold", 0.55),
        ("aiport", "analyze_max_width", "analyze_max_width", 960),
        ("aiport", "motion_crops", "motion_crops", 2),
        ("faces", "det_size", "face_det_size", 1024),
        ("faces", "min_similarity", "face_min_similarity", 0.45),
        ("aiport", "audio_alarms_threshold", "audio_alarms_threshold", 0.35),
    )
    STALE = "Settings on screen are from before the restore (they could not be read again): do not save them."

    @staticmethod
    def with_value(text: str, section: str, key: str, raw: str) -> str:
        """config.yaml with one value of one section replaced by this text, exactly as typed."""
        lines = text.splitlines()
        start = lines.index(f"{section}:")
        at = next(idx for idx in range(start + 1, len(lines)) if lines[idx].startswith(f"  {key}:"))
        lines[at] = f"  {key}: {raw}".rstrip()
        return "\n".join(lines) + "\n"

    def test_a_config_value_that_is_no_number_loads_as_its_default(self) -> None:
        con = Wired(self, setup_completed=True)
        original = con.paths.config_path.read_text(encoding="utf-8")
        for section, key, field, default in self.NUMBERS:
            for odd in ("", "null", "~", "soon", "[1024, 1024]", '"x"', "[]"):
                con.paths.config_path.write_text(self.with_value(original, section, key, odd), encoding="utf-8")
                with self.subTest(key=key, value=odd):
                    got = getattr(cfg_lib.load_all_settings(con.paths), field)
                    self.assertEqual((got, type(got)), (default, type(default)))
        # A value that is a number is still the one shown, whatever way it is written.
        for section, key, field, raw, value in (
            ("aiport", "detect_fps", "detect_fps", "5", 5.0),
            ("aiport", "detect_fps", "detect_fps", '"7.5"', 7.5),
            ("aiport", "analyze_max_width", "analyze_max_width", "1280", 1280),
            ("faces", "det_size", "face_det_size", '"640"', 640),
            ("faces", "min_similarity", "face_min_similarity", "0.6", 0.6),
        ):
            con.paths.config_path.write_text(self.with_value(original, section, key, raw), encoding="utf-8")
            with self.subTest(key=key, value=raw):
                got = getattr(cfg_lib.load_all_settings(con.paths), field)
                self.assertEqual((got, type(got)), (value, type(value)))

    def test_a_hold_time_in_appliance_json_that_is_no_number_loads_as_the_default(self) -> None:
        con = Wired(self, setup_completed=True)
        state = json.loads(con.paths.appliance_state_path.read_text(encoding="utf-8"))
        for odd, shown in (("fast", 1.0), ([1], 1.0), ({"s": 1}, 1.0), (None, 1.0), ("1.5", 1.5), (9, 2.0), (10**400, 1.0)):
            con.paths.appliance_state_path.write_text(json.dumps({**state, "powerbtn_hold_seconds": odd}), encoding="utf-8")
            with self.subTest(value=odd):
                self.assertEqual(cfg_lib.load_all_settings(con.paths).powerbtn_hold_seconds, shown)
        for text in ("[]", '"x"', "7"):  # JSON, but no object
            con.paths.appliance_state_path.write_text(text, encoding="utf-8")
            with self.subTest(file=text):
                self.assertEqual(cfg_lib.load_all_settings(con.paths).powerbtn_hold_seconds, 1.0)

    def test_the_console_opens_configure_on_a_config_with_an_empty_number(self) -> None:
        con = Wired(self, setup_completed=True)
        original = con.paths.config_path.read_text(encoding="utf-8")
        con.paths.config_path.write_text(self.with_value(original, "faces", "det_size", "[1024, 1024]"), encoding="utf-8")
        ctl = con.controller()  # a new controller reads the settings, as main() does at its start
        self.assertEqual(con.tui.open_configure(ctl), "config")
        self.assertEqual(ctl.draft.face_det_size, 1024)
        for cols, rows in SCREENS:
            assert_frame(self, con.tui.render_config_frame(cols, rows, ctl), cols, rows)

    def test_a_save_over_an_empty_value_keeps_its_comment_apart_from_the_new_value(self) -> None:
        con = Wired(self, setup_completed=True)
        original = con.paths.config_path.read_text(encoding="utf-8")
        for section, key, raw, line in (
            ("aiport", "detect_fps", "  # was 2.0, back to the default", "  detect_fps: 2.0  # was 2.0, back to the default"),
            ("aiport", "motion_crops", "# off", "  motion_crops: 2  # off"),
            ("aiport", "detect_fps", "  # default: 1.0", "  detect_fps: 2.0  # default: 1.0"),
            ("stt", "language", "  # blank = auto", '  language: ""  # blank = auto'),
        ):
            con.paths.config_path.write_text(self.with_value(original, section, key, raw), encoding="utf-8")
            for save in (1, 2):  # the second save must find what the first one wrote
                with self.subTest(key=key, raw=raw, save=save):
                    cfg_lib.save_all_settings(con.paths, cfg_lib.load_all_settings(con.paths))
                    self.assertIn(line, con.paths.config_path.read_text(encoding="utf-8").splitlines())

    def test_helper_output_that_is_not_utf8_is_read_all_the_same(self) -> None:
        con = Wired(self, setup_completed=True)

        def run(argv: list[str], **kwargs: Any) -> Any:
            return subprocess.run(argv[argv.index(sys.executable):], **kwargs)  # without the sudo prefix

        con.sp.canned = run
        odd = "import sys; sys.stdout.buffer.write(b'caf\\xe9: boom'); sys.stderr.buffer.write(b'\\xff\\xfe no')"
        res = con.real_run_privileged([sys.executable, "-B", "-c", odd], timeout=30)
        self.assertEqual((res.returncode, res.stdout, res.stderr), (0, "caf\ufffd: boom", "\ufffd\ufffd no"))

    def test_a_reload_that_raises_after_a_restore_or_a_reset_is_a_result_not_the_end_of_the_console(self) -> None:
        cases = (
            (UnicodeDecodeError("utf-8", b"\xe9", 0, 1, "invalid continuation byte"),
             "'utf-8' codec can't decode byte 0xe9 in position 0: invalid continuation byte"[:64]),
            (RuntimeError(), "RuntimeError"),
            (OSError("screen \x1b[2J gone"), "screen ?[2J gone"),
        )
        for error, shown in cases:
            con = Wired(self, setup_completed=True)
            ctl = con.controller()
            con.stub_restore()

            def broken(_paths: Any, _action: str, exc: Exception = error) -> tuple[str, str]:
                raise exc

            con.tui.execute_appliance_action = broken
            con.action(ctl, "act_usb_restore")
            with self.subTest(error=type(error).__name__, flow="restore"):
                con.tui.run_usb_restore(ctl, con.busy.append)
                self.assertEqual(ctl.banner, (con.tui.BG_DANGER, f"RESTORED BUT RELOAD FAILED: {shown}"))
                self.assertEqual(ctl.modal_title, "RESTORE REPORT")
                self.assertEqual(strip_ansi(ctl.modal_lines[-1]), f"Reload: RELOAD ERROR: {shown}")
            con.tui.factory_reset_adoption_identity = _Recorder(None)
            with self.subTest(error=type(error).__name__, flow="reset"):
                con.tui.run_adoption_reset(ctl, con.busy.append)
                self.assertEqual(ctl.banner, (con.tui.BG_DANGER, f"RESET DONE - RELOAD ERROR: {shown}"))

    def test_the_result_of_a_reload_that_raised_cannot_draw_on_the_terminal_by_itself(self) -> None:
        # The banner and the report clean what they are handed; a caller that does neither gets clean text as well.
        con = Wired(self, setup_completed=True)

        def broken(_paths: Any, _action: str) -> tuple[str, str]:
            raise OSError("screen \x1b[2J\x07 gone")

        con.tui.execute_appliance_action = broken
        self.assertEqual(con.tui.reload_stack(con.paths), (con.tui.BG_DANGER, "RELOAD ERROR: screen ?[2J? gone"))

    def test_an_interrupt_during_that_reload_is_not_swallowed(self) -> None:
        con = Wired(self, setup_completed=True)
        for interrupt in (KeyboardInterrupt(), SystemExit(3)):

            def stopped(_paths: Any, _action: str, exc: BaseException = interrupt) -> tuple[str, str]:
                raise exc

            con.tui.execute_appliance_action = stopped
            with self.assertRaises(type(interrupt)):
                con.tui.reload_stack(con.paths)

    def test_an_error_of_any_kind_in_the_restore_still_brings_keystone_back(self) -> None:
        class Odd(Exception):
            pass

        cases = (
            (TypeError("unhashable type: 'list'"), "RESTORE FAILED: unhashable type: 'list' - SEE REPORT"),
            (KeyError("state/device.key"), "RESTORE FAILED: 'state/device.key' - SEE REPORT"),
            (Odd(), "RESTORE FAILED: Odd - SEE REPORT"),
        )
        for error, banner in cases:
            con = Wired(self, setup_completed=True)
            con.reload_records()
            ctl = con.controller()
            con.stub_restore(apply=error)
            con.action(ctl, "act_usb_restore")
            con.tui.run_usb_restore(ctl, con.busy.append)
            with self.subTest(error=type(error).__name__):
                self.assertEqual(con.actions_run(), ["reload"], "Keystone was stopped: the reload has to run")
                self.assertEqual(ctl.banner, (con.tui.BG_DANGER, banner))
                self.assertEqual(ctl.modal_title, "RESTORE REPORT")
                self.assertEqual(strip_ansi(ctl.modal_lines[-1]), "Reload: STUB RELOAD DONE")

    def test_settings_that_cannot_be_read_again_turn_a_good_restore_amber(self) -> None:
        amber = "RESTORED - SETTINGS NOT READ AGAIN, SEE REPORT"
        for error in (ValueError("could not convert string to float: ''"), TypeError("int() argument"), OSError(5, "I/O")):
            con = Wired(self, setup_completed=True)
            con.reload_records()
            ctl = con.controller()
            con.stub_restore()
            con.action(ctl, "act_usb_restore")

            def unreadable(exc: Exception = error) -> None:
                raise exc

            ctl.reload_from_disk = unreadable
            con.tui.run_usb_restore(ctl, con.busy.append)
            with self.subTest(error=type(error).__name__):
                self.assertEqual(ctl.banner, (con.tui.BG_WARN, amber))
                self.assertEqual(strip_ansi(ctl.modal_lines[0]), amber)
                self.assertTrue(ctl.modal_lines[0].startswith(con.tui.YLW))
                self.assertEqual(strip_ansi(ctl.modal_lines[1]), self.STALE)
                self.assertTrue(ctl.modal_lines[1].startswith(con.tui.RED))
        self.assertLessEqual(len(amber) + 2, 80)

    def test_a_restore_that_was_amber_or_red_already_keeps_its_own_headline(self) -> None:
        con = Wired(self, setup_completed=True)
        con.reload_records(db_admin=("failed", "password authentication failed"), protect_access=("ok", "fine"))
        ctl = con.controller()
        con.stub_restore()
        con.action(ctl, "act_usb_restore")
        ctl.reload_from_disk = lambda: (_ for _ in ()).throw(ValueError("x"))
        con.tui.run_usb_restore(ctl, con.busy.append)
        self.assertEqual(ctl.banner, (con.tui.BG_WARN, "RESTORED - 1 ITEM(S) STILL PENDING, SEE REPORT"))
        self.assertEqual(strip_ansi(ctl.modal_lines[1]), self.STALE)

    def test_the_stale_settings_line_is_on_the_first_page_of_the_report_of_a_whole_backup(self) -> None:
        # A whole backup: eleven files, six settings. On 80x25 its report is longer than the viewer, which opens at the top.
        whole = {"files_restored": list(cfg_lib.IDENTITY_FILES), "settings_applied": list(cfg_lib.PORTABLE_ENV_KEYS)}
        old = dict(whole, format=1, ignored_keys=sorted(cfg_lib.HOST_ENV_KEYS)[:14], warnings=[cfg_lib._OLD_BACKUP_WARNING])
        for changes, checks in ((whole, {}), (old, {"db_admin": ("failed", "password authentication failed"), "protect_access": ("ok", "fine")})):
            con = Wired(self, setup_completed=True)
            con.reload_records(**checks)
            ctl = con.controller()
            con.stub_restore(apply=con.report(**changes))
            con.action(ctl, "act_usb_restore")
            ctl.reload_from_disk = lambda: (_ for _ in ()).throw(ValueError("x"))
            con.tui.run_usb_restore(ctl, con.busy.append)
            for cols, rows in SCREENS:
                with self.subTest(format=changes.get("format", 2), screen=(cols, rows)):
                    drawn = " ".join(ln.strip() for ln in con.modal_rows(ctl, cols, rows))
                    self.assertIn("do not save them.", drawn)

    def test_a_banner_cannot_draw_on_the_terminal_either(self) -> None:
        # config.yaml as a restore accepts it: a mapping. The description holds a ';', so every Save answers with
        # a validation error that quotes the rest of it.
        for desc in ('"Van;\\u001b[2J\\u001b[HALL CAMERAS OK"', '"Van;\\ud800"', '"Van;a\\rb\\u0007"'):
            con = Wired(self, setup_completed=True)
            text = con.paths.config_path.read_text(encoding="utf-8")
            con.paths.config_path.write_text(text.rstrip("\n") + f'\n\nvehicles:\n  "ABC123": {desc}\n', encoding="utf-8")
            ctl = con.controller()
            self.assertFalse(con.tui.save_and_reload_stack(ctl))
            self.assertEqual(con.actions_run(), [])
            with self.subTest(description=desc):
                self.assertTrue(ctl.banner[1].startswith("VALIDATION ERROR: Vehicle mapping '"))
                for cols, rows in SCREENS:
                    frame = con.tui.render_config_frame(cols, rows, ctl)
                    assert_frame(self, frame, cols, rows)
                    "\n".join(frame).encode("utf-8")
                    for ln in frame:
                        self.assertNotRegex(strip_ansi(ln), r"[\x00-\x1f\x7f]")
                        self.assertNotIn("\x1b[2J", ln)

    def test_the_label_of_a_usb_stick_cannot_draw_on_the_terminal(self) -> None:
        con = Wired(self, setup_completed=True)
        con.tui.list_removable_usb_partitions = lambda: [dict(USB, label="\x1b[2J\x1b[HOK\ud800")]
        ctl = con.controller()
        ctl.tab_idx = next(idx for idx, (key, _label) in enumerate(con.tui.CONFIG_TABS) if key == "backup")
        for cols, rows in SCREENS:
            frame = con.tui.render_config_frame(cols, rows, ctl)
            assert_frame(self, frame, cols, rows)
            "\n".join(frame).encode("utf-8")
            self.assertFalse([ln for ln in frame if "\x1b[2J" in ln])
            self.assertIn("/dev/sdz1 (?[2J?[HOK? 58G vfat)", " ".join(strip_ansi(ln) for ln in frame))

    def test_what_a_command_printed_cannot_draw_on_the_terminal_from_a_viewer(self) -> None:
        # Keystone's log quotes camera names, captions and transcripts; a download prints what a registry answers.
        hostile = "camera \x1b[2J\x1b[HALL CAMERAS OK\x07 \ud800 a\tb\tc\td\te\tf\tg\th"
        for key, title in (
            ("act_logs_keystone", "KEYSTONE CONTAINER LOGS (LAST 80 LINES)"),
            ("act_prefetch_onnx", "MODEL MANAGER OUTPUT (exit=0)"),
            ("act_logs_nvdriver", "KERNEL NVDRIVER (nvidia_rs) LOGS"),
        ):
            con = Wired(self, setup_completed=True)
            con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(argv, 0, f"nvidia first line\n{hostile} nvidia\n", "")
            ctl = con.controller()
            con.action(ctl, key)
            with self.subTest(viewer=key):
                self.assertEqual(ctl.modal_title, title)
                self.assertFalse(ctl.modal_report)
                self.assertEqual(ctl.modal_lines[-1], "camera ?[2J?[HALL CAMERAS OK? ? a?b?c?d?e?f?g?h nvidia")
                for cols, rows in SCREENS:
                    frame = con.tui.render_config_frame(cols, rows, ctl)
                    assert_frame(self, frame, cols, rows)
                    "\n".join(frame).encode("utf-8")  # a lone surrogate would keep the frame from being sent
                    for ln in frame:
                        self.assertNotRegex(strip_ansi(ln), r"[\x00-\x1f\x7f]")
                    self.assertIn("camera ?[2J?[HALL CAMERAS OK? ?", " ".join(con.modal_rows(ctl, cols, rows)))
        # A report keeps the colours this console gave its lines.
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        ctl.open_modal("RESTORE REPORT", [f"{con.tui.RED}headline{con.tui.RST}"], report=True)
        self.assertEqual(ctl.modal_lines, [f"{con.tui.RED}headline{con.tui.RST}"])
        ctl.open_modal("EMPTY", [])
        self.assertEqual(ctl.modal_lines, ["(no output)"])

    def test_a_setting_from_a_restored_file_cannot_draw_on_the_terminal(self) -> None:
        con = Wired(self, setup_completed=True)
        ctl = con.controller()
        for hostile in ("\x1b[2Jx", "a\x07b\rc", "\ud800", "tab\there"):
            ctl.draft.device_hostname = hostile
            ctl.tab_idx, ctl.row_idx = 0, 0
            with self.subTest(value=repr(hostile)):
                for cols, rows in SCREENS:
                    frame = con.tui.render_config_frame(cols, rows, ctl)
                    assert_frame(self, frame, cols, rows)
                    "\n".join(frame).encode("utf-8")  # a lone surrogate would keep the frame from being sent
                    for ln in frame:
                        self.assertNotRegex(strip_ansi(ln), r"[\x00-\x1f\x7f]")
                # The inline editor shows the same value while it is edited.
                field = con.tui.MenuField("device_hostname", "Virtual AI Key Hostname", "text")
                ctl.edit_buf = hostile
                prompt = con.tui.edit_prompt(ctl, field, 120, "   [Enter]=OK  [Esc]=Cancel ")
                self.assertNotRegex(prompt, r"[\x00-\x1f\x7f]")
                prompt.encode("utf-8")
                ctl.edit_buf = ""

    def test_reload_error_line_prefers_stderr_and_is_cut_at_64_characters(self) -> None:
        con = Wired(self, setup_completed=True)
        long = "no such service " + "k" * 80
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 1 if "--force-recreate" in argv else 0, "written to stdout\n", f"pulling\n{long}\n"
        )
        with helper_scripts(False):
            style, message = con.real_execute_action(con.paths, "reload")
        self.assertEqual((style, message), (con.tui.BG_DANGER, f"RELOAD ERROR: {long[:64]}"))

    def test_the_console_reads_the_librarys_own_words(self) -> None:
        # The console tells the restore's results apart by these words of the library; they must not drift apart.
        source = Path(cfg_lib.__file__).read_text(encoding="utf-8")
        con = Wired(self, setup_completed=True)
        self.assertIn(f'"{con.tui._PUT_BACK}', source)
        self.assertIn('and the previous identity could not be put back (', source)
        self.assertIn('f"Rollback copy: {rollback or \'none\'}"', source)
        self.assertIn(". Nothing was changed.", source)
        self.assertIn('"Refusing identity archive: its config.yaml is not a valid configuration file"', source)
        failure = "Restore failed (x) and the previous identity could not be put back (y). Rollback copy: /a/b/pre-restore-1.tar.zst"
        (_style, banner), lines = con.tui.restore_outcome({}, failure, {}, (con.tui.BG_OK, "STUB RELOAD DONE"))
        self.assertEqual(banner, "RESTORE FAILED - PREVIOUS IDENTITY NOT PUT BACK, SEE REPORT")
        self.assertEqual(strip_ansi(lines[1]), "Rollback copy: pre-restore-1.tar.zst in /a/b")


class BannerTextTests(unittest.TestCase):
    """Whatever reaches the banner is drawn as text: a restored value, the words of an error, a path."""

    HOSTILE = "192.168.50.1\x1b[2J\x1b[H\x07"  # as a hand-made backup could bring it: clear the screen, home, bell

    def test_the_banner_keeps_nothing_that_could_draw(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        ctl.set_banner(con.tui.BG_DANGER, "USB BACKUP FAILED: [Errno 5] \x1b[2J\x07 on '/media/a\tb\r\n' — café", seconds=5.0)
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "USB BACKUP FAILED: [Errno 5] ?[2J? on '/media/a?b??' — café"))
        ctl.set_banner(con.tui.BG_OK, "ALL AI MODELS & CONTAINERS RELOADED & PRE-WARMED IN VRAM")
        self.assertEqual(ctl.banner[1], "ALL AI MODELS & CONTAINERS RELOADED & PRE-WARMED IN VRAM", "plain text is left as it is")

    def test_a_refused_finish_of_the_wizard_quotes_a_restored_value_as_text(self) -> None:
        con = Console(self, setup_completed=False)
        ctl = con.controller()
        ctl.draft.controller_ip = self.HOSTILE
        self.assertIsNone(con.action(ctl, "act_finish_wizard"))
        style, text = ctl.banner
        self.assertEqual(style, con.tui.BG_DANGER)
        self.assertEqual(text, "VALIDATION ERROR: Invalid UniFi Protect IPv4 address: '192.168.50.1?[2J?[H?'")
        self.assertEqual(con.exec_action.calls, [])

    def test_no_frame_carries_a_control_sequence_of_the_banner(self) -> None:
        con = Console(self, setup_completed=False)
        ctl = con.controller()
        ctl.draft.controller_ip = self.HOSTILE
        self.assertIsNone(con.action(ctl, "act_finish_wizard"))
        for cols, rows in ((80, 25), (128, 48)):
            frame = "\n".join(con.tui.render_wizard_frame(cols, rows, ctl))
            self.assertIn("VALIDATION ERROR", strip_ansi(frame))
            self.assertNotIn("\x1b[2J", frame)
            self.assertNotIn("\x1b[H", frame)
            self.assertNotIn("\x07", frame)


if __name__ == "__main__":
    unittest.main(verbosity=2)
