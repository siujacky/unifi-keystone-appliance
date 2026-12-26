#!/usr/bin/env python3
"""Regression tests for the review-2 fixes in files/bin/keystone-tty1-console.py (stdlib unittest only).

Safety. The console is never started as a process. Its module is loaded with importlib and, before any of
its code is called, everything that could run a command or touch the host is replaced:
  - the module's `subprocess`, and the config library's for the length of the test: run() and Popen() record
    the call and raise, unless a test hands in a canned result (used to drive the real run_privileged() into
    its timeout branch; nothing is executed);
  - `run_privileged` and `execute_appliance_action`: recording stubs that execute nothing;
  - every library function that mounts, probes, archives or changes the host network;
  - `signal`, `select`, `time` and the telemetry sampler, so the real main() can run in this process with a
    pty as its keyboard and a scripted clock.
Every test ends by checking that no command reached the fake `subprocess` unexpectedly.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import itertools
import json
import os
import pty
import re
import select
import signal
import subprocess
import sys
import tempfile
import termios
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_appliance_installer import BIN_DIR, cfg_lib, make_sandbox_paths, strip_ansi  # noqa: E402

CONSOLE_PATH = BIN_DIR / "keystone-tty1-console.py"

ENTER = b"\r"
ESC = b"\x1b"
DOWN = b"\x1b[B"
F10 = b"\x1b[21~"
CTRL_U = b"\x15"

_REAL_SELECT = select.select
_MODULE_IDS = itertools.count()


class _Recorder:
    """Stub for a function: records each call, optionally runs a side effect, returns a canned value."""

    def __init__(self, result: Any = None) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.result = result
        self.side_effect: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        if self.side_effect is not None:
            self.side_effect(*args, **kwargs)
        return self.result(*args, **kwargs) if callable(self.result) else self.result


def _forbidden(name: str) -> Any:
    def _raise(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError(f"{name} must not be reached in these tests")

    return _raise


class _FakeSubprocess:
    """Takes the place of the console module's `subprocess`. Nothing is ever executed."""

    CompletedProcess = subprocess.CompletedProcess
    TimeoutExpired = subprocess.TimeoutExpired
    CalledProcessError = subprocess.CalledProcessError
    SubprocessError = subprocess.SubprocessError
    DEVNULL = subprocess.DEVNULL
    PIPE = subprocess.PIPE

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.unexpected: list[list[str]] = []
        self.canned: Any = None

    def run(self, argv: Any, *_args: Any, **kwargs: Any) -> Any:
        self.calls.append(list(argv))
        if self.canned is not None:
            return self.canned(list(argv), **kwargs)
        self.unexpected.append(list(argv))
        raise AssertionError(f"unstubbed subprocess.run: {argv!r}")

    def Popen(self, argv: Any, *_args: Any, **_kwargs: Any) -> Any:  # noqa: N802 - mirrors subprocess.Popen
        self.calls.append(list(argv))
        self.unexpected.append(list(argv))
        raise AssertionError(f"unstubbed subprocess.Popen: {argv!r}")


class _FakeClock:
    """Takes the place of the module's `time`: it only moves when a test (or a stub) moves it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return 1_800_000_000.0 + self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, float(seconds))


class _FakeSignal:
    """Takes the place of the module's `signal`, so main() cannot change this process's signal handling."""

    SIGTERM = signal.SIGTERM
    SIGHUP = signal.SIGHUP
    SIGINT = signal.SIGINT
    SIGQUIT = signal.SIGQUIT
    SIGTSTP = signal.SIGTSTP
    SIG_IGN = signal.SIG_IGN
    SIG_DFL = signal.SIG_DFL

    def __init__(self) -> None:
        self.handlers: dict[int, Any] = {}

    def signal(self, signum: int, handler: Any) -> None:
        self.handlers[signum] = handler


class _TermiosSpy:
    """The real termios (on the test's own pty), with tcflush() calls counted."""

    def __init__(self) -> None:
        self.flushes: list[tuple[int, int]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(termios, name)

    def tcflush(self, fd: int, queue: int) -> None:
        self.flushes.append((fd, queue))
        termios.tcflush(fd, queue)


class _FakeStdin:
    def __init__(self, fd: int) -> None:
        self._fd = fd

    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._fd


class Console:
    """One freshly loaded console module on a sandbox directory, with every side effect stubbed."""

    def __init__(
        self,
        case: unittest.TestCase,
        *,
        setup_completed: bool,
        pin: str = "",
        controller_ip: str = "192.168.50.1",
    ) -> None:
        self.case = case
        self.sp = _FakeSubprocess()
        case.addCleanup(self._assert_nothing_executed)
        lib_patch = mock.patch.object(cfg_lib, "subprocess", self.sp)  # the library the console imports
        lib_patch.start()
        case.addCleanup(lib_patch.stop)
        td = tempfile.TemporaryDirectory()
        case.addCleanup(td.cleanup)
        self.paths = make_sandbox_paths(Path(td.name))
        settings = cfg_lib.load_all_settings(self.paths)
        settings.controller_ip = controller_ip
        settings.setup_completed = setup_completed
        cfg_lib.save_all_settings(self.paths, settings)
        if pin:
            meta = cfg_lib.load_appliance_meta(self.paths)
            cfg_lib.set_admin_pin(meta, pin)
            cfg_lib.save_appliance_meta(self.paths, meta)

        name = f"keystone_tty1_review2_{next(_MODULE_IDS)}"
        spec = importlib.util.spec_from_file_location(name, CONSOLE_PATH)
        assert spec and spec.loader
        tui = importlib.util.module_from_spec(spec)
        sys.modules[name] = tui
        case.addCleanup(sys.modules.pop, name, None)
        spec.loader.exec_module(tui)  # defines functions only; main() is not called here
        self.tui = tui

        # ---- nothing below this line may run a command -------------------------------------------
        tui.subprocess = self.sp
        self.real_run_privileged = tui.run_privileged  # only ever called with self.sp.canned set
        self.run_priv = _Recorder(lambda argv, timeout=180: subprocess.CompletedProcess(argv, 0, "", ""))
        tui.run_privileged = self.run_priv
        self.real_execute_action = tui.execute_appliance_action  # only ever called while run_privileged is the stub
        self.exec_action = _Recorder((tui.BG_OK, "STUB RELOAD DONE"))
        tui.execute_appliance_action = self.exec_action
        # Hostname and firewall; the network step and everything it asks the host are stubs of their own.
        self.apply_net = _Recorder(
            lambda *_a, **_k: cfg_lib.HostApplyReport(cfg_lib.HostStep(["stub hostname"]), None, cfg_lib.HostStep(["stub ufw"]))
        )
        tui.apply_host_network_and_firewall = self.apply_net
        self.probe = _Recorder(lambda _paths, iface: cfg_lib.NetProbe("ifupdown", "", None, iface=iface, backend="ifupdown"))
        tui.probe_network = self.probe
        self.change_net = _Recorder(
            lambda *_a, **_k: cfg_lib.NetReport("applied", "ifupdown", "STUB NETWORK APPLIED", iface="eth0", backend="ifupdown")
        )
        tui.apply_network = self.change_net
        tui.revert_network = _forbidden("revert_network")
        tui.network_revert_available = lambda _paths: False
        tui.interrupted_network_change = lambda _paths: None
        for forbidden in (
            "probe_protect_controller",
            "backup_identity_to_usb",
            "identity_backup_warnings",
            "inspect_latest_identity_on_usb",
            "apply_identity_restore",
            "discard_inspected_identity",
            "factory_reset_adoption_identity",
        ):
            setattr(tui, forbidden, _forbidden(forbidden))
        tui.detect_default_route = lambda: ("eth0", "192.168.10.1", "192.168.10.50")
        tui.list_network_interfaces = lambda: [{"name": "eth0", "carrier": True, "ipv4": ["192.168.10.50/24"], "mac": ""}]
        tui.list_removable_usb_partitions = lambda: []
        tui.query_gpus = lambda: ([], {})
        tui.detect_gpu_driver_badge = lambda: "stub-driver"
        tui.fetch_json = lambda *_a, **_k: None
        tui.tcp_alive = lambda *_a, **_k: False
        tui.ConfigTuiController.refresh_model_status = lambda _self: None  # would run prefetch-models --status-json
        tui.AppliancePaths = lambda: self.paths  # main() builds its paths with this

        self.clock = _FakeClock()
        tui.time = self.clock
        self.signals = _FakeSignal()
        tui.signal = self.signals
        self.termios = _TermiosSpy()
        tui.termios = self.termios
        self.gather = _Recorder(
            tui.TelemetrySnapshot(
                cpu_pct=3.0, max_core_pct=5.0, temps={}, mem_used=2.0, mem_total=16.0, uptime_s=120.0,
                load=(0.1, 0.1, 0.1), gpus=[], gpu_procs={}, ks=None, ollama_tags=None, ollama_ps=None,
                pg_up=False, whisper_up=False, models=[], driver_badge="stub-driver",
            )
        )
        tui.gather_snapshot = self.gather

        self.frames: list[list[str]] = []
        self.busy: list[str] = []
        self.ctl: Any = None
        self.master = -1
        self._script: list[Any] = []

    def _assert_nothing_executed(self) -> None:
        self.case.assertEqual(self.sp.unexpected, [], "a command reached subprocess without a stub")

    # ---- direct (function-level) helpers -------------------------------------------------------------
    def controller(self) -> Any:
        ctl = self.tui.ConfigTuiController(self.paths)
        ctl.reload_from_disk()
        return ctl

    def action(self, ctl: Any, key: str) -> Any:
        return self.tui.trigger_field_action(ctl, self.tui.MenuField(key, key, "action"), self.busy.append)

    def meta(self) -> Any:
        return cfg_lib.load_appliance_meta(self.paths)

    def actions_run(self) -> list[str]:
        return [args[1] for args, _kwargs in self.exec_action.calls]

    # ---- the real main(), in this process -------------------------------------------------------------
    def run_main(
        self, *steps: Any, cols: int = 120, rows: int = 34, kiosk: bool = True, stdout: Any = None
    ) -> list[list[str]]:
        """Run main() until the script is used up.

        A step is bytes (one write to the keyboard, so one read for the console), a number (that many seconds
        pass with nothing typed) or a callable (run when the console next waits for input).
        """
        tui = self.tui
        master, slave = pty.openpty()
        self.case.addCleanup(os.close, master)
        self.case.addCleanup(os.close, slave)
        self.master = master
        self._script = list(steps)

        def _draw(frame: list[str]) -> None:
            self.frames.append([strip_ansi(ln) for ln in frame])
            if len(self.frames) > 5000:
                raise RuntimeError("console main loop did not stop")

        tui.draw_lines = _draw
        tui.get_live_term_size = lambda *_a, **_k: (cols, rows)
        tui.select = types.SimpleNamespace(select=self._select)

        outer = self

        class _Captured(tui.ConfigTuiController):  # type: ignore[misc, name-defined]
            def __init__(self, paths: Any) -> None:
                super().__init__(paths)
                outer.ctl = self

        tui.ConfigTuiController = _Captured

        argv = ["keystone-tty1-console", "--interval", "1.5", "--width", str(cols), "--height", str(rows)]
        if kiosk:
            argv.append("--kiosk")
        with mock.patch.object(sys, "argv", argv), mock.patch.object(sys, "stdin", _FakeStdin(slave)):
            with contextlib.redirect_stdout(io.StringIO() if stdout is None else stdout):
                self.case.assertEqual(tui.main(), 0)
        self.case.assertEqual(self._script, [], "main() stopped before the script was used up")
        return self.frames

    def run_once(self, cols: int, rows: int) -> list[str]:
        """main() with --once: prints one monitor frame and returns before any key is read."""
        self.tui.get_live_term_size = lambda *_a, **_k: (cols, rows)
        out = io.StringIO()
        argv = ["keystone-tty1-console", "--once", "--width", str(cols), "--height", str(rows)]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            self.case.assertEqual(self.tui.main(), 0)
        return [strip_ansi(ln) for ln in out.getvalue().splitlines()]

    def _select(self, rlist: list[int], _wlist: list[int], _xlist: list[int], _timeout: float | None = None) -> Any:
        ready = _REAL_SELECT(rlist, [], [], 0)[0]
        if ready:  # bytes still queued in the tty: typed ahead, or the rest of a long write
            return (ready, [], [])
        while self._script:
            step = self._script.pop(0)
            if callable(step):
                step()
                continue
            if isinstance(step, (int, float)):
                self.clock.now += float(step)
                return ([], [], [])
            os.write(self.master, step)
            ready = _REAL_SELECT(rlist, [], [], 2.0)[0]
            self.case.assertTrue(ready, "the pty did not deliver the keys")
            return (ready, [], [])
        self.signals.handlers[signal.SIGTERM](signal.SIGTERM, None)  # script done: stop the way systemd does
        return ([], [], [])

    def type_during_actions(self, data: bytes) -> None:
        """Keys the operator types while a blocking action runs (the action itself is a stub)."""
        self.exec_action.side_effect = lambda *_a, **_k: os.write(self.master, data)


class Tty1ConsoleReview2Tests(unittest.TestCase):
    # ------------------------------------------------------------------ S3-06: one key at a time
    def test_s3_06_key_splitting_keeps_sequences_whole(self) -> None:
        con = Console(self, setup_completed=True)
        split = con.tui.split_keys
        self.assertEqual(split("abc"), ["a", "b", "c"])
        self.assertEqual(split("34\r"), ["3", "4", "\r"])
        self.assertEqual(split("\r\r"), ["\r", "\r"])
        # Linux console F1 (ESC [ [ A), F10, SS3 arrow, Alt+Y and Shift+Tab (ESC TAB) each stay one token,
        # so none of them is read as a bare Esc followed by typed characters.
        for seq in ("\x1b[[A", "\x1b[21~", "\x1bOD", "\x1by", "\x1b\t", "\x1b[6~", "\x1b[A"):
            self.assertEqual(split(seq), [seq])
        self.assertEqual(split("\x1b[A\x1b[A\x1b"), ["\x1b[A", "\x1b[A", "\x1b"])
        self.assertEqual(split(""), [])

    def test_s3_06_utf8_split_across_two_reads_is_kept(self) -> None:
        con = Console(self, setup_completed=True)
        rfd, wfd = os.pipe()
        self.addCleanup(os.close, rfd)
        self.addCleanup(os.close, wfd)
        os.write(wfd, b"\xc3")
        self.assertEqual(con.tui.read_key_nonblocking(rfd), "")
        os.write(wfd, b"\xa9")
        self.assertEqual(con.tui.read_key_nonblocking(rfd), b"\xc3\xa9".decode("utf-8"))

    def test_s3_06_text_arriving_in_one_read_reaches_the_editor(self) -> None:
        con = Console(self, setup_completed=True)
        seen: dict[str, Any] = {}
        con.run_main(
            b"4",  # Configure (no PIN)
            b"2",  # tab 2.Network; the first row is the hostname
            ENTER,
            CTRL_U,
            b"abc",  # one write, as a paste or an IP-KVM sends it
            lambda: seen.update(buf=con.ctl.edit_buf),
            ENTER,
        )
        self.assertEqual(seen["buf"], "abc")
        self.assertEqual(con.ctl.draft.system_hostname, "abc")
        self.assertTrue(con.ctl.dirty)

    def test_s3_06_pin_typed_in_two_bursts_is_accepted(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        frames = con.run_main(b"4", b"25", b"80\r")
        self.assertIn("CONFIGURATION CENTER", frames[-1][0])
        self.assertEqual(len(con.termios.flushes), 1)  # after the reload_from_disk() behind the PIN

    def test_s3_06_burst_is_handled_before_the_next_slow_sample(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        con.gather.side_effect = lambda _sampler: setattr(con.clock, "now", con.clock.now + 2.7)  # both nvidia-smi timeouts
        marks: list[int] = []
        frames = con.run_main(
            b"4",
            lambda: marks.append(len(con.gather.calls)),
            b"2580\r",
            lambda: marks.append(len(con.gather.calls)),
        )
        self.assertIn("CONFIGURATION CENTER", frames[-1][0])
        self.assertEqual(marks[1], marks[0], "a telemetry sample ran between two keys of one burst")

    def test_s3_06_key_typed_during_an_action_is_discarded(self) -> None:
        con = Console(self, setup_completed=True)
        con.type_during_actions(b"2")  # "2" (Reboot) typed while the reload is still running
        seen: dict[str, Any] = {}
        con.run_main(
            b"1", b"y",
            7.0,  # the action's status line times out; a confirmation armed meanwhile would still be open
            lambda: seen.update(footer=con.frames[-1][-1]),
            b"y",
        )
        self.assertNotIn("CONFIRM", seen["footer"])
        self.assertIn("2/B: REBOOT", seen["footer"])
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertEqual(len(con.termios.flushes), 1)

    def test_s3_06_enter_presses_typed_during_an_action_open_nothing(self) -> None:
        con = Console(self, setup_completed=True)
        con.type_during_actions(b"\r\r4\r")
        frames = con.run_main(b"1", b"y", 7.0, 0.1)
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", frames[-1][0])  # still the monitor, not Configure
        self.assertNotIn("CONFIRM", frames[-1][-1])

    def test_s3_06_no_flush_after_telemetry_samples(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        frames = con.run_main(b"2", b"2", 2.0, b"5", 2.0, b"8", 2.0, b"0", 2.0, ENTER)
        self.assertGreaterEqual(len(con.gather.calls), 5)
        self.assertEqual(con.termios.flushes, [], "typing on the monitor was flushed although no action ran")
        self.assertIn("CONFIRM REBOOT", frames[-1][-1])  # every digit survived the samples in between
        self.assertEqual(con.actions_run(), [])

    def test_s3_06_flush_follows_configure_save_and_field_actions(self) -> None:
        con = Console(self, setup_completed=True)
        counts: list[int] = []

        def note() -> None:
            counts.append(len(con.termios.flushes))

        con.run_main(
            note,
            b"4",  # Configure: reload_from_disk()
            note,
            b"s",  # Save & Apply: save_and_reload_stack()
            note,
            b"6",  # tab 6.Models; the first row is "Refresh ... Status"
            ENTER,  # trigger_field_action()
            note,
            DOWN,  # moving around is not a blocking call
            note,
        )
        self.assertEqual(counts, [0, 1, 2, 3, 3])
        self.assertEqual(con.actions_run(), ["reload"])

    def test_s3_06_flush_follows_the_factory_reset(self) -> None:
        con = Console(self, setup_completed=True)
        reset = _Recorder(Path("/nonexistent/rollback.tar.zst"))
        con.tui.factory_reset_adoption_identity = reset  # stub: no identity file is touched
        con.type_during_actions(ENTER)  # Enter pressed again while the reload after the reset runs
        frames = con.run_main(
            b"4",
            b"7",  # tab 7.USB/Reset
            DOWN, DOWN, DOWN,  # "Factory-Reset Protect Adoption Identity"
            ENTER,  # opens its confirmation
            b"y",
            0.1,
        )
        self.assertEqual(len(reset.calls), 1)
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertFalse(con.ctl.confirm_reset_adoption, "the typed-ahead Enter re-opened the reset confirmation")
        self.assertIn("Protect adoption reset & reloaded", frames[-1][-1])
        self.assertEqual(len(con.termios.flushes), 3)  # Configure, the action row, the reset itself

    def test_s3_06_split_keys_open_no_way_out_of_the_kiosk(self) -> None:
        con = Console(self, setup_completed=True)
        # q, Ctrl+C, Ctrl+Z and Ctrl+\ in one burst, now handled one by one: the kiosk must keep running.
        frames = con.run_main(b"q\x03\x1a\x1cQ", lambda: None, b"4")
        self.assertIn("CONFIGURATION CENTER", frames[-1][0])
        self.assertEqual(con.actions_run(), [])
        self.assertEqual(con.run_priv.calls, [])

    def test_s3_06_discard_typeahead_without_a_tty(self) -> None:
        con = Console(self, setup_completed=True)
        pending = ["a", "b"]
        con.tui.discard_typeahead(-1, pending)  # stdin is not a tty: nothing to flush
        self.assertEqual(pending, [])
        self.assertEqual(con.termios.flushes, [])
        rfd, wfd = os.pipe()
        self.addCleanup(os.close, rfd)
        self.addCleanup(os.close, wfd)
        pending = ["x"]
        con.tui.discard_typeahead(rfd, pending)  # tcflush() on a pipe raises termios.error: ignored
        self.assertEqual(pending, [])

    # ------------------------------------------------------------------ KP-01: only Y confirms
    def test_kp_01_held_enter_does_not_confirm(self) -> None:
        con = Console(self, setup_completed=True)
        seen: dict[str, Any] = {}
        frames = con.run_main(
            ENTER,  # opens the confirmation for the highlighted action (Reload)
            ENTER,  # first auto-repeat of the same press
            ENTER,
            lambda: seen.update(calls=list(con.actions_run()), footer=con.frames[-1][-1]),
            b"y",
        )
        self.assertEqual(seen["calls"], [])
        self.assertIn("CONFIRM RELOAD ALL AI MODELS", seen["footer"])
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertIn("STUB RELOAD DONE", frames[-1][-1])

    def test_kp_01_enter_that_ends_pin_entry_does_not_confirm(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(
            b"2", b"2", b"5", b"8", b"0",
            ENTER,  # ends PIN entry and opens the Reboot confirmation
            ENTER,  # the same press, repeating
            lambda: seen.update(calls=list(con.actions_run()), footer=con.frames[-1][-1]),
            b"n",
            lambda: seen.update(after_n=con.frames[-1][-1]),
            b"3", b"2580", ENTER, b"Y",
        )
        self.assertEqual(seen["calls"], [])
        self.assertIn("CONFIRM REBOOT THIS APPLIANCE NOW", seen["footer"])
        self.assertNotIn("CONFIRM", seen["after_n"])
        self.assertEqual(con.actions_run(), ["shutdown"])

    def test_kp_01_prompt_names_only_y(self) -> None:
        con = Console(self, setup_completed=True)
        for cols in (80, 100, 120, 175):
            for idx in range(3):
                line = strip_ansi(con.tui.build_monitor_footer(cols, 0, idx, None, None, False)[-1])
                self.assertEqual(len(line), cols)
                self.assertTrue(line.rstrip().endswith("[Y] = Confirm   [N / Esc] = Cancel"), line)
                self.assertNotIn("Enter", line)
                if cols >= 120:  # wide screens keep the full description
                    self.assertIn(f"CONFIRM {con.tui.MONITOR_ACTIONS[idx][2]}?", line)
        narrow = [strip_ansi(con.tui.build_monitor_footer(80, 0, idx, None, None, False)[-1]).strip() for idx in range(3)]
        self.assertTrue(narrow[0].startswith("CONFIRM RELOAD MODELS?"), narrow[0])
        self.assertTrue(narrow[1].startswith("CONFIRM REBOOT THIS APPLIANCE NOW?"), narrow[1])
        self.assertTrue(narrow[2].startswith("CONFIRM SHUTDOWN?"), narrow[2])
        self.assertEqual([a[0] for a in con.tui.MONITOR_ACTIONS], ["reload", "reboot", "shutdown", "configure"])

    # ------------------------------------------------------------------ S3-01: wizard PIN
    def _set_wizard_pin(self, con: Console, ctl: Any, pin: str) -> None:
        field = next(f for f in ctl.fields_for_wizard(3) if f.key == "wiz_pin")
        self.assertFalse(con.tui.toggle_or_begin_edit(ctl, field))
        ctl.edit_buf = pin
        con.tui.commit_inline_edit(ctl)

    def test_s3_01_wizard_pin_is_not_reapplied_by_a_later_finish(self) -> None:
        con = Console(self, setup_completed=False)
        ctl = con.controller()
        self._set_wizard_pin(con, ctl, "1234")
        self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor")
        self.assertTrue(con.meta().pin_enabled)
        self.assertTrue(cfg_lib.verify_admin_pin(con.meta(), "1234"))

        # Later in the same uptime the admin changes the PIN in tab 8 ...
        self.assertIsNone(con.action(ctl, "act_set_pin"))
        ctl.edit_buf = "567890"
        con.tui.commit_inline_edit(ctl)
        self.assertTrue(cfg_lib.verify_admin_pin(con.meta(), "567890"))
        # ... and re-runs the wizard without touching its PIN field.
        self.assertEqual(con.action(ctl, "act_open_wizard"), "open_wizard")
        self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor")
        self.assertTrue(cfg_lib.verify_admin_pin(con.meta(), "567890"))
        self.assertFalse(cfg_lib.verify_admin_pin(con.meta(), "1234"))

        # A PIN removed in tab 8 stays removed after another wizard run.
        self.assertIsNone(con.action(ctl, "act_clear_pin"))
        self.assertEqual(con.action(ctl, "act_open_wizard"), "open_wizard")
        self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor")
        self.assertFalse(con.meta().pin_enabled)
        self.assertEqual(ctl.wizard_pin, "")

    def test_s3_01_open_wizard_forgets_a_pin_typed_earlier(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        self._set_wizard_pin(con, ctl, "1234")  # typed in a wizard run that was left with Esc
        self.assertEqual(con.action(ctl, "act_open_wizard"), "open_wizard")
        field = next(f for f in ctl.fields_for_wizard(3) if f.key == "wiz_pin")
        self.assertEqual(ctl.get_display_value(field), "(no PIN)")
        self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor")
        self.assertFalse(con.meta().pin_enabled)

    def test_s3_01_rejected_finish_writes_no_pin(self) -> None:
        con = Console(self, setup_completed=False)
        ctl = con.controller()
        self._set_wizard_pin(con, ctl, "1234")
        ctl.draft.network_mode = "static"
        ctl.draft.network_iface = "eth0"
        ctl.draft.static_ip_cidr = "not-an-address"
        ctl.draft.static_gateway = "192.168.50.1"
        self.assertIsNone(con.action(ctl, "act_finish_wizard"))
        self.assertIn("VALIDATION ERROR", ctl.banner[1])
        self.assertFalse(con.meta().pin_enabled)
        self.assertFalse(con.meta().setup_completed)
        self.assertEqual(con.exec_action.calls, [])
        self.assertEqual(con.apply_net.calls, [])
        self.assertEqual(con.busy, [])

        # The operator corrects the address and blanks the PIN field: no PIN may appear.
        ctl.draft.static_ip_cidr = "192.168.50.25/24"
        self._set_wizard_pin(con, ctl, "")
        self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor")
        self.assertFalse(con.meta().pin_enabled)
        self.assertTrue(con.meta().setup_completed)
        self.assertEqual(len(con.apply_net.calls), 1)
        self.assertEqual(con.actions_run(), ["reload"])

    def test_a_key_line_written_by_hand_stops_neither_a_save_nor_the_wizard(self) -> None:
        # Both check the draft against what .env holds: a key nobody retyped is not judged, in quotes or with a comment
        # behind it, and its line stays as it is.
        line = "KEYSTONE_VISION_API_KEY='abc123'  # the vision server\n"
        for finished in (True, False):
            con = Console(self, setup_completed=finished)
            env = con.paths.env_path
            kept = [ln for ln in env.read_text(encoding="utf-8").splitlines(True) if not ln.startswith("KEYSTONE_VISION_API_KEY=")]
            env.write_text("".join(kept) + line, encoding="utf-8")
            ctl = con.controller()
            ctl.draft.detect_fps = 3.0
            ctl.dirty = True

            def save() -> Any:
                if finished:
                    return con.tui.save_and_reload_stack(ctl, redraw_busy=con.busy.append)
                return con.action(ctl, "act_finish_wizard") == "exit_to_monitor"

            self.assertTrue(save(), ctl.banner)
            self.assertNotIn("VALIDATION ERROR", ctl.banner[1])
            self.assertIn(line, env.read_text(encoding="utf-8"))
            self.assertEqual(cfg_lib.load_all_settings(con.paths).detect_fps, 3.0)
            # Retyped with a blank in it, a key is refused as before, and nothing is written.
            ctl.draft.controller_api_key = "abc 123"
            ctl.draft.detect_fps = 4.0
            self.assertFalse(save())
            self.assertTrue(ctl.banner[1].startswith("VALIDATION ERROR: Protect API key must not contain"), ctl.banner)
            self.assertEqual(cfg_lib.load_all_settings(con.paths).detect_fps, 3.0)
            # An .env that cannot be read is no reason to pass a key unjudged: everything is judged as typed.
            env.write_bytes(env.read_bytes() + b"NOTE=caf\xe9\n")
            self.assertIsNone(con.tui.stored_env(con.paths))

    def test_s3_01_pin_is_on_disk_before_the_long_reload(self) -> None:
        con = Console(self, setup_completed=False)
        ctl = con.controller()
        self._set_wizard_pin(con, ctl, "1234")
        seen: list[bool] = []
        con.exec_action.side_effect = lambda *_a, **_k: seen.append(con.meta().pin_enabled)
        self.assertEqual(con.action(ctl, "act_finish_wizard"), "exit_to_monitor")
        self.assertEqual(seen, [True])

    def test_s3_01_pin_field_says_what_blank_means(self) -> None:
        con = Console(self, setup_completed=False)
        ctl = con.controller()
        field = next(f for f in ctl.fields_for_wizard(3) if f.key == "wiz_pin")
        self.assertIn("blank = keep", field.label)
        self.assertEqual(ctl.get_display_value(field), "(no PIN)")
        ctl.draft.pin_enabled = True
        self.assertEqual(ctl.get_display_value(field), "(unchanged, PIN is set)")
        ctl.wizard_pin = "1234"
        self.assertEqual(ctl.get_display_value(field), "****")

        ctl.wizard_pin = ""
        ctl.wizard_step = 3
        ctl.row_idx = 0
        for cols, rows in ((80, 25), (120, 34)):
            frame = [strip_ansi(ln) for ln in con.tui.render_wizard_frame(cols, rows, ctl)]
            row = next(ln for ln in frame if "Admin PIN" in ln)
            self.assertIn(field.label, row)  # not cut off, also on an 80-column screen
            self.assertIn("(unchanged, PIN is set)", row)
            self.assertIn(field.help_text, frame[-3])

    # ------------------------------------------------------------------ S3-02: a PIN guards the wizard
    def test_s3_02_unit_with_pin_starts_on_the_monitor_and_asks_for_it(self) -> None:
        con = Console(self, setup_completed=False, pin="2580")
        seen: dict[str, Any] = {}
        frames = con.run_main(
            b"4", b"0", b"0", b"0", b"0", ENTER,  # wrong PIN
            lambda: seen.update(wrong=con.frames[-1]),
            5.0,  # the "incorrect PIN" line times out
            b"4", b"2", b"5", b"8", b"0", ENTER,
            lambda: seen.update(wizard=con.frames[-1]),
            F10,  # finish the wizard with the PIN field left blank
            9.0,
        )
        first = frames[0]
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", first[0])
        self.assertIn("SETUP NOT FINISHED: press 4 or C and enter the admin PIN", first[2])
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", seen["wrong"][0])
        self.assertIn("INCORRECT ADMIN PIN", seen["wrong"][-1])
        self.assertIn("FIRST-BOOT SETUP WIZARD", seen["wizard"][0])
        self.assertIn("STEP 1/4", seen["wizard"][0])

        self.assertTrue(con.meta().setup_completed)
        self.assertTrue(cfg_lib.verify_admin_pin(con.meta(), "2580"))  # blank PIN field = keep current
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", frames[-1][0])
        self.assertNotIn("SETUP NOT FINISHED", "\n".join(frames[-1]))

    def test_s3_02_unit_without_pin_still_opens_the_wizard_at_start(self) -> None:
        con = Console(self, setup_completed=False)
        frames = con.run_main(0.1)
        self.assertIn("FIRST-BOOT SETUP WIZARD", frames[0][0])

    def test_s3_02_configured_unit_goes_to_the_tabs(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        frames = con.run_main(b"4", b"2580", ENTER)
        self.assertNotIn("SETUP NOT FINISHED", "\n".join(frames[0]))
        self.assertIn("CONFIGURATION CENTER", frames[-1][0])

    def test_s3_02_open_configure_picks_wizard_until_setup_is_done(self) -> None:
        con = Console(self, setup_completed=False, pin="2580")
        ctl = con.controller()
        ctl.wizard_step = 2
        ctl.row_idx = 4
        ctl.wizard_pin = "9999"
        self.assertEqual(con.tui.open_configure(ctl), "wizard")
        self.assertEqual((ctl.wizard_step, ctl.row_idx, ctl.wizard_pin), (0, 0, ""))

        done = Console(self, setup_completed=True)
        self.assertEqual(done.tui.open_configure(done.controller()), "config")

    def test_s3_02_once_frame_shows_the_standing_line(self) -> None:
        pending = Console(self, setup_completed=False, pin="2580").run_once(100, 30)
        self.assertEqual([len(ln) for ln in pending], [100] * 30)
        self.assertIn("SETUP NOT FINISHED: press 4 or C and enter the admin PIN", pending[2])
        done = Console(self, setup_completed=True, pin="2580").run_once(100, 30)
        self.assertEqual([len(ln) for ln in done], [100] * 30)
        self.assertNotIn("SETUP NOT FINISHED", "\n".join(done))

    def test_s3_02_standing_line_keeps_the_frame_size(self) -> None:
        con = Console(self, setup_completed=False, pin="2580")
        tui = con.tui
        snap = con.gather.result
        for cols, rows in ((80, 25), (100, 37), (120, 34), (175, 45)):
            for pin_locked, text in ((True, "and enter the admin PIN"), (False, "to open the setup wizard")):
                frame = tui.render_monitor_frame(
                    cols, rows, "stub-cpu", 8, snap, 0, 3, None, None, None, "", pin_locked, setup_pending=True
                )
                self.assertEqual(len(frame), rows)
                for ln in frame:
                    self.assertEqual(len(strip_ansi(ln)), cols)
                self.assertIn(f"SETUP NOT FINISHED: press 4 or C {text}", strip_ansi(frame[2]))
            plain = tui.render_monitor_frame(cols, rows, "stub-cpu", 8, snap, 0, 3, None, None, None, "", True)
            self.assertEqual(len(plain), rows)
            self.assertNotIn("SETUP NOT FINISHED", strip_ansi("\n".join(plain)))

    # ------------------------------------------------------------------ S3-10: saved 192.168.1.1 stays
    def test_s3_10_saved_console_address_is_not_replaced_by_the_gateway(self) -> None:
        con = Console(self, setup_completed=True, controller_ip="192.168.1.1")
        ctl = con.controller()  # default route in this harness: via 192.168.10.1
        self.assertEqual(ctl.draft.controller_ip, "192.168.1.1")
        self.assertFalse(ctl.dirty)

        first_boot = Console(self, setup_completed=False, controller_ip="192.168.1.1")
        self.assertEqual(first_boot.controller().draft.controller_ip, "192.168.10.1")  # pre-fill kept

    # ------------------------------------------------------------------ S3-11: autoconfig vs. unsaved edits
    def test_s3_11_autoconfig_refuses_to_drop_unsaved_edits(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        ctl.draft.gpu_pin_mode = "manual"
        ctl.draft.detect_fps = 5.0
        ctl.dirty = True
        self.assertIsNone(con.action(ctl, "act_run_autoconfig"))
        self.assertEqual(con.run_priv.calls, [])
        self.assertEqual((ctl.draft.gpu_pin_mode, ctl.draft.detect_fps, ctl.dirty), ("manual", 5.0, True))
        self.assertIn("Save (S)", ctl.banner[1])
        self.assertEqual(con.busy, [])

        ctl.reload_from_disk()  # edits discarded by the operator: now the helper runs, as before
        self.assertIsNone(con.action(ctl, "act_run_autoconfig"))
        self.assertEqual(len(con.run_priv.calls), 1)
        (argv,), kwargs = con.run_priv.calls[0]
        self.assertEqual(argv[0], sys.executable)
        self.assertIn(Path(argv[1]).name, {"keystone-gpu-autoconfig", "gpu-autoconfig.py"})
        self.assertEqual(argv[2:], ["--keystone-dir", str(con.paths.keystone_dir)])
        self.assertEqual(kwargs, {"timeout": 30})

    # ------------------------------------------------------------------ S3-14: timeouts keep their output
    def test_s3_14_timeout_keeps_the_partial_output(self) -> None:
        con = Console(self, setup_completed=True)

        def _expire(out: Any, err: Any) -> Any:
            def _run(argv: list[str], **kwargs: Any) -> Any:
                raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output=out, stderr=err)

            return _run

        # The real run_privileged(), with the module's subprocess.run replaced: nothing is executed.
        con.sp.canned = _expire(b"[OK] stage one\n==> stage two ...\n", b"warning: slow link\n")
        res = con.real_run_privileged(["/nonexistent/helper", "--flag"], timeout=5)
        self.assertEqual(res.returncode, 124)
        self.assertEqual(res.stdout, "[OK] stage one\n==> stage two ...\n")
        self.assertEqual(res.stderr, "warning: slow link\ntimed out after 5s")

        con.sp.canned = _expire(None, None)
        res = con.real_run_privileged(["/nonexistent/helper"], timeout=7)
        self.assertEqual((res.returncode, res.stdout, res.stderr), (124, "", "timed out after 7s"))

        con.sp.canned = _expire("text out", "")
        res = con.real_run_privileged(["/nonexistent/helper"], timeout=9)
        self.assertEqual((res.returncode, res.stdout, res.stderr), (124, "text out", "timed out after 9s"))

        con.sp.canned = _expire(b"\xff\xfe broken", None)
        self.assertIn("broken", con.real_run_privileged(["/nonexistent/helper"], timeout=1).stdout)

        sudo = [] if os.geteuid() == 0 else ["/usr/bin/sudo", "-n"]
        self.assertEqual(con.sp.calls[0], [*sudo, "/nonexistent/helper", "--flag"])
        self.assertEqual(con.sp.calls[1:], [[*sudo, "/nonexistent/helper"]] * 3)

    def test_s3_14_model_actions_keep_their_commands_and_get_an_hour(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        kdir = str(con.paths.keystone_dir)
        expected = {
            "act_prefetch_onnx": ["--onnx-only"],
            "act_prefetch_whisper": ["--whisper-only", "--include-turbo"],  # the Whisper stage alone, no ONNX job first
            "act_pull_qwen9b": ["--ollama-model", "qwen3.5:9b"],
            "act_pull_qwen4b": ["--ollama-model", "qwen3.5:4b"],
        }
        for key, extra in expected.items():
            con.run_priv.calls.clear()
            con.busy.clear()
            self.assertIsNone(con.action(ctl, key))
            self.assertEqual(len(con.run_priv.calls), 1)
            (argv,), kwargs = con.run_priv.calls[0]
            self.assertEqual(argv[0], sys.executable)
            self.assertIn(Path(argv[1]).name, {"keystone-prefetch-models", "prefetch-models.py"})
            self.assertEqual(argv[2:], ["--keystone-dir", kdir, *extra])
            self.assertEqual(kwargs, {"timeout": 3600})
            self.assertEqual(len(con.busy), 1)
            self.assertIn("UP TO 60 MIN", con.busy[0][:70])  # readable on an 80-column screen too
            ctl.modal_title = ""
        self.assertEqual(con.tui.MODEL_ACTION_TIMEOUT_S, 3600)
        # prefetch-models.py gives each Whisper model 3300 s (WHISPER_DOWNLOAD_TIMEOUT_S); the console must wait longer.
        self.assertGreater(con.tui.MODEL_ACTION_TIMEOUT_S, 3300)

    def test_s3_14_viewer_shows_how_far_a_timed_out_download_got(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()

        def _expire(argv: list[str], **kwargs: Any) -> Any:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output=b"[OK] Whisper model cached: large-v3\n", stderr=b"")

        # The real run_privileged() again, on the fake subprocess: the helper is not started.
        con.sp.canned = _expire
        con.tui.run_privileged = con.real_run_privileged
        try:
            self.assertIsNone(con.action(ctl, "act_prefetch_whisper"))
        finally:
            con.tui.run_privileged = con.run_priv
        self.assertEqual(len(con.sp.calls), 1)
        self.assertIn("exit=124", ctl.modal_title)
        self.assertEqual(ctl.modal_lines[0], "[OK] Whisper model cached: large-v3")
        self.assertTrue(ctl.modal_lines[-1].startswith("timed out after "), ctl.modal_lines)

    def test_s3_14_autoconfig_reports_the_failure_not_the_last_stdout_line(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(
            argv, 124, "refreshing CDI spec\n", "timed out after 30s"
        )
        self.assertIsNone(con.action(ctl, "act_run_autoconfig"))
        self.assertEqual(ctl.banner, (con.tui.BG_DANGER, "timed out after 30s"))

        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(argv, 0, "mode=dual\nwrote .env\n", "")
        self.assertIsNone(con.action(ctl, "act_run_autoconfig"))
        self.assertEqual(ctl.banner, (con.tui.BG_OK, "wrote .env"))

    # ------------------------------------------------------------------ S3-16: narrow screens, long values
    def test_s3_16_narrow_screens_still_name_save_and_exit(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        for cols in (80, 100, 119):
            for dirty in (False, True):
                ctl.dirty = dirty
                ctl.banner = None
                frame = [strip_ansi(ln) for ln in con.tui.render_config_frame(cols, 25, ctl)]
                self.assertEqual([len(ln) for ln in frame], [cols] * 25)
                header, legend = frame[0], frame[-1]
                for line in (header, legend):
                    self.assertIn("Save", line)
                    self.assertIn("Esc", line)
                    self.assertNotIn("~", line)
                self.assertEqual("[UNSAVED EDITS]" in header, dirty)
            ctl.dirty = False
            ctl.wizard_step = 0
            wizard = [strip_ansi(ln) for ln in con.tui.render_wizard_frame(cols, 25, ctl)]
            self.assertEqual([len(ln) for ln in wizard], [cols] * 25)
            if cols < 112:
                self.assertIn("F10:Finish & Start", wizard[-1])
            self.assertIn("F10", wizard[-1])
            self.assertNotIn("~", wizard[-1])

        ctl.dirty = True  # wide screens keep the full texts
        wide = [strip_ansi(ln) for ln in con.tui.render_config_frame(120, 34, ctl)]
        self.assertIn("Arrows: Navigate  Enter: Edit/Run  S: Save & Apply  Esc: Monitor", wide[0])
        self.assertIn("[S / F10] Save & Apply   [Esc] Live Monitor", wide[-1])

    def test_s3_16_editor_shows_the_end_of_the_value_and_a_counter(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        value = "; ".join(f"PLATE{n:03d}=Vehicle number {n}" for n in range(4))
        self.assertGreater(len(value), 90)

        ctl.tab_idx = 3
        ctl.edit_field = next(f for f in ctl.fields_for_tab(3) if f.key == "vehicles_spec")
        ctl.edit_buf = value
        for cols in (80, 100, 160):
            last = strip_ansi(con.tui.render_config_frame(cols, 25, ctl)[-1])
            self.assertEqual(len(last), cols)
            self.assertIn(f"({len(value)}/512): ", last)
            self.assertIn(value[-20:] + "_", last)  # the end being typed, with the cursor
            if cols < 160:
                self.assertIn("_  [Esc]=Cancel", last)  # the cursor, then the key that leaves the editor
                self.assertIn("): <", last)  # marks that the start is off screen
            else:
                self.assertIn(value[-80:] + "_  [Esc]=Cancel", last)  # most of it, and the key that leaves

        ctl.wizard_step = 0
        ctl.edit_field = ctl.fields_for_wizard(0)[0]
        last = strip_ansi(con.tui.render_wizard_frame(80, 25, ctl)[-1])
        self.assertEqual(len(last), 80)
        self.assertIn(f"({len(value)}/512): ", last)
        self.assertIn(value[-20:] + "_", last)

        ctl.edit_buf = "short"  # a value that fits is shown whole, with the key hints
        last = strip_ansi(con.tui.render_wizard_frame(80, 25, ctl)[-1])
        self.assertIn("(5/512): short_   [Enter]=OK  [Esc]=Cancel", last)

        ctl.edit_field = next(f for f in ctl.fields_for_tab(0) if f.key == "controller_api_key")
        ctl.edit_buf = "sk-" + "a" * 150
        last = strip_ansi(con.tui.render_config_frame(80, 25, ctl)[-1])
        self.assertIn("(153/512): ", last)
        self.assertNotIn("a", last.split("): ", 1)[1].split("_", 1)[0])  # still masked
        self.assertIn("***_", last)

    def test_s3_16_cursor_stays_on_an_80_column_screen_for_every_field(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        fields = [f for tab in range(len(con.tui.CONFIG_TABS)) for f in ctl.fields_for_tab(tab)]
        fields += [f for step in range(4) for f in ctl.fields_for_wizard(step)]
        fields.append(con.tui.MenuField("__new_pin__", "New 4-8 Digit Admin PIN", "secret"))
        editable = [f for f in fields if f.kind in {"text", "float", "int", "secret"}]
        self.assertGreater(len(editable), 20)
        ctl.edit_buf = "v" * 200
        for f in editable:
            line = con.tui.edit_prompt(ctl, f, 80, "   [Enter]=OK  [Esc]=Cancel  [Ctrl+U]=Clear ")
            self.assertLessEqual(len(line), 80, f.label)
            self.assertIn("_  [Esc]=Cancel", line, f.label)
            self.assertIn("(200/512): <", line)

    def test_s3_16_editor_accepts_512_characters(self) -> None:
        con = Console(self, setup_completed=True)
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"2", ENTER, CTRL_U,
            b"x" * 600,  # one paste
            lambda: seen.update(buf=con.ctl.edit_buf, bar=con.frames[-1][-1]),
        )
        self.assertEqual(seen["buf"], "x" * 512)
        self.assertIn("(512/512): ", seen["bar"])
        self.assertEqual(con.tui.EDIT_MAX_CHARS, 512)

    # ------------------------------------------------------------------ S3-17: reload result on the monitor
    def test_s3_17_wizard_finish_shows_a_failed_reload_on_the_monitor(self) -> None:
        con = Console(self, setup_completed=False)
        con.exec_action.result = (con.tui.BG_DANGER, "RELOAD ERROR: boom")
        seen: dict[str, Any] = {}
        frames = con.run_main(F10, lambda: seen.update(after=con.frames[-1]), 9.0)
        self.assertTrue(con.meta().setup_completed)
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", seen["after"][0])
        self.assertIn("SAVED & APPLIED: RELOAD ERROR: boom", seen["after"][-1])
        self.assertNotIn("RELOAD ERROR", frames[-1][-1])  # the line goes away again
        self.assertEqual(len(con.termios.flushes), 1)  # S3-06: after the finish
        self.assertIn("1/R: RELOAD MODELS", frames[-1][-1])

    def test_s3_17_wizard_finish_row_shows_the_reload_result_too(self) -> None:
        con = Console(self, setup_completed=False)
        con.exec_action.result = (con.tui.BG_DANGER, "RELOAD ERROR: boom")
        frames = con.run_main(b"\x1b[6~", b"\x1b[6~", b"\x1b[6~", DOWN, DOWN, ENTER)  # step 4, last row, Enter
        self.assertTrue(con.meta().setup_completed)
        self.assertIn("SAVED & APPLIED: RELOAD ERROR: boom", frames[-1][-1])

    def test_s3_17_save_from_the_discard_prompt_shows_the_reload_result(self) -> None:
        con = Console(self, setup_completed=True)
        frames = con.run_main(
            b"4", DOWN, DOWN, DOWN, b" ",  # toggle "Virtual AI Key": unsaved edit
            ESC,  # discard prompt
            b"s",  # Save & Apply from there
        )
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", frames[-1][0])
        self.assertIn("SAVED & APPLIED: STUB RELOAD DONE", frames[-1][-1])
        self.assertEqual(len(con.termios.flushes), 2)  # S3-06: after Configure and after the save

    # ------------------------------------------------------------------ S5-03 (C2): Whisper precision
    def test_s5_03_whisper_precision_offers_auto(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        field = next(f for f in ctl.fields_for_tab(4) if f.key == "whisper_compute_type")
        self.assertEqual(field.choices, ("auto", "float16", "int8_float16"))
        self.assertEqual(field.help_text, "auto = float16 on a dedicated >=11GB or any >=15GB GPU, else int8_float16")
        ctl.tab_idx = 4
        ctl.row_idx = ctl.fields_for_tab(4).index(field)
        tip = strip_ansi(con.tui.render_config_frame(80, 25, ctl)[-3])
        self.assertIn(field.help_text, tip)  # fits an 80-column screen

        ctl.draft.whisper_compute_type = "int8_float16"
        seen = []
        for _ in range(3):
            con.tui.toggle_or_begin_edit(ctl, field)
            seen.append(ctl.draft.whisper_compute_type)
        self.assertEqual(seen, ["auto", "float16", "int8_float16"])

    def test_s5_03_wizard_presets_pin_only_the_named_profiles(self) -> None:
        con = Console(self, setup_completed=False)
        ctl = con.controller()
        for gpus in ([], [{"vram_total": 8188.0}], [{"vram_total": 12227.0}, {"vram_total": 8188.0}], [{"vram_total": 24000.0}]):
            ctl.cached_gpus = gpus
            ctl.apply_wizard_preset("max_vlm")
            self.assertEqual(ctl.draft.whisper_compute_type, "float16")
            ctl.apply_wizard_preset("lean_8gb")
            self.assertEqual(ctl.draft.whisper_compute_type, "int8_float16")
            ctl.apply_wizard_preset("auto")
            self.assertEqual(ctl.draft.whisper_compute_type, "auto")
        self.assertEqual(ctl.draft.vision_provider, "ollama")  # the auto preset still picks the VLM by GPU size
        ctl.cached_gpus = []
        ctl.apply_wizard_preset("auto")
        self.assertEqual(ctl.draft.vision_provider, "disabled")

    # ------------------------------------------------------------------ CL-01 / KP-02: texts
    def test_cl_01_ssh_toggle_says_it_needs_an_active_firewall(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        fields = ctl.fields_for_tab(1)
        field = next(f for f in fields if f.key == "ssh_enabled")
        self.assertIn("takes effect only while ufw is active", field.help_text)
        ctl.tab_idx = 1
        ctl.row_idx = fields.index(field)
        tip = strip_ansi(con.tui.render_config_frame(80, 25, ctl)[-3])
        self.assertIn(field.help_text, tip)

    def test_kp_02_console_states_no_hold_range_above_two_seconds(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        fields = [f for tab in range(len(con.tui.CONFIG_TABS)) for f in ctl.fields_for_tab(tab)]
        fields += [f for step in range(4) for f in ctl.fields_for_wizard(step)]
        hold = [f for f in fields if f.key == "powerbtn_hold_seconds"]
        self.assertEqual(len(hold), 2)
        for f in hold:
            self.assertNotIn("3.5", f.label + f.help_text)

    # ================================================================== second round: the checker's items
    # ------------------------------------------------------------------ S3-06: two pieces no test held
    def test_s3_06_flush_follows_the_wizard_finish_row(self) -> None:
        con = Console(self, setup_completed=False)
        con.type_during_actions(b"\r")
        seen: dict[str, Any] = {}
        con.run_main(
            b"\x1b[6~", b"\x1b[6~", b"\x1b[6~", DOWN, DOWN, ENTER,  # step 4, the finish row
            9.0,  # the status line carried over from the wizard has timed out
            lambda: seen.update(footer=con.frames[-1][-1]),
            b"y",  # would confirm a Reload that the typed-ahead Enter armed
        )
        self.assertNotIn("CONFIRM", seen["footer"])
        self.assertEqual(con.actions_run(), ["reload"])
        self.assertEqual(len(con.termios.flushes), 1)

    def test_s3_06_burst_is_not_cut_at_a_read_boundary(self) -> None:
        # 12 Right arrows are 36 bytes: a 32-byte read cuts the 11th sequence and its "C" is the Configure key.
        con = Console(self, setup_completed=True)
        con.run_main(b"\x1b[C" * 12, 0.1)
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", con.frames[-1][0])

    # ------------------------------------------------------------------ S3-02: Esc locks the wizard again
    def test_s3_02_configure_without_pin_opens_the_wizard_while_setup_is_unfinished(self) -> None:
        # The PIN is removed (keystone-config-ctl pin --clear) while the unfinished unit shows the monitor.
        con = Console(self, setup_completed=False, pin="2580")

        def clear_pin() -> None:
            meta = con.meta()
            cfg_lib.clear_admin_pin(meta)
            cfg_lib.save_appliance_meta(con.paths, meta)

        con.run_main(clear_pin, 0.1, b"4")
        self.assertIn("SETUP WIZARD", con.frames[-1][0])

    def test_s3_02_standing_line_stays_while_an_action_runs(self) -> None:
        con = Console(self, setup_completed=False, pin="2580")
        seen: dict[str, Any] = {}
        con.exec_action.side_effect = lambda *_a, **_k: seen.update(line=con.frames[-1][2], foot=con.frames[-1][-1])
        con.run_main(b"1", b"y")  # Reload needs no PIN
        self.assertIn("EXECUTING", seen["foot"])
        self.assertIn("SETUP NOT FINISHED", seen["line"])

    def test_x1_s3_02_esc_locks_the_wizard_again_on_a_pin_guarded_unfinished_unit(self) -> None:
        con = Console(self, setup_completed=False, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"2580", ENTER,
            lambda: seen.update(wizard=con.frames[-1][0]),
            ESC,
            lambda: seen.update(after_esc=con.frames[-1][0], line=con.frames[-1][2]),
            b"4",
            lambda: seen.update(prompt=con.frames[-1][-1]),
            F10,  # must not reach the wizard's finish: the console is on the monitor, behind the PIN prompt
        )
        self.assertIn("SETUP WIZARD", seen["wizard"])
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", seen["after_esc"], "Esc did not leave the wizard: it stays open without the PIN")
        self.assertIn("SETUP NOT FINISHED", seen["line"])
        self.assertIn("ENTER ADMIN PIN", seen["prompt"])
        self.assertFalse(con.meta().setup_completed)
        self.assertEqual(con.actions_run(), [])
        self.assertTrue(cfg_lib.verify_admin_pin(con.meta(), "2580"))

    def test_x1b_first_boot_without_pin_still_cannot_leave_the_wizard(self) -> None:
        con = Console(self, setup_completed=False)
        con.run_main(ESC, ESC, 0.1)
        self.assertIn("SETUP WIZARD", con.frames[-1][0])

    def test_x1c_configured_unit_still_leaves_a_rerun_wizard_with_esc(self) -> None:
        con = Console(self, setup_completed=True)
        seen: dict[str, Any] = {}
        # The last row of tab 8 re-runs the wizard.
        con.run_main(b"4", b"8", b"\x1b[A", ENTER, lambda: seen.update(wizard=con.frames[-1][0]), ESC, 0.1)
        self.assertIn("SETUP WIZARD", seen["wizard"])
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", con.frames[-1][0])

    def test_x1d_esc_in_the_wizard_asks_before_entries_are_dropped(self) -> None:
        # Configure reads the settings again, so what was entered in the wizard would be gone without a word.
        for setup_completed, pin, to_wizard in (
            (False, "2580", (b"4", b"2580", ENTER)),
            (True, "", (b"4", b"8", b"\x1b[A", ENTER)),
        ):
            con = Console(self, setup_completed=setup_completed, pin=pin)
            seen: dict[str, Any] = {}
            con.run_main(
                *to_wizard,
                lambda: setattr(con.ctl, "dirty", True),  # an entry that is not saved
                ESC,
                lambda: seen.update(asked=con.frames[-1][-1], head=con.frames[-1][0]),
                b"s",  # not offered here: the wizard saves with F10, which also sets the PIN and the firewall
                lambda: seen.update(after_s=con.frames[-1][-1]),
                b"n",
                lambda: seen.update(stayed=con.frames[-1], unsaved=con.ctl.dirty),
                ESC, b"y", 0.1,
            )
            self.assertIn("SETUP WIZARD", seen["head"])
            self.assertIn("DISCARD UNSAVED CHANGES AND RETURN TO MONITOR?  [Y]=Discard  [N/Esc]=Stay", seen["asked"])
            self.assertEqual(seen["after_s"], seen["asked"])
            self.assertIn("SETUP WIZARD", seen["stayed"][0])
            self.assertNotIn("DISCARD", seen["stayed"][-1])
            self.assertTrue(seen["unsaved"])
            self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", con.frames[-1][0])
            self.assertEqual(con.actions_run(), [])
            self.assertEqual(con.meta().setup_completed, setup_completed)

    def test_x1e_esc_in_the_wizard_asks_before_a_typed_pin_is_dropped(self) -> None:
        # The new PIN of step 4 is no field of the draft and does not make it dirty; it is an entry all the same.
        right = b"\x1b[C"
        con = Console(self, setup_completed=False, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"2580", ENTER, right, right, right, ENTER, b"13571357", ENTER,
            lambda: seen.update(dirty=con.ctl.dirty),
            ESC, lambda: seen.update(head=con.frames[-1][0], foot=con.frames[-1][-1]),
            b"n", lambda: seen.update(pin=con.ctl.wizard_pin, back=con.frames[-1]),
            ESC, b"y", 0.1,
        )
        self.assertIn("FIRST-BOOT SETUP WIZARD", seen["head"])
        self.assertIn("DISCARD UNSAVED CHANGES AND RETURN TO MONITOR?  [Y]=Discard  [N/Esc]=Stay", seen["foot"])
        self.assertEqual(seen["pin"], "13571357", "N keeps what was typed")
        self.assertIn("FIRST-BOOT SETUP WIZARD", seen["back"][0])
        self.assertNotIn("DISCARD", seen["back"][-1])
        self.assertFalse(seen["dirty"], "the untouched network fields still follow a late DHCP answer")
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", con.frames[-1][0], "Y leaves")
        self.assertTrue(cfg_lib.verify_admin_pin(con.meta(), "2580"), "the PIN that was never saved is not the PIN")
        self.assertEqual(con.ctl.wizard_pin, "", "Y drops the typed PIN: on the tabs it would count as an unsaved edit")

    # ------------------------------------------------------------------ a status line must not hide a prompt
    def test_x2_prompt_is_visible_right_after_a_wizard_finish(self) -> None:
        con = Console(self, setup_completed=False)
        seen: dict[str, Any] = {}
        con.run_main(F10, lambda: seen.update(status=con.frames[-1][-1]), b"2", lambda: seen.update(footer=con.frames[-1][-1]), b"n")
        self.assertIn("SAVED & APPLIED", seen["status"])  # S3-17 itself still works
        self.assertIn("CONFIRM", seen["footer"], "a confirmation is armed but the footer still shows the status line")
        self.assertIn("[Y] = Confirm   [N / Esc] = Cancel", seen["footer"])
        self.assertEqual(con.actions_run(), ["reload"])

    def test_x2b_pin_prompt_is_visible_right_after_save_from_the_discard_prompt(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"2580", ENTER,  # Configure
            lambda: setattr(con.ctl, "dirty", True),  # an unsaved edit
            lambda: seen.update(dirty=con.ctl.dirty),
            ESC, b"s",  # discard prompt -> Save & Apply -> monitor with the status line
            lambda: seen.update(status=con.frames[-1][-1], head=con.frames[-1][0]),
            b"4",
            lambda: seen.update(footer=con.frames[-1][-1]),
            ESC,
        )
        self.assertTrue(seen["dirty"])
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", seen["head"])
        self.assertIn("SAVED & APPLIED", seen["status"])
        self.assertIn("ENTER ADMIN PIN", seen["footer"], "the PIN prompt is open but the footer still shows the status line")

    def test_x3_prompt_is_visible_right_after_a_wrong_pin(self) -> None:
        # The same ordering was in the baseline: INCORRECT ADMIN PIN stays for 4 s.
        con = Console(self, setup_completed=True, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(b"4", b"1111", ENTER, lambda: seen.update(status=con.frames[-1][-1]), b"4", lambda: seen.update(footer=con.frames[-1][-1]), ESC)
        self.assertIn("INCORRECT ADMIN PIN", seen["status"])
        self.assertIn("ENTER ADMIN PIN", seen["footer"])

    def test_kp_03_prompt_is_visible_right_after_an_action_result(self) -> None:
        # tty1 half of KP-03: the 6 s result line of an action is on screen when the next key arrives.
        con = Console(self, setup_completed=True)
        seen: dict[str, Any] = {}
        con.run_main(
            b"1", b"y",
            lambda: seen.update(status=con.frames[-1][-1]),
            ENTER,  # pressed to dismiss the result line: opens the prompt for the highlighted action
            lambda: seen.update(first=con.frames[-1][-1]),
            ENTER,  # does not answer it (KP-01)
            lambda: seen.update(calls=list(con.actions_run())),
            b"n", b"2",
            lambda: seen.update(second=con.frames[-1][-1]),
            b"n",
        )
        self.assertIn("STUB RELOAD DONE", seen["status"])
        self.assertIn("CONFIRM RELOAD ALL AI MODELS", seen["first"], "Reload is armed but the footer still shows the result line")
        self.assertEqual(seen["calls"], ["reload"])
        self.assertIn("CONFIRM REBOOT THIS APPLIANCE NOW", seen["second"])
        self.assertEqual(con.actions_run(), ["reload"])

    # ------------------------------------------------------------------ S3-14: the autoconfig message
    def test_x4_failed_autoconfig_without_output_does_not_read_complete(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        con.run_priv.result = subprocess.CompletedProcess([], 3, "", "")
        self.assertIsNone(con.action(ctl, "act_run_autoconfig"))
        style, text = ctl.banner
        self.assertEqual(style, con.tui.BG_DANGER)
        self.assertNotIn("complete", text)
        self.assertIn("exit 3", text)

        con.run_priv.result = subprocess.CompletedProcess([], 0, "", "")  # a silent success keeps its wording
        self.assertIsNone(con.action(ctl, "act_run_autoconfig"))
        self.assertEqual(ctl.banner, (con.tui.BG_OK, "gpu-autoconfig complete"))

    # ------------------------------------------------------------------ a burst cannot answer its own prompt
    def test_x5_text_burst_on_the_monitor_cannot_answer_a_prompt_it_opened(self) -> None:
        # One read holding a hot key and, later in it, a "y": pasted or injected text, or keys typed blind
        # while the telemetry sample blocks. The baseline ignored such a read as one unknown key.
        for burst in (b"sy", b"by", b"ry", b"system ready", b"library", b"\ry", b" y", b"3y"):
            con = Console(self, setup_completed=True)
            seen: dict[str, Any] = {}
            con.run_main(burst, lambda: seen.update(footer=con.frames[-1][-1]), 0.1)
            self.assertEqual(con.actions_run(), [], f"{burst!r} ran an action without a prompt anyone could read")
            self.assertIn("CONFIRM", seen["footer"], burst)  # the prompt is up and waits for a key typed after it

    def test_x5b_burst_after_the_pin_cannot_confirm_either(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(b"2" b"2580" b"\r" b"y", lambda: seen.update(footer=con.frames[-1][-1]), 0.1)
        self.assertEqual(con.actions_run(), [])
        self.assertIn("CONFIRM REBOOT", seen["footer"])

    def test_x5c_keys_typed_after_the_prompt_still_work(self) -> None:
        con = Console(self, setup_completed=True)
        con.run_main(b"3", b"y")
        self.assertEqual(con.actions_run(), ["shutdown"])
        con = Console(self, setup_completed=True, pin="2580")
        con.run_main(b"2" b"2580" b"\r", b"Y")  # the PIN itself may arrive in one burst (S3-06)
        self.assertEqual(con.actions_run(), ["reboot"])
        con = Console(self, setup_completed=True, pin="2580")
        con.run_main(b"4" b"2580" b"\r", 0.1)  # Configure behind the PIN, all in one read
        self.assertIn("CONFIGURATION CENTER", con.frames[-1][0])

    # ------------------------------------------------------------------ Models tab: missing rows first
    def test_models_tab_lists_every_missing_row(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        # The status table of prefetch-models.py --status-json: 14 ONNX rows, two Whisper rows, one Ollama row.
        names = [
            "Object Det (D-FINE-X FP16)", "Object Det (YOLOX-X 99M)", "Package Det (D-FINE-X Obj365)",
            "Face Det (SCRFD-10G)", "Face Rec (ArcFace R50)", "Face Enhance (GFPGAN v1.4)",
            "Plate 4x SR (RealESRGAN x4v3)", "Plate Det (YOLOX-S ALPR)", "Plate OCR (CCT-S v2)",
            "CLIP Text (ViT-L/14 FP16)", "CLIP Vision (ViT-L/14 FP16)", "CLIP Tokenizer",
            "Speech VAD (Silero v6)", "Audio Alarms (Google YAMNet)",
            "Whisper Large-v3 (1.55B)", "Whisper Large-v3-Turbo (809M)", "Ollama VLM Cache",
        ]
        missing = [names[i] for i in (9, 10, 11, 12, 13, 15)]  # all beyond the rows an 80x25 screen lists
        ctl.cached_models = [
            {"name": n, "ready": n not in missing, "size_mb": 0.0 if n in missing else 42.5} for n in names
        ]
        ctl.tab_idx = 5
        self.assertEqual(con.tui.CONFIG_TABS[5][0], "models")

        def listed(frame: list[str]) -> list[tuple[str, str]]:
            rows = [ln.strip() for ln in frame if ln.lstrip().startswith(("[MISSING]", "[READY  ]"))]
            return [(ln[1:8].strip(), next(n for n in names if f"] {n} " in ln)) for ln in rows]

        for cols, rows in ((80, 25), (100, 37), (120, 34), (175, 45)):
            frame = [strip_ansi(ln) for ln in con.tui.render_config_frame(cols, rows, ctl)]
            self.assertEqual([len(ln) for ln in frame], [cols] * rows, (cols, rows))
            self.assertIn("Model Cache: 11/17 verified", frame[3])
            shown = listed(frame)
            self.assertEqual(len(shown), min(len(names), max(3, rows - 16)), (cols, rows))
            # Every missing row is on screen, first and in the table's order; ready rows fill what is left.
            self.assertEqual(shown[: len(missing)], [("MISSING", n) for n in missing], (cols, rows))
            ready = [n for n in names if n not in missing]
            self.assertEqual(shown[len(missing):], [("READY", n) for n in ready[: len(shown) - len(missing)]])
            self.assertIn("[ Download & SHA-256 Verify All 13 ONNX Models ]", "\n".join(frame))

        for m in ctl.cached_models:  # nothing missing: the table's own order, as before
            m["ready"] = True
        frame = [strip_ansi(ln) for ln in con.tui.render_config_frame(80, 25, ctl)]
        self.assertEqual(listed(frame), [("READY", n) for n in names[:9]])

        labels = [f.label for f in ctl.fields_for_tab(5)]
        self.assertIn("[ Download & SHA-256 Verify All 13 ONNX Models ]", labels)
        self.assertNotIn("12 ONNX", "\n".join(labels))

    # ------------------------------------------------------------------ narrow screens: both keys stay named
    def test_narrow_screens_name_the_keys_of_the_discard_and_reset_prompts(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        ctl.dirty = True
        for cols in (80, 88, 89, 92, 93, 100, 120):
            ctl.confirm_discard, ctl.confirm_reset_adoption = True, False
            last = strip_ansi(con.tui.render_config_frame(cols, 25, ctl)[-1])
            self.assertEqual(len(last), cols)
            self.assertNotIn("~", last, cols)
            self.assertIn("DISCARD UNSAVED CHANGES", last)
            for key in ("[Y]=Discard", "[S]=Save & Apply", "[N/Esc]=Stay"):
                self.assertIn(key, last, cols)
            self.assertEqual("AND RETURN TO MONITOR?" in last, cols >= 93)  # the full text wherever it fits

            ctl.confirm_discard, ctl.confirm_reset_adoption = False, True
            last = strip_ansi(con.tui.render_config_frame(cols, 25, ctl)[-1])
            self.assertEqual(len(last), cols)
            self.assertNotIn("~", last, cols)
            self.assertIn("FACTORY-RESET PROTECT ADOPTION CERTS?", last)
            for key in ("[Y]=Confirm", "[N/Esc]=Cancel"):
                self.assertIn(key, last, cols)
            self.assertEqual("(Backup saved first)" in last, cols >= 89)

    # ------------------------------------------------------------------ second checker: gaps found by mutation
    def test_y1_pin_guards_reboot_and_shutdown(self) -> None:
        # No other test fails when Reboot and Shutdown stop asking for the PIN.
        for keys in (b"2", b"b", b"3", b"S"):
            con = Console(self, setup_completed=True, pin="2580")
            seen: dict[str, Any] = {}
            con.run_main(
                keys,
                lambda: seen.update(first=con.frames[-1][-1]),
                b"y",  # no confirmation is open: this must do nothing
                b"1", b"1", b"1", b"1", ENTER,  # a wrong PIN
                lambda: seen.update(wrong=con.frames[-1][-1]),
                b"y",
                0.1,
            )
            self.assertIn("ENTER ADMIN PIN", seen["first"], keys)
            self.assertNotIn("CONFIRM", seen["first"], keys)
            self.assertIn("INCORRECT ADMIN PIN", seen["wrong"], keys)
            self.assertEqual(con.actions_run(), [], keys)

    def test_y1b_pin_guards_enter_on_a_highlighted_reboot(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(b"\x1b[C", ENTER, lambda: seen.update(first=con.frames[-1][-1]), b"y", ESC, b" ", b"y", 0.1)
        self.assertIn("ENTER ADMIN PIN", seen["first"])
        self.assertEqual(con.actions_run(), [])

    def test_y2_kp_01_no_other_key_confirms(self) -> None:
        # C4: only y/Y. Space opens the prompt like Enter does, so a held Space must not answer it either.
        others = [
            b" ", b"\t", b"1", b"2", b"3", b"4", b"r", b"b", b"s", b"c", b"j", b"k", b"l", b"h", b"0", b"x", b"\x7f",
            b"\x1b[A", b"\x1b[B", b"\x1b[C", b"\x1b[D", F10, b"\x1b[[A", b"\x1by", b"\x1bY", b"\xc3\xbf",
        ]
        for first, what in ((b" ", "RELOAD"), (b"2", "REBOOT"), (b"3", "SHUTDOWN")):
            con = Console(self, setup_completed=True)
            seen: dict[str, Any] = {}
            con.run_main(
                first, *others,
                lambda: seen.update(footer=con.frames[-1][-1], calls=list(con.actions_run())),
                b"n",
            )
            self.assertEqual(seen["calls"], [], first)
            self.assertIn(f"CONFIRM {what}", seen["footer"], first)
            self.assertEqual(con.actions_run(), [], first)

    def test_y3_models_tab_names_or_counts_every_missing_row_on_a_fresh_install(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        ctl.tab_idx = 5
        names = [f"Model row {i:02d}" for i in range(17)]  # 14 ONNX rows, two Whisper rows, one Ollama row
        ctl.cached_models = [{"name": n, "ready": False, "size_mb": 0.0} for n in names]
        for cols, rows in ((80, 25), (100, 37), (120, 34), (175, 45)):
            frame = [strip_ansi(ln) for ln in con.tui.render_config_frame(cols, rows, ctl)]
            self.assertEqual([len(ln) for ln in frame], [cols] * rows, (cols, rows))
            text = "\n".join(frame)
            named = sum(1 for n in names if f"[MISSING] {n} " in text)
            counted = [int(ln.split("... and ")[1].split()[0]) for ln in frame if "[MISSING] ... and " in ln]
            self.assertEqual(named + sum(counted), len(names), (cols, rows))
            if rows >= 33:  # 17 rows fit between the header and the action rows
                self.assertEqual((named, counted), (len(names), []), (cols, rows))
            self.assertIn("Pull Ollama qwen3.5:4b", text)  # the action rows are still on screen
            self.assertIn("Tip:", frame[-3])

    def test_y4_new_prompt_is_drawn_before_the_next_slow_sample(self) -> None:
        # Degraded unit: each sample blocks 2.7 s, longer than the 1.5 s interval, so a sample is always due.
        # The frame with the new prompt must come first, or a "y" typed meanwhile answers a prompt that was
        # on screen for no time at all.
        for keys, pin in ((b"3", ""), (b" ", ""), (b"2" b"2580" b"\r", "2580")):
            con = Console(self, setup_completed=True, pin=pin)
            con.gather.side_effect = lambda _sampler: setattr(con.clock, "now", con.clock.now + 2.7)
            marks: list[int] = []
            seen: dict[str, Any] = {}
            con.run_main(
                lambda: marks.append(len(con.gather.calls)),
                keys,
                lambda: (marks.append(len(con.gather.calls)), seen.update(footer=con.frames[-1][-1])),
            )
            self.assertIn("CONFIRM", seen["footer"], keys)
            self.assertEqual(marks[1], marks[0], f"{keys!r}: a telemetry sample ran before the new prompt was drawn")
            self.assertEqual(con.actions_run(), [])

    def test_y5_burst_cannot_answer_the_discard_prompt_it_opened(self) -> None:
        for burst in (b"\x1b\x1b[Ay", b"\x1b\x1b[As", b"\x1b" + F10 + b"y", b"\x1b\x1b\x1b"):
            con = Console(self, setup_completed=True)
            seen: dict[str, Any] = {}
            con.run_main(
                b"4", lambda: setattr(con.ctl, "dirty", True), burst,
                lambda: seen.update(dirty=con.ctl.dirty, footer=con.frames[-1][-1]), 0.1,
            )
            self.assertTrue(seen["dirty"], burst)
            self.assertIn("DISCARD UNSAVED CHANGES", seen["footer"], burst)
            self.assertEqual(con.actions_run(), [], burst)
        con = Console(self, setup_completed=True)  # a key typed after the prompt still answers it
        con.run_main(b"4", lambda: setattr(con.ctl, "dirty", True), ESC, b"y", 0.1)
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", con.frames[-1][0])

    def test_y6_kernel_log_viewer_says_when_the_log_was_cut_off(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        con.tui.run_privileged = con.real_run_privileged  # the real function, on the fake subprocess

        def cut_off(argv: list[str], **kwargs: Any) -> Any:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output=b"kernel: nvidia 0000:01:00.0: ok\nkernel: usb 1-1: new\n")

        con.sp.canned = cut_off
        self.assertIsNone(con.action(ctl, "act_logs_nvdriver"))
        self.assertEqual(ctl.modal_lines, ["kernel: nvidia 0000:01:00.0: ok", "timed out after 10s"])
        con.tui.run_privileged = con.run_priv  # a normal run is unchanged
        con.run_priv.result = subprocess.CompletedProcess([], 0, "kernel: nvidia ok\nkernel: other\n", "")
        self.assertIsNone(con.action(ctl, "act_logs_nvdriver"))
        self.assertEqual(ctl.modal_lines, ["kernel: nvidia ok"])


class RowFilterTests(unittest.TestCase):
    """draw_lines() lets the console's own colours and one-cell glyphs through, and nothing else."""

    def written(self, con: Console, frame: list[str]) -> str:
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="")  # as stdout of the service
        with contextlib.redirect_stdout(out):
            con.tui.draw_lines(frame)
            out.flush()
        return raw.getvalue().decode("utf-8")

    def test_a_frame_of_the_console_is_written_as_it_is(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        for cols, rows in ((80, 25), (100, 37), (128, 48), (160, 45)):
            frames = [con.tui.render_wizard_frame(cols, rows, ctl)]
            for tab in range(len(con.tui.CONFIG_TABS)):
                ctl.tab_idx = tab
                frames.append(con.tui.render_config_frame(cols, rows, ctl))
            for frame in frames:
                for line in frame:
                    self.assertEqual(con.tui._screen_safe(line), line)

    def test_text_from_outside_cannot_draw_or_change_the_width(self) -> None:
        con = Console(self, setup_completed=True)
        tui = con.tui
        half_emoji = json.loads('"Door \\ud83d"')  # as json.loads returns a name cut inside an emoji
        for hostile, shown in (
            ("Door\x1b[2J\x1b[Hcam", "Doorcam"),
            ("Door\x1b[12mcam", "Doorcam"),  # ends in "m" like a colour, selects another character set for good
            ("Door\x1b]P0ff0000", "Door?]P0ff0000"),
            ("Do\x07or\rca\tm", "Do?or?ca?m"),
            ("Door\x9b2J", "Door?2J"),
            (half_emoji, "Door ?"),
            ("\u7384\u95a2 door", "?? door"),  # two cells each on the Linux console
            ("\u4dc0\u3248 door", "?? door"),  # two cells there too, though not wide for every Python
            ("Cafe\u0301 door\u200b", "Cafe? door?"),
            ("Door \U0001f600 open", "Door ? open"),  # one cell on a 6.12 console, two on a newer one and over SSH
        ):
            row = tui.pad_ansi(f" {tui.CYN}Camera:{tui.RST} {hostile}", 60)
            self.assertEqual(tui.visible_len(row), 60)
            out = self.written(con, [row, f"{tui.BG_HDR}{' ' * 60}{tui.RST}"])
            first = out.removeprefix("\033[H").split("\n")[0]
            self.assertEqual(strip_ansi(first).rstrip(), f" Camera: {shown}", repr(hostile))
            self.assertEqual(len(strip_ansi(first)), 60, repr(hostile))
            self.assertEqual(set(re.findall(r"\x1b\[[0-9;?]*[ -/]*[@-~]", out)) - {"\033[H", "\033[J", "\033[K", tui.CYN, tui.RST, tui.BG_HDR}, set())
            self.assertEqual(re.findall(r"[\x00-\x09\x0b-\x1a\x1c-\x1f\x7f-\x9f]", out), [])

    def test_one_frame_modes_print_through_the_same_filter(self) -> None:
        # --once is run from an SSH session: there the names would reach a terminal emulator (title, clipboard).
        con = Console(self, setup_completed=True)
        half_emoji = json.loads('"\\ud83d"')
        con.gather.result.ks = {
            "control": {"consoleName": "Demo\x1b]0;title\x07", "protectVersion": "7.4.119", "connected": True},
            "aiport": {"connected": True, "pairedCameras": [{"name": f"Door\x1b[2J{half_emoji}"}]},
            "searchDb": {"state": "connected"}, "inference": {}, "vision": {},
        }
        con.tui.get_live_term_size = lambda *_a, **_k: (128, 48)
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="")
        argv = ["keystone-tty1-console", "--once", "--width", "128", "--height", "48"]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            self.assertEqual(con.tui.main(), 0)
            out.flush()
        text = raw.getvalue().decode("utf-8")
        self.assertEqual(re.findall(r"\x1b(?!\[[0-9;]*m)|[\x00-\x09\x0b-\x1a\x1c-\x1f\x7f]", text), [])
        self.assertEqual([len(strip_ansi(row)) for row in text.splitlines()], [128] * 48)
        self.assertIn("Demo?]0;title?", strip_ansi(text))

    def test_the_wizard_and_the_tab_frames_are_printed_through_the_filter_too(self) -> None:
        for flag, renderer in (("--once-wizard", "render_wizard_frame"), ("--once-config-tab", "render_config_frame")):
            con = Console(self, setup_completed=True)
            tui = con.tui
            hostile = f" name \x1b]0;title\x07 \u7384\u95a2 \x1b[2J{tui.GRN}ok{tui.RST}"
            setattr(tui, renderer, lambda cols, _rows, _ctl, hostile=hostile, tui=tui: [tui.pad_ansi(hostile, cols)])
            tui.get_live_term_size = lambda *_a, **_k: (80, 25)
            raw = io.BytesIO()
            out = io.TextIOWrapper(raw, encoding="utf-8", errors="strict", newline="")
            argv = ["keystone-tty1-console", flag, "0", "--width", "80", "--height", "25"]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                self.assertEqual(tui.main(), 0, flag)
                out.flush()
            text = raw.getvalue().decode("utf-8")
            self.assertEqual(re.findall(r"\x1b(?!\[[0-9;]*m)|[\x00-\x09\x0b-\x1a\x1c-\x1f\x7f]", text), [], flag)
            self.assertEqual(strip_ansi(text), " name ?]0;title? ?? ok".ljust(80) + "\n", flag)
            self.assertIn(f"{tui.GRN}ok{tui.RST}", text)  # the console's own colours stay

    def test_a_row_that_fills_the_line_is_not_erased_after(self) -> None:
        con = Console(self, setup_completed=True)
        tui = con.tui
        out = self.written(con, [tui.pad_ansi("x" * 90, 80), tui.pad_ansi("caf\u00e9", 80), " " * 80])
        rows = out.removeprefix("\033[H").removesuffix("\033[J").split("\n")
        self.assertEqual(strip_ansi(rows[0]), "x" * 79 + "~")
        self.assertNotIn("\033[K", rows[0])  # an erase here would blank the cut marker on the console
        self.assertTrue(rows[1].endswith("\033[K"))
        self.assertEqual(rows[2], " " * 80)


class WideOnNewerConsolesTests(unittest.TestCase):
    def test_symbols_that_newer_consoles_draw_two_cells_wide_are_not_let_through(self) -> None:
        # Kernels with the generated width table draw the emoji blocks as a whole two cells wide, also the code
        # points that Unicode calls narrow, and an older Python does not know yet what Unicode 16 made wide.
        con = Console(self, setup_completed=True)
        for code in (0x1F6CB, 0x1F5A5, 0x1F321, 0x1F6E1, 0x1F000, 0x1F0A1, 0x2630, 0x268A, 0x1D300, 0x1D360,
                     0x1F700, 0x1F780, 0x1F800, 0x1F900, 0x1FA00,  # one of each block the last range covers
                     0x1F02B, 0x1F0F5, 0x1F5FA, 0x1FA6D,  # the last one that only its range stops
                     0x1F6C6):  # and the first one that only the last range stops
            with self.subTest(code=f"U+{code:04X}"):
                self.assertEqual(con.tui._one_cell(f"cam {chr(code)} x"), "cam ? x")
        for code in (0x2014, 0xE9, 0x26A0, 0x2764, 0x2192):  # one cell on every console: they stay
            with self.subTest(code=f"U+{code:04X}"):
                self.assertEqual(con.tui._one_cell(f"a{chr(code)}"), f"a{chr(code)}")
        # The first and the last code point of every added range, and their neighbours outside.
        added = ((0x2630, 0x2637), (0x268A, 0x268F), (0x1D300, 0x1D376), (0x1F000, 0x1F02F), (0x1F0A0, 0x1F0FF), (0x1F300, 0x1F64F), (0x1F680, 0x1FAFF))
        for first, last in added:
            self.assertEqual(con.tui._one_cell(chr(first) + chr(last)), "??", f"U+{first:04X}..U+{last:04X}")
        for code in (0x262F, 0x2638, 0x2689, 0x2690):  # narrow for Unicode and on both consoles
            self.assertEqual(con.tui._one_cell(chr(code)), chr(code), f"U+{code:04X}")
        # Wide for Unicode itself and in none of the ranges named in the console: the Unicode table catches them.
        for code in (0x231A, 0x26A1, 0x2B50, 0x1F18E, 0x1F200):
            self.assertFalse(any(lo <= code <= hi for lo, hi in con.tui._VT_WIDE), f"U+{code:04X}")
            self.assertEqual(con.tui._one_cell(f"a{chr(code)}"), "a?", f"U+{code:04X}")


class PinLockoutTests(unittest.TestCase):
    """Wrong admin PINs: three are free, then each one doubles a wait that a restart of the console does not end."""

    def test_fourth_try_has_to_wait(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"0001", ENTER, b"4", b"0002", ENTER,
            lambda: seen.update(second=con.frames[-1][-1]),
            b"4", b"0003", ENTER,
            lambda: seen.update(third=con.frames[-1][-1]),
            b"4",
            lambda: seen.update(locked=con.frames[-1][-1]),
            b"2580", ENTER, 0.1,  # typed while locked: no prompt is open, so this is no PIN
            lambda: seen.update(still=con.frames[-1][0]),
            2.5, b"4", b"2580", ENTER,
            lambda: seen.update(opened=con.frames[-1][0]),
        )
        self.assertIn("INCORRECT ADMIN PIN", seen["second"])
        self.assertNotIn("LOCKED", seen["second"])
        self.assertIn("INCORRECT ADMIN PIN - LOCKED FOR 2 s", seen["third"])
        self.assertIn("TOO MANY WRONG PINS - TRY AGAIN IN", seen["locked"])
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", seen["still"])
        self.assertIn("CONFIGURATION CENTER", seen["opened"])
        self.assertEqual(con.actions_run(), [])

    def test_a_restart_of_the_console_keeps_count_and_lock(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        con.run_main(*([b"4", b"0000", ENTER, 40.0] * 5), b"4", b"0000", ENTER, 0.5)  # the sixth: locked for 16 s
        self.assertEqual(con.tui.pin_lock_path(con.paths).read_text(encoding="ascii").split()[0], "6")
        seen: dict[str, Any] = {}
        con.run_main(  # main() again: what systemd does after a crash, or after Alt+SysRq+K where that is enabled
            1.0, b"4",
            lambda: seen.update(locked=con.frames[-1][-1]),
            20.0, b"4", b"2580", ENTER,
            lambda: seen.update(opened=con.frames[-1][0]),
        )
        self.assertIn("TOO MANY WRONG PINS - TRY AGAIN IN", seen["locked"])
        self.assertIn("CONFIGURATION CENTER", seen["opened"])
        self.assertEqual(con.tui.pin_lock_path(con.paths).read_text(encoding="ascii").split()[0], "0")

    def test_a_long_run_of_wrong_pins_does_not_end_the_console(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        con.tui.pin_lock_path(con.paths).write_text("2000 0.0\n", encoding="ascii")  # 2.0 ** 1999 is no float
        seen: dict[str, Any] = {}
        con.run_main(b"4", b"0000", ENTER, lambda: seen.update(notice=con.frames[-1][-1]))
        self.assertIn("INCORRECT ADMIN PIN - LOCKED FOR 300 s", seen["notice"])

    def test_lock_file_from_before_a_boot_or_damaged(self) -> None:
        # The lock time is uptime, which starts again at a boot: an old one must not lock the console for days.
        con = Console(self, setup_completed=True, pin="2580")
        con.tui.pin_lock_path(con.paths).write_text("11 98765432.0\n", encoding="ascii")
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", lambda: seen.update(locked=con.frames[-1][-1]),
            301.0, b"4", b"2580", ENTER, lambda: seen.update(opened=con.frames[-1][0]),
        )
        self.assertIn("TOO MANY WRONG PINS - TRY AGAIN IN 300 s", seen["locked"])
        self.assertIn("CONFIGURATION CENTER", seen["opened"])
        for junk in (b"", b"x y\n", b"3\n", b"nan nan\n", b"\xff\xfe 1\n"):
            con = Console(self, setup_completed=True, pin="2580")
            con.tui.pin_lock_path(con.paths).write_bytes(junk)
            con.run_main(b"4", b"2580", ENTER)
            self.assertIn("CONFIGURATION CENTER", con.frames[-1][0], repr(junk))

    def test_a_lock_time_from_before_a_boot_waits_no_longer_than_its_count_stands_for(self) -> None:
        # One or two wrong PINs are free tries and the third waits 2 s: a boot, after which every stored time lies
        # in the future, must not turn them into the longest lock there is.
        for count, wait in ((1, 0), (2, 0), (3, 2), (5, 8), (11, 300), (500, 300)):
            with self.subTest(count=count):
                con = Console(self, setup_completed=True, pin="2580")
                con.tui.pin_lock_path(con.paths).write_text(f"{count} 98765432.0\n", encoding="ascii")
                seen: dict[str, Any] = {}
                con.run_main(
                    b"4", lambda: seen.update(first=con.frames[-1][-1]),
                    ESC, float(wait) + 1.0, b"4", b"2580", ENTER, lambda: seen.update(opened=con.frames[-1][0]),
                )
                if wait:
                    self.assertIn(f"TOO MANY WRONG PINS - TRY AGAIN IN {wait} s", seen["first"])
                else:
                    self.assertIn("ENTER ADMIN PIN", seen["first"])
                self.assertIn("CONFIGURATION CENTER", seen["opened"])
        waits = [con.tui.pin_wait(count) for count in (0, 1, 2, 3, 4, 5, 10, 11, 12, 5000)]
        self.assertEqual(waits, [0.0, 0.0, 0.0, 2.0, 4.0, 8.0, 256.0, 300.0, 300.0, 300.0])

    def test_enter_on_the_empty_pin_field_is_no_try(self) -> None:
        # Enter also opens the prompt from a highlighted button: held or pressed twice it hands in an empty field.
        # No PIN is empty, so that is no guess, and it must not use up the free tries.
        con = Console(self, setup_completed=True, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(
            b"\x1b[D", ENTER, ENTER, ENTER, ENTER, ENTER, ENTER,  # Configure highlighted, Enter held
            lambda: seen.update(foot=con.frames[-1][-1]),
            b"2580", ENTER, lambda: seen.update(head=con.frames[-1][0]),
        )
        self.assertIn("ENTER ADMIN PIN", seen["foot"])
        self.assertFalse(con.tui.pin_lock_path(con.paths).exists(), "nothing was counted")
        self.assertIn("CONFIGURATION CENTER", seen["head"])
        # One digit is an entry: it counts as before.
        con = Console(self, setup_completed=True, pin="2580")
        con.run_main(b"4", b"1", ENTER, lambda: seen.update(short=con.frames[-1][-1]))
        self.assertIn("INCORRECT ADMIN PIN", seen["short"])
        self.assertEqual(con.tui.pin_lock_path(con.paths).read_text(encoding="ascii").split()[0], "1")

    def test_a_right_pin_gives_the_three_free_tries_back(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"0001", ENTER, b"4", b"0002", ENTER,
            b"4", b"2580", ENTER,
            lambda: seen.update(opened=con.frames[-1][0]),
            ESC, 5.0,
            b"4", b"0003", ENTER,
            lambda: seen.update(after=con.frames[-1][-1], head=con.frames[-1][0]),
        )
        self.assertIn("CONFIGURATION CENTER", seen["opened"])
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", seen["head"])
        self.assertIn("INCORRECT ADMIN PIN", seen["after"])
        self.assertNotIn("LOCKED", seen["after"])  # the first wrong one of a new row, not the third

    def test_a_count_below_zero_in_the_file_gives_no_extra_tries(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        con.tui.pin_lock_path(con.paths).write_text("-7 0.0\n", encoding="ascii")
        seen: dict[str, Any] = {}
        con.run_main(b"4", b"0001", ENTER, b"4", b"0002", ENTER, b"4", b"0003", ENTER, lambda: seen.update(third=con.frames[-1][-1]))
        self.assertIn("INCORRECT ADMIN PIN - LOCKED FOR 2 s", seen["third"])

    def test_a_lock_file_that_can_be_neither_read_nor_written_leaves_the_count_in_memory(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        con.tui.pin_lock_path(con.paths).mkdir()  # a folder in the place of the file
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"0001", ENTER, b"4", b"0002", ENTER, b"4", b"0003", ENTER,
            lambda: seen.update(third=con.frames[-1][-1]),
            b"4",
            lambda: seen.update(locked=con.frames[-1][-1]),
        )
        self.assertIn("INCORRECT ADMIN PIN - LOCKED FOR 2 s", seen["third"])
        self.assertIn("TOO MANY WRONG PINS - TRY AGAIN IN", seen["locked"])

    def test_guesses_typed_ahead_in_one_burst_are_not_checked(self) -> None:
        # A device that types by itself sends its guesses in one go: behind a wrong PIN the rest of it is dropped.
        con = Console(self, setup_completed=True, pin="2580")
        con.run_main(b"40000\r41111\r42580\r", 0.5)
        self.assertIn("KEYSTONE AI APPLIANCE (TTY1)", con.frames[-1][0])  # the right PIN at its end opened nothing
        self.assertEqual(con.tui.pin_lock_path(con.paths).read_text(encoding="ascii").split()[0], "1")

    def test_the_notice_stays_for_the_whole_wait(self) -> None:
        con = Console(self, setup_completed=True, pin="2580")
        con.tui.pin_lock_path(con.paths).write_text("5 0.0\n", encoding="ascii")
        seen: dict[str, Any] = {}
        con.run_main(
            b"4", b"0000", ENTER,  # the sixth in a row: 16 s
            10.0, lambda: seen.update(later=con.frames[-1][-1]),
            7.0, 1.5, lambda: seen.update(over=con.frames[-1][-1]),
        )
        self.assertIn("INCORRECT ADMIN PIN - LOCKED FOR 16 s", seen["later"])
        self.assertNotIn("LOCKED", seen["over"])


class StoppedConsoleTests(unittest.TestCase):
    """An error that ends main(): named on the screen, and slow enough that systemd goes on starting the console."""

    KIOSK = ["keystone-tty1-console", "--kiosk", "--interval", "1.5"]  # as keystone-tty1.service starts it

    def stopped(self, con: Console, argv: list[str], error: BaseException, out: Any = None) -> tuple[str, float]:
        def failing_main() -> int:
            raise error

        con.tui.main = failing_main
        out = io.StringIO() if out is None else out
        before = con.clock.now
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            with self.assertRaises(type(error)) as caught:
                con.tui.run_guarded()
        self.assertIs(caught.exception, error)  # passed on: the unit ends as failed and systemd starts it again
        return out.getvalue(), con.clock.now - before

    def test_the_kiosk_says_why_it_stopped_and_waits(self) -> None:
        con = Console(self, setup_completed=True)
        error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        said, waited = self.stopped(con, self.KIOSK, error)
        self.assertEqual(
            said.split("\n"),
            [
                "",
                " KEYSTONE CONSOLE STOPPED: 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
                " It starts again in 15 seconds. Details over SSH or on Alt+F2:",
                " journalctl -u keystone-tty1",
                "",
            ],
        )
        self.assertLessEqual(max(len(line) for line in said.split("\n")[2:]), 80)
        # Five starts in ten seconds is where systemd gives up; the unit adds one second of its own.
        self.assertEqual(waited, 15.0)
        self.assertEqual(con.signals.handlers.get(signal.SIGTERM), signal.SIG_DFL, "a stop must end the wait")
        unit = (BIN_DIR.parent / "systemd/keystone-tty1.service").read_text(encoding="utf-8")
        self.assertIn("ExecStart=/usr/bin/python3 /usr/local/bin/keystone-tty1-console --kiosk ", unit)
        self.assertNotIn("StartLimit", unit)  # the defaults are what the pause is measured against

    def test_text_of_the_error_cannot_draw_and_is_cut(self) -> None:
        con = Console(self, setup_completed=True)
        said, _waited = self.stopped(con, self.KIOSK, ValueError("bad \x1b[2J\x07 value " + "x" * 500))
        self.assertNotIn("\x1b", said)
        self.assertNotIn("\x07", said)
        first = said.split("\n")[1]
        self.assertTrue(first.startswith(" KEYSTONE CONSOLE STOPPED: bad ?[2J? value xxx"), first)
        self.assertEqual(len(first), len(" KEYSTONE CONSOLE STOPPED: ") + 200)
        # An error that says nothing is named by its kind.
        said, _waited = self.stopped(con, self.KIOSK, RuntimeError())
        self.assertEqual(said.split("\n")[1], " KEYSTONE CONSOLE STOPPED: RuntimeError")

    def test_a_screen_that_cannot_be_written_still_gets_the_pause(self) -> None:
        class Gone(io.StringIO):
            def write(self, _text: str) -> int:
                raise OSError(5, "Input/output error")

        con = Console(self, setup_completed=True)
        _said, waited = self.stopped(con, self.KIOSK, ValueError("x"), out=Gone())
        self.assertEqual(waited, 15.0)

    def test_other_modes_and_an_ordinary_end_are_passed_on_at_once(self) -> None:
        con = Console(self, setup_completed=True)
        for argv in (["keystone-tty1-console"], ["keystone-tty1-console", "--once"], ["keystone-tty1-console", "--once-wizard", "0"]):
            self.assertEqual(self.stopped(con, argv, ValueError("x")), ("", 0.0), argv)
        # The exit status of main() and a stop by the keyboard are no errors, in the kiosk either.
        for ending in (SystemExit(3), KeyboardInterrupt()):
            self.assertEqual(self.stopped(con, self.KIOSK, ending), ("", 0.0), repr(ending))
        self.assertNotIn(signal.SIGTERM, con.signals.handlers)
        con.tui.main = lambda: 7
        with mock.patch.object(sys, "argv", self.KIOSK):
            self.assertEqual(con.tui.run_guarded(), 7)
        source = CONSOLE_PATH.read_text(encoding="utf-8")
        self.assertTrue(source.endswith('\n\nif __name__ == "__main__":\n    raise SystemExit(run_guarded())\n'))


class MonitorHeaderTests(unittest.TestCase):
    def test_the_three_link_states_stay_on_the_row_at_every_width(self) -> None:
        con = Console(self, setup_completed=True)
        tui = con.tui
        snap = con.gather.result
        for name, version in ((None, None), ("Demo", "7.4.119"), ("Dream Machine Pro", "7.10.119"), ("N" * 200, "7.4.119-beta.12345")):
            snap.ks = None if name is None else {
                "control": {"consoleName": name, "protectVersion": version, "connected": True},
                "aiport": {"connected": True, "pairedCameras": []}, "searchDb": {"state": "connected"},
                "inference": {}, "vision": {},
            }
            state = "WAIT" if name is None else "OK"
            for cols in range(80, 181):
                row = strip_ansi(tui.render_monitor_frame(cols, 45, "stub-cpu", 8, snap, 0, 0, None, None, None, "", False)[1])
                self.assertEqual(len(row), cols)
                self.assertTrue(row.rstrip().endswith((f" P[{state}]", f" AI-Port[{state}]")), f"{cols} columns: {row!r}")
                if name and len(name) < 20 and cols >= 90:  # narrower, a long name gives way to the three states
                    self.assertIn(name, row)

    def test_a_name_with_control_sequences_does_not_push_the_link_states_off_the_row(self) -> None:
        # The cut of the name counts characters. A sequence in the name, which the row counts as nothing, counted
        # as characters there: too little was cut, and the end of the row, the three link states, was lost.
        con = Console(self, setup_completed=True)
        tui = con.tui
        snap = con.gather.result
        for name in ("a\x1b[12m" * 40, "Demo " + "\x1b[1;31m" * 12, "NVR" + "\x1b[0m" * 30):
            snap.ks = {
                "control": {"consoleName": name, "protectVersion": "7.4.119", "connected": True},
                "aiport": {"connected": True, "pairedCameras": []}, "searchDb": {"state": "connected"},
                "inference": {}, "vision": {},
            }
            for cols in range(80, 181):
                row = strip_ansi(tui.render_monitor_frame(cols, 45, "stub-cpu", 8, snap, 0, 0, None, None, None, "", False)[1])
                self.assertEqual(len(row), cols)
                self.assertTrue(row.rstrip().endswith((" P[OK]", " AI-Port[OK]")), f"{cols} columns: {row!r}")
                self.assertNotIn("\x1b", row)

    def test_a_long_version_no_name_and_values_that_are_no_text(self) -> None:
        con = Console(self, setup_completed=True)
        tui = con.tui
        snap = con.gather.result

        def row(name: Any, version: Any, cols: int) -> str:
            snap.ks = {
                "control": {"consoleName": name, "protectVersion": version, "connected": True},
                "aiport": {"connected": True, "pairedCameras": []}, "searchDb": {"state": "connected"},
                "inference": {}, "vision": {},
            }
            return strip_ansi(tui.render_monitor_frame(cols, 45, "stub-cpu", 8, snap, 0, 0, None, None, None, "", False)[1])

        for cols in range(80, 181):  # twelve characters of a version are shown, whatever its length
            text = row("Demo", "7.4.119" + "-rc" * 40, cols)
            self.assertTrue(text.rstrip().endswith((" P[OK]", " AI-Port[OK]")), f"{cols} columns: {text!r}")
            self.assertIn("7.4.119-rc-r", text)
            self.assertNotIn("7.4.119-rc-rc", text)
        for cols in (80, 100, 128, 160):  # a name that gives way is marked as cut
            self.assertRegex(row("N" * 200, "7.4.119", cols), r"NNN~ ?\(v?7\.4\.119\)")
        self.assertIn(" Protect(7.4.119): ", row("   ", "7.4.119", 100))  # a name of spaces: the word for no name
        self.assertIn("Protect: Protect (v7.4.119)", row("", "7.4.119", 160))
        self.assertIn(" 12345(7): ", row(12345, 7, 100))  # numbers in the status file do not end the console


class WizardQuestionTests(unittest.TestCase):
    def test_the_question_has_its_row_also_while_a_long_notice_is_up(self) -> None:
        con = Console(self, setup_completed=False)
        tui = con.tui
        ctl = con.controller()
        ctl.wizard_step = 0
        for cols, rows in ((80, 25), (100, 37), (128, 48)):
            ctl.confirm_discard = False
            ctl.set_banner(tui.BG_OK, "NOTICE " + "x" * (2 * cols - 20), seconds=60.0)  # more than one row of it
            before = [strip_ansi(line) for line in tui.render_wizard_frame(cols, rows, ctl)]
            self.assertEqual(len(before), rows)
            self.assertGreaterEqual(sum("xxxxxxxx" in line for line in before), 2, "the notice does not take two rows")
            ctl.confirm_discard = True
            frame = [strip_ansi(line) for line in tui.render_wizard_frame(cols, rows, ctl)]
            self.assertEqual([len(line) for line in frame], [cols] * rows)  # a frame one row short leaves the bottom row stale
            self.assertIn("DISCARD UNSAVED CHANGES AND RETURN TO MONITOR?  [Y]=Discard  [N/Esc]=Stay", frame[-1])
            self.assertFalse([line for line in frame if "xxxxxxxx" in line], "the notice is not drawn under a question")


class TabBarTests(unittest.TestCase):
    def test_no_tab_label_is_cut_at_any_width(self) -> None:
        con = Console(self, setup_completed=True)
        ctl = con.controller()
        labels = [label for _key, label in con.tui.CONFIG_TABS]
        for cols in range(80, 171):
            for tab in range(len(labels)):
                ctl.tab_idx = tab
                bar = strip_ansi(con.tui.render_config_frame(cols, 37, ctl)[1])
                self.assertEqual(len(bar), cols)
                self.assertNotIn("~", bar, f"{cols} columns, tab {tab + 1}: {bar!r}")
                for label in labels:
                    self.assertIn(label if cols >= 104 else label.split(".")[0] + ".", bar)


class SaveAtTheDiscardQuestionTests(unittest.TestCase):
    def test_the_wait_line_is_on_screen_while_the_save_runs_and_not_the_question(self) -> None:
        con = Console(self, setup_completed=True)
        seen: dict[str, Any] = {}
        con.exec_action.side_effect = lambda *_a, **_k: seen.setdefault("during", con.frames[-1][-1])
        con.run_main(
            b"4",
            lambda: setattr(con.ctl, "dirty", True),  # an entry that is not saved
            ESC,
            lambda: seen.update(asked=con.frames[-1][-1]),
            b"s", 0.1,
        )
        self.assertIn("DISCARD UNSAVED CHANGES", seen["asked"])
        self.assertIn("SAVING & RELOADING KEYSTONE CONTAINERS...", seen["during"])
        self.assertNotIn("DISCARD", seen["during"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
