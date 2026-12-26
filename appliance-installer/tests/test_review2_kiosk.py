#!/usr/bin/env python3
"""Regression tests for the second review's kiosk and power-button findings (KP-01 to KP-10).

Nothing here starts a console or a power-button script as a process. Each module is loaded with
importlib, and everything in it that could run a command is replaced before anything is called:
a call that reaches a missing stub is recorded and raises instead of executing.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from test_appliance_installer import BIN_DIR, INSTALLER_ROOT, load_module_from_path, strip_ansi

# keystone/scripts sits beside the installer folder on the build host. The repository does not carry it and
# publishes edited copies of the same scripts in host-overlay/scripts: a clone is tested on those. An extracted
# bundle has neither folder.
LIVE_SCRIPTS = INSTALLER_ROOT.parent / "keystone" / "scripts"
PUBLISHED_SCRIPTS = INSTALLER_ROOT.parent / "host-overlay" / "scripts"
KEYSTONE_SCRIPTS = LIVE_SCRIPTS if (LIVE_SCRIPTS / "keystone-console.py").is_file() else PUBLISHED_SCRIPTS
TTY8_CONSOLE = KEYSTONE_SCRIPTS / "keystone-console.py"
INSTALL_POWERBTN = KEYSTONE_SCRIPTS / "install-powerbtn.sh"
LIVE_POWERBTN_UNIT = KEYSTONE_SCRIPTS / "keystone-powerbtn.service"
APPLIANCE_POWERBTN = BIN_DIR / "keystone-powerbtn.py"

needs_keystone_scripts = unittest.skipUnless(
    TTY8_CONSOLE.is_file(), "neither keystone/scripts nor host-overlay/scripts beside the installer folder"
)

_SEQ = itertools.count()
BUTTON_RE = re.compile(r"\[ ([^\]]+?) \]")
# Monitor sizes named in the console's docstring and in the review (columns, rows), and 320x45, the live tty8.
SIZES = ((80, 25), (80, 30), (100, 37), (120, 34), (128, 48), (160, 45), (160, 60), (175, 42), (240, 67), (320, 45), (320, 90))
STATUS = "ALL AI MODELS RELOADED & PRE-WARMED IN GPU VRAM"


def _refuse(calls: list, label: str):
    def _stub(*args, **kwargs):
        calls.append((label, args, kwargs))
        raise AssertionError(f"{label} was reached without a stub: {args!r}")

    return _stub


def _refusing_subprocess(calls: list) -> types.SimpleNamespace:
    # Only the names the scripts use exist, so any other subprocess call fails with AttributeError.
    return types.SimpleNamespace(
        run=_refuse(calls, "subprocess.run"),
        Popen=_refuse(calls, "subprocess.Popen"),
        CompletedProcess=subprocess.CompletedProcess,
        TimeoutExpired=subprocess.TimeoutExpired,
        DEVNULL=subprocess.DEVNULL,
    )


class _ScriptEnd(BaseException):
    """Raised by the scripted select() once the key script is used up, to leave main()."""


class Tty8Console:
    """The tty8 console module with its commands, probes and terminal replaced by stubs."""

    def __init__(self) -> None:
        mod = load_module_from_path(f"keystone_tty8_console_{next(_SEQ)}", TTY8_CONSOLE)
        for name in ("run_privileged_cmd", "execute_action", "gather_snapshot", "read_pinned_keystone_uuid"):
            if not callable(getattr(mod, name, None)):
                raise AssertionError(f"keystone-console.py has no {name}(): this harness cannot stub it")
        self.mod = mod
        self.calls: list = []  # anything that tried to run a command or probe the host
        self.executed: list[str] = []  # actions the key handler dispatched
        self.typed_during_action = b""
        self.master = -1

        mod.subprocess = _refusing_subprocess(self.calls)
        mod.run_privileged_cmd = _refuse(self.calls, "run_privileged_cmd")
        mod.execute_action = self._execute_action
        for probe in ("query_gpus", "fetch_json", "fetch_json_cached", "tcp_alive"):
            setattr(mod, probe, _refuse(self.calls, probe))
        mod.KEYSTONE_DIR = "/nonexistent/keystone-dir-of-the-test"
        mod.read_pinned_keystone_uuid = lambda: "GPU-00000000-0000-0000-0000-000000000001"
        mod.socket = types.SimpleNamespace(gethostname=lambda: "keystone-appliance-box")
        mod.CpuSampler = lambda: types.SimpleNamespace(short_name="i9-14900K", threads=32)
        mod.gather_snapshot = lambda _sampler: self.snapshot()

    def _execute_action(self, action_key: str) -> tuple[str, str]:
        self.executed.append(action_key)
        if self.typed_during_action:
            os.write(self.master, self.typed_during_action)
            select.select([self.slave], [], [], 5.0)  # the keys are pending before the action returns
        return (self.mod.BG_OK, STATUS)

    def snapshot(self, n_gpus: int = 2, badges_ok: bool = True):
        mod = self.mod
        inference = {
            key: {"provider": "CUDAExecutionProvider", "runs": runs, "failures": 0}
            for key, runs in (
                ("clip:vision", 48213), ("clip:text", 912), ("aiport:dfine_x", 1834201), ("aiport:package", 20411),
                ("face:scrfd_10g", 9321), ("face:w600k_r50", 4410), ("enhance:gfpgan", 120),
                ("enhance:realesr-general-x4v3", 733), ("lpr:det:yolox_s", 15230), ("lpr:ocr:cct_s_v2", 2210),
                ("aiport:vad", 904113), ("aiport:yamnet", 301222),
            )
        }
        cams = [
            {
                "name": f"Camera Driveway North {i + 1}", "width": 1920, "height": 1080, "fps": 15,
                "framesAnalyzed": 1234567 + i, "detectorFrames": 45678, "eventsEmitted": 321, "audioEventsEmitted": 12,
                "analyzerLagMs": 42, "framesDropped": 0, "audioVadRunning": True,
                "enabledTypes": ["person", "vehicle", "package", "face", "licensePlate"],
            }
            for i in range(10)
        ]
        ks = {
            "advertiseIp": "192.168.10.129",
            "control": {"consoleName": "Demo", "protectVersion": "7.4.119", "connected": badges_ok},
            "aiport": {
                "connected": badges_ok, "pairedCameras": cams, "totalSmartEvents": 48211,
                "packageDetection": {"quantization": "x_fp16", "scansRun": 20411, "totalPackages": 37},
                "audioVad": {"framesInferred": 904113}, "audioClassifier": {"windowsInferred": 301222},
            },
            "searchDb": {"state": "connected" if badges_ok else "connecting"},
            "inference": inference,
            "acceleration": {
                "activeProviders": {"embeddingsText": "CUDAExecutionProvider"},
                "hardware": {"videoDecode": {"backend": "cuda"}},
            },
            "enhance": {
                "provider": "CUDAExecutionProvider", "modelLoaded": True,
                "plateSrProvider": "CUDAExecutionProvider", "plateSrLoaded": True, "enhanced": 120,
            },
            "embeddings": {"textModelLoaded": True, "retroactiveProcessing": True},
            "vision": {"provider": "ollama", "model": "qwen3.5:9b"},
            "stt": {"backend": "openai", "completed": 412, "transcriptions": 412, "failed": 0, "lastElapsedMs": 830},
            "lpr": {"framesScanned": 15230, "platesRecognized": 212, "lastInferMs": 14},
            "faces": {"eventsScanned": 9321, "facesMatched": 188},
            "search": {"queriesServed": 57, "imageQueriesServed": 9},
            "worker": {"captionCount": 3310, "retroactiveCompleted": 15872},
            "cameras": {str(i): {} for i in range(10)},
        }
        tags = {"models": [{"name": "qwen3.5:9b", "size": 6.6e9}, {"name": "qwen3.5:4b", "size": 3.3e9}]}
        ps = {"models": [{"name": "qwen3.5:9b"}]}
        models = mod.collect_models(ks, tags, ps, whisper_up=True, whisper_ps={"models": [{"id": "large-v3"}]})
        gpus = [
            {
                "index": str(i), "name": ("RTX 5070", "RTX 4060")[i], "uuid": f"GPU-00000000-0000-0000-0000-00000000000{i}",
                "bus": "01:00.0", "gen_cur": "4", "gen_max": "5", "width_cur": "16", "width_max": "16", "pstate": "P2",
                "temp": 61.0, "fan": 38.0, "pwr": 142.0, "pwr_cap": 250.0, "sm": 37.0, "mem_util": 21.0, "enc": 0.0,
                "dec": 12.0, "vram_used": (9120.0, 5980.0)[i], "vram_total": (12227.0, 8188.0)[i],
            }
            for i in range(n_gpus)
        ]
        if n_gpus == 1:
            procs = {
                gpus[0]["uuid"]: [
                    {"pid": "1", "name": "keystone", "mem": "3120"}, {"pid": "2", "name": "whisper", "mem": "3050"},
                    {"pid": "3", "name": "ollama", "mem": "2950"},
                ]
            }
        else:
            procs = {
                gpus[0]["uuid"]: [{"pid": "2", "name": "whisper", "mem": "3050"}, {"pid": "3", "name": "ollama", "mem": "6070"}],
                gpus[1]["uuid"]: [{"pid": "1", "name": "keystone", "mem": "5980"}],
            }
        return mod.TelemetrySnapshot(
            cpu_pct=23.4, max_core_pct=71.0, temps={"coretemp": 54.0, "nvme": 41.0}, mem_used=21.3, mem_total=62.7,
            uptime_s=3 * 86400 + 4 * 3600, load=(1.52, 1.31, 1.18), gpus=gpus, gpu_procs=procs, ks=ks,
            ollama_tags=tags, ollama_ps=ps, pg_up=True, whisper_up=True, models=models,
        )

    def frame(self, cols: int, rows: int, n_gpus: int = 2, badges_ok: bool = True, confirm_idx=None, status=None) -> list[str]:
        snap = self.snapshot(n_gpus, badges_ok)
        return self.mod.render_frame(cols, rows, "i9-14900K", 32, snap, 0, 0, confirm_idx, status)

    def footer(self, cols: int, confirm_idx=None, status=None) -> str:
        return strip_ansi(self.mod.build_action_footer(cols, 0, confirm_idx, status)[-1])

    def drive_main(
        self, steps: list[bytes], *, kiosk: bool = True, size: tuple[int, int] = (120, 34), on_pass=None
    ) -> bool:
        """Run main() in this process on a private pty; one step is typed before each main-loop pass.

        A step is the bytes the keyboard delivers (b"" for a pass with no key). Returns True when main()
        returned by itself and False when the script ran out first. Fills self.frames, self.watchdog_fds,
        self.writes_before_watchdog, self.ignored_signals and self.isig_seen.
        """
        mod = self.mod
        self.master, self.slave = pty.openpty()
        self.frames: list[str] = []
        self.watchdog_fds: list[int] = []
        self.writes_before_watchdog: list[int] = []
        self.ignored_signals: list[int] = []
        self.isig_seen: list[bool] = []
        slave = self.slave
        out = types.SimpleNamespace(write=self.frames.append, flush=lambda: None, isatty=lambda: True, fileno=lambda: slave)
        stdin = types.SimpleNamespace(isatty=lambda: True, fileno=lambda: slave)
        pending = list(steps)

        def scripted_select(rlist, wlist, xlist, _timeout=None):
            if not pending:
                raise _ScriptEnd
            if on_pass is not None:
                on_pass()
            self.isig_seen.append(bool(termios.tcgetattr(slave)[3] & termios.ISIG))
            data = pending.pop(0)
            if data:
                os.write(self.master, data)
            return select.select(rlist, wlist, xlist, 5.0 if data else 0)

        def record_signal(signum, handler):
            if handler is signal.SIG_IGN:
                self.ignored_signals.append(signum)

        mod.sys = types.SimpleNamespace(stdin=stdin, stdout=out, stderr=out)
        mod.select = types.SimpleNamespace(select=scripted_select)
        mod.signal = types.SimpleNamespace(
            signal=record_signal, SIG_IGN=signal.SIG_IGN, SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT,
            SIGQUIT=signal.SIGQUIT, SIGTSTP=signal.SIGTSTP,
        )
        mod.get_live_term_size = lambda *_a, **_k: size

        def record_watchdog(fd: int) -> None:
            self.watchdog_fds.append(fd)
            self.writes_before_watchdog.append(len(self.frames))

        mod._keep_tty_running = record_watchdog
        argv = ["keystone-console", "--interval", "1.5"] + (["--kiosk"] if kiosk else [])
        try:
            with mock.patch.object(sys, "argv", argv):
                try:
                    mod.main()
                    return True
                except _ScriptEnd:
                    return False
        finally:
            os.close(self.master)
            os.close(self.slave)

    def drawn_footers(self) -> list[str]:
        """The bottom line of every frame main() drew, in order."""
        return [strip_ansi(w).split("\n")[-1].strip() for w in self.frames if w.startswith("\033[H")]


@needs_keystone_scripts
class Tty8ConfirmationTests(unittest.TestCase):
    """KP-01 and KP-03: what confirms a pending action, and whether the prompt is on screen."""

    def run_keys(self, steps: list[bytes], **kwargs) -> Tty8Console:
        con = Tty8Console()
        self.assertFalse(con.drive_main(steps, **kwargs), "the kiosk loop must not end by itself")
        self.assertEqual(con.calls, [], "something tried to run a command")
        return con

    def test_kp01_enter_opens_the_prompt_but_never_confirms(self) -> None:
        # A held Enter is the first carriage return followed by auto-repeats of it.
        for prefix, label in (([], "RELOAD"), ([b"\x1b[C"], "REBOOT"), ([b"\x1b[C", b"\x1b[C"], "SHUTDOWN"), ([b"2", b"\x1b"], "REBOOT")):
            for enter in (b"\r", b"\n"):
                con = self.run_keys([*prefix, enter, enter, enter, enter])
                self.assertEqual(con.executed, [], f"Enter confirmed {label}")
                self.assertIn(f"CONFIRM {label}", con.drawn_footers()[-1])
        con = self.run_keys([b" ", b"\r", b" ", b"\n"])
        self.assertEqual(con.executed, [])

    def test_kp01_only_y_confirms_and_n_or_esc_cancels(self) -> None:
        for steps, expected in (
            ([b"1", b"y"], ["reload"]),
            ([b"r", b"Y"], ["reload"]),
            ([b"2", b"Y"], ["reboot"]),
            ([b"3", b"y"], ["shutdown"]),
            ([b"\r", b"y"], ["reload"]),
            ([b"\t", b" ", b"y"], ["reboot"]),
            ([b"2", b"n", b"y"], []),
            ([b"3", b"\x1b", b"Y"], []),
            ([b"y", b"Y"], []),
        ):
            con = self.run_keys(list(steps))
            self.assertEqual(con.executed, expected, f"keys {steps!r}")

    def test_kp01_keys_typed_during_an_action_are_discarded(self) -> None:
        con = Tty8Console()
        con.typed_during_action = b"2"
        self.assertFalse(con.drive_main([b"1", b"y", b"", b"y", b""]))
        self.assertEqual(con.executed, ["reload"], "a key typed while the reload ran armed the next action")
        after_action = con.drawn_footers()[3:]
        self.assertTrue(after_action)
        for footer in after_action:
            self.assertEqual(footer, STATUS)
        self.assertEqual(con.calls, [])

    def test_kp01_a_failing_flush_does_not_end_the_kiosk(self) -> None:
        # The flush after an action is guarded: on a tty that refuses it the loop goes on and still obeys Y.
        con = Tty8Console()
        flushed: list[int] = []

        def failing_tcflush(_fd: int, queue: int) -> None:
            flushed.append(queue)
            raise termios.error(5, "Input/output error")

        names = {name: getattr(termios, name) for name in dir(termios) if not name.startswith("_")}
        con.mod.termios = types.SimpleNamespace(**{**names, "tcflush": failing_tcflush})
        self.assertFalse(con.drive_main([b"1", b"y", b"2", b"y", b""]), "the kiosk loop must not end by itself")
        self.assertEqual(con.executed, ["reload", "reboot"])
        self.assertEqual(flushed, [termios.TCIFLUSH, termios.TCIFLUSH])
        self.assertEqual(con.calls, [])

    def test_kp01_prompt_names_y_as_the_only_confirm_key(self) -> None:
        con = Tty8Console()
        for cols in (120, 160, 240):
            for idx, (_key, _label, full_desc) in enumerate(con.mod.ACTIONS):
                prompt = con.footer(cols, confirm_idx=idx).strip()
                self.assertEqual(prompt, f"CONFIRM {full_desc}?   [Y] = Confirm   [N / Esc] = Cancel")
        for cols, _rows in SIZES:
            for idx in range(3):
                self.assertNotIn("Enter", con.footer(cols, confirm_idx=idx))

    def test_kp01_narrow_prompt_keeps_the_agreed_legend_wherever_it_fits(self) -> None:
        # Both consoles end the prompt with the same legend. A prompt too wide for the screen first
        # loses the bracketed part of its description, and only then takes the compact legend.
        con = Tty8Console()
        legend = "[Y] = Confirm   [N / Esc] = Cancel"
        reload_desc, reboot_desc, shutdown_desc = (a[2] for a in con.mod.ACTIONS)
        for cols in (80, 96, 103):
            self.assertEqual(con.footer(cols, confirm_idx=0).strip(), f"CONFIRM RELOAD ALL AI MODELS?   {legend}", f"{cols} columns")
        self.assertEqual(con.footer(104, confirm_idx=0).strip(), f"CONFIRM {reload_desc}?   {legend}")
        self.assertEqual(con.footer(80, confirm_idx=1).strip(), f"CONFIRM {reboot_desc}?   {legend}")
        # The shutdown description has nothing to drop, so below 86 columns only the compact legend fits.
        for cols in (80, 85):
            self.assertEqual(con.footer(cols, confirm_idx=2).strip(), f"CONFIRM {shutdown_desc}?  [Y]=Yes  [N/Esc]=No", f"{cols} columns")
        self.assertEqual(con.footer(86, confirm_idx=2).strip(), f"CONFIRM {shutdown_desc}?   {legend}")

    def test_kp03_an_armed_confirmation_is_drawn_over_a_status_line(self) -> None:
        con = Tty8Console()
        status = (con.mod.BG_OK, STATUS)
        for cols in (80, 120, 240):
            self.assertIn("CONFIRM REBOOT THIS COMPUTER NOW?", con.footer(cols, confirm_idx=1, status=status))
            self.assertEqual(con.footer(cols, status=status).strip(), STATUS)

    def test_kp03_prompt_shows_inside_the_status_window_of_the_last_action(self) -> None:
        con = self.run_keys([b"1", b"y", b"2", b"n", b"\r"])
        footers = con.drawn_footers()
        self.assertEqual(con.executed, ["reload"])
        self.assertEqual(footers[3], STATUS)  # after the reload
        self.assertIn("CONFIRM REBOOT THIS COMPUTER NOW?", footers[4])  # '2' pressed while the status shows
        self.assertEqual(footers[5], STATUS)  # cancelled: the status is back
        self.assertIn("CONFIRM REBOOT THIS COMPUTER NOW?", footers[6])  # Enter on the highlighted action


@needs_keystone_scripts
class Tty8KioskContractTests(unittest.TestCase):
    """AGENTS.md rule 5 after the changes: exact frames, three actions only, no way out of the kiosk."""

    def assert_three_action_footer(self, frame: list[str], cols: int) -> None:
        self.assertEqual(strip_ansi(frame[-2]), "-" * cols)
        bar = strip_ansi(frame[-1])
        labels = BUTTON_RE.findall(bar)
        self.assertEqual(len(labels), 3, bar)
        self.assertRegex(labels[0], r"^1 / R : RELOAD (ALL )?MODELS$")
        self.assertRegex(labels[1], r"^2 / B : REBOOT( COMPUTER)?$")
        self.assertEqual(labels[2], "3 / S : SHUTDOWN")
        rest = BUTTON_RE.sub("", bar).replace("(Arrows+Enter or 1/2/3)", "")
        self.assertEqual(rest.strip(), "", f"something besides the three actions is in the footer: {bar!r}")

    def test_frames_are_exact_and_the_footer_has_only_the_three_actions(self) -> None:
        con = Tty8Console()
        self.assertEqual([a[0] for a in con.mod.ACTIONS], ["reload", "reboot", "shutdown"])
        for cols, rows in SIZES:
            for n_gpus in (1, 2):
                for badges_ok in (True, False):
                    frame = con.frame(cols, rows, n_gpus, badges_ok)
                    self.assertEqual(len(frame), rows, f"{cols}x{rows}")
                    for line in frame:
                        self.assertEqual(len(strip_ansi(line)), cols, f"{cols}x{rows}: {strip_ansi(line)!r}")
                    self.assert_three_action_footer(frame, cols)
            for idx in range(3):
                for status in (None, (con.mod.BG_OK, STATUS)):
                    frame = con.frame(cols, rows, confirm_idx=idx, status=status)
                    self.assertEqual(len(frame), rows)
                    for line in frame:
                        self.assertEqual(len(strip_ansi(line)), cols)
        self.assertEqual(con.calls, [])

    def test_once_prints_one_frame_of_the_requested_size_and_runs_nothing(self) -> None:
        for args, (cols, rows) in ((["--width", "100", "--height", "37"], (100, 37)), (["--width", "60", "--height", "10"], (80, 24)), ([], (132, 43))):
            con = Tty8Console()
            con.mod.get_live_term_size = lambda *_a, **_k: (132, 43)
            con.mod.time = types.SimpleNamespace(sleep=lambda _s: None, monotonic=time.monotonic, time=time.time)
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", ["keystone-console", "--once", *args]), contextlib.redirect_stdout(buf):
                self.assertEqual(con.mod.main(), 0)
            lines = buf.getvalue().split("\n")
            self.assertEqual(lines.pop(), "")
            self.assertEqual(len(lines), rows)
            for line in lines:
                self.assertEqual(len(strip_ansi(line)), cols)
            self.assert_three_action_footer(lines, cols)
            self.assertEqual((con.executed, con.calls), ([], []))

    def test_kiosk_mode_has_no_exit_key_and_no_signal_escape(self) -> None:
        escapes = [b"q", b"Q", b"\x03", b"\x04", b"\x1a", b"\x1c", b"\x1b", b":", b"!", b"x", b"\x1b[A", b"\x1b[21~", b"\x1bOP", b"y", b"n"]
        con = Tty8Console()
        self.assertFalse(con.drive_main(escapes + [b""]), "a key ended the kiosk loop")
        self.assertEqual((con.executed, con.calls), ([], []))
        self.assertEqual(sorted(con.ignored_signals), sorted([signal.SIGINT, signal.SIGQUIT, signal.SIGTSTP]))
        self.assertEqual(set(con.isig_seen), {False}, "ISIG must stay off on the kiosk tty")
        for footer in con.drawn_footers():
            self.assertEqual(len(BUTTON_RE.findall(footer)), 3, footer)
        # Outside kiosk mode q does end the loop, so the kiosk result above is not an artefact of the harness.
        self.assertTrue(Tty8Console().drive_main([b"q", b""], kiosk=False))


@needs_keystone_scripts
class Tty8LayoutTests(unittest.TestCase):
    """KP-07: the header keeps its clock and badges and the prompt is never cut.

    Body: one column cuts no line from 128 columns. From 156 to 213 columns it is used only where it
    has the rows for the full model table; a lower screen keeps the two panes it had before the fix,
    whose left pane still cuts line ends at those widths. The 80-column body is unchanged.
    """

    def cut_rows(self, frame: list[str]) -> list[str]:
        return [strip_ansi(line).rstrip() for line in frame if "~" in strip_ansi(line)]

    def test_kp07_header_keeps_its_clock_and_badges_at_every_size(self) -> None:
        con = Tty8Console()
        for cols, rows in SIZES + ((105, 30), (132, 43), (213, 50), (214, 50)):
            for badges_ok in (True, False):
                frame = con.frame(cols, rows, badges_ok=badges_ok)
                h1, h2 = strip_ansi(frame[0]), strip_ansi(frame[1])
                self.assertNotIn("~", h1 + h2, f"{cols}x{rows}: header cut")
                self.assertRegex(h1, r"\d\d:\d\d:\d\d\s*$", f"{cols}x{rows}: no time of day")
                badge = "OK" if badges_ok else "WAIT"
                self.assertRegex(h2, rf"(AI-Port|P)\[{badge}\]\s*$", f"{cols}x{rows}: no AI-Port badge")
        # The wide form is still used where it fits, and a long host name falls back instead of being cut.
        self.assertIn("KEYSTONE AI + GPU CONSOLE (TTY8)", strip_ansi(con.frame(240, 67)[0]))
        con.mod.socket = types.SimpleNamespace(gethostname=lambda: "h" * 200)
        h1 = strip_ansi(con.frame(240, 67)[0])
        self.assertNotIn("~", h1)
        self.assertIn("KEYSTONE CONSOLE (TTY8)", h1)

    def test_kp07_long_protect_name_is_shortened_and_the_badges_stay(self) -> None:
        con = Tty8Console()
        name = "UniFi Dream Machine Pro Max Rack 2 Basement"
        for badges_ok in (True, False):
            snap = con.snapshot(badges_ok=badges_ok)
            snap.ks["control"]["consoleName"] = name
            badge = "OK" if badges_ok else "WAIT"
            shown: dict[int, str] = {}
            for cols in (80, 96, 107, 108, 120, 166, 167, 240):
                h2 = strip_ansi(con.mod.render_frame(cols, 45, "i9-14900K", 32, snap, 0, 0, None, None)[1])
                self.assertEqual(len(h2), cols)
                self.assertRegex(
                    h2, rf"(K|AI-Key)\[{badge}\] (DB|Search-DB)\[{badge}\] (P|AI-Port)\[{badge}\]\s*$", f"{cols} columns: a badge is cut off"
                )
                self.assertIn(name if name in h2 else "~(7.4.119)", h2, f"{cols} columns: the name is neither whole nor marked as shortened")
                shown[cols] = h2
            self.assertIn(" | UniFi Dr", shown[80])
            self.assertNotIn(name, shown[80])
            self.assertEqual(shown[80], shown[80].rstrip(), "the name is shortened by more than the line needs")
            # The whole narrow line is 108 characters with OK badges and six more with WAIT badges.
            self.assertNotIn(name, shown[107])
            self.assertEqual(name in shown[108], badges_ok)
            self.assertNotIn("~", shown[120])
            self.assertIn(f"Protect: {name} (v7.4.119)", shown[240])  # the wide form, where it fits

    def test_kp07_no_body_line_is_cut_from_128_columns(self) -> None:
        con = Tty8Console()
        for cols, rows in ((128, 48), (132, 43), (160, 45), (160, 60), (213, 50)):
            for n_gpus in (1, 2):
                for badges_ok in (True, False):
                    self.assertEqual(self.cut_rows(con.frame(cols, rows, n_gpus, badges_ok)), [], f"{cols}x{rows}, {n_gpus} GPU")
        # 175x42 has the rows for one column with one GPU only; with two it keeps the two panes (next test).
        self.assertEqual(self.cut_rows(con.frame(175, 42, 1)), [], "175x42, 1 GPU")
        # Two GPUs only: the process list of one GPU that carries all three services still does not fit
        # below 122 columns, nor in the two-pane layout below 247 columns (the same as before the fix).
        for cols, rows in ((120, 34), (214, 50), (240, 67), (320, 45), (320, 90)):
            self.assertEqual(self.cut_rows(con.frame(cols, rows, 2)), [], f"{cols}x{rows}, 2 GPUs")

    def test_kp07_wide_screens_keep_the_full_model_table_and_the_camera_table(self) -> None:
        # 156-213 columns showed the model table with its ERR and LAST columns from 35 rows before the
        # fix; the single column must not trade them, or the camera table, for uncut lines.
        con = Tty8Console()
        for cols in (156, 160, 175, 200, 213):
            for rows in range(35, 61):
                for n_gpus in (1, 2):
                    text = "\n".join(strip_ansi(line) for line in con.frame(cols, rows, n_gpus))
                    self.assertRegex(text, r"MODEL\s+ENGINE\s+STATE\s+RUNS\s+ERR\s+LAST", f"{cols}x{rows}, {n_gpus} GPU: two-up model table")
                    self.assertIn("== CAMERAS", text, f"{cols}x{rows}, {n_gpus} GPU: no camera table")

    def test_kp07_from_214_columns_the_two_panes_stay_at_every_height(self) -> None:
        # From 214 columns, the live tty8 (320x45) included, the layout is the one from before the fix:
        # two panes at every height. Row 3 then carries the first section header of both panes.
        con = Tty8Console()
        for cols in (214, 240, 320):
            for rows in (25, 34, 45, 50, 51, 67, 90):
                for n_gpus in (1, 2):
                    row3 = strip_ansi(con.frame(cols, rows, n_gpus)[3])
                    self.assertRegex(row3, r"^== CPU & SYSTEM =+ +\| == AI MODELS ", f"{cols}x{rows}, {n_gpus} GPU: not two panes")
        # Below 156 columns there is one column at every height, as before.
        for cols, rows in ((155, 25), (155, 45), (155, 90), (128, 48)):
            self.assertNotIn("| == AI MODELS", strip_ansi(con.frame(cols, rows)[3]), f"{cols}x{rows}")

    def test_kp07_one_column_starts_exactly_where_the_full_model_table_fits(self) -> None:
        # 14 models: one GPU needs 41 rows for one column with the full table, two GPUs need 43.
        con = Tty8Console()
        for n_gpus, first in ((1, 41), (2, 43)):
            for cols in (156, 175, 213):
                self.assertIn("| == AI MODELS", strip_ansi(con.frame(cols, first - 1, n_gpus)[3]), f"{cols}x{first - 1}, {n_gpus} GPU")
                self.assertNotIn("| == AI MODELS", strip_ansi(con.frame(cols, first, n_gpus)[3]), f"{cols}x{first}, {n_gpus} GPU")
        # 16 models, two GPUs, 51 rows: the top section takes its long form there and leaves 27 rows,
        # one too few for the full table, so the two panes stay.
        snap = con.snapshot(2)
        snap.models.extend([dict(snap.models[-1]), dict(snap.models[-1])])
        self.assertEqual(len(snap.models), 16)
        for rows, two_pane in ((50, False), (51, True), (52, False)):
            frame = [strip_ansi(line) for line in con.mod.render_frame(175, rows, "i9-14900K", 32, snap, 0, 0, None, None)]
            self.assertEqual("| == AI MODELS" in frame[3], two_pane, f"175x{rows}, 16 models")
            self.assertRegex("\n".join(frame), r"MODEL\s+ENGINE\s+STATE\s+RUNS\s+ERR\s+LAST", f"175x{rows}, 16 models")

    def test_kp07_confirmation_prompt_fits_every_width(self) -> None:
        con = Tty8Console()
        for cols in sorted({c for c, _r in SIZES} | {96, 104, 105, 113}):
            for idx in range(3):
                prompt = con.footer(cols, confirm_idx=idx)
                self.assertEqual(len(prompt), cols)
                self.assertNotIn("~", prompt, f"{cols} columns: prompt cut")
                self.assertRegex(prompt.strip(), r"^CONFIRM .+\?\s+\[Y\] ?= ?(Confirm|Yes)\s+\[N ?/ ?Esc\] ?= ?(Cancel|No)$")

    def drawn(self, con: Tty8Console, frame: list[str]) -> list[str]:
        """What draw_lines() writes for a frame, split into its rows."""
        written: list[str] = []
        con.mod.sys = types.SimpleNamespace(stdout=types.SimpleNamespace(write=written.append, flush=lambda: None))
        con.mod.draw_lines(frame)
        out = "".join(written)
        self.assertTrue(out.startswith("\033[H") and out.endswith("\033[J"))
        return out[3:-3].split("\n")

    def test_kp07_frame_draw_sends_no_erase_to_end_of_line(self) -> None:
        con = Tty8Console()
        for cols, rows in ((80, 25), (320, 45)):
            frame = con.frame(cols, rows)
            self.assertTrue(all(line.isascii() for line in frame))
            self.assertEqual(self.drawn(con, frame), frame)  # nothing added, so no ESC[K

    def test_kp07_only_a_line_with_a_non_ascii_character_keeps_the_erase(self) -> None:
        # The console counts code points, and the kernel console gives a double-width or zero-width
        # character its real width. Such a line may not fill its row, so it keeps the erase it always had.
        con = Tty8Console()
        snap = con.snapshot()
        cams = snap.ks["aiport"]["pairedCameras"]
        cams[2]["name"] = "Garage \u8eca"  # a CJK character: two cells
        cams[7]["name"] = "Cafe\u0301 Patio"  # a combining acute accent: no cell of its own
        for cols, rows in ((128, 48), (240, 67), (320, 45)):
            frame = con.mod.render_frame(cols, rows, "i9-14900K", 32, snap, 0, 0, None, None)
            drawn = self.drawn(con, frame)
            self.assertEqual([line.removesuffix("\033[K") for line in drawn], frame)
            erased = [strip_ansi(line) for line in drawn if line.endswith("\033[K")]
            self.assertEqual(len(erased), 2, f"{cols}x{rows}: {erased!r}")
            self.assertIn(" 3 Garage \u8eca", erased[0])
            self.assertIn(" 8 Cafe\u0301 Patio", erased[1])


def flow_calls_while_a_write_is_in_flight(mod) -> list[int]:
    """What the watchdog of `mod` does to a tty that somebody is writing to when it looks.

    The kernel reports a tty as not writable while output is stopped and also while any write() to it is in flight.
    Here a write is in flight: the tty is not writable now and writable a tenth of a second later.
    """
    looks: list[float | None] = []
    flow: list[int] = []
    looked = threading.Event()

    def writable_a_moment_later(_rlist, wlist, _xlist, timeout=None):
        looks.append(timeout)
        return ([], list(wlist) if timeout is None or timeout >= 0.1 else [], [])

    def nap(_seconds: float) -> None:
        if looks:
            looked.set()
            raise SystemExit  # ends the watchdog thread without a traceback

    mod.select = types.SimpleNamespace(select=writable_a_moment_later)
    mod.termios = types.SimpleNamespace(
        tcflow=lambda _fd, action: flow.append(action), TCOOFF=termios.TCOOFF, TCOON=termios.TCOON, error=termios.error
    )
    mod.time = types.SimpleNamespace(sleep=nap, monotonic=time.monotonic, time=time.time)
    mod._keep_tty_running(77)
    if not looked.wait(3.0):
        raise AssertionError("the watchdog loop did not run")
    return flow


@needs_keystone_scripts
class Tty8ScrollLockTests(unittest.TestCase):
    """KP-05: output stopped in the kernel is started again."""

    def writable(self, fd: int) -> bool:
        return bool(select.select([], [fd], [], 0)[1])

    def wait_for(self, predicate, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def start_watchdog(self, con: Tty8Console, fd: int) -> threading.Thread:
        stop = threading.Event()

        def fast_sleep(_seconds: float) -> None:
            if stop.is_set():
                raise SystemExit  # ends the watchdog thread without a traceback
            time.sleep(0.02)

        con.mod.time = types.SimpleNamespace(sleep=fast_sleep, monotonic=time.monotonic, time=time.time)
        before = set(threading.enumerate())
        con.mod._keep_tty_running(fd)
        started = [t for t in threading.enumerate() if t not in before]
        self.assertEqual(len(started), 1)
        self.addCleanup(started[0].join, 3.0)
        self.addCleanup(stop.set)  # registered before the assertion below, so a failing run still ends the thread
        self.assertTrue(started[0].daemon, "the watchdog must not keep the kiosk process alive")
        return started[0]

    def test_kp05_stopped_output_is_started_again(self) -> None:
        con = Tty8Console()
        self.assertTrue(hasattr(con.mod, "_keep_tty_running"), "the console has nothing that restarts a stopped tty")
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        attrs = termios.tcgetattr(slave)
        attrs[0] |= termios.IXON
        termios.tcsetattr(slave, termios.TCSANOW, attrs)
        # Ctrl+S with IXON stops the tty through the kernel's stop_tty(), the path Scroll Lock takes on a VT.
        os.write(master, b"\x13")
        if not self.wait_for(lambda: not self.writable(slave)):
            self.skipTest("this kernel's pty did not stop its output on Ctrl+S")
        self.start_watchdog(con, slave)
        self.assertTrue(self.wait_for(lambda: self.writable(slave)), "output stayed stopped")
        os.write(slave, b"frame")
        self.assertEqual(os.read(master, 16), b"frame")

    def test_a_write_in_flight_is_not_taken_for_stopped_output(self) -> None:
        flow = flow_calls_while_a_write_is_in_flight(Tty8Console().mod)
        self.assertEqual(flow, [], "the watchdog stopped and restarted output that nobody had stopped")

    def test_kp05_watchdog_survives_an_unusable_descriptor(self) -> None:
        con = Tty8Console()
        self.assertTrue(hasattr(con.mod, "_keep_tty_running"))
        thread = self.start_watchdog(con, -1)
        time.sleep(0.2)
        self.assertTrue(thread.is_alive())

    def test_kp05_watchdog_is_started_before_the_first_write(self) -> None:
        # Output stopped while the kiosk starts blocks its first write; nothing after that write would run.
        con = Tty8Console()
        con.drive_main([b""], kiosk=True)
        self.assertEqual(con.writes_before_watchdog, [0], "the first write can block before the watchdog exists")

    def test_kp05_a_watchdog_that_is_no_daemon_fails_the_test_and_is_still_stopped(self) -> None:
        # A thread that is not a daemon keeps the interpreter alive, so the helper must end it even
        # when its own daemon assertion fails; otherwise the failing test run never exits.
        con = Tty8Console()
        self.assertTrue(hasattr(con.mod, "_keep_tty_running"))
        real_thread = threading.Thread
        con.mod.threading = types.SimpleNamespace(Thread=lambda **kwargs: real_thread(**{**kwargs, "daemon": False}))
        before = set(threading.enumerate())

        def end_thread(_seconds: float) -> None:
            raise SystemExit

        try:
            with self.assertRaisesRegex(AssertionError, "must not keep the kiosk process alive"):
                self.start_watchdog(con, -1)
            self.doCleanups()
            self.assertEqual([t for t in threading.enumerate() if t not in before], [], "the helper left its thread running")
        finally:
            con.mod.time = types.SimpleNamespace(sleep=end_thread)  # whatever the helper did, this run must end

    def test_kp05_watchdog_looks_at_least_once_a_second(self) -> None:
        # A stopped screen has to come back within about a second, not after a long nap.
        con = Tty8Console()
        self.assertTrue(hasattr(con.mod, "_keep_tty_running"))
        naps: list[float] = []
        done = threading.Event()

        def nap(seconds: float) -> None:
            naps.append(seconds)
            if len(naps) >= 3:
                done.set()
                raise SystemExit  # ends the watchdog thread without a traceback

        con.mod.time = types.SimpleNamespace(sleep=nap, monotonic=time.monotonic, time=time.time)
        con.mod._keep_tty_running(-1)
        self.assertTrue(done.wait(3.0), "the watchdog loop did not run")
        self.assertTrue(all(0.0 < seconds <= 1.0 for seconds in naps), naps)

    def test_kp05_only_kiosk_mode_starts_the_watchdog(self) -> None:
        con = Tty8Console()
        con.drive_main([b""], kiosk=True)
        self.assertEqual(con.watchdog_fds, [con.slave], "kiosk mode did not start the watchdog on its output tty")
        con = Tty8Console()
        con.drive_main([b""], kiosk=False)
        self.assertEqual(con.watchdog_fds, [])


REFUSAL = "Failed to set wall message, ignoring: Access denied\nCall to PowerOff failed: Operation denied due to active block inhibitor\n"
# logind's answer while an earlier request is still being carried out: no refusal, the machine IS going down.
UNDER_WAY = "Call to Reboot failed: Action poweroff already in progress, refusing requested reboot operation.\n"
GOING_DOWN = "A SHUTDOWN, REBOOT OR SLEEP IS ALREADY UNDER WAY..."


@needs_keystone_scripts
class Tty8ThirdReviewTests(unittest.TestCase):
    """Final review of the kiosk: the prompt before a slow sample, and action results that say what happened."""

    def real_action_module(self, result, *, power_button_helper: bool = True):
        """A console module whose execute_action is the real one; every command goes to `result(argv)`."""
        mod = load_module_from_path(f"keystone_tty8_console_real_action_{next(_SEQ)}", TTY8_CONSOLE)
        self.calls: list = []
        mod.subprocess = _refusing_subprocess(self.calls)
        mod.KEYSTONE_DIR = "/nonexistent/keystone-dir-of-the-test"
        self.commands: list[tuple[list[str], int]] = []

        def run(argv: list[str], timeout: int = 120):
            self.commands.append((list(argv), timeout))
            return result(argv)

        mod.run_privileged_cmd = run
        installed = {"/usr/local/bin/keystone-powerbtn": power_button_helper}
        mod.Path = lambda path: types.SimpleNamespace(is_file=lambda: installed.get(str(path), False))
        return mod

    def test_a_sample_never_sits_between_the_arming_key_and_its_prompt(self) -> None:
        # On this clock a loop pass takes 0.3 s and a sample is due every 1.5 s: one pass in five takes a sample.
        # The key is typed at every phase of that cycle; the frame after it has to be the prompt, never a sample.
        for key in (b"1", b"2", b"3", b"\r"):
            sampled_after_the_prompt = []
            for idle_passes in range(7):
                con = Tty8Console()
                clock = [1000.0]
                con.mod.time = types.SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _s: None, time=time.time)
                take_snapshot = con.mod.gather_snapshot

                def sample(sampler, _take=take_snapshot, _con=con):
                    _con.frames.append("<sample>")
                    return _take(sampler)

                con.mod.gather_snapshot = sample
                con.drive_main([b""] * idle_passes + [key, b"", b""], on_pass=lambda: clock.__setitem__(0, clock[0] + 0.3))
                self.assertEqual(con.calls, [])
                order = []
                for written in con.frames:
                    if written == "<sample>":
                        order.append("sample")
                    elif written.startswith("\033[H"):
                        order.append("prompt" if "= Confirm" in strip_ansi(written).split("\n")[-1] else "frame")
                with self.subTest(key=key, idle_passes=idle_passes):
                    self.assertIn("prompt", order)
                    first = order.index("prompt")
                    self.assertEqual(order[first - 1], "frame", f"a sample ran before the prompt was drawn: {order}")
                    sampled_after_the_prompt.append("sample" in order[first:])
            # The sample is put off, not dropped: at some phase it is taken while the prompt is still up.
            self.assertIn(True, sampled_after_the_prompt, "no sample came due in this test: its clock proves nothing")

    def test_a_failed_reload_always_has_a_line_to_show(self) -> None:
        for out, err, shown in (
            ("", "\n", "reload failed"), ("", "   ", "reload failed"), ("\n \n", "", "reload failed"), ("", "", "reload failed"),
            (None, None, "reload failed"), ("written to stdout\n", "\n", "written to stdout"),
            ("stdout\n", "pulling\nno such service: keystone\n \n", "no such service: keystone"),
            ("", "daemon \x1b[2J\x07said\tno", "daemon ?[2J?said?no"),
            ("", "k" * 90, "k" * 58),
        ):
            mod = self.real_action_module(
                lambda argv, out=out, err=err: subprocess.CompletedProcess(argv, 1 if "--force-recreate" in argv else 0, out, err)
            )
            with self.subTest(out=out, err=err):
                self.assertEqual(mod.execute_action("reload"), (mod.BG_DANGER, f"RELOAD ERROR: {shown}"))
                self.assertEqual(self.calls, [])
                self.assertTrue(any("--force-recreate" in argv for argv, _timeout in self.commands))

    def test_command_output_that_is_not_utf8_is_read_all_the_same(self) -> None:
        mod = load_module_from_path(f"keystone_tty8_console_decode_{next(_SEQ)}", TTY8_CONSOLE)

        def run(argv: list[str], **kwargs):
            return subprocess.run(argv[argv.index(sys.executable):], **kwargs)  # without the sudo prefix

        mod.subprocess = types.SimpleNamespace(
            run=run, CompletedProcess=subprocess.CompletedProcess, TimeoutExpired=subprocess.TimeoutExpired
        )
        odd = "import sys; sys.stdout.buffer.write(b'caf\\xe9: boom'); sys.stderr.buffer.write(b'\\xff no')"
        res = mod.run_privileged_cmd([sys.executable, "-B", "-c", odd], timeout=30)
        self.assertEqual((res.returncode, res.stdout, res.stderr), (0, "caf�: boom", "� no"))

    def test_a_reboot_or_shutdown_that_did_not_happen_is_not_announced(self) -> None:
        helper = ["/usr/bin/python3", "/usr/local/bin/keystone-powerbtn", "--announce-and-poweroff"]
        cases = (
            # action, helper installed, exit status, stderr, the command, what the screen says
            ("reboot", True, 0, "", ["/usr/bin/systemctl", "reboot"], ("BG_WARN", "REBOOTING COMPUTER...")),
            ("reboot", True, 1, REFUSAL, ["/usr/bin/systemctl", "reboot"],
             ("BG_DANGER", "NOT REBOOTING: Call to PowerOff failed: Operation denied due to active bl")),
            ("reboot", True, 1, "sudo: a password is required\n", ["/usr/bin/systemctl", "reboot"],
             ("BG_DANGER", "NOT REBOOTING: sudo: a password is required")),
            ("reboot", True, 124, "timed out after 15s", ["/usr/bin/systemctl", "reboot"], ("BG_DANGER", "NOT REBOOTING: timed out after 15s")),
            ("reboot", True, 1, " \n", ["/usr/bin/systemctl", "reboot"], ("BG_DANGER", "NOT REBOOTING: refused")),
            ("reboot", True, 1, "no \x1b[2Jway", ["/usr/bin/systemctl", "reboot"], ("BG_DANGER", "NOT REBOOTING: no ?[2Jway")),
            # Killed by a signal: the shutdown that the command asked for ends it that way.
            ("reboot", True, -15, "", ["/usr/bin/systemctl", "reboot"], ("BG_WARN", "REBOOTING COMPUTER...")),
            ("shutdown", True, 0, "", helper, ("BG_DANGER", "SHUTTING DOWN COMPUTER...")),
            ("shutdown", True, 124, "timed out after 15s", helper, ("BG_DANGER", "NOT SHUTTING DOWN: timed out after 15s")),
            ("shutdown", True, 127, "[Errno 2] No such file or directory: '/usr/bin/python3'", helper,
             ("BG_DANGER", "NOT SHUTTING DOWN: [Errno 2] No such file or directory: '/usr/bin/python3'")),
            ("shutdown", True, -15, "", helper, ("BG_DANGER", "SHUTTING DOWN COMPUTER...")),
            ("shutdown", False, 0, "", ["/usr/bin/systemctl", "poweroff"], ("BG_DANGER", "SHUTTING DOWN COMPUTER...")),
            ("shutdown", False, 1, REFUSAL, ["/usr/bin/systemctl", "poweroff"],
             ("BG_DANGER", "NOT SHUTTING DOWN: Call to PowerOff failed: Operation denied due to active bl")),
            ("reboot", True, 1, UNDER_WAY, ["/usr/bin/systemctl", "reboot"], ("BG_WARN", GOING_DOWN)),
            ("shutdown", False, 1, UNDER_WAY, ["/usr/bin/systemctl", "poweroff"], ("BG_WARN", GOING_DOWN)),
            ("reboot", True, 1, "There's already a shutdown or sleep operation in progress\n", ["/usr/bin/systemctl", "reboot"],
             ("BG_WARN", GOING_DOWN)),
        )
        for action, installed, status, err, command, (style, text) in cases:
            mod = self.real_action_module(
                lambda argv, status=status, err=err: subprocess.CompletedProcess(argv, status, "", err), power_button_helper=installed
            )
            with self.subTest(action=action, installed=installed, status=status, err=err):
                self.assertEqual(mod.execute_action(action), (getattr(mod, style), text))
                self.assertEqual(self.commands, [(command, 15)])
                self.assertEqual(self.calls, [])

    def test_keys_that_arm_nothing_do_not_put_the_sample_off(self) -> None:
        # A held arrow or Tab key repeats faster than the 0.35 s the prompt is given.
        for key in (b"\t", b"\x1b[C", b"x"):
            con = Tty8Console()
            clock = [1000.0]
            con.mod.time = types.SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda _s: None, time=time.time)
            sampled: list[float] = []
            take_snapshot = con.mod.gather_snapshot
            con.mod.gather_snapshot = lambda sampler, _take=take_snapshot: sampled.append(clock[0]) or _take(sampler)
            con.drive_main([key] * 60, on_pass=lambda: clock.__setitem__(0, clock[0] + 0.1))  # 6 s of a held key
            self.assertEqual(con.calls, [])
            with self.subTest(key=key):
                self.assertGreaterEqual(len(sampled), 5, f"the sample due every 1.5 s was put off: {sampled}")

    def test_the_longest_result_line_fits_the_narrowest_screen(self) -> None:
        con = Tty8Console()
        res = subprocess.CompletedProcess([], 1, "", "x" * 200)
        for prefix in ("RELOAD ERROR: ", "NOT REBOOTING: ", "NOT SHUTTING DOWN: "):
            msg = prefix + con.mod.last_line(res, "refused")
            footer = con.footer(80, status=(con.mod.BG_DANGER, msg))
            self.assertEqual(len(footer), 80)
            self.assertIn(f" {msg} ", footer)


class Tty1RefusedActionTests(unittest.TestCase):
    """A reboot or shutdown that systemd refuses, or that never started, is not announced as under way."""

    HELPER = ["/usr/bin/python3", "/usr/local/bin/keystone-powerbtn", "--announce-and-poweroff"]

    def action(self, key: str, status: int, err: str = "", out: str = "", *, helper: bool = True):
        from test_review2_tty1_console import Console  # the tty1 harness: a console module with every command stubbed

        con = Console(self, setup_completed=True)
        con.run_priv.result = lambda argv, timeout=180: subprocess.CompletedProcess(argv, status, out, err)
        real = Path.is_file

        def is_file(path: Path, *args, **kwargs) -> bool:
            return helper if str(path) == "/usr/local/bin/keystone-powerbtn" else real(path, *args, **kwargs)

        with mock.patch.object(Path, "is_file", is_file):
            result = con.real_execute_action(con.paths, key)  # run_privileged is the harness's recorder
        return con, result

    def test_reboot(self) -> None:
        command = ((["/usr/bin/systemctl", "reboot"],), {"timeout": 15})
        for status, err, style, text in (
            (0, "", "BG_WARN", "REBOOTING APPLIANCE..."),
            (1, REFUSAL, "BG_DANGER", "NOT REBOOTING: Call to PowerOff failed: Operation denied due to active bl"),
            (124, "timed out after 15s", "BG_DANGER", "NOT REBOOTING: timed out after 15s"),
            (127, "[Errno 2] No such file or directory: '/usr/bin/sudo'", "BG_DANGER", "NOT REBOOTING: [Errno 2] No such file or directory: '/usr/bin/sudo'"),
            (1, "\n \n", "BG_DANGER", "NOT REBOOTING: refused"),
            (1, "no \x1b[2J\x07way", "BG_DANGER", "NOT REBOOTING: no ?[2J?way"),
            (-15, "", "BG_WARN", "REBOOTING APPLIANCE..."),  # killed by the shutdown it asked for
        ):
            with self.subTest(status=status, err=err):
                con, result = self.action("reboot", status, err)
                self.assertEqual(result, (getattr(con.tui, style), text))
                self.assertEqual(con.run_priv.calls, [command])

    def test_the_reason_shown_is_what_the_command_wrote_to_stderr(self) -> None:
        con, result = self.action("reboot", 1, REFUSAL, out="Broadcast message from root\n")
        self.assertEqual(result, (con.tui.BG_DANGER, "NOT REBOOTING: Call to PowerOff failed: Operation denied due to active bl"))
        con, result = self.action("shutdown", 1, " \n", out="only on stdout\n")
        self.assertEqual(result, (con.tui.BG_DANGER, "NOT SHUTTING DOWN: only on stdout"))

    def test_shutdown_through_the_power_button_helper(self) -> None:
        command = ((self.HELPER,), {"timeout": 25})
        for status, err, text in (
            (0, "", "SHUTTING DOWN APPLIANCE..."),
            (1, REFUSAL, "NOT SHUTTING DOWN: Call to PowerOff failed: Operation denied due to active bl"),
            (124, "timed out after 25s", "NOT SHUTTING DOWN: timed out after 25s"),
            (1, "", "NOT SHUTTING DOWN: refused"),
            (-15, "", "SHUTTING DOWN APPLIANCE..."),
        ):
            with self.subTest(status=status, err=err):
                con, result = self.action("shutdown", status, err)
                self.assertEqual(result, (con.tui.BG_DANGER, text))
                self.assertEqual(con.run_priv.calls, [command])

    def test_shutdown_without_the_helper(self) -> None:
        command = ((["/usr/bin/systemctl", "poweroff"],), {"timeout": 15})
        for status, err, text in (
            (0, "", "SHUTTING DOWN APPLIANCE..."),
            (1, REFUSAL, "NOT SHUTTING DOWN: Call to PowerOff failed: Operation denied due to active bl"),
        ):
            with self.subTest(status=status):
                con, result = self.action("shutdown", status, err, helper=False)
                self.assertEqual(result, (con.tui.BG_DANGER, text))
                self.assertEqual(con.run_priv.calls, [command])

    def test_a_request_that_is_already_under_way_is_not_called_refused(self) -> None:
        for key, helper in (("reboot", True), ("shutdown", True), ("shutdown", False)):
            with self.subTest(key=key, helper=helper):
                con, result = self.action(key, 1, UNDER_WAY, helper=helper)
                self.assertEqual(result, (con.tui.BG_WARN, GOING_DOWN))

    def test_the_helper_gets_more_time_than_it_can_need(self) -> None:
        # The helper's own limits: 2 s for the mixer, 8 s for the sound, and 5 s for its banner after a refusal;
        # each process it has to kill may cost half a second more. Killed earlier, it would report nothing.
        source = APPLIANCE_POWERBTN.read_text(encoding="utf-8")
        for limit in ("_reap_procs(procs, timeout_s=2.0)", "_reap_procs(procs, timeout_s=8.0)", "time.sleep(5.0)"):
            self.assertEqual(source.count(limit), 1, limit)
        con, _result = self.action("shutdown", 0)
        self.assertGreaterEqual(con.run_priv.calls[0][1]["timeout"], 2.0 + 8.0 + 5.0 + 8 * 0.5)

    def test_the_longest_result_line_fits_80_columns(self) -> None:
        for key, prefix in (("reboot", "NOT REBOOTING: "), ("shutdown", "NOT SHUTTING DOWN: ")):
            con, (_style, msg) = self.action(key, 1, "x" * 200)
            self.assertEqual(msg, prefix + "x" * 58)
            self.assertLessEqual(len(f" {msg} "), 80)


class Tty1ScrollLockTests(unittest.TestCase):
    """The watchdog of the tty8 console (KP-05), in the appliance's tty1 console."""

    def console(self):
        from test_review2_tty1_console import Console  # the tty1 harness: a console module with every command stubbed

        return Console(self, setup_completed=True)

    def writable(self, fd: int) -> bool:
        return bool(select.select([], [fd], [], 0)[1])

    def wait_for(self, predicate, timeout: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def start_watchdog(self, tui, fd: int) -> threading.Thread:
        stop = threading.Event()

        def fast_sleep(_seconds: float) -> None:
            if stop.is_set():
                raise SystemExit  # ends the watchdog thread without a traceback
            time.sleep(0.02)

        tui.time = types.SimpleNamespace(sleep=fast_sleep, monotonic=time.monotonic, time=time.time)
        before = set(threading.enumerate())
        tui._keep_tty_running(fd)
        started = [t for t in threading.enumerate() if t not in before]
        self.assertEqual(len(started), 1)
        self.addCleanup(started[0].join, 3.0)
        self.addCleanup(stop.set)  # registered before the assertion below, so a failing run still ends the thread
        self.assertTrue(started[0].daemon, "the watchdog must not keep the console process alive")
        return started[0]

    def test_stopped_output_is_started_again(self) -> None:
        tui = self.console().tui
        master, slave = pty.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        attrs = termios.tcgetattr(slave)
        attrs[0] |= termios.IXON
        termios.tcsetattr(slave, termios.TCSANOW, attrs)
        # Ctrl+S with IXON stops the tty through the kernel's stop_tty(), the path Scroll Lock takes on a VT.
        os.write(master, b"\x13")
        if not self.wait_for(lambda: not self.writable(slave)):
            self.skipTest("this kernel's pty did not stop its output on Ctrl+S")
        tui.select, tui.termios = select, termios  # the real ones: the harness spies would not reach the kernel
        self.start_watchdog(tui, slave)
        self.assertTrue(self.wait_for(lambda: self.writable(slave)), "output stayed stopped")
        os.write(slave, b"frame")
        self.assertEqual(os.read(master, 16), b"frame")

    def test_a_write_in_flight_is_not_taken_for_stopped_output(self) -> None:
        flow = flow_calls_while_a_write_is_in_flight(self.console().tui)
        self.assertEqual(flow, [], "the watchdog stopped and restarted output that nobody had stopped")

    def test_watchdog_survives_an_unusable_descriptor(self) -> None:
        read_end, closed = os.pipe()
        os.close(read_end)
        os.close(closed)
        for fd in (-1, closed):  # select() answers the first with ValueError and the second with OSError
            tui = self.console().tui
            tui.select, tui.termios = select, termios
            with self.subTest(fd=fd), contextlib.redirect_stderr(io.StringIO()) as said:
                thread = self.start_watchdog(tui, fd)
                time.sleep(0.2)
                self.assertTrue(thread.is_alive(), said.getvalue())

    def test_watchdog_looks_at_least_once_a_second(self) -> None:
        tui = self.console().tui
        naps: list[float] = []
        done = threading.Event()

        def nap(seconds: float) -> None:
            naps.append(seconds)
            if len(naps) >= 3:
                done.set()
                raise SystemExit  # ends the watchdog thread without a traceback

        tui.select, tui.termios = select, termios
        tui.time = types.SimpleNamespace(sleep=nap, monotonic=time.monotonic, time=time.time)
        tui._keep_tty_running(-1)
        self.assertTrue(done.wait(3.0), "the watchdog loop did not run")
        self.assertTrue(all(0.0 < seconds <= 1.0 for seconds in naps), naps)

    def run_main_on(self, *, a_terminal: bool, kiosk: bool) -> tuple[list[tuple[int, int]], list[str]]:
        """main() for one loop pass. Returns the watchdog starts as (descriptor, writes so far) and what was written."""
        con = self.console()
        written: list[str] = []
        starts: list[tuple[int, int]] = []
        con.tui._keep_tty_running = lambda fd: starts.append((fd, len(written)))
        out = types.SimpleNamespace(write=written.append, flush=lambda: None, isatty=lambda: a_terminal, fileno=lambda: 77)
        con.run_main(0.1, kiosk=kiosk, stdout=out)
        return starts, written

    def test_watchdog_is_started_before_the_first_write_in_kiosk_mode_on_a_terminal(self) -> None:
        starts, written = self.run_main_on(a_terminal=True, kiosk=True)
        self.assertEqual(starts, [(77, 0)], "output stopped while the console starts blocks its very first write")
        self.assertTrue(written and written[0].startswith("\033[?25l"), written[:1])

    def test_nothing_but_kiosk_mode_on_a_terminal_starts_the_watchdog(self) -> None:
        self.assertEqual(self.run_main_on(a_terminal=True, kiosk=False)[0], [])
        self.assertEqual(self.run_main_on(a_terminal=False, kiosk=True)[0], [])


class _PowerButtonDaemonChecks:
    """Shared by both power-button scripts: run_daemon() against a FIFO that stands in for /dev/input/eventN, and
    announce_and_shutdown() with every command it could run replaced.

    Nothing real is reachable. The module's subprocess is a stub from the moment it is loaded, and wherever the real
    announce_and_shutdown() runs, the real subprocess.run and subprocess.Popen are made to raise as well: that
    function ends in `systemctl poweroff`. Sound, mixer and banner functions are recorders, the device list holds
    the FIFO only, and the state file is a path that does not exist.
    """

    SCRIPT: Path
    BANNER_FN: str
    EVENT = struct.Struct("llHHi")  # struct input_event: seconds, microseconds, type, code, value
    PRESSED = 1_800_000_000.5  # a kernel time stamp; the daemon compares these with each other only

    def press_text(self, mod, acpi: bool, hold: float) -> str:
        raise NotImplementedError

    @classmethod
    def key(cls, value: int, at: float) -> bytes:
        """KEY_POWER with this value and the report's end, stamped with this kernel time."""
        stamp = (int(at), int(round((at % 1) * 1e6)))
        return cls.EVENT.pack(*stamp, 1, 116, value) + cls.EVENT.pack(*stamp, 0, 0, 0)

    def load(self):
        mod = load_module_from_path(f"keystone_powerbtn_daemon_{next(_SEQ)}", self.SCRIPT)
        self.calls: list = []
        mod.subprocess = _refusing_subprocess(self.calls)
        return mod

    def run_daemon(self, script, *, acpi: bool, hold: float, first_beep_takes: float = 0.0, watch: float = 1.5):
        """Feed (seconds to wait, bytes) steps to the daemon; returns the module and [(seconds, what, detail), ...]."""
        mod = self.load()
        log: list[tuple[float, str, object]] = []
        started = time.monotonic()
        announced = threading.Event()

        def note(what: str, detail: object = None) -> None:
            log.append((time.monotonic() - started, what, detail))

        def announce(**kwargs) -> int:
            note("announce", kwargs.get("dry_run"))
            announced.set()
            return 0

        def beep(_path, **_kwargs) -> list:
            note("beep")
            time.sleep(first_beep_takes)
            return []

        mod.announce_and_shutdown = announce
        mod.play_wav_everywhere = beep
        mod.play_pcspkr_tones = lambda *_a, **_k: None
        mod.unmute_analog_mixer = lambda: None
        self.assertTrue(callable(getattr(mod, self.BANNER_FN, None)), f"{self.SCRIPT.name} has no {self.BANNER_FN}()")
        setattr(mod, self.BANNER_FN, lambda message: note("banner", message))
        mod.print = lambda *_a, **_k: None
        handlers: dict = {}
        mod.signal = types.SimpleNamespace(
            signal=lambda signum, handler: handlers.__setitem__(signum, handler), SIGTERM=signal.SIGTERM, SIGINT=signal.SIGINT
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        fifo = os.path.join(tmp.name, "event0")
        os.mkfifo(fifo)
        keep = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)  # both ends: what is written waits for the daemon
        self.addCleanup(os.close, keep)
        if hasattr(mod, "APPLIANCE_STATE"):
            mod.APPLIANCE_STATE = Path(tmp.name) / "appliance.json"
        device = mod.InputDevInfo(
            fifo, "Power Button" if acpi else "USB Keyboard", "PNP0C0C/button/input0" if acpi else "usb-1/input0", acpi
        )
        mod.discover_power_and_spkr_devices = lambda: ([device], None)
        result: dict = {}

        def go() -> None:
            try:
                result["rc"] = mod.run_daemon(hold)
            except BaseException as exc:  # noqa: BLE001 - reported by the assertion below
                result["error"] = repr(exc)

        thread = threading.Thread(target=go, daemon=True)
        thread.start()
        for wait, data in script:
            time.sleep(wait)
            note("typed")
            os.write(keep, data)
        announced.wait(watch)
        if not announced.is_set():
            self.assertIn(signal.SIGTERM, handlers, "the daemon never got as far as its signal handlers")
            handlers[signal.SIGTERM](signal.SIGTERM, None)
        thread.join(5.0)
        self.assertFalse(thread.is_alive(), "the daemon did not end")
        self.assertEqual(result, {"rc": 0})
        self.assertEqual(self.calls, [], "something tried to run a command")
        return mod, log

    def test_banner_is_drawn_again_on_every_pass_of_an_acpi_countdown(self) -> None:
        now = self.PRESSED
        mod, log = self.run_daemon([(0.0, self.key(1, now) + self.key(0, now))], acpi=True, hold=0.6)
        what = [entry[1] for entry in log]
        self.assertEqual(what.count("announce"), 1, log)
        self.assertEqual(what[-1], "announce", "nothing is drawn by the loop once the shutdown has begun")
        banners = [entry for entry in log if entry[1] == "banner"]
        self.assertEqual({entry[2] for entry in banners}, {self.press_text(mod, True, 0.6)})
        # One at the press and one per pass of 0.05 s for 0.6 s: a console that redraws every 0.35 s cannot hide it.
        self.assertGreaterEqual(len(banners), 5, log)
        gaps = [later[0] - earlier[0] for earlier, later in zip(banners, banners[1:])]
        self.assertLess(sorted(gaps)[len(gaps) // 2], 0.2, f"the banner is not repeated often enough: {gaps}")

    def test_a_held_keyboard_key_keeps_its_banner_and_letting_go_ends_it(self) -> None:
        now = self.PRESSED
        mod, log = self.run_daemon(
            [(0.0, self.key(1, now)), (0.4, self.key(0, now + 0.4)), (0.5, b"")], acpi=False, hold=2.0, watch=0.1
        )
        self.assertNotIn("announce", [entry[1] for entry in log], "let go after 0.4 s of a 2.0 s hold")
        released = [entry[0] for entry in log if entry[1] == "typed"][1]
        banners = [entry for entry in log if entry[1] == "banner"]
        self.assertEqual({entry[2] for entry in banners}, {self.press_text(mod, False, 2.0)})
        self.assertGreaterEqual(len([entry for entry in banners if entry[0] < released]), 3, log)
        self.assertEqual([entry for entry in banners if entry[0] > released + 0.2], [], "the banner went on after the key was let go")

    def test_a_key_held_for_the_whole_time_shuts_down(self) -> None:
        now = self.PRESSED
        _mod, log = self.run_daemon([(0.0, self.key(1, now))], acpi=False, hold=0.4)
        announced = [entry for entry in log if entry[1] == "announce"]
        self.assertEqual([entry[2] for entry in announced], [False], "the daemon asks for the real shutdown, once")
        self.assertGreaterEqual(announced[0][0], 0.4)

    def test_nothing_is_drawn_while_no_button_is_down(self) -> None:
        _mod, log = self.run_daemon([(0.3, b"")], acpi=True, hold=0.6, watch=0.1)
        self.assertEqual([entry[1] for entry in log], ["typed"])

    def test_an_acpi_press_counts_however_long_the_first_beep_takes(self) -> None:
        # Starting the beep on every sound device took longer than 40 ms on a loaded machine; the press was then dropped.
        now = self.PRESSED
        _mod, log = self.run_daemon([(0.0, self.key(1, now) + self.key(0, now))], acpi=True, hold=0.6, first_beep_takes=0.12)
        self.assertEqual([entry[1] for entry in log].count("announce"), 1, log)
        self.assertIs(log[-1][2], False, "the daemon asks for the real shutdown, not for the sound test")

    def test_the_kernels_time_stamps_tell_a_tap_from_a_button_that_was_held(self) -> None:
        # Both events are read in one go, but the kernel saw them 0.1 s apart: a button that reports its hold, let go early.
        now = self.PRESSED
        _mod, log = self.run_daemon([(0.0, self.key(1, now) + self.key(0, now + 0.1))], acpi=True, hold=0.6, watch=1.2)
        self.assertNotIn("announce", [entry[1] for entry in log], log)

    def test_a_keyboard_key_let_go_at_once_starts_no_countdown(self) -> None:
        # Only an ACPI button reports its press this way; a key tapped on a keyboard is a tap.
        now = self.PRESSED
        _mod, log = self.run_daemon([(0.0, self.key(1, now) + self.key(0, now))], acpi=False, hold=0.6, watch=1.2)
        self.assertNotIn("announce", [entry[1] for entry in log], log)

    def announce(self, *, status: int = 0, dry_run: bool = False, err: str = REFUSAL):
        """The real announce_and_shutdown(), every command, sound and wait replaced.

        Returns the module, what the function returned and [(what, detail), ...] in the order it happened.
        """
        mod = self.load()
        log: list[tuple[str, object]] = []
        stop = threading.Event()
        self.addCleanup(stop.set)

        def run(argv, **kwargs):
            log.append(("run", (list(argv), kwargs)))
            if list(argv) != ["/usr/bin/systemctl", "poweroff"]:
                raise AssertionError(f"not the poweroff: {argv!r}")
            return subprocess.CompletedProcess(argv, status, None, err if status else "")

        mod.subprocess = types.SimpleNamespace(
            run=run, Popen=_refuse(self.calls, "subprocess.Popen"), PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL,
            CompletedProcess=subprocess.CompletedProcess, TimeoutExpired=subprocess.TimeoutExpired,
        )

        def flash(message: str) -> None:
            if stop.is_set():
                raise SystemExit  # ends the banner thread without a traceback
            log.append(("banner", message))

        def sleep(seconds: float) -> None:
            if seconds < 1.0:  # the banner thread between two draws
                time.sleep(0.005)
                return
            log.append(("sleep", seconds))
            mark = len(log)
            deadline = time.monotonic() + 3.0  # instead of waiting: until the banner thread has drawn again
            while time.monotonic() < deadline and not any(what == "banner" for what, _detail in log[mark:]):
                time.sleep(0.005)

        setattr(mod, self.BANNER_FN, flash)
        mod.unmute_analog_mixer = lambda: log.append(("mixer", None))
        mod.play_wav_everywhere = lambda path, wait=True: log.append(("wav", (Path(path).name, wait))) or []
        mod.play_pcspkr_tones = lambda *_a, **_k: None
        mod.discover_power_and_spkr_devices = _refuse(self.calls, "discover_power_and_spkr_devices")
        mod.time = types.SimpleNamespace(sleep=sleep, monotonic=time.monotonic)
        mod.print = lambda *args, **kwargs: log.append(("print", (" ".join(map(str, args)), kwargs.get("file") is sys.stderr)))
        before = set(threading.enumerate())
        with (
            mock.patch.object(subprocess, "run", side_effect=AssertionError("the real subprocess.run")),
            mock.patch.object(subprocess, "Popen", side_effect=AssertionError("the real subprocess.Popen")),
        ):
            result = mod.announce_and_shutdown(dry_run=dry_run, spkr_path="/nonexistent/spkr")
            if not dry_run:  # the banner is drawn by a thread: give it the time to draw a few times
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and sum(what == "banner" for what, _detail in log) < 3:
                    time.sleep(0.005)
        threads = [t for t in threading.enumerate() if t not in before]
        self.assertTrue(all(t.daemon for t in threads), "a thread that is no daemon keeps the process from ending")
        stop.set()
        for t in threads:
            t.join(3.0)
        self.assertEqual(self.calls, [])
        return mod, result, list(log)

    def test_sound_test_draws_no_banner_and_asks_for_no_poweroff(self) -> None:
        _mod, _result, log = self.announce(dry_run=True)
        time.sleep(0.15)
        what = [entry[0] for entry in log]
        self.assertEqual(what.count("wav"), 1)
        self.assertEqual(log[what.index("wav")], ("wav", ("shutdown-voice.wav", True)))
        self.assertNotIn("banner", what)
        self.assertNotIn("run", what)

    def keep_banner_draws(self, mod, argument) -> tuple[list[str], list[float]]:
        drawn: list[str] = []
        naps: list[float] = []

        def nap(seconds: float) -> None:
            naps.append(seconds)
            if len(naps) >= 4:
                raise SystemExit  # ends the loop of this test

        setattr(mod, self.BANNER_FN, drawn.append)
        mod.time = types.SimpleNamespace(sleep=nap)
        with self.assertRaises(SystemExit):
            mod._keep_banner(argument)
        self.assertTrue(all(0.0 < seconds <= 0.1 for seconds in naps), naps)
        self.assertEqual(self.calls, [])
        return drawn, naps


class AppliancePowerButtonDaemonTests(_PowerButtonDaemonChecks, unittest.TestCase):
    """The appliance's power-button daemon (files/bin/keystone-powerbtn.py)."""

    SCRIPT = APPLIANCE_POWERBTN
    BANNER_FN = "flash_console_banner"
    SHUTTING_DOWN = "POWER BUTTON HELD — SYSTEM SHUTTING DOWN NOW..."
    REFUSED = "NOT SHUTTING DOWN — THE SYSTEM REFUSED (UPDATE RUNNING?), TRY AGAIN LATER"

    def press_text(self, mod, acpi: bool, hold: float) -> str:
        text = mod.press_banner(acpi, hold)
        self.assertEqual("HOLD" in text, not acpi, "an ACPI button reports no hold, so its banner must not ask for one")
        return text

    def test_shutdown_keeps_its_banner_up_and_asks_for_the_poweroff_once(self) -> None:
        _mod, result, log = self.announce()
        self.assertEqual(result, 0)
        what = [entry[0] for entry in log]
        self.assertEqual({detail for entry, detail in log if entry == "banner"}, {self.SHUTTING_DOWN})
        self.assertGreaterEqual(what.count("banner"), 3, "drawn once, the banner is gone with the console's next frame")
        self.assertEqual(what.count("run"), 1)
        self.assertEqual(
            log[what.index("run")][1],
            (["/usr/bin/systemctl", "poweroff"], {"stderr": subprocess.PIPE, "text": True, "errors": "replace", "check": False}),
        )
        self.assertLess(what.index("mixer"), what.index("wav"))
        self.assertLess(what.index("wav"), what.index("run"), "the poweroff comes after the announcement")
        self.assertNotIn("sleep", what)
        self.assertNotIn("print", what)

    def test_a_refused_poweroff_is_said_on_the_screen_and_to_the_caller(self) -> None:
        _mod, result, log = self.announce(status=1)
        self.assertEqual(result, 1)
        what = [entry[0] for entry in log]
        after = log[what.index("run") + 1:]
        self.assertEqual(what.count("run"), 1, "the poweroff is not asked for a second time")
        self.assertIn(("print", (REFUSAL.strip(), True)), after, "systemd's own words go to the journal and to the console that asked")
        self.assertIn(("sleep", 5.0), after)
        self.assertIn(("banner", self.REFUSED), after, "the banner still said that the system is shutting down")
        self.assertNotIn(("banner", self.SHUTTING_DOWN), after[[entry[0] for entry in after].index("sleep") + 1:])
        self.assertLessEqual(len(self.REFUSED), 78, "an 80-column console has 78 columns for a banner")

    def test_a_poweroff_ended_by_the_shutdown_itself_is_no_refusal(self) -> None:
        _mod, result, log = self.announce(status=-15)
        self.assertEqual(result, 0)
        self.assertNotIn("sleep", [entry[0] for entry in log])
        self.assertEqual({detail for entry, detail in log if entry == "banner"}, {self.SHUTTING_DOWN})

    def test_a_poweroff_that_is_already_under_way_is_no_refusal(self) -> None:
        # logind names the request that is under way, and a suspend gets the same answer: its line is handed on.
        asleep = "Call to PowerOff failed: Action suspend already in progress, refusing requested poweroff operation.\n"
        for said in (UNDER_WAY, asleep):
            _mod, result, log = self.announce(status=1, err=said)
            self.assertEqual(result, 1, "tty1 shows its own line for this answer")
            self.assertIn(("print", (said.strip(), True)), log)
            self.assertNotIn("sleep", [entry[0] for entry in log])
            self.assertEqual({detail for entry, detail in log if entry == "banner"}, {self.SHUTTING_DOWN})

    def test_sound_test_returns_success(self) -> None:
        self.assertEqual(self.announce(dry_run=True)[1], 0)

    def test_keep_banner_draws_what_the_banner_says_now(self) -> None:
        mod = self.load()
        text = ["FIRST"]
        drawn: list[str] = []
        naps: list[float] = []

        def nap(seconds: float) -> None:
            naps.append(seconds)
            text[0] = "SECOND"
            if len(naps) >= 4:
                raise SystemExit  # ends the loop of this test

        mod.flash_console_banner = drawn.append
        mod.time = types.SimpleNamespace(sleep=nap)
        with self.assertRaises(SystemExit):
            mod._keep_banner(text)
        self.assertEqual(drawn, ["FIRST", "SECOND", "SECOND", "SECOND"])
        self.assertTrue(all(0.0 < seconds <= 0.1 for seconds in naps), naps)
        self.assertEqual(self.calls, [])

    def test_main_hands_the_result_of_the_shutdown_to_its_caller(self) -> None:
        mod = self.load()
        mod.run_daemon = _refuse(self.calls, "run_daemon")
        asked: list[bool] = []
        for status in (0, 1):
            mod.announce_and_shutdown = lambda *, dry_run=False, spkr_path=None, status=status: asked.append(dry_run) or status
            with mock.patch.object(sys, "argv", ["keystone-powerbtn", "--announce-and-poweroff"]):
                self.assertEqual(mod.main(), status)
        with mock.patch.object(sys, "argv", ["keystone-powerbtn", "--test-sound"]):
            self.assertEqual(mod.main(), 0)
        self.assertEqual(asked, [False, False, True])
        self.assertEqual(self.calls, [])

    def mixer(self, *, cannot_start_from: int | None = None, stuck: tuple[str, ...] = ()):
        """The real unmute_analog_mixer() on processes of the test's own; returns (order of events, processes)."""
        mod = self.load()
        order: list[tuple[str, str]] = []
        procs: list = []

        class Proc:
            def __init__(self, argv: list[str], kwargs: dict) -> None:
                self.argv, self.kwargs, self.killed, self.waits = argv, kwargs, False, []

            def wait(self, timeout=None):
                order.append(("wait", self.argv[5]))
                self.waits.append(timeout)
                if self.argv[5] in stuck and not self.killed:
                    raise subprocess.TimeoutExpired(self.argv, timeout)
                return 0

            def kill(self) -> None:
                order.append(("kill", self.argv[5]))
                self.killed = True

        def popen(argv, **kwargs):
            if cannot_start_from is not None and len(procs) >= cannot_start_from:
                raise OSError(12, "Cannot allocate memory")
            order.append(("start", argv[5]))
            procs.append(Proc(list(argv), kwargs))
            return procs[-1]

        mod.subprocess = types.SimpleNamespace(
            Popen=popen, run=_refuse(self.calls, "subprocess.run"), DEVNULL=subprocess.DEVNULL, PIPE=subprocess.PIPE,
            TimeoutExpired=subprocess.TimeoutExpired, CompletedProcess=subprocess.CompletedProcess,
        )
        began = time.monotonic()
        mod.unmute_analog_mixer()
        self.assertLess(time.monotonic() - began, 1.0, "these processes answer at once")
        self.assertEqual(self.calls, [])
        return order, procs

    def test_mixer_controls_are_set_together_and_all_waited_for(self) -> None:
        order, procs = self.mixer()
        controls = [("Master", "85%"), ("Headphone", "90%"), ("Front", "90%"), ("PCM", "100%")]
        self.assertEqual(
            [(p.argv, p.kwargs) for p in procs],
            [
                (["/usr/bin/amixer", "-q", "-c", "PCH", "sset", ctl, val, "unmute"], {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL})
                for ctl, val in controls
            ],
        )
        names = [ctl for ctl, _val in controls]
        self.assertEqual(order, [("start", n) for n in names] + [("wait", n) for n in names])

    def test_a_stuck_mixer_is_given_two_seconds_and_then_killed(self) -> None:
        order, procs = self.mixer(stuck=("Master", "Front"))
        self.assertEqual([p.killed for p in procs], [True, False, True, False])
        self.assertIn(("kill", "Master"), order)
        first = procs[0].waits[0]
        self.assertTrue(1.5 < first <= 2.0, f"the first wait is the whole allowance: {first}")
        # One allowance for all four, not one each: what a later process may still take only gets smaller.
        firsts = [p.waits[0] for p in procs]
        self.assertEqual(firsts, sorted(firsts, reverse=True))

    def test_a_mixer_that_cannot_be_started_does_not_stop_the_shutdown(self) -> None:
        order, procs = self.mixer(cannot_start_from=0)
        self.assertEqual((order, procs), ([], []))
        order, procs = self.mixer(cannot_start_from=2)
        self.assertEqual(order, [("start", "Master"), ("start", "Headphone"), ("wait", "Master"), ("wait", "Headphone")])


@needs_keystone_scripts
class LivePowerButtonDaemonTests(_PowerButtonDaemonChecks, unittest.TestCase):
    """The power-button daemon of the development host (keystone/scripts/keystone-powerbtn.py), read from the tree."""

    SCRIPT = KEYSTONE_SCRIPTS / "keystone-powerbtn.py"
    BANNER_FN = "flash_tty8_banner"
    SHUTTING_DOWN = "POWER BUTTON HELD (1s) — SYSTEM SHUTTING DOWN NOW..."

    def press_text(self, mod, acpi: bool, hold: float) -> str:
        return "POWER BUTTON DETECTED — HOLD 1 SECOND TO SHUT DOWN..."

    def test_shutdown_keeps_its_banner_up_and_asks_for_the_poweroff_once(self) -> None:
        _mod, _result, log = self.announce()
        what = [entry[0] for entry in log]
        self.assertEqual({detail for entry, detail in log if entry == "banner"}, {self.SHUTTING_DOWN})
        self.assertGreaterEqual(what.count("banner"), 3, "drawn once, the banner is gone with the console's next frame")
        self.assertEqual(what.count("run"), 1)
        self.assertEqual(log[what.index("run")][1], (["/usr/bin/systemctl", "poweroff"], {"check": False}))
        self.assertLess(what.index("mixer"), what.index("wav"))
        self.assertLess(what.index("wav"), what.index("run"), "the poweroff comes after the announcement")

    def test_keep_banner_draws_again_and_again(self) -> None:
        drawn, _naps = self.keep_banner_draws(self.load(), "SHUTTING DOWN")
        self.assertEqual(drawn, ["SHUTTING DOWN"] * 4)

    def test_a_mixer_program_that_cannot_be_started_stops_neither_the_daemon_nor_the_shutdown(self) -> None:
        # The published copy of this script runs on machines without alsa-utils. run_daemon() and
        # announce_and_shutdown() both call the mixer first: uncaught, the error ended the daemon at every start.
        for error in (FileNotFoundError(2, "No such file or directory"), PermissionError(13, "Permission denied"), OSError(12, "Cannot allocate memory")):
            with self.subTest(error=type(error).__name__):
                mod = self.load()
                asked: list = []

                def run(cmd, error=error, asked=asked, **kwargs):
                    asked.append((cmd[0], kwargs.get("check")))
                    raise error

                mod.subprocess = types.SimpleNamespace(run=run, DEVNULL=subprocess.DEVNULL)
                self.assertIsNone(mod.unmute_analog_mixer())
                self.assertEqual(asked, [("/usr/bin/amixer", False)], "one try is enough where the program cannot be started")
        # Where it can be started, every control is set, whatever the program answers.
        mod = self.load()
        controls: list = []
        mod.subprocess = types.SimpleNamespace(
            run=lambda cmd, **_kwargs: controls.append(cmd[5]) or subprocess.CompletedProcess(cmd, 1), DEVNULL=subprocess.DEVNULL
        )
        mod.unmute_analog_mixer()
        self.assertEqual(controls, ["Master", "Headphone", "Front", "PCM"])

    def test_the_hold_of_the_unit_is_what_the_banner_names(self) -> None:
        # The banner text is fixed, so it is right only for the one second the unit asks for.
        unit = LIVE_POWERBTN_UNIT.read_text(encoding="utf-8")
        self.assertIn("keystone-powerbtn --hold-seconds 1.0\n", unit)


class PublishedScriptCopiesTests(unittest.TestCase):
    """host-overlay/scripts holds the live scripts with the lines that name the site replaced. Read only."""

    # What a line of a published copy may differ in: the folder, the two card constants, the example addresses.
    SITE_LINE = re.compile(r'/opt/keystone|^(KNOWN_4060_UUID|KEYSTONE_PINNED_UUID) = ""$|"192\.168\.1\.(1|50)"')
    # What only a build host's own script holds: a home folder, a card's UUID, an address that is no example.
    SITE_VALUE = re.compile(
        r"/home/|GPU-[0-9a-f]{8}-|(?<!\d)(?<!\d\.)(?!127\.0\.0\.1\b|0\.0\.0\.0\b|192\.168\.1\.(?:1|50)\b)\d{1,3}(?:\.\d{1,3}){3}(?!\.?\d)"
    )

    def test_published_copies_do_not_name_a_build_host(self) -> None:
        # Equal lines pass the comparison below, so a copy made with cp would pass it whole. This one reads the
        # published folder alone: it runs in a clone as well.
        if not PUBLISHED_SCRIPTS.is_dir():
            self.skipTest("no host-overlay/scripts beside the installer folder")
        for copy in sorted(p for p in PUBLISHED_SCRIPTS.iterdir() if p.is_file()):
            for number, line in enumerate(copy.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                self.assertNotRegex(line, self.SITE_VALUE, f"{copy.name}:{number}")

    def test_published_copies_are_the_live_scripts_but_for_the_lines_that_name_the_site(self) -> None:
        if not ((LIVE_SCRIPTS / "keystone-console.py").is_file() and PUBLISHED_SCRIPTS.is_dir()):
            self.skipTest("needs keystone/scripts and host-overlay/scripts beside the installer folder")
        compared = []
        for copy in sorted(PUBLISHED_SCRIPTS.iterdir()):
            live = LIVE_SCRIPTS / copy.name
            if not (copy.is_file() and live.is_file()):
                continue  # a file that only the published folder has, such as a unit for the tty8 console
            ours, theirs = live.read_text(encoding="utf-8").splitlines(), copy.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(theirs), len(ours), f"{copy.name}: lines were added or removed")
            for number, (a, b) in enumerate(zip(ours, theirs), 1):
                if a != b:
                    self.assertRegex(b, self.SITE_LINE, f"{copy.name}:{number} differs from keystone/scripts")
            compared.append(copy.name)
        # The scripts the tests of this folder load are among them: a renamed copy would be compared with nothing.
        for name in ("gpu-autoconfig.py", "install-powerbtn.sh", "keystone-console.py", "keystone-powerbtn.py", "vram-warmup.py"):
            self.assertIn(name, compared)


@needs_keystone_scripts
class LivePowerButtonInstallTests(unittest.TestCase):
    """KP-06 and KP-10: install-powerbtn.sh is only read here, never run."""

    def commands(self) -> list[str]:
        text = INSTALL_POWERBTN.read_text(encoding="utf-8")
        self.assertIn("set -euo pipefail", text)
        return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]

    def index(self, cmds: list[str], prefix: str) -> int:
        hits = [i for i, c in enumerate(cmds) if c.startswith(prefix)]
        self.assertEqual(len(hits), 1, f"expected exactly one line starting with {prefix!r}")
        return hits[0]

    def test_script_still_parses(self) -> None:
        res = subprocess.run(["bash", "-n", str(INSTALL_POWERBTN)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_kp06_ctrl_alt_del_is_masked_before_the_daemon_reload(self) -> None:
        cmds = self.commands()
        reload_idx = self.index(cmds, "systemctl daemon-reload")
        mask_idx = self.index(cmds, "systemctl mask --force ctrl-alt-del.target")  # over the link of systemd's preset
        self.assertLess(mask_idx, reload_idx)
        # Under set -e a refused mask (a file is there) must not stop the script before the units are enabled.
        self.assertRegex(cmds[mask_idx], r"^systemctl mask --force ctrl-alt-del\.target \|\| echo '\[WARN\] .*' >&2$")
        mkdir_idx = self.index(cmds, "install -d -m 0755 /etc/systemd/system.conf.d")
        burst_idx = self.index(cmds, "printf '[Manager]\\nCtrlAltDelBurstAction=none\\n' > /etc/systemd/system.conf.d/")
        self.assertLess(mkdir_idx, burst_idx)
        self.assertLess(burst_idx, reload_idx)
        self.assertTrue(cmds[burst_idx].endswith(".conf"))

    def test_kp10_logind_is_reloaded_and_a_failure_does_not_stop_the_script(self) -> None:
        cmds = self.commands()
        logind_idx = self.index(cmds, "systemctl reload-or-restart systemd-logind.service")
        self.assertLess(self.index(cmds, "HandlePowerKey=ignore"), logind_idx)
        self.assertLess(self.index(cmds, "systemctl daemon-reload"), logind_idx)
        self.assertLess(logind_idx, self.index(cmds, "systemctl enable --now keystone-powerbtn.service"))
        self.assertRegex(cmds[logind_idx], r"systemd-logind\.service \|\| echo .+ >&2$")

    def test_a_second_run_restarts_the_daemon_that_already_runs(self) -> None:
        # `enable --now` leaves a running daemon alone, with the script it was started from.
        cmds = self.commands()
        restart_idx = self.index(cmds, "systemctl try-restart keystone-powerbtn.service")
        # Under set -e a restart that fails must not end the script before the unit is enabled.
        self.assertEqual(cmds[restart_idx], "systemctl try-restart keystone-powerbtn.service || true")
        self.assertLess(self.index(cmds, "systemctl daemon-reload"), restart_idx)
        self.assertLess(self.index(cmds, "/usr/local/bin/keystone-powerbtn"), restart_idx, "restarted before the new script is in place")
        self.assertEqual(restart_idx + 1, self.index(cmds, "systemctl enable --now keystone-powerbtn.service"))

    def test_the_tty8_console_is_restarted_only_where_its_unit_is_installed(self) -> None:
        # The unit is not in the tree and not installed by this script: on a rebuilt machine the restart
        # would end the script with an error after everything else had been done.
        cmds = self.commands()
        restart_idx = self.index(cmds, "systemctl restart keystone-console.service")
        self.assertEqual(cmds[restart_idx - 1], "if systemctl cat keystone-console.service >/dev/null 2>&1; then")
        self.assertEqual(cmds[restart_idx + 1], "else")
        self.assertRegex(cmds[restart_idx + 2], r"^echo '\[WARN\] keystone-console\.service is not installed; .+' >&2$")
        self.assertEqual(cmds[restart_idx + 3], "fi")
        self.assertLess(self.index(cmds, "systemctl enable --now keystone-powerbtn.service"), restart_idx)
        self.assertEqual(sum(c.startswith("systemctl restart ") for c in cmds), 1)

    def drop_in(self, script: Path) -> list[str]:
        """The lines a script writes into logind's 10-ignore-power-button.conf."""
        lines = [ln.strip() for ln in script.read_text(encoding="utf-8").splitlines()]
        (start,) = [i for i, ln in enumerate(lines) if ln == "cat > /etc/systemd/logind.conf.d/10-ignore-power-button.conf <<'CONF'"]
        return lines[start + 1:lines.index("CONF", start)]

    def test_logind_ignores_every_key_that_would_stop_the_machine(self) -> None:
        # logind's defaults: the sleep key suspends, the restart key reboots, held longer they hibernate or power off.
        wanted = ["[Login]"] + [
            f"Handle{key}{press}=ignore" for key in ("PowerKey", "SuspendKey", "HibernateKey", "RebootKey") for press in ("", "LongPress")
        ]
        self.assertEqual(self.drop_in(INSTALL_POWERBTN), wanted)
        self.assertEqual(self.drop_in(INSTALLER_ROOT / "install-appliance.sh"), wanted, "the appliance installer writes the same file")

    def test_kp02_live_daemon_keeps_its_one_second_hold(self) -> None:
        # The live script has no setting and no upper limit of its own: its unit fixes the hold time.
        unit = LIVE_POWERBTN_UNIT.read_text(encoding="utf-8")
        holds = re.findall(r"^ExecStart=.*keystone-powerbtn --hold-seconds (\S+)$", unit, flags=re.M)
        self.assertEqual(holds, ["1.0"])


class AppliancePowerButtonTests(unittest.TestCase):
    """KP-02 and KP-09 in the appliance variant. Only pure helpers are called."""

    def load(self):
        mod = load_module_from_path(f"keystone_appliance_powerbtn_{next(_SEQ)}", APPLIANCE_POWERBTN)
        self.calls: list = []
        guarded = [n for n in vars(mod) if n in ("announce_and_shutdown", "run_daemon", "unmute_analog_mixer", "main") or n.startswith(("play_", "flash_"))]
        for name in ("announce_and_shutdown", "run_daemon", "unmute_analog_mixer", "play_wav_everywhere", "play_pcspkr_tones", "flash_console_banner"):
            self.assertIn(name, guarded, f"keystone-powerbtn.py has no {name}(): this harness cannot stub it")
        for name in guarded:
            setattr(mod, name, _refuse(self.calls, name))
        mod.subprocess = _refusing_subprocess(self.calls)
        return mod

    def test_kp02_hold_time_is_capped_at_two_seconds(self) -> None:
        mod = self.load()
        with tempfile.TemporaryDirectory() as td:
            state = Path(td) / "appliance.json"
            mod.APPLIANCE_STATE = state
            for cli, expected in ((1.0, 1.0), (1.5, 1.5), (2.0, 2.0), (2.5, 2.0), (3.5, 2.0), (60.0, 2.0), (0.1, 0.3)):
                self.assertEqual(mod.configured_hold_seconds(cli), expected, f"--hold-seconds {cli}")
            for saved, expected in ((1.5, 1.5), (3.0, 2.0), (3.5, 2.0), (0.0, 0.3)):
                state.write_text(json.dumps({"powerbtn_hold_seconds": saved}), encoding="utf-8")
                self.assertEqual(mod.configured_hold_seconds(1.0), expected, f"saved {saved}")
            state.write_text("{not json", encoding="utf-8")
            self.assertEqual(mod.configured_hold_seconds(3.5), 2.0)
        self.assertEqual(self.calls, [])

    def test_kp02_acpi_button_is_not_told_to_hold(self) -> None:
        mod = self.load()
        self.assertTrue(hasattr(mod, "press_banner"), "the banner text cannot be checked without running the daemon")
        acpi = mod.press_banner(True, 2.0)
        self.assertNotIn("HOLD", acpi)
        self.assertIn("RELEASE", acpi)
        self.assertIn("2.0s", acpi)
        self.assertLessEqual(len(acpi), 78, "must fit the banner of an 80-column console")
        self.assertEqual(mod.press_banner(False, 1.5), "POWER BUTTON DETECTED — HOLD 1.5s TO SHUT DOWN...")
        source = APPLIANCE_POWERBTN.read_text(encoding="utf-8")
        self.assertIn("flash_console_banner(press_banner(info.is_acpi_button, hold_seconds))", source)
        self.assertEqual(self.calls, [])

    def test_kp09_sounds_dir_follows_keystone_dir(self) -> None:
        mod = self.load()
        bundled = Path(mod.__file__).resolve().parents[1] / "sounds"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            install_dir = tmp / "srv/keystone"
            (install_dir / "sounds").mkdir(parents=True)
            mod.DEFAULT_SOUNDS_DIR = tmp / "opt/keystone/sounds"  # absent, as after --install-dir /srv/keystone
            with mock.patch.dict(os.environ, {"KEYSTONE_DIR": str(install_dir)}):
                self.assertEqual(mod.resolve_sounds_dir(), install_dir / "sounds")
            with mock.patch.dict(os.environ, {"KEYSTONE_DIR": str(tmp / "missing")}):
                self.assertEqual(mod.resolve_sounds_dir(), bundled if bundled.is_dir() else mod.DEFAULT_SOUNDS_DIR)
            with mock.patch.dict(os.environ):
                os.environ.pop("KEYSTONE_DIR", None)
                self.assertEqual(mod.resolve_sounds_dir(), bundled if bundled.is_dir() else mod.DEFAULT_SOUNDS_DIR)
            mod.DEFAULT_SOUNDS_DIR.mkdir(parents=True)
            with mock.patch.dict(os.environ, {"KEYSTONE_DIR": str(install_dir)}):
                self.assertEqual(mod.resolve_sounds_dir(), mod.DEFAULT_SOUNDS_DIR)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
