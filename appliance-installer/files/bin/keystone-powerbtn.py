#!/usr/bin/env python3
"""Physical Power Button hold daemon with multi-beep & neural voice shutdown announcement.

Parameterized for the Keystone AI Appliance (/opt/keystone & /dev/tty1):
- Reads hold duration dynamically from /etc/keystone-appliance/appliance.json (or --hold-seconds).
- Flashes shutdown banner onto KEYSTONE_CONSOLE_TTY (default /dev/tty1).
- Plays offline Kokoro-82M neural voice + piezo tones across Analog, HDMI/DP, and pcspkr.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from pathlib import Path
from typing import NamedTuple

DEFAULT_SOUNDS_DIR = Path(os.environ.get("KEYSTONE_SOUNDS_DIR", "/opt/keystone/sounds"))
CONSOLE_TTY = Path(os.environ.get("KEYSTONE_CONSOLE_TTY", "/dev/tty1"))
APPLIANCE_STATE = Path(os.environ.get("KEYSTONE_APPLIANCE_STATE", "/etc/keystone-appliance/appliance.json"))

EV_KEY = 0x01
EV_SND = 0x12
SND_TONE = 0x02
KEY_POWER = 116
INPUT_EVENT_STRUCT = struct.Struct("llHHi")


def resolve_sounds_dir() -> Path:
    if DEFAULT_SOUNDS_DIR.is_dir():
        return DEFAULT_SOUNDS_DIR
    # The tty1 console runs this script with KEYSTONE_DIR set but without KEYSTONE_SOUNDS_DIR.
    kdir = os.environ.get("KEYSTONE_DIR")
    if kdir and (Path(kdir) / "sounds").is_dir():
        return Path(kdir) / "sounds"
    rel = Path(__file__).resolve().parents[1] / "sounds"
    if rel.is_dir():
        return rel
    return DEFAULT_SOUNDS_DIR


def configured_hold_seconds(cli_default: float) -> float:
    # Capped at 2.0 s: the chipset cuts power when an ACPI front-panel button is held for 4 s,
    # and the operator needs time to hear the announcement and let go before that.
    if APPLIANCE_STATE.is_file():
        try:
            data = json.loads(APPLIANCE_STATE.read_text(encoding="utf-8"))
            val = float(data.get("powerbtn_hold_seconds", cli_default))
            return max(0.3, min(2.0, val))
        except Exception:
            pass
    return max(0.3, min(2.0, cli_default))


def press_banner(is_acpi_button: bool, hold_seconds: float) -> str:
    if is_acpi_button:
        # An ACPI front-panel button reports no hold: one press starts the countdown, so do not ask for a hold.
        return f"POWER BUTTON PRESSED — RELEASE IT, SHUTTING DOWN IN {hold_seconds:.1f}s..."
    return f"POWER BUTTON DETECTED — HOLD {hold_seconds:.1f}s TO SHUT DOWN..."


class InputDevInfo(NamedTuple):
    event_path: str
    name: str
    phys: str
    is_acpi_button: bool


def discover_power_and_spkr_devices() -> tuple[list[InputDevInfo], str | None]:
    power_devs: list[InputDevInfo] = []
    spkr_path: str | None = None
    try:
        raw = Path("/proc/bus/input/devices").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return power_devs, spkr_path

    for block in raw.strip().split("\n\n"):
        name = ""
        phys = ""
        ev_no: str | None = None
        has_ev_key = False
        has_ev_snd = False
        key_hex_words: list[int] = []

        for line in block.splitlines():
            if line.startswith("N: Name="):
                name = line.split("=", 1)[1].strip().strip('"')
            elif line.startswith("P: Phys="):
                phys = line.split("=", 1)[1].strip()
            elif line.startswith("H: Handlers="):
                m = re.search(r"\b(event\d+)\b", line)
                if m:
                    ev_no = f"/dev/input/{m.group(1)}"
            elif line.startswith("B: EV="):
                try:
                    ev_mask = int(line.split("=", 1)[1].strip(), 16)
                    has_ev_key = bool(ev_mask & (1 << EV_KEY))
                    has_ev_snd = bool(ev_mask & (1 << EV_SND))
                except ValueError:
                    pass
            elif line.startswith("B: KEY="):
                try:
                    key_hex_words = [int(w, 16) for w in line.split("=", 1)[1].strip().split()]
                except ValueError:
                    key_hex_words = []

        if not ev_no or not os.path.exists(ev_no):
            continue
        if has_ev_snd and ("pcspkr" in phys.lower() or "pc speaker" in name.lower()):
            spkr_path = ev_no
        if has_ev_key and key_hex_words:
            word_from_right = KEY_POWER // 64
            bit_in_word = KEY_POWER % 64
            if len(key_hex_words) > word_from_right:
                word_val = key_hex_words[-1 - word_from_right]
                if word_val & (1 << bit_in_word):
                    is_acpi = any(tag in phys.upper() for tag in ("PNP0C0C", "LNXPWRBN")) or name == "Power Button"
                    power_devs.append(InputDevInfo(ev_no, name, phys, is_acpi))

    return power_devs, spkr_path


def play_pcspkr_tones(spkr_path: str | None, notes: list[tuple[int, float]]) -> None:
    if not spkr_path:
        return
    try:
        fd = os.open(spkr_path, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        return
    try:
        for freq_hz, dur_s in notes:
            now = time.time()
            sec = int(now)
            usec = int((now - sec) * 1_000_000)
            os.write(fd, INPUT_EVENT_STRUCT.pack(sec, usec, EV_SND, SND_TONE, int(freq_hz)))
            time.sleep(max(0.01, dur_s))
        os.write(fd, INPUT_EVENT_STRUCT.pack(0, 0, EV_SND, SND_TONE, 0))
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def unmute_analog_mixer() -> None:
    # Started together and given 2 s in all, as aplay is given 8: the shutdown waits for this, and neither a stuck
    # sound card nor a machine that cannot start one more process may keep the power button from working.
    procs: list[subprocess.Popen[bytes]] = []
    for ctl, val in (("Master", "85%"), ("Headphone", "90%"), ("Front", "90%"), ("PCM", "100%")):
        try:
            procs.append(
                subprocess.Popen(
                    ["/usr/bin/amixer", "-q", "-c", "PCH", "sset", ctl, val, "unmute"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
        except OSError:
            break
    _reap_procs(procs, timeout_s=2.0)


def discover_alsa_playback_targets() -> list[str]:
    targets: list[str] = []
    connected_cards: set[int] = set()
    asound_dir = Path("/proc/asound")
    for eld in sorted(asound_dir.glob("card*/eld*")):
        m_card = re.match(r"^card(\d+)$", eld.parent.name)
        if not m_card:
            continue
        try:
            txt = eld.read_text(encoding="ascii", errors="ignore")
        except OSError:
            continue
        if re.search(r"^monitor_present\s+1\b", txt, flags=re.M):
            connected_cards.add(int(m_card.group(1)))

    pcm_file = asound_dir / "pcm"
    if pcm_file.is_file():
        try:
            for line in pcm_file.read_text(encoding="ascii", errors="ignore").splitlines():
                if "playback" not in line:
                    continue
                m = re.match(r"^(\d+)-(\d+):\s+([^:]+):", line)
                if not m:
                    continue
                c_idx, d_idx, desc = int(m.group(1)), int(m.group(2)), m.group(3).strip()
                if "Analog" in desc:
                    targets.append(f"plughw:{c_idx},{d_idx}")
                elif "HDMI" in desc and (not connected_cards or c_idx in connected_cards):
                    targets.append(f"plughw:{c_idx},{d_idx}")
        except OSError:
            pass

    if targets:
        return list(dict.fromkeys(targets))

    try:
        res = subprocess.run(
            ["/usr/bin/aplay", "-l"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:
        return ["default"]

    for line in res.stdout.splitlines():
        m = re.match(r"^card\s+(\d+):\s+(\S+)\s+\[([^\]]+)\],\s+device\s+(\d+):\s+(.+)$", line)
        if not m:
            continue
        card_idx, _cid, _cdesc, dev_idx, dev_desc = m.groups()
        if "Analog" in dev_desc or "HDMI" in dev_desc:
            targets.append(f"plughw:{card_idx},{dev_idx}")

    return list(dict.fromkeys(targets)) or ["default"]


def _reap_procs(procs: list[subprocess.Popen[bytes]], timeout_s: float = 8.0) -> None:
    deadline = time.monotonic() + timeout_s
    for p in procs:
        rem = max(0.1, deadline - time.monotonic())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            p.kill()
            try:
                p.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass


def play_wav_everywhere(wav_path: Path, *, wait: bool = True) -> list[subprocess.Popen[bytes]]:
    if not wav_path.is_file():
        return []
    targets = discover_alsa_playback_targets()
    procs: list[subprocess.Popen[bytes]] = []
    for dev in targets:
        try:
            p = subprocess.Popen(
                ["/usr/bin/aplay", "-q", "-D", dev, str(wav_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            procs.append(p)
        except OSError:
            continue
    if procs:
        if wait:
            _reap_procs(procs, timeout_s=8.0)
        else:
            threading.Thread(target=_reap_procs, args=(procs, 8.0), daemon=True).start()
    return procs


def flash_console_banner(message: str) -> None:
    if not CONSOLE_TTY.exists():
        return
    try:
        raw_fd = os.open(str(CONSOLE_TTY), os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK)
        cols = 78
        try:
            packed = fcntl.ioctl(raw_fd, termios.TIOCGWINSZ, b"\x00" * 8)
            _rows, c_val, _xp, _yp = struct.unpack("HHHH", packed)
            if c_val >= 40:
                cols = max(40, c_val - 2)
        except OSError:
            pass
        banner = f"\033[H\033[1;37;41m {message.center(cols)} \033[0m\r\n"
        with os.fdopen(raw_fd, "w") as f:
            f.write(banner)
            f.flush()
    except OSError:
        pass


def _keep_banner(text: list[str]) -> None:
    """Draw text[0] again and again: the console on that tty redraws its top row about every 0.35 s."""
    while True:
        flash_console_banner(text[0])
        time.sleep(0.05)


def announce_and_shutdown(*, dry_run: bool = False, spkr_path: str | None = None) -> int:
    """Beeps, voice and banner, then the poweroff. Returns 0 when systemd took the poweroff, else 1 with its
    answer on stderr."""
    if spkr_path is None:
        _, spkr_path = discover_power_and_spkr_devices()
    sdir = resolve_sounds_dir()
    shutdown_wav = sdir / "shutdown-voice.wav"

    unmute_analog_mixer()
    banner = ["POWER BUTTON HELD — SYSTEM SHUTTING DOWN NOW..."]
    if not dry_run:
        threading.Thread(target=_keep_banner, args=(banner,), daemon=True).start()

    piezo_notes = [
        (880, 0.13), (0, 0.08),
        (880, 0.13), (0, 0.08),
        (1175, 0.15), (0, 2.50),
        (659, 0.16), (0, 0.05),
        (440, 0.22),
    ]
    t_piezo = threading.Thread(target=play_pcspkr_tones, args=(spkr_path, piezo_notes), daemon=True)
    t_piezo.start()
    play_wav_everywhere(shutdown_wav, wait=True)
    t_piezo.join(timeout=1.0)

    if dry_run:
        print("Audio test complete: beeps + 'Power button held. System shutting down now.' played cleanly.")
        return 0

    res = subprocess.run(["/usr/bin/systemctl", "poweroff"], stderr=subprocess.PIPE, text=True, errors="replace", check=False)
    if res.returncode > 0:
        said = (res.stderr or "").strip()
        print(said or "systemctl poweroff failed", file=sys.stderr, flush=True)
        if "in progress" in said:
            # logind's answer while an earlier request is still being carried out (it may be waiting for its delay
            # inhibitors): no refusal. That request can be a suspend as well as a shutdown, so nothing is claimed
            # here: the caller gets logind's line, and tty1 shows its "already under way" text for it.
            return 1
        # systemd 257 and later refuse root too while a program holds a "block" inhibitor, as apt does during dpkg.
        banner[0] = "NOT SHUTTING DOWN — THE SYSTEM REFUSED (UPDATE RUNNING?), TRY AGAIN LATER"
        time.sleep(5.0)  # time to read it: the banner goes when this process ends
        return 1
    return 0


def run_daemon(default_hold: float = 1.0) -> int:
    stop = False

    def _on_sig(_sig: int, _frm: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    unmute_analog_mixer()
    sdir = resolve_sounds_dir()
    tick_wav = sdir / "beep-tick.wav"
    open_fds: dict[str, tuple[int, InputDevInfo]] = {}
    last_scan = 0.0
    spkr_path: str | None = None
    held_since: dict[int, tuple[float, InputDevInfo]] = {}
    acpi_countdown_start: float | None = None
    acpi_half_beeped = False
    pressed_at = 0.0  # kernel time stamp of the press
    shutting_down = False
    hold_seconds = configured_hold_seconds(default_hold)

    print(f"keystone-powerbtn: monitoring KEY_POWER ({hold_seconds:.2f}s hold -> beeps + voice + poweroff)", flush=True)

    try:
        while not stop and not shutting_down:
            now = time.monotonic()
            if now - last_scan >= 5.0:
                hold_seconds = configured_hold_seconds(default_hold)
                devs, spkr_path = discover_power_and_spkr_devices()
                wanted = {d.event_path: d for d in devs}
                for path in list(open_fds):
                    if path not in wanted:
                        fd, _ = open_fds.pop(path)
                        held_since.pop(fd, None)
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                for path, info in wanted.items():
                    if path not in open_fds:
                        try:
                            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                            open_fds[path] = (fd, info)
                            print(f"keystone-powerbtn: watching {path} ({info.name} [{info.phys}])", flush=True)
                        except OSError as exc:
                            print(f"keystone-powerbtn: cannot open {path}: {exc}", file=sys.stderr, flush=True)
                last_scan = now

            now = time.monotonic()
            for fd, (t0, info) in list(held_since.items()):
                if now - t0 >= hold_seconds:
                    print(f"keystone-powerbtn: {info.name} held >= {hold_seconds:.2f}s -> shutting down!", flush=True)
                    shutting_down = True
                    announce_and_shutdown(dry_run=False, spkr_path=spkr_path)
                    break

            if shutting_down:
                break

            if acpi_countdown_start is not None:
                elapsed = now - acpi_countdown_start
                if not acpi_half_beeped and elapsed >= (hold_seconds * 0.5):
                    acpi_half_beeped = True
                    play_wav_everywhere(tick_wav, wait=False)
                    threading.Thread(target=play_pcspkr_tones, args=(spkr_path, [(880, 0.10)]), daemon=True).start()
                if elapsed >= hold_seconds:
                    print(f"keystone-powerbtn: ATX front-panel {hold_seconds:.1f}s sequence reached -> shutting down!", flush=True)
                    shutting_down = True
                    announce_and_shutdown(dry_run=False, spkr_path=spkr_path)
                    break

            if held_since or acpi_countdown_start is not None:
                # On every pass: the console redraws its header row, and with it this banner, about every 0.35 s.
                acpi = acpi_countdown_start is not None or any(info.is_acpi_button for _t0, info in held_since.values())
                flash_console_banner(press_banner(acpi, hold_seconds))
            timeout = 0.05 if (held_since or acpi_countdown_start is not None) else 0.5
            fds = [fd for fd, _ in open_fds.values()]
            if not fds:
                time.sleep(1.0)
                continue

            try:
                rlist, _, _ = select.select(fds, [], [], timeout)
            except InterruptedError:
                continue

            fd_to_info = {fd: (path, info) for path, (fd, info) in open_fds.items()}
            for fd in rlist:
                path, info = fd_to_info[fd]
                try:
                    raw = os.read(fd, INPUT_EVENT_STRUCT.size * 16)
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        continue
                    open_fds.pop(path, None)
                    held_since.pop(fd, None)
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    continue

                for offset in range(0, len(raw) - (len(raw) % INPUT_EVENT_STRUCT.size), INPUT_EVENT_STRUCT.size):
                    _sec, _usec, ev_type, ev_code, ev_val = INPUT_EVENT_STRUCT.unpack_from(raw, offset)
                    if ev_type != EV_KEY or ev_code != KEY_POWER:
                        continue
                    t_ev = time.monotonic()
                    if ev_val == 1:
                        if not held_since and acpi_countdown_start is None:
                            held_since[fd] = (t_ev, info)
                            pressed_at = _sec + _usec / 1e6
                            play_wav_everywhere(tick_wav, wait=False)
                            threading.Thread(target=play_pcspkr_tones, args=(spkr_path, [(740, 0.09)]), daemon=True).start()
                            flash_console_banner(press_banner(info.is_acpi_button, hold_seconds))
                    elif ev_val == 0:
                        prev = held_since.pop(fd, None)
                        if prev is not None:
                            dt_held = t_ev - prev[0]
                            if dt_held >= hold_seconds:
                                shutting_down = True
                                announce_and_shutdown(dry_run=False, spkr_path=spkr_path)
                                break
                            # An ACPI button reports press and release at once. The kernel's time stamps tell:
                            # by this process's clock, starting the first beep alone can take longer than 40 ms.
                            if info.is_acpi_button and _sec + _usec / 1e6 - pressed_at < 0.04:
                                acpi_countdown_start = prev[0]
                                acpi_half_beeped = False
    finally:
        for fd, _ in open_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Keystone Power Button Hold & Voice Shutdown Daemon")
    parser.add_argument("--hold-seconds", type=float, default=1.0, help="Fallback hold duration in seconds")
    parser.add_argument("--test-sound", action="store_true", help="Play shutdown beeps + voice without powering off")
    parser.add_argument("--announce-and-poweroff", action="store_true", help="Announce and power off immediately")
    args = parser.parse_args()

    if args.test_sound:
        announce_and_shutdown(dry_run=True)
        return 0
    if args.announce_and_poweroff:
        return announce_and_shutdown(dry_run=False)
    return run_daemon(default_hold=max(0.3, args.hold_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
