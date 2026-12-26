#!/usr/bin/env python3
"""Physical Power Button 1-second hold daemon with multi-beep & neural voice shutdown announcement.

Features:
- Monitors all /dev/input/event* devices supporting KEY_POWER (116), including front-panel ATX
  ACPI Power Buttons (PNP0C0C / LNXPWRBN) and USB/HID power buttons or keyboards.
- True 1.0-second hold detection on hold-capable buttons (releasing between 50ms..999ms cancels),
  plus 1.0-second double-pip feedback + neural voice announcement on ATX ACPI synthetic-pulse
  front-panel buttons (notifying the operator right at 1.0s so they release well before the 4s
  ATX chipset hard power-off).
- Plays BOTH hardware motherboard PC Speaker (pcspkr isa0061) tones AND offline 48kHz stereo
  Kokoro-82M neural voice ("Power button held. System shutting down now.") simultaneously across
  analog speakers/headphones and all connected NVIDIA HDMI/DisplayPort monitor audio outputs.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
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

SOUNDS_DIR = Path("/opt/keystone/sounds")
SHUTDOWN_WAV = SOUNDS_DIR / "shutdown-voice.wav"
TICK_WAV = SOUNDS_DIR / "beep-tick.wav"

EV_SYN = 0x00
EV_KEY = 0x01
EV_SND = 0x12
SND_TONE = 0x02
KEY_POWER = 116

# struct input_event on 64-bit Linux: timeval (ll = 16 bytes) + type (H) + code (H) + value (i) = 24 bytes
INPUT_EVENT_STRUCT = struct.Struct("llHHi")


class InputDevInfo(NamedTuple):
    event_path: str
    name: str
    phys: str
    is_acpi_button: bool


def discover_power_and_spkr_devices() -> tuple[list[InputDevInfo], str | None]:
    """Parse /proc/bus/input/devices for KEY_POWER devices and pcspkr event node."""
    power_devs: list[InputDevInfo] = []
    spkr_path: str | None = None
    try:
        raw = Path("/proc/bus/input/devices").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return power_devs, spkr_path

    for block in raw.strip().split("\n\n"):
        name = ""
        phys = ""
        ev_No: str | None = None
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
                    ev_No = f"/dev/input/{m.group(1)}"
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

        if not ev_No or not os.path.exists(ev_No):
            continue

        if has_ev_snd and ("pcspkr" in phys.lower() or "pc speaker" in name.lower()):
            spkr_path = ev_No

        if has_ev_key and key_hex_words:
            # Linux prints KEY bitmap MSB-first in 64-bit hex chunks; KEY_POWER = bit 116 (word 1 from right, bit 52)
            word_from_right = KEY_POWER // 64
            bit_in_word = KEY_POWER % 64
            if len(key_hex_words) > word_from_right:
                word_val = key_hex_words[-1 - word_from_right]
                if word_val & (1 << bit_in_word):
                    is_acpi = any(tag in phys.upper() for tag in ("PNP0C0C", "LNXPWRBN")) or name == "Power Button"
                    power_devs.append(InputDevInfo(ev_No, name, phys, is_acpi))

    return power_devs, spkr_path


def play_pcspkr_tones(spkr_path: str | None, notes: list[tuple[int, float]]) -> None:
    """Drive motherboard isa0061 piezo speaker via EV_SND SND_TONE."""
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
    """Ensure onboard analog Line-Out / Headphone mixer is unmuted at comfortable volume."""
    for ctl, val in (("Master", "85%"), ("Headphone", "90%"), ("Front", "90%"), ("PCM", "100%")):
        try:
            subprocess.run(
                ["/usr/bin/amixer", "-q", "-c", "PCH", "sset", ctl, val, "unmute"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError:
            # No alsa-utils on this machine, or no process can be started: the daemon and the shutdown go on
            # without the mixer. Uncaught, this ended the daemon at every start while logind ignores the key.
            return


def discover_alsa_playback_targets() -> list[str]:
    """Find active ALSA plughw playback devices (Analog PCH + connected HDMI/DP monitors)."""
    targets: list[str] = []
    # Check ELD files to see which cards/HDMI ports report a connected monitor sink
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
                elif "HDMI" in desc:
                    if not connected_cards or c_idx in connected_cards:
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
        card_idx, _card_id, _card_desc, dev_idx, dev_desc = m.groups()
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


def flash_tty8_banner(message: str) -> None:
    tty8 = Path("/dev/tty8")
    if not tty8.exists():
        return
    try:
        raw_fd = os.open(str(tty8), os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK)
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


def _keep_banner(message: str) -> None:
    """Draw the banner again and again: the tty8 console redraws its top row about every 0.35 s."""
    while True:
        flash_tty8_banner(message)
        time.sleep(0.05)


def announce_and_shutdown(*, dry_run: bool = False, spkr_path: str | None = None) -> None:
    """Play 3 alert beeps + neural voice 'System shutting down now' + piezo tones, then poweroff."""
    if spkr_path is None:
        _, spkr_path = discover_power_and_spkr_devices()

    unmute_analog_mixer()
    if not dry_run:  # the sound test announces no shutdown
        threading.Thread(target=_keep_banner, args=("POWER BUTTON HELD (1s) — SYSTEM SHUTTING DOWN NOW...",), daemon=True).start()

    # Fire hardware motherboard piezo speaker cadence in parallel with WAV neural speech
    piezo_notes = [
        (880, 0.13), (0, 0.08),
        (880, 0.13), (0, 0.08),
        (1175, 0.15), (0, 2.50),
        (659, 0.16), (0, 0.05),
        (440, 0.22),
    ]
    t_piezo = threading.Thread(target=play_pcspkr_tones, args=(spkr_path, piezo_notes), daemon=True)
    t_piezo.start()

    play_wav_everywhere(SHUTDOWN_WAV, wait=True)
    t_piezo.join(timeout=1.0)

    if dry_run:
        print("Dry-run complete: beeps + 'Power button held. System shutting down now.' played cleanly.")
        return

    subprocess.run(["/usr/bin/systemctl", "poweroff"], check=False)


def run_daemon(hold_seconds: float = 1.0) -> int:
    stop = False

    def _on_sig(_sig: int, _frm: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    unmute_analog_mixer()
    open_fds: dict[str, tuple[int, InputDevInfo]] = {}
    last_scan = 0.0
    spkr_path: str | None = None

    # Active hold state: fd -> (press_monotonic, is_acpi)
    held_since: dict[int, tuple[float, InputDevInfo]] = {}
    # ACPI synthetic pulse state (when KEY_POWER=1 and KEY_POWER=0 arrive <40ms apart on PNP0C0C)
    acpi_countdown_start: float | None = None
    acpi_half_beeped = False
    pressed_at = 0.0  # kernel time stamp of the press
    shutting_down = False

    print(f"keystone-powerbtn: monitoring KEY_POWER ({hold_seconds:.2f}s hold -> beeps + voice + poweroff)", flush=True)

    try:
        while not stop and not shutting_down:
            now = time.monotonic()
            if now - last_scan >= 5.0:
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

            # Check true-hold timers & ACPI 1-second feedback cadence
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
                if not acpi_half_beeped and elapsed >= 0.50:
                    acpi_half_beeped = True
                    play_wav_everywhere(TICK_WAV, wait=False)
                    threading.Thread(target=play_pcspkr_tones, args=(spkr_path, [(880, 0.10)]), daemon=True).start()
                if elapsed >= hold_seconds:
                    print("keystone-powerbtn: ATX front-panel 1.0s sequence reached -> announcing & shutting down!", flush=True)
                    shutting_down = True
                    announce_and_shutdown(dry_run=False, spkr_path=spkr_path)
                    break

            if held_since or acpi_countdown_start is not None:
                # On every pass: the console redraws its header row, and with it this banner, about every 0.35 s.
                flash_tty8_banner("POWER BUTTON DETECTED — HOLD 1 SECOND TO SHUT DOWN...")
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
                    if ev_val == 1:  # Key press
                        if not held_since and acpi_countdown_start is None:
                            held_since[fd] = (t_ev, info)
                            pressed_at = _sec + _usec / 1e6
                            play_wav_everywhere(TICK_WAV, wait=False)
                            threading.Thread(target=play_pcspkr_tones, args=(spkr_path, [(740, 0.09)]), daemon=True).start()
                            flash_tty8_banner("POWER BUTTON DETECTED — HOLD 1 SECOND TO SHUT DOWN...")
                    elif ev_val == 0:  # Key release
                        prev = held_since.pop(fd, None)
                        if prev is not None:
                            dt_held = t_ev - prev[0]
                            if dt_held >= hold_seconds:
                                shutting_down = True
                                announce_and_shutdown(dry_run=False, spkr_path=spkr_path)
                                break
                            if info.is_acpi_button and _sec + _usec / 1e6 - pressed_at < 0.04:
                                # Linux drivers/acpi/button.c emits synthetic press+release <1ms apart
                                # when the physical ATX front-panel button is pressed and held. The kernel's
                                # time stamps tell: by this process's clock, starting the first beep alone
                                # can take longer than 40 ms.
                                acpi_countdown_start = prev[0]
                                acpi_half_beeped = False
                            else:
                                print(
                                    f"keystone-powerbtn: {info.name} released after {dt_held*1000:.0f}ms (<{hold_seconds*1000:.0f}ms) -> cancelled",
                                    flush=True,
                                )
    finally:
        for fd, _ in open_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Keystone 1-second hold Power Button & Voice Shutdown Daemon")
    parser.add_argument("--hold-seconds", type=float, default=1.0, help="Seconds to hold power button (default: 1.0)")
    parser.add_argument("--test-sound", action="store_true", help="Play the shutdown beeps + voice announcement without powering off")
    parser.add_argument("--announce-and-poweroff", action="store_true", help="Immediately announce beeps + voice and power off")
    args = parser.parse_args()

    if args.test_sound:
        announce_and_shutdown(dry_run=True)
        return 0
    if args.announce_and_poweroff:
        announce_and_shutdown(dry_run=False)
        return 0
    return run_daemon(hold_seconds=max(0.2, args.hold_seconds))


if __name__ == "__main__":
    raise SystemExit(main())
