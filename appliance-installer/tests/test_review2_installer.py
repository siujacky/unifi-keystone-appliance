#!/usr/bin/env python3
"""Regression tests for the second review of install-appliance.sh, build-bundle.sh and the unit files.

Nothing here needs root, Docker, a network or a GPU. The installer itself only ever runs with
`--dry-run`, on a PATH that holds a handful of query tools and nothing that can change the machine
(the one exception runs the shared suite's own dry-run test, on the host PATH that test always uses).
Where the code under test is a real-run branch, the test runs that fragment alone (one function, or
the systemctl calls of Phase 6) with every command in it replaced by a recording shell function.
"""

from __future__ import annotations

import fcntl
import ipaddress
import os
import pty
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import termios
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True

# Same convention as test_appliance_installer.py: a copy of the installer tests itself.
INSTALLER_ROOT = Path(os.environ.get("KEYSTONE_INSTALLER_ROOT") or Path(__file__).resolve().parents[1])
FILES_ROOT = INSTALLER_ROOT / "files"
INSTALLER = INSTALLER_ROOT / "install-appliance.sh"
BUILD_BUNDLE = INSTALLER_ROOT / "build-bundle.sh"
UNIT_DIR = FILES_ROOT / "systemd"

BASH = shutil.which("bash") or "/bin/bash"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

OS_RELEASE = {
    "debian": 'ID=debian\nVERSION_ID="13"\nVERSION_CODENAME=trixie\nPRETTY_NAME="Debian GNU/Linux 13 (trixie)"\n',
    "ubuntu": 'ID=ubuntu\nID_LIKE=debian\nVERSION_ID="24.04"\nVERSION_CODENAME=noble\nPRETTY_NAME="Ubuntu 24.04.2 LTS"\n',
    "arch": 'ID=arch\nPRETTY_NAME="Arch Linux"\n',
}

# Everything a dry run may call: queries only.
READ_ONLY_TOOLS = ("readlink", "dirname", "basename", "uname", "df", "awk", "cat", "grep", "tail", "tr")

# Commands that change a machine. In a dry run none of them may be reached.
MUTATING_TOOLS = (
    "apt-get", "apt-mark", "dpkg", "dpkg-query", "curl", "gpg", "install", "systemctl", "docker", "nvidia-ctk",
    "nvidia-smi", "rustup", "git", "tar", "chown", "chmod", "cp", "rm", "mkdir", "mktemp", "openssl", "dkms",
    "chvt", "sed", "python3", "ufw", "sh", "make", "modprobe", "tee", "sudo", "ln", "mv",
)

MOKUTIL_STUB = """\
case "$1" in
  --sb-state) echo "SecureBoot enabled" ;;
  --test-key)
    if [ "${MOK_ENROLLED:-0}" = "1" ]; then echo "$2 is already enrolled"; exit 1; fi
    echo "$2 is not enrolled" ;;
  *) echo "mokutil $*" >> "$CALL_LOG" ;;
esac
"""

PACMAN_STUB = """\
if [ "$1" = "-Qqo" ]; then
  [ "${PACMAN_OWNER:-}" != "" ] || exit 1
  echo "$PACMAN_OWNER"
  exit 0
fi
echo "pacman $*" >> "$CALL_LOG"
"""


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def script_text() -> str:
    return INSTALLER.read_text(encoding="utf-8")


def make_tool_dir(tmp: Path, stubs: dict[str, str] | None = None, tools: tuple[str, ...] = READ_ONLY_TOOLS) -> Path:
    """A PATH directory holding only the named host tools (as symlinks) and the given stub scripts."""
    bindir = Path(tempfile.mkdtemp(prefix="bin-", dir=tmp))
    for tool in tools:
        real = shutil.which(tool)
        assert real, f"host tool missing: {tool}"
        (bindir / tool).symlink_to(real)
    for name, body in (stubs or {}).items():
        target = bindir / name
        target.unlink(missing_ok=True)
        target.write_text(f"#!{BASH}\n{body}", encoding="utf-8")
        target.chmod(0o755)
    return bindir


def logging_stub(name: str) -> str:
    return f'echo "{name} $*" >> "$CALL_LOG"\n'


def run_dry(tmp: Path, distro: str, *args: str, bindir: Path | None = None, env: dict[str, str] | None = None):
    """Run the installer with --dry-run (always the first argument) on a PATH that holds no host mutator."""
    os_rel = tmp / f"os-release-{distro}"
    os_rel.write_text(OS_RELEASE[distro], encoding="utf-8")
    call_log = tmp / "calls.log"
    call_log.unlink(missing_ok=True)
    run_env = {"PATH": str(bindir or make_tool_dir(tmp)), "LANG": "C", "CALL_LOG": str(call_log)}
    run_env.update(env or {})
    res = subprocess.run(
        [BASH, str(INSTALLER), "--dry-run", "--os-release", str(os_rel), *args],
        capture_output=True,
        text=True,
        env=run_env,
    )
    calls = call_log.read_text(encoding="utf-8") if call_log.exists() else ""
    return res, strip_ansi(res.stdout), strip_ansi(res.stderr), calls


def driver_state_args(tmp: Path) -> tuple[tuple[str, str], tuple[str, str]]:
    """Arguments that make the installer see nvidia_rs as loaded, and as not loaded, on any host."""
    present = tmp / "sys-module-nvidia_rs"
    present.mkdir(exist_ok=True)
    return ("--nvidia-rs-sysfs", str(present)), ("--nvidia-rs-sysfs", str(tmp / "no-such-module"))


def extract_function(name: str) -> str:
    m = re.search(rf"^{re.escape(name)}\(\) \{{\n.*?^\}}\n", script_text(), re.M | re.S)
    assert m, f"shell function {name}() not found in install-appliance.sh"
    return m.group(0)


def default_signals() -> None:
    """Runs in the child, before bash. A test run that was started in the background or under nohup ignores SIGINT or
    SIGHUP, and bash can neither trap nor reset a signal that it found ignored: the fragments that are ended by one
    would run to their end instead."""
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGPIPE):
        signal.signal(sig, signal.SIG_DFL)


def run_fragment(tmp: Path, body: str, *, env: dict[str, str] | None = None, tools: tuple[str, ...] = ()):
    """Run a shell fragment whose external commands are all shell-function stubs defined in `body`."""
    harness = Path(tempfile.mkdtemp(prefix="fragment-", dir=tmp)) / "fragment.sh"
    harness.write_text("set -euo pipefail\n" + body, encoding="utf-8")
    log = tmp / "fragment.log"
    log.unlink(missing_ok=True)
    run_env = {"PATH": str(make_tool_dir(tmp, tools=tools)), "LANG": "C", "LOG": str(log)}
    run_env.update(env or {})
    res = subprocess.run([BASH, str(harness)], capture_output=True, text=True, env=run_env, preexec_fn=default_signals)
    return res, (log.read_text(encoding="utf-8").splitlines() if log.exists() else [])


class DryRunGuardTests(unittest.TestCase):
    def test_dry_run_reaches_no_state_changing_command(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            stubs = {name: logging_stub(name) for name in MUTATING_TOOLS}
            stubs["mokutil"] = MOKUTIL_STUB
            stubs["pacman"] = PACMAN_STUB
            # A query, made on a machine that has this installer's pin file.
            stubs["apt-mark"] = '[ "$*" = showhold ] || ' + logging_stub("apt-mark")
            loaded, fresh = driver_state_args(tmp)
            variants = (
                fresh,
                (*fresh, "--reinstall-nvdriver"),
                (*fresh, "--nvdriver-src", "/nonexistent/nvdriver", "--gsp-profile", "580.178.04", "--advertise-ip", "192.168.10.20"),
                loaded,
                (*loaded, "--reinstall-nvdriver"),
                (*loaded, "--gsp-profile", "580.178.04"),
                ("--skip-nvdriver", "--skip-model-prefetch"),
            )
            for distro in OS_RELEASE:
                for label, bindir in (
                    # Mutators absent: a call to one cannot run and breaks the dry run (exit 127).
                    ("absent", make_tool_dir(tmp)),
                    # Mutators present as recorders: also catches calls hidden behind `|| true`.
                    ("recorded", make_tool_dir(tmp, stubs)),
                ):
                    for extra in variants:
                        with self.subTest(distro=distro, mutators=label, extra=" ".join(a for a in extra if not a.startswith(td))):
                            res, out, err, calls = run_dry(
                                tmp, distro, "--controller-ip", "192.168.10.1", "--pin", "1234", *extra,
                                bindir=bindir, env={"PACMAN_OWNER": "linux-testkern"},
                            )
                            self.assertEqual(res.returncode, 0, err + out)
                            self.assertEqual(calls, "", "a dry run executed a state-changing command")
                            self.assertNotIn("command not found", err)
                            self.assertIn("Installation Complete", out)


class OptionParsingTests(unittest.TestCase):
    """S1-15. --dry-run always comes first, so no variant of the script can start a real install here."""

    VALUE_OPTIONS = (
        "--controller-ip", "--advertise-ip", "--pin", "--install-dir", "--nvdriver-src", "--gsp-profile", "--os-release",
        "--nvidia-rs-sysfs", "--network-backends",
    )

    def test_missing_option_value_is_reported(self) -> None:
        # Every option that takes a value, so that none can fall out of the check unnoticed.
        parser = script_text().split('while [ "$#" -gt 0 ]; do', 1)[1].split("done", 1)[0]
        self.assertEqual(sorted(re.findall(r"^\s+(--[a-z0-9-]+)\)\s.*shift 2 ;;$", parser, re.M)), sorted(self.VALUE_OPTIONS))
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            os_rel = tmp / "os-release"
            os_rel.write_text(OS_RELEASE["debian"], encoding="utf-8")
            for opt in self.VALUE_OPTIONS:
                # At the end of the command line, and in front of another option that would be swallowed.
                for tail in ((), ("--skip-model-prefetch",)):
                    with self.subTest(opt=opt, tail=tail):
                        # Called directly: run_dry() appends its own --os-release after --dry-run, the option
                        # under test comes last here.
                        res = subprocess.run(
                            [BASH, str(INSTALLER), "--dry-run", "--os-release", str(os_rel), opt, *tail],
                            capture_output=True,
                            text=True,
                            env={"PATH": str(make_tool_dir(tmp)), "LANG": "C"},
                        )
                        self.assertNotEqual(res.returncode, 0, "a missing value was accepted")
                        self.assertIn(f"Option {opt} requires a value", strip_ansi(res.stderr))
                        self.assertNotIn("Phase 1/6", res.stdout)

    def test_install_dir_must_be_an_absolute_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for value in ("", "opt/keystone", "./keystone", "-h", "~/keystone"):
                with self.subTest(value=value):
                    res, out, err, _ = run_dry(tmp, "debian", "--install-dir", value)
                    self.assertNotEqual(res.returncode, 0, f"--install-dir {value!r} was accepted")
                    self.assertIn("--install-dir must be an absolute path", err)
                    self.assertNotIn("Phase 1/6", out)
            res, out, err, _ = run_dry(tmp, "debian", "--install-dir", "/srv/ks")
            self.assertEqual(res.returncode, 0, err)

    def test_install_dir_that_the_unit_files_cannot_carry_is_refused(self) -> None:
        # Phase 6 writes the path into the units with `sed "s#/opt/keystone#${INSTALL_DIR}#g"`, and the units
        # use it unquoted: a blank splits ExecStart=, # ends the sed expression, & and \ are rewritten by sed,
        # % is a systemd specifier.
        refused = (
            "/opt/key stone", "/opt/keystone#2", "/opt/a&b", "/opt/100%", "/opt/key\\stone", "/opt/$HOME", "/opt/ks;reboot",
            "/opt/'ks'", '/opt/"ks"', "/opt/ks:1", "/opt/ks=1", "/opt/ks@1", "/opt/ks+1", "/opt/ks,1", "/opt/ks*", "/opt/~ks",
            "/opt/ks\ttab", "/opt/ks\nnewline", "/opt/keyst\u00f6ne",
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for value in refused:
                # The locale decides what a letter is in some shells; here it must not.
                for locale in ("C", "C.UTF-8", "en_US.UTF-8"):
                    with self.subTest(value=value, locale=locale):
                        res, out, err, _ = run_dry(tmp, "debian", "--install-dir", value, env={"LANG": locale, "LC_ALL": locale})
                        self.assertNotEqual(res.returncode, 0, f"--install-dir {value!r} was accepted")
                        self.assertIn("--install-dir may only contain letters, digits and / . _ - :", err)
                        self.assertNotIn("Phase 1/6", out)
            for value in ("/srv/ks", "/opt/Key-Stone_2/v1.0", "/data/keystone/"):
                with self.subTest(value=value):
                    res, out, err, _ = run_dry(tmp, "debian", "--install-dir", value)
                    self.assertEqual(res.returncode, 0, err)
                    self.assertIn(f"Deploying Keystone CUDA Appliance Stack into {value}\n", out)

        # Every character that is let through is one the rendering leaves alone: the three units, rendered
        # with the sed expression of Phase 6 for a path that uses all of them, name that path and no other.
        phase6 = script_text().split("# Phase 6:", 1)[1]
        renders = re.findall(r'^  (sed "s#/opt/keystone#\$\{INSTALL_DIR\}#g") "\$\{FILES_DIR\}/systemd/(keystone[a-z0-9-]*\.service)"', phase6, re.M)
        self.assertEqual(sorted(unit for _, unit in renders), ["keystone-powerbtn.service", "keystone-tty1.service", "keystone.service"])
        odd = "/srv/Key-Stone_2/v1.0"
        with tempfile.TemporaryDirectory() as td:
            for sed_call, unit in renders:
                with self.subTest(unit=unit):
                    source = (UNIT_DIR / unit).read_text(encoding="utf-8")
                    res, _ = run_fragment(Path(td), f'INSTALL_DIR="{odd}"\n{sed_call} "$UNIT"\n', env={"UNIT": str(UNIT_DIR / unit)}, tools=("sed",))
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(res.stdout, source.replace("/opt/keystone", odd))
                    self.assertNotIn("/opt/keystone", res.stdout)

    def test_skip_and_reinstall_of_the_driver_exclude_each_other(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, out, err, _ = run_dry(Path(td), "debian", "--skip-nvdriver", "--reinstall-nvdriver")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("--skip-nvdriver and --reinstall-nvdriver exclude each other", err)
            self.assertNotIn("Phase 1/6", out)

    def test_bad_pin_and_addresses_stop_before_phase_1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for opt, value in (
                ("--pin", "123"),
                ("--pin", "123456789"),
                ("--pin", "12ab"),
                ("--controller-ip", "unifi.local"),
                ("--controller-ip", "999.1.1.1"),
                ("--controller-ip", "192.168.10"),
                ("--advertise-ip", "256.1.1.1"),
                ("--advertise-ip", "10.0.0.5/24"),
            ):
                with self.subTest(opt=opt, value=value):
                    res, out, err, _ = run_dry(tmp, "debian", opt, value)
                    self.assertNotEqual(res.returncode, 0, f"{opt} {value} was accepted")
                    self.assertIn(opt, err)
                    self.assertNotIn("Phase 1/6", out)

    def test_address_check_agrees_with_the_config_library(self) -> None:
        # keystone_config_lib validates with ipaddress.IPv4Address; the up-front check must not disagree.
        samples = (
            "192.168.10.1", "0.0.0.0", "255.255.255.255", "10.0.0.255", "256.0.0.1", "1.2.3", "1.2.3.4.5",
            "01.2.3.4", "192.168.010.1", "a.b.c.d", "1..2.3", "1.2.3.-4", "1.2.3.4x",
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for sample in samples:
                try:
                    ipaddress.IPv4Address(sample)
                    valid = True
                except ValueError:
                    valid = False
                with self.subTest(sample=sample, valid=valid):
                    res, _, err, _ = run_dry(tmp, "debian", "--controller-ip", sample, "--skip-nvdriver")
                    self.assertEqual(res.returncode == 0, valid, err)

    def test_valid_values_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, out, err, _ = run_dry(
                Path(td), "debian", "--controller-ip", "192.168.10.1", "--advertise-ip", "192.168.10.20", "--pin", "12345678"
            )
            self.assertEqual(res.returncode, 0, err)
            self.assertIn("init --controller-ip 192.168.10.1 --mark-configured --advertise-ip 192.168.10.20", out)


class CliContractTests(unittest.TestCase):
    """S1-01: what the installer passes to the tools it deploys must be what those tools accept."""

    def _config_ctl(self, sandbox: Path, argv: list[str]):
        no_tools = sandbox / "no-host-tools"
        no_tools.mkdir(exist_ok=True)
        return subprocess.run(
            [sys.executable, "-B", str(FILES_ROOT / "bin/keystone-config-ctl.py"), *argv],
            capture_output=True,
            text=True,
            # No docker, ufw or hostnamectl in reach, and the appliance state file inside the sandbox.
            env={"PATH": str(no_tools), "KEYSTONE_APPLIANCE_STATE": str(sandbox / "etc/keystone-appliance/appliance.json")},
        )

    def test_s1_01_config_ctl_accepts_every_call_the_installer_makes(self) -> None:
        seeds = (
            (),
            ("--controller-ip", "192.168.10.1"),
            ("--advertise-ip", "192.168.10.20"),
            ("--controller-ip", "192.168.10.1", "--advertise-ip", "192.168.10.20"),
        )
        for seed in seeds:
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                kdir = tmp / "opt/keystone"
                res, out, err, _ = run_dry(tmp, "debian", "--install-dir", str(kdir), *seed)
                self.assertEqual(res.returncode, 0, err)
                # The dry run prints the array the real run executes; split on blanks like the print joined it.
                printed = next(ln for ln in out.splitlines() if ln.startswith("  [DRY-RUN] keystone-config-ctl "))
                argv = printed.split("keystone-config-ctl ", 1)[1].split(" ")
                kdir.mkdir(parents=True)
                shutil.copy2(FILES_ROOT / "compose/config.default.yaml", kdir / "config.default.yaml")
                ctl = self._config_ctl(tmp, argv)
                self.assertEqual(ctl.returncode, 0, f"keystone-config-ctl rejected {argv}: {ctl.stderr}")
                env_text = (kdir / ".env").read_text(encoding="utf-8")
                self.assertIn(f"KEYSTONE_CONTROLLER_IP={'192.168.10.1' if '--controller-ip' in seed else '192.168.1.1'}\n", env_text)
                self.assertTrue((kdir / "config.yaml").is_file())
                self.assertTrue((tmp / "etc/keystone-appliance/appliance.json").is_file())

                # The second call the installer makes to the same tool (not printed by the dry run).
                self.assertIn('/usr/local/bin/keystone-config-ctl pin --set "$INITIAL_PIN"\n', script_text())
                pin = self._config_ctl(tmp, ["pin", "--set", "2580"])
                self.assertEqual(pin.returncode, 0, pin.stderr)

    def test_options_passed_to_the_deployed_tools_exist(self) -> None:
        sources = script_text() + "".join(p.read_text(encoding="utf-8") for p in sorted(UNIT_DIR.glob("*.service")))
        for tool, script in (
            ("keystone-gpu-autoconfig", "gpu-autoconfig.py"),
            ("keystone-prefetch-models", "prefetch-models.py"),
            ("keystone-vram-warmup", "vram-warmup.py"),
            ("keystone-tty1-console", "keystone-tty1-console.py"),
        ):
            defined = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', (FILES_ROOT / "bin" / script).read_text(encoding="utf-8")))
            passed = set()
            for call in re.findall(rf"{tool}\b([^\n]*)", sources):
                passed.update(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", call))
            if tool == "keystone-prefetch-models":
                # The real run builds its arguments in an array.
                passed.update(re.findall(r"PREFETCH_FLAGS\+?=\((--[a-z-]+)", sources))
            with self.subTest(tool=tool):
                self.assertTrue(passed, f"no call of {tool} found")
                self.assertEqual(passed - defined, set(), f"{tool} is called with options {script} does not define")


class PackagePlanTests(unittest.TestCase):
    def test_s1_05_apt_installs_sudo_for_the_vendor_driver_script(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for distro in ("debian", "ubuntu"):
                with self.subTest(distro=distro):
                    res, out, err, _ = run_dry(Path(td), distro)
                    self.assertEqual(res.returncode, 0, err)
                    base = next(ln for ln in out.splitlines() if "apt-get install" in ln and "build-essential" in ln)
                    self.assertIn(" sudo ", base + " ")

    def test_s1_10_nvidia_userspace_lists_per_distro(self) -> None:
        expected = {
            "debian": ("debian12", "nvidia-driver-cuda libcuda1 libnvidia-ml1 libnvidia-encode1 libnvcuvid1 nvidia-persistenced firmware-nvidia-gsp"),
            "ubuntu": ("ubuntu2404", "nvidia-headless-no-dkms-580 nvidia-utils-580 libnvidia-encode-580 libnvidia-decode-580"),
        }
        with tempfile.TemporaryDirectory() as td:
            for distro, (repo, pkgs) in expected.items():
                with self.subTest(distro=distro):
                    # No nvidia-smi on this PATH, so the userspace branch is planned.
                    res, out, err, _ = run_dry(Path(td), distro)
                    self.assertEqual(res.returncode, 0, err)
                    plan = next(ln for ln in out.splitlines() if "nvidia-driver-pinning-580" in ln)
                    self.assertIn(f"then {pkgs} ({repo} repo)", plan)
                    self.assertLess(plan.index("nvidia-driver-pinning-580"), plan.index(pkgs))
                    # The exact release comes first in the plan, and the firmware check after the packages.
                    pin = "Pin the NVIDIA userspace to 580.178.04 (/etc/apt/preferences.d/keystone-nvidia-userspace)"
                    self.assertLess(plan.index(pin), plan.index("nvidia-driver-pinning-580"))
                    self.assertLess(plan.index(pkgs), plan.index("check the 580.178.04 GSP firmware"))

        text = script_text()
        # Names that exist in neither distro's repositories, and the fallback that installs the full driver stack.
        for gone in ("libcuda1-580", "libnvidia-ml1-580", "cuda-drivers"):
            self.assertNotIn(gone, text)
        # Both installs stop the installer with a message that names what failed.
        self.assertRegex(text, r"apt-get install -y --no-install-recommends nvidia-driver-pinning-580 \\\n\s+\|\| die ")
        self.assertRegex(text, r'apt-get install -y --no-install-recommends "\$\{nv_userspace\[@\]\}" \\\n\s+\|\| die .*\$\{nv_userspace\[\*\]\}')

    def test_s1_10_userspace_is_pinned_to_the_release_the_driver_boots(self) -> None:
        apt = extract_function("install_os_packages_apt")
        version = re.search(r'^\s+local nv_version="([0-9.]+)"$', apt, re.M)
        self.assertTrue(version, "the pinned release must be named once, in install_os_packages_apt()")
        self.assertEqual(version.group(1), "580.178.04")

        # The preferences file as the real run writes it, into a sandbox.
        pin_file = "/etc/apt/preferences.d/keystone-nvidia-userspace"
        heredoc = re.search(rf"^\s+cat > {re.escape(pin_file)} <<PIN\n.*?^PIN\n", apt, re.M | re.S)
        self.assertTrue(heredoc, "the pin file is not written")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "etc/apt/preferences.d").mkdir(parents=True)
            body = f'nv_version="{version.group(1)}"\n' + heredoc.group(0).replace(pin_file, f"$SANDBOX{pin_file}")
            res, _ = run_fragment(tmp, body, env={"SANDBOX": str(tmp)}, tools=("cat",))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(
                (tmp / pin_file.lstrip("/")).read_text(encoding="utf-8"),
                "Package: src:nvidia-graphics-drivers:any src:nvidia-graphics-drivers-580:any src:nvidia-persistenced"
                " src:nvidia-modprobe src:nvidia-settings src:nvidia-xconfig\n"
                "Pin: version 580.178.04*\n"
                "Pin-Priority: 1001\n",
            )

            # Fail closed: without that release's GSP firmware on disk the installer stops.
            check = re.search(r'^\s+ls /lib/firmware/nvidia/"\$\{nv_version\}"/gsp_\*\.bin >/dev/null 2>&1 \\\n\s+\|\| die .*\n', apt, re.M)
            self.assertTrue(check, "the firmware check is missing")
            stubs = f'nv_version="{version.group(1)}"\ndie() {{ printf \'DIE %s\\n\' "$*" >> "$LOG"; exit 1; }}\n'
            body = stubs + check.group(0).replace("/lib/firmware", "$SANDBOX/lib/firmware")
            res, log = run_fragment(tmp, body, env={"SANDBOX": str(tmp)}, tools=("ls",))
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertTrue(log and log[0].startswith("DIE apt did not install the NVIDIA 580.178.04 userspace with its GSP firmware"), log)
            fw_dir = tmp / "lib/firmware/nvidia/580.178.04"
            fw_dir.mkdir(parents=True)
            (fw_dir / "gsp_ga10x.bin").write_bytes(b"\0")
            res, log = run_fragment(tmp, body, env={"SANDBOX": str(tmp)}, tools=("ls",))
            self.assertEqual((res.returncode, log), (0, []), res.stderr)
            # The firmware of the branch tip does not satisfy it.
            fw_dir.rename(tmp / "lib/firmware/nvidia/580.196.11")
            res, log = run_fragment(tmp, body, env={"SANDBOX": str(tmp)}, tools=("ls",))
            self.assertEqual(res.returncode, 1, res.stderr)

        # apt reads preferences.d in name order and the first record that matches a version sets its priority,
        # so this file has to come before the one nvidia-driver-pinning-580 installs.
        name = Path(pin_file).name
        self.assertEqual(sorted([name, "nvidia-driver-pin"])[0], name)
        self.assertRegex(name, r"^[A-Za-z0-9_-]+$", "apt ignores preference files with other characters or extensions")
        # Written before either install, checked after both, and all of it in the real-run branch only.
        order = [
            apt.index('if [ "$DRY_RUN" != "1" ]; then\n      tmp_deb='),
            apt.index(f"cat > {pin_file} <<PIN"),
            apt.index("apt-get install -y --no-install-recommends nvidia-driver-pinning-580"),
            apt.index('apt-get install -y --no-install-recommends "${nv_userspace[@]}"'),
            apt.index('ls /lib/firmware/nvidia/"${nv_version}"/gsp_*.bin'),
            apt.index("mapfile -t nv_pkgs"),
            apt.index("    else\n      printf '  [DRY-RUN] Pin the NVIDIA userspace"),
        ]
        self.assertEqual(order, sorted(order))
        self.assertIn("pinned to exactly `580.178.04`", (INSTALLER_ROOT / "README.md").read_text(encoding="utf-8"))

    def _run_hold_block(self, tmp: Path, apt_mark_rc: int):
        lines = script_text().splitlines()
        start = next(i for i, ln in enumerate(lines) if ln.strip().startswith("mapfile -t nv_pkgs"))
        indent = lines[start + 1][: len(lines[start + 1]) - len(lines[start + 1].lstrip())]
        self.assertTrue(lines[start + 1].strip().startswith('if [ "${#nv_pkgs[@]}"'))
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == f"{indent}fi")
        block = textwrap.dedent("\n".join(lines[start : end + 1]))
        stubs = textwrap.dedent(
            """\
            ok() { printf 'OK %s\\n' "$*" >> "$LOG"; }
            warn() { printf 'WARN %s\\n' "$*" >> "$LOG"; }
            # Answers like dpkg-query -W with Package:Status-Status: installed packages plus virtual Provides:
            # entries (empty status) and removed/uninstalled entries that apt-mark hold rejects.
            dpkg-query() {
              local entry pat pkg
              for entry in nvidia-utils-580:installed libnvidia-compute-580:installed libcuda1:installed \\
                           libnvcuvid1:installed firmware-nvidia-gsp:installed nvidia-driver-pinning-580:installed \\
                           nvidia-container-toolkit:installed nvidia-container-toolkit-base:installed \\
                           libnvidia-container1:installed libnvidia-container-tools:installed \\
                           libcuda.so.1: libnvidia-ml.so.1: nvidia-driver-pinning:not-installed \\
                           libnvidia-gpucomp-580.178.04:config-files docker-ce:installed firmware-linux-free:installed; do
                pkg="${entry%%:*}"
                for pat in "$@"; do
                  case "$pat" in -*) continue ;; esac
                  # shellcheck disable=SC2254
                  case "$pkg" in $pat) printf '%s\\n' "$entry"; break ;; esac
                done
              done
            }
            apt-mark() { printf 'apt-mark %s\\n' "$*" >> "$LOG"; return "$APT_MARK_RC"; }
            """
        )
        return run_fragment(tmp, stubs + block + "\n", env={"APT_MARK_RC": str(apt_mark_rc)}, tools=("grep", "sort"))

    def test_s1_17_hold_leaves_the_container_toolkit_alone(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, log = self._run_hold_block(Path(td), 0)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(
                log[0],
                "apt-mark hold firmware-nvidia-gsp libcuda1 libnvcuvid1 libnvidia-compute-580 nvidia-driver-pinning-580 nvidia-utils-580",
            )
            self.assertEqual(log[1], "OK Pinned 6 NVIDIA userspace packages via apt-mark hold")

    def test_s1_17_failed_hold_is_not_reported_as_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, log = self._run_hold_block(Path(td), 1)
            self.assertEqual(res.returncode, 0, "a failed hold must not abort the install: " + res.stderr)
            self.assertTrue(log[0].startswith("apt-mark hold "))
            self.assertFalse([ln for ln in log if ln.startswith("OK ")], log)
            self.assertTrue([ln for ln in log if ln.startswith("WARN ") and "NOT pinned" in ln], log)

    def test_s1_09_arch_takes_headers_of_the_running_kernel_without_partial_upgrade(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            with_pacman = make_tool_dir(tmp, {"pacman": PACMAN_STUB})

            res, out, err, calls = run_dry(tmp, "arch", bindir=with_pacman, env={"PACMAN_OWNER": "linux-testkern"})
            self.assertEqual(res.returncode, 0, err)
            plan = next(ln for ln in out.splitlines() if "[DRY-RUN] pacman " in ln)
            self.assertTrue(plan.startswith("  [DRY-RUN] pacman -S --needed --noconfirm "), plan)
            self.assertTrue(plan.endswith(" linux-testkern-headers"), plan)
            self.assertEqual(calls, "", "the dry run called pacman for more than the ownership query")

            # The running kernel is no longer owned by any package (its package was upgraded since boot, the
            # usual state between a system update and the reboot): the dry run says what would stop the real
            # run, and still prints the whole plan.
            res, out, err, calls = run_dry(tmp, "arch", bindir=with_pacman, env={"PACMAN_OWNER": ""})
            self.assertEqual(res.returncode, 0, err)
            warning = [ln for ln in err.splitlines() if "No installed package owns the running kernel" in ln]
            self.assertEqual(len(warning), 1, err)
            self.assertTrue(warning[0].startswith("  [WARN] "), warning)
            self.assertTrue(warning[0].endswith(": a real run stops here until the machine is rebooted"), warning)
            self.assertNotIn("[ERROR]", err)
            self.assertRegex(out, r"\[DRY-RUN\] pacman -S --needed --noconfirm .* linux(-[a-z]+)?-headers\n")
            for phase in range(2, 7):
                self.assertIn(f"Phase {phase}/6", out)
            self.assertIn("Installation Complete", out)
            self.assertEqual(calls, "", "the dry run called pacman for more than the ownership query")

            # Host without pacman: the dry run still produces a plan.
            res, out, err, _ = run_dry(tmp, "arch")
            self.assertEqual(res.returncode, 0, err)
            self.assertRegex(out, r"\[DRY-RUN\] pacman -S --needed --noconfirm .* linux(-[a-z]+)?-headers\n")

        text = script_text()
        # -Sy without -u is a partial upgrade (the die messages may still tell the operator to run -Syu).
        self.assertEqual(re.findall(r"run_cmd pacman (\S+)", text), ["-S"])

    def test_s1_09_real_run_stops_when_pacman_fails_or_headers_are_missing(self) -> None:
        # install_os_packages_arch() in its real-run mode; pacman and uname are recorders, nothing else is called.
        stubs = textwrap.dedent(
            """\
            DRY_RUN=0
            say() { :; }
            warn() { printf 'WARN %s\\n' "$*" >> "$LOG"; }
            die() { printf 'DIE %s\\n' "$*" >> "$LOG"; exit 1; }
            run_cmd() { "$@"; }
            write_pre_blacklist_for_nvdriver() { printf 'blacklist\\n' >> "$LOG"; }
            uname() { echo "9.9.9-1-nosuchkernel"; }
            pacman() {
              if [ "$1" = "-Qqo" ]; then
                [ -n "$OWNER" ] || { echo "error: No package owns $2" >&2; return 1; }
                echo "$OWNER"
                return 0
              fi
              printf 'pacman %s\\n' "$*" >> "$LOG"
              return "$PACMAN_RC"
            }
            """
        )
        body = stubs + extract_function("install_os_packages_arch") + "install_os_packages_arch\n"
        with tempfile.TemporaryDirectory() as td:
            res, log = run_fragment(Path(td), body, env={"PACMAN_RC": "0", "OWNER": "linux-nosuchkernel"})
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertEqual(log[:2], ["blacklist", "pacman -Qq nvidia-utils"])
            del log[1]
            self.assertTrue(log[1].startswith("pacman -S --needed --noconfirm "), log)
            self.assertTrue(log[1].endswith(" docker-compose nvidia-container-toolkit linux-nosuchkernel-headers"), log)
            # Installed (the query answered yes): not named again. Named, pacman would replace it with the release
            # its database knows by now, also against the IgnorePkg line the installer recommends.
            self.assertNotIn("nvidia-utils", log[1])
            self.assertEqual(log[2], "DIE Headers for the running kernel 9.9.9-1-nosuchkernel are missing: run 'pacman -Syu', reboot and re-run")

            res, log = run_fragment(Path(td), body, env={"PACMAN_RC": "1", "OWNER": "linux-nosuchkernel"})
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertEqual(log[1], "pacman -Qq nvidia-utils")
            # Not installed (the query answered no): a first install names it.
            self.assertTrue(log[2].endswith(" docker-compose nvidia-utils nvidia-container-toolkit linux-nosuchkernel-headers"), log)
            self.assertEqual(log[3], "DIE pacman could not install the packages: run 'pacman -Syu', reboot and re-run")

            # No package owns the running kernel: unlike the dry run, the real run stops there, before it
            # writes the blacklist or installs anything.
            res, log = run_fragment(Path(td), body, env={"PACMAN_RC": "0", "OWNER": ""})
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertEqual(log, ["DIE No installed package owns the running kernel 9.9.9-1-nosuchkernel (kernel upgraded since boot?): reboot and re-run"])
            self.assertEqual(res.stderr, "", "pacman's own error text for the query is not the installer's message")

    @staticmethod
    def _apt_fragment() -> str:
        """install_os_packages_apt() in its real-run mode: apt, dpkg and the downloads are models, /etc/apt and
        /lib/firmware are in the sandbox. What `apt-get install` of the userspace brings: nvidia-smi on PATH
        (for this run and the next) and the GSP firmware of the release named in APT_DELIVERS."""
        fn = extract_function("install_os_packages_apt")
        for host_path in ("/etc/apt/", "/lib/firmware/"):
            assert host_path in fn, host_path
            fn = fn.replace(host_path, f"$SANDBOX{host_path}")
        # Fail closed: the function may name no other path of the machine the test runs on.
        assert re.findall(r"(?<!\$SANDBOX)/(?:etc|usr|var|lib|boot|root|opt)/\S*", fn) == [], fn
        stubs = textwrap.dedent(
            """\
            DRY_RUN="${DRY:-0}"
            DISTRO_FAMILY=debian
            DEB_ARCH=amd64
            CUDA_REPO_ARCH=x86_64
            VERSION_CODENAME=trixie
            say() { :; }
            ok() { printf 'OK %s\\n' "$*" >> "$LOG"; }
            warn() { printf 'WARN %s\\n' "$*" >> "$LOG"; }
            die() { printf 'DIE %s\\n' "$*" >> "$LOG"; exit 1; }
            write_pre_blacklist_for_nvdriver() { :; }
            for cmd in curl gpg dpkg rm install chmod; do
              eval "$cmd() { printf '$cmd %s\\\\n' \\"\\$*\\" >> \\"\\$LOG\\"; }"
            done
            apt-mark() {
              if [ "$*" = showhold ]; then [ ! -e "$SANDBOX/held" ] || cat "$SANDBOX/held"; return 0; fi
              printf 'apt-mark %s\\n' "$*" >> "$LOG"
              [ "$1" != hold ] || printf '%s\\n' "${@:2}" >> "$SANDBOX/held"
            }
            mktemp() { echo "$SANDBOX/tmp.deb"; }
            dpkg-query() { printf '%s\\n' nvidia-driver-cuda:installed libcuda1:installed firmware-nvidia-gsp:installed libcuda.so.1: nvidia-container-toolkit:installed; }
            apt-get() {
              printf 'apt-get %s\\n' "$*" >> "$LOG"
              case "$*" in
                *" nvidia-driver-cuda libcuda1 "*)
                  "$REAL_CP" -p "$SANDBOX/staged/nvidia-smi" "$SANDBOX/installed-bin/nvidia-smi"
                  if [ -n "$APT_DELIVERS" ]; then
                    "$REAL_MKDIR" -p "$SANDBOX/lib/firmware/nvidia/$APT_DELIVERS"
                    : > "$SANDBOX/lib/firmware/nvidia/$APT_DELIVERS/gsp_ga10x.bin"
                  fi
                  return "${FAILS_BEHIND_IT:-0}" ;;
              esac
            }
            """
        )
        return stubs + extract_function("run_cmd") + fn + "install_os_packages_apt\nprintf 'RETURNED\\n' >> \"$LOG\"\n"

    @staticmethod
    def _apt_machine(tmp: Path, name: str, *, userspace_of: str = "") -> tuple[Path, Path]:
        """A sandbox machine with Docker and the container toolkit installed, and a PATH for it. With
        `userspace_of`, somebody else has installed the NVIDIA userspace of that release before."""
        sandbox = tmp / name
        for d in ("etc/apt/preferences.d", "etc/apt/keyrings", "etc/apt/sources.list.d", "installed-bin", "staged"):
            (sandbox / d).mkdir(parents=True)
        for tool, where in (("docker", "installed-bin"), ("nvidia-ctk", "installed-bin"), ("nvidia-smi", "staged")):
            (sandbox / where / tool).write_text(f"#!{BASH}\nexit 0\n", encoding="utf-8")
            (sandbox / where / tool).chmod(0o755)
        if userspace_of:
            shutil.copy2(sandbox / "staged/nvidia-smi", sandbox / "installed-bin/nvidia-smi")
            (sandbox / "lib/firmware/nvidia" / userspace_of).mkdir(parents=True)
            (sandbox / "lib/firmware/nvidia" / userspace_of / "gsp_ga10x.bin").write_bytes(b"\0")
        return sandbox, make_tool_dir(tmp, tools=("uname", "grep", "sort", "cat", "ls", "sed"))

    @staticmethod
    def _apt_run(tmp: Path, sandbox: Path, tooldir: Path, body: str, *, delivers: str, dry: bool = False, env: dict[str, str] | None = None):
        run_env = {
            "PATH": f"{tooldir}{os.pathsep}{sandbox / 'installed-bin'}",
            "SANDBOX": str(sandbox),
            "APT_DELIVERS": delivers,
            "DRY": "1" if dry else "0",
            "REAL_CP": shutil.which("cp") or "/bin/cp",
            "REAL_MKDIR": shutil.which("mkdir") or "/bin/mkdir",
            **(env or {}),
        }
        return run_fragment(tmp, body, env=run_env)

    USERSPACE_INSTALL = "apt-get install -y --no-install-recommends nvidia-driver-cuda libcuda1 libnvidia-ml1 libnvidia-encode1 libnvcuvid1 nvidia-persistenced firmware-nvidia-gsp"
    NO_FIRMWARE = "DIE apt did not install the NVIDIA 580.178.04 userspace with its GSP firmware"
    ALREADY = "OK NVIDIA userspace (nvidia-smi) already installed"

    def test_s1_10_firmware_check_stops_the_rerun_after_a_run_it_stopped(self) -> None:
        body = self._apt_fragment()
        pin_file = "etc/apt/preferences.d/keystone-nvidia-userspace"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # A new machine; apt installs the userspace, but of the newest 580 release (the pinned one was
            # withdrawn, or the pin did not take). nvidia-smi is there afterwards, the firmware nvidia_rs boots is not.
            sandbox, tooldir = self._apt_machine(tmp, "fresh")
            for attempt in ("first run", "re-run", "second re-run"):
                with self.subTest(attempt=attempt):
                    res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.196.11")
                    self.assertEqual(res.returncode, 1, f"{attempt}: the installer went on without the firmware: {log}")
                    self.assertIn(self.USERSPACE_INSTALL, log)
                    self.assertTrue(log[-1].startswith(self.NO_FIRMWARE), log)
                    self.assertNotIn(self.ALREADY, log)
                    self.assertFalse([ln for ln in log if ln.startswith("apt-mark ")], "a userspace nvidia_rs cannot boot was put on hold")
                    self.assertTrue((sandbox / "installed-bin/nvidia-smi").is_file())
                    self.assertTrue((sandbox / pin_file).is_file())

            # The dry run of such a re-run plans the install again and touches nothing.
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04", dry=True)
            self.assertEqual((res.returncode, log), (0, ["RETURNED"]), res.stderr)
            self.assertIn("[DRY-RUN] Pin the NVIDIA userspace to 580.178.04 ", res.stdout)
            self.assertFalse((sandbox / "lib/firmware/nvidia/580.178.04").exists())

            # Once apt delivers the pinned release, the same re-run finishes the install: check, then hold.
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04")
            self.assertEqual(res.returncode, 0, f"{res.stderr}{log}")
            self.assertEqual(log[-3:], ["apt-mark hold firmware-nvidia-gsp libcuda1 nvidia-driver-cuda", "OK Pinned 3 NVIDIA userspace packages via apt-mark hold", "RETURNED"])
            self.assertLess(log.index(self.USERSPACE_INSTALL), len(log) - 3)

            # And from then on the finished install is left alone.
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.196.11")
            self.assertEqual(res.returncode, 0, f"{res.stderr}{log}")
            self.assertEqual(log[-2:], [self.ALREADY, "RETURNED"])
            self.assertFalse([ln for ln in log if "nvidia" in ln and ln.startswith(("apt-get install", "apt-mark ", "dpkg "))], log)

            # Until the firmware goes missing: the step is repeated then, though the packages are on hold.
            shutil.rmtree(sandbox / "lib/firmware")
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04")
            self.assertEqual((res.returncode, self.USERSPACE_INSTALL in log), (0, True), f"{res.stderr}{log}")

    def test_s1_10_a_run_that_apt_ended_behind_the_unpacking_is_repeated(self) -> None:
        # A package's own script failed (a full /boot): nvidia-smi and the firmware are there, the hold is not.
        body = self._apt_fragment()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sandbox, tooldir = self._apt_machine(tmp, "unpacked")
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04", env={"FAILS_BEHIND_IT": "100"})
            self.assertEqual(res.returncode, 1, log)
            self.assertTrue(log[-1].startswith("DIE apt could not install the NVIDIA 580 userspace"), log)
            self.assertTrue((sandbox / "installed-bin/nvidia-smi").is_file() and (sandbox / "lib/firmware/nvidia/580.178.04").is_dir())
            # The operator's own holds are none of the userspace: this installer never holds the container toolkit.
            (sandbox / "held").write_text("linux-image-amd64\nnvidia-container-toolkit\n", encoding="utf-8")
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04", dry=True)
            self.assertIn("[DRY-RUN] Pin the NVIDIA userspace to 580.178.04 ", res.stdout, "a dry run says what the next run does")
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04")
            self.assertEqual(res.returncode, 0, f"{res.stderr}{log}")
            self.assertIn("apt-mark hold firmware-nvidia-gsp libcuda1 nvidia-driver-cuda", log)
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04")
            self.assertEqual(log[-2:], [self.ALREADY, "RETURNED"], res.stderr)
            # A finished Ubuntu: of the packages on hold there, the pinning package alone has nvidia-driver in its name.
            (sandbox / "held").write_text("libnvidia-encode-580\nnvidia-driver-pinning-580\nnvidia-utils-580\n", encoding="utf-8")
            ubuntu = body.replace("DISTRO_FAMILY=debian\n", "DISTRO_FAMILY=ubuntu\n")
            self.assertNotEqual(ubuntu, body)
            res, log = self._apt_run(tmp, sandbox, tooldir, ubuntu, delivers="580.178.04")
            self.assertEqual(log[-2:], [self.ALREADY, "RETURNED"], res.stderr)

    def test_s1_10_good_install_and_foreign_userspace_are_treated_as_before(self) -> None:
        body = self._apt_fragment()
        pin_file = "etc/apt/preferences.d/keystone-nvidia-userspace"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # The good case: one run, pinned, installed, checked, held.
            sandbox, tooldir = self._apt_machine(tmp, "good")
            res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04")
            self.assertEqual(res.returncode, 0, f"{res.stderr}{log}")
            order = [
                log.index("apt-get install -y --no-install-recommends nvidia-driver-pinning-580"),
                log.index(self.USERSPACE_INSTALL),
                log.index("apt-mark hold firmware-nvidia-gsp libcuda1 nvidia-driver-cuda"),
                log.index("RETURNED"),
            ]
            self.assertEqual(order, sorted(order))
            self.assertFalse([ln for ln in log if ln.startswith(("DIE ", "WARN "))], log)
            self.assertIn("Pin: version 580.178.04*\n", (sandbox / pin_file).read_text(encoding="utf-8"))

            # A userspace somebody else installed (no pin file of this installer), whatever its release and
            # with or without firmware: not touched, not pinned, not held, and no reason to stop.
            for name, release, firmware in (
                ("foreign-newer", "580.196.11", True),
                ("foreign-without-firmware", "580.196.11", False),
                ("foreign-same-release", "580.178.04", True),
            ):
                with self.subTest(machine=name):
                    sandbox, tooldir = self._apt_machine(tmp, name, userspace_of=release)
                    if not firmware:
                        shutil.rmtree(sandbox / "lib/firmware")
                    for _ in range(2):
                        res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04")
                        self.assertEqual(res.returncode, 0, f"{res.stderr}{log}")
                        self.assertEqual(log[-2:], [self.ALREADY, "RETURNED"])
                        self.assertFalse([ln for ln in log if "nvidia" in ln and ln.startswith(("apt-get install", "apt-mark ", "dpkg "))], log)
                        self.assertFalse((sandbox / pin_file).exists())

    SQV_DEFAULT = (
        "[hash_algorithms]\n"
        "sha1.second_preimage_resistance = 2026-02-01    # Extend the expiry for legacy repositories\n"
        "sha224 = 2026-02-01\n"
    )

    SHA1_LINE = "[DRY-RUN] Accept the SHA-1 signature on the key of that repository for this step, and switch the repository off behind it\n"

    def _sqv_fragment(self) -> str:
        """_apt_fragment() where apt refuses a repository whose key signs itself with SHA-1, as NVIDIA's does (Debian 13,
        the release with a default-sequoia.config): `apt-get update` fails while that list is on, but for a policy
        named in APT_SEQUOIA_CRYPTO_POLICY. The model keeps a copy of the policy it was given."""
        more = textwrap.dedent(
            """\
            APT_SEQUOIA_DEFAULT="$SANDBOX/usr/share/apt/default-sequoia.config"
            LIST="$SANDBOX/etc/apt/sources.list.d/cuda-debian12-x86_64.list"
            # The real rm and mv, for paths in the sandbox only; anything else stops the harness.
            inside() { local a; for a in "$@"; do [[ "$a" == -* || "$a" == "$SANDBOX"/* ]] || exit 98; done; }
            rm() { inside "$@"; "$REAL_RM" "$@"; }
            mv() { inside "$@"; "$REAL_MV" "$@"; }
            # The list is a conffile of the keyring package: dpkg writes it once, and not again where it was renamed.
            dpkg() { [ -e "$SANDBOX/keyring" ] || : > "$LIST"; : > "$SANDBOX/keyring"; }
            eval "model_$(declare -f apt-get)"
            apt-get() {
              if [ "$1" = update ]; then
                "$REAL_RM" -f "$SANDBOX/index"
                if [ -e "$LIST" ] && [ -e "$APT_SEQUOIA_DEFAULT" ]; then
                  # The real apt-get is a program of its own: it sees the variable only when that is exported.
                  [[ "$(declare -p APT_SEQUOIA_CRYPTO_POLICY 2>/dev/null)" == "declare -x "* ]] || { printf 'REFUSED\\n' >> "$LOG"; return 100; }
                  "$REAL_CP" "$APT_SEQUOIA_CRYPTO_POLICY" "$SANDBOX/policy-seen"
                fi
                [ ! -e "$LIST" ] || : > "$SANDBOX/index"
              fi
              case "$*" in
                # NVIDIA's repository alone has it, and apt knows it from an update with the list on.
                *" nvidia-driver-pinning-580") [ -e "$LIST" ] && [ -e "$SANDBOX/index" ] || return 100 ;;
                *" nvidia-driver-cuda libcuda1 "*) [ "$USERSPACE_RC" = 0 ] || return "$USERSPACE_RC" ;;
              esac
              model_apt-get "$@"
            }
            """
        )
        body = self._apt_fragment()
        call = "install_os_packages_apt\nprintf 'RETURNED\\n' >> \"$LOG\"\n"
        self.assertTrue(body.endswith(call))
        return body[: -len(call)] + more + call.replace("RETURNED\\n'", "RETURNED policy=[%s]\\n' \"${APT_SEQUOIA_CRYPTO_POLICY:-}\"")

    def test_s1_10_debian_13_accepts_nvidias_sha1_key_for_this_install_only(self) -> None:
        body = self._sqv_fragment()
        # The model names a file of its own. With another name here, all of this is passed over without a word.
        self.assertIn('\nAPT_SEQUOIA_DEFAULT="/usr/share/apt/default-sequoia.config"\n', script_text())
        on, off = ["cuda-debian12-x86_64.list"], ["cuda-debian12-x86_64.list.disabled"]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)

            def run(sandbox: Path, tooldir: Path, **kwargs):
                env = {"REAL_RM": shutil.which("rm") or "/bin/rm", "REAL_MV": shutil.which("mv") or "/bin/mv", "USERSPACE_RC": "0"}
                env.update(kwargs.pop("env", {}))
                res, log = self._apt_run(tmp, sandbox, tooldir, body, delivers="580.178.04", env=env, **kwargs)
                return res, log, sorted(p.name for p in (sandbox / "etc/apt/sources.list.d").iterdir())

            sandbox, tooldir = self._apt_machine(tmp, "trixie")
            default = sandbox / "usr/share/apt/default-sequoia.config"
            default.parent.mkdir(parents=True)
            default.write_text(self.SQV_DEFAULT, encoding="utf-8")
            policy = sandbox / "etc/apt/keystone-sequoia-policy.conf"

            # A run that apt stops half way leaves the list on. The dry run leaves it there; the next run has to get
            # past its first `apt-get update`, which is the one with apt's own policy.
            res, log, lists = run(sandbox, tooldir, env={"USERSPACE_RC": "100"})
            self.assertEqual((res.returncode, lists), (1, on), f"{res.stderr}{log}")
            self.assertTrue(log[-1].startswith("DIE apt could not install the NVIDIA 580 userspace"), log)
            res, log, lists = run(sandbox, tooldir, dry=True)
            self.assertEqual((res.returncode, log, lists), (0, ["RETURNED policy=[]"], on), res.stderr)
            self.assertIn(self.SHA1_LINE, res.stdout)
            for attempt in ("the next run", "a re-run of the finished install"):
                with self.subTest(attempt=attempt):
                    res, log, lists = run(sandbox, tooldir)
                    self.assertEqual((res.returncode, log[-1]), (0, "RETURNED policy=[]"), f"{res.stderr}{log}")
                    self.assertNotIn("REFUSED", log)
                    # Off afterwards: with the list on, every `apt update` of the operator would refuse the signature.
                    self.assertEqual((lists, policy.exists()), (off, False))
                    if attempt == "the next run":  # apt reads the policy as its own user, _apt
                        self.assertIn(f"chmod 0644 {policy}", log)
            # The exception is that one line; the rest of apt's own policy stays.
            self.assertEqual(
                (sandbox / "policy-seen").read_text(encoding="utf-8"),
                self.SQV_DEFAULT.replace("2026-02-01    # Extend the expiry for legacy repositories", "2030-02-01"),
            )
            self.assertEqual(default.read_text(encoding="utf-8"), self.SQV_DEFAULT)

            # Debian 12 has no such policy: the repository stays on, and nothing is written.
            sandbox, tooldir = self._apt_machine(tmp, "bookworm")
            res, log, lists = run(sandbox, tooldir, dry=True)
            self.assertEqual((res.returncode, self.SHA1_LINE in res.stdout, lists), (0, False, []), res.stderr)
            for _ in range(2):
                res, log, lists = run(sandbox, tooldir)
                self.assertEqual((res.returncode, log[-1], lists), (0, "RETURNED policy=[]", on), f"{res.stderr}{log}")
                self.assertFalse((sandbox / "etc/apt/keystone-sequoia-policy.conf").exists())
        self.assertIn("cuda-debian12-*.list.disabled`", (INSTALLER_ROOT / "README.md").read_text(encoding="utf-8"))


class SecureBootTests(unittest.TestCase):
    def _run(self, tmp: Path, enrolled: bool):
        bindir = make_tool_dir(tmp, {"mokutil": MOKUTIL_STUB})
        return run_dry(tmp, "debian", bindir=bindir, env={"MOK_ENROLLED": "1" if enrolled else "0"})

    def test_s1_13_enrollment_is_asked_of_mokutil_not_inferred_from_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, out, err, _ = self._run(Path(td), enrolled=True)
            self.assertEqual(res.returncode, 0, err)
            self.assertIn("Secure Boot MOK signing key ready", out)
            self.assertNotIn("mokutil --import", out)

            res, out, err, _ = self._run(Path(td), enrolled=False)
            self.assertEqual(res.returncode, 0, err)
            self.assertNotIn("Secure Boot MOK signing key ready", out)
            self.assertIn("[DRY-RUN] mokutil --import ", out)

        # Real run: import and stop for the reboot whenever the key is not enrolled, also when the file exists.
        fn = extract_function("check_secure_boot_mok")
        gen_end = fn.index('run_cmd chmod 0644 "$mok_der"\n    fi\n')
        self.assertNotIn("mokutil --import", fn[:gen_end], "the import must not depend on the file being absent")
        self.assertRegex(fn[gen_end:], r"if ! grep -q 'is already enrolled' <<<\"\$mok_state\"; then\n(.*\n)*?\s+mokutil --import \"\$mok_der\"\n\s+die ")

    def _run_mok_function(self, tmp: Path, *, cert_exists: bool, enrolled: bool, shim: bool = False):
        """check_secure_boot_mok() in its real-run mode, with every command it calls replaced by a recorder."""
        sandbox = Path(tempfile.mkdtemp(prefix="mok-", dir=tmp))
        fn = extract_function("check_secure_boot_mok")
        for host_path in ("/root/mok", "/etc/nvdriver", "/var/lib/shim-signed/mok", "/etc/dkms"):
            self.assertIn(host_path, fn)
            fn = fn.replace(host_path, f"{sandbox}{host_path}")
        # Fail closed: the function may name no other path of the machine the test runs on.
        self.assertEqual(re.findall(r"(?<![\w$/.-])/(?:etc|usr|var|lib|boot|root)/\S*", fn.replace(str(sandbox), "$SANDBOX")), [])
        der = sandbox / "etc/nvdriver/MOK.der"
        if cert_exists:
            der.parent.mkdir(parents=True)
            der.write_bytes(b"cert")
        if shim:  # the pair that Ubuntu's shim-signed keeps
            (sandbox / "var/lib/shim-signed/mok").mkdir(parents=True)
            for name in ("MOK.priv", "MOK.der"):
                (sandbox / "var/lib/shim-signed/mok" / name).write_bytes(b"shim")
        stubs = textwrap.dedent(
            """\
            DRY_RUN=0
            say() { :; }
            warn() { :; }
            ok() { printf 'OK %s\\n' "$*" >> "$LOG"; }
            die() { printf 'DIE %s\\n' "$*" >> "$LOG"; exit 1; }
            run_cmd() { "$@"; }
            install() { printf 'install %s\\n' "$*" >> "$LOG"; [ "$1" != "-d" ] || command mkdir -p "${@: -1}"; }
            chmod() { printf 'chmod %s\\n' "$*" >> "$LOG"; }
            openssl() { printf 'openssl %s\\n' "$1" >> "$LOG"; }
            mokutil() {
              case "$1" in
                --sb-state) echo "SecureBoot enabled" ;;
                --test-key)
                  if [ "$ENROLLED" = "1" ]; then echo "$2 is already enrolled"; return 1; fi
                  echo "$2 is not enrolled" ;;
                *) printf 'mokutil %s\\n' "$*" >> "$LOG" ;;
              esac
            }
            """
        )
        body = stubs + fn + "check_secure_boot_mok\nprintf 'READY %s\\n' \"$MOK_DER\" >> \"$LOG\"\n"
        res, log = run_fragment(tmp, body, env={"ENROLLED": "1" if enrolled else "0"}, tools=("grep", "mkdir"))
        return res, log, der

    def test_s1_13_real_run_queues_the_import_whenever_the_key_is_not_enrolled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # The case the file check got wrong: certificate on disk, enrollment missed or failed.
            res, log, der = self._run_mok_function(tmp, cert_exists=True, enrolled=False)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertEqual(log[0], f"mokutil --import {der}")
            self.assertTrue(log[1].startswith("DIE MOK certificate imported into MokManager. Reboot now"), log)
            self.assertEqual(len(log), 2, "an existing key must not be generated again")

            res, log, der = self._run_mok_function(tmp, cert_exists=True, enrolled=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            dkms_dir = der.parents[2] / "etc/dkms/framework.conf.d"
            self.assertEqual(log, [f"install -d -m 0755 {dkms_dir}", f"OK Secure Boot MOK signing key ready ({der})", f"READY {der}"])

            res, log, der = self._run_mok_function(tmp, cert_exists=False, enrolled=False)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn("openssl req", log)
            self.assertLess(log.index("openssl req"), log.index(f"mokutil --import {der}"))
            self.assertTrue(log[-1].startswith("DIE MOK certificate imported"), log)

    def test_m1_dkms_is_told_to_sign_its_rebuilds_with_the_enrolled_pair(self) -> None:
        # DKMS rebuilds nvidia_rs at every kernel update. Left alone it signs with /var/lib/dkms/mok.key, which nobody
        # enrolled, and the new kernel refuses the module. Both dkms 3.0 and 3.2 read these two names from this folder.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, _log, der = self._run_mok_function(tmp, cert_exists=True, enrolled=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            sandbox = der.parents[2]
            conf = sandbox / "etc/dkms/framework.conf.d/keystone-nvdriver.conf"
            self.assertEqual(
                conf.read_text(encoding="utf-8"),
                f'mok_signing_key="{sandbox}/root/mok/MOK.priv"\nmok_certificate="{der}"\n',
            )
            # The pair shim-signed keeps is the one the vendor script gets, so it is the one DKMS gets.
            res, log, der = self._run_mok_function(tmp, cert_exists=False, enrolled=True, shim=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            shim = der.parents[2] / "var/lib/shim-signed/mok"
            self.assertEqual(log[-1], f"READY {shim}/MOK.der")
            self.assertNotIn("openssl req", log)
            conf = der.parents[2] / "etc/dkms/framework.conf.d/keystone-nvdriver.conf"
            self.assertEqual(conf.read_text(encoding="utf-8"), f'mok_signing_key="{shim}/MOK.priv"\nmok_certificate="{shim}/MOK.der"\n')
            # A key that is not enrolled yet is no key to sign with: nothing is written before the reboot.
            for cert_exists in (True, False):
                res, _log, der = self._run_mok_function(tmp, cert_exists=cert_exists, enrolled=False)
                self.assertEqual(res.returncode, 1)
                self.assertFalse((der.parents[2] / "etc/dkms").exists())
            # A dry run names the file and writes nothing.
            line = "[DRY-RUN] Write /etc/dkms/framework.conf.d/keystone-nvdriver.conf: DKMS signs its rebuilds with /root/mok/MOK.priv"
            res, out, err, calls = self._run(tmp, enrolled=True)
            self.assertEqual((res.returncode, calls), (0, ""), err)
            self.assertIn(line, out)
            res, out, err, calls = self._run(tmp, enrolled=False)
            self.assertEqual((res.returncode, calls), (0, ""), err)
            self.assertNotIn("framework.conf.d", out)
        fn = extract_function("check_secure_boot_mok")
        exports = '    export MOK_PRIV="$mok_priv"\n    export MOK_DER="$mok_der"\n'
        written = """      printf 'mok_signing_key="%s"\\nmok_certificate="%s"\\n' "$mok_priv" "$mok_der" \\\n"""
        self.assertLess(fn.index(exports), fn.index(written))
        self.assertLess(fn.index("die \"MOK certificate imported"), fn.index(written), "only a key that is enrolled")

    def test_s1_14_dry_run_does_not_stop_for_mok_enrollment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, out, err, calls = self._run(Path(td), enrolled=False)
            self.assertEqual(res.returncode, 0, err)
            self.assertNotIn("MOK certificate imported", out + err)
            self.assertEqual(calls, "", "the dry run called mokutil --import")
            for phase in range(2, 7):
                self.assertIn(f"Phase {phase}/6", out)


class DriverPhaseTests(unittest.TestCase):
    def test_s1_07_loaded_driver_is_kept_unless_reinstall_is_requested(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            loaded, fresh = driver_state_args(tmp)

            # Driver loaded (a re-run on a working appliance): it is kept, whatever this host runs.
            res, out, err, _ = run_dry(tmp, "debian", *loaded)
            self.assertEqual(res.returncode, 0, err)
            self.assertIn("nvidia_rs is already loaded; keeping the running driver", out)
            self.assertNotIn("run ./install.sh", out)
            self.assertNotIn("stop keystone", out)
            # The helper units are still (re)installed.
            self.assertIn("nvdriver-devnodes.service", out)

            # Driver not loaded (a new machine): it is built, and nothing has to be stopped for it.
            res, out, err, _ = run_dry(tmp, "debian", *fresh)
            self.assertEqual(res.returncode, 0, err)
            self.assertNotIn("keeping the running driver", out)
            self.assertIn("run ./install.sh", out)
            self.assertNotIn("stop keystone", out)

            for state in (loaded, fresh):
                with self.subTest(state=state[1]):
                    res, out, err, _ = run_dry(tmp, "debian", *state, "--reinstall-nvdriver")
                    self.assertEqual(res.returncode, 0, err)
                    self.assertNotIn("keeping the running driver", out)
                    plan = next(ln for ln in out.splitlines() if "Before ./install.sh:" in ln)
                    self.assertGreater(out.index(plan), out.index("run ./install.sh"))
                    # Built first, and only then is anything stopped.
                    self.assertLess(plan.index("make modules"), plan.index("stop keystone-tty1.service, keystone.service"))
                    self.assertIn("every running container on the nvidia runtime", plan)

                    res, out, err, _ = run_dry(tmp, "debian", *state, "--skip-nvdriver")
                    self.assertEqual(res.returncode, 0, err)
                    self.assertNotIn("run ./install.sh", out)
                    self.assertNotIn("keeping the running driver", out)

        # The default is the real module directory.
        self.assertIn('NVIDIA_RS_SYSFS="/sys/module/nvidia_rs"\n', script_text())

    def test_driver_options_that_a_kept_driver_ignores_are_reported(self) -> None:
        ignored = "--nvdriver-src and --gsp-profile are ignored while nvidia_rs is loaded; add --reinstall-nvdriver to apply them"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            loaded, fresh = driver_state_args(tmp)
            for extra in (("--gsp-profile", "580.178.04"), ("--nvdriver-src", "/nonexistent/nvdriver")):
                with self.subTest(extra=extra):
                    res, out, err, _ = run_dry(tmp, "debian", *loaded, *extra)
                    self.assertEqual(res.returncode, 0, err)
                    self.assertIn(ignored, err)
                    # Applied, so nothing to report: with the reinstall option, and on a machine without the driver.
                    for applied in ((*loaded, "--reinstall-nvdriver"), fresh):
                        res, out, err, _ = run_dry(tmp, "debian", *applied, *extra)
                        self.assertEqual(res.returncode, 0, err)
                        self.assertNotIn("are ignored", err)
                        self.assertIn(extra[1], next(ln for ln in out.splitlines() if "run ./install.sh" in ln))
            res, out, err, _ = run_dry(tmp, "debian", *loaded)
            self.assertNotIn("are ignored", err)

    # The docker of the driver-swap tests. Running containers are the lines of $SANDBOX/running; the ones
    # named in RUNC and CRUN are on those runtimes and not on the nvidia runtime, the ones in GONE went away
    # between the listing and the query. `docker stop` returns DOCKER_STOP_RC and leaves the containers named
    # in STUCK running. Only the two queries the installer is known to get the right answer from are understood.
    DOCKER_MODEL = textwrap.dedent(
        """\
        docker() {
          local c keep=()
          case "$*" in
            "ps --format {{.Names}}")
              [ "${DOCKER_DOWN:-0}" = "0" ] || return 1
              while read -r c; do [ -z "$c" ] || printf '%s\\n' "$c"; done < "$SANDBOX/running" ;;
            "inspect -f {{.HostConfig.Runtime}} "*)
              if [[ " ${GONE:-} " == *" $4 "* ]]; then echo "Error: No such object: $4" >&2; return 1; fi
              if [[ " ${RUNC:-} " == *" $4 "* ]]; then echo runc
              elif [[ " ${CRUN:-} " == *" $4 "* ]]; then echo crun
              else echo nvidia; fi ;;
            "stop "*)
              printf 'docker %s\\n' "$*" >> "$LOG"
              shift
              while read -r c; do
                if [[ " $* " != *" $c "* ]] || [[ " ${STUCK:-} " == *" $c "* ]]; then keep+=("$c"); fi
              done < "$SANDBOX/running"
              printf '%s\\n' "${keep[@]}" > "$SANDBOX/running"
              return "${DOCKER_STOP_RC:-0}" ;;
            *) printf 'docker UNEXPECTED %s\\n' "$*" >> "$LOG"; return 1 ;;
          esac
        }
        """
    )

    def test_s1_07_gpu_containers_are_found_by_runtime_not_by_name(self) -> None:
        body = self.DOCKER_MODEL + extract_function("running_gpu_containers") + "running_gpu_containers\n"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "running").write_text("keystone-postgres\nkeystone\nmy-third-aiport\nwatchtower\nkeystone-whisper\n", encoding="utf-8")
            res, log = run_fragment(tmp, body, env={"SANDBOX": str(tmp), "RUNC": "keystone-postgres watchtower"})
            self.assertEqual(res.stdout.split(), ["keystone", "my-third-aiport", "keystone-whisper"], res.stderr)
            self.assertEqual(log, [])
            # No daemon, no containers: an empty answer, not an error message.
            res, log = run_fragment(tmp, body, env={"SANDBOX": str(tmp), "DOCKER_DOWN": "1"})
            self.assertEqual((res.stdout, res.stderr, log), ("", "", []))

    def test_s1_07_only_the_nvidia_runtime_counts_as_a_gpu_container(self) -> None:
        # "Not runc" is not the same: Docker runs containers on other runtimes too, and a container that is
        # gone by the time it is asked about has no runtime at all. Neither holds /dev/nvidia*.
        body = self.DOCKER_MODEL + extract_function("running_gpu_containers") + "running_gpu_containers\n"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "running").write_text("keystone-postgres\nrootless-job\nkeystone\none-shot\nkeystone-aiport-2\n", encoding="utf-8")
            run_env = {"SANDBOX": str(tmp), "RUNC": "keystone-postgres", "CRUN": "rootless-job", "GONE": "one-shot"}
            res, log = run_fragment(tmp, body, env=run_env)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.split(), ["keystone", "keystone-aiport-2"])
            self.assertEqual((res.stderr, log), ("", []), "the failed query of a vanished container must stay quiet")

    ALL_RUNNING = "keystone-postgres\nkeystone\nkeystone-whisper\nkeystone-ollama\nkeystone-aiport-2\nmy-third-aiport\nwatchtower\n"

    def _run_driver_swap(self, tmp: Path, *, active: str = "", after: str = "", running: str = ALL_RUNNING, **env: str):
        """The staging-and-install block of Phase 3 in its real-run mode, with --reinstall-nvdriver.

        Every command is a recorder; install.sh is a stub in the sandbox that records what was still running
        when it was called. `after` is appended, to stand for the rest of the installer. `running` are the
        containers at the start; with STOP_RC set, `systemctl stop` fails with that status and stops nothing
        (5 is what systemctl answers for a unit that is not loaded).
        """
        sandbox = Path(tempfile.mkdtemp(prefix="swap-", dir=tmp))
        stage = sandbox / "usr/src/nvdriver-0.4.0"
        stage.mkdir(parents=True)
        (stage / "install.sh").write_text(
            f'#!{BASH}\nprintf \'install.sh running=[%s] BUILD_BRIDGES=[%s] MODPROBE_ARGS=[%s]\\n\' "$(echo $(<"$SANDBOX/running"))" "$BUILD_BRIDGES" "$MODPROBE_ARGS" >> "$LOG"\n'
            'exit "${INSTALL_SH_RC:-0}"\n',
            encoding="utf-8",
        )
        (stage / "install.sh").chmod(0o755)
        (sandbox / "running").write_text(running, encoding="utf-8")
        text = script_text()
        begin = text.index('  NV_STAGE_DIR="/usr/src/nvdriver-0.4.0"\n')
        block = textwrap.dedent(text[begin : text.index("\n  install_nvdriver_helpers\nfi\n", begin)])
        block = block.replace("/usr/src/nvdriver-0.4.0", "$SANDBOX/usr/src/nvdriver-0.4.0")
        # Fail closed: the block may name no path of the machine the test runs on.
        self.assertEqual(re.findall(r"(?<!\$SANDBOX)/(?:etc|usr|var|lib|boot|root)/\S*", block), [])
        self.assertIn("trap restart_tty1_console_on_exit EXIT\n", text[:begin])
        preamble = textwrap.dedent(
            """\
            DRY_RUN=0
            REINSTALL_NVDRIVER="${REINSTALL:-1}"
            NVDRIVER_SRC="$SANDBOX/bundle/nvdriver.tar.zst"
            RUST_BARE_TARGET=x86_64-unknown-none
            GSP_PROFILE=auto
            GPU_CONTAINERS=()
            TTY1_STOPPED=0
            STACK_STOPPED=0
            WAS_RUNNING=0
            say() { :; }
            ok() { :; }
            warn() { printf 'WARN %s\\n' "$*" >> "$LOG"; }
            die() { printf 'DIE %s\\n' "$*" >> "$LOG"; exit 1; }
            for cmd in rm mkdir cp tar git chown chmod rustup; do
              eval "$cmd() { printf '$cmd %s\\\\n' \\"\\$*\\" >> \\"\\$LOG\\"; }"
            done
            make() { printf 'make %s\\n' "$*" >> "$LOG"; return "${MAKE_RC:-0}"; }
            systemctl() {
              printf 'systemctl %s\\n' "$*" >> "$LOG"
              local c keep=()
              case "$*" in
                "is-active --quiet "*) [[ " $ACTIVE_UNITS " == *" $3 "* ]]; return ;;
                "stop "*)
                  [ "${STOP_RC:-0}" = "0" ] || return "$STOP_RC"
                  [ "$2" = "keystone.service" ] || return 0
                  # ExecStop of the unit: `docker compose stop` of its own four containers
                  while read -r c; do
                    case "$c" in keystone|keystone-whisper|keystone-ollama|keystone-postgres) ;; *) keep+=("$c") ;; esac
                  done < "$SANDBOX/running"
                  printf '%s\\n' "${keep[@]}" > "$SANDBOX/running" ;;
              esac
              return 0
            }
            """
        )
        body = (
            preamble
            + self.DOCKER_MODEL
            + "".join(extract_function(fn) for fn in ("running_gpu_containers", "stop_gpu_users_for_driver_swap", "restart_tty1_console_on_exit"))
            + "trap restart_tty1_console_on_exit EXIT\n"
            + block
            + "\nprintf 'STOPPED %s|tty1=%s|stack=%s|was_running=%s\\n' \"${GPU_CONTAINERS[*]}\" \"$TTY1_STOPPED\" \"$STACK_STOPPED\" \"$WAS_RUNNING\" >> \"$LOG\"\n"
            + after
        )
        run_env = {"SANDBOX": str(sandbox), "ACTIVE_UNITS": active, "RUNC": "keystone-postgres watchtower", **env}
        return run_fragment(tmp, body, env=run_env)

    APPLIANCE_UP = "keystone.service keystone-tty1.service keystone-powerbtn.service"
    STOPS = [
        "systemctl stop keystone-tty1.service",
        "systemctl stop keystone.service",
        "docker stop keystone-aiport-2 my-third-aiport",
    ]
    # What Phase 6 does with the three variables once it has started everything again
    PHASE_6_DONE = "STACK_STOPPED=0\nGPU_CONTAINERS=()\nTTY1_STOPPED=0\n"
    CONSOLE_BACK = [
        "WARN The installer ended early: starting the tty1 console again, and with it keystone.service",
        "systemctl --no-block start keystone-tty1.service",
    ]
    STACK_BACK = [
        "WARN The installer ended early: starting keystone.service again",
        "systemctl --no-block start keystone.service",
    ]
    NOT_STARTED = (
        "WARN Not started again by the installer: keystone-aiport-2 my-third-aiport."
        " Once keystone.service is up, run: docker start keystone-aiport-2 my-third-aiport"
    )

    @staticmethod
    def _started(log: list[str]) -> list[str]:
        """Everything that starts something, whoever issued it."""
        return [ln for ln in log if re.match(r"(systemctl (--no-block )?(start|restart)|docker (UNEXPECTED )?start) ", ln)]

    def test_s1_07_reinstall_builds_first_and_stops_every_gpu_user_before_the_vendor_script(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, log = self._run_driver_swap(Path(td), active=self.APPLIANCE_UP, after=self.PHASE_6_DONE)
            self.assertEqual(res.returncode, 0, res.stderr + "\n".join(log))
            self.assertFalse([ln for ln in log if "UNEXPECTED" in ln], log)
            build = log.index("make modules")
            stops = [log.index(ln) for ln in self.STOPS]
            vendor = next(i for i, ln in enumerate(log) if ln.startswith("install.sh "))
            # The long build runs with the stack still up; the console, the stack and the containers the
            # stack does not manage are down before install.sh unloads the module.
            self.assertLess(log.index("rustup target add x86_64-unknown-none"), build)
            self.assertLess(build, stops[0])
            self.assertEqual(stops, sorted(stops))
            self.assertLess(stops[-1], vendor)
            # Nothing on the nvidia runtime is left when the vendor script starts, whatever it was called.
            self.assertEqual(log[vendor], "install.sh running=[watchtower] BUILD_BRIDGES=[0] MODPROBE_ARGS=[uvm_sysfs_compat=1 runtime_engines=1 pci_target=* ga10x_gsp_rm=auto]")
            # What Phase 6 has to start again besides keystone.service, and that this was a running appliance.
            self.assertIn("STOPPED keystone-aiport-2 my-third-aiport|tty1=1|stack=1|was_running=1", log)
            self.assertTrue([ln for ln in log if ln.startswith("WARN Stopped to replace nvidia_rs:") and "docker start keystone-aiport-2 my-third-aiport" in ln], log)
            # Phase 6 and the hand-over bring everything back; the exit handler finds nothing left to do.
            self.assertEqual(self._started(log), [])
            self.assertFalse([ln for ln in log if ln.startswith(("WARN The installer ended early", "WARN Not started again", "DIE "))], log)

    def test_s1_07_failed_build_stops_the_installer_before_anything_is_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, log = self._run_driver_swap(Path(td), active=self.APPLIANCE_UP, MAKE_RC="2")
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(log[-1], "DIE nvdriver did not build; nothing was stopped and the running driver is untouched")
            self.assertFalse([ln for ln in log if ln.startswith(("systemctl stop", "docker stop", "install.sh "))], log)
            self.assertEqual(self._started(log), [])

    def test_s1_07_console_comes_back_on_every_way_out_after_it_was_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # The vendor script fails: the installer ends there. The console is started again and pulls the
            # stack in; the containers the stack does not manage are named, with the command.
            res, log = self._run_driver_swap(tmp, active=self.APPLIANCE_UP, INSTALL_SH_RC="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertFalse([ln for ln in log if ln.startswith("STOPPED ")], "the installer went on after a failed driver install")
            self.assertEqual(log[-3:], [*self.CONSOLE_BACK, self.NOT_STARTED])
            self.assertLess(log.index("systemctl stop keystone-tty1.service"), len(log) - 3)
            self.assertEqual(self._started(log), [self.CONSOLE_BACK[1]])

            # The driver is in, a later phase fails (no network for the image pull, say).
            res, log = self._run_driver_swap(tmp, active=self.APPLIANCE_UP, after='die "Phase 5 failed"\n')
            self.assertEqual(res.returncode, 1)
            self.assertEqual(log[-4:], ["DIE Phase 5 failed", *self.CONSOLE_BACK, self.NOT_STARTED])

            # Interrupted from the keyboard.
            res, log = self._run_driver_swap(tmp, active=self.APPLIANCE_UP, after='kill -INT "$$"\nprintf \'NOT REACHED\\n\' >> "$LOG"\n')
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("NOT REACHED", log)
            self.assertEqual(log[-3:], [*self.CONSOLE_BACK, self.NOT_STARTED])

            # Nothing of the appliance was running (first install, login prompt on tty1): nothing is started
            # behind the operator's back. The containers that did run on the GPUs are still named.
            res, log = self._run_driver_swap(tmp, active="", INSTALL_SH_RC="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("systemctl stop keystone.service", log)
            self.assertEqual(self._started(log), [])
            self.assertFalse([ln for ln in log if ln.startswith("WARN The installer ended early")], log)
            self.assertEqual(log[-1], self.NOT_STARTED)

            # Without --reinstall-nvdriver nothing is built ahead and nothing is stopped.
            res, log = self._run_driver_swap(tmp, active="", REINSTALL="0")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse([ln for ln in log if ln.startswith(("make ", "systemctl ", "docker ", "WARN "))], log)
            self.assertTrue([ln for ln in log if ln.startswith("install.sh ")], log)

        # The last line of the installer restarts the console itself; the exit handler must not do it a second time.
        tail = [ln for ln in script_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")][-2:]
        self.assertEqual(tail, ["TTY1_STOPPED=0", "run_cmd systemctl --no-block restart keystone-tty1.service"])

    def test_s1_07_stack_comes_back_when_no_console_was_running(self) -> None:
        # keystone.service up, the tty1 console not (a login prompt on tty1, or the console unit stopped by hand):
        # nothing would pull the stack in again, so the exit handler starts it itself.
        stack_only = "keystone.service keystone-powerbtn.service"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, log = self._run_driver_swap(tmp, active=stack_only, INSTALL_SH_RC="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertTrue([ln for ln in log if ln.startswith("install.sh ")], log)
            self.assertEqual(log[-3:], [*self.STACK_BACK, self.NOT_STARTED])
            self.assertEqual(self._started(log), [self.STACK_BACK[1]], "no console is started where none was running")

            res, log = self._run_driver_swap(tmp, active=stack_only, after='die "Phase 5 failed"\n')
            self.assertEqual(log[-4:], ["DIE Phase 5 failed", *self.STACK_BACK, self.NOT_STARTED])

            # The installer got through: Phase 6 has started the stack and the containers, nothing is left.
            res, log = self._run_driver_swap(tmp, active=stack_only, after=self.PHASE_6_DONE)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("STOPPED keystone-aiport-2 my-third-aiport|tty1=0|stack=1|was_running=1", log)
            self.assertEqual(self._started(log), [])
            self.assertTrue(log[-1].startswith("STOPPED "), log)

    def test_s1_07_gpu_container_that_does_not_stop_ends_the_installer_before_the_vendor_script(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # `docker stop` fails and one of the two further AI Ports keeps running.
            res, log = self._run_driver_swap(tmp, active=self.APPLIANCE_UP, DOCKER_STOP_RC="1", STUCK="keystone-aiport-2")
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertFalse([ln for ln in log if ln.startswith("install.sh ")], "install.sh ran under a running GPU container")
            self.assertFalse([ln for ln in log if ln.startswith("WARN Stopped to replace nvidia_rs")], log)
            died = log.index(
                "DIE Still running on the nvidia runtime: keystone-aiport-2."
                " nvidia_rs was not touched; stop them and run the installer again."
            )
            self.assertLess(log.index(self.STOPS[2]), died)
            # What was stopped until then comes back, as on every other early end.
            self.assertEqual(log[died + 1 :], [*self.CONSOLE_BACK, self.NOT_STARTED])

            # Every stop fails and nothing goes down: all five are named, the stack's own containers included.
            res, log = self._run_driver_swap(
                tmp, active=self.APPLIANCE_UP, STOP_RC="1", DOCKER_STOP_RC="1",
                STUCK="keystone keystone-whisper keystone-ollama keystone-aiport-2 my-third-aiport",
            )
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertFalse([ln for ln in log if ln.startswith("install.sh ")], log)
            self.assertIn(
                "DIE Still running on the nvidia runtime: keystone keystone-whisper keystone-ollama keystone-aiport-2 my-third-aiport."
                " nvidia_rs was not touched; stop them and run the installer again.",
                log,
            )

            # A container that reports success and runs on all the same: the exit status is not what decides.
            res, log = self._run_driver_swap(tmp, active=self.APPLIANCE_UP, STUCK="my-third-aiport")
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertFalse([ln for ln in log if ln.startswith("install.sh ")], log)
            self.assertTrue([ln for ln in log if ln.startswith("DIE Still running on the nvidia runtime: my-third-aiport.")], log)

    def test_s1_07_failed_stop_commands_do_not_end_the_installer_when_nothing_is_left_on_the_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # A machine without the appliance units (`systemctl stop` of a unit that is not loaded exits 5) and
            # without containers: both stops fail, there is nothing to stop, the driver is installed.
            res, log = self._run_driver_swap(tmp, active="", running="", STOP_RC="5", after=self.PHASE_6_DONE)
            self.assertEqual(res.returncode, 0, f"a failed stop of a unit that does not exist ended the installer: {log}")
            self.assertEqual([ln for ln in log if ln.startswith("systemctl stop ")], self.STOPS[:2])
            self.assertFalse([ln for ln in log if ln.startswith("docker ")], log)
            self.assertIn("install.sh running=[] BUILD_BRIDGES=[0] MODPROBE_ARGS=[uvm_sysfs_compat=1 runtime_engines=1 pci_target=* ga10x_gsp_rm=auto]", log)
            self.assertIn("STOPPED |tty1=0|stack=0|was_running=0", log)
            self.assertEqual(self._started(log), [])

            # The same without a Docker daemon to ask.
            res, log = self._run_driver_swap(tmp, active="", STOP_RC="5", DOCKER_DOWN="1", after=self.PHASE_6_DONE)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue([ln for ln in log if ln.startswith("install.sh ")], log)

            # keystone.service does not stop its containers (its stop job failed): they are on the nvidia
            # runtime, so the container stop takes them down with the others.
            res, log = self._run_driver_swap(tmp, active=self.APPLIANCE_UP, STOP_RC="1", after=self.PHASE_6_DONE)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("docker stop keystone keystone-whisper keystone-ollama keystone-aiport-2 my-third-aiport", log)
            self.assertTrue([ln for ln in log if ln.startswith("install.sh running=[keystone-postgres watchtower] ")], log)

            # `docker stop` reports a failure (one container was already gone) and all of them are down.
            res, log = self._run_driver_swap(tmp, active=self.APPLIANCE_UP, DOCKER_STOP_RC="1", after=self.PHASE_6_DONE)
            self.assertEqual(res.returncode, 0, f"the exit status of docker stop ended the installer: {log}")
            self.assertTrue([ln for ln in log if ln.startswith("install.sh running=[watchtower] ")], log)
            self.assertFalse([ln for ln in log if ln.startswith("DIE ")], log)

    def test_s1_16_staged_driver_source_belongs_to_root(self) -> None:
        text = script_text()
        self.assertIn('tar -I zstd -xf "$NVDRIVER_SRC" -C "$NV_STAGE_DIR" --no-same-owner\n', text)
        chown = text.index('chown -hR root:root "$NV_STAGE_DIR"\n')
        # After all three ways of staging (cp -a, tar, git clone) and before root builds from the tree.
        self.assertLess(text.index('git clone --depth 1 "$NVDRIVER_SRC" "$NV_STAGE_DIR"'), chown)
        self.assertLess(chown, text.index('rustup target add "$RUST_BARE_TARGET"'))

    def test_s1_16_staged_driver_source_is_writable_by_root_only(self) -> None:
        text = script_text()
        line = '    chmod -R go-w "$NV_STAGE_DIR"\n'
        chmod = text.index(line)
        self.assertLess(text.index('chown -hR root:root "$NV_STAGE_DIR"\n'), chmod)
        self.assertLess(chmod, text.index('rustup target add "$RUST_BARE_TARGET"'))

        # The line itself, on a tree like the one a bundle of a developer's checkout unpacks to.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            stage = tmp / "stage"
            (stage / "kernel-open/nvidia").mkdir(parents=True)
            obj = stage / "kernel-open/nvidia/nv-rust.o_binary"
            obj.write_bytes(b"\0")
            script = stage / "install.sh"
            script.write_text("#!/bin/sh\n", encoding="utf-8")
            outside = tmp / "outside"
            outside.write_bytes(b"\0")
            (stage / "link-out").symlink_to(outside)
            (stage / "dangling").symlink_to("nowhere")
            obj.chmod(0o666)
            script.chmod(0o777)
            outside.chmod(0o666)
            (stage / "kernel-open/nvidia").chmod(0o777)
            (stage / "kernel-open").chmod(0o777)
            res, _ = run_fragment(tmp, f'NV_STAGE_DIR="{stage}"\n{line}', tools=("chmod",))
            self.assertEqual(res.returncode, 0, res.stderr)
            modes = {p.name: oct(p.stat().st_mode & 0o777) for p in (obj, script, stage / "kernel-open", stage / "kernel-open/nvidia")}
            self.assertEqual(modes, {"nv-rust.o_binary": "0o644", "install.sh": "0o755", "kernel-open": "0o755", "nvidia": "0o755"})
            # A link in the tree does not carry the change to a file outside it.
            self.assertEqual(oct(outside.stat().st_mode & 0o777), "0o666")

    def test_s1_19_free_space_is_measured_where_the_data_lands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            (tmp / "roomy").mkdir()
            (tmp / "tight").mkdir()
            stub = textwrap.dedent(
                """\
                df() {
                  local target="${!#}"
                  printf '%s\\n' "$target" >> "$LOG"
                  case "$target" in
                    "$SANDBOX/roomy") printf 'Avail\\n 500G\\n' ;;
                    "$SANDBOX/tight") printf 'Avail\\n  12G\\n' ;;
                    *) return 1 ;;
                  esac
                }
                """
            )
            call = 'min_free_gb "$SANDBOX/roomy/opt/keystone" "$SANDBOX/tight/lib/docker"\n'
            res, log = run_fragment(
                tmp, stub + extract_function("min_free_gb") + call, env={"SANDBOX": str(tmp)}, tools=("dirname", "tail", "tr")
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout, "12")
            # Neither path exists yet: each is measured at its nearest existing ancestor.
            self.assertEqual(log, [f"{tmp}/roomy", f"{tmp}/tight"])

        text = script_text()
        self.assertIn('FREE_GB="$(min_free_gb "$INSTALL_DIR" /var/lib/docker)"\n', text)
        self.assertNotIn('df -BG "${SCRIPT_DIR}"', text)


class DeployPhaseTests(unittest.TestCase):
    def test_s1_02_whisper_cache_belongs_to_the_container_user(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, out, err, _ = run_dry(Path(td), "debian", "--install-dir", "/srv/ks")
            self.assertEqual(res.returncode, 0, err)
            lines = out.splitlines()
            self.assertIn("  [DRY-RUN] install -d -m 0755 -o 1000 -g 1000 /srv/ks/whisper-cache", lines)
            mkdirs = [ln for ln in lines if ln.startswith("  [DRY-RUN] install -d ") and "/srv/ks/whisper-cache" in ln]
            self.assertEqual(len(mkdirs), 1, "whisper-cache must not also be created root-owned")

        # The directory name is the bind mount of the Whisper compose file.
        self.assertIn("- ./whisper-cache:", (FILES_ROOT / "compose/docker-compose.whisper.yml").read_text(encoding="utf-8"))
        # A restored bundle carries the owner it was extracted with.
        text = script_text()
        copy = text.index('"${SCRIPT_DIR}/vendor/models-cache/whisper-cache/." "${INSTALL_DIR}/whisper-cache/"')
        chown = text.index('chown -hR 1000:1000 "${INSTALL_DIR}/whisper-cache"\n')
        self.assertLess(copy, chown)
        self.assertLess(chown, text.index("Copy offline bundled model caches"))

    def test_s5_05_second_aiport_state_directory_is_created_for_uid_10001(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, out, err, _ = run_dry(Path(td), "debian", "--install-dir", "/srv/ks")
            self.assertEqual(res.returncode, 0, err)
            line = next(ln for ln in out.splitlines() if ln.endswith(" /srv/ks/state-aiport-2"))
            self.assertTrue(line.startswith("  [DRY-RUN] install -d -m 0700 -o 10001 -g 10001 "), line)
        self.assertIn("- ./state-aiport-2:/state", (FILES_ROOT / "compose/docker-compose.aiport.yml").read_text(encoding="utf-8"))

    def test_database_directory_keeps_its_mode_on_a_rerun(self) -> None:
        # PostgreSQL sets its data directory to 0700 and does not start on one that is neither 0700 nor 0750.
        phase4 = script_text().split('say "Phase 4/6', 1)[1].split("# Phase 5:", 1)[0]
        # The lines that create directories below the install directory for root (no owner is changed), and
        # whatever else Phase 4 does to the data directory.
        mkdirs = [
            ln
            for ln in phase4.splitlines()
            if not ln.lstrip().startswith("#")
            and (("install -d " in ln and "${INSTALL_DIR}" in ln and " -o " not in ln) or "pgdata" in ln)
        ]
        self.assertIn("pgdata", "\n".join(mkdirs))
        self.assertIn("- ./pgdata:/var/lib/postgresql/data", (FILES_ROOT / "compose/docker-compose.yml").read_text(encoding="utf-8"))
        body = (
            'DRY_RUN="${DRY:-0}"\nINSTALL_DIR="$SANDBOX/opt/keystone"\n'
            + extract_function("run_cmd")
            + "\n".join(mkdirs)
            + "\n"
        )
        # Fail closed: only sandbox paths, since the real `install` runs here.
        self.assertEqual(re.findall(r"(?<!\$SANDBOX)/(?:etc|usr|var|lib|boot|root|opt)/\S*", body), [])

        def mode(path: Path) -> str:
            return oct(path.stat().st_mode & 0o7777)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pgdata = tmp / "opt/keystone/pgdata"
            # A dry run before the first install plans the directory and creates nothing.
            res, _ = run_fragment(tmp, body, env={"SANDBOX": str(tmp), "DRY": "1"}, tools=("install",))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(f"  [DRY-RUN] install -d -m 0755 {pgdata}\n", res.stdout)
            self.assertFalse((tmp / "opt").exists())

            # First install: created, for the database container to take over.
            res, _ = run_fragment(tmp, body, env={"SANDBOX": str(tmp)}, tools=("install",))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(mode(pgdata), "0o755")
            self.assertEqual(mode(tmp / "opt/keystone/ollama"), "0o755")

            # Re-run on an appliance whose database has run: the mode PostgreSQL gave the directory stays.
            for kept in (0o700, 0o750):
                with self.subTest(mode=oct(kept)):
                    pgdata.chmod(kept)
                    (pgdata / "PG_VERSION").write_text("18\n", encoding="utf-8")
                    res, _ = run_fragment(tmp, body, env={"SANDBOX": str(tmp)}, tools=("install",))
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(mode(pgdata), oct(kept), "the installer changed the mode of an existing data directory")
                    self.assertEqual((pgdata / "PG_VERSION").read_text(encoding="utf-8"), "18\n")
                    # And the dry run of such a re-run plans nothing for it.
                    res, _ = run_fragment(tmp, body, env={"SANDBOX": str(tmp), "DRY": "1"}, tools=("install",))
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertNotIn("pgdata", res.stdout)
                    self.assertIn(f"{tmp}/opt/keystone/ollama", res.stdout)

            # The same through the installer itself.
            res, out, err, _ = run_dry(tmp, "debian", "--install-dir", str(tmp / "opt/keystone"))
            self.assertEqual(res.returncode, 0, err)
            self.assertFalse([ln for ln in out.splitlines() if "pgdata" in ln and re.search(r"\b(install|chmod|chown) ", ln)], out)
            res, out, err, _ = run_dry(tmp, "debian", "--install-dir", str(tmp / "srv/fresh"))
            self.assertEqual(res.returncode, 0, err)
            self.assertIn(f"  [DRY-RUN] install -d -m 0755 {tmp}/srv/fresh/pgdata", out.splitlines())


class HandOverTests(unittest.TestCase):
    """S1-03 / S1-04 and the re-run: the whole of Phase 6 in its real-run mode, against a model of systemctl.

    The model: a job that stops getty@tty1.service and is waited for hangs up a caller that is logged in
    on tty1 (keystone-tty1.service has Conflicts=getty@tty1.service, so starting it is such a job); the
    units named in ACTIVE_UNITS are running at the start, a unit that is started runs from then on, and one
    whose (re)start fails does not; the `verb:unit` pairs in FAIL do not succeed. Every path under
    /etc/systemd is redirected into the sandbox, and docker and install are recorders. The installer's exit
    handler is in place, with the state an earlier phase left in TTY1_STOPPED, STACK_STOPPED and
    STOPPED_CONTAINERS, so whatever it does shows up after the END line.
    """

    PHASE6_PREAMBLE = textwrap.dedent(
        """\
        DRY_RUN=0
        INSTALL_DIR="$SANDBOX/srv/keystone"
        FILES_DIR="$FILES_ROOT"
        CONTROLLER_IP="${CONTROLLER_IP:-}"
        INITIAL_PIN="${INITIAL_PIN:-}"
        TTY1_STOPPED="${TTY1_STOPPED:-0}"
        STACK_STOPPED="${STACK_STOPPED:-0}"
        WAS_RUNNING="${WAS_RUNNING:-0}"
        WAS_INSTALLED="${WAS_INSTALLED:-0}"
        NOW_ACTIVE=" ${ACTIVE_UNITS:-} "
        read -r -a GPU_CONTAINERS <<<"${STOPPED_CONTAINERS:-}"
        say()  { printf 'SAY %s\\n' "$*" >> "$LOG"; }
        ok()   { printf 'OK %s\\n' "$*" >> "$LOG"; }
        warn() { printf 'WARN %s\\n' "$*" >> "$LOG"; }
        run_cmd() { "$@"; }
        install() {
          printf 'install %s\\n' "$*" >> "$LOG"
          # Only `install -d` of a sandbox directory is expected here; anything else stops the harness.
          [ "$1" = "-d" ] && [[ "${!#}" == "$SANDBOX"/* ]] || exit 98
          mkdir -p "${!#}"
        }
        docker() { printf 'docker %s\\n' "$*" >> "$LOG"; return "${DOCKER_RC:-0}"; }
        config_ctl() { printf 'config-ctl %s\\n' "$*" >> "$LOG"; return "${CONFIG_CTL_RC:-0}"; }
        systemctl() {
          printf 'systemctl %s\\n' "$*" >> "$LOG"
          local a u verb="" now=0 noblock=0 force=0 units=" " starts=0 stops=0
          for a in "$@"; do
            case "$a" in
              --now) now=1 ;;
              --no-block) noblock=1 ;;
              --force) force=1 ;;
              -*) ;;
              *) if [ -z "$verb" ]; then verb="$a"; else units="${units}${a} "; fi ;;
            esac
          done
          case "$verb" in
            is-active) [[ "$NOW_ACTIVE" == *"$units"* ]]; return ;;
            start|restart) starts=1 ;;
            stop) stops=1 ;;
            enable) starts=$now ;;
            disable) stops=$now ;;
          esac
          if [ "${FROM_TTY1:-0}" = "1" ] && [ "$noblock" = "0" ]; then
            if { [ "$stops" = "1" ] && [[ "$units" == *" getty@tty1.service "* ]]; } \\
              || { [ "$starts" = "1" ] && [[ "$units" == *" keystone-tty1.service "* ]]; }; then
              printf 'HANGUP\\n' >> "$LOG"
              exit 129
            fi
          fi
          # A job that is not waited for cannot report a failure
          [ "$noblock" = "0" ] || return 0
          for u in $units; do
            # FAIL="VERB:UNIT ..." fails always, "VERB-unforced:UNIT" only without --force
            if [[ " ${FAIL:-} " == *" ${verb}:${u} "* || ( $force = 0 && " ${FAIL:-} " == *" ${verb}-unforced:${u} "* ) ]]; then
              case "$verb" in start|restart|try-restart) NOW_ACTIVE="${NOW_ACTIVE// $u / }" ;; esac
              return 1
            fi
          done
          case "$verb" in start|restart) NOW_ACTIVE="${NOW_ACTIVE}${units# }" ;; esac
          return 0
        }
        """
    )
    ENABLE = "systemctl enable keystone.service keystone-powerbtn.service keystone-tty1.service"
    HAND_OVER = "systemctl --no-block restart keystone-tty1.service"
    LOGIND = "systemctl reload-or-restart systemd-logind.service"

    def _run_phase6(self, tmp: Path, **env: str):
        """Returns (result, log lines, sandbox). The log holds every systemctl/docker/install call and all output."""
        sandbox = Path(tempfile.mkdtemp(prefix="phase6-", dir=tmp))
        (sandbox / "etc/systemd/system").mkdir(parents=True)
        text = script_text()
        phase6 = "#" + text.split("# Phase 6:", 1)[1]
        self.assertIn("/etc/systemd/", phase6)
        phase6 = phase6.replace("/etc/systemd/", "$SANDBOX/etc/systemd/")
        phase6 = phase6.replace("/usr/bin/python3 /usr/local/bin/keystone-config-ctl ", "config_ctl ")
        # Fail closed: nothing in the fragment may still name a path of the machine the test runs on.
        self.assertEqual(re.findall(r"(?<!\$SANDBOX)/(?:etc|usr|var|lib|boot|root)/\S*", phase6), [])
        handler = extract_function("restart_tty1_console_on_exit")
        trap = "trap restart_tty1_console_on_exit EXIT\n"
        self.assertEqual(re.findall(r"^\s*trap .*\bEXIT\b.*\n", text, re.M), [trap], "a second EXIT trap would replace the handler")
        body = self.PHASE6_PREAMBLE + handler + trap + phase6 + "\nprintf 'END\\n' >> \"$LOG\"\n"
        run_env = {"SANDBOX": str(sandbox), "FILES_ROOT": str(FILES_ROOT), **env}
        res, log = run_fragment(tmp, body, env=run_env, tools=("cat", "sed", "mkdir"))
        return res, log, sandbox

    @staticmethod
    def _calls(log: list[str]) -> list[str]:
        return [ln for ln in log if ln.startswith(("systemctl ", "docker "))]

    def test_s1_03_run_from_a_tty1_login_completes_and_hands_over_last(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, log, _ = self._run_phase6(Path(td), FROM_TTY1="1")
            self.assertNotIn("HANGUP", log, "the installer hung up its own tty1 session before it finished")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(log[-1], "END")
            calls = self._calls(log)
            self.assertEqual(calls[-1], self.HAND_OVER)
            self.assertLess(calls.index(self.ENABLE), calls.index("systemctl disable getty@tty1.service"))
            self.assertLess(calls.index("systemctl disable getty@tty1.service"), len(calls) - 1)
            # A first install: nothing runs yet, so the stack is started and not reloaded.
            self.assertIn("systemctl start keystone.service", calls)
            self.assertNotIn("systemctl reload keystone.service", calls)

    def test_s1_04_failed_stack_start_keeps_units_enabled_and_still_hands_over(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            for from_tty1 in ("0", "1"):
                for controller_ip in ("192.168.10.1", ""):
                    with self.subTest(from_tty1=from_tty1, controller_ip=controller_ip):
                        res, log, _ = self._run_phase6(
                            Path(td), FROM_TTY1=from_tty1, FAIL="start:keystone.service", CONTROLLER_IP=controller_ip
                        )
                        self.assertEqual(res.returncode, 0, f"a failed keystone.service start aborted the installer: {log}")
                        calls = self._calls(log)
                        failed_start = calls.index("systemctl start keystone.service")
                        # Enabled before the start that can fail; the login prompt is given up only afterwards.
                        self.assertLess(calls.index(self.ENABLE), failed_start)
                        self.assertLess(failed_start, calls.index("systemctl disable getty@tty1.service"))
                        self.assertEqual(calls[-1], self.HAND_OVER)
                        self.assertTrue([ln for ln in log if ln.startswith("WARN keystone.service did not start")], log)
                        # logind is told to ignore the power key only after the daemon that replaces it was started.
                        self.assertLess(
                            calls.index("systemctl start keystone-powerbtn.service"),
                            next(i for i, ln in enumerate(calls) if "systemd-logind.service" in ln),
                        )
                        # The closing text says what happened, whichever of its variants is printed.
                        closing = log[log.index("SAY Installation Complete!") :]
                        self.assertFalse([ln for ln in closing if "is running" in ln], closing)
                        self.assertTrue([ln for ln in closing if "installed but NOT started" in ln], closing)
                        self.assertTrue([ln for ln in closing if ln.endswith("sudo systemctl start keystone.service")], closing)
                        if controller_ip:
                            self.assertIn(
                                "OK Keystone AI Appliance is installed but NOT started and pre-configured for Protect Console 192.168.10.1.",
                                closing,
                            )

    def test_s1_04_failed_power_button_start_does_not_stop_the_installer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, log, _ = self._run_phase6(Path(td), FAIL="start:keystone-powerbtn.service try-restart:keystone-powerbtn.service")
            self.assertEqual(res.returncode, 0, f"a failed power-button start aborted the installer: {log}")
            self.assertTrue([ln for ln in log if ln.startswith("WARN keystone-powerbtn.service did not start")], log)
            calls = self._calls(log)
            failed = calls.index("systemctl start keystone-powerbtn.service")
            self.assertLess(failed, calls.index("systemctl start keystone.service"))
            self.assertLess(failed, calls.index("systemctl disable getty@tty1.service"))
            self.assertEqual(calls[-1], self.HAND_OVER)
            self.assertEqual(log[-1], "END")

    def test_s1_04_logind_gives_up_the_power_key_only_when_the_daemon_runs(self) -> None:
        not_running = (
            "WARN keystone-powerbtn.service is not running, so systemd-logind was not reloaded:"
            " the power key keeps its present action until the next boot."
        )
        running = "keystone.service keystone-powerbtn.service keystone-tty1.service"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # The daemon runs (a first install that started it, a re-run that found it running): it handles
            # the power key from now on, and logind is told to ignore it.
            for active in ("", running):
                with self.subTest(daemon="runs", active=active):
                    res, log, _ = self._run_phase6(tmp, ACTIVE_UNITS=active)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    calls = self._calls(log)
                    order = [
                        calls.index("systemctl start keystone-powerbtn.service"),
                        calls.index("systemctl is-active --quiet keystone-powerbtn.service"),
                        calls.index(self.LOGIND),
                    ]
                    self.assertEqual(order, sorted(order))
                    self.assertFalse([ln for ln in log if "power key" in ln], log)

            # The daemon does not run (it did not start; on a re-run the new script does not come up): logind
            # keeps the power key. With `ignore` in effect and no daemon, nothing would handle it.
            for active, fail in (
                ("", "start:keystone-powerbtn.service"),
                (running, "try-restart:keystone-powerbtn.service start:keystone-powerbtn.service"),
            ):
                with self.subTest(daemon="does not run", active=active):
                    res, log, sandbox = self._run_phase6(tmp, ACTIVE_UNITS=active, FAIL=fail)
                    self.assertEqual(res.returncode, 0, f"a daemon that does not run aborted the installer: {log}")
                    calls = self._calls(log)
                    self.assertFalse([c for c in calls if "systemd-logind" in c], "logind was reloaded although no daemon handles the power key")
                    warning = [ln for ln in log if ln.startswith(not_running)]
                    self.assertEqual(len(warning), 1, log)
                    self.assertTrue(warning[0].endswith(" sudo systemctl reload-or-restart systemd-logind.service"), warning)
                    # The setting itself is in place for the next boot, when the enabled daemon starts with it.
                    self.assertTrue((sandbox / "etc/systemd/logind.conf.d/10-ignore-power-button.conf").is_file())
                    self.assertIn(self.ENABLE, calls)
                    self.assertEqual(calls[-1], self.HAND_OVER)
                    self.assertEqual(log[-1], "END")

            # A daemon that was running and came back after its restart failed once counts as running.
            res, log, _ = self._run_phase6(tmp, ACTIVE_UNITS=running, FAIL="try-restart:keystone-powerbtn.service")
            self.assertIn(self.LOGIND, self._calls(log))

            # logind not taking the reload does not end the installer.
            res, log, _ = self._run_phase6(tmp, FAIL="reload-or-restart:systemd-logind.service")
            self.assertEqual(res.returncode, 0, f"a failed logind reload aborted the installer: {log}")
            self.assertEqual(self._calls(log)[-1], self.HAND_OVER)
            self.assertEqual(log[-1], "END")

    def test_s1_04_failed_enable_stops_before_anything_is_started_or_taken_away(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, log, _ = self._run_phase6(Path(td), FAIL="enable:keystone.service")
            self.assertNotEqual(res.returncode, 0)
            calls = self._calls(log)
            self.assertEqual(calls[-1], self.ENABLE, "nothing may follow an enable that failed")
            self.assertNotIn("END", log)

    def test_rerun_on_a_running_appliance_reloads_the_stack_and_restarts_what_runs_old_code(self) -> None:
        running = "keystone.service keystone-powerbtn.service keystone-tty1.service"
        with tempfile.TemporaryDirectory() as td:
            res, log, _ = self._run_phase6(Path(td), ACTIVE_UNITS=running, CONTROLLER_IP="192.168.10.2")
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = self._calls(log)
            # `start` does nothing on a oneshot unit that is already active: the new settings need the reload.
            self.assertIn("systemctl reload keystone.service", calls)
            self.assertNotIn("systemctl start keystone.service", calls)
            self.assertLess(calls.index(self.ENABLE), calls.index("systemctl reload keystone.service"))
            # The daemons that are running were started from the previous scripts.
            self.assertLess(calls.index("systemctl try-restart keystone-powerbtn.service"), calls.index("systemctl start keystone-powerbtn.service"))
            self.assertEqual(calls[-1], self.HAND_OVER)
            self.assertIn("OK Keystone AI Appliance is running and pre-configured for Protect Console 192.168.10.2.", log)
            self.assertFalse([ln for ln in log if ln.startswith("WARN ")], log)

            # Without --controller-ip the command line does not say what tty1 will show: no wizard is promised.
            res, log, _ = self._run_phase6(Path(td), ACTIVE_UNITS=running, INITIAL_PIN="2580")
            self.assertEqual(res.returncode, 0, res.stderr)
            closing = log[log.index("SAY Installation Complete!") :]
            self.assertTrue([ln for ln in closing if "is running; this was a re-run" in ln], closing)
            self.assertFalse([ln for ln in closing if "Wizard" in ln or "SETUP NOT FINISHED" in ln], closing)

    def test_rerun_whose_reload_fails_says_so_and_names_the_command(self) -> None:
        running = "keystone.service keystone-powerbtn.service keystone-tty1.service"
        with tempfile.TemporaryDirectory() as td:
            for controller_ip in ("192.168.10.2", ""):
                with self.subTest(controller_ip=controller_ip):
                    res, log, _ = self._run_phase6(
                        Path(td), ACTIVE_UNITS=running, FAIL="reload:keystone.service", CONTROLLER_IP=controller_ip
                    )
                    self.assertEqual(res.returncode, 0, f"a failed reload aborted the installer: {log}")
                    calls = self._calls(log)
                    self.assertEqual(calls[-1], self.HAND_OVER)
                    self.assertTrue([ln for ln in log if ln.startswith("WARN keystone.service did not reload")], log)
                    closing = log[log.index("SAY Installation Complete!") :]
                    self.assertFalse([ln for ln in closing if "is running" in ln], closing)
                    self.assertTrue([ln for ln in closing if "installed but NOT reloaded" in ln], closing)
                    self.assertTrue([ln for ln in closing if ln.endswith("sudo systemctl reload keystone.service")], closing)

    def test_closing_text_matches_what_tty1_shows_after_a_first_install(self) -> None:
        wizard = "OK Physical monitor tty1 now switches to the First-Boot Guided Setup Wizard!"
        with tempfile.TemporaryDirectory() as td:
            # No PIN: the console opens the wizard by itself.
            _, log, _ = self._run_phase6(Path(td))
            self.assertIn(wizard, log)

            # A PIN and no Protect address: the console starts on the Live Monitor and asks for the PIN first.
            _, log, _ = self._run_phase6(Path(td), INITIAL_PIN="2580")
            self.assertNotIn(wizard, log)
            self.assertIn("OK Physical monitor tty1 now switches to the Live Monitor with the line 'SETUP NOT FINISHED'.", log)
            self.assertTrue([ln for ln in log if "press 4 or C and enter the admin PIN to open the First-Boot Guided Setup Wizard" in ln], log)

            _, log, _ = self._run_phase6(Path(td), INITIAL_PIN="2580", CONTROLLER_IP="192.168.10.1")
            self.assertIn("OK Keystone AI Appliance is running and pre-configured for Protect Console 192.168.10.1.", log)
            self.assertFalse([ln for ln in log if "SETUP NOT FINISHED" in ln or "Wizard" in ln], log)

        # What that console does is decided in keystone-tty1-console.py; the wording is only right with the
        # version that keeps the wizard closed while a PIN is set.
        readme = (INSTALLER_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertGreaterEqual(readme.count("SETUP NOT FINISHED"), 2, "both places that promise the wizard need the PIN case")

    def test_closing_text_of_a_rerun_follows_the_state_on_disk_not_the_command_line(self) -> None:
        rerun = [
            "OK Keystone AI Appliance is running; this was a re-run, and every setting not given on the command line was kept.",
            "OK Physical monitor tty1 now restarts its console with those settings.",
        ]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Set up by an earlier run, and keystone.service is not active now (it failed, or was stopped by
            # hand). tty1 shows what the kept settings say, so neither the wizard nor the PIN text is promised.
            for pin in ("", "2580"):
                with self.subTest(pin=pin):
                    res, log, _ = self._run_phase6(tmp, WAS_INSTALLED="1", INITIAL_PIN=pin)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    closing = log[log.index("SAY Installation Complete!") :]
                    self.assertEqual([ln for ln in closing if ln.startswith("OK ")], rerun)
                    self.assertFalse([ln for ln in closing if "Wizard" in ln or "SETUP NOT FINISHED" in ln], closing)
                    # The stack was down: it is started, not reloaded.
                    calls = self._calls(log)
                    self.assertIn("systemctl start keystone.service", calls)
                    self.assertNotIn("systemctl reload keystone.service", calls)

            # Its start failing is said in the same sentence.
            res, log, _ = self._run_phase6(tmp, WAS_INSTALLED="1", FAIL="start:keystone.service")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(rerun[0].replace("is running;", "is installed but NOT started;"), log)

            # --controller-ip says what tty1 shows, on a re-run as on a first install.
            for was_installed in ("1", "0"):
                with self.subTest(controller_ip="192.168.10.1", was_installed=was_installed):
                    _, log, _ = self._run_phase6(tmp, WAS_INSTALLED=was_installed, CONTROLLER_IP="192.168.10.1")
                    closing = log[log.index("SAY Installation Complete!") :]
                    self.assertEqual(
                        [ln for ln in closing if ln.startswith("OK ")],
                        [
                            "OK Keystone AI Appliance is running and pre-configured for Protect Console 192.168.10.1.",
                            "OK Physical monitor tty1 now switches to the Live GPU & 15-Model NOC Dashboard ([4 / C] to Configure).",
                        ],
                    )

            # No earlier run: the wizard, as before.
            _, log, _ = self._run_phase6(tmp, WAS_INSTALLED="0")
            self.assertIn("OK Physical monitor tty1 now switches to the First-Boot Guided Setup Wizard!", log)
            self.assertFalse([ln for ln in log if "re-run" in ln], log)

    def test_an_earlier_run_is_recognised_by_the_appliance_state_file(self) -> None:
        text = script_text()
        detect = 'WAS_INSTALLED=0\nif [ -f "${APPLIANCE_ETC}/appliance.json" ]; then WAS_INSTALLED=1; fi\n'
        self.assertEqual(text.count(detect), 1)
        # Looked at before keystone-config-ctl creates the file in this very run, and in a dry run as well.
        init_call = text.index('if [ "$DRY_RUN" != "1" ]; then\n  /usr/bin/python3 /usr/local/bin/keystone-config-ctl "${INIT_ARGS[@]}"\n')
        self.assertLess(text.index('say "Phase 4/6'), text.index(detect))
        self.assertLess(text.index(detect), init_call)
        # It is the file the tty1 console decides from.
        self.assertIn('APPLIANCE_ETC="/etc/keystone-appliance"\n', text)
        self.assertIn(
            "Environment=KEYSTONE_APPLIANCE_STATE=/etc/keystone-appliance/appliance.json\n",
            (UNIT_DIR / "keystone-tty1.service").read_text(encoding="utf-8"),
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            body = 'APPLIANCE_ETC="$SANDBOX/etc/keystone-appliance"\n' + detect + 'printf \'%s\' "$WAS_INSTALLED"\n'
            res, _ = run_fragment(tmp, body, env={"SANDBOX": str(tmp)})
            self.assertEqual((res.returncode, res.stdout), (0, "0"), res.stderr)
            # The directory alone (a run that ended before Phase 4 initialised anything) is not an install.
            (tmp / "etc/keystone-appliance").mkdir(parents=True)
            res, _ = run_fragment(tmp, body, env={"SANDBOX": str(tmp)})
            self.assertEqual((res.returncode, res.stdout), (0, "0"), res.stderr)
            (tmp / "etc/keystone-appliance/appliance.json").write_text("{}\n", encoding="utf-8")
            res, _ = run_fragment(tmp, body, env={"SANDBOX": str(tmp)})
            self.assertEqual((res.returncode, res.stdout), (0, "1"), res.stderr)

    def test_s1_07_exit_handler_finds_nothing_left_once_phase_6_has_started_everything(self) -> None:
        # The state --reinstall-nvdriver leaves behind in Phase 3: the stack and two further GPU containers down.
        stopped = {"STACK_STOPPED": "1", "STOPPED_CONTAINERS": "keystone-aiport-2 keystone-aiport-3"}
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for label, extra in (
                ("console and stack were stopped", {"TTY1_STOPPED": "1"}),
                ("no console was running", {"TTY1_STOPPED": "0"}),
                # Both are reported by Phase 6 itself, with the command; the handler does not try a second time.
                ("the stack does not start", {"TTY1_STOPPED": "0", "FAIL": "start:keystone.service"}),
                ("the containers do not start", {"TTY1_STOPPED": "1", "DOCKER_RC": "1"}),
            ):
                with self.subTest(case=label):
                    res, log, _ = self._run_phase6(tmp, **stopped, **extra)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    calls = self._calls(log)
                    self.assertIn("docker start keystone-aiport-2 keystone-aiport-3", calls)
                    self.assertEqual(calls[-1], self.HAND_OVER)
                    # Nothing follows the last line of the installer: no second start, no list of containers.
                    self.assertEqual(log[-1], "END")
                    self.assertFalse([ln for ln in log if "ended early" in ln or "Not started again" in ln], log)

    def test_s1_07_phase_6_ending_before_the_stack_start_leaves_the_stack_to_the_exit_handler(self) -> None:
        early = "WARN The installer ended early: starting "
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # `systemctl enable` fails, which ends the installer, while the stack is still down from the driver swap.
            res, log, _ = self._run_phase6(tmp, STACK_STOPPED="1", STOPPED_CONTAINERS="keystone-aiport-2", FAIL="enable:keystone.service")
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("END", log)
            self.assertEqual(
                log[-4:],
                [
                    self.ENABLE,
                    early + "keystone.service again",
                    "systemctl --no-block start keystone.service",
                    "WARN Not started again by the installer: keystone-aiport-2. Once keystone.service is up, run: docker start keystone-aiport-2",
                ],
            )
            # With the console stopped as well it is the console that is started; it pulls the stack in.
            res, log, _ = self._run_phase6(tmp, TTY1_STOPPED="1", STACK_STOPPED="1", FAIL="enable:keystone.service")
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(
                log[-3:],
                [self.ENABLE, early + "the tty1 console again, and with it keystone.service", "systemctl --no-block start keystone-tty1.service"],
            )

    def test_s1_07_containers_stopped_for_the_driver_are_started_again(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res, log, _ = self._run_phase6(Path(td), STOPPED_CONTAINERS="keystone-aiport-2 keystone-aiport-3")
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = self._calls(log)
            restart = calls.index("docker start keystone-aiport-2 keystone-aiport-3")
            # After the stack start (its gpu-autoconfig step regenerates the CDI spec) and before the hand-over.
            self.assertLess(calls.index("systemctl start keystone.service"), restart)
            self.assertLess(restart, len(calls) - 1)

            # Their start failing is reported with the command, and does not stop the installer.
            res, log, _ = self._run_phase6(Path(td), STOPPED_CONTAINERS="keystone-aiport-2 keystone-aiport-3", DOCKER_RC="1")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue([ln for ln in log if ln.startswith("WARN ") and ln.endswith("docker start keystone-aiport-2 keystone-aiport-3")], log)
            self.assertEqual(self._calls(log)[-1], self.HAND_OVER)

            # Nothing was stopped: docker is not touched.
            res, log, _ = self._run_phase6(Path(td))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertFalse([ln for ln in log if ln.startswith("docker ")], log)

    def test_kp_06_ctrl_alt_del_is_switched_off_with_the_power_key_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, log, sandbox = self._run_phase6(tmp)
            self.assertEqual(res.returncode, 0, res.stderr)
            calls = self._calls(log)
            # Masked and written before the daemon-reload that makes the manager read its configuration again.
            self.assertLess(calls.index("systemctl mask ctrl-alt-del.target"), calls.index("systemctl daemon-reload"))
            self.assertIn(f"install -d -m 0755 {sandbox}/etc/systemd/system.conf.d", log)
            conf = sandbox / "etc/systemd/system.conf.d/10-keystone-ctrl-alt-del.conf"
            self.assertEqual(conf.read_text(encoding="utf-8"), "[Manager]\nCtrlAltDelBurstAction=none\n")
            logind = sandbox / "etc/systemd/logind.conf.d/10-ignore-power-button.conf"
            self.assertEqual(
                logind.read_text(encoding="utf-8").splitlines(),
                ["[Login]"] + [
                    f"Handle{key}{press}=ignore" for key in ("PowerKey", "SuspendKey", "HibernateKey", "RebootKey") for press in ("", "LongPress")
                ],
            )
            # The units are rendered for the install directory in use.
            unit = (sandbox / "etc/systemd/system/keystone-tty1.service").read_text(encoding="utf-8")
            self.assertIn(f"Environment=KEYSTONE_DIR={sandbox}/srv/keystone\n", unit)
            self.assertNotIn("/opt/keystone", unit)

            # Where systemd's preset has linked the target to reboot.target, only --force masks it.
            res, log, _ = self._run_phase6(tmp, FAIL="mask-unforced:ctrl-alt-del.target")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("systemctl mask --force ctrl-alt-del.target", self._calls(log))
            self.assertFalse([ln for ln in log if ln.startswith("WARN ")], log)

            # A target that cannot be masked is reported and does not leave the appliance without its units.
            res, log, _ = self._run_phase6(tmp, FAIL="mask:ctrl-alt-del.target")
            self.assertEqual(res.returncode, 0, f"a failed mask aborted the installer: {log}")
            self.assertTrue([ln for ln in log if ln.startswith("WARN ctrl-alt-del.target could not be masked")], log)
            self.assertIn(self.ENABLE, log)

            # The dry run names both steps (that it executes nothing is DryRunGuardTests' business).
            res, out, err, _ = run_dry(tmp, "debian")
            self.assertEqual(res.returncode, 0, err)
            self.assertIn(
                "  [DRY-RUN] systemctl mask ctrl-alt-del.target; write /etc/systemd/system.conf.d/10-keystone-ctrl-alt-del.conf (CtrlAltDelBurstAction=none)\n",
                out,
            )

        # The same two settings as keystone/scripts/install-powerbtn.sh applies to the tty8 kiosk.
        phase6 = script_text().split("# Phase 6:", 1)[1]
        real_run = phase6[: phase6.index("\nelse\n")]
        self.assertIn("  systemctl mask ctrl-alt-del.target", real_run)
        self.assertIn("  install -d -m 0755 /etc/systemd/system.conf.d\n", real_run)
        self.assertIn("  printf '[Manager]\\nCtrlAltDelBurstAction=none\\n' > /etc/systemd/system.conf.d/10-keystone-ctrl-alt-del.conf\n", real_run)

    def test_hand_over_is_the_last_command_of_the_installer(self) -> None:
        # Anything after it may be cut off by the hang-up when the installer runs from tty1.
        commands = [ln for ln in script_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        self.assertEqual(commands[-1], "run_cmd systemctl --no-block restart keystone-tty1.service")
        self.assertNotRegex(script_text().split("# Phase 6:", 1)[1], r"systemctl .*--now")

        with tempfile.TemporaryDirectory() as td:
            res, out, err, _ = run_dry(Path(td), "debian", "--controller-ip", "192.168.10.1")
            self.assertEqual(res.returncode, 0, err)
            planned = [ln for ln in out.splitlines() if ln.startswith("  [DRY-RUN] ")]
            self.assertEqual(planned[-1], "  [DRY-RUN] systemctl --no-block restart keystone-tty1.service")
            self.assertLess(out.index("Installation Complete"), out.index(planned[-1]))


class UnitFileTests(unittest.TestCase):
    @staticmethod
    def _values(unit: str, key: str) -> list[str]:
        text = (UNIT_DIR / unit).read_text(encoding="utf-8")
        return [tok for ln in text.splitlines() if ln.startswith(f"{key}=") for tok in ln.split("=", 1)[1].split()]

    def test_s1_18_console_and_power_button_do_not_wait_for_the_ai_stack(self) -> None:
        after = self._values("keystone-tty1.service", "After")
        # multi-user.target is only reached once the oneshot keystone.service (network-online, compose up,
        # VRAM warm-up) has finished.
        for late in ("multi-user.target", "network-online.target", "keystone.service"):
            self.assertNotIn(late, after)
        for needed in ("systemd-user-sessions.service", "getty@tty1.service"):
            self.assertIn(needed, after)
        self.assertEqual(self._values("keystone-tty1.service", "Type"), ["idle"])
        self.assertEqual(self._values("keystone-tty1.service", "Wants"), ["keystone.service"])
        self.assertEqual(self._values("keystone-tty1.service", "Conflicts"), ["getty@tty1.service"])

        pb_after = self._values("keystone-powerbtn.service", "After")
        self.assertNotIn("multi-user.target", pb_after)
        self.assertIn("systemd-logind.service", pb_after)

        for unit in sorted(UNIT_DIR.glob("*.service")):
            with self.subTest(unit=unit.name):
                if "multi-user.target" in self._values(unit.name, "WantedBy"):
                    self.assertNotIn("multi-user.target", self._values(unit.name, "After"))

    def test_tty1_unit_keeps_the_kiosk_contract(self) -> None:
        text = (UNIT_DIR / "keystone-tty1.service").read_text(encoding="utf-8")
        self.assertIn("ExecStart=/usr/bin/python3 /usr/local/bin/keystone-tty1-console --kiosk ", text)
        self.assertIn("TTYPath=/dev/tty1\n", text)
        self.assertIn("StandardInput=tty\n", text)
        self.assertIn("Restart=always\n", text)
        for shell in ("agetty", "login", "/bin/bash"):
            self.assertNotIn(shell, text.replace("systemd-logind", ""))


class BundleTests(unittest.TestCase):
    @staticmethod
    def _fake_keystone(tmp: Path) -> Path:
        ks = tmp / "keystone"
        snap = ks / "whisper-cache/models--Systran--faster-whisper-large-v3/snapshots/abc"
        blobs = ks / "whisper-cache/models--Systran--faster-whisper-large-v3/blobs"
        for d in (ks / "state/models/yolox", snap, blobs, ks / "ollama/models/blobs"):
            d.mkdir(parents=True)
        (ks / "state/models/yolox/dfine_x.onnx").write_text("onnx", encoding="utf-8")
        (blobs / "h1").write_text("weights", encoding="utf-8")
        (snap / "model.bin").symlink_to("../../blobs/h1")
        (ks / "ollama/models/blobs/sha256-aa").write_text("layer", encoding="utf-8")
        (ks / "ollama/id_ed25519").write_text("PRIVATE KEY", encoding="utf-8")
        (ks / "ollama/id_ed25519.pub").write_text("public key", encoding="utf-8")
        return ks

    @staticmethod
    def _build(tmp: Path, *args: str, path_prefix: Path | None = None, env: dict[str, str] | None = None):
        stage_tmp = tmp / "stage-tmp"
        stage_tmp.mkdir(exist_ok=True)
        run_env = {**os.environ, "TMPDIR": str(stage_tmp)}
        if path_prefix is not None:
            run_env["PATH"] = f"{path_prefix}{os.pathsep}{run_env['PATH']}"
        run_env.update(env or {})
        out_arc = tmp / "out/bundle.tar.zst"
        res = subprocess.run([BASH, str(BUILD_BUNDLE), "--output", str(out_arc), *args], capture_output=True, text=True, env=run_env)
        return res, out_arc

    @staticmethod
    def _listing(arc: Path) -> list[str]:
        return subprocess.run(["tar", "-I", "zstd", "-tf", str(arc)], capture_output=True, text=True, check=True).stdout.splitlines()

    def test_s1_11_caches_are_archived_in_place_without_the_ollama_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ks = self._fake_keystone(tmp)
            # A cp that refuses to touch the caches: they must not be copied into the (RAM-backed) stage first.
            guard = tmp / "guard"
            guard.mkdir()
            (guard / "cp").write_text(
                f'#!{BASH}\nfor a in "$@"; do case "$a" in "$FORBID"*) echo "cp of a model cache: $a" >&2; exit 97 ;; esac; done\n'
                'exec "$REAL_CP" "$@"\n',
                encoding="utf-8",
            )
            (guard / "cp").chmod(0o755)
            res, arc = self._build(
                tmp, "--include-cached-models", "--keystone-dir", str(ks),
                path_prefix=guard, env={"FORBID": str(ks), "REAL_CP": shutil.which("cp") or "/bin/cp"},
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            names = self._listing(arc)
            base = "keystone-appliance-installer/vendor/models-cache"
            # The layout install-appliance.sh restores from.
            for member in (
                f"{base}/onnx/yolox/dfine_x.onnx",
                f"{base}/whisper-cache/models--Systran--faster-whisper-large-v3/blobs/h1",
                f"{base}/whisper-cache/models--Systran--faster-whisper-large-v3/snapshots/abc/model.bin",
                f"{base}/ollama/models/blobs/sha256-aa",
                "keystone-appliance-installer/install-appliance.sh",
            ):
                self.assertIn(member, names)
            self.assertFalse([n for n in names if "id_ed25519" in n], "Ollama's key pair was bundled")
            self.assertFalse([n for n in names if not n.startswith("keystone-appliance-installer/")], names)
            for sub in ("onnx", "whisper-cache", "ollama"):
                self.assertIn(f'"${{SCRIPT_DIR}}/vendor/models-cache/{sub}/."', script_text())

            # The relative symlinks of the Hugging Face cache survive the rename.
            extracted = tmp / "extracted"
            extracted.mkdir()
            subprocess.run(["tar", "-I", "zstd", "-xf", str(arc), "-C", str(extracted)], check=True)
            link = extracted / base / "whisper-cache/models--Systran--faster-whisper-large-v3/snapshots/abc/model.bin"
            self.assertEqual(os.readlink(link), "../../blobs/h1")
            self.assertEqual(link.read_text(encoding="utf-8"), "weights")
            self.assertEqual(list((tmp / "stage-tmp").iterdir()), [], "the stage directory was left behind")

    def test_s1_11_missing_or_unreadable_cache_fails_before_anything_is_written(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ks = self._fake_keystone(tmp)
            shutil.rmtree(ks / "state/models")
            res, arc = self._build(tmp, "--include-cached-models", "--keystone-dir", str(ks))
            self.assertNotEqual(res.returncode, 0, "a bundle without the ONNX models was built silently")
            self.assertIn(f"Model cache not found: {ks}/state/models", res.stderr)
            # On a live appliance the usual reason is that state/ is closed to everyone but root.
            self.assertEqual("must run as root" in res.stderr, os.geteuid() != 0)
            self.assertFalse(arc.exists())
            self.assertFalse(Path(f"{arc}.sha256").exists())

        if os.geteuid() == 0:
            return  # root reads everything; the refusal below cannot be provoked
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ks = self._fake_keystone(tmp)
            secret = ks / "ollama/models/blobs/sha256-aa"
            secret.chmod(0)
            try:
                res, arc = self._build(tmp, "--include-cached-models", "--keystone-dir", str(ks))
            finally:
                secret.chmod(0o644)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn(f"Model cache not readable: {secret}", res.stderr)
            self.assertIn("must run as root", res.stderr)
            self.assertFalse(arc.exists())

    def test_s1_11_cache_directory_that_is_a_symbolic_link_is_refused(self) -> None:
        for cache in ("whisper-cache", "ollama", "state/models"):
            with self.subTest(cache=cache), tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                ks = self._fake_keystone(tmp)
                # The cache lives on another disk and the tree only links to it.
                elsewhere = tmp / "big-disk" / Path(cache).name
                elsewhere.parent.mkdir()
                (ks / cache).rename(elsewhere)
                (ks / cache).symlink_to(elsewhere)
                res, arc = self._build(tmp, "--include-cached-models", "--keystone-dir", str(ks))
                self.assertNotEqual(res.returncode, 0, "a bundle that holds a link instead of the models was built")
                self.assertIn(f"ERROR: {ks}/{cache} is a symbolic link; tar would store the link, not the models.", res.stderr)
                self.assertFalse(arc.exists())
                self.assertFalse(Path(f"{arc}.sha256").exists())

    def _build_with_failing_tar(self, tmp: Path, tar_rc: int, *args: str):
        """build-bundle.sh with a tar that writes part of the archive and then fails with `tar_rc`."""
        fake = tmp / f"fake-tar-{tar_rc}"
        fake.mkdir()
        (fake / "tar").write_text(
            f'#!{BASH}\nout=""\nwhile [ "$#" -gt 0 ]; do [ "$1" != "-cf" ] || out="$2"; shift; done\n'
            f'printf "partial archive" > "$out"\nexit {tar_rc}\n',
            encoding="utf-8",
        )
        (fake / "tar").chmod(0o755)
        return self._build(tmp, *args, path_prefix=fake)

    def test_s1_11_failed_tar_leaves_no_partial_archive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, arc = self._build_with_failing_tar(tmp, 2)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn(f"ERROR: Could not write {arc}; no bundle was produced", res.stderr)
            self.assertFalse(arc.exists(), "a truncated archive was left where the bundle is expected")
            self.assertFalse(Path(f"{arc}.sha256").exists())
            self.assertNotIn("[OK]", res.stdout)

            # A rebuild that fails, over a bundle built earlier: tar has overwritten that archive by then, so
            # the checksum file that described it must not stay behind and vouch for nothing.
            for tar_rc in (1, 2):
                with self.subTest(rebuild_fails_with=tar_rc):
                    work = tmp / f"rebuild-{tar_rc}"
                    work.mkdir()
                    res, arc = self._build(work)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    checksum = Path(f"{arc}.sha256")
                    self.assertTrue(arc.is_file() and checksum.is_file())
                    res, same_arc = self._build_with_failing_tar(work, tar_rc)
                    self.assertEqual((res.returncode, same_arc), (1, arc), res.stderr)
                    self.assertFalse(arc.exists())
                    self.assertFalse(checksum.exists(), "the checksum of the earlier build was left behind without its archive")
                    self.assertEqual(sorted(p.name for p in arc.parent.iterdir()), [])

    def test_cache_that_changes_while_it_is_archived_is_named_as_the_reason(self) -> None:
        # tar exits 1 for "file changed as we read it": the disk is fine, a model is being written.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ks = self._fake_keystone(tmp)
            res, arc = self._build_with_failing_tar(tmp, 1, "--include-cached-models", "--keystone-dir", str(ks))
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn("ERROR: a model cache changed while it was archived", res.stderr)
            self.assertNotIn("Could not write", res.stderr)
            self.assertFalse(arc.exists(), "an archive with a torn model file must not be kept")
            # Without the caches nothing can change underneath tar; status 1 then is no reason to blame them.
            plain = tmp / "plain"
            plain.mkdir()
            res, arc = self._build_with_failing_tar(plain, 1)
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn("Could not write", res.stderr)
            self.assertNotIn("model cache", res.stderr)
            # Nor is a fatal tar error (status 2: disk full, output not writable), caches included or not.
            fatal = tmp / "fatal"
            fatal.mkdir()
            res, arc = self._build_with_failing_tar(fatal, 2, "--include-cached-models", "--keystone-dir", str(ks))
            self.assertEqual(res.returncode, 1, res.stderr)
            self.assertIn(f"ERROR: Could not write {arc}; no bundle was produced", res.stderr)
            self.assertNotIn("model cache changed", res.stderr)
            self.assertFalse(arc.exists())

    def test_bundle_option_without_its_value_is_reported(self) -> None:
        text = BUILD_BUNDLE.read_text(encoding="utf-8")
        parser = text.split('while [ "$#" -gt 0 ]; do', 1)[1].split("done", 1)[0]
        value_options = ("--nvdriver-dir", "--keystone-dir", "--output")
        self.assertEqual(sorted(re.findall(r"^\s+(--[a-z-]+)\)\s.*shift 2 ;;$", parser, re.M)), sorted(value_options))
        for opt in value_options:
            for tail in ((), ("--include-cached-models",)):
                with self.subTest(opt=opt, tail=tail):
                    res = subprocess.run([BASH, str(BUILD_BUNDLE), opt, *tail], capture_output=True, text=True)
                    self.assertEqual(res.returncode, 2, res.stderr)
                    self.assertEqual(res.stderr, f"Option {opt} requires a value\n")
                    self.assertEqual(res.stdout, "", "the build started although the command line was wrong")

    def test_s1_11_refuses_when_the_output_filesystem_is_too_small(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ks = self._fake_keystone(tmp)
            (ks / "ollama/models/blobs/sha256-big").write_bytes(b"\0" * 300_000)
            small = tmp / "small-disk"
            small.mkdir()
            (small / "df").write_text(
                f"#!{BASH}\nprintf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n/dev/x 1000 900 100 90%% /\\n'\n",
                encoding="utf-8",
            )
            (small / "df").chmod(0o755)
            res, arc = self._build(tmp, "--include-cached-models", "--keystone-dir", str(ks), path_prefix=small)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("Not enough free space", res.stderr)
            self.assertFalse(arc.exists())

    def test_x_01_bytecode_in_the_source_tree_is_not_bundled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy = tmp / "installer-copy"
            copy.mkdir()
            for name in ("install-appliance.sh", "build-bundle.sh", "README.md"):
                shutil.copy2(INSTALLER_ROOT / name, copy / name)
            shutil.copytree(FILES_ROOT, copy / "files", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for rel in ("files/bin/__pycache__/gpu-autoconfig.cpython-314.pyc", "files/lib/__pycache__/keystone_config_lib.cpython-312.pyc", "files/gpu_all/stray.pyc"):
                (copy / rel).parent.mkdir(exist_ok=True)
                (copy / rel).write_bytes(b"\0")
            out_arc = tmp / "bundle.tar.zst"
            res = subprocess.run([BASH, str(copy / "build-bundle.sh"), "--output", str(out_arc)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            names = self._listing(out_arc)
            self.assertFalse([n for n in names if "__pycache__" in n or n.endswith(".pyc")])
            self.assertIn("keystone-appliance-installer/files/bin/gpu-autoconfig.py", names)
            self.assertTrue((copy / "files/gpu_all/stray.pyc").exists(), "the build must not delete from the source tree")

    def _installer_copy(self, tmp: Path) -> Path:
        copy = tmp / "installer-copy"
        copy.mkdir()
        for name in ("install-appliance.sh", "build-bundle.sh", "README.md"):
            shutil.copy2(INSTALLER_ROOT / name, copy / name)
        shutil.copytree(FILES_ROOT, copy / "files", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        return copy

    def test_bundle_holds_nothing_that_others_may_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy = self._installer_copy(tmp)
            # As a source tree can be: folders and a script that anybody may write.
            for rel in ("files", "files/bin", "files/lib", "files/sbin", "files/gpu_all", "files/sounds"):
                if (copy / rel).is_dir():
                    (copy / rel).chmod(0o777)
            (copy / "files/bin/gpu-autoconfig.py").chmod(0o777)
            (copy / "files/lib/keystone_config_lib.py").chmod(0o666)
            out_arc = tmp / "bundle.tar.zst"
            res = subprocess.run([BASH, str(copy / "build-bundle.sh"), "--output", str(out_arc)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            listing = subprocess.run(
                ["tar", "--numeric-owner", "-I", "zstd", "-tvf", str(out_arc)], capture_output=True, text=True, check=True
            ).stdout
            modes = {ln.split()[-1]: ln.split()[0] for ln in listing.splitlines()}
            self.assertGreater(len(modes), 20)
            # Root unpacks the bundle, and tar run as root hands each file to the user id the archive names.
            self.assertEqual({ln.split()[1] for ln in listing.splitlines()}, {"0/0"}, "an entry belongs to the build account")
            open_to_others = {name: mode for name, mode in modes.items() if mode[0] != "l" and (mode[5] == "w" or mode[8] == "w")}
            self.assertEqual(open_to_others, {})
            # What has to run still can, and the source tree keeps the modes it had.
            self.assertEqual(modes["keystone-appliance-installer/install-appliance.sh"], "-rwxr-xr-x")
            self.assertEqual(modes["keystone-appliance-installer/files/bin/gpu-autoconfig.py"], "-rwxr-xr-x")
            self.assertEqual(modes["keystone-appliance-installer/files/bin/"], "drwxr-xr-x")
            self.assertEqual((copy / "files/bin").stat().st_mode & 0o777, 0o777, "the build must not change the source tree")

    def test_output_elsewhere_leaves_no_dist_folder_and_needs_no_writable_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy = self._installer_copy(tmp)
            out_arc = tmp / "out/bundle.tar.zst"
            copy.chmod(0o555)  # a source tree the caller may only read
            try:
                res = subprocess.run([BASH, str(copy / "build-bundle.sh"), "--output", str(out_arc)], capture_output=True, text=True)
            finally:
                copy.chmod(0o755)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(out_arc.is_file())
            self.assertFalse((copy / "dist").exists(), "dist/ is only for the default output")
            # Without --output the archive and its checksum still go to dist/.
            res = subprocess.run([BASH, str(copy / "build-bundle.sh")], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(
                sorted(p.name for p in (copy / "dist").iterdir()),
                ["keystone-nvdriver-appliance.tar.zst", "keystone-nvdriver-appliance.tar.zst.sha256"],
            )

    def test_driver_snapshot_and_model_caches_hold_nothing_that_others_may_write_either(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy = self._installer_copy(tmp)
            ks = self._fake_keystone(tmp)
            model = ks / "whisper-cache/models--Systran--faster-whisper-large-v3"
            model.chmod(0o777)
            (model / "blobs/h1").chmod(0o666)
            (ks / "ollama/models").chmod(0o775)
            driver = tmp / "nvdriver"
            driver.mkdir()
            (driver / "Makefile").write_text("obj-m += x.o\n", encoding="utf-8")
            out_arc = tmp / "bundle.tar.zst"
            stage_tmp = tmp / "stage-tmp"
            stage_tmp.mkdir()
            # umask 000: what the build itself creates (vendor/, the driver snapshot) is then open to everybody.
            res = subprocess.run(
                [
                    BASH, "-c", 'umask 000; exec "$@"', "bash", BASH, str(copy / "build-bundle.sh"), "--output", str(out_arc),
                    "--include-local-nvdriver", "--nvdriver-dir", str(driver), "--include-cached-models", "--keystone-dir", str(ks),
                ],
                capture_output=True, text=True, env={**os.environ, "TMPDIR": str(stage_tmp)},
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            listing = subprocess.run(
                ["tar", "--numeric-owner", "-I", "zstd", "-tvf", str(out_arc)], capture_output=True, text=True, check=True
            ).stdout
            modes = {ln.split()[-1]: ln.split()[0] for ln in listing.splitlines() if " -> " not in ln}
            for name in ("vendor/", "vendor/nvdriver.tar.zst", "vendor/models-cache/whisper-cache/models--Systran--faster-whisper-large-v3/",
                         "vendor/models-cache/whisper-cache/models--Systran--faster-whisper-large-v3/blobs/h1", "vendor/models-cache/ollama/models/"):
                self.assertIn(f"keystone-appliance-installer/{name}", modes)
            self.assertEqual({ln.split()[1] for ln in listing.splitlines()}, {"0/0"})
            self.assertEqual({name: mode for name, mode in modes.items() if mode[5] == "w" or mode[8] == "w"}, {})
            self.assertEqual(model.stat().st_mode & 0o777, 0o777, "the build must not change the caches")

    def test_a_tree_that_is_read_only_throughout_builds_and_leaves_no_stage_behind(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            copy = self._installer_copy(tmp)
            (copy / "files/lib/__pycache__").mkdir()
            (copy / "files/lib/__pycache__/x.cpython-312.pyc").write_bytes(b"\0")
            stage_tmp = tmp / "stage-tmp"
            stage_tmp.mkdir()
            out_arc = tmp / "out/bundle.tar.zst"
            subprocess.run(["chmod", "-R", "a-w", str(copy)], check=True)  # as from read-only media
            try:
                res = subprocess.run(
                    [BASH, str(copy / "build-bundle.sh"), "--output", str(out_arc)],
                    capture_output=True, text=True, env={**os.environ, "TMPDIR": str(stage_tmp)},
                )
            finally:
                subprocess.run(["chmod", "-R", "u+w", str(copy), str(stage_tmp)], check=True)
            self.assertEqual((res.returncode, res.stderr), (0, ""))
            self.assertTrue(out_arc.is_file())
            self.assertEqual(list(stage_tmp.iterdir()), [], "the stage must be gone")
            self.assertFalse([n for n in self._listing(out_arc) if "__pycache__" in n or n.endswith(".pyc")])

    def test_x_01_syntax_test_writes_no_bytecode_into_the_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / "installer-copy"
            shutil.copytree(INSTALLER_ROOT, copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "dist", "vendor"))
            # Without -B and without the environment switch: the test file has to take care of it itself.
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", "KEYSTONE_INSTALLER_ROOT")}
            res = subprocess.run(
                [sys.executable, str(copy / "tests/test_appliance_installer.py"), "ApplianceInstallerTestSuite.test_01_shell_and_python_syntax"],
                capture_output=True,
                text=True,
                env=env,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual([str(p.relative_to(copy)) for p in copy.rglob("__pycache__")], [])
            self.assertEqual([str(p.relative_to(copy)) for p in copy.rglob("*.pyc")], [])


class WordingTests(unittest.TestCase):
    def test_s1_08_no_air_gapped_install_is_promised(self) -> None:
        readme = (INSTALLER_ROOT / "README.md").read_text(encoding="utf-8")
        usage = subprocess.run([BASH, str(BUILD_BUNDLE), "--help"], capture_output=True, text=True, check=True).stdout
        for name, text in (("README.md", readme), ("build-bundle.sh --help", usage), ("build-bundle.sh", BUILD_BUNDLE.read_text(encoding="utf-8"))):
            with self.subTest(text=name):
                self.assertNotRegex(text, r"(?i)air-?gapped")
        for name, text in (("README.md", readme), ("build-bundle.sh --help", usage)):
            with self.subTest(text=name):
                self.assertRegex(text, r"(?s)container\s+(#\s+)?images still need Internet")

    def test_readme_describes_the_rerun_and_the_pin_case_as_the_installer_behaves(self) -> None:
        readme = (INSTALLER_ROOT / "README.md").read_text(encoding="utf-8")
        # A re-run reloads the stack instead of leaving the old settings in effect.
        self.assertRegex(readme, r"Re-running the installer on a working appliance keeps the loaded `nvidia_rs` driver, reloads `keystone\.service`")
        # Both places that promise the wizard say what a PIN changes.
        first_boot = next(ln for ln in readme.splitlines() if ln.startswith("* **First Boot:**"))
        self.assertIn("`--pin` without `--controller-ip`", first_boot)
        self.assertIn("`SETUP NOT FINISHED`", first_boot)
        self.assertRegex(readme, r"(?s)First-Boot Setup Wizard; with --pin and\n# without --controller-ip, tty1 starts on the Live Monitor")
        self.assertIn("Ctrl+Alt+Del is switched off", readme)
        # The README promises no more than the installer does: Alt+SysRq is left as the distribution sets it.
        self.assertNotIn("the kiosk keyboard cannot reboot", readme)
        self.assertIn("logind ignores the keyboard's power, sleep, hibernate and restart keys", readme)
        # ... and no more than the power-button daemon does: it answers a keyboard's power key like the button.
        self.assertNotIn("or powers off the appliance without the confirmation", readme)
        self.assertIn("A keyboard's power key is left, like the power button, to `keystone-powerbtn.service`", readme)
        self.assertIn("without that confirmation and without the admin PIN", readme)
        self.assertIn("Alt+SysRq combinations stay as the distribution sets them", readme)
        # A unit in another directory: the command line has to be told, and says so itself when the default is absent.
        self.assertIn("`sudo keystone-config-ctl --keystone-dir <path> restore <file>.tar.zst`", readme)
        ctl_source = (FILES_ROOT / "bin/keystone-config-ctl.py").read_text(encoding="utf-8")
        self.assertIn("does not exist. Name the install directory with --keystone-dir.", ctl_source)
        self.assertIn('p.add_argument("--keystone-dir"', ctl_source.replace("parser.add_argument", "p.add_argument"))
        usage = subprocess.run([BASH, str(INSTALLER), "--dry-run", "--help"], capture_output=True, text=True, check=True).stdout
        self.assertIn("--reinstall-nvdriver", usage)
        self.assertIn("--nvidia-rs-sysfs <dir>", usage)

    def test_readme_names_the_turbo_model_by_its_real_id(self) -> None:
        readme = (INSTALLER_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("`deepdml/faster-whisper-large-v3-turbo-ct2`", readme)
        self.assertNotIn("`faster-whisper-large-v3-turbo`", readme)


class SharedSuiteTests(unittest.TestCase):
    """test_appliance_installer.py is shared with the other test files of this directory."""

    @staticmethod
    def _shared():
        tests_dir = str(Path(__file__).resolve().parent)
        if tests_dir not in sys.path:
            sys.path.insert(0, tests_dir)
        import test_appliance_installer

        return test_appliance_installer

    def _run_test_12(self, shared) -> unittest.TestResult:
        result = unittest.TestResult()
        shared.ApplianceInstallerTestSuite("test_12_live_host_tty8_console_matches_repo_script").run(result)
        self.assertEqual(result.testsRun, 1)
        return result

    def test_live_host_comparison_is_skipped_where_its_files_do_not_exist(self) -> None:
        shared = self._shared()
        # Any machine but the development host: none of the three fixed paths is there.
        with mock.patch.object(shared.Path, "is_file", return_value=False):
            result = self._run_test_12(shared)
        self.assertEqual((result.failures, result.errors), ([], []))
        self.assertEqual(len(result.skipped), 1, "the test must be skipped, not failed or passed")
        reason = result.skipped[0][1]
        for path in ("/usr/local/bin/keystone-console", "keystone/scripts/keystone-console.py", "/etc/systemd/system/keystone-console.service"):
            self.assertIn(path, reason)

        # Where they exist the comparison still runs: installed console and repository script must be the same bytes.
        with mock.patch.object(shared.Path, "is_file", return_value=True), \
                mock.patch.object(shared.Path, "read_bytes", side_effect=[b"installed", b"repository"]), \
                mock.patch.object(shared.Path, "read_text", return_value="TTYPath=/dev/tty8\n"):
            result = self._run_test_12(shared)
        self.assertEqual((len(result.failures), result.skipped), (1, []))
        self.assertIn("b'installed' != b'repository'", result.failures[0][1])
        with mock.patch.object(shared.Path, "is_file", return_value=True), \
                mock.patch.object(shared.Path, "read_bytes", return_value=b"same"), \
                mock.patch.object(shared.Path, "read_text", return_value="TTYPath=/dev/tty1\n"):
            result = self._run_test_12(shared)
        self.assertEqual((len(result.failures), result.skipped), (1, []))
        self.assertIn("/dev/tty8", result.failures[0][1])

    def test_live_host_comparison_names_every_installed_copy_that_is_stale(self) -> None:
        shared = self._shared()
        copies = {
            "keystone-console": "keystone-console.py", "keystone-gpu-autoconfig": "gpu-autoconfig.py",
            "keystone-vram-warmup": "vram-warmup.py", "keystone-powerbtn": "keystone-powerbtn.py",
        }
        repo_scripts = INSTALLER_ROOT.parent / "keystone" / "scripts"
        every_path = sorted(
            [f"/usr/local/bin/{name}" for name in copies] + [str(repo_scripts / s) for s in copies.values()]
        )

        def run(stale: str = "", missing: str = ""):
            read: list[str] = []

            def read_bytes(path) -> bytes:
                read.append(str(path))
                if str(path) == f"/usr/local/bin/{stale}":
                    return b"an older copy"
                return copies.get(path.name, path.name).encode()  # an installed copy holds what its script holds

            with (
                mock.patch.object(shared.Path, "is_file", autospec=True, side_effect=lambda path: str(path) != missing),
                mock.patch.object(shared.Path, "read_bytes", autospec=True, side_effect=read_bytes),
                mock.patch.object(shared.Path, "read_text", return_value="TTYPath=/dev/tty8\n"),
            ):
                return self._run_test_12(shared), read

        result, read = run()
        self.assertEqual((result.failures, result.errors, result.skipped), ([], [], []))
        self.assertEqual(sorted(read), every_path, "each installed copy is compared with its own script, once")
        for stale, script in copies.items():
            with self.subTest(stale=stale):
                result, _read = run(stale=stale)
                self.assertEqual((len(result.failures), result.errors, result.skipped), (1, [], []))
                if stale != "keystone-console":
                    self.assertIn(
                        f"/usr/local/bin/{stale} is not a copy of {repo_scripts / script}", result.failures[0][1]
                    )
        # A copy that is not installed at all is a failure with its name, not a traceback.
        for missing in ("/usr/local/bin/keystone-vram-warmup", str(repo_scripts / "keystone-powerbtn.py")):
            with self.subTest(missing=missing):
                result, _read = run(missing=missing)
                self.assertEqual((len(result.failures), result.errors, result.skipped), (1, [], []))
                self.assertIn(f"{missing} is missing", result.failures[0][1])

    def test_shared_dry_run_test_does_not_depend_on_the_package_state_of_the_host(self) -> None:
        shared = self._shared()
        suite = shared.ApplianceInstallerTestSuite
        (name,) = [n for n in dir(suite) if n.startswith("test_10_")]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # A pacman first on PATH, in front of whatever the host has. Owner "": no package owns the running
            # kernel, as on an Arch host between a kernel upgrade and the reboot. The other one: all in order.
            for owner in ("", "linux-testkern"):
                with self.subTest(owner=owner):
                    first = make_tool_dir(tmp, {"pacman": PACMAN_STUB}, tools=())
                    call_log = tmp / f"pacman-calls-{owner or 'none'}.log"
                    host_env = {"PATH": f"{first}{os.pathsep}{os.environ['PATH']}", "PACMAN_OWNER": owner, "CALL_LOG": str(call_log)}
                    result = unittest.TestResult()
                    with mock.patch.dict(os.environ, host_env):
                        self.assertEqual(shutil.which("pacman"), str(first / "pacman"))
                        suite(name).run(result)
                    self.assertEqual(result.testsRun, 1)
                    self.assertEqual((result.failures, result.errors, result.skipped), ([], [], []))
                    self.assertFalse(call_log.exists(), "the dry run called pacman for more than the ownership query")

    def test_names_the_other_test_files_import_are_still_there(self) -> None:
        shared = self._shared()
        for name in ("BIN_DIR", "FILES_ROOT", "INSTALLER_ROOT", "cfg_lib", "load_module_from_path", "make_sandbox_paths", "strip_ansi"):
            with self.subTest(name=name):
                self.assertTrue(hasattr(shared, name))


def exit_traps() -> str:
    """The installer's exit handler and the traps that lead to it, as the script sets them."""
    text = script_text()
    begin = text.index("trap restart_tty1_console_on_exit EXIT\n")
    last = "trap 'end_on_signal 143' TERM\n"
    return extract_function("restart_tty1_console_on_exit") + text[begin : text.index(last, begin) + len(last)]


class ExitHandlerWithoutATerminalTests(unittest.TestCase):
    """The installer ends with nobody left to read it: an SSH session that dropped, or Ctrl+C that took `| tee` first.

    say, ok, warn and die are the installer's own lines and write where they always write; only systemctl is a
    recorder. No case waits for a time to pass: the fragment says when it has set its handler, and what it then
    runs is a row of short commands, as the installer does.
    """

    CONSOLE = ["systemctl --no-block start keystone-tty1.service"]
    STACK = ["systemctl --no-block start keystone.service"]
    WAITING = ': > "$READY"\nfor ((i = 0; i < 500; i++)); do sleep 0.01; done\nTTY1_STOPPED=0\nSTACK_STOPPED=0\n'
    UNTIL_TOLD = ': > "$READY"\nfor ((i = 0; i < 500; i++)); do [ ! -e "$GO" ] || break; sleep 0.01; done\n'

    def _fragment(self, tmp: Path, body: str, tty1: int, stack: int, containers: str = "") -> tuple[Path, dict[str, str]]:
        helpers = [ln for ln in script_text().splitlines() if re.match(r"(say|ok|warn|die)\(\) ", ln)]
        self.assertEqual(len(helpers), 4)
        work = Path(tempfile.mkdtemp(prefix="exit-", dir=tmp))
        script = work / "fragment.sh"
        script.write_text(
            "set -euo pipefail\n" + "\n".join(helpers) + "\n"
            + f"GPU_CONTAINERS=({containers})\nTTY1_STOPPED={tty1}\nSTACK_STOPPED={stack}\n"
            + 'systemctl() { printf \'systemctl %s\\n\' "$*" >> "$LOG"; }\n'
            + exit_traps() + body,
            encoding="utf-8",
        )
        env = {
            "PATH": str(make_tool_dir(tmp, tools=("sleep", "cat"))), "LANG": "C",
            "LOG": str(work / "log"), "READY": str(work / "ready"), "GO": str(work / "go"), "HOLD": str(work / "hold"),
        }
        return script, env

    def _held(self, proc: subprocess.Popen, env: dict[str, str]) -> int:
        """The fragment waits in `cat "$HOLD"`: that command runs from when this returns until the result is closed."""
        deadline = time.monotonic() + 20
        while True:
            try:
                return os.open(env["HOLD"], os.O_WRONLY | os.O_NONBLOCK)
            except OSError:  # nobody reads the pipe yet
                self.assertIsNone(proc.poll(), "the fragment ended before the command it waits in had started")
                self.assertLess(time.monotonic(), deadline, "the command the fragment waits in did not start")
                time.sleep(0.005)

    def _reap(self, proc: subprocess.Popen) -> None:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()

    def _until_ready(self, proc: subprocess.Popen, env: dict[str, str]) -> None:
        self.addCleanup(self._reap, proc)
        deadline = time.monotonic() + 20
        while not os.path.exists(env["READY"]):
            self.assertIsNone(proc.poll(), "the fragment ended before it had set its handler")
            self.assertLess(time.monotonic(), deadline, "the fragment did not get ready")
            time.sleep(0.005)

    def _send(self, proc: subprocess.Popen, sigs: tuple, whole_job: bool) -> None:
        for sig in sigs:
            if isinstance(sig, float):
                time.sleep(sig)  # the second sender needs a moment: it reacts to the same event
            elif whole_job:
                os.killpg(proc.pid, sig)  # the foreground job, as the terminal or the login shell signals it
            else:
                os.kill(proc.pid, sig)

    def _started(self, proc: subprocess.Popen, env: dict[str, str]) -> list[str]:
        try:
            self.returncode = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.fail("the fragment did not end")
        log = Path(env["LOG"])
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    def _on_a_pipe(self, tmp: Path, body: str = WAITING, *, sigs: tuple = (), whole_job: bool = True, tty1: int = 1, stack: int = 1) -> list[str]:
        """Both outputs are a pipe (`2>&1 | tee install.log`) whose reader goes away before the installer ends."""
        script, env = self._fragment(tmp, body, tty1, stack)
        reader, writer = os.pipe()
        proc = subprocess.Popen(
            [BASH, str(script)], stdin=subprocess.DEVNULL, stdout=writer, stderr=writer, env=env,
            start_new_session=True, preexec_fn=default_signals,
        )
        os.close(writer)
        try:
            self._until_ready(proc, env)
        finally:
            os.close(reader)
        if sigs:
            self._send(proc, sigs, whole_job)
        else:
            Path(env["GO"]).write_text("", encoding="utf-8")  # no signal: the installer goes on to its next line
        return self._started(proc, env)

    def _on_a_terminal(self, tmp: Path, *, sigs: tuple = (), tty1: int = 1, stack: int = 1) -> list[str]:
        """Both outputs are a terminal that the installer leads the session of, and the terminal hangs up: the kernel
        sends SIGHUP to the leader alone. `sigs` is what a login shell or sudo sends behind it."""
        script, env = self._fragment(tmp, self.WAITING, tty1, stack)
        master, slave = pty.openpty()

        def take_the_terminal() -> None:
            default_signals()
            os.setsid()
            fcntl.ioctl(slave, termios.TIOCSCTTY, 0)

        proc = subprocess.Popen([BASH, str(script)], stdin=slave, stdout=slave, stderr=slave, env=env, preexec_fn=take_the_terminal)
        os.close(slave)
        try:
            self._until_ready(proc, env)
        finally:
            os.close(master)
        self._send(proc, sigs, True)
        return self._started(proc, env)

    def test_f1_a_signal_with_the_reader_of_the_pipe_gone_still_starts_the_console(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
                with self.subTest(signal=sig.name):
                    self.assertEqual(self._on_a_pipe(tmp, sigs=(sig,)), self.CONSOLE)
            # No console was running, only the stack: that is what comes back.
            self.assertEqual(self._on_a_pipe(tmp, sigs=(signal.SIGHUP,), tty1=0), self.STACK)
            # Nothing of the appliance was stopped: nothing is started behind the operator's back.
            self.assertEqual(self._on_a_pipe(tmp, sigs=(signal.SIGHUP,), tty1=0, stack=0), [])

    def test_f1_the_next_line_written_into_a_closed_pipe_still_starts_the_console(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # tee died and no signal arrived: the installer finds out when it prints its next line.
            going_on = self.UNTIL_TOLD + "ok 'next step'\n" + self.WAITING
            self.assertEqual(self._on_a_pipe(tmp, going_on), self.CONSOLE)
            # A later phase fails by itself, and its error message cannot be written either.
            self.assertEqual(self._on_a_pipe(tmp, self.UNTIL_TOLD + "die 'compose pull failed'\n"), self.CONSOLE)
            self.assertEqual(self._on_a_pipe(tmp, self.UNTIL_TOLD + "die 'compose pull failed'\n", tty1=0), self.STACK)

    def test_f1_a_terminal_that_hung_up_still_starts_the_console(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self.assertEqual(self._on_a_terminal(tmp), self.CONSOLE)
            self.assertEqual(self.returncode, 129)
            self.assertEqual(self._on_a_terminal(tmp, tty1=0), self.STACK)
            self.assertEqual(self._on_a_terminal(tmp, tty1=0, stack=0), [])

    def test_f1_a_second_signal_right_behind_the_first_does_not_cut_the_handler_short(self) -> None:
        # A session that drops: the kernel signals the leader, the login shell (or sudo) its job, moments apart. A bash
        # that is ending on one signal ends at once on the next; without the three traps about one such run in five
        # started nothing here. Each pattern runs many times because the gap between the two is the machine's.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for attempt in range(40):
                self.assertEqual(self._on_a_terminal(tmp, sigs=(signal.SIGHUP,)), self.CONSOLE, f"run {attempt}")
            for attempt in range(10):
                self.assertEqual(self._on_a_terminal(tmp, sigs=(0.0002, signal.SIGHUP)), self.CONSOLE, f"run {attempt}")
                self.assertEqual(self._on_a_terminal(tmp, sigs=(signal.SIGHUP, signal.SIGHUP), tty1=0), self.STACK, f"run {attempt}")
            # The same on a closed pipe, where the handler is already running because a line could not be written.
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                for attempt in range(15):
                    self.assertEqual(self._on_a_pipe(tmp, sigs=(sig, 0.0001, sig)), self.CONSOLE, f"{sig.name}, run {attempt}")

    def test_f1_a_signal_to_the_installer_alone_is_taken_behind_the_command_that_runs(self) -> None:
        # Not the whole job, as `kill <pid>` sends it: the installer does not leave the command it waits for behind
        # (the vendor script in the middle of the driver swap), and it ends through the handler with the usual status.
        # No time is waited for: the running command reads a pipe that this test closes after it has sent the signal.
        body = ': > "$READY"\ncat "$HOLD" > /dev/null\n: > "$GO"\n' + self.WAITING
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for sig, status in ((signal.SIGHUP, 129), (signal.SIGINT, 130), (signal.SIGTERM, 143)):
                with self.subTest(signal=sig.name):
                    script, env = self._fragment(tmp, body, 1, 1)
                    os.mkfifo(env["HOLD"])
                    with open(script.with_name("out"), "wb") as fh:
                        proc = subprocess.Popen(
                            [BASH, str(script)], stdin=subprocess.DEVNULL, stdout=fh, stderr=fh, env=env,
                            start_new_session=True, preexec_fn=default_signals,
                        )
                    self._until_ready(proc, env)
                    hold = self._held(proc, env)
                    try:
                        os.kill(proc.pid, sig)
                        time.sleep(0.05)
                        self.assertIsNone(proc.poll(), "the installer left the command it was running behind")
                    finally:
                        os.close(hold)
                    self.assertEqual(self._started(proc, env), self.CONSOLE)
                    self.assertEqual(self.returncode, status)
                    self.assertFalse(os.path.exists(env["GO"]), "the command behind the running one is not started any more")

    def test_f1_a_signal_that_finds_the_handler_just_begun_still_gets_the_starts_done(self) -> None:
        # The moment between the start of the handler and its first line cannot be hit on purpose, so it is held open
        # here: the handler of the fragment waits once, in front of that line, and the signal arrives meanwhile. The
        # installer is ending for another reason (a step that failed), which is when a dropped session finds it.
        held = 'restart_tty1_console_on_exit() {\n  if [ ! -e "$BEGUN" ]; then : > "$BEGUN"; cat "$HOLD" > /dev/null; fi\n'
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for sig, status in ((signal.SIGTERM, 143), (signal.SIGHUP, 129), (signal.SIGINT, 130)):
                with self.subTest(signal=sig.name):
                    script, env = self._fragment(tmp, "die 'compose pull failed'\n", 1, 1)
                    text = script.read_text(encoding="utf-8")
                    self.assertEqual(text.count("restart_tty1_console_on_exit() {\n"), 1)
                    script.write_text(text.replace("restart_tty1_console_on_exit() {\n", held), encoding="utf-8")
                    env["BEGUN"] = str(script.with_name("begun"))
                    os.mkfifo(env["HOLD"])
                    with open(script.with_name("out"), "wb") as fh:
                        proc = subprocess.Popen(
                            [BASH, str(script)], stdin=subprocess.DEVNULL, stdout=fh, stderr=fh, env=env,
                            start_new_session=True, preexec_fn=default_signals,
                        )
                    self.addCleanup(self._reap, proc)
                    deadline = time.monotonic() + 20
                    while not os.path.exists(env["BEGUN"]):
                        self.assertLess(time.monotonic(), deadline, "the handler did not begin")
                        time.sleep(0.005)
                    hold = self._held(proc, env)
                    try:
                        os.kill(proc.pid, sig)  # taken behind the wait, in front of the handler's first line
                    finally:
                        os.close(hold)
                    self.assertEqual(self._started(proc, env), self.CONSOLE)
                    self.assertEqual(self.returncode, status)

    def test_f1_a_signal_runs_the_handler_once(self) -> None:
        # The trap of the signal runs the handler, and the EXIT trap comes to it once more as the shell leaves.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for tty1, started, line in ((1, self.CONSOLE, "starting the tty1 console again"), (0, self.STACK, "starting keystone.service again")):
                with self.subTest(tty1=tty1):
                    script, env = self._fragment(tmp, self.WAITING, tty1, 1, containers="keystone-whisper keystone-ollama")
                    out = Path(env["LOG"]).with_name("out")
                    with open(out, "wb") as fh:
                        proc = subprocess.Popen(
                            [BASH, str(script)], stdin=subprocess.DEVNULL, stdout=fh, stderr=fh, env=env,
                            start_new_session=True, preexec_fn=default_signals,
                        )
                    self._until_ready(proc, env)
                    os.killpg(proc.pid, signal.SIGTERM)
                    self.assertEqual(self._started(proc, env), started)
                    self.assertEqual(self.returncode, 143)
                    said = out.read_text(encoding="utf-8")
                    self.assertEqual(said.count("The installer ended early: " + line), 1, said)
                    self.assertEqual(said.count("Not started again by the installer: keystone-whisper keystone-ollama. Once"), 1, said)

    def test_f1_what_the_handler_and_the_traps_switch_off_first(self) -> None:
        def commands(fn: str) -> list[str]:
            return [ln.strip() for ln in fn.splitlines()[1:-1] if ln.strip() and not ln.strip().startswith("#")]

        self.assertEqual(commands(extract_function("restart_tty1_console_on_exit"))[:2], ["trap '' HUP INT TERM PIPE", "set +e"])
        # Each trap runs the handler to its end itself: an `exit` alone would end a handler that is already running.
        self.assertEqual(
            commands(extract_function("end_on_signal")),
            ["restart_tty1_console_on_exit", 'exit "$1"'],
        )
        traps = re.findall(r"^trap '(end_on_signal \d+)' (\w+)$", script_text(), re.M)
        self.assertEqual(traps, [("end_on_signal 129", "HUP"), ("end_on_signal 130", "INT"), ("end_on_signal 143", "TERM")])
        # The EXIT trap then finds nothing left to do: the handler clears what it has dealt with.
        self.assertEqual(
            commands(extract_function("restart_tty1_console_on_exit"))[-3:],
            ["TTY1_STOPPED=0", "STACK_STOPPED=0", "GPU_CONTAINERS=()"],
        )


class DriverSourceTreeTests(unittest.TestCase):
    """--reinstall-nvdriver on folders that exist: what DKMS is left with when the new source cannot be had.

    DKMS rebuilds the loaded driver from /usr/src/nvdriver-0.4.0 at every kernel update. The staging block of the
    installer runs here with the file tools of the host on a sandbox folder; everything else is a stub.
    """

    OLD = ["OLD_TREE", "dkms.conf"]
    NEW = ["NEW_TREE", "dkms.conf", "install.sh"]
    REGISTERED = "OK Registered nvdriver 0.4.0 with DKMS for automatic security kernel rebuilds"

    def _run_stage(
        self, tmp: Path, *, src: str = "dir", old: bool = True, kept_before: bool | str = False, gone_before: bool = False,
        reinstall: int = 1, **env: str,
    ):
        sandbox = Path(tempfile.mkdtemp(prefix="stage-", dir=tmp))
        stage = sandbox / "usr/src/nvdriver-0.4.0"
        kept = sandbox / "usr/src/.nvdriver-0.4.0.kept"
        self.gone = sandbox / "usr/src/.nvdriver-0.4.0.kept.gone"  # of the last run: what an interrupted removal leaves
        self.in_place = stage / "dkms.conf"
        stage.parent.mkdir(parents=True)

        def tree(path: Path, marker: str) -> None:
            path.mkdir()
            (path / "dkms.conf").write_text('PACKAGE_NAME="nvdriver"\n', encoding="utf-8")
            (path / marker).write_text("x\n", encoding="utf-8")

        if old:
            tree(stage, "OLD_TREE")
        if kept_before:  # what a run that was killed with SIGKILL left: the old tree set aside, half a new one in place
            tree(kept, "OLD_TREE")
            shutil.rmtree(stage, ignore_errors=True)
            stage.mkdir()
            (stage / "HALF_NEW").write_text("x\n", encoding="utf-8")
            if kept_before == "whole":  # killed later, during the build: the new source in place looks like a driver tree
                (stage / "dkms.conf").write_text('PACKAGE_NAME="nvdriver"\n', encoding="utf-8")
        if gone_before:  # what a run that was ended while it removed the old tree left
            self.gone.mkdir()
            (self.gone / "OLD_TREE").write_text("x\n", encoding="utf-8")
        new = sandbox / "new-src"
        tree(new, "NEW_TREE")
        (new / "install.sh").write_text(f'#!{BASH}\nprintf \'install.sh\\n\' >> "$LOG"\nexit "${{INSTALL_SH_RC:-0}}"\n', encoding="utf-8")
        (new / "install.sh").chmod(0o755)
        source = {"dir": str(new), "tar": str(sandbox / "nvdriver.tar.zst"), "url": "https://example.invalid/nvdriver.git"}[src]
        if src == "tar":
            Path(source).write_bytes(b"not an archive")
        text = script_text()
        begin = text.index('  NV_STAGE_DIR="/usr/src/nvdriver-0.4.0"\n')
        block = textwrap.dedent(text[begin : text.index("\n  install_nvdriver_helpers\nfi\n", begin)])
        block = block.replace("/usr/src/nvdriver-0.4.0", "$SANDBOX/usr/src/nvdriver-0.4.0")
        # Fail closed: the block may name no path of the machine the test runs on.
        self.assertEqual(re.findall(r"(?<!\$SANDBOX)/(?:etc|usr|var|lib|boot|root)/\S*", block), [])
        preamble = textwrap.dedent(
            """\
            DRY_RUN=0
            REINSTALL_NVDRIVER="$REINSTALL"
            NVDRIVER_SRC="$SOURCE"
            RUST_BARE_TARGET=x86_64-unknown-none
            GSP_PROFILE=auto
            GPU_CONTAINERS=()
            TTY1_STOPPED=0
            STACK_STOPPED=0
            WAS_RUNNING=0
            NV_STAGE_KEPT=""
            say() { :; }
            ok() { printf 'OK %s\\n' "$*" >> "$LOG"; }
            warn() { printf 'WARN %s\\n' "$*" >> "$LOG"; }
            die() { printf 'DIE %s\\n' "$*" >> "$LOG"; exit 1; }
            chown() { :; }
            rustup() { :; }
            python3() { :; }
            tar() { return 2; }
            git() { return 128; }
            docker() { return 0; }
            systemctl() { [ "$1" != "is-active" ] || return 1; printf 'systemctl %s\\n' "$*" >> "$LOG"; }
            make() {
              printf 'make %s\\n' "$*" >> "$LOG"
              # VISIBLE: what is in the source folder while the build runs. First by the pattern with which pacman's
              # DKMS hook on Arch looks for driver trees, then the hidden entries.
              if [ -n "${VISIBLE:-}" ]; then
                { printf '%s\\n' "$SANDBOX"/usr/src/*-*/dkms.conf; printf 'hidden %s\\n' "$SANDBOX"/usr/src/.[!.]*; } > "$VISIBLE"
              fi
              [ -z "${KILL:-}" ] || kill "-$KILL" "$$"  # the installer is signalled while the build runs
              return "${MAKE_RC:-0}"
            }
            rm() {
              # RM_STUCK: the leftover of an earlier run is a folder that nothing removes
              if [ -n "${RM_STUCK:-}" ] && [ "${@: -1}" = "$SANDBOX/usr/src/.nvdriver-0.4.0.kept.gone" ]; then return 1; fi
              # RM_CUT: the first removal of a folder that holds the old tree is cut short, by a failure ("fail") or
              # by a signal to the installer (its name)
              if [ -n "${RM_CUT:-}" ] && [ ! -e "$SANDBOX/cut" ] && [ -f "${@: -1}/OLD_TREE" ]; then
                : > "$SANDBOX/cut"
                command rm -f "${@: -1}/dkms.conf"
                [ "$RM_CUT" = "fail" ] || kill "-$RM_CUT" "$$"
                return 1
              fi
              command rm "$@"
            }
            dkms() {
              printf 'dkms %s\\n' "$*" >> "$LOG"
              case "$1" in
                add) return "${DKMS_ADD_RC:-0}" ;;
                status)
                  if [ "${DKMS_LISTED:-1}" = "1" ] && [ -z "${DKMS_KERNELS:-}" ]; then echo "nvdriver/0.4.0: added"; fi
                  # built for kernels: a line each, in two writes with work between them, as DKMS writes it
                  for k in ${DKMS_KERNELS:-}; do printf 'nvdriver/0.4.0, %s, x86_64: installed' "$k"; sleep 0.05; echo; done
                  return "${DKMS_STATUS_RC:-0}" ;;
              esac
            }
            """
        )
        body = (
            preamble
            + "".join(extract_function(fn) for fn in ("running_gpu_containers", "stop_gpu_users_for_driver_swap"))
            + exit_traps()
            + block
            + "\nprintf 'DONE kept=[%s]\\n' \"$NV_STAGE_KEPT\" >> \"$LOG\"\n"
        )
        run_env = {"SANDBOX": str(sandbox), "REINSTALL": str(reinstall), "SOURCE": source, **env}
        res, log = run_fragment(tmp, body, env=run_env, tools=("rm", "mkdir", "cp", "mv", "chmod", "grep", "sleep"))

        def names(path: Path) -> list[str] | None:
            return sorted(p.name for p in path.iterdir()) if path.is_dir() else None

        return res, log, names(stage), names(kept)

    def test_f2_a_source_that_does_not_build_or_cannot_be_fetched_leaves_the_tree_of_the_loaded_driver(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, log, stage, kept = self._run_stage(tmp, MAKE_RC="2")
            self.assertEqual(res.returncode, 1)
            self.assertEqual(log[-1], "DIE nvdriver did not build; nothing was stopped and the running driver is untouched")
            self.assertEqual((stage, kept), (self.OLD, None), "what the message says of the driver holds for its source")
            self.assertFalse([ln for ln in log if ln.startswith(("systemctl ", "install.sh"))], log)
            for src in ("url", "tar"):  # no network for the clone; a damaged bundle
                with self.subTest(source=src):
                    res, log, stage, kept = self._run_stage(tmp, src=src)
                    self.assertNotEqual(res.returncode, 0)
                    self.assertEqual((stage, kept), (self.OLD, None))
                    self.assertFalse([ln for ln in log if ln.startswith(("make ", "systemctl ", "install.sh"))], log)
            # Signalled while the build runs: the installer ends behind the build with the signal's status, whether
            # the build then fails or not (the trap is taken before the line that would report the build).
            for sig, status in (("TERM", 143), ("HUP", 129), ("INT", 130)):
                for make_rc in ("0", "2"):
                    with self.subTest(signal=sig, make_rc=make_rc):
                        res, log, stage, kept = self._run_stage(tmp, KILL=sig, MAKE_RC=make_rc)
                        self.assertEqual(res.returncode, status)
                        self.assertEqual((stage, kept), (self.OLD, None))
                        self.assertFalse([ln for ln in log if ln.startswith(("install.sh", "systemctl ", "DONE"))], log)

    def test_f2_a_source_that_builds_replaces_the_tree_and_leaves_nothing_set_aside(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, log, stage, kept = self._run_stage(tmp)
            self.assertEqual(res.returncode, 0, res.stderr + "\n".join(log))
            self.assertEqual((stage, kept), (self.NEW, None))
            self.assertEqual(log[-1], "DONE kept=[]")
            self.assertLess(log.index("make modules"), log.index("install.sh"))
            # From the build on DKMS has the new tree, also when the vendor script then fails.
            res, log, stage, kept = self._run_stage(tmp, INSTALL_SH_RC="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual((stage, kept), (self.NEW, None))
            # A first install has no loaded driver whose tree would have to be kept: nothing is set aside.
            res, log, stage, kept = self._run_stage(tmp, reinstall=0)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((stage, kept, log[-1]), (self.NEW, None, "DONE kept=[]"))
            res, log, stage, kept = self._run_stage(tmp, reinstall=0, src="url")
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual((stage, kept), ([], None), "as before: a first install that cannot fetch leaves the folder empty")
            # No tree before (the driver was installed by other means): there is nothing to put back.
            res, log, stage, kept = self._run_stage(tmp, old=False, MAKE_RC="2")
            self.assertEqual(res.returncode, 1)
            self.assertEqual((stage, kept), (self.NEW, None))

    def test_f2_a_tree_that_a_killed_run_left_set_aside_is_the_one_that_is_kept(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # The half-fetched tree in place is not taken for the tree of the loaded driver.
            res, log, stage, kept = self._run_stage(tmp, kept_before=True, MAKE_RC="2")
            self.assertEqual(res.returncode, 1)
            self.assertEqual((stage, kept), (self.OLD, None))
            res, log, stage, kept = self._run_stage(tmp, kept_before=True, src="url")
            self.assertEqual((stage, kept), (self.OLD, None))
            # Nor is a new source that was whole by then (killed during the build) set aside into the old tree.
            res, log, stage, kept = self._run_stage(tmp, kept_before="whole", MAKE_RC="2")
            self.assertEqual(res.returncode, 1)
            self.assertEqual((stage, kept), (self.OLD, None))
            res, log, stage, kept = self._run_stage(tmp, kept_before="whole")
            self.assertEqual((res.returncode, stage, kept), (0, self.NEW, None), res.stderr)
            res, log, stage, kept = self._run_stage(tmp, kept_before=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual((stage, kept), (self.NEW, None))

    def _gone(self) -> list[str] | None:
        return sorted(p.name for p in self.gone.iterdir()) if self.gone.is_dir() else None

    def test_f2_a_removal_of_the_old_tree_that_is_cut_short_leaves_the_tree_that_built(self) -> None:
        # The old tree is renamed and forgotten before it is removed: neither the exit handler nor the next
        # --reinstall-nvdriver can put half of it back over the source that has just built.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, log, stage, kept = self._run_stage(tmp, RM_CUT="fail")
            self.assertEqual(res.returncode, 0, res.stderr + "\n".join(log))
            self.assertEqual((stage, kept, self._gone()), (self.NEW, None, None), "what a failed removal left goes behind the install")
            self.assertEqual(log[-1], "DONE kept=[]")
            self.assertIn("install.sh", log)
            for sig, status in (("TERM", 143), ("HUP", 129), ("INT", 130)):
                with self.subTest(signal=sig):
                    res, log, stage, kept = self._run_stage(tmp, RM_CUT=sig)
                    self.assertEqual(res.returncode, status)
                    self.assertEqual((stage, kept), (self.NEW, None), "the tree that built stays, and nothing is put back over it")
                    self.assertEqual(self._gone(), ["OLD_TREE"], "what is left of the old tree lies under a name nothing looks for")
                    self.assertFalse([ln for ln in log if ln.startswith(("install.sh", "systemctl ", "DONE"))], log)
            # The run after such an end: the leftover is no tree to keep, and it is in nobody's way.
            res, log, stage, kept = self._run_stage(tmp, gone_before=True, MAKE_RC="2")
            self.assertEqual((res.returncode, stage, kept), (1, self.OLD, None))
            res, log, stage, kept = self._run_stage(tmp, gone_before=True)
            self.assertEqual((res.returncode, stage, kept, self._gone()), (0, self.NEW, None, None), res.stderr + "\n".join(log))
            # A leftover that cannot be removed: the run ends behind the build in the installer's own words, with
            # nothing stopped and the tree of the loaded driver back in place.
            res, log, stage, kept = self._run_stage(tmp, gone_before=True, RM_CUT="fail")
            self.assertEqual((res.returncode, stage, kept, self._gone()), (1, self.OLD, None, ["OLD_TREE"]), res.stderr + "\n".join(log))
            self.assertEqual(
                [ln for ln in log if ln.startswith("DIE ")],
                [f"DIE {self.gone}, left by an earlier run, cannot be removed: remove it by hand and run the installer "
                 "again. Nothing was stopped and the running driver is untouched"],
            )
            self.assertFalse([ln for ln in log if ln.startswith(("install.sh", "systemctl ", "DONE"))], log)

    def test_f2_a_tree_left_set_aside_does_not_outlive_an_install(self) -> None:
        # The driver that is installed now is the one of the tree in place. What a killed --reinstall-nvdriver had set
        # aside belonged to the driver it replaced: a later run must not put that back over a newer one.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for left in (True, "whole"):
                with self.subTest(left=left):
                    res, log, stage, kept = self._run_stage(tmp, kept_before=left, reinstall=0)
                    self.assertEqual(res.returncode, 0, res.stderr + "\n".join(log))
                    self.assertEqual((stage, kept, self._gone()), (self.NEW, None, None))
            res, log, stage, kept = self._run_stage(tmp, gone_before=True, reinstall=0)
            self.assertEqual((res.returncode, stage, kept, self._gone()), (0, self.NEW, None, None), res.stderr)
            # Renamed before it is removed, here as well: a removal that fails or is cut short leaves nothing under the
            # name of the tree to keep, and a removal that fails does not end an installer whose driver is installed.
            for cut, status in (("fail", 0), ("TERM", 143), ("HUP", 129), ("INT", 130)):
                with self.subTest(cut=cut):
                    res, log, stage, kept = self._run_stage(tmp, kept_before=True, reinstall=0, RM_CUT=cut)
                    self.assertEqual((res.returncode, stage, kept), (status, self.NEW, None), res.stderr + "\n".join(log))
                    self.assertEqual(self._gone(), ["OLD_TREE"], "what is left lies under the name nothing looks for")
            # A leftover of an earlier run is removed first: the tree set aside beside it is renamed and goes too.
            res, log, stage, kept = self._run_stage(tmp, kept_before=True, gone_before=True, reinstall=0)
            self.assertEqual((res.returncode, stage, kept, self._gone()), (0, self.NEW, None, None), res.stderr + "\n".join(log))
            # A leftover that cannot be removed: the installer goes on, and a tree it cannot rename is removed under
            # its own name, as before: whole, it is what the next --reinstall-nvdriver would put back.
            for left, kept_then in ((False, None), (True, None)):
                with self.subTest(left=left):
                    res, log, stage, kept = self._run_stage(tmp, old=False, kept_before=left, gone_before=True, reinstall=0, RM_CUT="fail")
                    self.assertEqual((res.returncode, stage, kept, log[-1:]), (0, self.NEW, kept_then, ["DONE kept=[]"]), res.stderr + "\n".join(log))
            # Nothing is moved into a leftover that stays, and the removal under its own name may fail as well: only
            # then does a part stay under the name of the tree to keep, and only then does the run say so.
            by_hand = (", left by an earlier run, could not be removed. Remove it by hand: the next --reinstall-nvdriver "
                       "would take it for the source tree of the loaded driver")
            res, log, stage, kept = self._run_stage(tmp, old=False, kept_before=True, gone_before=True, reinstall=0, RM_STUCK="1")
            self.assertEqual((res.returncode, stage, kept, self._gone(), log[-1:]), (0, self.NEW, None, ["OLD_TREE"], ["DONE kept=[]"]), res.stderr + "\n".join(log))
            self.assertEqual([line for line in log if line.startswith("WARN ")], [])
            res, log, stage, kept = self._run_stage(tmp, old=False, kept_before=True, gone_before=True, reinstall=0, RM_STUCK="1", RM_CUT="fail")
            self.assertEqual((res.returncode, stage, kept, self._gone(), log[-1:]), (0, self.NEW, ["OLD_TREE"], ["OLD_TREE"], ["DONE kept=[]"]), res.stderr + "\n".join(log))
            self.assertEqual([line for line in log if line.startswith("WARN ")], [f"WARN {str(self.gone)[: -len('.gone')]}{by_hand}"])
            # Only behind the install: an install that fails keeps what was set aside for the next run to decide on.
            res, log, stage, kept = self._run_stage(tmp, kept_before=True, reinstall=0, INSTALL_SH_RC="1")
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(kept, self.OLD)

    def test_f2_the_tree_set_aside_is_no_second_driver_for_the_dkms_hook_of_pacman(self) -> None:
        # At a kernel update the hook builds every <name>-<version> folder with a dkms.conf that it can see in the
        # source folder, registered or not: the tree that is set aside must not be one of them.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            seen = tmp / "seen-during-the-build"
            res, _log, stage, kept = self._run_stage(tmp, MAKE_RC="2", VISIBLE=str(seen))
            self.assertEqual((res.returncode, stage, kept), (1, self.OLD, None))
            self.assertEqual(
                seen.read_text(encoding="utf-8").splitlines(),
                [str(self.in_place), f"hidden {self.gone.with_name('.nvdriver-0.4.0.kept')}"],
                "while the build runs: the new source in place, the old tree set aside under a name the hook does not list",
            )
        self.assertIn('  NV_STAGE_ASIDE="${NV_STAGE_DIR%/*}/.${NV_STAGE_DIR##*/}.kept"\n', script_text())

    def test_f2_the_handler_never_moves_the_kept_tree_into_a_folder(self) -> None:
        fn = extract_function("restart_tty1_console_on_exit")
        self.assertIn('    rm -rf "$NV_STAGE_DIR"\n    mv -T "$NV_STAGE_KEPT" "$NV_STAGE_DIR"\n', fn)
        self.assertIn('[ -n "${NV_STAGE_KEPT:-}" ] && [ -n "${NV_STAGE_DIR:-}" ] && [ -d "$NV_STAGE_KEPT" ]', fn)
        text = script_text()
        # Set before the first command that can fail, cleared only behind the build.
        aside = text.index('      NV_STAGE_KEPT="$NV_STAGE_ASIDE"\n')
        self.assertLess(aside, text.index('    rm -rf "$NV_STAGE_DIR"\n    mkdir -p "$NV_STAGE_DIR"\n'))
        self.assertLess(text.index("make modules || die"), text.index('      [ ! -d "$NV_STAGE_KEPT" ] || mv -T "$NV_STAGE_KEPT" "${NV_STAGE_ASIDE}.gone"\n      NV_STAGE_KEPT=""\n'))
        self.assertLess(text.index('      [ ! -d "$NV_STAGE_KEPT" ] || mv -T "$NV_STAGE_KEPT" "${NV_STAGE_ASIDE}.gone"\n      NV_STAGE_KEPT=""\n'), text.index("      stop_gpu_users_for_driver_swap\n"))
        # Run for itself: a tree is put back only where the place it belongs to is known, and nothing ends the handler.
        helpers = [ln for ln in text.splitlines() if re.match(r"(say|ok|warn|die)\(\) ", ln)]
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cases = (
                ("the place is known", 'NV_STAGE_DIR="$SANDBOX/stage"\n'),
                ("the place is not known", ""),
                ("the place is empty", 'NV_STAGE_DIR=""\n'),
                # -T: the old tree is never moved into the folder of the new one, where DKMS would not look for it
                ("the new tree cannot be removed", 'NV_STAGE_DIR="$SANDBOX/stage"\nrm() { return 1; }\n'),
            )
            for case, stage_line in cases:
                with self.subTest(case=case):
                    sandbox = Path(tempfile.mkdtemp(prefix="kept-", dir=tmp))
                    (sandbox / "stage").mkdir()
                    (sandbox / "stage" / "NEW_TREE").write_text("", encoding="utf-8")
                    (sandbox / "stage.kept").mkdir()
                    (sandbox / "stage.kept" / "OLD_TREE").write_text("", encoding="utf-8")
                    body = (
                        "\n".join(helpers) + "\n"
                        + 'systemctl() { printf \'systemctl %s\\n\' "$*" >> "$LOG"; }\n'
                        + 'GPU_CONTAINERS=()\nTTY1_STOPPED=1\nSTACK_STOPPED=1\nNV_STAGE_KEPT="$SANDBOX/stage.kept"\n'
                        + stage_line + fn + "restart_tty1_console_on_exit\nprintf 'END\\n' >> \"$LOG\"\n"
                    )
                    res, log = run_fragment(tmp, body, env={"SANDBOX": str(sandbox)}, tools=("rm", "mv"))
                    self.assertEqual(log, ["systemctl --no-block start keystone-tty1.service", "END"], res.stderr)
                    stage = sorted(p.name for p in (sandbox / "stage").iterdir())
                    if stage_line.endswith('stage"\n'):
                        self.assertEqual((stage, (sandbox / "stage.kept").exists()), (["OLD_TREE"], False))
                    else:
                        self.assertEqual((stage, sorted(p.name for p in (sandbox / "stage.kept").iterdir())), (["NEW_TREE"], ["OLD_TREE"]))

    def test_f5_registered_is_said_only_when_dkms_lists_the_driver(self) -> None:
        refused = (
            "WARN nvdriver 0.4.0 is NOT registered with DKMS: a kernel update will come up without nvidia_rs until "
            "'dkms add -m nvdriver -v 0.4.0' works or this installer is run again with --reinstall-nvdriver"
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, log, _stage, _kept = self._run_stage(tmp)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(log[-4:], ["dkms add -m nvdriver -v 0.4.0", "dkms status nvdriver/0.4.0", self.REGISTERED, "DONE kept=[]"])
            # `dkms add` fails for a tree that is registered already: DKMS lists it, so it is.
            res, log, _stage, _kept = self._run_stage(tmp, DKMS_ADD_RC="3")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn(self.REGISTERED, log)
            self.assertNotIn(refused, log)
            # A unit that has seen kernel updates: DKMS lists a line for every kernel it built the driver for.
            for kernels in ("6.12.117+deb13-amd64", "6.12.117+deb13-amd64 6.12.122+deb13-amd64"):
                res, log, _stage, _kept = self._run_stage(tmp, DKMS_ADD_RC="3", DKMS_KERNELS=kernels)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(self.REGISTERED, log, kernels)
                self.assertNotIn(refused, log, kernels)
            # It failed and nothing is listed: said, and the install goes on.
            res, log, _stage, _kept = self._run_stage(tmp, DKMS_ADD_RC="3", DKMS_LISTED="0")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(log[-2:], [refused, "DONE kept=[]"])
            self.assertNotIn(self.REGISTERED, log)
            # An add that reports success is not believed either.
            res, log, _stage, _kept = self._run_stage(tmp, DKMS_LISTED="0")
            self.assertEqual(log[-2:], [refused, "DONE kept=[]"])
            # A status command that fails lists nothing: said, and the install goes on all the same.
            res, log, _stage, _kept = self._run_stage(tmp, DKMS_LISTED="0", DKMS_STATUS_RC="1")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(log[-2:], [refused, "DONE kept=[]"])


class RustToolsForDkmsTests(unittest.TestCase):
    """A kernel update rebuilds nvidia_rs through DKMS from a job without HOME (unattended-upgrades), and apt gives that
    job a PATH without /usr/local/bin: the driver's Makefile finds cargo, rustc and rustup only on PATH or under
    $HOME/.cargo/bin."""

    TOOLS = ("cargo", "rustc", "rustup")
    LINKS, ENV = "link_rust_tools_for_dkms", "configure_dkms_rust_env"

    def _run_env(
        self, tmp: Path, *, dry: bool = False, have: tuple[str, ...] = TOOLS, conf: str = "", before=None, family: str = "debian",
        elsewhere: bool = False,
    ):
        """configure_dkms_rust_env() with stand-in tools; `conf` is what /etc/dkms/framework.conf holds before.
        `elsewhere`: the toolchain is where CARGO_HOME and RUSTUP_HOME say, not in root's home."""
        sandbox = Path(tempfile.mkdtemp(prefix="env-", dir=tmp))
        home = "opt/cargo" if elsewhere else "root/.cargo"
        env = {"SANDBOX": str(sandbox), **({"CARGO_HOME": f"{sandbox}/{home}", "RUSTUP_HOME": f"{sandbox}/opt/rustup"} if elsewhere else {})}
        for folder in (f"{home}/bin", "usr/bin", "etc/dkms"):
            (sandbox / folder).mkdir(parents=True)
        for tool in have:
            path = sandbox / home / "bin" / tool
            path.write_text(f'#!{BASH}\n[ "$*" != "which rustc" ] || echo "{sandbox}/toolchain/rustc"\n', encoding="utf-8")
            path.chmod(0o755)
        (sandbox / "etc/dkms/framework.conf").write_text(conf, encoding="utf-8")
        if before:
            before(sandbox / "usr/bin")
        fn = extract_function(self.ENV)
        for old in ("/root/.cargo", "/root/.rustup", "/etc/dkms", 'dest="/usr/bin/'):
            self.assertIn(old, fn)
            fn = fn.replace(old, old.replace("/", "$SANDBOX/", 1))
        # Fail closed: outside the texts of the hook and of the dry run, a slash belongs to a path in the sandbox.
        code = re.sub(r"<<EOF\n.*?^EOF\n|printf '  \[DRY-RUN\].*?\n", "\n", fn, flags=re.M | re.S)
        self.assertNotIn("/", re.sub(r"(?:\$SANDBOX|\$\{cargo_home\})/[\w./${}*-]*|/dev/null\b", "", code))
        body = f"DRY_RUN={1 if dry else 0}\nDISTRO_FAMILY={family}\n{fn}{self.ENV}\n{self.ENV}\n"  # twice: a re-run changes nothing
        res, _log = run_fragment(tmp, body, env=env, tools=("ln", "install", "cat", "chmod", "grep"))
        self.assertEqual((res.returncode, res.stderr), (0, ""))
        return sandbox, sorted(str(p.relative_to(sandbox)) for p in (*(sandbox / "etc").rglob("*"), *(sandbox / "usr/bin").iterdir()) if not p.is_dir())

    @unittest.skipUnless(shutil.which("make"), "make is not installed")
    def test_f5_the_drivers_makefile_finds_rustc_on_the_path_apt_gives(self) -> None:
        # The line of the driver's utils.mk that looks for the compiler, without its cd into the source tree.
        makefile = (
            'RUSTC ?= $(or $(shell PATH="$(HOME)/.cargo/bin:$$PATH" rustup which rustc 2>/dev/null),'
            "$(wildcard $(HOME)/.cargo/bin/rustc),$(shell command -v rustc))\n"
            "modules:\n\t@echo 'rustc=[$(RUSTC)]'\n"
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for have, found in ((self.TOOLS, "toolchain/rustc"), ((), None)):
                sandbox, _files = self._run_env(tmp, have=have)
                (sandbox / "Makefile").write_text(makefile, encoding="utf-8")
                # No HOME, and /usr/bin the only folder a Rust tool could be in.
                job = {"PATH": f"{sandbox}/usr/bin:{make_tool_dir(tmp, tools=('make', 'echo'))}"}
                res = subprocess.run(["make", "modules"], cwd=sandbox, env=job, capture_output=True, text=True)
                self.assertEqual((res.returncode, res.stdout), (0, f"rustc=[{sandbox / found if found else ''}]\n"), res.stderr)

    def test_f5_the_dkms_hook_leads_to_the_toolchain(self) -> None:
        env_file, hook = "etc/dkms/keystone-nvdriver-build.env", "etc/dkms/framework.conf.d/keystone-nvdriver-env.conf"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            sandbox, files = self._run_env(tmp)
            self.assertEqual(files, sorted(["etc/dkms/framework.conf", hook, env_file, *(f"usr/bin/{tool}" for tool in self.TOOLS)]))
            # In single quotes in the installer, so this harness's $SANDBOX stays unexpanded.
            self.assertEqual((sandbox / hook).read_text(encoding="utf-8"), f'build_environment="$SANDBOX/{env_file}"\n')
            self.assertEqual([oct((sandbox / f).stat().st_mode & 0o777) for f in (hook, env_file)], ["0o644", "0o644"])
            # On Arch /usr/bin is left to pacman, which refuses a package over a file that no package owns.
            self.assertEqual(self._run_env(tmp, family="arch")[1], sorted(["etc/dkms/framework.conf", hook, env_file]))
            self.assertEqual(self._run_env(tmp, family="ubuntu")[1], files, "the DKMS of Ubuntu 24.04 knows no hook")

            def seen_by_dkms(box: Path) -> list[str]:
                # DKMS takes over what the file exports and nothing else, so a child of the shell that read it is asked.
                ask = "\"$BASH\" --norc -c 'printf \"%s\\n\" \"$CARGO_HOME\" \"$RUSTUP_HOME\" \"$PATH\"' >> \"$LOG\"\n"
                return run_fragment(tmp, f". '{box / env_file}'\n{ask}", env={"PATH": "/usr/sbin:/usr/bin"})[1]

            home = f"{sandbox}/root/.cargo"
            self.assertEqual(seen_by_dkms(sandbox), [home, f"{sandbox}/root/.rustup", f"{home}/bin:/usr/local/bin:/usr/sbin:/usr/bin"])
            self.assertEqual((sandbox / env_file).read_text(encoding="utf-8").count("export CARGO_HOME="), 1, "the second run added to it")
            # The toolchain is where CARGO_HOME and RUSTUP_HOME say, when that is another place.
            sandbox, _files = self._run_env(tmp, elsewhere=True)
            self.assertEqual(os.readlink(sandbox / "usr/bin/rustup"), f"{sandbox}/opt/cargo/bin/rustup")
            home = f"{sandbox}/opt/cargo"
            self.assertEqual(seen_by_dkms(sandbox), [home, f"{sandbox}/opt/rustup", f"{home}/bin:/usr/local/bin:/usr/sbin:/usr/bin"])

            def before(usr_bin: Path) -> None:
                (usr_bin / "cargo").write_text("the distribution's\n", encoding="utf-8")
                (usr_bin / "rustc").symlink_to("gone/rustc")

            # What is somebody else's stays: a program of that name, and an operator's hook (DKMS knows one).
            sandbox, files = self._run_env(tmp, before=before, conf='build_environment="/etc/dkms/site.env"\n')
            self.assertNotIn(hook, files)
            self.assertEqual((sandbox / "usr/bin/cargo").read_text(encoding="utf-8"), "the distribution's\n")
            self.assertEqual(os.readlink(sandbox / "usr/bin/rustc"), f"{sandbox}/root/.cargo/bin/rustc", "a link that led nowhere")

            def site_file(usr_bin: Path) -> None:
                folder = usr_bin.parents[1] / "etc/dkms/framework.conf.d"
                folder.mkdir()
                (folder / "10-site.conf").write_text('build_environment="/etc/dkms/site.env"\n', encoding="utf-8")

            self.assertNotIn(hook, self._run_env(tmp, before=site_file)[1], "the operator's, in a file of its own")
            self.assertIn(hook, self._run_env(tmp, conf='# build_environment="/etc/dkms/site.env"\n')[1], "a line that is commented out is none")
            self.assertNotIn("usr/bin/rustup", self._run_env(tmp, have=("cargo", "rustc"))[1], "no link to a tool that is not there")
            for nothing in ({"dry": True}, {"have": ()}, {"have": ("cargo", "rustup")}):
                with self.subTest(nothing=nothing):
                    self.assertEqual(self._run_env(tmp, **nothing)[1], ["etc/dkms/framework.conf"])
        # Where the installer does it: when it keeps the loaded driver, and when it builds one, behind the rustup install.
        text = script_text()
        self.assertEqual(text.count(f"  {self.ENV}\n"), 2)
        self.assertIn(f"  SKIP_NVDRIVER=1\n  {self.ENV}\nfi\n", text)
        build = text.index(f"  {self.ENV}\n  {self.LINKS}\n\n  NV_STAGE_DIR=")
        self.assertLess(text.index("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"), build)

    def _run_links(
        self, tmp: Path, *, have: tuple[str, ...] = TOOLS, dry: bool = False, default_home: bool = False, before=None,
        cargo_home: str = "root/.cargo",
    ):
        sandbox = Path(tempfile.mkdtemp(prefix="rust-", dir=tmp))
        home = sandbox / cargo_home / "bin"
        home.mkdir(parents=True)
        for tool in have:
            (home / tool).write_text("#!/bin/sh\n", encoding="utf-8")
            (home / tool).chmod(0o755)
        dest = sandbox / "usr/local/bin"
        dest.mkdir(parents=True)
        if before:
            before(sandbox, dest)
        fn = extract_function("link_rust_tools_for_dkms")
        for host_path in ("/root/.cargo", "/usr/local/bin"):
            self.assertIn(host_path, fn)
            fn = fn.replace(host_path, "$SANDBOX" + host_path)
        # Fail closed: the function may name no other path of the machine the test runs on.
        self.assertEqual(re.findall(r"(?<!\$SANDBOX)/(?:etc|usr|var|lib|boot|root)/\S*", fn), [])
        body = f"DRY_RUN={1 if dry else 0}\n" + ("" if default_home else f'CARGO_HOME="$SANDBOX/{cargo_home}"\n') + fn + "link_rust_tools_for_dkms\n"
        res, _log = run_fragment(tmp, body, env={"SANDBOX": str(sandbox)}, tools=("ln",))
        return res, home, dest

    @staticmethod
    def _links(dest: Path) -> dict[str, str]:
        return {p.name: os.readlink(p) for p in sorted(dest.iterdir()) if p.is_symlink()}

    def test_f5_the_three_tools_are_linked_where_a_job_without_home_finds_them(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for default_home in (False, True):  # with CARGO_HOME exported by the installer, and without (a re-run that keeps the driver)
                res, home, dest = self._run_links(tmp, default_home=default_home)
                self.assertEqual((res.returncode, res.stderr), (0, ""))
                self.assertEqual(self._links(dest), {tool: str(home / tool) for tool in self.TOOLS})
                self.assertEqual(sorted(p.name for p in dest.iterdir()), list(self.TOOLS))
            # The toolchain is where the installer's CARGO_HOME says, when that is another place.
            res, home, dest = self._run_links(tmp, cargo_home="opt/keystone-cargo")
            self.assertEqual(self._links(dest), {tool: str(home / tool) for tool in self.TOOLS})
            self.assertTrue(self._links(dest)["cargo"].endswith("/opt/keystone-cargo/bin/cargo"))
            # A tool rustup did not install gets no link that leads nowhere.
            res, home, dest = self._run_links(tmp, have=("cargo", "rustc"))
            self.assertEqual(self._links(dest), {"cargo": str(home / "cargo"), "rustc": str(home / "rustc")})
            res, home, dest = self._run_links(tmp, have=())
            self.assertEqual((res.returncode, list(dest.iterdir())), (0, []))

    def test_f5_a_program_of_that_name_that_is_there_already_is_left_alone(self) -> None:
        def theirs(sandbox: Path, dest: Path) -> None:
            (dest / "cargo").write_text("#!/bin/sh\necho theirs\n", encoding="utf-8")  # a program
            (dest / "cargo").chmod(0o755)
            other = sandbox / "opt/rust/bin"
            other.mkdir(parents=True)
            (other / "rustc").write_text("#!/bin/sh\n", encoding="utf-8")
            (other / "rustc").chmod(0o755)
            (dest / "rustc").symlink_to(other / "rustc")  # a link to another toolchain that works
            (dest / "rustup").symlink_to(sandbox / "gone/rustup")  # a link that leads nowhere

        with tempfile.TemporaryDirectory() as td:
            res, home, dest = self._run_links(Path(td), before=theirs)
            self.assertEqual((res.returncode, res.stderr), (0, ""))
            self.assertFalse((dest / "cargo").is_symlink())
            self.assertEqual((dest / "cargo").read_text(encoding="utf-8"), "#!/bin/sh\necho theirs\n")
            links = self._links(dest)
            self.assertTrue(links["rustc"].endswith("/opt/rust/bin/rustc"), links)
            self.assertEqual(links["rustup"], str(home / "rustup"), "the link that led nowhere is replaced")

            def ours(sandbox: Path, dest: Path) -> None:  # the links of an earlier run
                for tool in self.TOOLS:
                    (dest / tool).symlink_to(sandbox / "root/.cargo/bin" / tool)

            res, home, dest = self._run_links(Path(td), before=ours)
            self.assertEqual((res.returncode, res.stderr), (0, ""))
            self.assertEqual(self._links(dest), {tool: str(home / tool) for tool in self.TOOLS})

    def test_f5_a_dry_run_names_the_links_and_makes_none(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            res, home, dest = self._run_links(tmp, dry=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(list(dest.iterdir()), [])
            self.assertIn("[DRY-RUN] Link cargo, rustc and rustup from ", res.stdout)
            self.assertIn("/root/.cargo/bin into ", res.stdout)
            # Where the installer does it: when it builds the driver, and when it keeps the loaded one (the units
            # that were installed before this was known get the links at their next run). Not with --skip-nvdriver.
            line = "[DRY-RUN] Link cargo, rustc and rustup from /root/.cargo/bin into /usr/local/bin for the DKMS rebuilds"
            more = (
                "[DRY-RUN] Link cargo, rustc and rustup from /root/.cargo/bin into /usr/bin, where no program of that name is: ",
                "[DRY-RUN] With rustc in /root/.cargo/bin, write /etc/dkms/keystone-nvdriver-build.env and set it as build_environment= of DKMS",
            )
            loaded, fresh = driver_state_args(tmp)
            for args, said in ((fresh, True), ((*fresh, "--reinstall-nvdriver"), True), (loaded, True), ((*loaded, "--reinstall-nvdriver"), True), (("--skip-nvdriver",), False)):
                with self.subTest(args=" ".join(a for a in args if not a.startswith(td))):
                    res, out, err, _ = run_dry(tmp, "debian", *args)
                    self.assertEqual(res.returncode, 0, err)
                    self.assertEqual([out.count(text) for text in (line, *more)], [1 if said else 0] * 3, out)
            for distro, counts in (("ubuntu", [1, 1, 1]), ("arch", [1, 0, 1])):
                res, out, err, _ = run_dry(tmp, distro, *fresh)
                self.assertEqual([out.count(text) for text in (line, *more)], counts, out + err)
        text = script_text()
        build = text.index("  link_rust_tools_for_dkms\n\n  NV_STAGE_DIR=")
        self.assertLess(text.index("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"), build, "after rustup is installed")
        self.assertEqual(text.count("link_rust_tools_for_dkms\n"), 2)
        self.assertIn("  link_rust_tools_for_dkms\n  SKIP_NVDRIVER=1\n", text)


UNAME_STUB = 'case "${1:-}" in -r) echo "$KREL" ;; -m) echo x86_64 ;; *) echo Linux ;; esac\n'
# apt-cache show: known packages are listed, the others end with status 100 as apt does
APT_CACHE_STUB = 'case " $KNOWN " in *" $2 "*) echo "Package: $2"; exit 0 ;; esac\necho "E: No packages found" >&2\nexit 100\n'


class KernelHeaderPackageTests(unittest.TestCase):
    DEBIAN = "6.12.48+deb13-amd64"
    UBUNTU = "6.8.0-45-generic"

    def _install_line(self, tmp: Path, distro: str, krel: str, known: str | None) -> tuple[str, str]:
        stubs = {"uname": UNAME_STUB}
        if known is not None:
            stubs["apt-cache"] = APT_CACHE_STUB
        res, out, err, calls = run_dry(tmp, distro, bindir=make_tool_dir(tmp, stubs), env={"KREL": krel, "KNOWN": known or ""})
        self.assertEqual((res.returncode, calls), (0, ""), err)
        lines = [ln for ln in out.splitlines() if "apt-get install" in ln and "build-essential" in ln]
        self.assertEqual(len(lines), 1, out)
        return lines[0], err

    def test_f4_debian_gets_the_headers_metapackage_so_that_the_next_kernel_brings_its_headers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            line, err = self._install_line(tmp, "debian", self.DEBIAN, f"linux-headers-{self.DEBIAN} linux-headers-amd64")
            self.assertTrue(line.endswith(f" pciutils linux-headers-{self.DEBIAN} linux-headers-amd64"), line)
            self.assertNotIn("WARN", err)
            cloud = "6.12.48+deb13-cloud-amd64"
            line, _ = self._install_line(tmp, "debian", cloud, f"linux-headers-{cloud} linux-headers-cloud-amd64 linux-headers-amd64")
            self.assertTrue(line.endswith(f" pciutils linux-headers-{cloud} linux-headers-cloud-amd64"), line)
            # A kernel with another naming scheme: no metapackage of that name, so none is asked for.
            line, _ = self._install_line(tmp, "debian", self.DEBIAN, f"linux-headers-{self.DEBIAN}")
            self.assertTrue(line.endswith(f" pciutils linux-headers-{self.DEBIAN}"), line)
            # Ubuntu names its kernels differently, and its metapackages are not derived here.
            everything = f"linux-headers-{self.UBUNTU} linux-headers-45-generic linux-headers-generic"
            line, err = self._install_line(tmp, "ubuntu", self.UBUNTU, everything)
            self.assertTrue(line.endswith(f" pciutils linux-headers-{self.UBUNTU}"), line)
            self.assertNotIn("WARN", err)
            # A dry run on a machine without apt asks nothing and says nothing.
            line, err = self._install_line(tmp, "debian", self.DEBIAN, None)
            self.assertTrue(line.endswith(f" pciutils linux-headers-{self.DEBIAN}"), line)
            self.assertNotIn("apt knows no package", err)

    def test_m4_a_running_kernel_without_a_headers_package_is_named_before_apt_fails_on_it(self) -> None:
        warned = (
            f"[WARN] apt knows no package linux-headers-{self.DEBIAN} for the running kernel: "
            "a real run stops here unless 'apt-get update' finds it"
        )
        died = (
            f"DIE apt knows no package linux-headers-{self.DEBIAN} for the running kernel (a newer kernel has replaced it, "
            "or it is no distribution kernel): run 'apt full-upgrade', reboot into the new kernel and re-run"
        )
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Debian's security repository carries the headers of its newest kernel only.
            line, err = self._install_line(tmp, "debian", self.DEBIAN, "linux-headers-6.12.122+deb13-amd64 linux-headers-amd64")
            self.assertIn(warned, err)
            self.assertTrue(line.endswith(f" pciutils linux-headers-{self.DEBIAN} linux-headers-amd64"), line)
            # The real run stops there, after the index was refreshed and before anything is installed.
            body = (
                "DRY_RUN=0\nDISTRO_FAMILY=debian\nsay() { :; }\n"
                'warn() { printf \'WARN %s\\n\' "$*" >> "$LOG"; }\ndie() { printf \'DIE %s\\n\' "$*" >> "$LOG"; exit 1; }\n'
                'run_cmd() { printf \'RUN %s\\n\' "$*" >> "$LOG"; }\n'
                f'uname() {{ echo "{self.DEBIAN}"; }}\napt-cache() {{ return 100; }}\n'
                + extract_function("install_os_packages_apt") + "install_os_packages_apt\n"
            )
            res, log = run_fragment(tmp, body)
            self.assertEqual(res.returncode, 1)
            self.assertEqual(log, ["RUN apt-get update -qq", died])


class ArchUserspaceTests(unittest.TestCase):
    HELD = (
        " is not held: a later 'pacman -Syu' replaces it, and nvidia_rs may have no firmware profile for the new release. "
        "To hold it, add the line 'IgnorePkg = nvidia-utils' to /etc/pacman.conf"
    )

    def test_f6_arch_names_the_installed_release_and_the_line_that_would_hold_it(self) -> None:
        fn = extract_function("warn_arch_userspace_not_held")
        body = (
            'warn() { printf \'WARN %s\\n\' "$*" >> "$LOG"; }\nok() { printf \'OK %s\\n\' "$*" >> "$LOG"; }\n'
            'pacman() { if [ "$*" != "-Q nvidia-utils" ]; then echo "pacman UNEXPECTED $*" >> "$LOG"; return 1; fi; [ -n "$NV" ] || return 1; echo "${NV_PKG:-nvidia-utils} $NV"; }\n'
            'pacman-conf() {\n'
            '  if [ "$*" != "IgnorePkg" ]; then echo "pacman-conf UNEXPECTED $*" >> "$LOG"; return 1; fi\n'
            '  [ "${CONF_RC:-0}" = "0" ] || return "$CONF_RC"\n'
            '  for name in ${IGNORED:-}; do echo "$name"; done\n'
            '}\n'
            + fn + "warn_arch_userspace_not_held\n"
        )
        held = "OK nvidia-utils 620.85.02-2 is held by the IgnorePkg line in /etc/pacman.conf"

        def notice(**env: str) -> list[str]:
            res, log = run_fragment(tmp, body, env=env, tools=("grep",))
            self.assertEqual((res.returncode, res.stderr), (0, ""), env)
            return log

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self.assertEqual(notice(NV="620.85.02-2"), ["WARN nvidia-utils 620.85.02-2" + self.HELD])
            self.assertEqual(notice(NV=""), ["WARN nvidia-utils (version not known)" + self.HELD])  # pacman does not know it
            # The owner has added the line: that is said, and the advice is not repeated.
            self.assertEqual(notice(NV="620.85.02-2", IGNORED="linux nvidia-utils"), [held])
            # Only the whole name counts, and a pacman-conf that fails changes nothing.
            for other in ("nvidia-utils-beta", "lib32-nvidia-utils nvidia-util", "linux"):
                self.assertEqual(notice(NV="620.85.02-2", IGNORED=other), ["WARN nvidia-utils 620.85.02-2" + self.HELD], other)
            self.assertEqual(notice(NV="620.85.02-2", IGNORED="nvidia-utils", CONF_RC="1"), ["WARN nvidia-utils 620.85.02-2" + self.HELD])
            # Another package provides the name: pacman answers with that one, and that one is the package to hold.
            other_line = self.HELD.replace("'IgnorePkg = nvidia-utils'", "'IgnorePkg = nvidia-utils-beta'")
            self.assertNotEqual(other_line, self.HELD)
            self.assertEqual(notice(NV="590.48.01-3", NV_PKG="nvidia-utils-beta"), ["WARN nvidia-utils-beta 590.48.01-3" + other_line])
            self.assertEqual(notice(NV="590.48.01-3", NV_PKG="nvidia-utils-beta", IGNORED="nvidia-utils"), ["WARN nvidia-utils-beta 590.48.01-3" + other_line])
            self.assertEqual(
                notice(NV="590.48.01-3", NV_PKG="nvidia-utils-beta", IGNORED="nvidia-utils-beta"),
                ["OK nvidia-utils-beta 590.48.01-3 is held by the IgnorePkg line in /etc/pacman.conf"],
            )
            # The name is no pattern: a dot in it stands for a dot.
            self.assertTrue(notice(NV="1-1", NV_PKG="nvidia.utils", IGNORED="nvidia-utils")[0].startswith("WARN nvidia.utils 1-1 is not held"))
            # A dry run says what the real run will name and asks pacman nothing more.
            bindir = make_tool_dir(tmp, {"pacman": PACMAN_STUB})
            res, out, err, calls = run_dry(tmp, "arch", bindir=bindir, env={"PACMAN_OWNER": "linux-testkern"})
            self.assertEqual((res.returncode, calls), (0, ""), err)
            self.assertIn("[DRY-RUN] Name the installed nvidia-utils release and the pacman.conf line that would hold it (IgnorePkg = nvidia-utils); pacman.conf is not edited", out)
            self.assertNotIn("is not held", err)
        arch = extract_function("install_os_packages_arch")
        self.assertRegex(arch, r'  if \[ "\$DRY_RUN" != "1" \]; then\n    warn_arch_userspace_not_held\n  else\n')
        # Said, never done: the file is the owner's.
        self.assertNotRegex(script_text(), r"(>|tee|sed)[^\n]*/etc/pacman\.conf")

    def test_f6_the_readme_promises_no_hold_on_arch(self) -> None:
        readme = (INSTALLER_ROOT / "README.md").read_text(encoding="utf-8")
        arch_row = next(ln for ln in readme.splitlines() if ln.startswith("| **#3** | **Arch Linux"))
        self.assertIn("nothing pins or holds it", arch_row)
        self.assertIn("names the `IgnorePkg` line that would hold it without editing `pacman.conf`", arch_row)
        self.assertIn("A later run of the installer leaves an installed `nvidia-utils` alone.", arch_row)
        self.assertNotIn("installs & holds", readme)
        self.assertIn("pinned and held on Debian and Ubuntu; on Arch the repository's `nvidia-utils`, not held", readme)
        debian_row = next(ln for ln in readme.splitlines() if ln.startswith("| **#1 (Best)** | **Debian 13"))
        self.assertIn("(`580.178.04`)", debian_row)
        self.assertNotIn("620.85.02", debian_row, "apt pins one release, and it is not that one")
        self.assertIn("sudo keystone-config-ctl net-status", readme)
        self.assertNotIn("* `keystone-config-ctl net-status`", readme)
        self.assertIn("/etc/dkms/framework.conf.d/keystone-nvdriver.conf", readme)
        self.assertIn("links `cargo`, `rustc` and `rustup` into `/usr/local/bin` and `/usr/bin` (on Arch only the former)", readme)
        self.assertIn("on Debian also the headers metapackage", readme)


class ClosingLinesTests(unittest.TestCase):
    PENDING = (
        "WARN The AI models were not checked or downloaded in this run: the GPU containers did not start. Once the GPUs are "
        "usable (after a reboot, as a rule), download what is missing from tty1 [6.Models] or run this installer again."
    )

    def _closing(self, tmp: Path, **env: str) -> list[str]:
        text = script_text()
        block = text[text.index('say "Installation Complete!"\n') : text.index("# Read-only: the installer never touches the network itself")]
        # Fail closed: nothing but the installer's own output lines and the conditions around them.
        for line in block.splitlines():
            self.assertRegex(line, r'^\s*(say |ok |warn |if |elif |else$|fi$|case |esac$|\*"|#|$)', line)
        stubs = (
            'CONTROLLER_IP="${CONTROLLER_IP:-}"\nINITIAL_PIN="${INITIAL_PIN:-}"\nSTACK_STATE="${STACK_STATE:-running}"\n'
            'WAS_RUNNING="${WAS_RUNNING:-0}"\nWAS_INSTALLED="${WAS_INSTALLED:-0}"\n'
            'say() { printf \'SAY %s\\n\' "$*" >> "$LOG"; }\nok() { printf \'OK %s\\n\' "$*" >> "$LOG"; }\nwarn() { printf \'WARN %s\\n\' "$*" >> "$LOG"; }\n'
        )
        res, log = run_fragment(tmp, stubs + block, env=env)
        self.assertEqual((res.returncode, res.stderr), (0, ""))
        return log

    def test_f3_models_that_were_not_downloaded_are_named_again_in_the_last_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            log = self._closing(tmp, MODELS_PENDING="1", STACK_STATE="installed but NOT started")
            self.assertEqual(log[-1], self.PENDING)
            self.assertTrue(log[-2].startswith("WARN The AI stack is installed but NOT started."), log)
            for env in ({"MODELS_PENDING": "0"}, {}):  # {}: a fragment of the script that starts behind Phase 5
                self.assertFalse([ln for ln in self._closing(tmp, **env) if "downloaded" in ln])
        text = script_text()
        # They may be there from the bundle or from an earlier run: the line does not say that they are missing.
        self.assertNotIn("NOT downloaded", text)
        self.assertLess(text.index('if [ "${MODELS_PENDING:-0}" = "1" ]; then'), text.index("net-status --line"), "the network line stays the last one")

    def test_m3_the_first_install_does_not_promise_a_network_change_that_the_last_line_withdraws(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = self._closing(Path(td))
        self.assertEqual(
            log[-1],
            "OK Plug in a keyboard + monitor to configure Protect IP, AI Models, and optional PIN directly on tty1; "
            "the last line says what tty1 can do about the network.",
        )
        self.assertNotIn("configure Network,", script_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
