#!/usr/bin/env python3
"""Comprehensive stdlib-unittest verification suite for Keystone AI Appliance Installer & tty1 TUI.

Runs with zero external test dependencies (`python3 tests/test_appliance_installer.py -v`)
and is also 100% compatible with `pytest`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# build-bundle.sh ships files/ whole: neither this process (imports below, load_module_from_path)
# nor the Python children it starts may leave __pycache__ behind in the source tree.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

# The tree this file sits in, so a copy of the installer tests itself and not the original.
INSTALLER_ROOT = Path(os.environ.get("KEYSTONE_INSTALLER_ROOT") or Path(__file__).resolve().parents[1])
FILES_ROOT = INSTALLER_ROOT / "files"
LIB_DIR = FILES_ROOT / "lib"
BIN_DIR = FILES_ROOT / "bin"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import keystone_config_lib as cfg_lib  # noqa: E402

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def make_sandbox_paths(tmp_path: Path) -> cfg_lib.AppliancePaths:
    kdir = tmp_path / "opt/keystone"
    kdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FILES_ROOT / "compose/config.default.yaml", kdir / "config.default.yaml")
    shutil.copy2(FILES_ROOT / "compose/config.default.yaml", kdir / "config.yaml")
    (kdir / "state/aiport").mkdir(parents=True, exist_ok=True)
    state_json = tmp_path / "etc/keystone-appliance/appliance.json"
    root_prefix = tmp_path / "rootfs"
    root_prefix.mkdir(parents=True, exist_ok=True)
    paths = cfg_lib.AppliancePaths(keystone_dir=kdir, appliance_state_path=state_json, root_prefix=root_prefix)
    cfg_lib.ensure_initial_env(paths)
    return paths


class ApplianceInstallerTestSuite(unittest.TestCase):
    def test_01_shell_and_python_syntax(self) -> None:
        for sh in (
            INSTALLER_ROOT / "install-appliance.sh",
            INSTALLER_ROOT / "build-bundle.sh",
            INSTALLER_ROOT / "build-unattended-usb.sh",
            FILES_ROOT / "unattended/keystone-firstboot-install.sh",
        ):
            res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"bash -n failed for {sh}: {res.stderr}")
        for posix_sh in (
            FILES_ROOT / "unattended/early-net.sh",
            FILES_ROOT / "unattended/early-disk.sh",
            FILES_ROOT / "unattended/late-install.sh",
        ):
            res = subprocess.run(["sh", "-n", str(posix_sh)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"sh -n failed for {posix_sh}: {res.stderr}")

        py_files = [
            LIB_DIR / "keystone_config_lib.py",
            LIB_DIR / "keystone_network_lib.py",
            LIB_DIR / "interview_report_lib.py",
            LIB_DIR / "mediamtx_hub_lib.py",
            LIB_DIR / "web_console_lib.py",
            BIN_DIR / "keystone-config-ctl.py",
            BIN_DIR / "gpu-autoconfig.py",
            BIN_DIR / "prefetch-models.py",
            BIN_DIR / "vram-warmup.py",
            BIN_DIR / "keystone-tty1-console.py",
            BIN_DIR / "keystone-powerbtn.py",
            BIN_DIR / "keystone-interview-portal.py",
            BIN_DIR / "keystone-interview-ctl.py",
            FILES_ROOT / "sbin/nvdriver-extract-gsp-boot-ucode",
            FILES_ROOT / "gpu_all/sitecustomize.py",
        ]
        self.assertEqual(
            sorted(p.name for p in py_files if p.parent == BIN_DIR),
            sorted(p.name for p in BIN_DIR.glob("*.py")),
            "every script the installer deploys from files/bin must be syntax-checked",
        )
        with tempfile.TemporaryDirectory() as td:
            # py_compile always writes its result; the prefix sends it to the temp dir instead of files/*/__pycache__
            res = subprocess.run(
                [sys.executable, "-m", "py_compile", *[str(p) for p in py_files]],
                capture_output=True,
                text=True,
                env={**os.environ, "PYTHONPYCACHEPREFIX": td},
            )
        self.assertEqual(res.returncode, 0, f"py_compile failed: {res.stderr}")

    def test_02_compose_uses_cdi_runtime_and_no_hardcoded_home_paths(self) -> None:
        for cf in ("docker-compose.cuda.yml", "docker-compose.whisper.yml", "docker-compose.ollama.yml", "docker-compose.aiport.yml"):
            txt = (FILES_ROOT / "compose" / cf).read_text(encoding="utf-8")
            active_lines = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
            self.assertIn("runtime: nvidia", active_lines, f"{cf} must use CDI runtime: nvidia")
            self.assertNotIn("gpus:", active_lines, f"{cf} must never use legacy gpus: all")

        forbidden_home = "/" + "home/" + "pi"
        for p in FILES_ROOT.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".yml", ".yaml", ".service", ".sh"}:
                txt = p.read_text(encoding="utf-8", errors="ignore")
                self.assertNotIn(forbidden_home, txt, f"Found hardcoded home path inside {p}")

        site_txt = (FILES_ROOT / "gpu_all/sitecustomize.py").read_text(encoding="utf-8")
        self.assertIn("_has_nvidia_device_node", site_txt)
        self.assertNotIn('os.path.exists("/dev/nvidia0")', site_txt)

    def test_03_settings_roundtrip_across_all_tabs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            paths = make_sandbox_paths(tmp_path)
            s = cfg_lib.load_all_settings(paths)
            s.controller_ip = "192.168.50.1"
            s.advertise_ip = "192.168.50.25"
            s.trusted_peers = "192.168.50.2, 10.10.0.0/24"
            s.controller_api_key = "secret-protect-key"
            s.device_enabled = True
            s.aiport_enabled = True
            s.aiport_restream_tls = True
            s.system_hostname = "nvr-ai-box"
            s.network_iface = "enp3s0"
            s.network_mode = "static"
            s.static_ip_cidr = "192.168.50.25/24"
            s.static_gateway = "192.168.50.1"
            s.static_dns = "1.1.1.1, 9.9.9.9"
            s.web_lan_enabled = True
            s.detector_variant = "yolox_x"
            s.detect_fps = 3.0
            s.confidence_threshold = 0.60
            s.package_quantization = "x_fp16"
            s.face_detector = "scrfd_10g"
            s.face_det_size = 1024
            s.vehicles_spec = "ABC1234=Alice White Sedan; TRK909=Delivery Truck"
            s.stt_profile = "openai_turbo"
            s.stt_language = "yue"
            s.whisper_compute_type = "float16"
            s.vision_provider = "ollama"
            s.vision_model = "qwen3.5:9b"
            s.clip_quantization = "fp16"
            s.retroactive_processing = True
            s.search_language = "fr"
            s.powerbtn_hold_seconds = 1.5
            s.setup_completed = True

            cfg_lib.save_all_settings(paths, s)
            # A sandbox root and no runner: nothing is executed, so the network cannot change and must not claim to.
            np_dir = paths.root_prefix / "etc/netplan"
            np_dir.mkdir(parents=True, exist_ok=True)
            (np_dir / "01-netcfg.yaml").write_text("network:\n  version: 2\n", encoding="utf-8")
            before = sorted(p for p in tmp_path.rglob("*"))
            with mock.patch.object(subprocess, "run", side_effect=AssertionError("a command was run")), \
                 mock.patch.object(subprocess, "Popen", side_effect=AssertionError("a command was started")):
                report = cfg_lib.apply_host_network_and_firewall(paths, s)
            self.assertIn(report.network.status, ("refused", "unchanged"))
            self.assertTrue(report.network.headline.startswith(("NETWORK NOT CHANGED: ", "NETWORK UNCHANGED: ")))
            appeared = {str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*")} - {str(p.relative_to(tmp_path)) for p in before}
            self.assertEqual(appeared, {"rootfs/etc/hostname"})  # no network file, backup or journal

            loaded = cfg_lib.load_all_settings(paths)
            self.assertEqual(loaded.controller_ip, "192.168.50.1")
            self.assertEqual(loaded.advertise_ip, "192.168.50.25")
            self.assertEqual(loaded.detector_variant, "yolox_x")
            self.assertEqual(loaded.detect_fps, 3.0)
            self.assertEqual(loaded.stt_profile, "openai_turbo")
            self.assertEqual(loaded.stt_language, "yue")
            self.assertEqual(loaded.vision_provider, "ollama")
            self.assertEqual(loaded.vision_model, "qwen3.5:9b")
            self.assertTrue(loaded.web_lan_enabled)
            self.assertEqual(loaded.search_language, "fr")
            self.assertIn("ABC1234=Alice White Sedan", loaded.vehicles_spec)
            self.assertIn("TRK909=Delivery Truck", loaded.vehicles_spec)
            self.assertEqual(loaded.powerbtn_hold_seconds, 1.5)
            self.assertTrue(loaded.setup_completed)

            yml = cfg_lib.YamlConfigEditor(paths.config_path)
            self.assertTrue(yml.get_search_translation_enabled())

    def test_04_validation_catches_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = make_sandbox_paths(Path(td))
            s = cfg_lib.load_all_settings(paths)
            s.controller_ip = "999.1.1.1"
            s.network_mode = "static"
            s.network_iface = "eth0"
            s.static_ip_cidr = "192.168.1.50"
            s.static_gateway = "bad-gw"
            s.vehicles_spec = "MISSING_EQUALS"
            errs = cfg_lib.validate_settings(s)
            self.assertGreaterEqual(len(errs), 4)

    def test_05_pbkdf2_admin_pin_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = make_sandbox_paths(Path(td))
            meta = cfg_lib.load_appliance_meta(paths)
            self.assertTrue(cfg_lib.verify_admin_pin(meta, ""))

            with self.assertRaises(ValueError):
                cfg_lib.set_admin_pin(meta, "12")
            with self.assertRaises(ValueError):
                cfg_lib.set_admin_pin(meta, "12ab")

            cfg_lib.set_admin_pin(meta, "258099")
            cfg_lib.save_appliance_meta(paths, meta)

            reloaded = cfg_lib.load_appliance_meta(paths)
            self.assertTrue(reloaded.pin_enabled)
            self.assertTrue(cfg_lib.verify_admin_pin(reloaded, "258099"))
            self.assertFalse(cfg_lib.verify_admin_pin(reloaded, "000000"))

            cfg_lib.clear_admin_pin(reloaded)
            cfg_lib.save_appliance_meta(paths, reloaded)
            self.assertFalse(cfg_lib.load_appliance_meta(paths).pin_enabled)

    def test_06_identity_backup_restore_and_factory_reset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            paths = make_sandbox_paths(tmp_path)
            (paths.state_dir / "device.crt").write_text("CERT-AIKEY", encoding="utf-8")
            (paths.state_dir / "device.key").write_text("KEY-AIKEY", encoding="utf-8")
            (paths.state_dir / "device-state.json").write_text('{"adopted": true}', encoding="utf-8")
            (paths.state_dir / "aiport/device.crt").write_text("CERT-AIPORT", encoding="utf-8")

            arc = tmp_path / "usb/keystone-identity-test-20261223.tar.zst"
            members = cfg_lib.create_identity_archive(paths, arc)
            self.assertIn("state/device.crt", members)
            self.assertIn("state/aiport/device.crt", members)

            rollback = cfg_lib.factory_reset_adoption_identity(paths)
            self.assertIsNotNone(rollback)
            self.assertTrue(rollback.is_file())
            self.assertFalse((paths.state_dir / "device.crt").exists())
            self.assertFalse((paths.state_dir / "aiport/device.crt").exists())

            restored = cfg_lib.restore_identity_archive(paths, arc)
            self.assertIn("state/device.crt", restored)
            self.assertEqual((paths.state_dir / "device.crt").read_text(encoding="utf-8"), "CERT-AIKEY")
            self.assertEqual((paths.state_dir / "aiport/device.crt").read_text(encoding="utf-8"), "CERT-AIPORT")

    def test_07_gpu_autoconfig_selection_and_live_dry_run(self) -> None:
        ga = load_module_from_path("gpu_autoconfig_mod", BIN_DIR / "gpu-autoconfig.py")
        gpus = [
            {"index": 0, "name": "RTX 5070", "uuid": "GPU-5070", "vram_mib": 12227.0, "width_cur": 16, "width_max": 16, "bus_id": "01:00.0"},
            {"index": 1, "name": "RTX 4060", "uuid": "GPU-4060", "vram_mib": 8188.0, "width_cur": 4, "width_max": 8, "bus_id": "04:00.0"},
        ]
        mode, ks_g, ol_g = ga.choose_gpu_assignment(gpus)
        self.assertEqual(mode, "dual-gpu-dedicated")
        self.assertEqual(ks_g["uuid"], "GPU-4060")
        self.assertEqual(ol_g["uuid"], "GPU-5070")

        mode1, ks1, ol1 = ga.choose_gpu_assignment([gpus[1]])
        self.assertEqual(mode1, "single-gpu-shared")
        self.assertEqual(ks1["uuid"], "GPU-4060")
        self.assertEqual(ol1["uuid"], "GPU-4060")

        res = subprocess.run([sys.executable, str(BIN_DIR / "gpu-autoconfig.py"), "--dry-run"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0)
        if res.stdout.strip().startswith("{"):
            live = json.loads(res.stdout)
            self.assertGreaterEqual(live["gpuCount"], 1)

    def test_08_tty1_renders_exact_viewport_dimensions_4_3_and_16_9(self) -> None:
        tui = load_module_from_path("keystone_tty1_mod", BIN_DIR / "keystone-tty1-console.py")
        with tempfile.TemporaryDirectory() as td:
            paths = make_sandbox_paths(Path(td))
            ctl = tui.ConfigTuiController(paths)
            ctl.reload_from_disk()
            sampler = tui.CpuSampler()
            snap = tui.gather_snapshot(sampler)

            for cols, rows in ((80, 25), (100, 37), (120, 34), (175, 45)):
                for step in range(4):
                    ctl.wizard_step = step
                    frame = tui.render_wizard_frame(cols, rows, ctl)
                    self.assertEqual(len(frame), rows)
                    for ln in frame:
                        self.assertEqual(len(strip_ansi(ln)), cols)

                for tab in range(len(tui.CONFIG_TABS)):
                    ctl.tab_idx = tab
                    frame = tui.render_config_frame(cols, rows, ctl)
                    self.assertEqual(len(frame), rows)
                    for ln in frame:
                        self.assertEqual(len(strip_ansi(ln)), cols)

                m_frame = tui.render_monitor_frame(
                    cols, rows, sampler.short_name, sampler.threads, snap, 0, 3, None, None, None, "", True
                )
                self.assertEqual(len(m_frame), rows)
                for ln in m_frame:
                    self.assertEqual(len(strip_ansi(ln)), cols)

    def test_09_tty1_interactive_editing_and_wizard_presets(self) -> None:
        tui = load_module_from_path("keystone_tty1_mod2", BIN_DIR / "keystone-tty1-console.py")
        with tempfile.TemporaryDirectory() as td:
            paths = make_sandbox_paths(Path(td))
            ctl = tui.ConfigTuiController(paths)
            ctl.reload_from_disk()

            ctl.apply_wizard_preset("lean_8gb")
            self.assertEqual(ctl.draft.vision_provider, "disabled")
            self.assertEqual(ctl.draft.stt_profile, "openai_turbo")

            ctl.apply_wizard_preset("max_vlm")
            self.assertEqual(ctl.draft.vision_provider, "ollama")
            self.assertEqual(ctl.draft.vision_model, "qwen3.5:9b")
            self.assertEqual(ctl.draft.stt_profile, "openai_large_v3")

            ip_field = ctl.fields_for_tab(0)[0]
            self.assertFalse(tui.toggle_or_begin_edit(ctl, ip_field))
            self.assertIsNotNone(ctl.edit_field)
            ctl.edit_buf = "192.168.88.1"
            tui.commit_inline_edit(ctl)
            self.assertEqual(ctl.draft.controller_ip, "192.168.88.1")
            self.assertTrue(ctl.dirty)

    def test_10_installer_dry_run_across_debian_ubuntu_arch(self) -> None:
        cases = (
            ('ID=debian\nVERSION_ID="13"\nVERSION_CODENAME=trixie\nPRETTY_NAME="Debian GNU/Linux 13 (trixie)"\n', "family=debian", "apt-get install"),
            ('ID=ubuntu\nID_LIKE=debian\nVERSION_ID="24.04"\nVERSION_CODENAME=noble\nPRETTY_NAME="Ubuntu 24.04.2 LTS"\n', "family=ubuntu", "apt-get install"),
            ('ID=arch\nPRETTY_NAME="Arch Linux"\n', "family=arch", "pacman -S --needed"),
        )
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(shlex.split(td), [td], "the temp dir must survive the unquoted dry-run print")
            for idx, (content, marker, pkg_cmd) in enumerate(cases):
                os_rel = Path(td) / f"os-release-{idx}"
                os_rel.write_text(content, encoding="utf-8")
                kdir = Path(td) / f"case-{idx}/opt/keystone"
                res = subprocess.run(
                    [
                        "bash",
                        str(INSTALLER_ROOT / "install-appliance.sh"),
                        "--dry-run",
                        "--os-release",
                        str(os_rel),
                        "--install-dir",
                        str(kdir),
                        "--controller-ip",
                        "192.168.10.1",
                        "--pin",
                        "1234",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, f"Dry-run failed: {res.stderr}\n{res.stdout}")
                out = strip_ansi(res.stdout)
                self.assertIn(marker, out)
                self.assertIn("keystone-tty1.service", out)
                self.assertIn("keystone-prefetch-models", out)
                self.assertIn(f"[DRY-RUN] {pkg_cmd} ", out)
                for phase in range(1, 7):
                    self.assertIn(f"Phase {phase}/6", out)
                self.assertIn("Installation Complete", out)
                self.assertNotIn("[ERROR]", strip_ansi(res.stderr))
                self.assertFalse(kdir.exists(), "a dry run must not create the install directory")

                # The installer only prints this command in a dry run. Run it for real against the
                # sandbox, with exactly the printed arguments, so a call the CLI rejects cannot pass.
                ctl_lines = [ln for ln in out.splitlines() if ln.startswith("  [DRY-RUN] keystone-config-ctl ")]
                self.assertEqual(len(ctl_lines), 1, out)
                ctl_args = shlex.split(ctl_lines[0].split("keystone-config-ctl ", 1)[1])
                self.assertIn(str(kdir), ctl_args)
                kdir.mkdir(parents=True)
                shutil.copy2(FILES_ROOT / "compose/config.default.yaml", kdir / "config.default.yaml")
                empty_path = Path(td) / f"case-{idx}/no-host-tools"
                empty_path.mkdir()
                ctl = subprocess.run(
                    [sys.executable, "-B", str(BIN_DIR / "keystone-config-ctl.py"), *ctl_args],
                    capture_output=True,
                    text=True,
                    env={"PATH": str(empty_path), "KEYSTONE_APPLIANCE_STATE": str(Path(td) / f"case-{idx}/etc/appliance.json")},
                )
                self.assertEqual(ctl.returncode, 0, f"keystone-config-ctl rejected the installer's call {ctl_args}: {ctl.stderr}")
                self.assertIn("KEYSTONE_CONTROLLER_IP=192.168.10.1", (kdir / ".env").read_text(encoding="utf-8"))
                self.assertTrue((kdir / "config.yaml").is_file())

    def test_11_build_bundle_creates_valid_checksummed_archive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            out_arc = tmp_path / "keystone-test-bundle.tar.zst"
            res = subprocess.run(
                ["bash", str(INSTALLER_ROOT / "build-bundle.sh"), "--output", str(out_arc)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"build-bundle.sh failed: {res.stderr}\n{res.stdout}")
            self.assertTrue(out_arc.is_file())
            self.assertTrue(Path(f"{out_arc}.sha256").is_file())

            # The checksum must verify where the two files end up (USB stick, new computer). They are moved,
            # not copied, so a checksum file that still points at the build location cannot pass.
            moved = tmp_path / "moved-elsewhere"
            moved.mkdir()
            shutil.move(f"{out_arc}.sha256", moved / f"{out_arc.name}.sha256")
            out_arc = Path(shutil.move(out_arc, moved / out_arc.name))
            chk = subprocess.run(["sha256sum", "-c", f"{out_arc.name}.sha256"], cwd=moved, capture_output=True, text=True)
            self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)

            listing = subprocess.run(["tar", "-I", "zstd", "-tf", str(out_arc)], capture_output=True, text=True, check=True).stdout
            self.assertIn("keystone-appliance-installer/install-appliance.sh", listing)
            self.assertIn("keystone-appliance-installer/files/bin/keystone-tty1-console.py", listing)
            self.assertIn("keystone-appliance-installer/files/lib/keystone_network_lib.py", listing)
            self.assertIn("keystone-appliance-installer/files/sounds/shutdown-voice.wav", listing)
            self.assertNotIn("__pycache__", listing)
            self.assertNotIn(".pyc", listing)

    def test_12_live_host_tty8_console_matches_repo_script(self) -> None:
        live_console = Path("/usr/local/bin/keystone-console")
        repo_console = INSTALLER_ROOT.parent / "keystone" / "scripts" / "keystone-console.py"
        tty8_unit_file = Path("/etc/systemd/system/keystone-console.service")
        # These are fixed paths of the development host that runs the tty8 kiosk; no other machine has them.
        missing = [str(p) for p in (live_console, repo_console, tty8_unit_file) if not p.is_file()]
        if missing:
            self.skipTest(f"not the development host with the tty8 kiosk (missing: {', '.join(missing)})")
        self.assertTrue(live_console.is_file())
        self.assertTrue(repo_console.is_file())
        self.assertEqual(live_console.read_bytes(), repo_console.read_bytes(), f"{live_console} is not a copy of {repo_console}")
        # The other installed copies: a changed script that was never installed leaves the old one running.
        for name, script in (
            ("keystone-gpu-autoconfig", "gpu-autoconfig.py"),
            ("keystone-vram-warmup", "vram-warmup.py"),
            ("keystone-powerbtn", "keystone-powerbtn.py"),
        ):
            installed, repo = live_console.parent / name, repo_console.parent / script
            for path in (installed, repo):
                self.assertTrue(path.is_file(), f"{path} is missing")
            self.assertEqual(installed.read_bytes(), repo.read_bytes(), f"{installed} is not a copy of {repo}")
        tty8_unit = tty8_unit_file.read_text(encoding="utf-8")
        self.assertIn("/dev/tty8", tty8_unit)

    def test_13_secondary_aiport_settings_validation_and_reload_lifecycle(self) -> None:
        tui = load_module_from_path("keystone_tty1_aiport2_mod", BIN_DIR / "keystone-tty1-console.py")
        with tempfile.TemporaryDirectory() as td:
            paths = make_sandbox_paths(Path(td))
            shutil.copy2(FILES_ROOT / "compose/docker-compose.aiport.yml", paths.keystone_dir / "docker-compose.aiport.yml")

            # Default settings leave aiport2 off and write zero KEYSTONE_AIPORT* lines to .env
            s = cfg_lib.load_all_settings(paths)
            self.assertFalse(s.aiport2_enabled)
            self.assertEqual(cfg_lib.validate_settings(s, check_network=False), [])
            cfg_lib.save_all_settings(paths, s, check_network=False)
            self.assertNotIn("KEYSTONE_AIPORT2_ENABLED", cfg_lib.read_env_map(paths.env_path))

            # Default reload emits zero docker-compose.aiport.yml calls
            calls: list[list[str]] = []

            def fake_priv(argv: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
                calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, "", "")

            with mock.patch.object(tui, "run_privileged", fake_priv):
                style, msg = tui.execute_appliance_action(paths, "reload")
            self.assertEqual(style, tui.BG_OK)
            self.assertFalse(any("docker-compose.aiport.yml" in " ".join(c) for c in calls), calls)

            # Enabling aiport2 validates dedicated LAN IPv4, collision rules, and subnet containment
            s.aiport2_enabled = True
            s.aiport2_ip = ""
            self.assertTrue(any("2nd Virtual AI Port" in e for e in cfg_lib.validate_settings(s, check_network=False)))
            s.aiport2_ip = s.controller_ip
            self.assertTrue(any("must differ from the UniFi Protect" in e for e in cfg_lib.validate_settings(s, check_network=False)))
            s.advertise_ip = "192.0.2.50"
            s.aiport2_ip = "192.0.2.50"
            self.assertTrue(any("must differ from the primary Appliance" in e for e in cfg_lib.validate_settings(s, check_network=False)))
            s.aiport2_ip = "192.0.2.61"
            s.aiport2_subnet = "198.51.100.0/24"
            self.assertTrue(any("not inside subnet" in e for e in cfg_lib.validate_settings(s, check_network=False)))

            # 1) Same-GPU default (auto mode) runs AI Port #2 in-process (KEYSTONE_AIPORT2_INPROC=true, 0 duplicate model VRAM)
            s.aiport2_subnet = "192.0.2.0/24"
            s.aiport2_gateway = "192.0.2.1"
            s.aiport2_parent_iface = "eth0"
            s.aiport2_hostname = "keystone-aiport-2"
            s.gpu_pin_mode = "auto"
            self.assertEqual(cfg_lib.validate_settings(s, check_network=False), [])
            cfg_lib.save_all_settings(paths, s, check_network=False)
            self.assertEqual(cfg_lib.read_env_map(paths.env_path).get("KEYSTONE_AIPORT2_INPROC"), "true")
            calls.clear()
            with mock.patch.object(tui, "run_privileged", fake_priv):
                style, _msg = tui.execute_appliance_action(paths, "reload")
            self.assertEqual(style, tui.BG_OK)
            self.assertFalse(any("docker-compose.aiport.yml up" in " ".join(c) for c in calls), calls)

            site_mod = load_module_from_path("keystone_sitecustomize_inproc_test", FILES_ROOT / "gpu_all/sitecustomize.py")
            with mock.patch.dict(
                os.environ,
                {
                    "KEYSTONE_AIPORT2_ENABLED": "true",
                    "KEYSTONE_AIPORT2_INPROC": "true",
                    "KEYSTONE_AIPORT_IP": "192.0.2.61",
                    "KEYSTONE_AIPORT_HOSTNAME": "keystone-aiport-2",
                    "KEYSTONE_INPROC_AIPORTS": "192.0.2.62=keystone-aiport-3",
                },
                clear=False,
            ):
                self.assertEqual(
                    site_mod._parse_inproc_aiport_specs(),
                    [(2, "192.0.2.61", "keystone-aiport-2"), (3, "192.0.2.62", "keystone-aiport-3")],
                )

            # 2) Separate physical GPU pin (manual mode, aiport2_gpu_uuid != keystone_gpu_uuid) sets KEYSTONE_AIPORT2_INPROC=false
            s.gpu_pin_mode = "manual"
            s.keystone_gpu_uuid = "GPU-00000000-0000-0000-0000-000000000001"
            s.aiport2_gpu_uuid = "GPU-00000000-0000-0000-0000-000000000002"
            self.assertEqual(cfg_lib.validate_settings(s, check_network=False), [])
            cfg_lib.save_all_settings(paths, s, check_network=False)
            self.assertEqual(cfg_lib.read_env_map(paths.env_path).get("KEYSTONE_AIPORT2_INPROC"), "false")

            reloaded = cfg_lib.load_all_settings(paths)
            self.assertTrue(reloaded.aiport2_enabled)
            self.assertEqual(reloaded.aiport2_ip, "192.0.2.61")
            self.assertEqual(reloaded.aiport2_parent_iface, "eth0")
            self.assertEqual(reloaded.aiport2_subnet, "192.0.2.0/24")
            self.assertEqual(reloaded.aiport2_gateway, "192.0.2.1")
            self.assertEqual(reloaded.aiport2_gpu_uuid, "GPU-00000000-0000-0000-0000-000000000002")

            calls.clear()
            with mock.patch.object(tui, "run_privileged", fake_priv):
                style, _msg = tui.execute_appliance_action(paths, "reload")
            self.assertEqual(style, tui.BG_OK)
            self.assertTrue(any("state-aiport-2" in " ".join(c) for c in calls), calls)
            self.assertTrue(any("docker-compose.aiport.yml up -d --force-recreate" in " ".join(c) for c in calls), calls)

            # Toggling aiport2 off writes KEYSTONE_AIPORT2_ENABLED=false and runs `down` on reload
            reloaded.aiport2_enabled = False
            cfg_lib.save_all_settings(paths, reloaded, check_network=False)
            self.assertEqual(cfg_lib.read_env_map(paths.env_path).get("KEYSTONE_AIPORT2_ENABLED"), "false")
            calls.clear()
            with mock.patch.object(tui, "run_privileged", fake_priv):
                style, _msg = tui.execute_appliance_action(paths, "reload")
            self.assertEqual(style, tui.BG_OK)
            self.assertTrue(any("docker-compose.aiport.yml down" in " ".join(c) for c in calls), calls)

    def test_14_multi_aiport_telemetry_aggregation_on_tty1_and_tty8(self) -> None:
        tui = load_module_from_path("keystone_tty1_merge_mod", BIN_DIR / "keystone-tty1-console.py")
        primary = {
            "advertiseIp": "192.0.2.50",
            "control": {"connected": True, "consoleName": "NVR", "protectVersion": "7.4.119"},
            "searchDb": {"state": "connected"},
            "aiport": {
                "enabled": True,
                "connected": True,
                "totalSmartEvents": 12,
                "pairedCameras": [{"name": "FrontDoor", "framesAnalyzed": 500, "framesDropped": 0}],
                "packageDetection": {"scansRun": 40, "totalPackages": 2},
                "audioVad": {"framesInferred": 100},
                "audioClassifier": {"windowsInferred": 25},
            },
            "lpr": {"framesScanned": 30, "platesRecognized": 3},
            "faces": {"eventsScanned": 10, "facesMatched": 4},
            "inference": {"aiport:dfine_x": {"provider": "CUDAExecutionProvider", "runs": 1000, "failures": 0}},
        }
        port2_waiting = {
            "aiport": {
                "enabled": True,
                "connected": False,
                "totalSmartEvents": 5,
                "pairedCameras": [{"name": "Backyard", "framesAnalyzed": 250, "framesDropped": 0}],
                "packageDetection": {"scansRun": 15, "totalPackages": 1},
                "audioVad": {"framesInferred": 60},
                "audioClassifier": {"windowsInferred": 10},
            },
            "lpr": {"framesScanned": 20, "platesRecognized": 1},
            "faces": {"eventsScanned": 6, "facesMatched": 2},
            "inference": {"aiport:dfine_x": {"provider": "CUDAExecutionProvider", "runs": 400, "failures": 0}},
        }

        merged = tui.merge_extra_aiports(primary, [port2_waiting])
        assert merged is not None
        self.assertEqual(merged["aiport"]["_portTotal"], 2)
        self.assertEqual(merged["aiport"]["_portConnected"], 1)
        self.assertEqual(merged["aiport"]["totalSmartEvents"], 17)
        self.assertEqual([c["name"] for c in merged["aiport"]["pairedCameras"]], ["FrontDoor", "[P2] Backyard"])
        self.assertEqual(merged["aiport"]["packageDetection"]["scansRun"], 55)
        self.assertEqual(merged["lpr"]["platesRecognized"], 4)
        self.assertEqual(merged["faces"]["facesMatched"], 6)
        self.assertEqual(merged["inference"]["aiport:dfine_x"]["runs"], 1400)

        snap = tui.TelemetrySnapshot(
            cpu_pct=4.0, max_core_pct=10.0, temps={}, mem_used=4.0, mem_total=32.0, uptime_s=3600.0,
            load=(0.2, 0.2, 0.2), gpus=[], gpu_procs={}, ks=merged, ollama_tags=None, ollama_ps=None,
            pg_up=True, whisper_up=True, models=[], driver_badge="nvidia_rs",
        )
        wide_h2 = strip_ansi(tui.render_monitor_frame(140, 34, "CPU", 16, snap, 0, 0, None, None, None, "", False)[1])
        narrow_h2 = strip_ansi(tui.render_monitor_frame(80, 25, "CPU", 16, snap, 0, 0, None, None, None, "", False)[1])
        self.assertIn("AI-Port[1/2 ADPT]", wide_h2)
        self.assertIn("P[1/2]", narrow_h2)

        port2_connected = json.loads(json.dumps(port2_waiting))
        port2_connected["aiport"]["connected"] = True
        snap.ks = tui.merge_extra_aiports(primary, [port2_connected])
        wide_ok = strip_ansi(tui.render_monitor_frame(140, 34, "CPU", 16, snap, 0, 0, None, None, None, "", False)[1])
        self.assertIn("AI-Port[2/2 OK]", wide_ok)

        overlay_tty8 = INSTALLER_ROOT.parent / "host-overlay" / "scripts" / "keystone-console.py"
        if overlay_tty8.is_file():
            tty8 = load_module_from_path("keystone_tty8_merge_mod", overlay_tty8)
            m8 = tty8.merge_extra_aiports(primary, [port2_waiting])
            assert m8 is not None
            self.assertEqual(m8["aiport"]["_portTotal"], 2)
            self.assertEqual(m8["aiport"]["_portConnected"], 1)
            self.assertEqual([c["name"] for c in m8["aiport"]["pairedCameras"]], ["FrontDoor", "[P2] Backyard"])

    def test_15_unattended_usb_builder_preseed_and_safety_guards(self) -> None:
        preseed = (FILES_ROOT / "unattended/preseed.cfg").read_text(encoding="utf-8")
        for required in (
            "d-i preseed/early_command string /bin/sh /early-net.sh",
            "d-i partman/early_command string /bin/sh /early-disk.sh",
            "d-i partman/confirm boolean true",
            "d-i partman/confirm_nooverwrite boolean true",
            "d-i preseed/late_command string /bin/sh /cdrom/keystone/late-install.sh",
            "d-i finish-install/reboot_in_progress note",
        ):
            self.assertIn(required, preseed)

        seed = (FILES_ROOT / "unattended/keystone-seed.conf").read_text(encoding="utf-8")
        self.assertIn('KEYSTONE_SEED_HOSTNAME="keystone-ai"', seed)
        self.assertIn('KEYSTONE_SEED_CONTROLLER_IP=""', seed)

        dry = subprocess.run(
            ["bash", str(INSTALLER_ROOT / "build-unattended-usb.sh"), "--dry-run", "--include-local-nvdriver"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("[DRY-RUN] Build zero-touch Debian 13 hybrid ISO", dry.stdout)

    def test_16_nouveau_initramfs_gsp_boot_ucode_and_persistenced_guards(self) -> None:
        preseed = (FILES_ROOT / "unattended/preseed.cfg").read_text(encoding="utf-8")
        self.assertIn("firmware-nvidia-graphics", preseed)

        late = (FILES_ROOT / "unattended/late-install.sh").read_text(encoding="utf-8")
        self.assertIn("keystone-blacklist-nouveau.conf", late)
        self.assertIn("zz-nvdriver-fbdev.conf", late)
        self.assertIn("nouveau.modeset=0 modprobe.blacklist=nouveau", late)
        self.assertIn("in-target update-grub", late)
        self.assertIn("in-target update-initramfs -u -k all", late)

        firstboot = (FILES_ROOT / "unattended/keystone-firstboot-install.sh").read_text(encoding="utf-8")
        self.assertIn("systemctl --no-block start getty@tty1.service", firstboot)
        self.assertNotIn("\n  systemctl start getty@tty1.service", firstboot)
        self.assertIn(".nouveau-handoff-rebooted", firstboot)

        dropin = (FILES_ROOT / "systemd/nvidia-persistenced-nvdriver.conf").read_text(encoding="utf-8")
        self.assertIn("After=nvdriver-devnodes.service", dropin)
        self.assertIn("Wants=nvdriver-devnodes.service", dropin)
        self.assertIn("ConditionPathExists=/dev/nvidiactl", dropin)

        inst = (INSTALLER_ROOT / "install-appliance.sh").read_text(encoding="utf-8")
        self.assertIn("stage_nvdriver_gsp_boot_firmware", inst)
        self.assertIn("configure_boot_nouveau_blacklist_and_initramfs", inst)
        self.assertIn("43d59d125312df2cfed9231deb1b77a4dd17fa142470a1f9e46e08eff9a046e5", inst)
        self.assertTrue((FILES_ROOT / "sbin/nvdriver-extract-gsp-boot-ucode").is_file())

    def test_17_full_factory_default_reset_for_new_deployment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            paths = make_sandbox_paths(tmp_path)
            etc_dir = paths.appliance_state_path.parent
            etc_dir.mkdir(parents=True, exist_ok=True)
            (paths.root_prefix / "etc").mkdir(parents=True, exist_ok=True)
            (paths.root_prefix / "etc/hostname").write_text("old-customer-nvr\n", encoding="utf-8")

            # Populate full previous-deployment state: adoption certs, API keys, plates, PIN, DB, interview reports,
            # rollback archives, network history, 2nd AI Port state, and 15 cached AI models (which MUST survive).
            s = cfg_lib.load_all_settings(paths)
            s.controller_ip = "10.88.1.1"
            s.advertise_ip = "10.88.1.50"
            s.trusted_peers = "10.88.1.2"
            s.controller_api_key = "old-secret-protect-api-key"
            s.vision_api_key = "old-cloud-vlm-secret"
            s.vehicles_spec = "OLD999=Previous Site CEO Car"
            s.web_lan_enabled = True
            s.setup_completed = True
            s.aiport2_enabled = True
            s.aiport2_ip = "10.88.1.51"
            s.aiport2_parent_iface = "eth0"
            s.aiport2_subnet = "10.88.1.0/24"
            s.aiport2_gateway = "10.88.1.1"
            cfg_lib.save_all_settings(paths, s, check_network=False)

            meta = cfg_lib.load_appliance_meta(paths)
            cfg_lib.set_admin_pin(meta, "7391")
            meta.network_mode = "static"
            meta.network_iface = "eth0"
            meta.static_ip_cidr = "10.88.1.50/24"
            meta.static_gateway = "10.88.1.1"
            cfg_lib.save_appliance_meta(paths, meta)

            old_pg_pw = cfg_lib.read_env_map(paths.env_path)["KEYSTONE_PG_ADMIN_PASSWORD"]

            # Runtime artifacts that must be 100% cleared
            for rel in (
                "state/device.crt",
                "state/device.key",
                "state/device-state.json",
                "state/controller-control.pem",
                "state/aiport/device.key",
                "state/aiport/device-state.json",
                "state/aiport-2/device.key",
                "state/faces/gallery.sqlite3",
                "state/interview/interview_room.sqlite3",
                "state/interview/reports/daily/report.html",
                "state/.vision-auto-enabled",
                "state/.aiport2-ip-alias",
                "state-aiport-2/device.key",
                "pgdata/PG_VERSION",
                "pgdata/base/16384/embeddings",
                "ollama/id_ed25519",
                "ollama/id_ed25519.pub",
            ):
                fp = paths.keystone_dir / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text("old-deployment-data\n", encoding="utf-8")

            # Cached AI models & installer boot markers that MUST be preserved
            for keep_rel in (
                "state/models/yolox/dfine_x.onnx",
                "whisper-cache/models--Systran--faster-whisper-large-v3/model.bin",
                "ollama/models/blobs/sha256-qwen",
            ):
                kp = paths.keystone_dir / keep_rel
                kp.parent.mkdir(parents=True, exist_ok=True)
                kp.write_text("cached-model-weights\n", encoding="utf-8")

            (etc_dir / "identity-rollback").mkdir(parents=True, exist_ok=True)
            (etc_dir / "identity-rollback/pre-reset-identity-old.tar.zst").write_text("old-keys", encoding="utf-8")
            (etc_dir / "network-backup/20260101").mkdir(parents=True, exist_ok=True)
            (etc_dir / "network-backup/20260101/interfaces").write_text("address 10.88.1.50", encoding="utf-8")
            (etc_dir / "network-last-apply.json").write_text("{}", encoding="utf-8")
            (etc_dir / "firewall-synced.json").write_text('{"controller_ip":"10.88.1.1"}', encoding="utf-8")
            (etc_dir / "reconcile-status.json").write_text("{}", encoding="utf-8")
            (etc_dir / "tty1-pin-lock").write_text("5 99999.0\n", encoding="utf-8")
            (etc_dir / "network-backends").write_text("ifupdown\n", encoding="utf-8")
            (etc_dir / ".os-installed").write_text("2026-12-28T00:00:00Z\n", encoding="utf-8")

            # CLI refuses factory-reset without --yes and changes nothing
            ctl_cli = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(BIN_DIR / "keystone-config-ctl.py"),
                    "--keystone-dir",
                    str(paths.keystone_dir),
                    "--state-json",
                    str(paths.appliance_state_path),
                    "factory-reset",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(ctl_cli.returncode, 0)
            self.assertTrue((paths.keystone_dir / "state/device.key").is_file())

            # Execute full factory reset
            report = cfg_lib.factory_reset_full_deployment(paths, stop_services=False, reset_network=False)
            self.assertTrue(report["models_preserved"])
            self.assertEqual(report["rollbacks_removed"], 1)
            self.assertEqual(report["ollama_keys_removed"], 2)

            # Verify zero previous deployment files survive
            for gone_rel in (
                "state/device.crt",
                "state/device.key",
                "state/device-state.json",
                "state/controller-control.pem",
                "state/aiport/device.key",
                "state/aiport-2",
                "state/faces",
                "state/interview/interview_room.sqlite3",
                "state/interview/reports",
                "state/.vision-auto-enabled",
                "state/.aiport2-ip-alias",
                "state-aiport-2/device.key",
                "pgdata/PG_VERSION",
                "pgdata/base",
                "ollama/id_ed25519",
                "ollama/id_ed25519.pub",
            ):
                self.assertFalse((paths.keystone_dir / gone_rel).exists(), f"{gone_rel} survived factory reset")

            # Verify empty runtime directories & preserved 18 GB model caches
            self.assertTrue((paths.keystone_dir / "state/aiport").is_dir())
            self.assertTrue((paths.keystone_dir / "state/interview").is_dir())
            self.assertTrue((paths.keystone_dir / "state/models/yolox/dfine_x.onnx").is_file())
            self.assertTrue((paths.keystone_dir / "whisper-cache/models--Systran--faster-whisper-large-v3/model.bin").is_file())
            self.assertTrue((paths.keystone_dir / "ollama/models/blobs/sha256-qwen").is_file())

            # Verify /etc/keystone-appliance cleanup + preserved system markers
            self.assertEqual(list((etc_dir / "identity-rollback").iterdir()), [])
            self.assertFalse((etc_dir / "network-backup").exists())
            self.assertFalse((etc_dir / "network-last-apply.json").exists())
            self.assertFalse((etc_dir / "firewall-synced.json").exists())
            self.assertFalse((etc_dir / "reconcile-status.json").exists())
            self.assertFalse((etc_dir / "tty1-pin-lock").exists())
            self.assertTrue((etc_dir / "network-backends").is_file())
            self.assertTrue((etc_dir / ".os-installed").is_file())
            self.assertEqual((paths.root_prefix / "etc/hostname").read_text(encoding="utf-8").strip(), "keystone-ai")

            # Verify .env, config.yaml, and appliance.json are completely clean with a brand-new DB password
            fresh_env = cfg_lib.read_env_map(paths.env_path)
            self.assertNotEqual(fresh_env["KEYSTONE_PG_ADMIN_PASSWORD"], old_pg_pw)
            self.assertEqual(len(fresh_env["KEYSTONE_PG_ADMIN_PASSWORD"]), 40)
            self.assertEqual(fresh_env["KEYSTONE_CONTROLLER_IP"], "192.168.1.1")
            for secret_k in (
                "KEYSTONE_CONTROLLER_API_KEY",
                "KEYSTONE_VISION_API_KEY",
                "KEYSTONE_CONTROLLER_TRUSTED_PEERS",
                "KEYSTONE_AIPORT2_ENABLED",
                "KEYSTONE_AIPORT_IP",
            ):
                self.assertNotIn(secret_k, fresh_env)

            fresh_s = cfg_lib.load_all_settings(paths)
            self.assertFalse(fresh_s.setup_completed)
            self.assertFalse(fresh_s.pin_enabled)
            self.assertEqual(fresh_s.vehicles_spec, "")
            self.assertFalse(fresh_s.web_lan_enabled)
            self.assertFalse(fresh_s.aiport2_enabled)
            fresh_meta = cfg_lib.load_appliance_meta(paths)
            self.assertEqual(fresh_meta.pin_hash_hex, "")
            self.assertEqual(fresh_meta.pin_salt_hex, "")
            self.assertEqual(fresh_meta.static_ip_cidr, "")

            # Verify tty1 Configurator button on Tab 7 & Tab 8 and responsive confirmation screen (80x25 & 140x34)
            tui = load_module_from_path("keystone_tty1_factory_test", BIN_DIR / "keystone-tty1-console.py")
            ctl = tui.ConfigTuiController(paths)
            self.assertIn("act_factory_default", [f.key for f in ctl.fields_for_tab(6)])
            self.assertIn("act_factory_default", [f.key for f in ctl.fields_for_tab(7)])
            tui.trigger_field_action(ctl, tui.MenuField("act_factory_default", "Reset", "action"), lambda _m: None)
            self.assertTrue(ctl.confirm_factory_default)
            for cols, rows in ((80, 25), (140, 34)):
                frame = [strip_ansi(ln) for ln in tui.render_config_frame(cols, rows, ctl)]
                self.assertEqual(len(frame), rows)
                self.assertTrue(all(len(ln) == cols for ln in frame))
                self.assertIn("RESET TO FACTORY DEFAULT (NEW DEPLOYMENT)", " ".join(frame))
                self.assertIn("[Y]", frame[-1])
                self.assertIn("Cancel", frame[-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
