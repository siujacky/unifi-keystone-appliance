#!/usr/bin/env python3
"""Regression tests for the second review of keystone_config_lib (findings CL-01..CL-13, S5-03, KP-02).

Standard library only. Nothing here needs root, docker, a network or real hardware: ufw, lsblk, mount and
umount are replaced by stubs, and every file lives in a temporary directory.
"""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_appliance_installer import BIN_DIR, INSTALLER_ROOT, make_sandbox_paths

import keystone_config_lib as cfg_lib

try:
    import yaml  # type: ignore
except ImportError:  # The library treats PyYAML as optional, so the tests do too.
    yaml = None

TURBO_MODEL_ID = "deepdml/faster-whisper-large-v3-turbo-ct2"
UPSTREAM_PEER_NETWORKS = (
    Path(os.environ.get("KEYSTONE_SRC_DIR") or INSTALLER_ROOT.parent / "keystone" / "src")
    / "keystone"
    / "peer_networks.py"
)


def env_of(paths: cfg_lib.AppliancePaths) -> dict[str, str]:
    return cfg_lib.read_env_map(paths.env_path)


def set_env(paths: cfg_lib.AppliancePaths, **updates: str) -> None:
    cfg_lib.update_env_file(paths.env_path, dict(updates))


def write_raw_yaml_value(paths: cfg_lib.AppliancePaths, section: str, key: str, raw: str) -> None:
    """Put `raw` into config.yaml exactly as typed, the way a hand-edited or restored file would hold it."""
    yml = cfg_lib.YamlConfigEditor(paths.config_path)
    yml.set(section, key, "RAWPLACEHOLDER")
    assert yml.text.count("RAWPLACEHOLDER") == 1
    yml.text = yml.text.replace("RAWPLACEHOLDER", raw)
    yml.save()


def load_yaml(paths: cfg_lib.AppliancePaths) -> dict:
    return yaml.safe_load(paths.config_path.read_text(encoding="utf-8"))


class ValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.paths = make_sandbox_paths(Path(self._td.name))
        self.s = cfg_lib.load_all_settings(self.paths)
        self.s.system_hostname = "keystone-ai"  # not the hostname of the machine running the tests
        self.assertEqual(cfg_lib.validate_settings(self.s), [])

    def errors(self, **changes) -> list[str]:
        for name, value in changes.items():
            setattr(self.s, name, value)
        return cfg_lib.validate_settings(self.s)

    # CL-02
    def test_cl02_key_and_port_cannot_both_be_disabled(self) -> None:
        errs = self.errors(device_enabled=False, aiport_enabled=False)
        self.assertEqual(errs, ["Enable at least one of Virtual AI Key or Virtual AI Port"])
        with self.assertRaises(ValueError):
            cfg_lib.save_all_settings(self.paths, self.s)
        self.assertEqual(env_of(self.paths)["KEYSTONE_DEVICE_ENABLED"], "true")

        self.assertEqual(self.errors(device_enabled=True, aiport_enabled=False), [])
        self.assertEqual(self.errors(device_enabled=False, aiport_enabled=True), [])

    def test_api_keys_that_env_cannot_hold_unchanged_are_refused(self) -> None:
        tail = " must not contain spaces, quotes, $ or \\: .env cannot hold them unchanged"
        for bad in ("sk-ab$cd", "ab cd", "ab\tcd", "it's", 'say"so', "back\\slash", "bell\x07", "line\nfeed", "a b", "\x7f"):
            self.assertEqual(self.errors(controller_api_key=bad, vision_api_key=""), ["Protect API key" + tail], repr(bad))
            self.assertEqual(self.errors(controller_api_key="", vision_api_key=bad), ["Vision API key" + tail], repr(bad))
        self.assertEqual(len(self.errors(controller_api_key="a b", vision_api_key="c$d")), 2)
        # Compose and this library read these alike; blanks around a key are dropped by the save.
        for good in ("", "sk-proj_AZaz09.~+/=:@-", "  padded-key  ", "key#1", "a!b%c*d,e;f", "schlüssel"):
            self.assertEqual(self.errors(controller_api_key=good, vision_api_key=good), [], repr(good))
        self.s.controller_api_key, self.s.vision_api_key = "", "sk-ab$cd"
        with self.assertRaises(ValueError):
            cfg_lib.save_all_settings(self.paths, self.s)
        self.assertNotIn("sk-ab", self.paths.env_path.read_text(encoding="utf-8"))
        # What is accepted comes back from .env as it was typed.
        self.s.vision_api_key = "  key#1!%=  "
        cfg_lib.save_all_settings(self.paths, self.s)
        self.assertEqual(env_of(self.paths)["KEYSTONE_VISION_API_KEY"], "key#1!%=")
        self.assertEqual(cfg_lib.load_all_settings(self.paths).vision_api_key, "key#1!%=")

    def test_an_api_key_line_nobody_retyped_is_not_judged_and_stays_as_written(self) -> None:
        # Written by hand, with a comment behind the key or in quotes: read_env_map hands the first over as it is and
        # the second without its quotes, and written again the second would lose them (Compose then expands $cd).
        for raw in (
            {"KEYSTONE_CONTROLLER_API_KEY": "abc123   # made in Protect", "KEYSTONE_VISION_API_KEY": "'sk-ab$cd'  # note"},
            {"KEYSTONE_CONTROLLER_API_KEY": "'sk-ab$cd'", "KEYSTONE_VISION_API_KEY": '"two words"'},
        ):
            text = self.paths.env_path.read_text(encoding="utf-8")
            kept = [ln for ln in text.splitlines(True) if ln.split("=", 1)[0] not in raw]
            self.paths.env_path.write_text("".join(kept) + "".join(f"{k}={v}\n" for k, v in raw.items()), encoding="utf-8")
            s = cfg_lib.load_all_settings(self.paths)
            s.system_hostname = "keystone-ai"
            s.detect_fps = 3.0 if s.detect_fps != 3.0 else 4.0
            self.assertEqual(len(cfg_lib.validate_settings(s)), 2, "without what .env holds, both are judged as if typed")
            self.assertEqual(cfg_lib.validate_settings(s, env=env_of(self.paths)), [])
            cfg_lib.save_all_settings(self.paths, s)
            after = self.paths.env_path.read_text(encoding="utf-8")
            for name, value in raw.items():
                self.assertIn(f"{name}={value}\n", after, "the line is left as it was written")
            self.assertEqual(cfg_lib.load_all_settings(self.paths).detect_fps, s.detect_fps)
        # A key that was retyped is judged, and written when it passes; the other line stays.
        s.controller_api_key = "new key"
        self.assertEqual(len(cfg_lib.validate_settings(s, env=env_of(self.paths))), 1)
        with self.assertRaises(ValueError):
            cfg_lib.save_all_settings(self.paths, s)
        s.controller_api_key = "newkey"
        cfg_lib.save_all_settings(self.paths, s)
        after = self.paths.env_path.read_text(encoding="utf-8")
        self.assertIn("KEYSTONE_CONTROLLER_API_KEY=newkey\n", after)
        self.assertIn('KEYSTONE_VISION_API_KEY="two words"\n', after)

    # CL-03
    def test_cl03_yunet_requires_det_size_640(self) -> None:
        for size in (320, 800, 1024, 1280):
            errs = self.errors(face_detector="yunet", face_det_size=size)
            self.assertEqual(errs, ["YuNet face detector requires Face det_size 640"], size)
        self.assertEqual(self.errors(face_detector="yunet", face_det_size=640), [])
        self.assertEqual(self.errors(face_detector="scrfd_10g", face_det_size=1024), [])

    # CL-07
    def test_cl07_trusted_peers_match_what_keystone_accepts(self) -> None:
        accepted = (
            "192.168.50.2",
            "10.10.0.0/24",
            "10.0.0.5/24",
            "192.168.50.2, 10.10.0.0/24",
            "fd00::1",
            "fd00::/64",
            "::ffff:192.168.1.5",
            "::ffff:192.168.1.0/120",
        )
        for spec in accepted:
            self.assertEqual(self.errors(trusted_peers=spec), [], spec)

        rejected = (
            "0.0.0.0/0",
            "::/0",
            "10.0.0.0/255.0.0.0",
            "fe80::1%eth0",
            "::ffff:10.0.0.0/96",
            "::ffff:1.2.3.4/80",
            "10.0.0.0/33",
            "10.0.0.0/",
            "/24",
            "[fd00::1]/64",
            "protect.lan",
        )
        for tok in rejected:
            errs = self.errors(trusted_peers=f"192.168.50.2, {tok}")
            self.assertEqual(len(errs), 1, tok)
            self.assertIn(f"'{tok}'", errs[0])
            self.assertIn("rusted peer", errs[0])

    def test_cl07_wildcard_peer_is_never_written(self) -> None:
        before_env = self.paths.env_path.read_text(encoding="utf-8")
        before_yaml = self.paths.config_path.read_text(encoding="utf-8")
        self.s.trusted_peers = "0.0.0.0/0"
        with self.assertRaises(ValueError) as ctx:
            cfg_lib.save_all_settings(self.paths, self.s)
        self.assertIn("/0", str(ctx.exception))
        self.assertEqual(self.paths.env_path.read_text(encoding="utf-8"), before_env)
        self.assertEqual(self.paths.config_path.read_text(encoding="utf-8"), before_yaml)

    @unittest.skipUnless(UPSTREAM_PEER_NETWORKS.is_file(), "Keystone source tree not next to the installer")
    def test_cl07_agrees_with_upstream_peer_networks(self) -> None:
        # exec instead of import: importing would write a .pyc into the upstream checkout.
        ns: dict = {"__name__": "upstream_peer_networks"}
        exec(compile(UPSTREAM_PEER_NETWORKS.read_text(encoding="utf-8"), str(UPSTREAM_PEER_NETWORKS), "exec"), ns)

        def upstream_ok(tok: str) -> bool:
            try:
                ns["parse_peer_network"](tok)
                return True
            except ValueError:
                return False

        tokens = (
            "192.168.50.2", "10.10.0.0/24", "10.0.0.5/24", "10.0.0.0/8", "10.0.0.0/32", "10.0.0.0/33",
            "0.0.0.0/0", "0.0.0.0", "10.0.0.0/255.0.0.0", "10.0.0.0/0.0.0.255", "1.2.3", "1.2.3.4/", "/24",
            "fd00::1", "fd00::/64", "fd00::/129", "::/0", "::", "::1", "fe80::1%eth0", "fe80::1%eth0/64",
            "::ffff:192.168.1.5", "::ffff:192.168.1.0/120", "::ffff:10.0.0.0/96", "::ffff:1.2.3.4/80",
            "::ffff:1.2.3.4/97", "::ffff:0.0.0.0/0", "[fd00::1]/64", "[fd00::1]", "[10.0.0.1]",
            "protect.lan", "abc", "dead:beef", "10.0.0.1/024", "10.0.0.1/+24", "10.0.0.1 /24", "١٠.0.0.1",
        )
        for tok in tokens:
            lib_ok = self.errors(trusted_peers=tok) == []
            if lib_ok:
                self.assertTrue(upstream_ok(tok), f"library accepts {tok!r} but Keystone rejects it")
            elif "[" not in tok:  # bracketed IPv6 is the one form the library refuses on purpose
                self.assertFalse(upstream_ok(tok), f"library rejects {tok!r} but Keystone accepts it")

    # CL-10
    def test_cl10_choice_fields_are_validated(self) -> None:
        bad = (
            ("lpr_detector", "yolox_m", "LPR plate detector"),
            ("lpr_ocr_model", "bogus", "LPR OCR model"),
            ("face_recognizer", "arcface", "Face recognizer"),
            ("ffmpeg_hwaccel", "cuda", "FFmpeg hwaccel"),
            ("stt_profile", "whisper", "STT profile"),
            ("gpu_pin_mode", "pinned", "GPU pin mode"),
            ("whisper_compute_type", "int8", "Whisper GPU precision"),
        )
        for name, value, label in bad:
            good = getattr(self.s, name)
            errs = self.errors(**{name: value})
            self.assertEqual(len(errs), 1, name)
            self.assertIn(label, errs[0])
            setattr(self.s, name, good)

    def test_cl10_not_stricter_than_keystone(self) -> None:
        ok = (
            ("lpr_detector", ("yolox_s", "yolox_tiny", "YOLOX-S", " yolox-tiny ", "")),
            ("lpr_ocr_model", ("cct_s_v2", "cct_xs_v2", "CCT-XS-v2", "")),
            ("face_recognizer", cfg_lib.FACE_RECOGNIZERS),
            ("ffmpeg_hwaccel", ("auto", "none", "vaapi", "videotoolbox", " AUTO ", "")),
            ("stt_profile", tuple(k for k, _ in cfg_lib.STT_PROFILES)),
            ("gpu_pin_mode", ("auto", "manual", "Manual", " AUTO ")),
            ("whisper_compute_type", ("auto", "float16", "int8_float16")),
        )
        for name, values in ok:
            good = getattr(self.s, name)
            for value in values:
                self.assertEqual(self.errors(**{name: value}), [], f"{name}={value!r}")
            setattr(self.s, name, good)

    def test_cl10_gpu_pin_mode_is_saved_normalised(self) -> None:
        self.s.gpu_pin_mode = " Manual "
        self.s.keystone_gpu_uuid = "GPU-aaaa"
        self.s.whisper_gpu_uuid = "GPU-bbbb"
        self.s.ollama_gpu_uuid = "GPU-bbbb"
        cfg_lib.save_all_settings(self.paths, self.s)
        env = env_of(self.paths)
        self.assertEqual(env["KEYSTONE_GPU_PIN_MODE"], "manual")
        # The pins are only written in manual mode, so this also proves the normalised value is the one tested.
        self.assertEqual(env["KEYSTONE_VISIBLE_DEVICES"], "GPU-aaaa")
        self.assertEqual(env["WHISPER_VISIBLE_DEVICES"], "GPU-bbbb")
        self.assertEqual(cfg_lib.load_all_settings(self.paths).gpu_pin_mode, "manual")

    def test_cl10_config_ctl_set_refuses_a_value_keystone_aborts_on(self) -> None:
        state_json = self.paths.appliance_state_path
        base_cmd = [
            sys.executable, "-B", str(BIN_DIR / "keystone-config-ctl.py"),
            "--keystone-dir", str(self.paths.keystone_dir), "--state-json", str(state_json),
            "set", "system_hostname=keystone-ai",
        ]
        before = self.paths.config_path.read_text(encoding="utf-8")
        res = subprocess.run([*base_cmd, "ffmpeg_hwaccel=cuda"], capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0, res.stdout)
        self.assertNotIn("Saved settings successfully", res.stdout)
        self.assertIn("FFmpeg hwaccel must be one of", res.stderr)
        self.assertEqual(self.paths.config_path.read_text(encoding="utf-8"), before)

        res = subprocess.run([*base_cmd, "ffmpeg_hwaccel=none"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(cfg_lib.load_all_settings(self.paths).ffmpeg_hwaccel, "none")

    # CL-12
    def test_cl12_dotted_hostname_is_valid(self) -> None:
        label63 = "a" * 63
        for name in ("keystone-ai", "nvr-ai.home.lan", "a", "a.b", "host1.example.org", label63, "a." * 31 + "ab"):
            self.assertEqual(self.errors(system_hostname=name), [], name)
        for name in (
            "",
            "-bad",
            "bad-",
            "a..b",
            "trailing.",
            ".leading",
            "under_score",
            "has space",
            "a" * 64,  # one label over 63
            f"{label63}.a",  # 65 characters in total
            "a.-b",
        ):
            errs = self.errors(system_hostname=name)
            self.assertEqual(errs, [f"Invalid system hostname: '{name}'"], name)

    def test_cl12_host_with_dotted_etc_hostname_can_save(self) -> None:
        etc = self.paths.root_prefix / "etc"
        etc.mkdir(parents=True, exist_ok=True)
        (etc / "hostname").write_text("nvr-ai.home.lan\n", encoding="utf-8")
        s = cfg_lib.load_all_settings(self.paths)
        self.assertEqual(s.system_hostname, "nvr-ai.home.lan")
        self.assertEqual(cfg_lib.validate_settings(s), [])
        cfg_lib.save_all_settings(self.paths, s)  # what `keystone-config-ctl init` does; must not raise

    # KP-02
    def test_kp02_power_button_hold_is_capped_at_two_seconds(self) -> None:
        for value in (0.3, 1.0, 1.5, 2.0):
            self.assertEqual(self.errors(powerbtn_hold_seconds=value), [], value)
        for value in (0.2, 2.01, 2.5, 3.0, 3.5):
            errs = self.errors(powerbtn_hold_seconds=value)
            self.assertEqual(errs, ["Power button hold duration must be between 0.3s and 2.0s"], value)


class DamagedFilesTests(unittest.TestCase):
    """Settings files edited by hand, or put in place by a restore: the tools still start, and say what is wrong."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.paths = make_sandbox_paths(Path(self._td.name))

    def settings(self) -> cfg_lib.ApplianceSettings:
        s = cfg_lib.load_all_settings(self.paths)
        s.system_hostname = "keystone-ai"  # not the hostname of the machine running the tests
        return s

    def test_a_number_of_thousands_of_digits_is_text(self) -> None:
        digits = "7" * 5000  # int() refuses more than 4300 digits unless the limit was changed
        self.assertEqual(cfg_lib._parse_yaml_scalar(digits), digits)
        self.assertEqual(cfg_lib._parse_yaml_scalar("-" + digits), "-" + digits)
        self.assertEqual(cfg_lib._parse_yaml_scalar("7" * 40), int("7" * 40))
        self.assertEqual(cfg_lib._parse_yaml_scalar("-12"), -12)
        # A restored config.yaml with such a value: the console builds its form from load_all_settings at its start.
        yml = cfg_lib.YamlConfigEditor(self.paths.config_path)
        yml.set("aiport", "motion_crops", "RAWPLACEHOLDER1")
        yml.set("faces", "det_size", "RAWPLACEHOLDER2")
        text = yml.text.replace("RAWPLACEHOLDER1", digits).replace("RAWPLACEHOLDER2", "-" + digits)
        self.assertEqual((text.count(digits), text.count("-" + digits)), (2, 1))
        self.paths.config_path.write_text(text, encoding="utf-8")  # not through save(): PyYAML refuses such a number too
        s = self.settings()
        self.assertEqual((s.motion_crops, s.face_det_size), (2, 1024), "no number: the default, as for any other text")
        # float() of the same digits is inf and raises nothing: a fractional setting takes its default as well.
        yml = cfg_lib.YamlConfigEditor(self.paths.config_path)
        yml.set("aiport", "detect_fps", "RAWPLACEHOLDER3")
        yml.set("faces", "min_similarity", "RAWPLACEHOLDER4")
        self.paths.config_path.write_text(
            yml.text.replace("RAWPLACEHOLDER3", digits).replace("RAWPLACEHOLDER4", "nan"), encoding="utf-8"
        )
        s = self.settings()
        self.assertEqual((s.detect_fps, s.face_min_similarity), (2.0, 0.45))
        self.assertEqual(cfg_lib.validate_settings(s, check_network=False), [])
        # A save rewrites both values, so it repairs the file; it is not refused for what it is about to replace.
        cfg_lib.save_all_settings(self.paths, s, check_network=False)
        self.assertNotIn(digits, self.paths.config_path.read_text(encoding="utf-8"))
        yml = cfg_lib.YamlConfigEditor(self.paths.config_path)
        self.assertEqual((yml.get("aiport", "motion_crops"), yml.get("faces", "det_size")), (2, 1024))
        if yaml is not None:
            # Left in a place no save rewrites, the same number is named on one line and nothing is written.
            with self.paths.config_path.open("a", encoding="utf-8") as fh:
                fh.write(f"left_by_hand: {digits}\n")
            env_before = self.paths.env_path.read_bytes()
            s.controller_ip = "192.168.50.99"
            with self.assertRaises(ValueError) as caught:
                cfg_lib.save_all_settings(self.paths, s, check_network=False)
            self.assertRegex(str(caught.exception), r"^config\.yaml is not valid YAML: [^\n]+$")
            self.assertEqual(self.paths.env_path.read_bytes(), env_before)

    def test_brackets_nested_thousands_deep_are_text_and_not_a_recursion(self) -> None:
        deep = "[" * 2000 + "]" * 2000
        self.assertEqual(cfg_lib._parse_yaml_scalar(deep), [deep[1:-1]])
        # Lists of one level are read as before.
        self.assertEqual(cfg_lib._parse_yaml_scalar('[a, 2, "c d", 1.5, true]'), ["a", 2, "c d", 1.5, True])
        self.assertEqual(cfg_lib._parse_yaml_scalar("[]"), [])
        self.assertEqual(cfg_lib._parse_yaml_scalar("[[1], 2]"), ["[1]", 2])
        for section, key in (("device", "hostname"), ("aiport", "detect_fps"), ("lpr", "plate_formats")):
            with self.subTest(key=key):
                yml = cfg_lib.YamlConfigEditor(self.paths.default_config_path)
                yml.set(section, key, "RAWPLACEHOLDER")
                self.paths.config_path.write_text(yml.text.replace("RAWPLACEHOLDER", deep), encoding="utf-8")
                s = self.settings()  # the console builds its form from this at its start
                self.assertEqual(s.detect_fps, cfg_lib.ApplianceSettings().detect_fps)  # no number: the default

    def test_a_list_written_over_several_lines_stops_the_save_and_says_what_to_do(self) -> None:
        if yaml is None:
            self.skipTest("PyYAML is not installed: the library cannot check the file either")
        s = self.settings()
        s.controller_ip = "192.168.50.1"
        cfg_lib.save_all_settings(self.paths, s, check_network=False)
        text = self.paths.config_path.read_text(encoding="utf-8")
        line = next(ln for ln in text.splitlines() if ln.startswith("  trusted_peers:"))
        # Valid YAML, and Keystone reads it: the peers one per line.
        self.paths.config_path.write_text(text.replace(line, "  trusted_peers:\n    - 10.0.0.2\n    - 10.0.0.3"), encoding="utf-8")
        self.assertEqual(yaml.safe_load(self.paths.config_path.read_text(encoding="utf-8"))["controller"]["trusted_peers"], ["10.0.0.2", "10.0.0.3"])

        def on_disk() -> list[tuple[str, bytes]]:
            return sorted((str(p), p.read_bytes()) for p in Path(self._td.name).rglob("*") if p.is_file())

        before = on_disk()
        s = self.settings()
        s.controller_ip = "192.168.50.99"
        with self.assertRaises(ValueError) as caught:
            cfg_lib.save_all_settings(self.paths, s, check_network=False)
        message = str(caught.exception)
        self.assertTrue(
            message.startswith("config.yaml: lists must be [a, b] and keys indented by two blanks; nothing was saved: "), message
        )
        self.assertNotIn("\n", message)
        self.assertRegex(message, r"nothing was saved: .*line \d+, column \d+: - 10\.0\.0\.2", "the place is named")
        self.assertNotIn("not valid YAML", message, "the file is valid: it is this save that cannot rewrite it")
        self.assertLessEqual(len("SAVE ERROR: config.yaml: lists must be [a, b] and keys indented by two blanks;"), 80)
        self.assertEqual(on_disk(), before, "nothing was written, .env included")
        # Written on one line, the same list can be saved.
        self.paths.config_path.write_text(text.replace(line, "  trusted_peers: [10.0.0.2, 10.0.0.3]"), encoding="utf-8")
        cfg_lib.save_all_settings(self.paths, s, check_network=False)
        self.assertEqual(env_of(self.paths)["KEYSTONE_CONTROLLER_IP"], "192.168.50.99")

    def test_a_hostname_file_that_is_no_text_does_not_stop_the_form_and_is_replaced_by_a_save(self) -> None:
        etc = self.paths.root_prefix / "etc"
        etc.mkdir(parents=True, exist_ok=True)
        (etc / "hostname").write_bytes(b"caf\xe9-box\n")
        s = cfg_lib.load_all_settings(self.paths)
        self.assertEqual(s.system_hostname, "caf�-box")
        self.assertTrue([e for e in cfg_lib.validate_settings(s, check_network=False) if "ostname" in e], "the form names it")
        s.system_hostname = "nvr-box"
        step = cfg_lib.apply_hostname(self.paths, s)
        self.assertNotIn("could not be written", " ".join(step.lines))
        self.assertEqual((etc / "hostname").read_bytes(), b"nvr-box\n")

    def test_a_config_that_is_no_yaml_stops_the_save_before_env_is_rewritten(self) -> None:
        if yaml is None:
            self.skipTest("PyYAML is not installed: the library cannot check the file either")
        s = self.settings()
        s.controller_ip = "192.168.50.1"
        cfg_lib.save_all_settings(self.paths, s, check_network=False)
        with self.paths.config_path.open("a", encoding="utf-8") as fh:
            fh.write("broken: [1, 2\n")  # the line reader of the settings does not notice it

        def on_disk() -> list[tuple[str, bytes]]:
            return sorted((str(p), p.read_bytes()) for p in Path(self._td.name).rglob("*") if p.is_file())

        before = on_disk()
        s = self.settings()
        s.controller_ip = "192.168.50.99"
        with self.assertRaises(ValueError) as caught:
            cfg_lib.save_all_settings(self.paths, s, check_network=False)
        message = str(caught.exception)
        self.assertTrue(message.startswith("config.yaml is not valid YAML: "), message)
        self.assertNotIn("\n", message, "one line: it goes on a banner and on one line of stderr")
        self.assertEqual(on_disk(), before, "nothing was written: .env does not run ahead of config.yaml")
        self.assertEqual(env_of(self.paths)["KEYSTONE_CONTROLLER_IP"], "192.168.50.1")

    def test_the_refusal_of_a_damaged_file_names_the_lines_of_the_file(self) -> None:
        # An older config.yaml lacks keys that a save adds above the damage: the numbers in the refusal must be those
        # of the file on disk, where the operator will look, not those of the text the save had made of it.
        if yaml is None:
            self.skipTest("PyYAML is not installed: the library cannot check the file either")
        text = self.paths.config_path.read_text(encoding="utf-8")
        newer = r"^  (package_clip_verify|audio_vad_enabled|restart_on_gpu_loss):"
        lines = [ln for ln in text.splitlines() if not re.match(newer, ln)]
        self.assertEqual(len(text.splitlines()) - len(lines), 3, "the template names the three keys")
        last_section = max(i for i, ln in enumerate(lines) if re.match(r"^[a-z_]+:\s*$", ln))
        lines.insert(last_section + 1, '  note: "open quote')
        self.paths.config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaises(yaml.YAMLError) as own:
            yaml.safe_load(self.paths.config_path.read_text(encoding="utf-8"))
        in_the_file = sorted(set(re.findall(r"line (\d+)", str(own.exception))))
        self.assertIn(str(last_section + 2), in_the_file)
        before = self.paths.config_path.read_bytes()
        s = self.settings()
        s.detect_fps = 3.0
        with self.assertRaises(ValueError) as caught:
            cfg_lib.save_all_settings(self.paths, s, check_network=False)
        message = str(caught.exception)
        self.assertTrue(message.startswith("config.yaml is not valid YAML: "), message)
        self.assertEqual(sorted(set(re.findall(r"line (\d+)", message))), in_the_file, message)
        self.assertEqual(self.paths.config_path.read_bytes(), before)

    def test_keys_indented_by_other_than_two_blanks_are_refused_with_that_cause_named(self) -> None:
        # Valid YAML that Keystone reads; this editor writes its keys with two blanks, and beside the others they
        # make a file that is none.
        if yaml is None:
            self.skipTest("PyYAML is not installed: the library cannot check the file either")
        text = self.paths.config_path.read_text(encoding="utf-8")
        for blanks in ("    ", " "):
            other = re.sub(r"(?m)^  (?=\S)", blanks, text)
            self.assertIsInstance(yaml.safe_load(other), dict)
            self.paths.config_path.write_text(other, encoding="utf-8")
            before = sorted((str(p), p.read_bytes()) for p in Path(self._td.name).rglob("*") if p.is_file())
            s = self.settings()
            s.detect_fps = 3.0
            with self.assertRaises(ValueError) as caught:
                cfg_lib.save_all_settings(self.paths, s, check_network=False)
            message = str(caught.exception)
            lead = "config.yaml: lists must be [a, b] and keys indented by two blanks; nothing was saved: "
            self.assertTrue(message.startswith(lead), message)
            self.assertNotIn("\n", message)
            after = sorted((str(p), p.read_bytes()) for p in Path(self._td.name).rglob("*") if p.is_file())
            self.assertEqual(after, before, "nothing was written")

    def test_fields_of_another_type_in_appliance_json_load_as_text(self) -> None:
        odd = {"network_iface": 7, "network_mode": ["static"], "static_ip_cidr": {"a": 1}, "static_gateway": 3.5, "static_dns": 9}
        self.paths.appliance_state_path.parent.mkdir(parents=True, exist_ok=True)
        self.paths.appliance_state_path.write_text(json.dumps(odd), encoding="utf-8")
        s = self.settings()
        shown = (s.network_iface, s.network_mode, s.static_ip_cidr, s.static_gateway, s.static_dns)
        self.assertEqual(shown, ("7", "['static']", "{'a': 1}", "3.5", "9"))
        self.assertTrue(cfg_lib.validate_settings(s), "what is wrong is named, by the check and not by a traceback")
        with self.assertRaises(ValueError):
            cfg_lib.save_all_settings(self.paths, s)
        cfg_lib.save_all_settings(self.paths, s, check_network=False)  # the command line's save without the network step
        # Empty and absent values keep their defaults.
        self.paths.appliance_state_path.write_text(json.dumps({"network_iface": None, "static_dns": "", "network_mode": 0}), encoding="utf-8")
        s = self.settings()
        self.assertEqual((s.network_iface, s.network_mode, s.static_dns), ("", "dhcp", "1.1.1.1, 8.8.8.8"))

    def test_the_ai_key_switch_is_read_as_keystone_reads_it(self) -> None:
        for stored, shown in (
            ("true", True), ("TRUE", True), ("1", True), ("yes", True), ("on", True), ("On", True), ('"on"', True),
            ("", True),  # Compose fills an empty value with true: ${KEYSTONE_DEVICE_ENABLED:-true}
            ("false", False), ("0", False), ("no", False), ("off", False), ("OFF", False), ("'off'", False),
            ("disabled", False), ("2", False), ("y", False),
            # With a comment behind it or in quotes Compose still hands over the bare word.
            ("true # the AI key", True), ('"true" # quoted', True), ("'on'   # x", True), ('"" # empty in quotes', True),
            # Only a blank and a hash begin a comment. After a tab, or as the first character, the hash is value.
            ("1\t# tab", False), ("# nothing but a comment", False),
            ("false # off for now", False), ('"false" # quoted', False), ("off #", False), ("true#no-comment", False),
            ('"tr" ue', False),
        ):
            set_env(self.paths, KEYSTONE_DEVICE_ENABLED=stored)
            self.assertIs(cfg_lib.load_all_settings(self.paths).device_enabled, shown, repr(stored))
            # The next save of any setting leaves a switch nobody touched as it is written: it must not turn the AI key
            # off (or on).
            s = self.settings()
            s.aiport_enabled = True
            cfg_lib.save_all_settings(self.paths, s, check_network=False)
            self.assertIs(cfg_lib._env_flag_on(env_of(self.paths)["KEYSTONE_DEVICE_ENABLED"]), shown, repr(stored))
        # A value Compose expands reads as off here and is on for Keystone: a save that leaves the switch alone leaves
        # the line alone, and one that switches it writes the plain word.
        set_env(self.paths, KEYSTONE_DEVICE_ENABLED="${AIKEY:-true}")
        s = self.settings()
        s.detect_fps = 3.0
        cfg_lib.save_all_settings(self.paths, s, check_network=False)
        self.assertIn("KEYSTONE_DEVICE_ENABLED=${AIKEY:-true}\n", self.paths.env_path.read_text(encoding="utf-8"))
        s.device_enabled = True
        cfg_lib.save_all_settings(self.paths, s, check_network=False)
        self.assertIn("KEYSTONE_DEVICE_ENABLED=true\n", self.paths.env_path.read_text(encoding="utf-8"))
        text = self.paths.env_path.read_text(encoding="utf-8")
        kept = [ln for ln in text.splitlines(True) if not ln.startswith("KEYSTONE_DEVICE_ENABLED=")]
        self.assertEqual(len(kept), len(text.splitlines()) - 1)
        self.paths.env_path.write_text("".join(kept), encoding="utf-8")
        self.assertIs(cfg_lib.load_all_settings(self.paths).device_enabled, True, "a missing key: Compose fills in true")
        compose = (INSTALLER_ROOT / "files/compose/docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("KEYSTONE_DEVICE_ENABLED: ${KEYSTONE_DEVICE_ENABLED:-true}", compose)
        upstream = UPSTREAM_PEER_NETWORKS.with_name("config.py")
        if upstream.is_file():  # the appliance's own tree does not carry Keystone's source
            self.assertIn('return val.strip().lower() in {"1", "true", "yes", "on"}', upstream.read_text(encoding="utf-8"))

    def test_a_write_that_fails_leaves_no_temporary_copy_behind(self) -> None:
        target = self.paths.env_path
        before = target.read_bytes()
        listing = sorted(p.name for p in target.parent.iterdir())
        for error in (OSError(28, "No space left on device"), KeyboardInterrupt()):
            with mock.patch.object(cfg_lib.os, "fsync", side_effect=error), self.assertRaises(type(error)):
                cfg_lib.update_env_file(target, {"KEYSTONE_VISION_API_KEY": "secret-key"})
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in target.parent.iterdir()), listing, "no copy of .env beside it")
        cfg_lib.update_env_file(target, {"KEYSTONE_VISION_API_KEY": "secret-key"})
        self.assertEqual(env_of(self.paths)["KEYSTONE_VISION_API_KEY"], "secret-key")
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()), listing)


class WhisperSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.paths = make_sandbox_paths(Path(self._td.name))

    def load(self) -> cfg_lib.ApplianceSettings:
        s = cfg_lib.load_all_settings(self.paths)
        s.system_hostname = "keystone-ai"
        return s

    # CL-04
    def test_cl04_turbo_profile_writes_an_existing_model_id(self) -> None:
        s = self.load()
        s.stt_profile = "openai_turbo"
        cfg_lib.save_all_settings(self.paths, s)
        yml = cfg_lib.YamlConfigEditor(self.paths.config_path)
        self.assertEqual(yml.get("stt", "model"), TURBO_MODEL_ID)
        self.assertEqual(yml.get("stt", "backend"), "openai")
        self.assertIn(f"  model: {TURBO_MODEL_ID}", self.paths.config_path.read_text(encoding="utf-8"))
        self.assertEqual(self.load().stt_profile, "openai_turbo")
        if yaml is not None:
            self.assertEqual(load_yaml(self.paths)["stt"]["model"], TURBO_MODEL_ID)

    def test_cl04_config_with_the_old_id_is_repaired_on_the_next_save(self) -> None:
        write_raw_yaml_value(self.paths, "stt", "model", "Systran/faster-whisper-large-v3-turbo")
        write_raw_yaml_value(self.paths, "stt", "backend", "openai")
        write_raw_yaml_value(self.paths, "stt", "enabled", "true")
        s = self.load()
        self.assertEqual(s.stt_profile, "openai_turbo")
        cfg_lib.save_all_settings(self.paths, s)
        self.assertEqual(cfg_lib.YamlConfigEditor(self.paths.config_path).get("stt", "model"), TURBO_MODEL_ID)

    # CL-05 / S5-03 (interface C2)
    def test_c2_default_is_auto_and_initial_env_is_unchanged(self) -> None:
        self.assertEqual(cfg_lib.ApplianceSettings().whisper_compute_type, "auto")
        env = env_of(self.paths)  # written by ensure_initial_env only
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "int8_float16")
        self.assertNotIn("WHISPER_COMPUTE_PIN", env)
        self.assertEqual(self.load().whisper_compute_type, "auto")

    def test_c2_auto_leaves_the_computed_precision_to_gpu_autoconfig(self) -> None:
        set_env(self.paths, WHISPER_COMPUTE_TYPE="float16")  # as chosen by gpu-autoconfig for this hardware
        s = self.load()
        self.assertEqual(s.whisper_compute_type, "auto")
        cfg_lib.save_all_settings(self.paths, s)
        env = env_of(self.paths)
        self.assertEqual(env["WHISPER_COMPUTE_PIN"], "auto")
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "float16")

        set_env(self.paths, WHISPER_COMPUTE_TYPE="int8_float16")  # the large card was removed
        cfg_lib.save_all_settings(self.paths, self.load())
        self.assertEqual(env_of(self.paths)["WHISPER_COMPUTE_TYPE"], "int8_float16")

    def test_c2_explicit_choice_is_stored_as_pin_and_as_compute_type(self) -> None:
        for choice in ("float16", "int8_float16"):
            s = self.load()
            s.whisper_compute_type = choice
            cfg_lib.save_all_settings(self.paths, s)
            env = env_of(self.paths)
            self.assertEqual(env["WHISPER_COMPUTE_PIN"], choice)
            self.assertEqual(env["WHISPER_COMPUTE_TYPE"], choice)
            self.assertEqual(self.load().whisper_compute_type, choice)

        # gpu-autoconfig recomputes WHISPER_COMPUTE_TYPE on every run; the pin is what the console must show.
        set_env(self.paths, WHISPER_COMPUTE_TYPE="float16")
        self.assertEqual(self.load().whisper_compute_type, "int8_float16")

        s = self.load()
        s.whisper_compute_type = "auto"
        cfg_lib.save_all_settings(self.paths, s)
        env = env_of(self.paths)
        self.assertEqual(env["WHISPER_COMPUTE_PIN"], "auto")
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "float16")  # not touched: gpu-autoconfig is the only writer

    def test_stored_pin_mode_that_gpu_autoconfig_runs_as_auto_does_not_block_a_save(self) -> None:
        for stored in ("", "automatic", " AUTO "):
            set_env(self.paths, KEYSTONE_GPU_PIN_MODE=stored)
            s = self.load()
            self.assertEqual(s.gpu_pin_mode, "auto", stored)
            cfg_lib.save_all_settings(self.paths, s)  # what `keystone-config-ctl init` does
            self.assertEqual(env_of(self.paths)["KEYSTONE_GPU_PIN_MODE"], "auto")
        set_env(self.paths, KEYSTONE_GPU_PIN_MODE=" Manual ")
        self.assertEqual(self.load().gpu_pin_mode, "manual")

    def test_c2_explicit_choice_is_written_in_manual_gpu_policy_too(self) -> None:
        s = self.load()
        s.gpu_pin_mode = "manual"
        s.whisper_compute_type = "float16"
        cfg_lib.save_all_settings(self.paths, s)
        env = env_of(self.paths)
        self.assertEqual((env["WHISPER_COMPUTE_PIN"], env["WHISPER_COMPUTE_TYPE"]), ("float16", "float16"))

    def test_c2_blank_pin_means_auto_and_unknown_values_are_refused(self) -> None:
        set_env(self.paths, WHISPER_COMPUTE_PIN="")
        self.assertEqual(self.load().whisper_compute_type, "auto")
        s = self.load()
        for bad in ("int8", "", "FLOAT16", "float32"):
            s.whisper_compute_type = bad
            self.assertEqual(
                cfg_lib.validate_settings(s), ["Whisper GPU precision must be auto, float16, or int8_float16"], bad
            )

    # C2, an .env written before WHISPER_COMPUTE_PIN existed: under manual GPU pins gpu-autoconfig leaves
    # WHISPER_COMPUTE_TYPE alone while the key is absent, so the menu has to show that value.
    def test_c2_env_without_the_pin_key_shows_the_precision_in_effect_under_manual_gpu_pins(self) -> None:
        for mode, choice in (("manual", "float16"), (" Manual ", "int8_float16")):
            with self.subTest(mode=mode, choice=choice), tempfile.TemporaryDirectory() as td:
                paths = make_sandbox_paths(Path(td))
                self.assertNotIn("WHISPER_COMPUTE_PIN", env_of(paths))
                set_env(paths, KEYSTONE_GPU_PIN_MODE=mode, WHISPER_COMPUTE_TYPE=choice)
                s = cfg_lib.load_all_settings(paths)
                s.system_hostname = "keystone-ai"
                self.assertEqual(s.whisper_compute_type, choice)
                cfg_lib.save_all_settings(paths, s)  # the first save keeps it
                env = env_of(paths)
                self.assertEqual((env["WHISPER_COMPUTE_PIN"], env["WHISPER_COMPUTE_TYPE"]), (choice, choice))
                self.assertEqual(cfg_lib.load_all_settings(paths).whisper_compute_type, choice)

    def test_c2_env_without_the_pin_key_reads_auto_in_every_other_case(self) -> None:
        self.assertNotIn("WHISPER_COMPUTE_PIN", env_of(self.paths))
        for mode, compute_type in (("auto", "float16"), ("auto", "int8_float16"), ("manual", "int8"), ("manual", ""),
                                   ("", "float16"), ("automatic", "float16")):
            set_env(self.paths, KEYSTONE_GPU_PIN_MODE=mode, WHISPER_COMPUTE_TYPE=compute_type)
            self.assertEqual(cfg_lib.load_all_settings(self.paths).whisper_compute_type, "auto", (mode, compute_type))
        # no KEYSTONE_GPU_PIN_MODE line at all: gpu-autoconfig runs that as auto
        lines = self.paths.env_path.read_text(encoding="utf-8").splitlines(True)
        self.paths.env_path.write_text("".join(ln for ln in lines if not ln.startswith("KEYSTONE_GPU_PIN_MODE=")), encoding="utf-8")
        set_env(self.paths, WHISPER_COMPUTE_TYPE="float16")
        self.assertNotIn("KEYSTONE_GPU_PIN_MODE", env_of(self.paths))
        self.assertEqual(cfg_lib.load_all_settings(self.paths).whisper_compute_type, "auto")

    def test_c2_a_present_pin_key_wins_in_both_gpu_pin_modes(self) -> None:
        for mode in ("auto", "manual"):
            for pin, expect in (("auto", "auto"), ("int8_float16", "int8_float16"), ("", "auto")):
                set_env(self.paths, KEYSTONE_GPU_PIN_MODE=mode, WHISPER_COMPUTE_TYPE="float16", WHISPER_COMPUTE_PIN=pin)
                self.assertEqual(self.load().whisper_compute_type, expect, (mode, pin))


class YamlEditorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.paths = make_sandbox_paths(Path(self._td.name))

    def load(self) -> cfg_lib.ApplianceSettings:
        s = cfg_lib.load_all_settings(self.paths)
        s.system_hostname = "keystone-ai"
        return s

    # CL-08, writer
    RISKY_STRINGS = (
        "NO", "No", "no", "Off", "OFF", "Yes", "YES", "On", "y", "N", "true", "True", "TRUE", "False",
        "null", "Null", "NULL", "~",
        "12345", "007", "-1", "+1", "1_000", "0x1F", "0o17", "0b11", "1e3", ".5", "1.5", "190:20:30",
        "2026-12-24", ".inf", "-.inf", ".NaN",
        "-", "?", "*a", "&a", "!x", "%x", "@x", "`x", "|", ">", "a\tb", "a: b", "a #b", "a,b", "[a]", "{a}",
        "it's", 'say "hi"', " lead", "trail ", "Français", "廣東話", "=", "<<",
    )
    BARE_STRINGS = (
        "disabled", "ollama", "openai-compatible", "en", "yue", "x_fp16", "scrfd_2.5g", "dfine_x", "keystone-aiport",
        "Systran/faster-whisper-large-v3", TURBO_MODEL_ID, "whisper-base", "_private", "a+b",
    )

    def test_cl08_writer_quotes_everything_that_is_not_identifier_like(self) -> None:
        for text in self.RISKY_STRINGS:
            fmt = cfg_lib._format_yaml_scalar(text)
            self.assertEqual(fmt, json.dumps(text, ensure_ascii=False), text)
            self.assertEqual(cfg_lib._parse_yaml_scalar(fmt), text)
        for text in self.BARE_STRINGS:
            self.assertEqual(cfg_lib._format_yaml_scalar(text), text)
        self.assertEqual(cfg_lib._format_yaml_scalar(""), '""')
        self.assertEqual(cfg_lib._format_yaml_scalar(True), "true")
        self.assertEqual(cfg_lib._format_yaml_scalar(1024), "1024")
        self.assertEqual(cfg_lib._format_yaml_scalar(0.55), "0.55")
        self.assertEqual(cfg_lib._format_yaml_scalar(["us", "de"]), "[us, de]")
        self.assertEqual(cfg_lib._format_yaml_scalar(["10.0.0.0/24", "fd00::1"]), '["10.0.0.0/24", "fd00::1"]')

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_cl08_pyyaml_reads_back_the_same_text(self) -> None:
        for text in (*self.RISKY_STRINGS, *self.BARE_STRINGS, ""):
            doc = yaml.safe_load(f"section:\n  key: {cfg_lib._format_yaml_scalar(text)}\n")
            self.assertEqual(doc["section"]["key"], text, repr(text))
            doc = yaml.safe_load(f"section:\n  key: {cfg_lib._format_yaml_scalar([text, 'en'])}\n")
            self.assertEqual(doc["section"]["key"], [text, "en"], repr(text))

    def test_cl08_typed_keywords_and_numbers_stay_text_in_config_yaml(self) -> None:
        s = self.load()
        s.vision_language = "NO"
        s.stt_language = "No"
        s.device_hostname = "12345"
        s.aiport_hostname = "Off"
        s.vision_model = "*a"
        cfg_lib.save_all_settings(self.paths, s)

        text = self.paths.config_path.read_text(encoding="utf-8")
        for line in ('  language: "NO"', '  language: "No"', '  hostname: "12345"', '  hostname: "Off"', '  model: "*a"'):
            self.assertIn(line, text)
        # gpu-autoconfig's one-time vision unlock matches this line unquoted.
        self.assertRegex(text, r"(?m)^  provider: disabled\b")

        loaded = self.load()
        self.assertEqual(
            (loaded.vision_language, loaded.stt_language, loaded.device_hostname, loaded.aiport_hostname, loaded.vision_model),
            ("NO", "No", "12345", "Off", "*a"),
        )
        if yaml is not None:
            doc = load_yaml(self.paths)
            self.assertEqual(doc["vision"]["language"], "NO")
            self.assertEqual(doc["stt"]["language"], "No")
            self.assertEqual(doc["device"]["hostname"], "12345")
            self.assertEqual(doc["aiport"]["hostname"], "Off")
            self.assertEqual(doc["vision"]["model"], "*a")

    # CL-08, reader
    def test_cl08_reader_understands_yaml_no_off_and_null(self) -> None:
        self.assertEqual(cfg_lib._parse_yaml_scalar("~"), "")
        for word in ("null", "Null", "NULL"):
            self.assertEqual(cfg_lib._parse_yaml_scalar(word), "")
        self.assertEqual(cfg_lib._parse_yaml_scalar('"null"'), "null")
        self.assertEqual(cfg_lib._parse_yaml_scalar("no"), "no")  # string fields keep their text
        for word in ("no", "No", "NO", "off", "Off", "OFF", "", False, 0):
            self.assertFalse(cfg_lib._yaml_truthy(word), repr(word))
        for word in ("yes", "Yes", "on", "ON", "n", "nO", "oFF", "0", True, 1):
            self.assertTrue(cfg_lib._yaml_truthy(word), repr(word))

    @unittest.skipIf(yaml is None, "PyYAML not installed")
    def test_cl08_truthiness_agrees_with_pyyaml(self) -> None:
        spellings = (
            "yes", "Yes", "YES", "no", "No", "NO", "on", "On", "ON", "off", "Off", "OFF",
            "true", "True", "TRUE", "false", "False", "FALSE", "null", "Null", "NULL", "~",
            "y", "Y", "n", "N", "0", "1", "disabled", '"yes"', "'true'",
        )
        for raw in spellings:
            expect = bool(yaml.safe_load(f"k: {raw}")["k"])
            self.assertEqual(cfg_lib._yaml_truthy(cfg_lib._parse_yaml_scalar(raw)), expect, raw)

    def test_cl08_hand_written_disabled_features_stay_disabled(self) -> None:
        write_raw_yaml_value(self.paths, "faces", "enabled", "no")
        write_raw_yaml_value(self.paths, "lpr", "enabled", "off")
        write_raw_yaml_value(self.paths, "embeddings", "retroactive_processing", "No")
        write_raw_yaml_value(self.paths, "enhance", "enabled", "OFF")
        write_raw_yaml_value(self.paths, "aiport", "restream_tls", "yes")
        write_raw_yaml_value(self.paths, "stt", "language", "no")  # Norwegian, as a string field
        write_raw_yaml_value(self.paths, "vision", "language", "null")

        s = self.load()
        self.assertFalse(s.faces_enabled)
        self.assertFalse(s.lpr_enabled)
        self.assertFalse(s.retroactive_processing)
        self.assertFalse(s.enhance_enabled)
        self.assertTrue(s.aiport_restream_tls)
        self.assertEqual(s.stt_language, "no")
        self.assertEqual(s.vision_language, "")

        cfg_lib.save_all_settings(self.paths, s)  # a save with no edits must not switch anything on
        yml = cfg_lib.YamlConfigEditor(self.paths.config_path)
        self.assertIs(yml.get("faces", "enabled"), False)
        self.assertIs(yml.get("lpr", "enabled"), False)
        self.assertIs(yml.get("embeddings", "retroactive_processing"), False)
        self.assertIs(yml.get("enhance", "enabled"), False)
        self.assertEqual(yml.get("stt", "language"), "no")
        self.assertIn('  language: "no"', yml.text)

    BOOL_SITES = (  # every boolean that load_all_settings reads from config.yaml; None = shown as stt_profile
        ("stt", "enabled", None),
        ("aiport", "enabled", "aiport_enabled"),
        ("aiport", "restream_tls", "aiport_restream_tls"),
        ("acceleration", "restart_on_gpu_loss", "restart_on_gpu_loss"),
        ("aiport", "package_enabled", "package_enabled"),
        ("aiport", "package_clip_verify", "package_clip_verify"),
        ("faces", "enabled", "faces_enabled"),
        ("enhance", "enabled", "enhance_enabled"),
        ("lpr", "enabled", "lpr_enabled"),
        ("aiport", "audio_vad_enabled", "audio_vad_enabled"),
        ("aiport", "audio_alarms_enabled", "audio_alarms_enabled"),
        ("embeddings", "retroactive_processing", "retroactive_processing"),
    )

    def test_cl08_every_boolean_setting_reads_no_and_off_as_false(self) -> None:
        for section, key, attr in self.BOOL_SITES:
            for raw, expect in (("no", False), ("OFF", False), ("yes", True)):
                with self.subTest(site=f"{section}.{key}", raw=raw):
                    write_raw_yaml_value(self.paths, section, key, raw)
                    s = self.load()
                    got = (s.stt_profile != "disabled") if attr is None else getattr(s, attr)
                    self.assertIs(got, expect)
            write_raw_yaml_value(self.paths, section, key, "true")

    def test_cl08_search_translation_flag_reads_off_as_false(self) -> None:
        yml = cfg_lib.YamlConfigEditor(self.paths.config_path)
        for word, expect in (("off", False), ("No", False), ("null", False), ("on", True), ("yes", True), ("true", True)):
            yml.text = f"search:\n  language: fr\n  translation:\n    enabled: {word}  # hand-edited\n"
            self.assertIs(yml.get_search_translation_enabled(), expect, word)

    # CL-09
    PLATES = "0123456=Alice; 007=Bond; NO=Bob; TRUE=Xena; NULL=Zed; ABC1234=Carol"
    PLATE_MAP = {"0123456": "Alice", "007": "Bond", "NO": "Bob", "TRUE": "Xena", "NULL": "Zed", "ABC1234": "Carol"}

    def test_cl09_plates_are_written_as_quoted_keys_and_survive_two_saves(self) -> None:
        s = self.load()
        s.vehicles_spec = self.PLATES
        cfg_lib.save_all_settings(self.paths, s)
        first = self.paths.config_path.read_text(encoding="utf-8")
        for plate, desc in self.PLATE_MAP.items():
            self.assertIn(f'  "{plate}": "{desc}"', first)
        self.assertEqual(cfg_lib.YamlConfigEditor(self.paths.config_path).get_vehicles(), self.PLATE_MAP)
        if yaml is not None:
            self.assertEqual(load_yaml(self.paths)["vehicles"], self.PLATE_MAP)

        cfg_lib.save_all_settings(self.paths, self.load())
        self.assertEqual(self.paths.config_path.read_text(encoding="utf-8"), first)

    def test_cl09_unquoted_plates_from_an_older_file_are_read_as_written(self) -> None:
        yml = cfg_lib.YamlConfigEditor(self.paths.config_path)
        yml.set_vehicles({})
        block = "vehicles:\n" + "".join(f'  {plate}: "{desc}"\n' for plate, desc in self.PLATE_MAP.items())
        block += "  'XY 12': Quoted Key  # trailing comment\n"
        yml.text = yml.text.rstrip() + "\n\n" + block
        yml.save()

        expected = dict(self.PLATE_MAP)
        expected["XY 12"] = "Quoted Key"
        self.assertEqual(cfg_lib.YamlConfigEditor(self.paths.config_path).get_vehicles(), expected)


class StoredHoldSecondsTests(unittest.TestCase):
    # KP-02: a hold time saved under the old 0.3-3.5 range must not block `keystone-config-ctl init` or a save.
    def test_kp02_stored_value_above_the_new_limit_loads_as_the_limit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = make_sandbox_paths(Path(td))
            for stored, shown in ((3.0, 2.0), (3.5, 2.0), (2.0, 2.0), (1.5, 1.5), (0.1, 0.3)):
                meta = cfg_lib.load_appliance_meta(paths)
                meta.powerbtn_hold_seconds = stored
                cfg_lib.save_appliance_meta(paths, meta)
                s = cfg_lib.load_all_settings(paths)
                s.system_hostname = "keystone-ai"
                self.assertEqual(s.powerbtn_hold_seconds, shown, stored)
                self.assertEqual(cfg_lib.validate_settings(s), [], stored)
                cfg_lib.save_all_settings(paths, s)  # what `keystone-config-ctl init` does on an installer re-run
                self.assertEqual(cfg_lib.load_appliance_meta(paths).powerbtn_hold_seconds, shown)
            s.powerbtn_hold_seconds = 3.0  # a typed value above the limit is still refused
            self.assertIn("Power button hold duration must be between 0.3s and 2.0s", cfg_lib.validate_settings(s))


class UfwReportTests(unittest.TestCase):
    # CL-01, step 1 only: the action text must not claim enforcement while ufw is inactive.
    STATUS = ["env", "LC_ALL=C", "LANGUAGE=C", "/usr/sbin/ufw", "status"]

    def summary(self, stdout: str = "", rc: int = 0) -> tuple[list[str], list]:
        """The firewall lines when `ufw status` prints this and ends with this status; every rule succeeds."""
        report, calls = self.apply_with_ufw(stdout, rc)
        return report.firewall.lines, calls

    def test_cl01_active_firewall_reports_synced(self) -> None:
        lines, calls = self.summary("Status: active\n\nTo                         Action      From\n")
        self.assertEqual(lines, ["ufw synced for Protect 192.168.50.1"])
        queries = [(cmd, timeout) for cmd, timeout in calls if "status" in cmd]
        self.assertEqual(len(queries), 1)
        cmd, timeout = queries[0]
        # A read-only query; ufw is never enabled from here. Python gettext (ufw) reads LANGUAGE before LC_ALL.
        self.assertEqual(cmd, self.STATUS)
        self.assertTrue(all(limit for _cmd, limit in calls))  # a hung ufw must not hang tty1

    def test_cl01_inactive_firewall_is_reported_as_not_enforced(self) -> None:
        expected = ["UFW INACTIVE - rules for Protect 192.168.50.1 staged, NOT ENFORCED"]
        self.assertEqual(self.summary("Status: inactive\n")[0], expected)
        self.assertEqual(self.summary("", 1)[0], expected)  # e.g. 'You need to be root' on stderr only
        self.assertEqual(self.summary("", 127)[0], expected)  # not found
        self.assertEqual(self.summary("", 124)[0], expected)  # timed out

    def apply_with_ufw(self, status_out: str, status_rc: int = 0, **settings) -> tuple[cfg_lib.HostApplyReport, list]:
        """Run the real branches on a sandbox root. The runner records every command and executes none."""
        calls: list = []

        class Runner:
            def which(self, name: str) -> str | None:
                return "/usr/sbin/ufw" if name == "ufw" else None

            def run(self, cmd, timeout, stdin_text=None):
                calls.append((list(cmd), timeout))
                if cmd[-1] == "status":
                    return cfg_lib.CmdResult(status_rc, status_out, "")
                if cmd[0] == "hostnamectl":
                    kernel.write_text(cmd[-1] + "\n", encoding="utf-8")
                return cfg_lib.CmdResult(0, "", "")

        with tempfile.TemporaryDirectory() as td:
            kernel = Path(td) / "rootfs/proc/sys/kernel/hostname"
            kernel.parent.mkdir(parents=True)
            paths = cfg_lib.AppliancePaths(
                keystone_dir=Path(td) / "keystone", appliance_state_path=Path(td) / "appliance.json",
                root_prefix=Path(td) / "rootfs", runner=Runner(),
            )
            s = cfg_lib.ApplianceSettings(controller_ip="192.168.50.1", **settings)
            with mock.patch.object(cfg_lib.subprocess, "run", side_effect=AssertionError("command without a stub")), \
                 mock.patch.object(cfg_lib.subprocess, "Popen", side_effect=AssertionError("command without a stub")):
                return cfg_lib.apply_host_network_and_firewall(paths, s), calls

    def test_cl01_apply_reports_the_real_state_and_never_enables_ufw(self) -> None:
        for ssh in (True, False):
            report, calls = self.apply_with_ufw("Status: active\n", system_hostname="keystone-ai", network_iface="eth0", ssh_enabled=ssh)
            self.assertEqual(report.lines()[-1], "ufw synced for Protect 192.168.50.1")
            self.assertFalse(report.has_warning)
            self.assertEqual(calls[-1][0], self.STATUS)
            self.assertFalse(any("enable" in c for c, _timeout in calls))
            report, calls = self.apply_with_ufw("Status: inactive\n", system_hostname="keystone-ai", network_iface="eth0", ssh_enabled=ssh)
            self.assertFalse(any("synced" in a for a in report.lines()))
            self.assertTrue(report.has_warning)
            self.assertFalse(any("enable" in c for c, _timeout in calls))

    def test_cl01_inactive_notice_comes_first_and_fits_an_80_column_banner(self) -> None:
        # On an 80-column monitor tty1 has one line for the result of a wizard finish and cuts it at the screen width.
        report, _ = self.apply_with_ufw(
            "Status: inactive\n", system_hostname="keystone-ai", network_iface="eth0", ssh_enabled=False
        )
        self.assertEqual(report.lines()[0], "UFW INACTIVE - rules for Protect 192.168.50.1 staged, NOT ENFORCED")
        self.assertEqual(report.firewall.warning, report.lines()[0])
        self.assertEqual(len(report.lines()), 3)
        self.assertLessEqual(len(report.lines()[0].replace("192.168.50.1", "255.255.255.255")), 78)

    def test_cl01_sandbox_run_still_reports_a_plan_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            paths = make_sandbox_paths(Path(td))
            s = cfg_lib.load_all_settings(paths)
            s.system_hostname = "keystone-ai"
            report = cfg_lib.apply_host_network_and_firewall(paths, s)
            self.assertEqual(report.firewall.lines, [f"ufw plan ready for Protect {s.controller_ip}"])
            self.assertFalse(any("synced" in a for a in report.lines()))


class CliApplyReportTests(unittest.TestCase):
    # CL-01: the CLI is the third caller of the apply step; it must show the result, firewall state included.
    def test_cl01_set_apply_network_prints_every_action(self) -> None:
        spec = importlib.util.spec_from_file_location("keystone_config_ctl_under_test", BIN_DIR / "keystone-config-ctl.py")
        ctl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ctl)
        notice = "UFW INACTIVE - rules for Protect 192.168.50.1 staged, NOT ENFORCED"
        with tempfile.TemporaryDirectory() as td:
            paths = make_sandbox_paths(Path(td))
            argv = ["keystone-config-ctl", "--keystone-dir", str(paths.keystone_dir), "--state-json",
                    str(paths.appliance_state_path), "set", "system_hostname=keystone-ai", "--apply-network"]
            out = io.StringIO()
            report = cfg_lib.HostApplyReport(
                cfg_lib.HostStep(["hostname set to keystone-ai"]), None, cfg_lib.HostStep([notice], warning=notice)
            )
            with mock.patch.object(ctl, "apply_host_network_and_firewall", lambda p, s, network: report), \
                 mock.patch.object(ctl, "apply_network", side_effect=AssertionError("no network field was named")), \
                 mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                self.assertEqual(ctl.main(), 0)
        self.assertEqual(out.getvalue().splitlines(), [notice, "hostname set to keystone-ai", "Saved settings successfully."])


class CliRefusedSaveTests(unittest.TestCase):
    # install-appliance.sh runs `keystone-config-ctl init` under `set -euo pipefail`: a refused save must exit
    # with status 1 and the reason alone on one stderr line, not with a traceback.
    YUNET = "YuNet face detector requires Face det_size 640"
    BOTH_OFF = "Enable at least one of Virtual AI Key or Virtual AI Port"

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.paths = make_sandbox_paths(Path(self._td.name))

    def ctl(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-B", str(BIN_DIR / "keystone-config-ctl.py"), "--keystone-dir", str(self.paths.keystone_dir),
             "--state-json", str(self.paths.appliance_state_path), *args],
            capture_output=True, text=True,
        )

    def saved_text(self) -> tuple[str, str]:
        return self.paths.env_path.read_text(encoding="utf-8"), self.paths.config_path.read_text(encoding="utf-8")

    def assert_refused_on_one_line(self, res: subprocess.CompletedProcess, reason: str) -> None:
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertEqual(res.stdout, "")
        self.assertNotIn("Traceback", res.stderr)
        self.assertEqual(len(res.stderr.splitlines()), 1, res.stderr)
        self.assertIn(reason, res.stderr)

    def test_init_with_a_stored_yunet_and_det_size_1024(self) -> None:
        write_raw_yaml_value(self.paths, "faces", "detector", "yunet")
        write_raw_yaml_value(self.paths, "faces", "det_size", "1024")
        before = self.saved_text()
        self.assert_refused_on_one_line(self.ctl("init", "--mark-configured"), self.YUNET)
        self.assertEqual(self.saved_text(), before)

    def test_init_with_both_virtual_devices_stored_as_off(self) -> None:
        set_env(self.paths, KEYSTONE_DEVICE_ENABLED="false")
        write_raw_yaml_value(self.paths, "aiport", "enabled", "false")
        before = self.saved_text()
        self.assert_refused_on_one_line(self.ctl("init"), self.BOTH_OFF)
        self.assertEqual(self.saved_text(), before)

    def test_a_settings_file_that_is_no_utf8_text_ends_a_command_on_one_line(self) -> None:
        for damaged in (self.paths.env_path, self.paths.config_path):
            original = damaged.read_bytes()
            damaged.write_bytes(original + b"# gr\xfc\xdfe\n")  # a comment typed in a Latin-1 editor
            before = self.paths.env_path.read_bytes(), self.paths.config_path.read_bytes()
            for args in (("show",), ("set", "system_hostname=keystone-ai", "detect_fps=3.0"), ("init",), ("init", "--mark-configured")):
                with self.subTest(file=damaged.name, command=args[0]):
                    res = self.ctl(*args)
                    self.assert_refused_on_one_line(res, "is not UTF-8 text (invalid start byte at byte ")
                    self.assertIn(f"{self.paths.env_path} or {self.paths.config_path} ", res.stderr)
                    self.assertIn("nothing was changed", res.stderr)
                    self.assertEqual((self.paths.env_path.read_bytes(), self.paths.config_path.read_bytes()), before)
            damaged.write_bytes(original)
        self.assertEqual(self.ctl("show").returncode, 0)

    def test_set_prints_the_validation_text_and_nothing_else(self) -> None:
        before = self.saved_text()
        res = self.ctl("set", "system_hostname=keystone-ai", "face_detector=yunet", "face_det_size=1024")
        self.assert_refused_on_one_line(res, self.YUNET)
        self.assertEqual(res.stderr, self.YUNET + "\n")
        res = self.ctl("set", "system_hostname=keystone-ai", "device_enabled=false", "aiport_enabled=false")
        self.assert_refused_on_one_line(res, self.BOTH_OFF)
        self.assertEqual(res.stderr, self.BOTH_OFF + "\n")
        res = self.ctl("set", "system_hostname=keystone-ai", "face_recognizer=arcface", "lpr_detector=yolox_m")
        self.assert_refused_on_one_line(res, "Face recognizer must be one of")
        self.assertIn("LPR plate detector must be one of", res.stderr)
        res = self.ctl("set", "system_hostname=bad\nname")  # the message quotes the value
        self.assert_refused_on_one_line(res, "Invalid system hostname: 'bad name'")
        self.assertEqual(self.saved_text(), before)

    def test_set_on_a_config_that_is_no_yaml_is_refused_on_one_line(self) -> None:
        if yaml is None:
            self.skipTest("PyYAML is not installed: the library cannot check the file either")
        with self.paths.config_path.open("a", encoding="utf-8") as fh:
            fh.write("broken: [1, 2\n")
        before = self.saved_text()
        res = self.ctl("set", "system_hostname=keystone-ai", "detect_fps=3.0")
        self.assert_refused_on_one_line(res, "config.yaml is not valid YAML: ")
        self.assertEqual(self.saved_text(), before)

    def test_init_with_an_address_on_a_config_that_is_no_yaml_writes_nothing(self) -> None:
        # The save checks config.yaml before it writes .env; init must not put its address into .env ahead of that.
        if yaml is None:
            self.skipTest("PyYAML is not installed: the library cannot check the file either")
        as_cli = cfg_lib.AppliancePaths(keystone_dir=self.paths.keystone_dir, appliance_state_path=self.paths.appliance_state_path)
        if any(e.startswith("Invalid system hostname") for e in cfg_lib.validate_settings(cfg_lib.load_all_settings(as_cli))):
            self.skipTest("the CLI reads this machine's own hostname, which does not validate")
        with self.paths.config_path.open("a", encoding="utf-8") as fh:
            fh.write("broken: [1, 2\n")
        before = self.saved_text()
        for args in (("--controller-ip", "192.168.60.2", "--mark-configured"), ("--advertise-ip", "192.168.50.25"), ()):
            with self.subTest(args=args):
                self.assert_refused_on_one_line(self.ctl("init", *args), "config.yaml is not valid YAML: ")
                self.assertEqual(self.saved_text(), before)

    def test_init_accepts_a_hold_time_stored_under_the_old_range(self) -> None:
        # KP-02: 3.0 s was valid before the range became 0.3-2.0; an installer re-run must not stop on it.
        meta = cfg_lib.load_appliance_meta(self.paths)
        meta.powerbtn_hold_seconds = 3.0
        cfg_lib.save_appliance_meta(self.paths, meta)
        as_cli = cfg_lib.AppliancePaths(keystone_dir=self.paths.keystone_dir, appliance_state_path=self.paths.appliance_state_path)
        if any(e.startswith("Invalid system hostname") for e in cfg_lib.validate_settings(cfg_lib.load_all_settings(as_cli))):
            self.skipTest("the CLI reads this machine's own hostname, which does not validate")
        res = self.ctl("init")
        self.assertEqual((res.returncode, res.stderr), (0, ""))
        self.assertIn("Initialized Keystone config", res.stdout)
        self.assertEqual(cfg_lib.load_appliance_meta(self.paths).powerbtn_hold_seconds, 2.0)


def lsblk_disk(name: str, *, tran: str | None = None, rm: bool = False, hotplug: bool = False, children=()) -> dict:
    return {
        "name": name, "path": f"/dev/{name}", "size": "58G", "fstype": None, "rm": rm, "hotplug": hotplug,
        "tran": tran, "mountpoint": None, "mountpoints": [None], "label": None, "children": list(children),
    }


def lsblk_part(name: str, fstype: str, mounts=(), *, path: str | None = None, label: str | None = None,
               rm: bool = False, hotplug: bool = False, tran: str | None = None, children=(), single=None) -> dict:
    node = {
        "name": name, "path": path or f"/dev/{name}", "size": "8G", "fstype": fstype, "rm": rm, "hotplug": hotplug,
        "tran": tran, "mountpoint": single if single is not None else (mounts[0] if mounts else None),
        "mountpoints": list(mounts) or [None], "label": label,
    }
    if children:
        node["children"] = list(children)
    return node


class UsbSelectionTests(unittest.TestCase):
    # CL-13
    STICK = lsblk_disk("sdb", tran="usb", rm=True, hotplug=True, children=[lsblk_part("sdb1", "vfat", label="BACKUP", rm=True, hotplug=True)])

    def listed(self, *disks: dict, strip_mountpoints: bool = False) -> tuple[list[dict[str, str]], list]:
        tree = json.loads(json.dumps({"blockdevices": list(disks)}))
        if strip_mountpoints:
            def _strip(nodes):
                for n in nodes:
                    n.pop("mountpoints", None)
                    _strip(n.get("children") or [])
            _strip(tree["blockdevices"])
        calls: list = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(tree), stderr="")

        with mock.patch.object(cfg_lib.subprocess, "run", fake_run):
            return cfg_lib.list_removable_usb_partitions(), calls

    def test_cl13_usb_attached_system_ssd_is_never_a_backup_target(self) -> None:
        system = lsblk_disk("sda", tran="usb", children=[
            lsblk_part("sda1", "vfat", ["/boot/efi"], tran="usb"),
            lsblk_part("sda2", "ext4", ["/"], tran="usb"),
        ])
        parts, calls = self.listed(system, self.STICK)
        self.assertEqual([p["path"] for p in parts], ["/dev/sdb1"])
        self.assertEqual(parts[0]["label"], "BACKUP")
        self.assertEqual(parts[0]["mountpoint"], "")
        self.assertEqual(calls[0][0], "lsblk")
        self.assertIn("MOUNTPOINTS", calls[0][-1].split(","))

        parts, _ = self.listed(system)  # no stick inserted: nothing to offer, not the EFI partition
        self.assertEqual(parts, [])

    def test_cl13_whole_system_disk_is_skipped_even_with_an_idle_efi_partition_and_nested_root(self) -> None:
        # Root on btrfs inside LUKS; lsblk's single MOUNTPOINT column shows a different mount than "/".
        root = lsblk_part("root", "btrfs", ["/run/boot/top", "/home", "/"], path="/dev/mapper/root", single="/run/boot/top")
        system = lsblk_disk("sda", hotplug=True, tran="sata", children=[
            lsblk_part("sda1", "vfat", hotplug=True, tran="sata"),  # EFI partition, not mounted right now
            lsblk_part("sda2", "crypto_LUKS", hotplug=True, tran="sata", children=[root]),
        ])
        parts, _ = self.listed(system, self.STICK)
        self.assertEqual([p["path"] for p in parts], ["/dev/sdb1"])

    def test_cl13_sd_card_and_separate_boot_or_swap_disks_are_skipped(self) -> None:
        for mounts in (["/"], ["/boot"], ["/boot/firmware"], ["/efi"], ["/var"], ["/usr"], ["/home"], ["[SWAP]"]):
            fstype = "swap" if mounts == ["[SWAP]"] else "ext4"
            card = lsblk_disk("mmcblk0", rm=True, hotplug=True, children=[
                lsblk_part("mmcblk0p1", "vfat", rm=True, hotplug=True),
                lsblk_part("mmcblk0p2", fstype, mounts, rm=True, hotplug=True),
            ])
            parts, _ = self.listed(card)
            self.assertEqual(parts, [], mounts)

    def test_cl13_stick_mounted_by_the_operator_is_kept_with_its_mount_point(self) -> None:
        stick = lsblk_disk("sdc", tran="usb", rm=True, hotplug=True, children=[
            lsblk_part("sdc1", "exfat", ["/mnt/usb", "/media/other"], rm=True, hotplug=True, single="/media/other"),
        ])
        parts, _ = self.listed(stick)
        self.assertEqual([(p["path"], p["mountpoint"]) for p in parts], [("/dev/sdc1", "/mnt/usb")])

    def test_cl13_falls_back_to_the_single_mountpoint_column(self) -> None:
        system = lsblk_disk("sda", tran="usb", children=[lsblk_part("sda1", "ext4", ["/"], tran="usb")])
        stick = lsblk_disk("sdc", tran="usb", rm=True, children=[lsblk_part("sdc1", "vfat", ["/mnt/usb"], rm=True)])
        parts, _ = self.listed(system, stick, strip_mountpoints=True)
        self.assertEqual([(p["path"], p["mountpoint"]) for p in parts], [("/dev/sdc1", "/mnt/usb")])

    def test_cl13_fixed_internal_disks_are_still_ignored(self) -> None:
        nvme = lsblk_disk("nvme0n1", tran="nvme", children=[lsblk_part("nvme0n1p1", "ext4", ["/data"], tran="nvme")])
        parts, _ = self.listed(nvme)
        self.assertEqual(parts, [])


class UsbMountTests(unittest.TestCase):
    """CL-06. A directory stands in for the mounted drive: the fake runner's 'mount' moves the drive's files into
    the mount point and its 'umount' moves them back, unless it is told to fail the way a busy mount does."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        root = Path(self._td.name)
        self.paths = make_sandbox_paths(root)
        (self.paths.state_dir / "device.crt").write_text("CERT-AIKEY", encoding="utf-8")
        (self.paths.state_dir / "device.key").write_text("KEY-AIKEY", encoding="utf-8")

        self.drive = root / "drive"  # what is stored on the stick while it is not mounted
        (self.drive / "holiday-photos").mkdir(parents=True)
        (self.drive / "holiday-photos" / "img-0001.jpg").write_text("JPEG", encoding="utf-8")
        (self.drive / "keystone-identity-older-20260101-000000.tar.zst").write_text("OLDER BACKUP", encoding="utf-8")

        self.mnt_parent = root / "mnt"  # where the library creates its private mount point
        self.mnt_parent.mkdir()
        patcher = mock.patch.object(tempfile, "tempdir", str(self.mnt_parent))
        patcher.start()
        self.addCleanup(patcher.stop)

        self.usb = {"path": "/dev/sdz1", "mountpoint": "", "fstype": "vfat", "label": "BACKUP", "size": "58G"}
        self.calls: list[list[str]] = []
        self.timeouts: list[float] = []
        self.mount_error: str | None = None  # None | "fails" | "times-out-after-mounting"
        self.umount_error: str | None = None  # None | "busy" | "times-out"
        self.mounted_at: Path | None = None
        self.paths.runner = mock.Mock(run=self.usb_runner)  # the library's _run hands mount and umount to it

        real_run = subprocess.run

        def fake_run(cmd, **kwargs):
            if cmd[0] in ("mount", "umount"):
                raise AssertionError(f"{cmd[0]} was started directly, not through the runner")
            if cmd[0] == "sync":
                return subprocess.CompletedProcess(cmd, 0)
            missing = [tool for tool in ("tar", "zstd") if shutil.which(tool) is None]
            if missing:
                self.skipTest(f"building an identity archive needs tar and zstd; not installed: {', '.join(missing)}")
            return real_run(cmd, **kwargs)  # tar

        patcher = mock.patch.object(cfg_lib.subprocess, "run", fake_run)
        patcher.start()
        self.addCleanup(patcher.stop)

    def usb_runner(self, argv: list[str], timeout: float, stdin_text: str | None = None) -> cfg_lib.CmdResult:
        """The fake runner. A call that timed out is exit code 124, as the library's _run reports it."""
        if argv[0] == "mount":
            self.calls.append(list(argv))
            self.timeouts.append(timeout)
            target = Path(argv[-1])
            if self.mount_error == "fails":
                return cfg_lib.CmdResult(32, "", "mount: wrong fs type")
            for entry in list(self.drive.iterdir()):
                shutil.move(str(entry), str(target / entry.name))
            self.mounted_at = target
            if self.mount_error == "times-out-after-mounting":
                return cfg_lib.CmdResult(124, "", "timed out after 15s")
            return cfg_lib.CmdResult(0, "", "")
        if argv[0] == "umount":
            self.calls.append(list(argv))
            self.timeouts.append(timeout)
            target = Path(argv[-1])
            if self.umount_error == "times-out":
                return cfg_lib.CmdResult(124, "", "timed out after 15s")
            if self.mounted_at != target or self.umount_error == "busy":
                return cfg_lib.CmdResult(32, "", "umount: target is busy")
            for entry in list(target.iterdir()):
                shutil.move(str(entry), str(self.drive / entry.name))
            self.mounted_at = None
            return cfg_lib.CmdResult(0, "", "")
        return cfg_lib.CmdResult(1, "", f"no such command in these tests: {argv[0]}")  # docker: no Keystone to stop

    def drive_files(self) -> set[str]:
        """Every file on the stick, wherever it is visible right now."""
        base = self.mounted_at or self.drive
        return {str(p.relative_to(base)) for p in base.rglob("*") if p.is_file()}

    def leftover_mount_points(self) -> list[Path]:
        return sorted(self.mnt_parent.iterdir())

    def assert_old_files_intact(self) -> None:
        files = self.drive_files()
        self.assertIn("holiday-photos/img-0001.jpg", files)
        self.assertIn("keystone-identity-older-20260101-000000.tar.zst", files)

    def test_cl06_backup_mounts_writes_unmounts_and_removes_the_mount_point(self) -> None:
        dest = cfg_lib.backup_identity_to_usb(self.paths, self.usb)
        self.assertTrue(str(dest).startswith("/dev/sdz1:/keystone-identity-"))
        self.assertEqual([c[0] for c in self.calls], ["mount", "umount"])
        self.assertEqual(self.calls[0][1:4], ["-o", "nodev,nosuid,noexec", "/dev/sdz1"])
        self.assertEqual(self.timeouts, [15, 15])
        self.assertIsNone(self.mounted_at)
        self.assertEqual(self.leftover_mount_points(), [])
        self.assert_old_files_intact()
        self.assertIn(dest.name, self.drive_files())

    def test_cl06_busy_unmount_does_not_wipe_the_drive(self) -> None:
        self.umount_error = "busy"
        dest = cfg_lib.backup_identity_to_usb(self.paths, self.usb)
        self.assertIsNotNone(self.mounted_at)  # still mounted, so the mount point has to stay
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assert_old_files_intact()
        self.assertIn(dest.name, self.drive_files())

    def test_cl06_unmount_timeout_does_not_wipe_the_drive_or_mask_the_result(self) -> None:
        self.umount_error = "times-out"
        dest = cfg_lib.backup_identity_to_usb(self.paths, self.usb)
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assert_old_files_intact()
        self.assertIn(dest.name, self.drive_files())

    def test_cl06_mount_timeout_after_the_kernel_mounted_still_unmounts(self) -> None:
        self.mount_error = "times-out-after-mounting"
        with self.assertRaises(OSError) as ctx:
            cfg_lib.backup_identity_to_usb(self.paths, self.usb)
        self.assertEqual(str(ctx.exception), "Could not mount /dev/sdz1 (mount exit code 124)")
        self.assertEqual([c[0] for c in self.calls], ["mount", "umount"])
        self.assertIsNone(self.mounted_at)
        self.assertEqual(self.leftover_mount_points(), [])
        self.assert_old_files_intact()

    def test_cl06_mount_timeout_with_a_failing_unmount_leaves_the_drive_alone(self) -> None:
        self.mount_error = "times-out-after-mounting"
        self.umount_error = "busy"
        with self.assertRaises(OSError):
            cfg_lib.backup_identity_to_usb(self.paths, self.usb)
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assert_old_files_intact()

    def test_cl06_failed_mount_raises_and_leaves_nothing_behind(self) -> None:
        self.mount_error = "fails"
        with self.assertRaises(OSError) as ctx:
            cfg_lib.backup_identity_to_usb(self.paths, self.usb)
        self.assertEqual(str(ctx.exception), "Could not mount /dev/sdz1 (mount exit code 32)")
        # The unmount is still tried: a mount call that reports a failure may have mounted all the same.
        self.assertEqual([c[0] for c in self.calls], ["mount", "umount"])
        self.assertEqual(self.leftover_mount_points(), [])
        self.assert_old_files_intact()

    def make_backup_on_drive(self) -> str:
        arc = self.drive / "keystone-identity-box-20261224-010000.tar.zst"
        cfg_lib.create_identity_archive(self.paths, arc)
        (self.drive / "keystone-identity-older-20260101-000000.tar.zst").unlink()
        (self.paths.state_dir / "device.crt").write_text("REPLACED", encoding="utf-8")
        return arc.name

    def test_cl06_restore_mounts_read_only_and_cleans_up(self) -> None:
        name = self.make_backup_on_drive()
        got_name, files = cfg_lib.restore_latest_identity_from_usb(self.paths, self.usb)
        self.assertEqual(got_name, name)
        self.assertIn("state/device.crt", files)
        self.assertEqual((self.paths.state_dir / "device.crt").read_text(encoding="utf-8"), "CERT-AIKEY")
        self.assertEqual(self.calls[0][1:4], ["-o", "ro,nodev,nosuid,noexec", "/dev/sdz1"])
        self.assertEqual([c[0] for c in self.calls], ["mount", "umount"])
        self.assertEqual(self.timeouts, [15, 15])
        self.assertEqual(self.leftover_mount_points(), [])
        self.assertIn(name, self.drive_files())

    def test_cl06_restore_with_busy_unmount_succeeds_and_keeps_the_drive(self) -> None:
        name = self.make_backup_on_drive()
        self.umount_error = "busy"
        got_name, files = cfg_lib.restore_latest_identity_from_usb(self.paths, self.usb)
        self.assertEqual(got_name, name)
        self.assertIn("state/device.crt", files)
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assertIn(name, self.drive_files())
        self.assertIn("holiday-photos/img-0001.jpg", self.drive_files())

    def test_cl06_inspect_mounts_read_only_and_cleans_up(self) -> None:
        name = self.make_backup_on_drive()
        inspected = cfg_lib.inspect_latest_identity_on_usb(self.paths, self.usb)
        self.assertEqual(inspected["archive"], name)
        self.assertEqual(self.calls[0][1:4], ["-o", "ro,nodev,nosuid,noexec", "/dev/sdz1"])
        self.assertEqual([c[0] for c in self.calls], ["mount", "umount"])
        self.assertEqual(self.timeouts, [15, 15])
        self.assertEqual(self.leftover_mount_points(), [])
        self.assertIn(name, self.drive_files())
        # Inspecting changes nothing on the unit, and its private copy goes when the operator says no.
        self.assertEqual((self.paths.state_dir / "device.crt").read_text(encoding="utf-8"), "REPLACED")
        cfg_lib.discard_inspected_identity(self.paths, inspected)
        self.assertEqual(list(self.paths.keystone_dir.glob(".identity-inspect-*")), [])

    def test_cl06_inspect_with_busy_unmount_succeeds_and_keeps_the_drive(self) -> None:
        name = self.make_backup_on_drive()
        self.umount_error = "busy"
        inspected = cfg_lib.inspect_latest_identity_on_usb(self.paths, self.usb)
        self.assertEqual(inspected["archive"], name)
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assertIn(name, self.drive_files())
        self.assertIn("holiday-photos/img-0001.jpg", self.drive_files())

    def test_cl06_restore_with_an_unmount_timeout_succeeds_and_keeps_the_drive(self) -> None:
        name = self.make_backup_on_drive()
        self.umount_error = "times-out"
        got_name, files = cfg_lib.restore_latest_identity_from_usb(self.paths, self.usb)
        self.assertEqual(got_name, name)
        self.assertIn("state/device.crt", files)
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assertIn(name, self.drive_files())
        self.assertIn("holiday-photos/img-0001.jpg", self.drive_files())

    def test_cl06_inspect_with_an_unmount_timeout_succeeds_and_keeps_the_drive(self) -> None:
        name = self.make_backup_on_drive()
        self.umount_error = "times-out"
        inspected = cfg_lib.inspect_latest_identity_on_usb(self.paths, self.usb)
        self.assertEqual(inspected["archive"], name)
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assertIn(name, self.drive_files())
        self.assertIn("holiday-photos/img-0001.jpg", self.drive_files())

    def test_cl06_reading_functions_report_a_failed_mount_and_leave_nothing_behind(self) -> None:
        self.mount_error = "fails"
        unit_before = sorted(str(p) for p in self.paths.keystone_dir.rglob("*"))
        for read in (cfg_lib.inspect_latest_identity_on_usb, cfg_lib.restore_latest_identity_from_usb):
            self.calls.clear()
            with self.assertRaises(OSError) as ctx:
                read(self.paths, self.usb)
            self.assertEqual(str(ctx.exception), "Could not mount /dev/sdz1 (mount exit code 32)", read.__name__)
            self.assertEqual([c[0] for c in self.calls], ["mount", "umount"], read.__name__)
            self.assertEqual(self.calls[0][1:4], ["-o", "ro,nodev,nosuid,noexec", "/dev/sdz1"], read.__name__)
            self.assertEqual(self.leftover_mount_points(), [], read.__name__)
            self.assert_old_files_intact()
        self.assertEqual(sorted(str(p) for p in self.paths.keystone_dir.rglob("*")), unit_before)

    def test_cl06_reading_functions_unmount_after_a_mount_timeout(self) -> None:
        self.mount_error = "times-out-after-mounting"
        for read in (cfg_lib.inspect_latest_identity_on_usb, cfg_lib.restore_latest_identity_from_usb):
            self.calls.clear()
            with self.assertRaises(OSError) as ctx:
                read(self.paths, self.usb)
            self.assertEqual(str(ctx.exception), "Could not mount /dev/sdz1 (mount exit code 124)", read.__name__)
            self.assertEqual([c[0] for c in self.calls], ["mount", "umount"], read.__name__)
            self.assertIsNone(self.mounted_at, read.__name__)
            self.assertEqual(self.leftover_mount_points(), [], read.__name__)
            self.assert_old_files_intact()

    def test_cl06_inspect_leaves_the_drive_alone_after_a_mount_timeout_and_a_busy_unmount(self) -> None:
        self.mount_error = "times-out-after-mounting"
        self.umount_error = "busy"
        with self.assertRaises(OSError):
            cfg_lib.inspect_latest_identity_on_usb(self.paths, self.usb)
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assert_old_files_intact()

    def test_cl06_restore_leaves_the_drive_alone_after_a_mount_timeout_and_a_busy_unmount(self) -> None:
        self.mount_error = "times-out-after-mounting"
        self.umount_error = "busy"
        with self.assertRaises(OSError):
            cfg_lib.restore_latest_identity_from_usb(self.paths, self.usb)
        self.assertEqual(self.leftover_mount_points(), [self.mounted_at])
        self.assert_old_files_intact()

    def test_cl06_no_recursive_delete_near_the_mount_point(self) -> None:
        src = inspect.getsource(cfg_lib._usb_mount)
        self.assertNotIn("rmtree", src)
        self.assertNotIn("TemporaryDirectory", src)
        self.assertNotIn("subprocess", src)
        for fn in (
            cfg_lib.backup_identity_to_usb,
            cfg_lib.restore_latest_identity_from_usb,
            cfg_lib.inspect_latest_identity_on_usb,
        ):
            self.assertNotIn("TemporaryDirectory", inspect.getsource(fn))
            self.assertNotIn('"mount"', inspect.getsource(fn), "one mount helper for all three")


class UsbMountToolsTests(unittest.TestCase):
    # CL-06: the UsbMountTests that build an archive start the real tar with -I zstd. On a machine without
    # one of the two programs they have to skip, not error, and the tests that need neither still run.
    ARCHIVE_TESTS = {
        "test_cl06_backup_mounts_writes_unmounts_and_removes_the_mount_point",
        "test_cl06_busy_unmount_does_not_wipe_the_drive",
        "test_cl06_unmount_timeout_does_not_wipe_the_drive_or_mask_the_result",
        "test_cl06_restore_mounts_read_only_and_cleans_up",
        "test_cl06_restore_with_busy_unmount_succeeds_and_keeps_the_drive",
        "test_cl06_inspect_mounts_read_only_and_cleans_up",
        "test_cl06_inspect_with_busy_unmount_succeeds_and_keeps_the_drive",
        "test_cl06_restore_with_an_unmount_timeout_succeeds_and_keeps_the_drive",
        "test_cl06_inspect_with_an_unmount_timeout_succeeds_and_keeps_the_drive",
    }

    def test_archive_tests_skip_where_tar_or_zstd_is_missing(self) -> None:
        real_tar = shutil.which("tar")
        with tempfile.TemporaryDirectory() as td:
            search_paths = {"neither installed": Path(td) / "empty"}
            if real_tar:
                search_paths["tar without zstd"] = Path(td) / "tar-only"
            real_zstd = shutil.which("zstd")
            if real_zstd:
                search_paths["zstd without tar"] = Path(td) / "zstd-only"
            for label, bin_dir in search_paths.items():
                bin_dir.mkdir()
                if label == "tar without zstd":
                    (bin_dir / "tar").symlink_to(real_tar)
                if label == "zstd without tar":
                    (bin_dir / "zstd").symlink_to(real_zstd)
                result = unittest.TestResult()
                with mock.patch.dict(os.environ, {"PATH": str(bin_dir)}):
                    unittest.defaultTestLoader.loadTestsFromTestCase(UsbMountTests).run(result)
                with self.subTest(label):
                    self.assertEqual([trace for _, trace in result.errors + result.failures], [])
                    self.assertEqual({t._testMethodName for t, _ in result.skipped}, self.ARCHIVE_TESTS)
                    self.assertGreater(result.testsRun, len(result.skipped))


if __name__ == "__main__":
    unittest.main(verbosity=2)
