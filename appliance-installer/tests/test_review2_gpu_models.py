#!/usr/bin/env python3
"""Regression tests for the second review's GPU and model findings.

Covers S5-03, S5-04, S5-05, S5-06, S3-09, S3-13, S3-15 and the prefetch parts of CL-04 and S3-14.

Nothing here uses docker, the network or the running stack. The scripts are imported as modules with
their side effects stubbed, and the in-container prefetch snippet runs against a fake `keystone` package
inside a temporary directory.
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from unittest import mock

# The scripts under test are imported from their source trees, which must stay free of __pycache__.
sys.dont_write_bytecode = True

from test_appliance_installer import BIN_DIR, FILES_ROOT, INSTALLER_ROOT, load_module_from_path  # noqa: E402

# The live variants sit next to the installer on the build host. The repository does not carry that folder and
# publishes edited copies in host-overlay/scripts: a clone is tested on those (test_review2_kiosk.py holds the
# copies to the live scripts where both exist). A bundle on a new machine has neither.
LIVE_SCRIPTS = INSTALLER_ROOT.parent / "keystone" / "scripts"
if not (LIVE_SCRIPTS / "gpu-autoconfig.py").is_file():
    LIVE_SCRIPTS = INSTALLER_ROOT.parent / "host-overlay" / "scripts"

GPU_12GB = {
    "index": 0, "name": "RTX 5070", "uuid": "GPU-5070", "vram_mib": 12227.0, "bus_id": "01:00.0",
    "gen_cur": "4", "gen_max": "5", "width_cur": 16, "width_max": 16,
}
GPU_8GB = {
    "index": 1, "name": "RTX 4060", "uuid": "GPU-4060", "vram_mib": 8188.0, "bus_id": "04:00.0",
    "gen_cur": "4", "gen_max": "4", "width_cur": 4, "width_max": 8,
}
GPU_16GB = {
    "index": 2, "name": "RTX 5080", "uuid": "GPU-5080", "vram_mib": 16303.0, "bus_id": "05:00.0",
    "gen_cur": "5", "gen_max": "5", "width_cur": 16, "width_max": 16,
}

# Lines of blanks inside a section, as an editor that indents empty lines leaves them. A pattern that can read such
# a line in two ways needs some twenty seconds to find that a key is absent behind 28 of them.
BLANK_LINES = "    \n" * 28

VISION_OFF = textwrap.dedent(
    """\
    stt:
      provider: disabled
      model: keep
    vision:
      # captions need a second card

      provider: disabled  # until then
      model: none  # placeholder
    search:
      provider: disabled
      model: other
    """
)
VISION_SWITCHED = VISION_OFF.replace("  provider: disabled  # until then", "  provider: ollama  # until then").replace(
    "  model: none  # placeholder", "  model: qwen3.5:9b  # placeholder"
)
# (config.yaml before, the answer, config.yaml after; None for unchanged): what the automatic switch of
# vision.provider makes of each
VISION_SWITCH_CASES = (
    (VISION_OFF, True, VISION_SWITCHED),
    (VISION_SWITCHED, False, None),
    # the search for a disabled provider fails behind the lines of blanks
    ("vision:\n  provider: ollama\n" + BLANK_LINES + "  model: m\nsearch:\n  provider: disabled\n", False, None),
    # no provider at all
    ("vision:\n" + BLANK_LINES + "  model: m\nsearch:\n  provider: disabled\n", False, None),
    # switched, and no model to replace behind the lines of blanks
    (
        "vision:\n  provider: disabled\n" + BLANK_LINES + "search:\n  model: other\n",
        True,
        "vision:\n  provider: ollama\n" + BLANK_LINES + "search:\n  model: other\n",
    ),
)

REQUIRED_WHISPER = "Systran/faster-whisper-large-v3"
TURBO_WHISPER = "deepdml/faster-whisper-large-v3-turbo-ct2"

WARMUP_CONFIG = textwrap.dedent(
    """\
    stt:
      enabled: true
      backend: openai
      model: Systran/faster-whisper-large-v3
    vision:
      provider: ollama
      model: qwen3.5:9b
    """
)

# Stand-in for the Keystone package inside the image: same entry points as the prefetch snippet uses,
# no network. FAKE_KS_FAIL selects the step that fails (or, with "hang", the download that never
# finishes), FAKE_KS_LOG records detector downloads.
FAKE_KEYSTONE = {
    "__init__.py": """
        from pathlib import Path

        def put(model_dir, name):
            target = Path(model_dir) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"model")
    """,
    "aiport_detector.py": """
        import hashlib
        import os
        import time
        from pathlib import Path

        CONTENT = {name: name.encode() * 400_000 for name in ("dfine_x", "yolox_x")}
        YOLOX_URLS = {name: (f"http://model-host.invalid/{name}.onnx", 640) for name in CONTENT}
        YOLOX_SHA256 = {name: hashlib.sha256(data).hexdigest() for name, data in CONTENT.items()}

        def _download_verified(url, dest, expected_sha256):
            with open(os.environ["FAKE_KS_LOG"], "a", encoding="utf-8") as log:
                log.write(Path(dest).name + "\\n")
            if os.environ.get("FAKE_KS_FAIL") == "download":
                raise OSError("model host unreachable")
            if os.environ.get("FAKE_KS_FAIL") == "hang":
                Path(str(dest) + ".part").write_bytes(b"partial download")
                time.sleep(300)
            Path(dest).write_bytes(CONTENT[Path(dest).stem])
    """,
    "aiport_package.py": """
        from . import put

        def ensure_package_model(model_dir, quantization="int8", auto_download=True):
            put(model_dir, "dfine_x_obj365_fp16.onnx")
    """,
    "face.py": """
        from . import put

        DETECTOR_MODELS = {"scrfd_10g": "det_10g.onnx"}
        RECOGNIZER_MODELS = {"w600k_r50": "w600k_r50.onnx"}

        def ensure_face_model(spec, model_dir, auto_download=True):
            put(model_dir, spec)
    """,
    "enhancer.py": """
        from . import put

        class Spec:
            def __init__(self, name, filename):
                self.name = name
                self.filename = filename

        GFPGAN_V14 = Spec("gfpgan-v1.4", "GFPGANv1.4.onnx")
        PLATE_SR_X4 = Spec("realesr-general-x4v3", "model.onnx")

        def ensure_enhance_model(spec, model_dir, auto_download=True):
            put(model_dir, spec.filename)
    """,
    "lpr.py": """
        import os
        from pathlib import Path

        from . import put

        PLATE_DETECTORS = {"yolox_s": "yolox_plates_s.onnx"}
        PLATE_OCR_MODELS = {"cct_s_v2": "cct_s_v2_global.onnx"}

        def ensure_lpr_model(spec, model_dir, auto_download=True):
            # Like the real helper: the folder exists before the download can fail.
            Path(model_dir).mkdir(parents=True, exist_ok=True)
            if os.environ.get("FAKE_KS_FAIL") == "lpr":
                raise RuntimeError("SHA-256 mismatch for " + spec)
            put(model_dir, spec)
    """,
    "config.py": """
        class EmbeddingsConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
    """,
    "embedder.py": """
        from . import put

        class ClipOnnxEmbedder:
            def __init__(self, config):
                self.config = config

            def _ensure_files_sync(self):
                for name in ("tokenizer.json", "onnx/text_model_fp16.onnx", "onnx/vision_model_fp16.onnx"):
                    put(self.config.model_dir, name)
    """,
    "aiport_audio.py": """
        from . import put

        def ensure_silero_vad_model(model_dir, auto_download=True):
            put(model_dir, "silero_vad.onnx")

        def ensure_yamnet_model(model_dir, auto_download=True):
            put(model_dir, "yamnet.onnx")
    """,
}


def detector_bytes(variant: str) -> bytes:
    return variant.encode() * 400_000


@contextlib.contextmanager
def quiet():
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        yield out, err


class ApplianceGpuAutoconfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ga = load_module_from_path("review2_appliance_gpu_autoconfig", BIN_DIR / "gpu-autoconfig.py")

    def run_main(self, env_lines: list[str], gpus: list[dict], *flags: str) -> dict[str, str]:
        self.writes: list[dict[str, str]] = []  # what this run handed to update_env_vars
        real_update = self.ga.update_env_vars

        def recording_update(env_path: Path, updates: dict[str, str]) -> None:
            self.writes.append(dict(updates))
            real_update(env_path, updates)

        with tempfile.TemporaryDirectory() as td:
            kdir = Path(td)
            # A set advertise address keeps the run away from the LAN lookup, which is not under test.
            self.env_before = "\n".join(["KEYSTONE_DEVICE_ADVERTISE_IP=192.0.2.9", *env_lines]) + "\n"
            (kdir / ".env").write_text(self.env_before, encoding="utf-8")
            with (
                mock.patch.object(self.ga, "refresh_cdi", lambda dry_run=False: None),
                mock.patch.object(self.ga, "query_installed_gpus", lambda: [dict(g) for g in gpus]),
                mock.patch.object(self.ga, "detect_lan_ip_toward", lambda host: "", create=True),
                mock.patch.object(self.ga, "update_env_vars", recording_update),
                mock.patch.object(sys, "argv", ["keystone-gpu-autoconfig", "--keystone-dir", str(kdir), *flags]),
                quiet(),
            ):
                self.assertEqual(self.ga.main(), 0)
            self.env_after = (kdir / ".env").read_text(encoding="utf-8")
            return self.ga.read_env_map(kdir / ".env")

    def test_s5_03_explicit_whisper_pin_beats_hardware_default(self) -> None:
        # One 12 GB card: the hardware default is int8_float16 with a 300 s unload.
        env = self.run_main(["WHISPER_COMPUTE_PIN=float16"], [GPU_12GB])
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "float16")
        self.assertEqual(env["WHISPER_MODEL_TTL"], "300")
        self.assertEqual(env["WHISPER_COMPUTE_PIN"], "float16")

        # 12 GB plus 8 GB: the hardware default is float16, kept resident.
        env = self.run_main(["WHISPER_COMPUTE_PIN=int8_float16"], [GPU_12GB, GPU_8GB])
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "int8_float16")
        self.assertEqual(env["WHISPER_MODEL_TTL"], "-1")

    def test_s5_03_auto_missing_or_unknown_pin_keeps_hardware_default(self) -> None:
        for pin_line in (["WHISPER_COMPUTE_PIN=auto"], [], ["WHISPER_COMPUTE_PIN=float32"]):
            with self.subTest(pin=pin_line):
                stale = ["WHISPER_COMPUTE_TYPE=float16", *pin_line]
                self.assertEqual(self.run_main(stale, [GPU_12GB])["WHISPER_COMPUTE_TYPE"], "int8_float16")
                stale = ["WHISPER_COMPUTE_TYPE=int8_float16", *pin_line]
                self.assertEqual(self.run_main(stale, [GPU_12GB, GPU_8GB])["WHISPER_COMPUTE_TYPE"], "float16")

    def test_a_quoted_value_in_env_is_read_as_the_settings_library_and_compose_read_it(self) -> None:
        import keystone_config_lib as cfg_lib  # the reader the tty1 console and the command line use

        with tempfile.TemporaryDirectory() as td:
            env = Path(td) / ".env"
            env.write_text(
                'KEYSTONE_GPU_PIN_MODE="manual"\n'
                "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO='1'\n"
                'ONE_QUOTE="\n'
                "MIXED=\"a'\n"
                'INSIDE=a"b\n'
                "EMPTY=''\n"
                '  SPACED =  "x y"  \n'
                "# COMMENT=\"no\"\n"
                "PLAIN=plain\n",
                encoding="utf-8",
            )
            got = self.ga.read_env_map(env)
            self.assertEqual(got, cfg_lib.read_env_map(env))
        self.assertEqual(
            got,
            {
                "KEYSTONE_GPU_PIN_MODE": "manual", "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO": "1", "ONE_QUOTE": '"',
                "MIXED": "\"a'", "INSIDE": 'a"b', "EMPTY": "", "SPACED": "x y", "PLAIN": "plain",
            },
        )
        # The consequence: manual pins written with quotes by hand stay manual, as tty1 shows them.
        quoted = ['KEYSTONE_GPU_PIN_MODE="manual"', "KEYSTONE_VISIBLE_DEVICES=GPU-5070", "OLLAMA_VISIBLE_DEVICES=all",
                  "WHISPER_VISIBLE_DEVICES=GPU-5070", "WHISPER_COMPUTE_PIN=float16", "WHISPER_COMPUTE_TYPE=float16"]
        self.run_main(quoted, [GPU_12GB])
        self.assertEqual(self.writes, [], "nothing is reassigned")
        self.assertEqual(self.env_after, self.env_before)

    def test_s5_03_pin_also_wins_when_manual_policy_falls_back_to_auto(self) -> None:
        manual = [
            "KEYSTONE_GPU_PIN_MODE=manual",
            "KEYSTONE_VISIBLE_DEVICES=GPU-removed",
            "OLLAMA_VISIBLE_DEVICES=GPU-5070",
            "WHISPER_VISIBLE_DEVICES=GPU-5070",
            "WHISPER_COMPUTE_PIN=float16",
        ]
        env = self.run_main(manual, [GPU_12GB])
        self.assertEqual(env["KEYSTONE_VISIBLE_DEVICES"], "GPU-5070")
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "float16")

    @staticmethod
    def manual_pins(keystone: str, whisper: str, *more: str) -> list[str]:
        return [
            "KEYSTONE_GPU_PIN_MODE=manual",
            f"KEYSTONE_VISIBLE_DEVICES={keystone}",
            "OLLAMA_VISIBLE_DEVICES=all",
            f"WHISPER_VISIBLE_DEVICES={whisper}",
            *more,
        ]

    def test_s5_03_manual_pins_apply_an_explicit_whisper_pin(self) -> None:
        # One 12 GB card shared with Keystone: "auto" would give int8_float16.
        env = self.run_main(
            self.manual_pins(
                "GPU-5070", "GPU-5070", "WHISPER_COMPUTE_PIN=float16", "WHISPER_COMPUTE_TYPE=int8_float16", "WHISPER_MODEL_TTL=300"
            ),
            [GPU_12GB],
        )
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "float16")
        self.assertEqual(self.writes, [{"WHISPER_COMPUTE_TYPE": "float16"}])
        # Nothing else moves in this branch: the pins, the unload time and the pin itself stay.
        self.assertEqual(env["WHISPER_MODEL_TTL"], "300")
        self.assertEqual(env["WHISPER_COMPUTE_PIN"], "float16")
        self.assertEqual(env["KEYSTONE_GPU_PIN_MODE"], "manual")
        self.assertEqual(env["WHISPER_VISIBLE_DEVICES"], "GPU-5070")
        self.assertNotIn("KEYSTONE_AUTOCONFIG_MODE", env)

        # A dedicated 12 GB card: "auto" would give float16.
        env = self.run_main(
            self.manual_pins("GPU-4060", "GPU-5070", "WHISPER_COMPUTE_PIN=int8_float16", "WHISPER_COMPUTE_TYPE=float16"),
            [GPU_12GB, GPU_8GB],
        )
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "int8_float16")
        self.assertNotIn("WHISPER_MODEL_TTL", env)

        # The pin is also applied when .env has no WHISPER_COMPUTE_TYPE line yet.
        env = self.run_main(self.manual_pins("GPU-5070", "GPU-5070", "WHISPER_COMPUTE_PIN=float16"), [GPU_12GB])
        self.assertEqual(env["WHISPER_COMPUTE_TYPE"], "float16")

    def test_s5_03_manual_pins_auto_follows_the_card_whisper_is_pinned_to(self) -> None:
        two = [GPU_12GB, GPU_8GB]
        cases = (
            # (what, Keystone pin, Whisper pin, installed cards, pin line, expected precision)
            ("dedicated 12 GB", "GPU-4060", "GPU-5070", two, "WHISPER_COMPUTE_PIN=auto", "float16"),
            ("12 GB shared with Keystone", "GPU-5070", "GPU-5070", two, "WHISPER_COMPUTE_PIN=auto", "int8_float16"),
            ("12 GB, Keystone on all cards", "all", "GPU-5070", two, "WHISPER_COMPUTE_PIN=auto", "int8_float16"),
            ("Whisper on all cards, 12 + 8 GB", "GPU-4060", "all", two, "WHISPER_COMPUTE_PIN=auto", "int8_float16"),
            ("dedicated 8 GB", "GPU-5070", "GPU-4060", two, "WHISPER_COMPUTE_PIN=auto", "int8_float16"),
            ("16 GB shared with Keystone", "GPU-5080", "GPU-5080", [GPU_16GB], "WHISPER_COMPUTE_PIN=auto", "float16"),
            ("Whisper on all cards, one 16 GB", "all", "all", [GPU_16GB], "WHISPER_COMPUTE_PIN=auto", "float16"),
            ("Whisper on all cards, 16 + 12 GB", "GPU-5080", "all", [GPU_16GB, GPU_12GB], "WHISPER_COMPUTE_PIN=auto", "int8_float16"),
            ("unknown value counts as auto", "GPU-4060", "GPU-5070", two, "WHISPER_COMPUTE_PIN=float32", "float16"),
            ("empty value counts as auto", "GPU-5070", "GPU-5070", two, "WHISPER_COMPUTE_PIN=", "int8_float16"),
        )
        for what, ks_pin, wh_pin, gpus, pin_line, expected in cases:
            with self.subTest(what):
                stale = "int8_float16" if expected == "float16" else "float16"
                env = self.run_main(self.manual_pins(ks_pin, wh_pin, pin_line, f"WHISPER_COMPUTE_TYPE={stale}"), gpus)
                self.assertEqual(env["WHISPER_COMPUTE_TYPE"], expected)
                self.assertEqual(self.writes, [{"WHISPER_COMPUTE_TYPE": expected}])
                self.assertNotIn("WHISPER_MODEL_TTL", env)

    def test_s5_03_manual_pins_without_the_pin_key_keep_the_existing_precision(self) -> None:
        # An .env from before WHISPER_COMPUTE_PIN existed: the value may be the operator's own choice.
        cases = (
            # "auto" would give int8_float16 here, and float16 in the second case.
            (self.manual_pins("GPU-5070", "GPU-5070", "WHISPER_COMPUTE_TYPE=float16"), [GPU_12GB]),
            (self.manual_pins("GPU-4060", "GPU-5070", "WHISPER_COMPUTE_TYPE=int8_float16"), [GPU_12GB, GPU_8GB]),
            (self.manual_pins("GPU-5070", "GPU-5070"), [GPU_12GB]),
        )
        for env_lines, gpus in cases:
            with self.subTest(env=env_lines[4:]):
                self.run_main(env_lines, gpus)
                self.assertEqual(self.writes, [])
                self.assertEqual(self.env_after, self.env_before)

    def test_s5_03_manual_pins_write_nothing_under_dry_run_or_when_already_right(self) -> None:
        shared = [GPU_12GB]
        dedicated = [GPU_12GB, GPU_8GB]
        cases = (
            # (what, .env lines, installed cards, flags)
            ("dry run, explicit pin", self.manual_pins("GPU-5070", "GPU-5070", "WHISPER_COMPUTE_PIN=float16", "WHISPER_COMPUTE_TYPE=int8_float16"), shared, ["--dry-run"]),
            ("dry run, auto", self.manual_pins("GPU-4060", "GPU-5070", "WHISPER_COMPUTE_PIN=auto", "WHISPER_COMPUTE_TYPE=int8_float16"), dedicated, ["--dry-run"]),
            ("explicit pin already applied", self.manual_pins("GPU-5070", "all", "WHISPER_COMPUTE_PIN=float16", "WHISPER_COMPUTE_TYPE=float16"), shared, []),
            ("auto already right, shared", self.manual_pins("GPU-5070", "GPU-5070", "WHISPER_COMPUTE_PIN=auto", "WHISPER_COMPUTE_TYPE=int8_float16"), shared, []),
            ("auto already right, dedicated", self.manual_pins("GPU-4060", "GPU-5070", "WHISPER_COMPUTE_PIN=auto", "WHISPER_COMPUTE_TYPE=float16"), dedicated, []),
        )
        for what, env_lines, gpus, flags in cases:
            with self.subTest(what):
                self.run_main(env_lines, gpus, *flags)
                self.assertEqual(self.writes, [])
                self.assertEqual(self.env_after, self.env_before)

    def test_s5_06_failing_gpu_query_reports_no_gpus(self) -> None:
        failures = (
            subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5),
            PermissionError(13, "Permission denied"),
            FileNotFoundError(2, "No such file or directory"),
        )
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                with mock.patch.object(self.ga.subprocess, "run", side_effect=failure):
                    self.assertEqual(self.ga.query_installed_gpus(), [])

    def test_s5_06_unusable_nvidia_smi_ends_with_warning_and_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_bin = Path(td) / "bin"
            fake_bin.mkdir()
            # Present but not executable: exec fails with EACCES, which is not FileNotFoundError.
            (fake_bin / "nvidia-smi").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            (fake_bin / "nvidia-smi").chmod(0o644)
            res = subprocess.run(
                [sys.executable, "-B", str(BIN_DIR / "gpu-autoconfig.py"), "--dry-run", "--keystone-dir", td],
                capture_output=True,
                text=True,
                env={**os.environ, "PATH": str(fake_bin)},
                timeout=60,
            )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("no NVIDIA GPUs detected", res.stderr)
        self.assertNotIn("Traceback", res.stderr)


    def test_vision_switch_changes_the_vision_section_only_and_does_not_stall(self) -> None:
        for number, (before, answer, after) in enumerate(VISION_SWITCH_CASES):
            with self.subTest(case=number), tempfile.TemporaryDirectory() as td:
                config = Path(td) / "config.yaml"
                state = Path(td) / "state"
                state.mkdir()
                config.write_text(before, encoding="utf-8")
                config.chmod(0o640)
                started = time.perf_counter()
                self.assertIs(self.ga.maybe_auto_enable_vision(config, state, GPU_12GB, is_dedicated_gpu=True), answer)
                self.assertLess(time.perf_counter() - started, 2.0)
                self.assertEqual(config.read_text(encoding="utf-8"), before if after is None else after)
                self.assertEqual(config.stat().st_mode & 0o777, 0o640)
                self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["config.yaml", "state"])
                # once only: the marker keeps a later run from switching a provider that the operator turned off again
                self.assertEqual([p.name for p in state.iterdir()], [".vision-auto-enabled"])
                config.write_text(VISION_OFF, encoding="utf-8")
                self.assertIs(self.ga.maybe_auto_enable_vision(config, state, GPU_12GB, is_dedicated_gpu=True), False)
                self.assertEqual(config.read_text(encoding="utf-8"), VISION_OFF)

    def test_vision_switch_needs_a_card_that_is_large_enough(self) -> None:
        for gpu, dedicated in ((GPU_8GB, True), (GPU_12GB, False)):
            with self.subTest(gpu=gpu["name"], dedicated=dedicated), tempfile.TemporaryDirectory() as td:
                config = Path(td) / "config.yaml"
                (Path(td) / "state").mkdir()
                config.write_text(VISION_OFF, encoding="utf-8")
                self.assertIs(self.ga.maybe_auto_enable_vision(config, Path(td) / "state", gpu, is_dedicated_gpu=dedicated), False)
                self.assertEqual(config.read_text(encoding="utf-8"), VISION_OFF)
                self.assertEqual(list((Path(td) / "state").iterdir()), [])


class LiveGpuAutoconfigTests(unittest.TestCase):
    """The live variant hardcodes the production directory: imported and stubbed, never executed."""

    def setUp(self) -> None:
        script = LIVE_SCRIPTS / "gpu-autoconfig.py"
        if not script.is_file():
            self.skipTest(f"no live gpu-autoconfig next to this installer ({script})")
        self.ga = load_module_from_path("review2_live_gpu_autoconfig", script)

    def test_s5_06_failing_gpu_query_reports_no_gpus(self) -> None:
        failures = (
            subprocess.TimeoutExpired(cmd="/usr/bin/nvidia-smi", timeout=5),
            FileNotFoundError(2, "No such file or directory"),
        )
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                with mock.patch.object(self.ga.subprocess, "run", side_effect=failure):
                    self.assertEqual(self.ga.query_installed_gpus(), [])

    def vision_sandbox(self, td: str, before: str) -> tuple[Path, dict[str, Path]]:
        """Every path of the live script moved below td, with config.yaml and an empty state folder there."""
        real_root = self.ga.KEYSTONE_DIR
        sandbox = Path(td).resolve()
        repointed = {
            name: sandbox / value.relative_to(real_root)
            for name, value in vars(self.ga).items()
            if isinstance(value, Path) and (value == real_root or real_root in value.parents)
        }
        self.assertLessEqual({"KEYSTONE_DIR", "CONFIG_PATH", "STATE_DIR", "AUTO_VISION_MARKER"}, set(repointed))
        repointed["STATE_DIR"].mkdir(parents=True)
        repointed["CONFIG_PATH"].write_text(before, encoding="utf-8")
        return sandbox, repointed

    def switch_vision(self, sandbox: Path, gpu: dict) -> bool:
        # The function writes config.yaml and a marker where these names point: never outside the sandbox.
        for name in ("CONFIG_PATH", "STATE_DIR", "AUTO_VISION_MARKER"):
            self.assertIn(sandbox, getattr(self.ga, name).parents, name)
        return self.ga.maybe_auto_enable_vision_for_dual_gpu(gpu)

    def test_vision_switch_changes_the_vision_section_only_and_does_not_stall(self) -> None:
        for number, (before, answer, after) in enumerate(VISION_SWITCH_CASES):
            with self.subTest(case=number), tempfile.TemporaryDirectory() as td:
                sandbox, repointed = self.vision_sandbox(td, before)
                with mock.patch.multiple(self.ga, **repointed):
                    started = time.perf_counter()
                    self.assertIs(self.switch_vision(sandbox, GPU_12GB), answer)
                    self.assertLess(time.perf_counter() - started, 2.0)
                    self.assertEqual(repointed["CONFIG_PATH"].read_text(encoding="utf-8"), before if after is None else after)
                    self.assertEqual(sorted(p.name for p in sandbox.iterdir()), ["config.yaml", "state"])
                    # The marker is written once a provider is on, by this run or before it; with no provider
                    # in the section the next run looks again.
                    marked = [p.name for p in repointed["STATE_DIR"].iterdir()]
                    self.assertEqual(marked, [] if number == 3 else [repointed["AUTO_VISION_MARKER"].name])
                    if marked:  # once only: a provider that the operator turned off again stays off
                        repointed["CONFIG_PATH"].write_text(VISION_OFF, encoding="utf-8")
                        self.assertIs(self.switch_vision(sandbox, GPU_12GB), False)
                        self.assertEqual(repointed["CONFIG_PATH"].read_text(encoding="utf-8"), VISION_OFF)

    def test_vision_switch_needs_a_card_that_is_large_enough(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sandbox, repointed = self.vision_sandbox(td, VISION_OFF)
            with mock.patch.multiple(self.ga, **repointed):
                self.assertIs(self.switch_vision(sandbox, GPU_8GB), False)
                self.assertEqual(repointed["CONFIG_PATH"].read_text(encoding="utf-8"), VISION_OFF)
                self.assertEqual(list(repointed["STATE_DIR"].iterdir()), [])

    def test_s5_06_main_degrades_to_warning_without_touching_env(self) -> None:
        real_root = self.ga.KEYSTONE_DIR
        with tempfile.TemporaryDirectory() as td:
            sandbox = Path(td)
            repointed = {
                name: sandbox / value.relative_to(real_root)
                for name, value in vars(self.ga).items()
                if isinstance(value, Path) and (value == real_root or real_root in value.parents)
            }
            self.assertLessEqual(
                {"KEYSTONE_DIR", "ENV_PATH", "CONFIG_PATH", "STATE_DIR", "TOPOLOGY_JSON", "AUTO_VISION_MARKER"},
                set(repointed),
            )
            env_text = "KEYSTONE_VISIBLE_DEVICES=GPU-old\n"
            repointed["ENV_PATH"].write_text(env_text, encoding="utf-8")
            with (
                mock.patch.multiple(self.ga, refresh_cdi=lambda: None, **repointed),
                mock.patch.object(self.ga, "update_env_vars", side_effect=AssertionError(".env must stay untouched")),
                mock.patch.object(
                    self.ga.subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=5)
                ),
                quiet() as (_out, err),
            ):
                self.assertEqual(self.ga.main(), 0)
            self.assertIn("no NVIDIA GPUs detected", err.getvalue())
            self.assertEqual(repointed["ENV_PATH"].read_text(encoding="utf-8"), env_text)


class VramWarmupExitStatusTests(unittest.TestCase):
    def load(self, script: Path, name: str):
        if not script.is_file():
            self.skipTest(f"{script} is not part of this tree")
        return load_module_from_path(name, script)

    def run_main(self, mod, config_text: str, whisper_ok: bool, ollama_ok: bool, ample_vram: bool = True):
        calls: list[str] = []

        def fake_whisper(model: str) -> bool:
            calls.append(f"whisper:{model}")
            return whisper_ok

        def fake_ollama(model: str) -> bool:
            calls.append(f"ollama:{model}")
            return ollama_ok

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.yaml").write_text(config_text, encoding="utf-8")
            with (
                mock.patch.object(mod, "warmup_whisper", fake_whisper),
                mock.patch.object(mod, "warmup_ollama", fake_ollama),
                # Only the appliance variant has the VRAM gate; create=True covers the live one.
                mock.patch.object(mod, "_has_ample_vram_for_eager_resident", lambda: ample_vram, create=True),
                mock.patch.object(mod.urllib.request, "urlopen", side_effect=AssertionError("no network in tests")),
                mock.patch.object(sys, "argv", ["keystone-vram-warmup", "--keystone-dir", td]),
                quiet(),
            ):
                return mod.main(), calls

    def check_exit_status(self, mod) -> None:
        both = ["whisper:Systran/faster-whisper-large-v3", "ollama:qwen3.5:9b"]
        self.assertEqual(self.run_main(mod, WARMUP_CONFIG, True, True), (0, both))
        # A failed step gives exit 1, and the other step is still attempted.
        self.assertEqual(self.run_main(mod, WARMUP_CONFIG, False, True), (1, both))
        self.assertEqual(self.run_main(mod, WARMUP_CONFIG, True, False), (1, both))
        self.assertEqual(self.run_main(mod, WARMUP_CONFIG, False, False), (1, both))
        # Nothing configured to warm up is not a failure.
        nothing = "stt:\n  enabled: false\nvision:\n  provider: disabled\n"
        self.assertEqual(self.run_main(mod, nothing, False, False), (0, []))

    def check_a_server_on_another_machine_is_left_alone(self, mod) -> None:
        both = ["whisper:Systran/faster-whisper-large-v3", "ollama:qwen3.5:9b"]

        def config(stt_url: str | None, vision_url: str | None) -> str:
            text = WARMUP_CONFIG
            if stt_url is not None:
                text = text.replace("  backend: openai\n", f"  backend: openai\n  base_url: {stt_url}\n")
            if vision_url is not None:
                text = text.replace("  provider: ollama\n", f"  provider: ollama\n  base_url: {vision_url}\n")
            return text

        # Local in every way of writing it: both are warmed, and a failure is still a failure.
        for stt_url, vision_url in (
            ("http://127.0.0.1:8000/v1", "http://127.0.0.1:11434"),
            ("http://localhost:8000/v1", "http://localhost:11434"),
            ('"http://127.0.0.1:8000/v1"', "'http://[::1]:11434'"),
            ("http://127.0.0.2:8000/v1 # the same box", "http://127.0.0.1:11434/"),
            # This machine as well: a connection to 0.0.0.0 ends at a port published on 127.0.0.1, and the resolver
            # reads 127.1, 0 and 2130706433 as addresses.
            ("http://0.0.0.0:8000/v1", "http://0.0.0.0:11434"),
            ("http://127.1:8000/v1", "http://0:11434"),
            ("http://2130706433:8000/v1", "http://0x7f.0.0.1:11434"),
            ("", ""),
            (None, None),
        ):
            with self.subTest(stt=stt_url, vision=vision_url):
                self.assertEqual(self.run_main(mod, config(stt_url, vision_url), True, True), (0, both))
                self.assertEqual(self.run_main(mod, config(stt_url, vision_url), False, False), (1, both))
        # Another machine: the local server is not asked, and its refusal cannot turn the reload amber.
        for remote in ("http://192.0.2.20:11434", "http://gpu-box:11434", "https://[2001:db8::20]:11434", "http://192.0.2.20", "http://1:11434", "http://10.1:11434"):
            with self.subTest(vision=remote):
                self.assertEqual(self.run_main(mod, config(None, remote), False, False), (1, both[:1]))
                self.assertEqual(self.run_main(mod, config(None, remote), True, False), (0, both[:1]))
            with self.subTest(stt=remote):
                self.assertEqual(self.run_main(mod, config(f"{remote}/v1", None), False, True), (0, both[1:]))
                self.assertEqual(self.run_main(mod, config(f"{remote}/v1", "http://192.0.2.9:11434"), False, False), (0, []))
        # What is no address at all is handled as before: warmed, and counted.
        for odd in ("http://[::1", "not a url", "11434"):
            with self.subTest(vision=odd):
                self.assertEqual(self.run_main(mod, config(None, odd), True, False), (1, both))

    def check_a_skipped_server_is_named_in_the_log(self, mod) -> None:
        text = WARMUP_CONFIG.replace("  provider: ollama\n", "  provider: ollama\n  base_url: http://192.0.2.20:11434\n")
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.yaml").write_text(text, encoding="utf-8")
            with (
                mock.patch.object(mod, "warmup_whisper", lambda model: True),
                mock.patch.object(mod, "warmup_ollama", lambda model: self.fail("the local Ollama was asked")),
                mock.patch.object(mod, "_has_ample_vram_for_eager_resident", lambda: True, create=True),
                mock.patch.object(mod.urllib.request, "urlopen", side_effect=AssertionError("no network in tests")),
                mock.patch.object(sys, "argv", ["keystone-vram-warmup", "--keystone-dir", td]),
                quiet() as (out, _err),
            ):
                self.assertEqual(mod.main(), 0)
            self.assertEqual(
                out.getvalue().splitlines(),
                ["vram-warmup: vision.base_url names another machine; nothing to pre-warm here for vision"],
            )
        text = WARMUP_CONFIG.replace("  backend: openai\n", "  backend: openai\n  base_url: http://192.0.2.20:8000/v1\n")
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.yaml").write_text(text, encoding="utf-8")
            with (
                mock.patch.object(mod, "warmup_whisper", lambda model: self.fail("the local Whisper was asked")),
                mock.patch.object(mod, "warmup_ollama", lambda model: True),
                mock.patch.object(mod, "_has_ample_vram_for_eager_resident", lambda: True, create=True),
                mock.patch.object(mod.urllib.request, "urlopen", side_effect=AssertionError("no network in tests")),
                mock.patch.object(sys, "argv", ["keystone-vram-warmup", "--keystone-dir", td]),
                quiet() as (out, _err),
            ):
                self.assertEqual(mod.main(), 0)
            self.assertEqual(
                out.getvalue().splitlines(),
                ["vram-warmup: stt.base_url names another machine; nothing to pre-warm here for speech"],
            )

    def check_the_lookup_does_not_stall_on_lines_of_blanks(self, mod) -> None:
        # A line of blanks inside a section must be read in one way only. Read in two, the time to find that a key
        # is absent doubles with every such line, at every start and reload.
        text = "stt:\n" + BLANK_LINES + "  enabled: true\nvision:\n" + "\t\n \n\n   \n" * 7 + "  provider: ollama\n"
        started = time.perf_counter()
        self.assertEqual(mod._read_yaml_scalar(text, "stt", "base_url", "absent"), "absent")
        self.assertEqual(mod._read_yaml_scalar(text, "vision", "base_url", "absent"), "absent")
        self.assertLess(time.perf_counter() - started, 2.0)
        # ... and such lines still do not hide the keys behind them
        self.assertEqual(mod._read_yaml_scalar(text, "stt", "enabled"), "true")
        self.assertEqual(mod._read_yaml_scalar(text, "vision", "provider"), "ollama")
        self.assertEqual(mod._read_yaml_scalar("stt:\n \n\t\n  \n  model: m  # note\nvision:\n  model: v\n", "stt", "model"), "m")
        self.assertEqual(mod._read_yaml_scalar("stt:\n  enabled: true\nvision:\n  model: v\n", "stt", "model", "absent"), "absent")

    def test_appliance_warmup_lookup_does_not_stall_on_lines_of_blanks(self) -> None:
        self.check_the_lookup_does_not_stall_on_lines_of_blanks(self.load(BIN_DIR / "vram-warmup.py", "review4_appliance_vram_warmup_lookup"))

    def test_live_warmup_lookup_does_not_stall_on_lines_of_blanks(self) -> None:
        self.check_the_lookup_does_not_stall_on_lines_of_blanks(self.load(LIVE_SCRIPTS / "vram-warmup.py", "review4_live_vram_warmup_lookup"))

    def test_appliance_warmup_leaves_a_server_on_another_machine_alone(self) -> None:
        mod = self.load(BIN_DIR / "vram-warmup.py", "review3_appliance_vram_warmup_remote")
        self.check_a_server_on_another_machine_is_left_alone(mod)
        self.check_a_skipped_server_is_named_in_the_log(mod)

    def test_live_warmup_leaves_a_server_on_another_machine_alone(self) -> None:
        mod = self.load(LIVE_SCRIPTS / "vram-warmup.py", "review3_live_vram_warmup_remote")
        self.check_a_server_on_another_machine_is_left_alone(mod)
        self.check_a_skipped_server_is_named_in_the_log(mod)

    def test_s5_04_appliance_warmup_reports_failed_steps(self) -> None:
        mod = self.load(BIN_DIR / "vram-warmup.py", "review2_appliance_vram_warmup")
        self.check_exit_status(mod)
        # The deliberate skip on a single small GPU stays a success and attempts nothing.
        self.assertEqual(self.run_main(mod, WARMUP_CONFIG, False, False, ample_vram=False), (0, []))

    def test_s5_04_live_warmup_reports_failed_steps(self) -> None:
        mod = self.load(LIVE_SCRIPTS / "vram-warmup.py", "review2_live_vram_warmup")
        self.check_exit_status(mod)

    def check_unreachable_servers_are_named(self, mod) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.yaml").write_text(WARMUP_CONFIG, encoding="utf-8")
            with (
                mock.patch.object(mod, "_wait_url", lambda url, timeout_s=0.0: False),
                mock.patch.object(mod, "_has_ample_vram_for_eager_resident", lambda: True, create=True),
                mock.patch.object(mod.urllib.request, "urlopen", side_effect=AssertionError("no network in tests")),
                mock.patch.object(sys, "argv", ["keystone-vram-warmup", "--keystone-dir", td]),
                quiet() as (out, _err),
            ):
                self.assertEqual(mod.main(), 1)
        # Exit 1 never comes without a line that says which server did not answer.
        self.assertEqual(
            out.getvalue().splitlines(),
            [
                "vram-warmup: keystone-whisper (:8000) not reachable yet",
                "vram-warmup: keystone-ollama (:11434) not reachable yet",
            ],
        )

    def test_s5_04_appliance_warmup_names_a_server_that_is_not_reachable(self) -> None:
        self.check_unreachable_servers_are_named(self.load(BIN_DIR / "vram-warmup.py", "review2_appliance_vram_warmup_down"))

    def test_s5_04_live_warmup_names_a_server_that_is_not_reachable(self) -> None:
        self.check_unreachable_servers_are_named(self.load(LIVE_SCRIPTS / "vram-warmup.py", "review2_live_vram_warmup_down"))


class AiPortComposeTests(unittest.TestCase):
    def test_s5_05_second_aiport_uses_the_prefetched_models(self) -> None:
        text = (FILES_ROOT / "compose/docker-compose.aiport.yml").read_text(encoding="utf-8")
        active = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        stripped = [ln.strip() for ln in active]

        detector = "KEYSTONE_AIPORT_DETECTOR_VARIANT: ${KEYSTONE_AIPORT_DETECTOR_VARIANT:-dfine_x}"
        package = "KEYSTONE_AIPORT_PACKAGE_QUANTIZATION: ${KEYSTONE_AIPORT_PACKAGE_QUANTIZATION:-x_fp16}"
        self.assertIn(detector, stripped)
        self.assertIn(package, stripped)

        # Both keys belong to the service's environment mapping, next to the existing ones.
        def indent_of(entry: str) -> int:
            line = active[stripped.index(entry)]
            return len(line) - len(line.lstrip())

        env_start = stripped.index("environment:")
        env_end = stripped.index("networks:", env_start)
        for entry in (detector, package):
            self.assertTrue(env_start < stripped.index(entry) < env_end, entry)
            self.assertEqual(indent_of(entry), indent_of('KEYSTONE_AIPORT_ENABLED: "true"'))

        # The defaults have to be models the prefetch really downloads into the read-only models mount.
        self.assertIn("- ./state/models:/state/models:ro", stripped)
        pm = load_module_from_path("review2_prefetch_for_compose", BIN_DIR / "prefetch-models.py")
        self.assertIn('for variant in ("dfine_x", "yolox_x")', pm.CONTAINER_PREFETCH_SNIPPET)
        self.assertIn('quantization="x_fp16"', pm.CONTAINER_PREFETCH_SNIPPET)

        self.assertIn("- ./state-aiport-2:/state", stripped)
        self.assertIn("runtime: nvidia", stripped)
        self.assertFalse([ln for ln in stripped if ln.startswith("gpus:")], "never add a gpus: key")


class PrefetchSnippetTests(unittest.TestCase):
    """Runs CONTAINER_PREFETCH_SNIPPET the way the helper does (python -c), against a fake keystone package."""

    def setUp(self) -> None:
        self.pm = load_module_from_path("review2_prefetch_snippet", BIN_DIR / "prefetch-models.py")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.state = self.tmp / "state"
        self.yolox = self.state / "models" / "yolox"
        self.chown_log = self.tmp / "chown.log"
        self.download_log = self.tmp / "download.log"
        self.gate = self.tmp / "chown.gate"
        self.partial = self.yolox / "dfine_x.onnx.part"  # left by the fake download that hangs
        pkg = self.tmp / "fake" / "keystone"
        pkg.mkdir(parents=True)
        for name, source in FAKE_KEYSTONE.items():
            (pkg / name).write_text(textwrap.dedent(source), encoding="utf-8")

    def snippet_command(self, fail: str) -> tuple[list[str], dict[str, str]]:
        snippet = self.pm.CONTAINER_PREFETCH_SNIPPET
        self.assertGreaterEqual(snippet.count('"/state'), 2)
        snippet = snippet.replace('"/state', '"' + str(self.state))
        # The real snippet runs as root in the image; here chown is recorded instead of carried out.
        # While FAKE_CHOWN_GATE names a missing file the walk waits after its first entry.
        preamble = textwrap.dedent(
            f"""\
            import os, sys, time
            sys.path.insert(0, {str(self.tmp / "fake")!r})
            def _record_chown(path, uid, gid):
                with open({str(self.chown_log)!r}, "a", encoding="utf-8") as fh:
                    fh.write(f"{{uid}}:{{gid}} {{path}}\\n")
                gate = os.environ.get("FAKE_CHOWN_GATE")
                while gate and not os.path.exists(gate):
                    time.sleep(0.01)
            os.chown = _record_chown
            """
        )
        env = {**os.environ, "FAKE_KS_LOG": str(self.download_log), "FAKE_KS_FAIL": fail}
        env.pop("FAKE_CHOWN_GATE", None)
        env.pop("FAKE_SITE_GATE", None)
        return [sys.executable, "-B", "-S", "-c", preamble + snippet], env

    def run_snippet(self, fail: str = "") -> subprocess.CompletedProcess:
        argv, env = self.snippet_command(fail)
        return subprocess.run(argv, capture_output=True, text=True, cwd=self.tmp, env=env, timeout=120)

    def start_snippet(self, fail: str, gated_walk: bool = False) -> subprocess.Popen:
        argv, env = self.snippet_command(fail)
        if gated_walk:
            env["FAKE_CHOWN_GATE"] = str(self.gate)
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=self.tmp, env=env)

        def reap() -> None:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()

        self.addCleanup(reap)
        return proc

    def wait_until_written(self, path: Path, proc: subprocess.Popen) -> None:
        deadline = time.monotonic() + 60
        while not (path.is_file() and path.stat().st_size):
            if proc.poll() is not None:
                self.fail(f"the snippet ended early with status {proc.returncode}: {proc.stderr.read()}")
            if time.monotonic() > deadline:
                self.fail(f"{path.name} was not written within 60 s")
            time.sleep(0.01)

    def everything_under_state(self) -> set[str]:
        found = {str(self.state)}
        for root_d, dirs, files in os.walk(self.state):
            found.update(os.path.join(root_d, name) for name in dirs + files)
        return found

    def chowned_paths(self) -> set[str]:
        prefix = "10001:10001 "
        lines = self.lines(self.chown_log)
        self.assertTrue(all(line.startswith(prefix) for line in lines), lines)
        return {line[len(prefix):] for line in lines}

    def lines(self, path: Path) -> list[str]:
        return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []

    def seed_detectors(self, *variants: str) -> None:
        self.yolox.mkdir(parents=True, exist_ok=True)
        for variant in variants:
            (self.yolox / f"{variant}.onnx").write_bytes(detector_bytes(variant))

    def test_s3_09_ownership_repaired_when_the_first_download_fails(self) -> None:
        res = self.run_snippet(fail="download")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn("model host unreachable", res.stderr)
        self.assertNotIn("[OK] Verified ONNX pipelines", res.stdout)
        chowned = self.lines(self.chown_log)
        self.assertIn(f"10001:10001 {self.state}", chowned)
        self.assertIn(f"10001:10001 {self.yolox}", chowned)

    def test_s3_09_ownership_repaired_when_a_later_step_fails(self) -> None:
        res = self.run_snippet(fail="lpr")
        self.assertEqual(res.returncode, 1, res.stderr)
        self.assertIn("SHA-256 mismatch", res.stderr)
        chowned = self.lines(self.chown_log)
        self.assertIn(f"10001:10001 {self.state / 'models' / 'lpr'}", chowned)
        self.assertIn(f"10001:10001 {self.yolox / 'dfine_x.onnx'}", chowned)

    def test_s3_09_ownership_still_repaired_on_success(self) -> None:
        res = self.run_snippet()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("[OK] Verified ONNX pipelines: dfine_x, yolox_x, package:x_fp16", res.stdout)
        chowned = self.lines(self.chown_log)
        for path in (self.state, self.yolox, self.yolox / "yolox_x.onnx", self.state / "models" / "yamnet" / "yamnet.onnx"):
            self.assertIn(f"10001:10001 {path}", chowned)

    def test_s3_09_ownership_repaired_when_sigterm_stops_a_download(self) -> None:
        # docker stop, a reboot or a shutdown while the first detector is still downloading.
        proc = self.start_snippet(fail="hang")
        self.wait_until_written(self.partial, proc)
        proc.send_signal(signal.SIGTERM)
        _out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 143, err)
        chowned = self.chowned_paths()
        for path in (self.state, self.state / "models", self.yolox, self.partial):
            self.assertIn(str(path), chowned)
        self.assertEqual(chowned, self.everything_under_state())

    def test_s3_09_sigterm_during_the_ownership_walk_does_not_cut_it_short(self) -> None:
        cases = (
            # (step behaviour, SIGTERM also sent while the step runs, signal sent during the walk, expected exit status)
            # The two "hang" cases come first: once a detector is complete its download is not started again.
            ("hang", True, signal.SIGTERM, 143),  # a second SIGTERM, as when docker and systemd both stop the container
            ("hang", True, signal.SIGINT, 143),  # Ctrl+C in the terminal that runs the helper, after the stop
            ("lpr", False, signal.SIGTERM, 1),  # the walk after a failed step
            ("", False, signal.SIGTERM, 0),  # the walk at the end of a good run
            ("", False, signal.SIGINT, 0),
        )
        for fail, term_in_step, during_walk, status in cases:
            with self.subTest(fail=fail, during_walk=during_walk.name):
                for leftover in (self.chown_log, self.gate, self.partial):
                    leftover.unlink(missing_ok=True)
                proc = self.start_snippet(fail=fail, gated_walk=True)
                if term_in_step:
                    self.wait_until_written(self.partial, proc)
                    proc.send_signal(signal.SIGTERM)
                # The walk has recorded its first entry and now waits at the gate.
                self.wait_until_written(self.chown_log, proc)
                proc.send_signal(during_walk)
                self.gate.touch()
                _out, err = proc.communicate(timeout=60)
                self.assertEqual(proc.returncode, status, err)
                self.assertEqual(self.chowned_paths(), self.everything_under_state())
                self.assertNotIn("SystemExit", err)
                self.assertNotIn("KeyboardInterrupt", err)

    def test_s3_09_sigterm_during_the_slow_imports_ends_the_run_before_anything_is_written(self) -> None:
        # In the image the imports of sitecustomize.py (numpy, PIL, the Keystone model modules) take the first
        # moments of the run. The snippet is PID 1 there: a SIGTERM without a handler would be dropped, the run
        # would go on as root, and the SIGKILL that follows would skip the ownership walk.
        site_gate = self.tmp / "site.gate"
        started = self.tmp / "site.started"
        (self.tmp / "fake" / "sitecustomize.py").write_text(
            textwrap.dedent(
                """\
                import os, time
                _gate = os.environ.get("FAKE_SITE_GATE")
                if _gate:
                    with open(_gate.replace(".gate", ".started"), "w", encoding="utf-8") as fh:
                        fh.write("importing")
                    while not os.path.exists(_gate):
                        time.sleep(0.01)
                """
            ),
            encoding="utf-8",
        )
        argv, env = self.snippet_command("")
        self.assertEqual(argv[1:4], ["-B", "-S", "-c"])
        env["FAKE_SITE_GATE"] = str(site_gate)
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=self.tmp, env=env)

        def reap() -> None:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()

        self.addCleanup(reap)
        self.wait_until_written(started, proc)  # site.main() has reached the stand-in sitecustomize
        proc.send_signal(signal.SIGTERM)
        _out, err = proc.communicate(timeout=60)
        self.assertEqual(proc.returncode, 143, err)
        self.assertFalse(self.state.exists(), "the run went on after the SIGTERM")
        self.assertEqual(self.lines(self.download_log), [])

    def test_s3_09_good_run_loads_sitecustomize_through_the_snippet(self) -> None:
        # Started with -S, the interpreter loads no sitecustomize by itself: the snippet has to.
        marker = self.tmp / "site.loaded"
        (self.tmp / "fake" / "sitecustomize.py").write_text(
            f"open({str(marker)!r}, 'w', encoding='utf-8').write('loaded')\n", encoding="utf-8"
        )
        res = self.run_snippet()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(marker.is_file(), "sitecustomize.py was not imported")
        self.assertIn("[OK] Verified ONNX pipelines: dfine_x, yolox_x, package:x_fp16", res.stdout)

    def test_s3_09_helper_starts_the_snippet_without_site_and_as_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            keystone_dir = Path(td)
            (keystone_dir / "gpu_all").mkdir()
            (keystone_dir / "gpu_all" / "sitecustomize.py").write_text("", encoding="utf-8")
            with mock.patch.object(self.pm.subprocess, "run") as run, quiet():
                self.pm.prefetch_onnx_models(keystone_dir, "v9")
            (argv,), kwargs = run.call_args
            self.assertEqual(kwargs, {"check": True})
            self.assertEqual(
                argv,
                [
                    "docker", "run", "--rm",
                    "--user", "0:0",
                    "-e", "KEYSTONE_ACCEL_PROVIDER=cpu",
                    "-v", f"{keystone_dir / 'state'}:/state",
                    "-v", f"{keystone_dir / 'gpu_all' / 'sitecustomize.py'}:/usr/local/lib/python3.12/site-packages/sitecustomize.py:ro",
                    "--entrypoint", "python3", "ghcr.io/seearms/keystone:v9-cuda",
                    "-S", "-c", self.pm.CONTAINER_PREFETCH_SNIPPET,
                ],
            )
        # The handler must exist before site-packages load, and those must load before the first Keystone import.
        snippet = self.pm.CONTAINER_PREFETCH_SNIPPET
        handler = snippet.index("signal.signal(signal.SIGTERM, lambda")
        self.assertLess(snippet.index("atexit.register(_fix_ownership)"), handler)
        self.assertLess(handler, snippet.index("site.main()"))
        self.assertLess(snippet.index("site.main()"), snippet.index("from keystone import"))

    def test_s3_13_intact_detectors_are_not_downloaded_again(self) -> None:
        self.seed_detectors("dfine_x", "yolox_x")
        res = self.run_snippet()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.lines(self.download_log), [])

    def test_s3_13_complete_cache_passes_without_the_model_hosts(self) -> None:
        self.seed_detectors("dfine_x", "yolox_x")
        res = self.run_snippet(fail="download")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("[OK] Verified ONNX pipelines", res.stdout)

    def test_s3_13_missing_or_corrupt_detector_is_downloaded(self) -> None:
        self.seed_detectors("yolox_x")
        (self.yolox / "dfine_x.onnx").write_bytes(b"truncated download")
        res = self.run_snippet()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.lines(self.download_log), ["dfine_x.onnx"])
        self.assertEqual((self.yolox / "dfine_x.onnx").read_bytes(), detector_bytes("dfine_x"))

        (self.yolox / "yolox_x.onnx").unlink()
        self.download_log.unlink()
        res = self.run_snippet()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.lines(self.download_log), ["yolox_x.onnx"])


# What sitecustomize.py has to register: (address, SHA-256). A changed address or digest must be a decision.
FLAGSHIP_YOLOX_X = (
    "https://huggingface.co/halffried/yolox/resolve/eb9884e95be3ba96f9cc32c547c641caeb389d9e/yolox_x.onnx",
    "c892d7aaf1c4746d8a4d675bec669a4db4f434b4ee1efb654bc9b353379c7c55",
)
FLAGSHIP_DFINE_X = (
    "https://huggingface.co/onnx-community/dfine_x_obj2coco-ONNX/resolve/4d3a85a6c29f55a5346fabaf9728f5f3751f947a/onnx/model_fp16.onnx",
    "a0d904a9081d0856b2f6230607ebd3fe056cd144c9af6e6d7f0c43bb9777e4d0",
)
FLAGSHIP_PACKAGE = {
    "x_fp16": {
        "key": "x_fp16",
        "filename": "dfine_x_obj365_fp16.onnx",
        "rel_path": "onnx/model_fp16.onnx",
        "url": "https://huggingface.co/onnx-community/dfine_x_obj365-ONNX/resolve/8b0ccdfc94d2a405acaaeceade13b6d2b4fccd16/onnx/model_fp16.onnx",
        "sha256": "2abdf558041e63785b366b5dcd4e8a541b7d6908fe1c966a1306ec71a7a35ee2",
        "size": 126_312_063,
    },
}
FLAGSHIP_FACE_BASE = (
    "https://huggingface.co/lithiumice/insightface/resolve/8c253c7565ac522f99c69317f2362700b89645c4/models/buffalo_l"
)
FLAGSHIP_FACE = {
    "DETECTOR_MODELS:scrfd_10g": ("det_10g.onnx", "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91"),
    "RECOGNIZER_MODELS:w600k_r50": ("w600k_r50.onnx", "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43"),
}

# Stand-in for the three Keystone modules the registration touches. FaceModelSpec is upstream's, shortened to
# what ensure_face_model() reads: the file name, the digest, the address, and `pack is None` for a direct file.
# PackageModelSpec has upstream's fields and the decoder upstream's signature, so a keyword upstream refuses is
# refused here as well; the stand-in decoder answers with what it was called with.
REGISTRATION_KEYSTONE = {
    "keystone/__init__.py": "",
    "numpy.py": "",
    "PIL/__init__.py": "Image = None\n",
    "keystone/aiport_detector.py": """
        YOLOX_URLS = {}
        YOLOX_SHA256 = {}

        class YoloxDetector:
            def _detections(self, image, bounds, size, *, from_crop=False, confidence_threshold=None):
                return ["upstream's decoder", self.variant, image, bounds, size, from_crop, confidence_threshold]

        UPSTREAM_DECODER = YoloxDetector._detections

        def _download_verified(url, dest, expected_sha256):
            raise OSError("no network in tests")
    """,
    "keystone/aiport_package.py": """
        from dataclasses import dataclass


        @dataclass(frozen=True)
        class PackageModelSpec:
            key: str
            filename: str
            rel_path: str
            url: str
            sha256: str
            size: int


        PACKAGE_MODELS = {}
    """,
    "keystone/face.py": """
        from dataclasses import dataclass
        from pathlib import Path


        @dataclass(frozen=True)
        class FaceModelSpec:
            pack: str | None
            member: str
            sha256: str

            @property
            def url(self) -> str:
                if self.pack is None:
                    return f"https://zoo.invalid/{self.member}"
                return f"https://release.invalid/{self.pack}.zip"

            @property
            def filename(self) -> str:
                return Path(self.member).name


        def ensure_face_model(spec, model_dir, *, auto_download):
            raise OSError("no network in tests")


        DETECTOR_MODELS = {"scrfd_2.5g": FaceModelSpec("buffalo_m", "buffalo_m/det_2.5g.onnx", "0" * 64)}
        RECOGNIZER_MODELS = {
            "w600k_r50": FaceModelSpec(
                "buffalo_m",
                "buffalo_m/w600k_r50.onnx",
                "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
            ),
        }
    """,
}

REGISTRATION_PROBE = """
import dataclasses, json, sys, types
sys.path.insert(0, sys.argv[1])
import sitecustomize  # as site.py imports it in the image: before anything of Keystone is imported
from keystone import aiport_detector as ad, aiport_package as ap, face

out = {"detectors": {name: [ad.YOLOX_URLS.get(name), ad.YOLOX_SHA256.get(name)] for name in sorted({*ad.YOLOX_URLS, *ad.YOLOX_SHA256})}}
out["package"] = {name: dataclasses.asdict(spec) for name, spec in ap.PACKAGE_MODELS.items()}
# D-FINE's output needs a decoder of its own; the other variants the console offers still go to upstream's.
# Called as upstream calls it: the whole-image pass gives the threshold alone, the crop pass from_crop as well.
decode = ad.YoloxDetector._detections
out["decoder"] = [decode is not ad.UPSTREAM_DECODER] + [
    decode(types.SimpleNamespace(variant=variant), "image", (1, 2, 3, 4), (5, 6), confidence_threshold=0.25, **crop)
    for variant in ("yolox_x", "yolox_l", "yolox_m", "yolox_s") for crop in ({}, {"from_crop": True})
]
for table in ("DETECTOR_MODELS", "RECOGNIZER_MODELS"):
    for name, spec in getattr(face, table).items():
        out[f"{table}:{name}"] = [spec.pack, spec.filename, spec.sha256, spec.url]
print(json.dumps(out))
"""


class FlagshipRegistrationTests(unittest.TestCase):
    """Imports the shipped sitecustomize.py next to a stand-in keystone package and reads back what it registered."""

    def registered(self, site_py: Path, accel: str = "") -> dict:
        with tempfile.TemporaryDirectory() as td:
            for rel, source in REGISTRATION_KEYSTONE.items():
                target = Path(td) / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(textwrap.dedent(source), encoding="utf-8")
            (Path(td) / "sitecustomize.py").write_text(site_py.read_text(encoding="utf-8"), encoding="utf-8")
            env = {k: v for k, v in os.environ.items() if k != "KEYSTONE_ACCEL_PROVIDER"}
            if accel:
                env["KEYSTONE_ACCEL_PROVIDER"] = accel
            res = subprocess.run(
                [sys.executable, "-B", "-S", "-c", REGISTRATION_PROBE, td],
                capture_output=True, text=True, cwd=td, env=env, timeout=60,
            )
        self.assertEqual(res.returncode, 0, res.stderr)
        # A registration that raises is only logged by sitecustomize.py; Keystone then refuses faces.detector.
        # Its lines begin with "Flagship". The text is not searched as a whole: with the switch set, stderr
        # holds an import error that names the temporary folder, whatever that is called.
        self.assertEqual([line for line in res.stderr.splitlines() if line.startswith("Flagship ")], [], res.stderr)
        return json.loads(res.stdout)

    def test_flagship_models_are_registered_with_their_pinned_address_and_digest(self) -> None:
        got = self.registered(FILES_ROOT / "gpu_all/sitecustomize.py")
        # dfine_x and x_fp16 are the two that config.default.yaml names: every appliance loads them unless it is
        # told otherwise. Whole tables: an entry too many, or one of upstream's written over, shows as well.
        self.assertEqual(
            got["detectors"],
            {"yolox_x": [[FLAGSHIP_YOLOX_X[0], 640], FLAGSHIP_YOLOX_X[1]], "dfine_x": [[FLAGSHIP_DFINE_X[0], 640], FLAGSHIP_DFINE_X[1]]},
        )
        self.assertEqual(got["package"], FLAGSHIP_PACKAGE)
        self.assertEqual(got["decoder"], [True] + [
            ["upstream's decoder", variant, "image", [1, 2, 3, 4], [5, 6], from_crop, 0.25]
            for variant in ("yolox_x", "yolox_l", "yolox_m", "yolox_s") for from_crop in (False, True)
        ])
        for key, (filename, digest) in FLAGSHIP_FACE.items():
            # pack None: a direct file. The cache name and the digest are what an existing cache is matched by,
            # and the first twelve digits of the digest are part of the tag of every stored face embedding.
            self.assertEqual(got[key], [None, filename, digest, f"{FLAGSHIP_FACE_BASE}/{filename}"], key)
        # Upstream's own entries stay as they are, and nothing else is registered.
        self.assertEqual(got["DETECTOR_MODELS:scrfd_2.5g"], ["buffalo_m", "det_2.5g.onnx", "0" * 64, "https://release.invalid/buffalo_m.zip"])
        self.assertEqual(sorted(got), ["DETECTOR_MODELS:scrfd_10g", "DETECTOR_MODELS:scrfd_2.5g", "RECOGNIZER_MODELS:w600k_r50", "decoder", "detectors", "package"])
        # The container sets the switch (docker-compose.cuda.yml); the registrations may not depend on it. With
        # it the file goes on to its CUDA patches, which end at the first Keystone module the stand-in lacks.
        self.assertEqual(self.registered(FILES_ROOT / "gpu_all/sitecustomize.py", accel="cuda"), got)

    def test_the_copies_of_sitecustomize_in_this_repository_are_the_same_file(self) -> None:
        shipped = (FILES_ROOT / "gpu_all/sitecustomize.py").read_bytes()
        for other in ("keystone", "host-overlay"):
            copy = INSTALLER_ROOT.parent / other / "gpu_all" / "sitecustomize.py"
            if copy.is_file():  # a bundle on a new machine has neither
                self.assertEqual(copy.read_bytes(), shipped, str(copy))


class PrefetchStatusAndWhisperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pm = load_module_from_path("review2_prefetch_status", BIN_DIR / "prefetch-models.py")

    def status(self, keystone_dir: Path) -> dict[str, dict]:
        # No Ollama lookup: the status scan must not reach the running stack from a test.
        with mock.patch.object(self.pm.urllib.request, "urlopen", side_effect=OSError("no network in tests")):
            report = self.pm.collect_model_cache_status(keystone_dir)
        return {item["name"]: item for item in report["models"]}

    def test_s3_15_partly_downloaded_sets_are_not_ready(self) -> None:
        big = b"\0" * 40_000
        rows = {
            "Plate Det (YOLOX-S ALPR)": "lpr/yolox_plates_s.onnx",
            "Plate OCR (CCT-S v2)": "lpr/cct_s_v2_global.onnx",
            "CLIP Text (ViT-L/14 FP16)": "clip-vit-l-14/onnx/text_model_fp16.onnx",
            "CLIP Vision (ViT-L/14 FP16)": "clip-vit-l-14/onnx/vision_model_fp16.onnx",
            "CLIP Tokenizer": "clip-vit-l-14/tokenizer.json",
        }
        with tempfile.TemporaryDirectory() as td:
            kdir = Path(td)
            models = kdir / "state" / "models"

            def ready() -> dict[str, object]:
                items = self.status(kdir)
                return {name: items.get(name, {}).get("ready") for name in rows}

            # What an interrupted run leaves: the plate detector without the OCR model, and the CLIP
            # tokenizer (fetched first) without either encoder.
            for rel in ("lpr/yolox_plates_s.onnx", "clip-vit-l-14/tokenizer.json"):
                (models / rel).parent.mkdir(parents=True, exist_ok=True)
                (models / rel).write_bytes(big)
            self.assertEqual(
                ready(),
                {
                    "Plate Det (YOLOX-S ALPR)": True,
                    "Plate OCR (CCT-S v2)": False,
                    "CLIP Text (ViT-L/14 FP16)": False,
                    "CLIP Vision (ViT-L/14 FP16)": False,
                    "CLIP Tokenizer": True,
                },
            )

            # A wrong-precision encoder does not stand in for the FP16 one.
            (models / "clip-vit-l-14/onnx").mkdir(parents=True)
            (models / "clip-vit-l-14/onnx/vision_model.onnx").write_bytes(big)
            self.assertIs(ready()["CLIP Vision (ViT-L/14 FP16)"], False)

            for rel in rows.values():
                (models / rel).parent.mkdir(parents=True, exist_ok=True)
                (models / rel).write_bytes(big)
            self.assertEqual(ready(), dict.fromkeys(rows, True))

            items = self.status(kdir)
            for name, rel in rows.items():
                self.assertEqual(items[name]["path"], str(models / rel))
                self.assertEqual(items[name]["category"], "onnx")

    def test_cl_04_status_looks_for_the_existing_turbo_repo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kdir = Path(td)
            cache = kdir / "whisper-cache" / "models--deepdml--faster-whisper-large-v3-turbo-ct2"
            blob = cache / "snapshots" / "rev" / "model.bin"
            blob.parent.mkdir(parents=True)
            with blob.open("wb") as fh:
                fh.truncate(101 * 1024 * 1024)  # sparse: only the reported size matters
            turbo = self.status(kdir)["Whisper Large-v3-Turbo (809M)"]
            self.assertEqual(turbo["path"], str(cache))
            self.assertTrue(turbo["ready"])

    def run_whisper_prefetch(self, failure_for, read_failure_for=lambda model: None, call=None):
        """failure_for(model) is raised by urlopen, read_failure_for(model) by the reply's read()."""
        posted: list[str] = []
        self.timeouts: list[object] = []
        self.result = None  # what `call` returned

        class Response:
            def __init__(self, read_failure) -> None:
                self.read_failure = read_failure

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def read(self) -> bytes:
                if self.read_failure is not None:
                    raise self.read_failure
                return b"{}"

        def fake_urlopen(req, timeout=None):
            self.assertEqual(req.get_method(), "POST")
            prefix = "http://127.0.0.1:8000/v1/models/"
            self.assertTrue(req.full_url.startswith(prefix), req.full_url)
            model = urllib.parse.unquote(req.full_url[len(prefix):])
            posted.append(model)
            self.timeouts.append(timeout)
            failure = failure_for(model)
            if failure is not None:
                raise failure
            return Response(read_failure_for(model))

        with (
            mock.patch.object(self.pm, "wait_http_ready", lambda url, timeout_s=0.0: True),
            mock.patch.object(self.pm.urllib.request, "urlopen", fake_urlopen),
            quiet() as (out, _err),
        ):
            try:
                self.result = (call or (lambda: self.pm.prefetch_whisper_models(include_turbo=True)))()
            except Exception as exc:  # handed back so the caller can assert on it
                return posted, out.getvalue(), exc
        return posted, out.getvalue(), None

    def http_error(self, code: int, reason: str) -> urllib.error.HTTPError:
        err = urllib.error.HTTPError("http://127.0.0.1:8000/v1/models/x", code, reason, None, None)
        self.addCleanup(err.close)
        return err

    def test_cl_04_optional_turbo_failure_does_not_abort(self) -> None:
        # (raised by urlopen, raised by the reply's read()); the http.client ones are not OSError.
        failures = (
            (self.http_error(404, "Not Found"), None),
            (urllib.error.URLError("connection refused"), None),
            (TimeoutError("timed out"), None),
            (http.client.BadStatusLine("garbage"), None),
            (http.client.LineTooLong("header line"), None),
            (None, http.client.IncompleteRead(b"{", 40)),
            (None, ConnectionResetError(104, "Connection reset by peer")),
        )
        for failure, read_failure in failures:
            with self.subTest(failure=type(failure or read_failure).__name__):
                posted, out, raised = self.run_whisper_prefetch(
                    lambda model, failure=failure: None if model == REQUIRED_WHISPER else failure,
                    lambda model, read_failure=read_failure: None if model == REQUIRED_WHISPER else read_failure,
                )
                self.assertIsNone(raised)
                self.assertEqual(posted, [REQUIRED_WHISPER, TURBO_WHISPER])
                self.assertIn(f"[OK] Whisper model cached: {REQUIRED_WHISPER}", out)
                self.assertIn(f"[WARN] optional Whisper model not cached: {TURBO_WHISPER}: ", out)
                self.assertNotIn(f"[OK] Whisper model cached: {TURBO_WHISPER}", out)
                # main() uses this to say what is missing.
                self.assertEqual(self.result, [TURBO_WHISPER])

    def test_cl_04_required_model_failure_still_aborts(self) -> None:
        failures = (
            (self.http_error(500, "Server Error"), None),
            (urllib.error.URLError("connection refused"), None),
            (http.client.BadStatusLine("garbage"), None),
            (None, http.client.IncompleteRead(b"{", 40)),
        )
        for failure, read_failure in failures:
            with self.subTest(failure=type(failure or read_failure).__name__):
                posted, out, raised = self.run_whisper_prefetch(
                    lambda model, failure=failure: failure if model == REQUIRED_WHISPER else None,
                    lambda model, read_failure=read_failure: read_failure if model == REQUIRED_WHISPER else None,
                )
                self.assertIs(raised, failure or read_failure)
                self.assertEqual(posted, [REQUIRED_WHISPER])
                self.assertNotIn("[OK]", out)

    def test_cl_04_turbo_is_cached_when_the_server_accepts_it(self) -> None:
        posted, out, raised = self.run_whisper_prefetch(lambda model: None)
        self.assertIsNone(raised)
        self.assertEqual(posted, [REQUIRED_WHISPER, TURBO_WHISPER])
        self.assertIn(f"[OK] Whisper model cached: {TURBO_WHISPER}", out)
        self.assertNotIn("[WARN]", out)
        self.assertEqual(self.result, [])

    def test_cl_04_main_names_the_missing_turbo_and_still_exits_zero(self) -> None:
        argv = ["keystone-prefetch-models", "--keystone-dir", "/nonexistent", "--whisper-only", "--include-turbo"]
        with (
            mock.patch.object(self.pm, "prefetch_onnx_models", side_effect=AssertionError("not in this run")),
            mock.patch.object(self.pm, "prefetch_ollama_models", side_effect=AssertionError("not in this run")),
            mock.patch.object(sys, "argv", argv),
        ):
            posted, out, raised = self.run_whisper_prefetch(
                lambda model: None,
                lambda model: None if model == REQUIRED_WHISPER else http.client.IncompleteRead(b"{", 40),
                call=self.pm.main,
            )
        self.assertIsNone(raised)
        self.assertEqual(self.result, 0)
        self.assertEqual(posted, [REQUIRED_WHISPER, TURBO_WHISPER])
        closing = out.strip().splitlines()[-1]
        self.assertEqual(closing, f"==> Finished, but an optional model is still missing: {TURBO_WHISPER}")
        self.assertNotIn("are downloaded", out)

    def test_s3_14_one_whisper_download_may_take_almost_the_consoles_limit(self) -> None:
        # The tty1 console ends a model action after 3600 s; 900 s here cut a slow 3 GB download off first.
        self.assertEqual(self.pm.WHISPER_DOWNLOAD_TIMEOUT_S, 3300)
        posted, _out, raised = self.run_whisper_prefetch(lambda model: None)
        self.assertIsNone(raised)
        self.assertEqual(len(posted), 2)
        self.assertEqual(self.timeouts, [self.pm.WHISPER_DOWNLOAD_TIMEOUT_S] * 2)


class PrefetchMainTests(unittest.TestCase):
    """main() of prefetch-models.py with the three download stages replaced by recorders."""

    def setUp(self) -> None:
        self.pm = load_module_from_path("review2_prefetch_main", BIN_DIR / "prefetch-models.py")

    def run_main(self, *flags: str, missing: tuple[str, ...] = (), env: bytes | None = None):
        calls: list[str] = []
        self.onnx_tags: list[str] = []

        def fake_onnx(keystone_dir, image_tag="latest") -> None:
            calls.append("onnx")
            self.onnx_tags.append(image_tag)

        def fake_whisper(include_turbo=False) -> list[str]:
            calls.append(f"whisper turbo={include_turbo}")
            return list(missing)

        def fake_ollama(all_vlm=False, custom_model="") -> None:
            calls.append(f"ollama all_vlm={all_vlm} model={custom_model}")

        with tempfile.TemporaryDirectory() as td:
            if env is not None:
                (Path(td) / ".env").write_bytes(env)
            with (
                mock.patch.object(self.pm, "prefetch_onnx_models", fake_onnx),
                mock.patch.object(self.pm, "prefetch_whisper_models", fake_whisper),
                mock.patch.object(self.pm, "prefetch_ollama_models", fake_ollama),
                # A stage that is not replaced must fail here instead of reaching docker or the stack.
                mock.patch.object(self.pm.subprocess, "run", side_effect=AssertionError("no process in tests")),
                mock.patch.object(self.pm.urllib.request, "urlopen", side_effect=OSError("no network in tests")),
                mock.patch.object(sys, "argv", ["keystone-prefetch-models", "--keystone-dir", td, *flags]),
                quiet() as (out, err),
            ):
                try:
                    status = self.pm.main()
                except SystemExit as exc:  # argparse leaves through SystemExit(2)
                    status = exc.code
            self.assertEqual(os.listdir(td), [] if env is None else [".env"])
        return status, calls, out.getvalue(), err.getvalue()

    def test_onnx_download_runs_the_image_the_stack_runs(self) -> None:
        # docker compose runs ghcr.io/seearms/keystone:${KEYSTONE_IMAGE_TAG:-latest}-cuda with the .env of the folder.
        cases = (
            (None, "latest"),
            (b"", "latest"),
            (b"KEYSTONE_IMAGE_TAG=edge\n", "edge"),
            (b"POSTGRES_PASSWORD=x\nKEYSTONE_IMAGE_TAG=v0.9.1\nTZ=UTC\n", "v0.9.1"),
            (b'KEYSTONE_IMAGE_TAG="edge"\n', "edge"),
            (b"KEYSTONE_IMAGE_TAG='edge'\n", "edge"),
            (b"export KEYSTONE_IMAGE_TAG=edge\n", "edge"),
            (b"KEYSTONE_IMAGE_TAG=edge  # until the next release\n", "edge"),
            (b"KEYSTONE_IMAGE_TAG=edge\r\n", "edge"),
            (b"KEYSTONE_IMAGE_TAG: edge\n", "edge"),  # compose reads this spelling as well
            (b"\xef\xbb\xbfKEYSTONE_IMAGE_TAG=edge\n", "edge"),  # ... and drops a byte order mark
            (b"KEYSTONE_IMAGE_TAG=edge\nKEYSTONE_IMAGE_TAG=v2\n", "v2"),  # the last line of a key counts
            (b"KEYSTONE_IMAGE_TAG=edge\nKEYSTONE_IMAGE_TAG=\n", "latest"),  # ${...:-latest}: empty means the default
            (b"KEYSTONE_IMAGE_TAG=\n", "latest"),
            (b"#KEYSTONE_IMAGE_TAG=edge\n", "latest"),
            (b"MY_KEYSTONE_IMAGE_TAG=edge\nKEYSTONE_IMAGE_TAG_OLD=edge\n", "latest"),
            (b"TZ=\xff\xfe\nKEYSTONE_IMAGE_TAG=edge\n", "edge"),  # a byte that is not UTF-8 elsewhere in the file
        )
        for env, tag in cases:
            with self.subTest(env=env):
                status, calls, out, _err = self.run_main("--onnx-only", env=env)
                self.assertEqual((status, calls, self.onnx_tags), (0, ["onnx"], [tag]))
                self.assertNotIn("[WARN]", out)

    def test_a_value_that_is_no_image_tag_is_not_handed_to_docker(self) -> None:
        for env in (b"KEYSTONE_IMAGE_TAG=edge;reboot\n", b"KEYSTONE_IMAGE_TAG=-rm\n", b"KEYSTONE_IMAGE_TAG=a/b:c\n", b"KEYSTONE_IMAGE_TAG=" + b"v" * 129 + b"\n"):
            with self.subTest(env=env):
                status, calls, out, _err = self.run_main("--onnx-only", env=env)
                self.assertEqual((status, calls, self.onnx_tags), (0, ["onnx"], ["latest"]))
                self.assertIn("[WARN] KEYSTONE_IMAGE_TAG in .env is no image tag", out)

    def test_an_env_file_that_cannot_be_read_means_the_default_image(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / ".env").mkdir()
            self.assertEqual(self.pm._image_tag(Path(td)), "latest")
            self.assertEqual(self.pm._image_tag(Path(td) / "no-such-folder"), "latest")

    def test_s3_14_whisper_only_runs_just_the_whisper_stage(self) -> None:
        cases = (
            (["--whisper-only", "--include-turbo"], ["whisper turbo=True"]),  # the tty1 Whisper button
            (["--whisper-only"], ["whisper turbo=False"]),
            (["--whisper-only", "--include-turbo", "--skip-ollama"], ["whisper turbo=True"]),
            (["--whisper-only", "--all-vlm"], ["whisper turbo=False"]),
        )
        for flags, expected in cases:
            with self.subTest(flags=flags):
                status, calls, out, _err = self.run_main(*flags)
                self.assertEqual((status, calls), (0, expected))
                self.assertEqual(out.strip(), "==> All requested Whisper models are downloaded!")

    def test_s3_14_whisper_only_with_dry_run_and_status_json(self) -> None:
        status, calls, out, _err = self.run_main("--whisper-only", "--include-turbo", "--dry-run")
        self.assertEqual((status, calls), (0, []))
        self.assertIn("[DRY-RUN] Would download only Whisper Large-v3 + Large-v3-Turbo into ", out)
        self.assertIn("whisper-cache", out)
        self.assertNotIn("Would verify", out)

        status, calls, out, _err = self.run_main("--whisper-only", "--dry-run")
        self.assertEqual((status, calls), (0, []))
        self.assertIn("[DRY-RUN] Would download only Whisper Large-v3 into ", out)
        self.assertNotIn("Turbo", out)

        status, calls, out, _err = self.run_main("--whisper-only", "--include-turbo", "--status-json")
        self.assertEqual((status, calls), (0, []))
        report = json.loads(out)
        self.assertEqual(report["readyCount"], 0)
        self.assertEqual([m["category"] for m in report["models"]].count("whisper"), 2)

    def test_s3_14_whisper_only_rejects_flags_that_contradict_it(self) -> None:
        for flags in (["--onnx-only"], ["--skip-whisper"], ["--ollama-model", "qwen3.5:4b"]):
            with self.subTest(flags=flags):
                status, calls, _out, err = self.run_main("--whisper-only", *flags)
                self.assertEqual((status, calls), (2, []))
                self.assertIn("--whisper-only cannot be combined with", err)

    def test_s3_14_other_flags_keep_their_stages(self) -> None:
        cases = (
            ([], ["onnx", "whisper turbo=False", "ollama all_vlm=False model="]),
            (["--include-turbo", "--all-vlm"], ["onnx", "whisper turbo=True", "ollama all_vlm=True model="]),  # the installer
            (["--onnx-only"], ["onnx"]),
            (["--skip-ollama", "--include-turbo"], ["onnx", "whisper turbo=True"]),
            (["--skip-whisper"], ["onnx", "ollama all_vlm=False model="]),
            (["--ollama-model", "qwen3.5:4b"], ["ollama all_vlm=False model=qwen3.5:4b"]),
        )
        for flags, expected in cases:
            with self.subTest(flags=flags):
                status, calls, _out, _err = self.run_main(*flags)
                self.assertEqual((status, calls), (0, expected))

        status, calls, out, _err = self.run_main("--dry-run")
        self.assertEqual((status, calls), (0, []))
        self.assertIn("[DRY-RUN] Would verify 13 ONNX models in ", out)

    def test_cl_04_closing_line_does_not_claim_everything_when_the_turbo_is_missing(self) -> None:
        everything = "==> All Keystone, Whisper, and Ollama AI models are downloaded and verified!"
        status, calls, out, _err = self.run_main("--include-turbo", "--all-vlm")
        self.assertEqual((status, len(calls)), (0, 3))
        self.assertEqual(out.strip(), everything)

        for flags in (["--include-turbo", "--all-vlm"], ["--include-turbo", "--skip-ollama"], ["--whisper-only", "--include-turbo"]):
            with self.subTest(flags=flags):
                status, _calls, out, _err = self.run_main(*flags, missing=(TURBO_WHISPER,))
                self.assertEqual(status, 0)
                self.assertEqual(out.strip(), f"==> Finished, but an optional model is still missing: {TURBO_WHISPER}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
