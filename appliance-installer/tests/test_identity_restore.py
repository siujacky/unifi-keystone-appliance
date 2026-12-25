#!/usr/bin/env python3
"""Identity backup/restore and database reconcile tests for the Keystone appliance library.

Sandbox style, like test_appliance_installer.py: every test works in a temporary AppliancePaths tree, and every
docker, psql or systemctl command goes to a fake runner. Nothing here reaches docker or changes the host.
Run with: python3 -B -m unittest discover -s tests -v
"""

from __future__ import annotations

import ast
import base64
import contextlib
import fcntl
import hashlib
import hmac
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

# The tree this file sits in, so a copy of the installer tests itself and not the original.
INSTALLER_ROOT = Path(os.environ.get("KEYSTONE_INSTALLER_ROOT") or Path(__file__).resolve().parents[1])
FILES_ROOT = INSTALLER_ROOT / "files"
LIB_DIR = FILES_ROOT / "lib"
BIN_DIR = FILES_ROOT / "bin"

if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

import keystone_config_lib as cfg_lib  # noqa: E402

PG_KEY = "KEYSTONE_PG_ADMIN_PASSWORD"
STATE_FILES = tuple(rel for rel in cfg_lib.IDENTITY_FILES if rel.startswith("state/"))
SPARSE_OWN = ("state/device.crt", "state/device.key")  # the state files of a unit that was never adopted
SPARSE_ADDED = [rel for rel in STATE_FILES if rel not in SPARSE_OWN]  # what a restore of a whole identity adds to it
RENDERED_HBA = (
    "local   all             all                                     trust\n"
    "host    all             postgres        127.0.0.1/32            scram-sha-256\n"
    "host    all             postgres        ::1/128                 scram-sha-256\n"
    "hostssl unifi-protect   unifi-protect   192.168.1.1/32          scram-sha-256\n"
    "host    all             all             0.0.0.0/0               reject\n"
    "host    all             all             ::/0                    reject\n"
)
A_PORTABLE = {
    "KEYSTONE_CONTROLLER_IP": "192.168.10.1",
    "KEYSTONE_CONTROLLER_TRUSTED_PEERS": "192.168.10.2, 10.10.0.0/24",
    "KEYSTONE_CONTROLLER_API_KEY": "A-protect-api-key_123",
    "KEYSTONE_CONTROLLER_API_FINGERPRINT": "sha256:AA:BB:CC",
    "KEYSTONE_DEVICE_ENABLED": "false",
    "KEYSTONE_VISION_API_KEY": "sk-A-vision.key+/=",
}
B_PORTABLE = {
    "KEYSTONE_CONTROLLER_IP": "192.168.99.1",
    "KEYSTONE_CONTROLLER_TRUSTED_PEERS": "",
    "KEYSTONE_CONTROLLER_API_KEY": "B-protect-api-key",
    "KEYSTONE_CONTROLLER_API_FINGERPRINT": "",
    "KEYSTONE_DEVICE_ENABLED": "true",
    "KEYSTONE_VISION_API_KEY": "B-vision-key",
}


def host_values(tag: str) -> dict[str, str]:
    """A distinct, recognisable value for every host-bound key (and one key the tooling does not know)."""
    out = {key: f"{tag}hostval{idx:02d}q7Zx" for idx, key in enumerate(cfg_lib.HOST_ENV_KEYS)}
    out["SOMETHING_LOCAL"] = f"{tag}hostval99q7Zx"
    return out


def make_unit(root: Path, name: str = "unit") -> cfg_lib.AppliancePaths:
    base = root / name
    kdir = base / "opt/keystone"
    kdir.mkdir(parents=True)
    shutil.copy2(FILES_ROOT / "compose/config.default.yaml", kdir / "config.default.yaml")
    shutil.copy2(FILES_ROOT / "compose/config.default.yaml", kdir / "config.yaml")
    (kdir / "state/aiport").mkdir(parents=True)
    (base / "rootfs").mkdir()
    paths = cfg_lib.AppliancePaths(
        keystone_dir=kdir,
        appliance_state_path=base / "etc/keystone-appliance/appliance.json",
        root_prefix=base / "rootfs",
    )
    cfg_lib.ensure_initial_env(paths)
    return paths


def bare_unit(root: Path, name: str = "bare") -> cfg_lib.AppliancePaths:
    base = root / name
    (base / "rootfs").mkdir(parents=True)
    (base / "opt").mkdir()
    return cfg_lib.AppliancePaths(
        keystone_dir=base / "opt/keystone",
        appliance_state_path=base / "etc/keystone-appliance/appliance.json",
        root_prefix=base / "rootfs",
    )


def write_identity(paths: cfg_lib.AppliancePaths, tag: str) -> None:
    for rel in STATE_FILES:
        (paths.keystone_dir / rel).write_text(f"{tag}:{rel}\n", encoding="utf-8")
    cfg = paths.config_path.read_text(encoding="utf-8")
    paths.config_path.write_text(cfg + f"\n# config of unit {tag}\n", encoding="utf-8")


def init_pgdata(paths: cfg_lib.AppliancePaths, hba: str = RENDERED_HBA) -> Path:
    pgdata = paths.keystone_dir / "pgdata"
    pgdata.mkdir(exist_ok=True)
    (pgdata / "PG_VERSION").write_text("16\n", encoding="ascii")
    (pgdata / "pg_hba.conf").write_text(hba, encoding="utf-8")
    return pgdata


def snapshot(root: Path) -> dict[str, tuple]:
    """Every entry under root with its type, mode and bytes, to prove that nothing changed."""
    out: dict[str, tuple] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in (*dirnames, *filenames):
            path = Path(dirpath) / name
            st = os.lstat(path)
            rel = str(path.relative_to(root))
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ("link", os.readlink(path))
            elif stat.S_ISDIR(st.st_mode):
                out[rel] = ("dir", stat.S_IMODE(st.st_mode))
            elif stat.S_ISREG(st.st_mode):
                out[rel] = ("file", stat.S_IMODE(st.st_mode), path.read_bytes())
            else:
                out[rel] = ("other", stat.S_IFMT(st.st_mode))  # a FIFO or a device: opening it could block for ever
    return out


def contents(root: Path) -> dict[str, object]:
    """Like snapshot, without modes: a put-back goes through the installer, which sets the modes Keystone expects."""
    return {rel: entry[0] if entry[0] == "dir" else entry[-1] for rel, entry in snapshot(root).items()}


def have_yaml() -> bool:
    try:
        import yaml  # noqa: F401
    except ImportError:
        return False
    return True


@contextlib.contextmanager
def quiet_stderr():  # type: ignore[no-untyped-def]
    """Keep what a failing tar or zstd writes to standard error out of the test report."""
    sys.stderr.flush()
    saved = os.dup(2)
    try:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)


class TookTooLong(BaseException):
    """Raised by time_limit. Not an Exception, so that no `except Exception` in the library can swallow it."""


@contextlib.contextmanager
def time_limit(seconds: float, what: str):  # type: ignore[no-untyped-def]
    """Turn a stall into a failure: a check that would wait on a FIFO for ever is interrupted and reported."""

    def expired(signum: int, frame: object) -> None:
        raise TookTooLong(f"{what} did not finish within {seconds:g} s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def zstd_bytes(data: bytes) -> bytes:
    return subprocess.run(["zstd", "-q", "-c"], input=data, capture_output=True, check=True).stdout


def unzstd(path: Path) -> bytes:
    return subprocess.run(["zstd", "-dc", "--", str(path)], capture_output=True, check=True).stdout


def read_member(archive: Path, name: str) -> bytes:
    """One member of a .tar.zst as it is in the archive."""
    return subprocess.run(["tar", "-xOf", "-", name], input=unzstd(archive), capture_output=True, check=True).stdout


def lock_is_free(folder: Path) -> bool:
    """Whether the lock a restore or a factory reset holds on identity-rollback/ can be taken right now."""
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(fd)  # also drops the lock again
    return True


def tar_stream(entries: dict[str, bytes | tarfile.TarInfo]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for name, body in entries.items():
            if isinstance(body, tarfile.TarInfo):
                tar.addfile(body)
                continue
            info = tarfile.TarInfo(name)
            info.size = len(body)
            info.mode = 0o600
            tar.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def craft_archive(dest: Path, entries: dict[str, bytes | tarfile.TarInfo]) -> Path:
    """Write a .tar.zst with exactly these members: names, types and bytes as a hostile stick could carry them."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(zstd_bytes(tar_stream(entries)))
    return dest


def manifest_for(entries: dict[str, bytes | tarfile.TarInfo], **override: object) -> bytes:
    doc: dict[str, object] = {
        "kind": "keystone-identity",
        "format": cfg_lib.ARCHIVE_FORMAT,
        "created": "2026-12-24T01:02:03+00:00",
        "source_host": "old-unit",
        "files": {
            name: hashlib.sha256(body).hexdigest()
            for name, body in entries.items()
            if isinstance(body, bytes) and name != "manifest.json"
        },
    }
    doc.update(override)
    return json.dumps(doc).encode("utf-8")


def good_entries() -> dict[str, bytes | tarfile.TarInfo]:
    return {
        "config.yaml": (FILES_ROOT / "compose/config.default.yaml").read_bytes(),
        "state/device.crt": b"CERT-FROM-STICK\n",
        "state/device.key": b"KEY-FROM-STICK\n",
        "identity.env": b"KEYSTONE_CONTROLLER_IP=192.168.10.1\nKEYSTONE_DEVICE_ENABLED=true\n",
    }


def with_manifest(entries: dict[str, bytes | tarfile.TarInfo], **override: object) -> dict[str, bytes | tarfile.TarInfo]:
    return {**entries, "manifest.json": manifest_for(entries, **override)}


def old_style_archive(paths: cfg_lib.AppliancePaths, dest: Path) -> Path:
    """An archive exactly as the previous tooling wrote it: the whole .env, no manifest."""
    old_members = ("config.yaml", ".env", *STATE_FILES)
    present = [rel for rel in old_members if (paths.keystone_dir / rel).is_file()]
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-C", str(paths.keystone_dir), "-I", "zstd", "-cf", str(dest), *present], check=True)
    return dest


class FakeRunner:
    """Stands in for docker, psql and systemctl. Its `verifier` is what the database stores for the postgres role."""

    def __init__(
        self,
        verifier: str = "",
        *,
        running: bool = True,
        ready_after: int = 0,
        read_rc: int = 0,
        has_role: bool = True,
        stores: bool = True,
        unit_active: bool = False,
        reload_rc: int = 0,
        stop_rc: int = 0,
        keystone: str = "running",
        hook: object = None,
    ) -> None:
        self.verifier = verifier
        self.running = running
        self.ready_after = ready_after
        self.read_rc = read_rc
        self.has_role = has_role
        self.stores = stores
        self.unit_active = unit_active
        self.reload_rc = reload_rc
        self.stop_rc = stop_rc
        self.keystone = keystone  # "running", "exited" or "absent": what docker inspect says about the keystone container
        self.hook = hook  # hook(argv, timeout, stdin_text) -> CmdResult to answer in place of the fake, or None
        self.calls: list[tuple[list[str], float, str | None]] = []
        self.ready_probes = 0

    def run(self, argv: list[str], timeout: float, stdin_text: str | None = None) -> cfg_lib.CmdResult:
        self.calls.append((list(argv), timeout, stdin_text))
        if self.hook is not None:
            answer = self.hook(argv, timeout, stdin_text)  # type: ignore[operator]
            if answer is not None:
                return answer
        if argv[:2] == ["docker", "inspect"] and argv[-1] == "keystone":
            if self.keystone == "absent":
                return cfg_lib.CmdResult(1, "\n", "Error: No such object: keystone")
            return cfg_lib.CmdResult(0, "true\n" if self.keystone == "running" else "false\n", "")
        if argv[:2] == ["docker", "inspect"]:
            return cfg_lib.CmdResult(0, "true\n" if self.running else "false\n", "")
        if argv[:2] == ["docker", "exec"] and "pg_isready" in argv:
            self.ready_probes += 1
            return cfg_lib.CmdResult(0 if self.ready_probes > self.ready_after else 2, "", "")
        if argv[:2] == ["docker", "exec"] and "psql" in argv:
            sql = stdin_text or ""
            altered = re.fullmatch(r"ALTER ROLE postgres PASSWORD '([^']*)';\n", sql)
            if altered:
                if self.stores:
                    self.verifier = altered.group(1)
                return cfg_lib.CmdResult(0, "ALTER ROLE\n", "")
            if sql.startswith("SELECT") and "pg_authid" in sql:
                if self.read_rc:
                    return cfg_lib.CmdResult(self.read_rc, "", "psql: error: connection to server on socket failed")
                return cfg_lib.CmdResult(0, f"postgres|{self.verifier}\n" if self.has_role else "", "")
            return cfg_lib.CmdResult(3, "", "unexpected SQL")
        if argv[:2] == ["docker", "stop"]:
            return cfg_lib.CmdResult(self.stop_rc, "keystone\n", "")
        if argv[:2] == ["docker", "start"]:
            return cfg_lib.CmdResult(0, "keystone\n", "")
        if argv[:2] == ["systemctl", "is-active"]:
            return cfg_lib.CmdResult(0 if self.unit_active else 3, "", "")
        if argv[:2] == ["systemctl", "reload"]:
            return cfg_lib.CmdResult(self.reload_rc, "", "")
        return cfg_lib.CmdResult(1, "", f"unexpected command: {argv}")

    def sql_sent(self) -> list[str]:
        return [text for _, _, text in self.calls if text]

    def alters(self) -> list[str]:
        return [text for text in self.sql_sent() if "ALTER" in text.upper()]

    def verbs(self) -> list[str]:
        return [" ".join(argv[:2]) for argv, _, _ in self.calls]


class SandboxCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def assert_tree_unchanged(self, root: Path, before: dict[str, tuple], msg: str) -> None:
        """Compare with a snapshot and name what differs. assertEqual would spend minutes on a diff of megabytes."""
        after = snapshot(root)
        if after != before:
            changed = sorted(rel for rel in before.keys() | after.keys() if before.get(rel) != after.get(rel))
            self.fail(f"{msg}; differing entries: {changed[:6]}")

    def unit_a(self) -> cfg_lib.AppliancePaths:
        """The old unit: its own identity, portable settings and host-bound values."""
        paths = make_unit(self.root, "unit-a")
        write_identity(paths, "A")
        cfg_lib.update_env_file(paths.env_path, {**host_values("A"), **A_PORTABLE})
        return paths

    def unit_b(self) -> cfg_lib.AppliancePaths:
        """The unit being restored onto, with a fake runner so no command can leave the sandbox."""
        paths = make_unit(self.root, "unit-b")
        write_identity(paths, "B")
        cfg_lib.update_env_file(paths.env_path, {**host_values("B"), **B_PORTABLE})
        paths.runner = FakeRunner()
        return paths


class TestHelperTests(SandboxCase):
    def test_snapshot_never_opens_a_fifo(self) -> None:
        tree = self.root / "tree"
        tree.mkdir()
        (tree / "file").write_bytes(b"x")
        os.mkfifo(tree / "pipe")  # reading it would block for ever: a refusal that left one behind must fail, not stall
        snap = snapshot(tree)
        self.assertEqual(snap["pipe"], ("other", stat.S_IFIFO))
        self.assertEqual(snap["file"], ("file", stat.S_IMODE((tree / "file").stat().st_mode), b"x"))
        self.assertEqual(contents(tree), {"file": b"x", "pipe": stat.S_IFIFO})

    def test_a_changed_tree_is_reported_by_name_without_a_diff_of_its_bytes(self) -> None:
        tree = self.root / "tree"
        tree.mkdir()
        (tree / "kept").write_bytes(os.urandom(2 * 1024 * 1024))
        before = snapshot(tree)
        self.assert_tree_unchanged(tree, before, "nothing changed yet")
        (tree / "left-behind").write_bytes(os.urandom(2 * 1024 * 1024))
        started = time.monotonic()
        with self.assertRaises(AssertionError) as caught:
            self.assert_tree_unchanged(tree, before, "the tree changed")
        self.assertIn("left-behind", str(caught.exception))
        self.assertLess(len(str(caught.exception)), 300)
        self.assertLess(time.monotonic() - started, 10)

    def test_time_limit_turns_a_stall_into_a_failure(self) -> None:
        pipe = self.root / "pipe"
        os.mkfifo(pipe)
        handler_before = signal.getsignal(signal.SIGALRM)
        started = time.monotonic()
        with self.assertRaises(TookTooLong) as caught:
            with time_limit(0.3, "reading a pipe nobody writes to"):
                try:
                    pipe.read_bytes()  # blocks for ever without the limit
                except Exception:  # noqa: BLE001 - what a library's catch-all would do
                    self.fail("the limit must not be something an `except Exception` can swallow")
        self.assertIn("did not finish within 0.3 s", str(caught.exception))
        self.assertLess(time.monotonic() - started, 10)
        # Afterwards no timer is left running and the previous handler is back.
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        self.assertEqual(signal.getsignal(signal.SIGALRM), handler_before)
        with time_limit(30, "something quick"):
            pass
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)


class ClassificationTests(SandboxCase):
    def _gpu_autoconfig_written_keys(self) -> set[str]:
        """Keys gpu-autoconfig hands to update_env_vars, read from its source."""
        tree = ast.parse((BIN_DIR / "gpu-autoconfig.py").read_text(encoding="utf-8"))
        found: set[str] = set()

        def keys_of(node: ast.AST) -> None:
            if isinstance(node, ast.Dict):
                found.update(k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str))

        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "update_env_vars":
                for arg in node.args:
                    keys_of(arg)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id == "env_updates" and node.value is not None:
                        keys_of(node.value)
                    if (
                        isinstance(target, ast.Subscript)
                        and getattr(target.value, "id", "") == "env_updates"
                        and isinstance(target.slice, ast.Constant)
                    ):
                        found.add(str(target.slice.value))
        return found

    def test_every_compose_variable_and_written_key_is_classified_exactly_once(self) -> None:
        portable, host = cfg_lib.PORTABLE_ENV_KEYS, cfg_lib.HOST_ENV_KEYS
        self.assertEqual(len(set(portable)), len(portable))
        self.assertEqual(len(set(host)), len(host))
        self.assertEqual(set(portable) & set(host), set(), "a key must be in exactly one list")

        compose_vars: set[str] = set()
        for yml in sorted((FILES_ROOT / "compose").glob("*.yml")):
            compose_vars.update(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)", yml.read_text(encoding="utf-8")))
        self.assertGreaterEqual(len(compose_vars), 26)

        paths = make_unit(self.root)
        init_keys = set(cfg_lib.read_env_map(paths.env_path))
        s = cfg_lib.load_all_settings(paths)
        s.gpu_pin_mode = "manual"
        s.keystone_gpu_uuid = s.whisper_gpu_uuid = s.ollama_gpu_uuid = "GPU-1234"
        s.controller_api_key, s.vision_api_key, s.trusted_peers = "k", "v", "10.0.0.2"
        cfg_lib.save_all_settings(paths, s)
        saved_keys = set(cfg_lib.read_env_map(paths.env_path))
        gpu_keys = self._gpu_autoconfig_written_keys()
        self.assertIn("KEYSTONE_AUTOCONFIG_MODE", gpu_keys)
        self.assertIn("KEYSTONE_DEVICE_ADVERTISE_IP", gpu_keys)

        classified = set(portable) | set(host)
        for source, keys in (
            ("compose files", compose_vars),
            ("ensure_initial_env", init_keys),
            ("save_all_settings", saved_keys),
            ("gpu-autoconfig", gpu_keys),
        ):
            self.assertEqual(keys - classified, set(), f"unclassified .env keys used by {source}")

    def test_what_is_portable_and_what_is_bound_to_the_unit(self) -> None:
        self.assertEqual(
            set(cfg_lib.PORTABLE_ENV_KEYS),
            {
                "KEYSTONE_CONTROLLER_IP",
                "KEYSTONE_CONTROLLER_TRUSTED_PEERS",
                "KEYSTONE_CONTROLLER_API_KEY",
                "KEYSTONE_CONTROLLER_API_FINGERPRINT",
                "KEYSTONE_DEVICE_ENABLED",
                "KEYSTONE_VISION_API_KEY",
            },
        )
        for key in (
            PG_KEY,
            "KEYSTONE_DEVICE_ADVERTISE_IP",
            "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO",
            "WHISPER_COMPUTE_PIN",
            "COMPOSE_FILE",
            "KEYSTONE_IMAGE_TAG",
            "KEYSTONE_VISIBLE_DEVICES",
        ):
            self.assertIn(key, cfg_lib.HOST_ENV_KEYS)
        self.assertNotIn(".env", cfg_lib.IDENTITY_FILES)
        # Keystone pins the console's certificate once per channel and never replaces a pin file that exists
        # (tls.py load_or_pin_fingerprint): a reset or a restore that left one behind would leave a stale pin.
        for channel in ("control", "search", "api"):
            for kind in ("pem", "sha256"):
                self.assertIn(f"state/controller-{channel}.{kind}", cfg_lib.IDENTITY_FILES)
        upstream = FILES_ROOT.parent.parent / "keystone" / "src" / "keystone" / "cli.py"
        if upstream.is_file():  # the appliance's own tree does not carry Keystone's source
            source = upstream.read_text(encoding="utf-8")
            listed = source[source.index("_CONTROLLER_PIN_FILES = (") :].split(")", 1)[0]
            self.assertEqual(
                sorted(re.findall(r'"(controller-[a-z]+\.[a-z0-9]+)"', listed)),
                sorted(Path(rel).name for rel in cfg_lib.IDENTITY_FILES if rel.startswith("state/controller-")),
            )
        self.assertEqual(cfg_lib.ARCHIVE_FORMAT, 2)


class BackupTests(SandboxCase):
    def test_new_backup_holds_no_host_bound_value_and_no_member_named_env(self) -> None:
        paths = self.unit_a()
        arc = self.root / "usb/keystone-identity-a.tar.zst"
        members = cfg_lib.create_identity_archive(paths, arc)

        listing = subprocess.run(["tar", "-I", "zstd", "-tf", str(arc)], capture_output=True, text=True, check=True)
        names = sorted(listing.stdout.split())
        self.assertEqual(names, sorted(members))
        self.assertNotIn(".env", names)
        self.assertEqual(set(names), {"config.yaml", *STATE_FILES, "identity.env", "manifest.json"})
        self.assertEqual(stat.S_IMODE(arc.stat().st_mode), 0o600)

        raw = unzstd(arc)
        for key, value in host_values("A").items():
            self.assertNotIn(value.encode(), raw, f"host-bound value of {key} is in the backup")
            self.assertNotIn(f"{key}=".encode(), raw, f"host-bound key {key} is in the backup")

        out = self.root / "unpacked"
        out.mkdir()
        subprocess.run(["tar", "-I", "zstd", "-xf", str(arc), "-C", str(out)], check=True)
        self.assertEqual(
            (out / "identity.env").read_text(encoding="utf-8"),
            "".join(f"{key}={A_PORTABLE[key]}\n" for key in cfg_lib.PORTABLE_ENV_KEYS),
        )
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["kind"], "keystone-identity")
        self.assertEqual(manifest["format"], 2)
        self.assertEqual(set(manifest), {"kind", "format", "created", "source_host", "files", "omitted_settings"})
        self.assertEqual(set(manifest["files"]), set(names) - {"manifest.json"})
        for rel, digest in manifest["files"].items():
            self.assertEqual(hashlib.sha256((out / rel).read_bytes()).hexdigest(), digest)
            if rel != "identity.env":
                self.assertEqual((out / rel).read_bytes(), (paths.keystone_dir / rel).read_bytes())
        self.assertFalse(list(paths.keystone_dir.glob(".identity-*")), "the private staging directory must be gone")

    def test_previous_tooling_refuses_a_new_backup_whole(self) -> None:
        # The member check of the restore this change replaces, kept as a fixture: it rejected any unknown name
        # before extracting. A new archive must trip it, so old tooling can never install six lines as a whole .env.
        old_allowed = {"config.yaml", ".env", *STATE_FILES}
        arc = self.root / "new.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        listing = subprocess.run(["tar", "-I", "zstd", "-tf", str(arc)], capture_output=True, text=True, check=True)
        refused = [name for name in listing.stdout.split() if name not in old_allowed]
        self.assertEqual(sorted(refused), ["identity.env", "manifest.json"])

    def test_backup_skips_links_and_leaves_out_a_value_a_restore_would_refuse(self) -> None:
        paths = self.unit_a()
        secret = self.root / "outside-secret"
        secret.write_text("NOT-PART-OF-THE-IDENTITY", encoding="utf-8")
        (paths.state_dir / "device.key").unlink()
        (paths.state_dir / "device.key").symlink_to(secret)
        cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_VISION_API_KEY": "sk-${KEYSTONE_PG_ADMIN_PASSWORD}"})

        arc = self.root / "a.tar.zst"
        members = cfg_lib.create_identity_archive(paths, arc)
        self.assertNotIn("state/device.key", members)
        raw = unzstd(arc)
        self.assertNotIn(b"NOT-PART-OF-THE-IDENTITY", raw)
        self.assertNotIn(b"${", raw)

        target = self.unit_b()
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        self.assertNotIn("KEYSTONE_VISION_API_KEY", inspected["settings"])
        self.assertTrue(any("KEYSTONE_VISION_API_KEY" in text for text in inspected["warnings"]))
        report = cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual(cfg_lib.read_env_map(target.env_path)["KEYSTONE_VISION_API_KEY"], "B-vision-key")
        self.assertIn("KEYSTONE_VISION_API_KEY", report["settings_kept_local"])

    def test_nothing_to_back_up_raises_as_before(self) -> None:
        paths = bare_unit(self.root)
        with self.assertRaises(FileNotFoundError):
            cfg_lib.create_identity_archive(paths, self.root / "x.tar.zst")
        self.assertFalse((self.root / "x.tar.zst").exists())

    def test_factory_reset_keeps_its_rollback_beside_appliance_json(self) -> None:
        paths = self.unit_a()
        rollback = cfg_lib.factory_reset_adoption_identity(paths)
        self.assertIsNotNone(rollback)
        assert rollback is not None
        self.assertEqual(rollback.parent, paths.appliance_state_path.parent / "identity-rollback")
        self.assertEqual(stat.S_IMODE(rollback.parent.stat().st_mode), 0o700)
        self.assertFalse((paths.state_dir / "backups").exists())
        for rel in STATE_FILES:
            self.assertFalse((paths.keystone_dir / rel).exists())
        # It is a format-2 archive, restorable like any other backup, and holds no database key.
        self.assertNotIn(host_values("A")[PG_KEY].encode(), unzstd(rollback))
        cfg_lib.restore_identity_archive(paths, rollback)
        for rel in STATE_FILES:
            self.assertEqual((paths.keystone_dir / rel).read_text(encoding="utf-8"), f"A:{rel}\n")

    def test_usb_wrappers_keep_working_on_a_mounted_stick(self) -> None:
        stick = self.root / "stick"
        stick.mkdir()
        usb = {"path": "/dev/null", "mountpoint": str(stick)}
        dest = cfg_lib.backup_identity_to_usb(self.unit_a(), usb)
        self.assertTrue(dest.is_file())
        # A link planted on the stick is never picked up, however new it is.
        (stick / "keystone-identity-zz-link.tar.zst").symlink_to("/dev/zero")

        target = self.unit_b()
        inspected = cfg_lib.inspect_latest_identity_on_usb(target, usb)
        self.assertEqual(inspected["archive"], dest.name)
        cfg_lib.discard_inspected_identity(target, inspected)
        (stick / "keystone-identity-zz-link.tar.zst").unlink()

        name, files = cfg_lib.restore_latest_identity_from_usb(target, usb)
        self.assertEqual(name, dest.name)
        self.assertIn("state/device.key", files)
        self.assertEqual((target.state_dir / "device.key").read_text(encoding="utf-8"), "A:state/device.key\n")

        empty = self.root / "empty-stick"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            cfg_lib.inspect_latest_identity_on_usb(target, {"path": "/dev/null", "mountpoint": str(empty)})

    def test_unmounted_stick_is_mounted_read_only_through_the_runner(self) -> None:
        good = self.root / "keystone-identity-a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), good)
        target = self.unit_b()
        device = "/dev/keystone-test-no-such-device"
        mounted: list[Path] = []

        def fake_mount(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            if argv[0] == "mount":
                mounted.append(Path(argv[-1]))
                shutil.copy2(good, mounted[-1] / good.name)  # what the stick holds appears at the mount point
                return cfg_lib.CmdResult(0, "", "")
            if argv[0] == "umount":
                (Path(argv[-1]) / good.name).unlink()
                return cfg_lib.CmdResult(0, "", "")
            return None

        real_run = subprocess.run

        def no_direct_mount(argv: list[str], *args: object, **kwargs: object) -> object:
            if argv and argv[0] in ("mount", "umount"):
                raise AssertionError(f"{argv[0]} was started directly, not through the runner")
            return real_run(argv, *args, **kwargs)  # type: ignore[call-overload]

        patcher = mock.patch.object(cfg_lib.subprocess, "run", no_direct_mount)
        patcher.start()
        self.addCleanup(patcher.stop)

        target.runner = FakeRunner(hook=fake_mount)
        inspected = cfg_lib.inspect_latest_identity_on_usb(target, {"path": device, "mountpoint": ""})
        self.assertEqual(inspected["archive"], good.name)
        self.assertEqual(len(mounted), 1)
        self.assertEqual(
            [argv for argv, _, _ in target.runner.calls],
            [["mount", "-o", "ro,nodev,nosuid,noexec", device, str(mounted[0])], ["umount", str(mounted[0])]],
        )
        self.assertFalse(mounted[0].exists(), "the temporary mount point is removed")
        # The stick is gone by now; the checked private copy is what gets applied.
        cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual((target.state_dir / "device.key").read_text(encoding="utf-8"), "A:state/device.key\n")

        # A stick that cannot be mounted: an error, nothing changed. The unmount is still tried, because a mount call
        # that reports a failure may have mounted all the same. Without a runner a sandbox mounts nothing.
        other = make_unit(self.root, "unit-c")
        before = snapshot(self.root / "unit-c")
        for runner in (FakeRunner(hook=lambda argv, *_: cfg_lib.CmdResult(32, "", "mount: wrong fs type")), None):
            other.runner = runner
            with self.assertRaises(OSError):
                cfg_lib.inspect_latest_identity_on_usb(other, {"path": device, "mountpoint": ""})
            if runner is not None:
                self.assertEqual([argv[0] for argv, _, _ in runner.calls], ["mount", "umount"])
        self.assert_tree_unchanged(self.root / "unit-c", before, "a stick that cannot be mounted changes nothing")

    def test_failed_backup_leaves_nothing_under_the_final_name(self) -> None:
        source = self.unit_a()
        stick = self.root / "stick"
        stick.mkdir()
        usb = {"path": "/dev/null", "mountpoint": str(stick)}
        older = cfg_lib.backup_identity_to_usb(source, usb)
        past = time.time() - 3600
        os.utime(older, (past, past))

        # A compressor that dies part-way (a full stick, a pulled stick).
        broken = self.root / "broken-tools"
        broken.mkdir()
        (broken / "zstd").write_text("#!/bin/sh\nprintf 'partial'\nexit 1\n", encoding="utf-8")
        (broken / "zstd").chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{broken}{os.pathsep}{os.environ['PATH']}"}), quiet_stderr():
            with self.assertRaises(subprocess.CalledProcessError):
                cfg_lib.create_identity_archive(source, stick / "keystone-identity-newer.tar.zst")
            good_bytes = older.read_bytes()
            with self.assertRaises(subprocess.CalledProcessError):
                cfg_lib.create_identity_archive(source, older)  # the same name again: the good archive must survive
        self.assertEqual([p.name for p in stick.iterdir()], [older.name], "no damaged archive, no temporary file")
        self.assertEqual(older.read_bytes(), good_bytes)

        # So the good backup is still the newest one a restore finds.
        target = self.unit_b()
        inspected = cfg_lib.inspect_latest_identity_on_usb(target, usb)
        self.assertEqual(inspected["archive"], older.name)
        cfg_lib.discard_inspected_identity(target, inspected)
        self.assertFalse(list(source.keystone_dir.glob(".identity-*")), "the private staging directory must be gone")

    def test_temporary_name_left_on_the_stick_is_replaced_and_never_followed(self) -> None:
        source = self.unit_a()
        arc = self.root / "stick/keystone-identity-a.tar.zst"
        arc.parent.mkdir()
        part = Path(f"{arc}.part")
        part.write_bytes(b"cut off by a power loss")
        cfg_lib.create_identity_archive(source, arc)
        self.assertEqual([p.name for p in arc.parent.iterdir()], [arc.name])

        victim = self.root / "victim"
        victim.write_text("UNTOUCHED", encoding="utf-8")
        part.symlink_to(victim)
        cfg_lib.create_identity_archive(source, arc)  # the planted link is removed, never followed
        self.assertEqual(victim.read_text(encoding="utf-8"), "UNTOUCHED", "nothing is written through a link")
        self.assertEqual([p.name for p in arc.parent.iterdir()], [arc.name])
        self.assertTrue(arc.is_file() and not arc.is_symlink())
        self.assertEqual(stat.S_IMODE(arc.stat().st_mode), 0o600)

    def test_file_already_under_the_temporary_name_is_never_reused(self) -> None:
        # Reused, it would hand its own mode, owner and other names on to the finished archive.
        source = self.unit_a()
        stick = self.root / "stick"
        stick.mkdir()
        old_umask = os.umask(0o022)
        try:
            lax = stick / "keystone-identity-a.tar.zst"
            leftover = Path(f"{lax}.part")
            leftover.write_bytes(b"left by whoever had the stick before")
            leftover.chmod(0o666)
            cfg_lib.create_identity_archive(source, lax)
            self.assertEqual(stat.S_IMODE(lax.stat().st_mode), 0o600, "the archive holds the device keys and the API keys")

            shared = stick / "keystone-identity-b.tar.zst"
            other = stick / "some-other-file"
            other.write_bytes(b"NOT AN ARCHIVE")
            os.link(other, f"{shared}.part")  # a second name for the temporary file
            cfg_lib.create_identity_archive(source, shared)
        finally:
            os.umask(old_umask)
        self.assertEqual(other.read_bytes(), b"NOT AN ARCHIVE", "the other name does not become the archive")
        self.assertEqual((other.stat().st_nlink, shared.stat().st_nlink), (1, 1))
        self.assertEqual(stat.S_IMODE(shared.stat().st_mode), 0o600)
        self.assertEqual(sorted(p.name for p in stick.iterdir()), [lax.name, shared.name, other.name])
        target = self.unit_b()
        for arc in (lax, shared):
            inspected = cfg_lib.inspect_identity_archive(target, arc)
            self.assertEqual(inspected["settings"], A_PORTABLE)
            cfg_lib.discard_inspected_identity(target, inspected)

    def test_name_taken_again_just_before_the_archive_is_opened_is_not_used(self) -> None:
        # Whoever is faster than the open, after the leftover was removed, gets a refusal: nothing is followed or reused.
        source = self.unit_a()
        stick = self.root / "stick"
        stick.mkdir()
        arc = stick / "keystone-identity-a.tar.zst"
        part = Path(f"{arc}.part")
        victim = self.root / "victim"
        real_unlink = Path.unlink

        for label, plant in (("a link", lambda: part.symlink_to(victim)), ("a second name of a file", lambda: os.link(victim, part))):
            with self.subTest(planted=label):
                victim.write_text("UNTOUCHED", encoding="utf-8")
                planted: list[str] = []

                def unlink(path: Path, missing_ok: bool = False) -> None:
                    real_unlink(path, missing_ok=missing_ok)
                    if path == part and not planted:
                        planted.append(label)
                        plant()

                with mock.patch.object(cfg_lib.Path, "unlink", unlink):
                    with self.assertRaises(FileExistsError):
                        cfg_lib.create_identity_archive(source, arc)
                self.assertEqual(planted, [label], "fixture: the name was taken between the removal and the open")
                self.assertEqual(victim.read_text(encoding="utf-8"), "UNTOUCHED")
                self.assertEqual(victim.stat().st_nlink, 1)
                self.assertEqual(list(stick.iterdir()), [], "no archive, and the temporary name is cleared again")

    def test_backup_leaves_out_settings_that_are_absent_from_env(self) -> None:
        # Only a rollback copy records a setting that is absent. An ordinary backup must not: on the unit it is
        # restored onto, a line "KEY=" would read as a setting the old unit had.
        paths = make_unit(self.root, "unit-sparse")
        write_identity(paths, "S")
        present = {"KEYSTONE_CONTROLLER_IP": "192.168.50.1", "KEYSTONE_CONTROLLER_API_KEY": "", "KEYSTONE_DEVICE_ENABLED": "true"}
        cfg_lib.update_env_file(paths.env_path, present)
        env = cfg_lib.read_env_map(paths.env_path)
        absent = [key for key in cfg_lib.PORTABLE_ENV_KEYS if key not in env]
        self.assertEqual(
            absent, ["KEYSTONE_CONTROLLER_TRUSTED_PEERS", "KEYSTONE_CONTROLLER_API_FINGERPRINT", "KEYSTONE_VISION_API_KEY"],
            "fixture: three of the six settings are not in this unit's .env",
        )
        arc = self.root / "usb/sparse.tar.zst"
        cfg_lib.create_identity_archive(paths, arc)
        self.assertEqual(
            read_member(arc, "identity.env").decode("utf-8"),
            "KEYSTONE_CONTROLLER_IP=192.168.50.1\nKEYSTONE_CONTROLLER_API_KEY=\nKEYSTONE_DEVICE_ENABLED=true\n",
            "one line per setting that is in .env, an empty one included, and none for a setting that is not",
        )
        manifest = json.loads(read_member(arc, "manifest.json"))
        self.assertEqual(manifest["omitted_settings"], [])
        self.assertNotIn("exact_settings", manifest)
        self.assertNotIn("absent_files", manifest)
        target = self.unit_b()
        self.assertEqual(set(cfg_lib.inspect_identity_archive(target, arc)["settings"]), set(present))

    def test_backup_warnings_name_what_a_backup_leaves_out(self) -> None:
        paths = self.unit_a()
        self.assertEqual(cfg_lib.identity_backup_warnings(paths), [], "nothing is left out of an ordinary unit's backup")
        self.assertEqual(cfg_lib.identity_backup_warnings(bare_unit(self.root)), [], "no .env and no config.yaml: nothing to say")

        odd_key, odd_console = "sk-live!key#1", "protect.example"
        cfg_lib.update_env_file(paths.env_path, {"KEYSTONE_VISION_API_KEY": odd_key, "KEYSTONE_CONTROLLER_IP": odd_console})
        real_config = self.root / "config-kept-elsewhere.yaml"
        shutil.move(str(paths.config_path), real_config)
        paths.config_path.symlink_to(real_config)
        before = snapshot(self.root / "unit-a")
        lines = cfg_lib.identity_backup_warnings(paths)
        self.assert_tree_unchanged(self.root / "unit-a", before, "the function only reads")
        self.assertEqual(len(lines), 3)
        self.assertIn("KEYSTONE_CONTROLLER_IP", lines[0])
        self.assertIn("KEYSTONE_VISION_API_KEY", lines[1])
        self.assertEqual(lines[2], "The backup does not hold config.yaml: it is a symbolic link or not a regular file.")
        for line in lines:
            self.assertTrue(line.startswith("The backup does not hold "), line)
            self.assertNotIn(odd_key, line, "a setting is named, its value never shown")
            self.assertNotIn(odd_console, line)
            self.assertNotRegex(line, r"[\x00-\x1f]")

        # The lines say exactly what the backup made a moment later leaves out.
        arc = self.root / "usb/a.tar.zst"
        members = cfg_lib.create_identity_archive(paths, arc)
        self.assertNotIn("config.yaml", members)
        manifest = json.loads(read_member(arc, "manifest.json"))
        self.assertEqual(manifest["omitted_settings"], ["KEYSTONE_CONTROLLER_IP", "KEYSTONE_VISION_API_KEY"])
        self.assertEqual(
            [key for key in cfg_lib.PORTABLE_ENV_KEYS if any(f" {key}:" in line for line in lines)], manifest["omitted_settings"]
        )
        self.assertNotIn(odd_key.encode(), unzstd(arc))

        # Anything that is not a plain file counts, and a config.yaml that is not there is not "left out".
        paths.config_path.unlink()
        self.assertEqual(len(cfg_lib.identity_backup_warnings(paths)), 2)
        paths.config_path.mkdir()
        self.assertEqual(cfg_lib.identity_backup_warnings(paths)[-1], lines[2])
        paths.config_path.rmdir()
        os.mkfifo(paths.config_path)
        with time_limit(20, "looking at a config.yaml that is a pipe"):
            self.assertEqual(cfg_lib.identity_backup_warnings(paths)[-1], lines[2])

    def test_stick_inspection_considers_plain_files_only(self) -> None:
        stick = self.root / "stick"
        stick.mkdir()
        usb = {"path": "/dev/null", "mountpoint": str(stick)}
        real = cfg_lib.backup_identity_to_usb(self.unit_a(), usb)
        an_hour_ago = time.time() - 3600
        os.utime(real, (an_hour_ago, an_hour_ago))

        # Newer than the real backup, each of them, and none of them a plain file on the stick.
        newer_elsewhere = self.root / "elsewhere/keystone-identity-newer.tar.zst"
        craft_archive(newer_elsewhere, with_manifest(good_entries()))
        (stick / "keystone-identity-zz-link-to-a-newer-archive.tar.zst").symlink_to(newer_elsewhere)
        (stick / "keystone-identity-zz-dangling-link.tar.zst").symlink_to(self.root / "no-such-file")
        (stick / "keystone-identity-zz-directory.tar.zst").mkdir()
        os.mkfifo(stick / "keystone-identity-zz-pipe.tar.zst")

        target = self.unit_b()
        with time_limit(20, "inspecting the stick"):
            inspected = cfg_lib.inspect_latest_identity_on_usb(target, usb)
        self.assertEqual(inspected["archive"], real.name, "the newest plain file is taken; links are judged by lstat")
        self.assertEqual(inspected["settings"], A_PORTABLE)
        cfg_lib.discard_inspected_identity(target, inspected)

        real.unlink()
        with self.assertRaises(FileNotFoundError), time_limit(20, "inspecting a stick without a plain archive"):
            cfg_lib.inspect_latest_identity_on_usb(target, usb)
        self.assertEqual(target.runner.calls, [])

    def test_archive_is_private_from_its_first_byte(self) -> None:
        source = self.unit_a()
        real_zstd = shutil.which("zstd")
        assert real_zstd is not None
        tools = self.root / "watching-tools"
        tools.mkdir()
        seen = self.root / "modes-while-writing"
        arc = self.root / "usb/keystone-identity-a.tar.zst"
        # A compressor that first notes what is in the destination directory at that moment, and with which mode.
        (tools / "zstd").write_text(
            f"#!/bin/sh\nfor f in '{arc.parent}'/*; do stat -c '%a %n' \"$f\"; done > '{seen}'\nexec '{real_zstd}' \"$@\"\n",
            encoding="utf-8",
        )
        (tools / "zstd").chmod(0o755)
        old_umask = os.umask(0o022)
        try:
            with mock.patch.dict(os.environ, {"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}):
                cfg_lib.create_identity_archive(source, arc)
        finally:
            os.umask(old_umask)
        self.assertEqual(
            seen.read_text(encoding="utf-8").splitlines(), [f"600 {arc}.part"],
            "while it is written the archive is private and not yet under the name a restore looks for",
        )
        self.assertEqual(stat.S_IMODE(arc.stat().st_mode), 0o600)
        self.assertEqual([p.name for p in arc.parent.iterdir()], [arc.name])
        target = self.unit_b()
        self.assertEqual(cfg_lib.inspect_identity_archive(target, arc)["settings"], A_PORTABLE)

    def test_identity_file_over_1_mib_cannot_be_backed_up(self) -> None:
        paths = self.unit_a()
        (paths.state_dir / "device-state.json").write_bytes(b"x" * (1024 * 1024 + 1))
        arc = self.root / "usb/big.tar.zst"
        with self.assertRaises(ValueError) as caught:
            cfg_lib.create_identity_archive(paths, arc)
        self.assertIn("larger than 1 MiB", str(caught.exception))
        self.assertFalse(arc.exists())
        self.assertFalse(list(paths.keystone_dir.glob(".identity-*")))
        # Exactly 1 MiB is still fine.
        (paths.state_dir / "device-state.json").write_bytes(b"x" * (1024 * 1024))
        self.assertIn("state/device-state.json", cfg_lib.create_identity_archive(paths, arc))

    def test_manifest_hashes_are_of_the_archived_bytes(self) -> None:
        # Keystone rewrites device-state.json while it runs. The manifest must describe the copy that was archived.
        paths = self.unit_a()
        live = paths.state_dir / "device-state.json"
        real_stage = cfg_lib._stage_local_identity_file

        def stage_then_rewrite(root: Path, rel: str, dest: Path) -> bool:
            done = real_stage(root, rel, dest)
            if rel == "state/device-state.json":
                live.write_text("REWRITTEN-BY-KEYSTONE-DURING-THE-BACKUP\n", encoding="utf-8")
            return done

        arc = self.root / "a.tar.zst"
        with mock.patch.object(cfg_lib, "_stage_local_identity_file", stage_then_rewrite):
            cfg_lib.create_identity_archive(paths, arc)
        self.assertIn("REWRITTEN", live.read_text(encoding="utf-8"), "fixture: the live file did change")
        out = self.root / "unpacked"
        out.mkdir()
        subprocess.run(["tar", "-I", "zstd", "-xf", str(arc), "-C", str(out)], check=True)
        archived = (out / "state/device-state.json").read_bytes()
        self.assertEqual(archived, b"A:state/device-state.json\n")
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["files"]["state/device-state.json"], hashlib.sha256(archived).hexdigest())
        target = self.unit_b()
        cfg_lib.restore_identity_archive(target, arc)  # so the archive agrees with itself and restores
        self.assertEqual((target.state_dir / "device-state.json").read_bytes(), archived)


class RestoreTableTests(SandboxCase):
    def _assert_table(self, target: cfg_lib.AppliancePaths, before: dict[str, str]) -> None:
        after = cfg_lib.read_env_map(target.env_path)
        for key in cfg_lib.PORTABLE_ENV_KEYS:
            self.assertEqual(after[key], A_PORTABLE[key], f"{key} must come from the backup")
        for key, value in host_values("B").items():
            self.assertEqual(after[key], value, f"{key} must stay this unit's own")
        self.assertEqual(set(after), set(before), "a restore adds no key the unit did not have")
        text = target.env_path.read_text(encoding="utf-8")
        for value in host_values("A").values():
            self.assertNotIn(value, text)
        for rel in STATE_FILES:
            self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"A:{rel}\n")
        self.assertIn("# config of unit A", target.config_path.read_text(encoding="utf-8"))

    def test_new_archive_key_by_key(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        with target.env_path.open("a", encoding="utf-8") as fh:
            fh.write("# a note the operator left in this unit's .env\n")
        before = cfg_lib.read_env_map(target.env_path)

        inspected = cfg_lib.inspect_identity_archive(target, arc)
        self.assertEqual(inspected["format"], 2)
        self.assertEqual(inspected["settings"], A_PORTABLE)
        self.assertEqual(inspected["controller_ip"], "192.168.10.1")
        self.assertEqual(inspected["local_controller_ip"], "192.168.99.1")
        self.assertEqual(inspected["ignored_keys"], [])
        self.assertEqual(target.runner.calls, [], "inspecting must not touch Keystone")
        self.assertEqual(cfg_lib.read_env_map(target.env_path), before)

        report = cfg_lib.apply_identity_restore(target, inspected)
        self._assert_table(target, before)
        self.assertIn("# a note the operator left in this unit's .env", target.env_path.read_text(encoding="utf-8"))
        self.assertEqual(report["files_restored"], ["config.yaml", *STATE_FILES])
        self.assertEqual(report["settings_applied"], list(cfg_lib.PORTABLE_ENV_KEYS))
        self.assertEqual(set(report["settings_kept_local"]), set(host_values("B")))
        self.assertEqual((report["controller_ip_before"], report["controller_ip"]), ("192.168.99.1", "192.168.10.1"))
        self.assertEqual(report["format"], 2)
        self.assertEqual(report["warnings"], [])
        self.assertTrue(report["keystone_stopped"])
        # Keystone is stopped before anything is written, and nothing else is run: no reconcile, no start.
        self.assertEqual([argv for argv, _, _ in target.runner.calls], [["docker", "stop", "-t", "20", "keystone"]])
        rollback = Path(report["rollback_path"])
        self.assertEqual(rollback.parent, target.appliance_state_path.parent / "identity-rollback")
        self.assertEqual(stat.S_IMODE(rollback.stat().st_mode), 0o600)
        self.assertFalse(list(target.keystone_dir.glob(".identity-*")), "private copies must be removed")
        self.assertEqual(stat.S_IMODE((target.state_dir / "device.key").stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(target.config_path.stat().st_mode), 0o640)
        self.assertEqual(stat.S_IMODE(target.env_path.stat().st_mode), 0o600)

        lines = cfg_lib.format_identity_restore_report(report)
        joined = "\n".join(lines)
        self.assertIn("192.168.10.1 (was 192.168.99.1)", joined)
        self.assertIn(PG_KEY, joined)
        for secret in ("A-protect-api-key_123", "sk-A-vision.key+/=", host_values("B")[PG_KEY]):
            self.assertNotIn(secret, joined)

        # The rollback copy is itself a backup: restoring it brings unit B's own identity back.
        cfg_lib.restore_identity_archive(target, rollback)
        for rel in STATE_FILES:
            self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"B:{rel}\n")
        self.assertEqual(cfg_lib.read_env_map(target.env_path)["KEYSTONE_CONTROLLER_IP"], "192.168.99.1")

    def test_old_archive_key_by_key(self) -> None:
        arc = old_style_archive(self.unit_a(), self.root / "usb/old.tar.zst")
        self.assertIn(host_values("A")[PG_KEY].encode(), unzstd(arc), "fixture: an old archive carries the old key")
        target = self.unit_b()
        before = cfg_lib.read_env_map(target.env_path)
        env_inode_before = target.env_path.read_bytes()

        inspected = cfg_lib.inspect_identity_archive(target, arc)
        self.assertEqual(inspected["format"], 1)
        self.assertEqual(inspected["settings"], A_PORTABLE)
        self.assertEqual(set(inspected["ignored_keys"]), set(host_values("A")))
        report = cfg_lib.apply_identity_restore(target, inspected)

        self._assert_table(target, before)
        self.assertNotEqual(target.env_path.read_bytes(), (self.root / "unit-a/opt/keystone/.env").read_bytes())
        self.assertNotEqual(target.env_path.read_bytes(), env_inode_before)
        self.assertEqual(set(report["ignored_keys"]), set(host_values("A")))
        self.assertTrue(any("older software" in text for text in report["warnings"]))
        self.assertIn("Ignored in the old backup", "\n".join(cfg_lib.format_identity_restore_report(report)))

    def test_bare_directory_generates_its_own_key(self) -> None:
        source = self.unit_a()
        new_arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(source, new_arc)
        old_arc = old_style_archive(source, self.root / "usb/old.tar.zst")

        for label, arc in (("new", new_arc), ("old", old_arc)):
            with self.subTest(archive=label):
                target = bare_unit(self.root, f"bare-{label}")
                target.runner = FakeRunner()
                report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
                env = cfg_lib.read_env_map(target.env_path)
                for key in cfg_lib.PORTABLE_ENV_KEYS:
                    self.assertEqual(env[key], A_PORTABLE[key])
                self.assertRegex(env[PG_KEY], r"^[0-9a-f]{40}$", "the key is generated here, not imported")
                self.assertEqual(env["COMPOSE_FILE"], cfg_lib.default_compose_chain(target.keystone_dir))
                self.assertEqual(env["KEYSTONE_DEVICE_ADVERTISE_IP"], "")
                self.assertEqual(env["KEYSTONE_GPU_PIN_MODE"], "auto")
                self.assertNotIn("SOMETHING_LOCAL", env)
                text = target.env_path.read_text(encoding="utf-8")
                for value in host_values("A").values():
                    self.assertNotIn(value, text)
                self.assertEqual(report["rollback_path"], "", "a bare directory has no previous identity")
                self.assertEqual((target.state_dir / "aiport/device.key").read_text(encoding="utf-8"), "A:state/aiport/device.key\n")

    def test_empty_archive_value_never_replaces_a_local_value(self) -> None:
        source = self.unit_a()
        cfg_lib.update_env_file(source.env_path, {"KEYSTONE_CONTROLLER_API_KEY": "", "KEYSTONE_VISION_API_KEY": ""})
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(source, arc)
        target = self.unit_b()
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        env = cfg_lib.read_env_map(target.env_path)
        self.assertEqual(env["KEYSTONE_CONTROLLER_API_KEY"], "B-protect-api-key")
        self.assertEqual(env["KEYSTONE_VISION_API_KEY"], "B-vision-key")
        self.assertEqual(env["KEYSTONE_CONTROLLER_IP"], "192.168.10.1")
        self.assertNotIn("KEYSTONE_CONTROLLER_API_KEY", report["settings_applied"])
        self.assertIn("KEYSTONE_CONTROLLER_API_KEY", report["settings_kept_local"])

    def test_inspect_result_is_single_use_and_can_be_discarded(self) -> None:
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        before = snapshot(self.root / "unit-b")

        inspected = cfg_lib.inspect_identity_archive(target, arc)
        stage = Path(inspected["stage_dir"])
        self.assertEqual(stage.parent, target.keystone_dir)
        self.assertEqual(stat.S_IMODE(stage.stat().st_mode), 0o700)
        cfg_lib.discard_inspected_identity(target, inspected)
        self.assert_tree_unchanged(self.root / "unit-b", before, "saying no leaves the unit exactly as it was")
        with self.assertRaises(ValueError):
            cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual(target.runner.calls, [])

        # The archive can vanish after the inspection (the stick is pulled): the checked copy is what is applied.
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        arc.unlink()
        cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual((target.state_dir / "device.crt").read_text(encoding="utf-8"), "A:state/device.crt\n")
        with self.assertRaises(ValueError):
            cfg_lib.apply_identity_restore(target, inspected)

        # A stage that is not ours is never removed or used.
        foreign = self.root / "elsewhere"
        foreign.mkdir()
        cfg_lib.discard_inspected_identity(target, {"stage_dir": str(foreign)})
        self.assertTrue(foreign.is_dir())

    def test_relative_keystone_dir(self) -> None:
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        here = os.getcwd()
        os.chdir(target.keystone_dir.parent)
        try:
            target.keystone_dir = Path("keystone")
            self.assertIn("state/device.crt", cfg_lib.restore_identity_archive(target, arc))
            self.assertEqual(Path("keystone/state/device.crt").read_text(encoding="utf-8"), "A:state/device.crt\n")
            self.assertEqual(cfg_lib.read_env_map(target.env_path)["KEYSTONE_CONTROLLER_IP"], "192.168.10.1")
        finally:
            os.chdir(here)

    def test_a_copy_altered_after_inspection_is_not_applied(self) -> None:
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        (Path(inspected["stage_dir"]) / "files/state/device.key").write_text("SWAPPED", encoding="utf-8")
        with self.assertRaises(ValueError):
            cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual((target.state_dir / "device.key").read_text(encoding="utf-8"), "B:state/device.key\n")
        self.assertEqual(target.runner.calls, [], "Keystone is not stopped for a restore that is refused")

    def test_rollback_copies_are_pruned_to_the_newest_five(self) -> None:
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        last = ""
        for _ in range(7):
            last = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))["rollback_path"]
        kept = sorted((target.appliance_state_path.parent / "identity-rollback").glob("pre-restore-*.tar.zst"))
        self.assertEqual(len(kept), 5)
        self.assertIn(Path(last), kept)

    def _fresh_unit(self) -> cfg_lib.AppliancePaths:
        """A replacement unit as installed: its own identity, and of the six settings only the console address."""
        target = make_unit(self.root, "unit-fresh")
        write_identity(target, "F")
        cfg_lib.update_env_file(target.env_path, {"KEYSTONE_CONTROLLER_IP": "192.168.99.1"})
        target.runner = FakeRunner()
        return target

    def test_restoring_the_rollback_copy_undoes_every_portable_setting(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self._fresh_unit()

        def six() -> dict[str, str]:
            env = cfg_lib.read_env_map(target.env_path)
            return {key: env.get(key, "") for key in cfg_lib.PORTABLE_ENV_KEYS}

        before = six()
        self.assertEqual(before["KEYSTONE_CONTROLLER_API_KEY"], "", "fixture: the fresh unit has no API key of its own")
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        self.assertEqual(six(), A_PORTABLE)

        rollback = Path(report["rollback_path"])
        out = self.root / "unpacked-rollback"
        out.mkdir()
        subprocess.run(["tar", "-I", "zstd", "-xf", str(rollback), "-C", str(out)], check=True)
        self.assertIs(json.loads((out / "manifest.json").read_text(encoding="utf-8")).get("exact_settings"), True)
        recorded = [line.partition("=")[0] for line in (out / "identity.env").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(recorded, list(cfg_lib.PORTABLE_ENV_KEYS), "a rollback copy records every setting, empty ones too")

        undo = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, rollback))
        self.assertEqual(six(), before, "the undo must not leave the other unit's keys, fingerprint or trusted peers behind")
        for rel in STATE_FILES:
            self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"F:{rel}\n")
        for key in ("KEYSTONE_CONTROLLER_API_KEY", "KEYSTONE_CONTROLLER_API_FINGERPRINT", "KEYSTONE_VISION_API_KEY"):
            self.assertIn(key, undo["settings_applied"], "a setting the undo emptied is not reported as kept")
            self.assertNotIn(key, undo["settings_kept_local"])
        text = target.env_path.read_text(encoding="utf-8")
        for secret in ("A-protect-api-key_123", "sk-A-vision.key+/=", "sha256:AA:BB:CC"):
            self.assertNotIn(secret, text)

    def test_only_a_rollback_copy_can_empty_a_setting_and_never_the_console_address(self) -> None:
        base = {key: value for key, value in good_entries().items() if key != "identity.env"}
        emptied = b"KEYSTONE_CONTROLLER_IP=\nKEYSTONE_CONTROLLER_API_KEY=\nKEYSTONE_VISION_API_KEY=\n"
        for idx, (label, in_own_folder, override, api_key_after) in enumerate((
            ("ordinary archive", True, {}, "B-protect-api-key"),
            ("marker that is not true", True, {"exact_settings": "yes"}, "B-protect-api-key"),
            ("marker that is 1", True, {"exact_settings": 1}, "B-protect-api-key"),
            ("rollback marker", True, {"exact_settings": True}, ""),
            # The same archive anywhere else (a stick, a copy in another directory) is an ordinary backup.
            ("rollback marker outside the unit's own folder", False, {"exact_settings": True}, "B-protect-api-key"),
        )):
            with self.subTest(case=label):
                target = make_unit(self.root, f"unit-{idx}")
                cfg_lib.update_env_file(target.env_path, dict(B_PORTABLE))
                target.runner = FakeRunner()
                folder = cfg_lib._identity_rollback_dir(target) if in_own_folder else self.root / f"stick-{idx}"
                arc = craft_archive(
                    folder / "pre-restore-20261224-010203.tar.zst", with_manifest({**base, "identity.env": emptied}, **override)
                )
                inspected = cfg_lib.inspect_identity_archive(target, arc)
                self.assertIs(inspected["exact_settings"], api_key_after == "")
                self.assertEqual(
                    [text for text in inspected["warnings"] if "identity-rollback folder" in text],
                    [] if in_own_folder else [cfg_lib._ROLLBACK_ELSEWHERE_WARNING],
                )
                cfg_lib.apply_identity_restore(target, inspected)
                env = cfg_lib.read_env_map(target.env_path)
                self.assertEqual(env["KEYSTONE_CONTROLLER_API_KEY"], api_key_after)
                self.assertEqual(env["KEYSTONE_CONTROLLER_IP"], "192.168.99.1", "Compose refuses to start without it")
                self.assertEqual(env["KEYSTONE_DEVICE_ENABLED"], "true", "a setting the archive does not name is kept")

    def _sparse_unit(self) -> cfg_lib.AppliancePaths:
        """A unit with its own device certificate and key that was never adopted: it has no other state file."""
        target = make_unit(self.root, "unit-sparse")
        for rel in SPARSE_OWN:
            (target.keystone_dir / rel).write_text(f"S:{rel}\n", encoding="utf-8")
        cfg_lib.update_env_file(target.env_path, {"KEYSTONE_CONTROLLER_IP": "192.168.99.1"})
        target.runner = FakeRunner()
        return target

    @staticmethod
    def _files(target: cfg_lib.AppliancePaths) -> dict[str, object]:
        return {rel: entry for rel, entry in contents(target.keystone_dir).items() if rel != ".env"}

    @staticmethod
    def _six(target: cfg_lib.AppliancePaths) -> dict[str, str]:
        env = cfg_lib.read_env_map(target.env_path)
        return {key: env.get(key, "") for key in cfg_lib.PORTABLE_ENV_KEYS}

    def test_restoring_a_rollback_copy_removes_exactly_the_files_the_restore_added(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self._sparse_unit()
        files_before, six_before = self._files(target), self._six(target)

        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        self.assertEqual(report["files_restored"], ["config.yaml", *STATE_FILES])
        self.assertEqual(report["files_removed"], [], "an ordinary backup never removes a file")
        self.assertFalse(any(line.startswith("Removed files") for line in cfg_lib.format_identity_restore_report(report)))
        for rel in SPARSE_ADDED:
            self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"A:{rel}\n")

        rollback = Path(report["rollback_path"])
        manifest = json.loads(read_member(rollback, "manifest.json"))
        self.assertEqual(manifest["absent_files"], SPARSE_ADDED, "the copy records which state files did not exist")
        self.assertIs(manifest["exact_settings"], True)

        inspected = cfg_lib.inspect_identity_archive(target, rollback)
        self.assertIs(inspected["exact_settings"], True)
        self.assertEqual(inspected["absent_files"], SPARSE_ADDED)
        self.assertEqual(inspected["warnings"], [])
        undo = cfg_lib.apply_identity_restore(target, inspected)

        self.assertEqual(undo["files_removed"], SPARSE_ADDED, "exactly the added files, and it says so")
        self.assertEqual(undo["files_restored"], ["config.yaml", *SPARSE_OWN])
        self.assertEqual(self._files(target), files_before, "the files are as they were: none more, none less")
        self.assertEqual(self._six(target), six_before)
        self.assertIn(
            f"Removed files (not part of the saved identity): {', '.join(SPARSE_ADDED)}",
            cfg_lib.format_identity_restore_report(undo),
        )
        # The undo took its own rollback copy first: restoring that one brings unit A's identity back, whole.
        cfg_lib.restore_identity_archive(target, Path(undo["rollback_path"]))
        for rel in STATE_FILES:
            self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"A:{rel}\n")
        self.assertEqual(self._six(target), A_PORTABLE)

    def test_an_undo_that_fails_puts_the_removed_files_back(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self._sparse_unit()
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        before_undo = contents(target.keystone_dir)
        env_before_undo = snapshot(target.keystone_dir)[".env"]
        real_update = cfg_lib.update_env_file

        for label, error in (("a failed write", OSError(30, "Read-only file system")), ("Ctrl-C", KeyboardInterrupt())):
            for when in ("before .env is replaced", "after .env is replaced"):
                with self.subTest(error=label, when=when):
                    gone_at_failure: list[bool] = []

                    def failing_update(env_path: Path, updates: dict[str, str]) -> None:
                        gone_at_failure.extend(not (target.keystone_dir / rel).exists() for rel in SPARSE_ADDED)
                        if when.startswith("after"):
                            real_update(env_path, updates)
                        raise error

                    target.runner = FakeRunner()
                    inspected = cfg_lib.inspect_identity_archive(target, Path(report["rollback_path"]))
                    with mock.patch.object(cfg_lib, "update_env_file", failing_update):
                        with self.assertRaises(RuntimeError if isinstance(error, Exception) else KeyboardInterrupt) as caught:
                            cfg_lib.apply_identity_restore(target, inspected)
                    if isinstance(error, Exception):
                        self.assertIn("previous identity put back", str(caught.exception))
                    self.assertEqual(gone_at_failure, [True] * len(SPARSE_ADDED), "fixture: the files were removed by then")
                    self.assertEqual(contents(target.keystone_dir), before_undo, "every removed file is back, with unit A's bytes")
                    self.assertEqual(snapshot(target.keystone_dir)[".env"], env_before_undo)
                    for rel in SPARSE_ADDED:
                        self.assertEqual(stat.S_IMODE((target.keystone_dir / rel).stat().st_mode), 0o600)
                    self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"])

    def test_interrupt_right_after_a_file_was_removed_puts_that_file_back_too(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self._sparse_unit()
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        before_undo = contents(target.keystone_dir)
        env_before_undo = snapshot(target.keystone_dir)[".env"]
        real_unlink = Path.unlink

        for rel in (SPARSE_ADDED[0], SPARSE_ADDED[-1]):
            with self.subTest(interrupted_after_removing=rel):
                hit: list[str] = []

                def unlink(path: Path, missing_ok: bool = False) -> None:
                    real_unlink(path, missing_ok=missing_ok)
                    if path == target.keystone_dir / rel and not hit:
                        hit.append(rel)
                        raise KeyboardInterrupt  # the file is gone and nothing after the unlink has run yet

                target.runner = FakeRunner()
                inspected = cfg_lib.inspect_identity_archive(target, Path(report["rollback_path"]))
                with mock.patch.object(cfg_lib.Path, "unlink", unlink):
                    with self.assertRaises(KeyboardInterrupt):
                        cfg_lib.apply_identity_restore(target, inspected)
                self.assertEqual(hit, [rel], "fixture: the interrupt came right after this file was removed")
                self.assertEqual(contents(target.keystone_dir), before_undo, "every file is back, the one just removed too")
                self.assertEqual(snapshot(target.keystone_dir)[".env"], env_before_undo)
                self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"])

    def test_removed_entry_without_a_copy_is_reported_when_the_undo_fails(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self._sparse_unit()
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        # One of the added files has since become a link (state/ is writable by the container user). A backup never
        # follows a link, so the undo's own rollback copy cannot hold it.
        secret = self.root / "outside-secret"
        secret.write_text("NOT-PART-OF-THE-IDENTITY", encoding="utf-8")
        planted = target.state_dir / "controller-search.pem"
        planted.unlink()
        planted.symlink_to(secret)

        target.runner = FakeRunner()
        inspected = cfg_lib.inspect_identity_archive(target, Path(report["rollback_path"]))
        with mock.patch.object(cfg_lib, "update_env_file", mock.Mock(side_effect=OSError(30, "Read-only file system"))):
            with self.assertRaises(RuntimeError) as caught:
                cfg_lib.apply_identity_restore(target, inspected)
        message = str(caught.exception)
        self.assertIn("could not be put back", message)
        self.assertIn("no rollback copy of state/controller-search.pem", message)
        self.assertFalse(os.path.lexists(planted), "the link itself was removed, as the undo asked")
        self.assertEqual(secret.read_text(encoding="utf-8"), "NOT-PART-OF-THE-IDENTITY", "what it pointed at is untouched")
        for rel in SPARSE_ADDED:
            if rel != "state/controller-search.pem":
                self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"A:{rel}\n", "the others are back")
        self.assertEqual(target.runner.verbs(), ["docker stop"], "Keystone is not started on an identity that is not whole")

    def test_rollback_copy_outside_the_units_own_folder_is_an_ordinary_backup(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self._sparse_unit()
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        rollback = Path(report["rollback_path"])
        manifest = json.loads(read_member(rollback, "manifest.json"))
        self.assertTrue(manifest["exact_settings"] is True and manifest["absent_files"], "fixture: the copy carries both keys")

        # The same bytes on a stick and in another directory of the unit: both keys are ignored, and it says so.
        for place in (self.root / "stick", target.appliance_state_path.parent / "copies", target.keystone_dir):
            with self.subTest(place=place.name):
                place.mkdir(exist_ok=True)
                copy = Path(shutil.copy2(rollback, place / "keystone-identity-copy.tar.zst"))
                inspected = cfg_lib.inspect_identity_archive(target, copy)
                self.assertIs(inspected["exact_settings"], False)
                self.assertEqual(inspected["absent_files"], [])
                self.assertEqual(inspected["warnings"], [cfg_lib._ROLLBACK_ELSEWHERE_WARNING])
                cfg_lib.discard_inspected_identity(target, inspected)
                copy.unlink()

        stick = self.root / "stick"
        usb = {"path": "/dev/null", "mountpoint": str(stick)}
        shutil.copy2(rollback, stick / "keystone-identity-from-another-unit.tar.zst")
        inspected = cfg_lib.inspect_latest_identity_on_usb(target, usb)
        self.assertEqual(inspected["warnings"], [cfg_lib._ROLLBACK_ELSEWHERE_WARNING])
        result = cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual(result["files_removed"], [], "no file is removed")
        for rel in SPARSE_ADDED:
            self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"A:{rel}\n")
        for rel in SPARSE_OWN:
            self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"S:{rel}\n", "what the copy holds is restored")
        # The copy holds two settings with a value (the sparse unit's own) and four that were empty.
        held = {"KEYSTONE_CONTROLLER_IP": "192.168.99.1", "KEYSTONE_DEVICE_ENABLED": "true"}
        six = self._six(target)
        for key in cfg_lib.PORTABLE_ENV_KEYS:
            if key in held:
                self.assertEqual(six[key], held[key])
            else:
                self.assertEqual(six[key], A_PORTABLE[key], f"{key} was empty in the copy and is not emptied here")
        self.assertEqual(result["settings_applied"], list(held))
        lines = cfg_lib.format_identity_restore_report(result)
        self.assertIn(f"Warning: {cfg_lib._ROLLBACK_ELSEWHERE_WARNING}", lines, "the printed report says so too")
        self.assertIn("restored like an ordinary backup", cfg_lib._ROLLBACK_ELSEWHERE_WARNING)

        # The folder is recognised by its real path: a second name for it is still this unit's own folder.
        alias = self.root / "alias-of-the-rollback-folder"
        alias.symlink_to(rollback.parent)
        inspected = cfg_lib.inspect_identity_archive(target, alias / rollback.name)
        self.assertIs(inspected["exact_settings"], True)
        self.assertEqual(inspected["warnings"], [])
        cfg_lib.discard_inspected_identity(target, inspected)

    def test_inspecting_never_creates_the_rollback_folder(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        marked = craft_archive(self.root / "stick/marked.tar.zst", with_manifest(good_entries(), exact_settings=True, absent_files=[]))
        target = self.unit_b()
        state_dir = target.appliance_state_path.parent
        self.assertFalse(state_dir.exists(), "fixture: nothing has created /etc/keystone-appliance on this unit yet")
        for archive in (arc, marked):
            inspected = cfg_lib.inspect_identity_archive(target, archive)
            self.assertIs(inspected["exact_settings"], False)
            cfg_lib.discard_inspected_identity(target, inspected)
        self.assertFalse(state_dir.exists(), "an inspection looks for the folder and does not make it")

    def test_config_yaml_is_never_removed(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self._sparse_unit()
        target.config_path.unlink()  # a unit without one: the restore adds unit A's
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        rollback = Path(report["rollback_path"])
        manifest = json.loads(read_member(rollback, "manifest.json"))
        self.assertNotIn("config.yaml", manifest["files"])
        self.assertEqual(manifest["absent_files"], SPARSE_ADDED, "only state files are ever listed as absent")
        (target.state_dir / "aiport/device-state.json").unlink()  # one of the added files is gone again by now
        undo = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, rollback))
        self.assertEqual(
            undo["files_removed"], [rel for rel in SPARSE_ADDED if rel != "state/aiport/device-state.json"],
            "only a file that was there is reported as removed",
        )
        self.assertIn("# config of unit A", target.config_path.read_text(encoding="utf-8"), "Compose bind-mounts it as a file")

        # A manifest in the unit's own folder that asks for more: only state files of the identity can go.
        victim = self.unit_b()
        outside = victim.keystone_dir.parent / "outside-file"
        outside.write_text("KEEP", encoding="utf-8")
        entries = {"state/device.crt": b"CERT-IN-THE-COPY\n", "identity.env": b"KEYSTONE_CONTROLLER_IP=192.168.99.1\n"}
        asked = ["config.yaml", ".env", "../outside-file", "docker-compose.yml", "state/device.crt", "state/device.key", "state", 7, None]
        forged = craft_archive(
            cfg_lib._identity_rollback_dir(victim) / "pre-restore-forged.tar.zst",
            with_manifest(entries, exact_settings=True, absent_files=asked),
        )
        inspected = cfg_lib.inspect_identity_archive(victim, forged)
        self.assertEqual(inspected["absent_files"], ["state/device.key"], "a file the copy holds is restored, not removed")
        # The writing half does not rely on the inspection for this: handed the whole list, it removes the same one file.
        result = cfg_lib.apply_identity_restore(victim, {**inspected, "absent_files": asked})
        self.assertEqual(result["files_removed"], ["state/device.key"])
        self.assertFalse((victim.state_dir / "device.key").exists())
        self.assertEqual((victim.state_dir / "device.crt").read_bytes(), b"CERT-IN-THE-COPY\n")
        self.assertIn("# config of unit B", victim.config_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg_lib.read_env_map(victim.env_path)[PG_KEY], host_values("B")[PG_KEY])
        self.assertEqual(outside.read_text(encoding="utf-8"), "KEEP")
        self.assertTrue(victim.state_dir.is_dir())

        # A list of files is a list: a text or a mapping that merely contains the names removes nothing.
        other = make_unit(self.root, "unit-other")
        write_identity(other, "O")
        for number, not_a_list in enumerate(("state/device.key state/device-state.json", {"state/device.key": True}, 7, True, None)):
            with self.subTest(absent_files=not_a_list):
                other.runner = FakeRunner()
                forged = craft_archive(
                    cfg_lib._identity_rollback_dir(other) / f"pre-restore-forged-{number}.tar.zst",
                    with_manifest(entries, exact_settings=True, absent_files=not_a_list),
                )
                inspected = cfg_lib.inspect_identity_archive(other, forged)
                self.assertIs(inspected["exact_settings"], True)
                self.assertEqual(inspected["absent_files"], [])
                self.assertEqual(cfg_lib.apply_identity_restore(other, inspected)["files_removed"], [])
                self.assertEqual((other.state_dir / "device.key").read_text(encoding="utf-8"), "O:state/device.key\n")

    def test_forged_inspect_result_counts_as_a_rollback_copy_only_with_true(self) -> None:
        source = self.unit_a()
        cfg_lib.update_env_file(source.env_path, {"KEYSTONE_CONTROLLER_API_KEY": "", "KEYSTONE_VISION_API_KEY": ""})
        (source.state_dir / "aiport/device.key").unlink()
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(source, arc)
        for idx, (marker, counts) in enumerate(((1, False), ("yes", False), ([True], False), (True, True))):
            with self.subTest(marker=marker):
                target = make_unit(self.root, f"unit-{idx}")
                write_identity(target, "B")
                cfg_lib.update_env_file(target.env_path, dict(B_PORTABLE))
                target.runner = FakeRunner()
                inspected = cfg_lib.inspect_identity_archive(target, arc)
                self.assertIs(inspected["exact_settings"], False)
                forged = {**inspected, "exact_settings": marker, "absent_files": ["state/aiport/device.key"]}
                report = cfg_lib.apply_identity_restore(target, forged)
                env = cfg_lib.read_env_map(target.env_path)
                self.assertEqual(env["KEYSTONE_CONTROLLER_API_KEY"], "" if counts else "B-protect-api-key")
                self.assertEqual(report["files_removed"], ["state/aiport/device.key"] if counts else [])
                self.assertEqual((target.state_dir / "aiport/device.key").exists(), not counts)
        # A list of files that is not a list is no list.
        target = self.unit_b()
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        report = cfg_lib.apply_identity_restore(target, {**inspected, "exact_settings": True, "absent_files": "state/aiport/device.key"})
        self.assertEqual(report["files_removed"], [])
        self.assertTrue((target.state_dir / "aiport/device.key").exists())

    def test_the_rollback_copy_just_written_is_never_pruned(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        folder = cfg_lib._identity_rollback_dir(target)
        tomorrow = time.time() + 86400  # the unit's clock is behind: five older copies are dated after "now"
        for idx in range(5):
            older = folder / f"pre-restore-20991231-00000{idx}.tar.zst"
            older.write_bytes(b"an older copy")
            os.utime(older, (tomorrow, tomorrow))
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        newest = Path(report["rollback_path"])
        self.assertTrue(newest.is_file(), "the copy that undoes this restore is kept, whatever the dates say")
        self.assertEqual(len(list(folder.glob("pre-restore-*.tar.zst"))), 6)
        cfg_lib.restore_identity_archive(target, newest)
        for rel in STATE_FILES:
            self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"B:{rel}\n")

    def test_local_value_the_rollback_copy_cannot_hold_is_named_before_it_is_replaced(self) -> None:
        source = self.unit_a()
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(source, arc)
        odd = "sk-live!key#1"  # characters an archive cannot hold, so the rollback copy leaves the value out

        target = self.unit_b()
        cfg_lib.update_env_file(target.env_path, {"KEYSTONE_VISION_API_KEY": odd})
        self.assertEqual(cfg_lib.read_env_map(target.env_path)["KEYSTONE_VISION_API_KEY"], odd)
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        want = (
            "This unit's KEYSTONE_VISION_API_KEY cannot be kept in the rollback copy. "
            "Restoring replaces it for good: note it down first."
        )
        self.assertEqual(inspected["warnings"], [want], "the confirmation data says so before anything is replaced")
        self.assertEqual(inspected["unkept_settings"], ["KEYSTONE_VISION_API_KEY"], "and names the setting for the command line")
        report = cfg_lib.apply_identity_restore(target, inspected)
        lines = cfg_lib.format_identity_restore_report(report)
        self.assertIn(f"Warning: {want}", lines, "and so does the printed report")
        self.assertNotIn(odd, "\n".join(lines) + "".join(inspected["warnings"]))
        self.assertNotIn(odd.encode(), unzstd(Path(report["rollback_path"])), "fixture: the rollback copy does not hold it")
        manifest = json.loads(read_member(Path(report["rollback_path"]), "manifest.json"))
        self.assertIn("KEYSTONE_VISION_API_KEY", manifest["omitted_settings"])

        # No warning when the value stays: the backup has nothing for that setting, or an empty value.
        cfg_lib.update_env_file(source.env_path, {"KEYSTONE_VISION_API_KEY": ""})
        without = self.root / "usb/a-without-a-vision-key.tar.zst"
        cfg_lib.create_identity_archive(source, without)
        kept = make_unit(self.root, "unit-kept")
        cfg_lib.update_env_file(kept.env_path, {**B_PORTABLE, "KEYSTONE_VISION_API_KEY": odd})
        kept.runner = FakeRunner()
        inspected = cfg_lib.inspect_identity_archive(kept, without)
        self.assertEqual((inspected["warnings"], inspected["unkept_settings"]), ([], []))
        cfg_lib.apply_identity_restore(kept, inspected)
        self.assertEqual(cfg_lib.read_env_map(kept.env_path)["KEYSTONE_VISION_API_KEY"], odd)

        # A rollback copy empties what was empty: a value set by hand since then, which no copy can hold, is named too.
        fresh = self._fresh_unit()
        undo_path = Path(cfg_lib.apply_identity_restore(fresh, cfg_lib.inspect_identity_archive(fresh, arc))["rollback_path"])
        cfg_lib.update_env_file(fresh.env_path, {"KEYSTONE_VISION_API_KEY": odd, "KEYSTONE_CONTROLLER_IP": "protect.example"})
        inspected = cfg_lib.inspect_identity_archive(fresh, undo_path)
        self.assertEqual(
            sorted(text.split()[2] for text in inspected["warnings"]), ["KEYSTONE_CONTROLLER_IP", "KEYSTONE_VISION_API_KEY"]
        )
        self.assertEqual(sorted(inspected["unkept_settings"]), ["KEYSTONE_CONTROLLER_IP", "KEYSTONE_VISION_API_KEY"])
        cfg_lib.discard_inspected_identity(fresh, inspected)

    def test_the_loss_nothing_undoes_is_the_first_warning(self) -> None:
        # A short screen shows the first warnings and counts the rest, so this one must not come after the others.
        arc = old_style_archive(self.unit_a(), self.root / "usb/old.tar.zst")
        target = self.unit_b()
        cfg_lib.update_env_file(target.env_path, {"KEYSTONE_VISION_API_KEY": "sk-live!key#1"})
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        self.assertEqual(len(inspected["warnings"]), 2)
        self.assertTrue(inspected["warnings"][0].startswith("This unit's KEYSTONE_VISION_API_KEY cannot be kept"))
        self.assertEqual(inspected["warnings"][1], cfg_lib._OLD_BACKUP_WARNING)
        cfg_lib.discard_inspected_identity(target, inspected)

    def test_missing_state_folder_is_created_for_root_only(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        old_umask = os.umask(0o022)
        try:
            target = self.unit_b()
            state_dir = target.appliance_state_path.parent
            self.assertFalse(state_dir.exists(), "fixture: /etc/keystone-appliance is not there yet")
            cfg_lib.restore_identity_archive(target, arc)
            self.assertEqual(stat.S_IMODE(state_dir.stat().st_mode), 0o700, "as the installer makes it: install -d -m 0700")
            self.assertEqual(stat.S_IMODE((state_dir / "identity-rollback").stat().st_mode), 0o700)

            # A folder that is already there keeps the mode it has.
            other = make_unit(self.root, "unit-other")
            other.appliance_state_path.parent.mkdir(parents=True)
            other.appliance_state_path.parent.chmod(0o750)
            folder = cfg_lib._identity_rollback_dir(other)
            self.assertEqual(stat.S_IMODE(other.appliance_state_path.parent.stat().st_mode), 0o750)
            self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
            self.assertEqual(cfg_lib._identity_rollback_dir(other), folder, "asking again changes nothing")
        finally:
            os.umask(old_umask)

    def test_nothing_is_written_and_no_rollback_is_taken_before_keystone_is_stopped(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        stage_name = Path(inspected["stage_dir"]).name
        rollback_dir = target.appliance_state_path.parent / "identity-rollback"

        def tree() -> dict[str, object]:
            return {rel: entry for rel, entry in contents(target.keystone_dir).items() if not rel.startswith(stage_name)}

        before = tree()
        at_stop: list[tuple[bool, list[str]]] = []

        def watch(argv: list[str], timeout: float, stdin_text: str | None) -> None:
            if argv[:2] == ["docker", "stop"]:
                at_stop.append((tree() == before, sorted(p.name for p in rollback_dir.glob("*"))))

        target.runner = FakeRunner(hook=watch)
        cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual(at_stop, [(True, [])], "untouched until Keystone is stopped; the rollback copy is taken after it")
        self.assertEqual(len(list(rollback_dir.glob("pre-restore-*.tar.zst"))), 1)

    def test_linked_aiport_directory_is_refused_before_anything_happens(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        aiport = target.state_dir / "aiport"
        shutil.rmtree(aiport)
        aiport.symlink_to(elsewhere)
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        with self.assertRaises(ValueError):
            cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual(list(elsewhere.iterdir()), [], "nothing may be written through the link")
        self.assertEqual(target.runner.calls, [], "Keystone is not stopped for a restore that is refused")
        self.assertEqual((target.state_dir / "device.key").read_text(encoding="utf-8"), "B:state/device.key\n")

    def test_forged_or_stale_inspect_results_are_refused_or_cut_down(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        before = snapshot(self.root / "unit-b")
        real = cfg_lib.inspect_identity_archive(target, arc)
        stage = Path(real["stage_dir"])

        # A copy of the checked files in places an inspection never uses.
        outside = self.root / "outside" / stage.name
        shutil.copytree(stage, outside)
        wrong_name = target.keystone_dir / "not-an-inspection"
        shutil.copytree(stage, wrong_name)
        linked = target.keystone_dir / (stage.name + "-link")
        linked.symlink_to(outside)
        for label, forged_dir in (("outside the install directory", outside), ("wrong name", wrong_name), ("a link", linked)):
            with self.subTest(stage=label):
                with self.assertRaises(ValueError):
                    cfg_lib.apply_identity_restore(target, {**real, "stage_dir": str(forged_dir)})
                self.assertTrue(outside.is_dir() and wrong_name.is_dir(), "a directory that is not ours is never removed")
        shutil.rmtree(wrong_name)
        linked.unlink()
        self.assertEqual(target.runner.calls, [])

        # A value that would not pass the inspection is refused again when it is applied.
        with self.assertRaises(ValueError):
            cfg_lib.apply_identity_restore(target, {**real, "settings": {**real["settings"], "KEYSTONE_VISION_API_KEY": "${" + PG_KEY + "}"}})
        self.assertEqual(target.runner.calls, [], "refused before Keystone is stopped")
        self.assert_tree_unchanged(self.root / "unit-b", before, "a refused inspect result changes nothing")

        # Host-bound keys and file names outside the identity are dropped, whatever the dict says.
        fresh = cfg_lib.inspect_identity_archive(target, arc)
        forged = {
            **fresh,
            "settings": {**fresh["settings"], PG_KEY: "stolen-key", "COMPOSE_FILE": "/tmp/evil.yml", "SOMETHING_NEW": "x"},
            "files": [*fresh["files"], ".env", "docker-compose.yml", "../outside-file"],
        }
        report = cfg_lib.apply_identity_restore(target, forged)
        env = cfg_lib.read_env_map(target.env_path)
        self.assertEqual(env[PG_KEY], host_values("B")[PG_KEY])
        self.assertEqual(env["COMPOSE_FILE"], host_values("B")["COMPOSE_FILE"])
        self.assertNotIn("SOMETHING_NEW", env)
        self.assertEqual(report["files_restored"], ["config.yaml", *STATE_FILES])
        self.assertEqual(report["settings_applied"], list(cfg_lib.PORTABLE_ENV_KEYS))
        self.assertFalse((target.keystone_dir / "docker-compose.yml").exists())
        self.assertFalse((target.keystone_dir.parent / "outside-file").exists())

    def test_two_restores_at_the_same_time_are_kept_apart(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        rollback_dir = target.appliance_state_path.parent / "identity-rollback"
        second: list[BaseException | None] = []

        def restore_again_while_stopping(argv: list[str], timeout: float, stdin_text: str | None) -> None:
            if argv[:2] == ["docker", "stop"] and not second:
                second.append(None)
                other = cfg_lib.AppliancePaths(
                    keystone_dir=target.keystone_dir,
                    appliance_state_path=target.appliance_state_path,
                    root_prefix=target.root_prefix,
                    runner=FakeRunner(),
                )
                inspected = cfg_lib.inspect_identity_archive(other, arc)
                try:
                    cfg_lib.apply_identity_restore(other, inspected)
                except ValueError as exc:
                    second[0] = exc
                self.assertEqual(other.runner.calls, [], "the second restore does not stop Keystone or write")

        target.runner = FakeRunner(hook=restore_again_while_stopping)
        report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        self.assertIsInstance(second[0], ValueError, "a restore that starts while another one runs is refused")
        self.assertIn("Another restore is running", str(second[0]))
        self.assertEqual(report["files_restored"], ["config.yaml", *STATE_FILES])
        self.assertEqual(len(list(rollback_dir.glob("pre-restore-*.tar.zst"))), 1, "only the first restore took a rollback copy")
        self.assertFalse(list(target.keystone_dir.glob(".identity-*")), "the refused restore leaves no private copy")
        # The lock goes with the restore: the next one runs.
        cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))

    def test_private_copies_older_than_an_hour_are_removed(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        old = target.keystone_dir / ".identity-inspect-abandoned"
        recent = target.keystone_dir / ".identity-inspect-in-use"
        elsewhere = self.root / "elsewhere"
        for made in (old, recent, elsewhere):
            (made / "files").mkdir(parents=True)
            (made / "files/config.yaml").write_text("x", encoding="utf-8")
        link = target.keystone_dir / ".identity-inspect-link"
        link.symlink_to(elsewhere)
        two_hours_ago, half_an_hour_ago = time.time() - 7200, time.time() - 1800
        os.utime(old, (two_hours_ago, two_hours_ago))
        os.utime(elsewhere, (two_hours_ago, two_hours_ago))
        os.utime(recent, (half_an_hour_ago, half_an_hour_ago))

        inspected = cfg_lib.inspect_identity_archive(target, arc)
        self.assertFalse(old.exists(), "a copy left by an interrupted restore is cleared away")
        self.assertTrue(recent.is_dir(), "a copy that may be on a confirmation screen is kept")
        self.assertTrue(link.is_symlink() and (elsewhere / "files/config.yaml").is_file(), "a link is never followed")
        self.assertTrue(Path(inspected["stage_dir"]).is_dir())

    def test_the_archive_is_read_from_the_stick_exactly_once(self) -> None:
        arc = self.root / "stick/keystone-identity-a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        reads: list[Path] = []
        commands: list[list[str]] = []
        real_read, real_run, real_popen = cfg_lib._read_archive_bytes, subprocess.run, subprocess.Popen

        def counting_read(path: Path) -> bytes:
            reads.append(Path(path))
            return real_read(path)

        def noting_run(argv: list[str], *args: object, **kwargs: object) -> object:
            commands.append([str(part) for part in argv])
            return real_run(argv, *args, **kwargs)  # type: ignore[call-overload]

        class NotingPopen(real_popen):  # type: ignore[type-arg,misc]
            def __init__(self, argv: list[str], *args: object, **kwargs: object) -> None:
                commands.append([str(part) for part in argv])
                super().__init__(argv, *args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(cfg_lib, "_read_archive_bytes", counting_read), \
                mock.patch.object(cfg_lib.subprocess, "run", noting_run), \
                mock.patch.object(cfg_lib.subprocess, "Popen", NotingPopen):
            inspected = cfg_lib.inspect_identity_archive(target, arc)
            arc.unlink()  # the stick is pulled
            cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual(reads, [arc], "the archive is read once; after that only the private copy is used")
        self.assertTrue(any(argv[0] == "zstd" for argv in commands) and any(argv[0] == "tar" for argv in commands))
        for argv in commands:
            self.assertNotIn(str(arc), argv, "no tool is pointed at the stick: it could change between two reads")
            self.assertFalse(any(str(arc.parent) in part for part in argv))


class HostileArchiveTests(SandboxCase):
    INSPECT_LIMIT = 20.0  # seconds for one inspect; a healthy one takes well under a second

    def _cases(self) -> list[tuple[str, dict[str, bytes | tarfile.TarInfo] | bytes, str]]:
        good = good_entries()
        cases: list[tuple[str, dict[str, bytes | tarfile.TarInfo] | bytes, str]] = []

        cases.append(("unknown member", with_manifest({**good, "state/evil.sh": b"#!/bin/sh\n"}), "unexpected path"))
        cases.append(("member outside the tree", with_manifest({**good, "../../etc/cron.d/evil": b"x"}), "unexpected path"))
        cases.append(("absolute member", with_manifest({**good, "/etc/passwd": b"x"}), "unexpected path"))
        cases.append(("docker-compose override", with_manifest({**good, "docker-compose.override.yml": b"x"}), "unexpected path"))

        tampered = with_manifest(good)
        tampered["state/device.crt"] = b"CERT-SWAPPED-AFTER-SIGNING\n"
        cases.append(("hash mismatch", tampered, "does not match its manifest"))

        cases.append((".env beside a manifest", with_manifest({**good, ".env": b"KEYSTONE_PG_ADMIN_PASSWORD=stolen\n"}), ".env beside a manifest"))

        unlisted = with_manifest(good)
        unlisted["state/aiport/device.key"] = b"NOT-IN-THE-MANIFEST\n"
        cases.append(("member the manifest does not list", unlisted, "do not match its manifest"))
        missing = with_manifest({**good, "state/controller-control.pem": b"PEM"})
        del missing["state/controller-control.pem"]
        cases.append(("manifest lists a member that is absent", missing, "do not match its manifest"))

        def env_case(label: str, env: bytes, fragment: str) -> None:
            cases.append((label, with_manifest({**good, "identity.env": env}), fragment))

        env_case("${...} in a value", b"KEYSTONE_VISION_API_KEY=${KEYSTONE_PG_ADMIN_PASSWORD}\n", "KEYSTONE_VISION_API_KEY")
        env_case("$(...) in a value", b"KEYSTONE_CONTROLLER_API_KEY=$(reboot)\n", "KEYSTONE_CONTROLLER_API_KEY")
        env_case("double quotes in a value", b'KEYSTONE_CONTROLLER_API_KEY="abc"\n', "KEYSTONE_CONTROLLER_API_KEY")
        env_case("single quotes in a value", b"KEYSTONE_VISION_API_KEY='abc'\n", "KEYSTONE_VISION_API_KEY")
        env_case("backslash in a value", b"KEYSTONE_VISION_API_KEY=abc\\ndef\n", "KEYSTONE_VISION_API_KEY")
        env_case("comment marker in a value", b"KEYSTONE_VISION_API_KEY=abc #x\n", "KEYSTONE_VISION_API_KEY")
        env_case("escape sequence in a value", b"KEYSTONE_VISION_API_KEY=\x1b[2Jabc\n", "KEYSTONE_VISION_API_KEY")
        env_case("oversize value", b"KEYSTONE_VISION_API_KEY=" + b"a" * 513 + b"\n", "KEYSTONE_VISION_API_KEY")
        env_case("bad console address", b"KEYSTONE_CONTROLLER_IP=192.168.1.999\n", "not an IPv4 address")
        env_case("console address with a command", b"KEYSTONE_CONTROLLER_IP=192.168.1.1; reboot\n", "not an IPv4 address")
        env_case("console address list", b"KEYSTONE_CONTROLLER_IP=192.168.1.1,0.0.0.0/0\n", "not an IPv4 address")
        env_case("IPv6 console address", b"KEYSTONE_CONTROLLER_IP=fe80::1\n", "not an IPv4 address")
        env_case("wildcard trusted peer", b"KEYSTONE_CONTROLLER_TRUSTED_PEERS=10.0.0.2, 0.0.0.0/0\n", "TRUSTED_PEERS")
        env_case("trusted peer that is not an address", b"KEYSTONE_CONTROLLER_TRUSTED_PEERS=10.0.0.2, evil.example\n", "TRUSTED_PEERS")
        # The database image refuses this one at every start (keystone.peer_networks), so the database would stay down.
        env_case("IPv4-mapped trusted peer wider than /96", b"KEYSTONE_CONTROLLER_TRUSTED_PEERS=10.0.0.2, ::ffff:10.0.0.1/64\n", "TRUSTED_PEERS")
        env_case("flag that is not a flag", b"KEYSTONE_DEVICE_ENABLED=maybe\n", "KEYSTONE_DEVICE_ENABLED")
        env_case("host-bound key in identity.env", b"KEYSTONE_PG_ADMIN_PASSWORD=stolen\n", "portable setting")
        env_case("unknown key in identity.env", b"COMPOSE_FILE=/tmp/evil.yml\n", "portable setting")
        env_case("a line that is not KEY=value", b"export KEYSTONE_CONTROLLER_IP=192.168.10.1\n", "portable setting")
        env_case("the same key twice", b"KEYSTONE_CONTROLLER_IP=192.168.10.1\nKEYSTONE_CONTROLLER_IP=10.0.0.1\n", "portable setting")
        env_case("identity.env that is not text", b"KEYSTONE_VISION_API_KEY=\xff\xfe\n", "not text")

        big = b"# " + b"x" * (1024 * 1024) + b"\nstate_dir: /state\n"
        cases.append(("oversize member", with_manifest({**good, "config.yaml": big}), "larger than 1 MiB"))
        heavy = {**good}
        for rel in STATE_FILES[:5]:
            heavy[rel] = b"k" * (900 * 1024)
        cases.append(("too much in all", with_manifest(heavy), "more than 4 MiB"))

        cases.append(("newer format", with_manifest(good, format=3), "newer appliance software"))
        cases.append(("format that is not a number", with_manifest(good, format="2"), "unsupported format"))
        cases.append(("format given as true", with_manifest(good, format=True), "unsupported format"))
        cases.append(("manifest of another kind", with_manifest(good, kind="something-else"), "not a Keystone identity manifest"))
        cases.append(("manifest that is not JSON", {**good, "manifest.json": b"{not json"}, "manifest cannot be read"))
        cases.append(("manifest that is a list", {**good, "manifest.json": b"[]"}, "not a Keystone identity manifest"))
        cases.append(("manifest nested without end", {**good, "manifest.json": b"[" * 200000}, "manifest cannot be read"))
        cases.append(("manifest that is not text", {**good, "manifest.json": b"\xff\xfe{}"}, "manifest cannot be read"))
        cases.append(("identity.env without a manifest", dict(good), "identity.env without a manifest"))
        if have_yaml():  # without PyYAML the library cannot parse config.yaml and only checks that it is text
            cases.append(("config.yaml that does not load", with_manifest({**good, "config.yaml": b"aiport: [unclosed\n  x: {\n"}), "config.yaml"))
            cases.append(("config.yaml that is a list", with_manifest({**good, "config.yaml": b"- a\n- b\n"}), "config.yaml"))
        cases.append(("config.yaml that is not text", with_manifest({**good, "config.yaml": b"\xff\xfe\x00\x01"}), "config.yaml"))
        cases.append(("only a manifest", with_manifest({}), "no valid Keystone files"))

        def special(name: str, kind: bytes, linkname: str = "") -> tarfile.TarInfo:
            info = tarfile.TarInfo(name)
            info.type = kind
            info.linkname = linkname
            info.mode = 0o600
            return info

        cases.append(("symlink member", with_manifest({**good, "state/device.key": special("state/device.key", tarfile.SYMTYPE, "/etc/hostname")}), ""))
        cases.append(("hard link member", with_manifest({**good, "state/device.key": special("state/device.key", tarfile.LNKTYPE, "config.yaml")}), ""))
        cases.append(("fifo member", with_manifest({**good, "state/device.key": special("state/device.key", tarfile.FIFOTYPE)}), ""))
        cases.append(("config.yaml as a link to .env", with_manifest({**good, "config.yaml": special("config.yaml", tarfile.SYMTYPE, "../../.env")}), ""))
        # A hard link whose manifest entry is right for the bytes it points at: only its link count gives it away.
        shared = with_manifest({**good, "state/device.key": good["config.yaml"]})
        shared["state/device.key"] = special("state/device.key", tarfile.LNKTYPE, "config.yaml")
        cases.append(("hard link that matches its manifest", shared, "not a regular file"))

        # Old layout (no manifest, a whole .env): the portable keys are still checked.
        old = {key: value for key, value in good.items() if key != "identity.env"}
        cases.append(("old archive, ${...} in a portable value", {**old, ".env": b"KEYSTONE_CONTROLLER_API_KEY=${HOME}\n"}, "KEYSTONE_CONTROLLER_API_KEY"))
        cases.append(("old archive, quote inside a value", {**old, ".env": b'KEYSTONE_VISION_API_KEY=ab"cd\n'}, "KEYSTONE_VISION_API_KEY"))
        cases.append(("old archive, bad console address", {**old, ".env": b"KEYSTONE_CONTROLLER_IP=$(reboot)\n"}, "not an IPv4 address"))
        cases.append(("old archive, .env that is not text", {**old, ".env": b"\xff\xfe\x00"}, "not text"))

        # Not what it claims to be.
        cases.append(("not an archive", b"this is not a zstd file", "damaged or is not an identity backup"))
        cases.append(("empty file", b"", "damaged or is not an identity backup"))
        cases.append(("zstd of something that is not tar", zstd_bytes(b"hello " * 400), "damaged or is not an identity backup"))
        plain_tar = tar_stream(with_manifest(good))
        cases.append(("gzip in place of zstd", subprocess.run(["gzip", "-c"], input=plain_tar, capture_output=True, check=True).stdout, "damaged or is not an identity backup"))
        cases.append(("tar without compression", plain_tar, "damaged or is not an identity backup"))
        cases.append(("a second compression layer", zstd_bytes(subprocess.run(["gzip", "-c"], input=tar_stream(with_manifest(good)), capture_output=True, check=True).stdout), "damaged or is not an identity backup"))
        cases.append(("unpacks to far more than it weighs", zstd_bytes(tar_stream({"config.yaml": b"\0" * (64 * 1024 * 1024)})), "more than 4 MiB"))
        cases.append(("archive file too large", os.urandom(8 * 1024 * 1024 + 1), "larger than 8 MiB"))
        return cases

    def _unit_with_everything(self) -> cfg_lib.AppliancePaths:
        target = self.unit_b()
        init_pgdata(target)
        cfg_lib.reconcile_appliance(target)  # so a status file and a lock exist and would show any change
        target.runner = FakeRunner()
        return target

    def test_the_crafted_base_archive_is_accepted(self) -> None:
        # Control for the table below: the same builder, nothing wrong, must pass.
        target = self.unit_b()
        arc = craft_archive(self.root / "stick/keystone-identity-good.tar.zst", with_manifest(good_entries()))
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        self.assertEqual(inspected["files"], ["config.yaml", "state/device.crt", "state/device.key"])
        self.assertEqual(inspected["settings"], {"KEYSTONE_CONTROLLER_IP": "192.168.10.1", "KEYSTONE_DEVICE_ENABLED": "true"})
        self.assertEqual((inspected["source_host"], inspected["created"]), ("old-unit", "2026-12-24T01:02:03+00:00"))
        cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual((target.state_dir / "device.crt").read_bytes(), b"CERT-FROM-STICK\n")

    def test_hostile_archives_change_nothing_and_run_nothing(self) -> None:
        target = self._unit_with_everything()
        unit_root = self.root / "unit-b"
        before = snapshot(unit_root)
        stick = self.root / "stick"
        stick.mkdir()
        usb = {"path": "/dev/null", "mountpoint": str(stick)}

        for label, payload, fragment in self._cases():
            with self.subTest(case=label):
                arc = stick / "keystone-identity-hostile.tar.zst"
                if isinstance(payload, bytes):
                    arc.write_bytes(payload)
                else:
                    craft_archive(arc, payload)
                for call in (
                    lambda: cfg_lib.inspect_identity_archive(target, arc),
                    lambda: cfg_lib.restore_identity_archive(target, arc),
                    lambda: cfg_lib.restore_latest_identity_from_usb(target, usb),
                    lambda: cfg_lib.inspect_latest_identity_on_usb(target, usb),
                ):
                    # A weakened plain-file check would make an inspect read a FIFO member and wait for ever:
                    # the limit makes that a failure of this case, not a suite that never ends.
                    with self.assertRaises(ValueError) as caught, time_limit(self.INSPECT_LIMIT, f"inspecting '{label}'"):
                        call()
                    self.assertIn(fragment, str(caught.exception))
                    self.assertNotIn("\x1b", str(caught.exception))
                self.assert_tree_unchanged(unit_root, before, "the unit must be byte-identical after a refusal")
                self.assertEqual(target.runner.calls, [], "a refused archive must not stop Keystone or run anything")
                arc.unlink()

    def test_archive_that_is_a_link_or_a_device_is_refused(self) -> None:
        target = self._unit_with_everything()
        before = snapshot(self.root / "unit-b")
        real = craft_archive(self.root / "real.tar.zst", with_manifest(good_entries()))
        link = self.root / "link.tar.zst"
        link.symlink_to(real)
        fifo = self.root / "fifo.tar.zst"
        os.mkfifo(fifo)
        with self.assertRaises(ValueError):
            cfg_lib.inspect_identity_archive(target, link)
        with self.assertRaises((ValueError, FileNotFoundError)):
            cfg_lib.inspect_identity_archive(target, fifo)
        with self.assertRaises(FileNotFoundError):
            cfg_lib.inspect_identity_archive(target, self.root / "no-such-file.tar.zst")
        self.assert_tree_unchanged(self.root / "unit-b", before, "a refused archive path changes nothing")
        self.assertEqual(target.runner.calls, [])

    def test_refusal_on_a_bare_directory_leaves_no_directory_behind(self) -> None:
        target = bare_unit(self.root)
        target.runner = FakeRunner()
        arc = craft_archive(self.root / "bad.tar.zst", with_manifest({**good_entries(), "state/evil": b"x"}))
        with self.assertRaises(ValueError):
            cfg_lib.restore_identity_archive(target, arc)
        self.assertFalse(target.keystone_dir.exists())
        self.assertEqual(target.runner.calls, [])

    def test_text_from_the_stick_cannot_draw_on_the_terminal(self) -> None:
        target = self.unit_b()
        entries = with_manifest(good_entries(), source_host="evil\x1b[2J\x1b[31mhost\nline2" + "x" * 200, created="\x1b]0;title\x07now")
        arc = craft_archive(self.root / "stick/keystone-identity-\x1b[31mred.tar.zst", entries)
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        for field in ("archive", "source_host", "created"):
            self.assertRegex(inspected[field], r"^[A-Za-z0-9 ._:+-]{0,64}$")
        report = cfg_lib.apply_identity_restore(target, inspected)
        for line in cfg_lib.format_identity_restore_report(report):
            self.assertNotIn("\x1b", line)
            self.assertNotIn("\n", line)

    def test_member_name_in_a_refusal_is_cut_down(self) -> None:
        target = self.unit_b()
        long_name = "state/" + "A" * 300 + "\x1b[2J.sh"
        arc = craft_archive(self.root / "bad.tar.zst", with_manifest({**good_entries(), long_name: b"x"}))
        with self.assertRaises(ValueError) as caught:
            cfg_lib.inspect_identity_archive(target, arc)
        message = str(caught.exception)
        self.assertIn("unexpected path", message)
        self.assertIn("state/AAAA", message)
        self.assertLess(len(message), 130, "at most 64 characters of a name from the stick are shown")
        self.assertRegex(message, r"^[A-Za-z0-9 ._:+/'-]+$")

    def test_ignored_keys_of_an_old_archive_are_filtered_and_capped(self) -> None:
        old = {key: value for key, value in good_entries().items() if key != "identity.env"}
        lines = ["KEYSTONE_CONTROLLER_IP=192.168.10.1", "\x1b[31mRED=1", "has space=1", "dotted.key=1", "K" * 65 + "=1", "lower_ok=1"]
        lines += [f"HOSTKEY_{idx:03d}=v" for idx in range(80)]
        target = self.unit_b()
        arc = craft_archive(self.root / "old.tar.zst", {**old, ".env": ("\n".join(lines) + "\n").encode("utf-8")})
        inspected = cfg_lib.inspect_identity_archive(target, arc)
        ignored = inspected["ignored_keys"]
        self.assertEqual(len(ignored), 64, "a huge .env cannot flood the confirmation screen")
        self.assertEqual(ignored, sorted(ignored))
        for key in ignored:
            self.assertRegex(key, r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
        self.assertIn("HOSTKEY_000", ignored)
        self.assertNotIn("KEYSTONE_CONTROLLER_IP", ignored)
        self.assertEqual(inspected["settings"], {"KEYSTONE_CONTROLLER_IP": "192.168.10.1"})
        self.assertEqual(inspected["warnings"], [], "no database key in this old .env, so no warning about one")

    def test_archive_path_that_is_not_a_plain_file_is_never_read(self) -> None:
        fifo = self.root / "fifo.tar.zst"
        os.mkfifo(fifo)
        for label, path in (("fifo", fifo), ("device", Path("/dev/zero"))):
            with self.subTest(kind=label):
                with self.assertRaises(ValueError) as caught:
                    cfg_lib._read_archive_bytes(path)  # must neither block on the FIFO nor read the device
                self.assertIn("not a regular file", str(caught.exception))
        link = self.root / "link.tar.zst"
        link.symlink_to(craft_archive(self.root / "real.tar.zst", with_manifest(good_entries())))
        with self.assertRaises(ValueError) as caught:
            cfg_lib._read_archive_bytes(link)
        self.assertIn("cannot be opened as a plain file", str(caught.exception))

    def test_staged_member_must_be_a_single_plain_file_under_real_directories(self) -> None:
        stage = self.root / "stage"
        (stage / "state").mkdir(parents=True)
        (stage / "config.yaml").write_text("a: 1\n", encoding="utf-8")
        self.assertEqual(cfg_lib._staged_regular_file(stage, "config.yaml"), stage / "config.yaml")

        os.link(stage / "config.yaml", stage / "state/device.key")  # the same bytes under a second name
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "device.crt").write_text("x", encoding="utf-8")
        (stage / "linked-dir").symlink_to(elsewhere)
        (stage / "state/device.crt").symlink_to(elsewhere / "device.crt")
        for rel in ("config.yaml", "state/device.key", "linked-dir/device.crt", "state/device.crt", "state", "state/absent"):
            with self.subTest(member=rel):
                with self.assertRaises(ValueError):
                    cfg_lib._staged_regular_file(stage, rel)

    def test_trusted_peer_rules_are_those_of_the_database_image(self) -> None:
        # keystone.peer_networks decides on the address as typed: an IPv4-mapped network must be narrower than /96.
        for ok in ("10.0.0.2", "10.10.0.0/24", "192.168.10.2/32", "fd00::1", "fd00::/64", "::ffff:10.0.0.1",
                   "::ffff:10.0.0.0/120"):
            self.assertTrue(cfg_lib._peer_network_ok(ok), ok)
        for bad in ("::ffff:10.0.0.1/64", "::ffff:10.0.0.1/96", "::ffff:10.0.0.1/1", "::ffff:a00:1/95", "0.0.0.0/0", "::/0",
                    "10.0.0.1/33", "10.0.0.1/24/1", "evil.example", "fe80::1%eth0", "[fd00::1]", "10.0.0.1 ", "", "/24"):
            self.assertFalse(cfg_lib._peer_network_ok(bad), bad)
        self.assertEqual(
            cfg_lib._portable_env_value("KEYSTONE_CONTROLLER_TRUSTED_PEERS", " 10.0.0.2 ,fd00::/64,, ::ffff:10.0.0.0/120 "),
            "10.0.0.2, fd00::/64, ::ffff:10.0.0.0/120",
        )
        with self.assertRaises(ValueError):
            cfg_lib._portable_env_value("KEYSTONE_CONTROLLER_TRUSTED_PEERS", "10.0.0.2, ::ffff:10.0.0.1/64")


class ScramTests(unittest.TestCase):
    def test_verifier_matches_the_rfc_7677_example(self) -> None:
        # RFC 7677 section 3: user "user", password "pencil", this salt, 4096 iterations.
        salt = base64.b64decode("W22ZaJ0SNY7soEsUEjb6gQ==")
        verifier = cfg_lib._scram_build_verifier("pencil", salt, 4096)
        prefix, _, keys = verifier.rpartition("$")
        self.assertEqual(prefix, "SCRAM-SHA-256$4096:W22ZaJ0SNY7soEsUEjb6gQ==")
        stored_key, server_key = (base64.b64decode(part) for part in keys.split(":"))

        auth_message = (
            "n=user,r=rOprNGfwEbeRWgbNEkqO,"
            "r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0,s=W22ZaJ0SNY7soEsUEjb6gQ==,i=4096,"
            "c=biws,r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0"
        ).encode("ascii")
        # ServerSignature of the RFC exchange proves ServerKey.
        server_signature = hmac.digest(server_key, auth_message, "sha256")
        self.assertEqual(base64.b64encode(server_signature).decode(), "6rriTRBi23WpRR/wtup+mMhUZUn/dB5nLTJRsjl95G4=")
        # ClientProof of the RFC exchange proves StoredKey: ClientKey = proof XOR signature, StoredKey = H(ClientKey).
        proof = base64.b64decode("dHzbZapWIk4jUhN+Ute9ytag9zjfMHgsqmmiz7AndVQ=")
        client_signature = hmac.digest(stored_key, auth_message, "sha256")
        client_key = bytes(a ^ b for a, b in zip(proof, client_signature))
        self.assertEqual(hashlib.sha256(client_key).digest(), stored_key)

        self.assertTrue(cfg_lib._scram_matches("pencil", verifier))
        self.assertFalse(cfg_lib._scram_matches("Pencil", verifier))
        self.assertFalse(cfg_lib._scram_matches("pencil ", verifier))

    def test_fresh_verifiers_are_salted_and_anything_else_never_matches(self) -> None:
        first, second = cfg_lib._scram_build_verifier("k3y"), cfg_lib._scram_build_verifier("k3y")
        self.assertNotEqual(first, second)
        self.assertRegex(first, r"^SCRAM-SHA-256\$4096:[A-Za-z0-9+/]{22}==\$[A-Za-z0-9+/]{43}=:[A-Za-z0-9+/]{43}=$")
        self.assertTrue(cfg_lib._scram_matches("k3y", first) and cfg_lib._scram_matches("k3y", second))
        for stored in (
            "",
            "md5d41d8cd98f00b204e9800998ecf8427e",
            "k3y",
            first + "\n",
            first.replace("SCRAM-SHA-256", "SCRAM-SHA-1"),
            first.replace("$4096:", "$0:"),
            "SCRAM-SHA-256$4096:!!!!$" + first.rpartition("$")[2],
        ):
            self.assertFalse(cfg_lib._scram_matches("k3y", stored), stored)
        self.assertFalse(cfg_lib._scram_matches("pässwörd", first))


class ReconcileTests(SandboxCase):
    def setUp(self) -> None:
        super().setUp()
        self.paths = make_unit(self.root)
        self.key = cfg_lib.read_env_map(self.paths.env_path)[PG_KEY]
        self.status_path = self.paths.appliance_state_path.parent / "reconcile-status.json"

    def _run(self, runner: FakeRunner | None, **kwargs: object) -> dict:
        self.paths.runner = runner
        kwargs.setdefault("wait_seconds", 0)
        return cfg_lib.reconcile_appliance(self.paths, **kwargs)  # type: ignore[arg-type]

    def _assert_key_never_sent(self, runner: FakeRunner, key: str) -> None:
        for argv, _, stdin_text in runner.calls:
            self.assertNotIn(key, " ".join(argv), "the clear key must never be in an argv")
            self.assertNotIn(key, stdin_text or "", "the clear key must never be in SQL")

    def test_match_writes_nothing(self) -> None:
        init_pgdata(self.paths)
        runner = FakeRunner(cfg_lib._scram_build_verifier(self.key))
        stored_before = runner.verifier
        env_before = self.paths.env_path.read_bytes()
        result = self._run(runner)

        self.assertEqual(result["checks"]["db_admin"], {"state": "ok", "message": "Database key matches this unit."})
        self.assertEqual(result["checks"]["protect_access"]["state"], "ok")
        self.assertTrue(result["ran"])
        self.assertEqual(runner.alters(), [])
        self.assertEqual(runner.verifier, stored_before)
        self.assertEqual(self.paths.env_path.read_bytes(), env_before)
        self.assertEqual(
            [argv for argv, _, _ in runner.calls],
            [
                ["docker", "inspect", "-f", "{{.State.Running}}", "keystone-postgres"],
                ["docker", "exec", "keystone-postgres", "pg_isready", "-q", "-h", "127.0.0.1", "-p", "5432"],
                ["docker", "exec", "-i", "-u", "postgres", "keystone-postgres", "psql", "-X", "-At",
                 "-v", "ON_ERROR_STOP=1", "-U", "postgres", "-d", "postgres"],
            ],
        )
        self._assert_key_never_sent(runner, self.key)

        status = json.loads(self.status_path.read_text(encoding="utf-8"))
        self.assertEqual(set(status), {"updated", "checks"})
        self.assertEqual(status["checks"], result["checks"])
        self.assertEqual(set(status["checks"]), {"protect_access", "db_admin"})
        self.assertRegex(status["updated"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00$")
        self.assertEqual(stat.S_IMODE(self.status_path.stat().st_mode), 0o600)
        self.assertNotIn(self.key, self.status_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg_lib.load_reconcile_status(self.paths), status)

    def test_mismatch_sends_exactly_one_alter_role_and_never_the_clear_key(self) -> None:
        init_pgdata(self.paths)
        runner = FakeRunner(cfg_lib._scram_build_verifier("the-other-units-key"))
        env_before = self.paths.env_path.read_bytes()
        result = self._run(runner)

        self.assertEqual(result["checks"]["db_admin"]["state"], "repaired")
        self.assertIn("DATABASE KEY RE-MATCHED TO THIS UNIT", result["checks"]["db_admin"]["message"])
        self.assertEqual(len(runner.alters()), 1)
        self.assertRegex(runner.alters()[0], r"^ALTER ROLE postgres PASSWORD 'SCRAM-SHA-256\$4096:[A-Za-z0-9+/=$:]+';\n$")
        self.assertTrue(cfg_lib._scram_matches(self.key, runner.verifier), "the database now accepts this unit's key")
        self.assertFalse(cfg_lib._scram_matches("the-other-units-key", runner.verifier))
        self._assert_key_never_sent(runner, self.key)
        self.assertEqual(self.paths.env_path.read_bytes(), env_before, "the key in .env is never changed")
        self.assertNotIn(self.key, self.status_path.read_text(encoding="utf-8"))
        self.assertNotIn(runner.verifier, self.status_path.read_text(encoding="utf-8"))

        again = FakeRunner(runner.verifier)
        self.assertEqual(self._run(again)["checks"]["db_admin"]["state"], "ok")
        self.assertEqual(again.alters(), [])

    def test_role_without_a_scram_password_is_re_keyed(self) -> None:
        init_pgdata(self.paths)
        for stored in ("", "md5d41d8cd98f00b204e9800998ecf8427e"):
            with self.subTest(stored=stored):
                runner = FakeRunner(stored)
                self.assertEqual(self._run(runner)["checks"]["db_admin"]["state"], "repaired")
                self.assertEqual(len(runner.alters()), 1)

    def test_uninitialised_data_directory_runs_no_command(self) -> None:
        for label, prepare in (
            ("no pgdata", lambda: None),
            ("empty pgdata", lambda: (self.paths.keystone_dir / "pgdata").mkdir()),
            ("empty PG_VERSION", lambda: (self.paths.keystone_dir / "pgdata/PG_VERSION").write_bytes(b"")),
        ):
            with self.subTest(case=label):
                prepare()
                runner = FakeRunner("anything")
                result = self._run(runner)
                self.assertEqual(result["checks"]["db_admin"]["state"], "waiting")
                self.assertIn("created with this unit's key at first start", result["checks"]["db_admin"]["message"])
                self.assertEqual(result["checks"]["protect_access"]["state"], "waiting")
                self.assertEqual(runner.calls, [])

    def test_stopped_or_starting_database_is_deferred(self) -> None:
        init_pgdata(self.paths)
        stopped = FakeRunner(cfg_lib._scram_build_verifier("other"), running=False)
        result = self._run(stopped)
        self.assertEqual(result["checks"]["db_admin"]["state"], "deferred")
        self.assertIn("DATABASE IS NOT RUNNING", result["checks"]["db_admin"]["message"])
        self.assertEqual(stopped.verbs(), ["docker inspect"])

        starting = FakeRunner(cfg_lib._scram_build_verifier("other"), ready_after=10**6)
        result = self._run(starting)
        self.assertEqual(result["checks"]["db_admin"]["state"], "deferred")
        self.assertIn("STILL STARTING", result["checks"]["db_admin"]["message"])
        self.assertEqual(starting.sql_sent(), [])

        # Without a runner a sandbox runs nothing at all, which reads as "not running".
        self.assertEqual(self._run(None)["checks"]["db_admin"]["state"], "deferred")

    def test_waits_for_the_database_to_accept_connections(self) -> None:
        init_pgdata(self.paths)
        runner = FakeRunner(cfg_lib._scram_build_verifier("other"), ready_after=3)
        clock = [1000.0]

        def fake_sleep(seconds: float) -> None:
            clock[0] += seconds

        with mock.patch.object(cfg_lib.time, "sleep", fake_sleep), mock.patch.object(cfg_lib.time, "monotonic", lambda: clock[0]):
            result = self._run(runner, wait_seconds=60)
            self.assertEqual(result["checks"]["db_admin"]["state"], "repaired")
            self.assertEqual(runner.ready_probes, 4)
            self.assertEqual(clock[0], 1006.0, "polled every 2 s")

            slow = FakeRunner(cfg_lib._scram_build_verifier("other"), ready_after=10**6)
            clock[0] = 5000.0
            self.assertEqual(self._run(slow, wait_seconds=60)["checks"]["db_admin"]["state"], "deferred")
            self.assertLessEqual(clock[0], 5060.0 + 1e-6, "gives up after wait_seconds")
            self.assertEqual(slow.ready_probes, 31)

    def test_odd_characters_or_duplicate_key_lines_fail_without_a_write(self) -> None:
        init_pgdata(self.paths)
        pristine = self.paths.env_path.read_text(encoding="utf-8")
        for label, bad in (
            ("dollar", "abc$HOME"),
            ("space", "two words"),
            ("quote inside", "ab'cd"),
            ("hash", "abc#def"),
            ("backslash", "abc\\def"),
            ("non-ascii", "pässwörd"),
            ("too long", "a" * 129),
            ("inline comment", "abcdef # my key"),
        ):
            with self.subTest(case=label):
                self.paths.env_path.write_text(pristine.replace(f"{PG_KEY}={self.key}", f"{PG_KEY}={bad}"), encoding="utf-8")
                env_before = self.paths.env_path.read_bytes()
                runner = FakeRunner(cfg_lib._scram_build_verifier("other"))
                result = self._run(runner)
                self.assertEqual(result["checks"]["db_admin"]["state"], "failed")
                self.assertIn("USES CHARACTERS THE APPLIANCE CANNOT APPLY", result["checks"]["db_admin"]["message"])
                self.assertEqual(runner.sql_sent(), [], "neither read nor written")
                self.assertEqual(self.paths.env_path.read_bytes(), env_before)
                self.assertNotIn(bad, json.dumps(result))

        self.paths.env_path.write_text(pristine + f"{PG_KEY}=a-second-different-key\n", encoding="utf-8")
        env_before = self.paths.env_path.read_bytes()
        runner = FakeRunner(cfg_lib._scram_build_verifier("other"))
        result = self._run(runner)
        self.assertEqual(result["checks"]["db_admin"]["state"], "failed")
        self.assertIn("SET TWICE", result["checks"]["db_admin"]["message"])
        self.assertEqual(runner.sql_sent(), [])
        self.assertEqual(self.paths.env_path.read_bytes(), env_before)

        # The same value twice is not ambiguous.
        self.paths.env_path.write_text(pristine + f"{PG_KEY}={self.key}\n", encoding="utf-8")
        runner = FakeRunner(cfg_lib._scram_build_verifier("other"))
        self.assertEqual(self._run(runner)["checks"]["db_admin"]["state"], "repaired")

    def test_accepted_key_characters_and_quoted_values(self) -> None:
        init_pgdata(self.paths)
        pristine = self.paths.env_path.read_text(encoding="utf-8")
        for written, key in (
            ("Az09._~+=@%^,:/-", "Az09._~+=@%^,:/-"),
            ('"quoted-Key.1"', "quoted-Key.1"),
            ("'single-Quoted'", "single-Quoted"),
            ("Q" * 128, "Q" * 128),
            ("7", "7"),
        ):
            with self.subTest(written=written):
                self.paths.env_path.write_text(pristine.replace(f"{PG_KEY}={self.key}", f"{PG_KEY}={written}"), encoding="utf-8")
                runner = FakeRunner("")
                self.assertEqual(self._run(runner)["checks"]["db_admin"]["state"], "repaired")
                self.assertTrue(cfg_lib._scram_matches(key, runner.verifier))
                if len(key) > 1:  # a one-character key is a substring of everything
                    self._assert_key_never_sent(runner, key)

    def test_deleted_key_line_is_generated_again_and_the_database_follows(self) -> None:
        init_pgdata(self.paths)
        text = self.paths.env_path.read_text(encoding="utf-8")
        self.paths.env_path.write_text(text.replace(f"{PG_KEY}={self.key}\n", ""), encoding="utf-8")
        runner = FakeRunner(cfg_lib._scram_build_verifier(self.key))
        result = self._run(runner)
        new_key = cfg_lib.read_env_map(self.paths.env_path)[PG_KEY]
        self.assertRegex(new_key, r"^[0-9a-f]{40}$")
        self.assertNotEqual(new_key, self.key)
        self.assertEqual(result["checks"]["db_admin"]["state"], "repaired")
        self.assertTrue(cfg_lib._scram_matches(new_key, runner.verifier))

    def test_failures_are_reported_and_never_raised(self) -> None:
        init_pgdata(self.paths)
        refused = FakeRunner(cfg_lib._scram_build_verifier("other"), read_rc=2)
        result = self._run(refused)
        self.assertEqual(result["checks"]["db_admin"]["state"], "failed")
        self.assertIn("local socket refused", result["checks"]["db_admin"]["message"])
        self.assertEqual(refused.alters(), [])

        no_role = FakeRunner("", has_role=False)
        self.assertEqual(self._run(no_role)["checks"]["db_admin"]["state"], "failed")
        self.assertEqual(no_role.alters(), [])

        deaf = FakeRunner(cfg_lib._scram_build_verifier("other"), stores=False)
        result = self._run(deaf)
        self.assertEqual(result["checks"]["db_admin"]["state"], "failed")
        self.assertIn("DATABASE REFUSED THE NEW KEY", result["checks"]["db_admin"]["message"])
        self.assertEqual(len(deaf.alters()), 1)

        class Exploding:
            def run(self, argv: list[str], timeout: float, stdin_text: str | None = None) -> cfg_lib.CmdResult:
                raise RuntimeError(f"boom with {argv}")

        self.paths.runner = Exploding()
        result = cfg_lib.reconcile_appliance(self.paths, wait_seconds=0)
        self.assertEqual({chk["state"] for chk in result["checks"].values()}, {"failed"})
        self.assertIn("DATABASE CHECK STOPPED", result["checks"]["db_admin"]["message"])
        self.assertEqual(json.loads(self.status_path.read_text(encoding="utf-8"))["checks"], result["checks"])

    def test_no_env_file_is_a_failed_check(self) -> None:
        self.paths.env_path.unlink()
        runner = FakeRunner()
        result = self._run(runner)
        self.assertEqual(result["checks"]["db_admin"]["state"], "failed")
        self.assertEqual(result["checks"]["db_admin"]["message"], f"no .env in {self.paths.keystone_dir}")
        self.assertEqual(runner.calls, [])
        self.assertFalse(self.paths.env_path.exists(), "reconcile does not invent an .env")

    def test_lock_keeps_two_checks_apart(self) -> None:
        init_pgdata(self.paths)
        state_dir = self.paths.appliance_state_path.parent
        state_dir.mkdir(parents=True, exist_ok=True)
        holder = os.open(state_dir / "reconcile.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(holder, fcntl.LOCK_EX)
            runner = FakeRunner(cfg_lib._scram_build_verifier("other"))
            result = self._run(runner, lock_seconds=0.3)
            self.assertEqual({chk["state"] for chk in result["checks"].values()}, {"deferred"})
            self.assertEqual({chk["message"] for chk in result["checks"].values()}, {"Another database check is running."})
            self.assertFalse(result["ran"])
            self.assertEqual(runner.calls, [])
            self.assertFalse(self.status_path.exists(), "the check that holds the lock writes the status")
        finally:
            os.close(holder)
        self.assertEqual(self._run(runner, lock_seconds=0.3)["checks"]["db_admin"]["state"], "repaired")
        self.assertEqual(stat.S_IMODE((state_dir / "reconcile.lock").stat().st_mode), 0o600)

    def test_only_if_pending_skips_a_settled_unit(self) -> None:
        init_pgdata(self.paths)
        # Never ran: that counts as pending.
        first = FakeRunner(cfg_lib._scram_build_verifier("other"))
        self.assertTrue(self._run(first, only_if_pending=True)["ran"])
        self.assertEqual(len(first.alters()), 1)

        settled = FakeRunner(cfg_lib._scram_build_verifier("drifted-since"))
        result = self._run(settled, only_if_pending=True)
        self.assertFalse(result["ran"])
        self.assertEqual(settled.calls, [])
        self.assertEqual(result["checks"]["db_admin"]["state"], "repaired", "the recorded result is handed back")

        self._run(FakeRunner(running=False))  # leaves a deferred check behind
        pending = FakeRunner(cfg_lib._scram_build_verifier(self.key))
        result = self._run(pending, only_if_pending=True)
        self.assertTrue(result["ran"])
        self.assertEqual(result["checks"]["db_admin"]["state"], "ok")

        self.status_path.write_text("{broken", encoding="utf-8")
        self.assertTrue(self._run(FakeRunner(cfg_lib._scram_build_verifier(self.key)), only_if_pending=True)["ran"])

    def test_access_file_follows_a_restored_console_address(self) -> None:
        source = self.unit_a()
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(source, arc)

        hba_path = init_pgdata(self.paths) / "pg_hba.conf"
        runner = FakeRunner(cfg_lib._scram_build_verifier(self.key))
        self.paths.runner = runner
        cfg_lib.restore_identity_archive(self.paths, arc)
        self.assertEqual(hba_path.read_text(encoding="utf-8"), RENDERED_HBA, "the restore itself does not reconcile")

        result = cfg_lib.reconcile_appliance(self.paths, wait_seconds=0)
        self.assertEqual(
            result["checks"]["protect_access"],
            {"state": "repaired", "message": "DATABASE ACCESS RULE UPDATED FOR PROTECT CONSOLE 192.168.10.1"},
        )
        self.assertEqual(result["checks"]["db_admin"]["state"], "ok", "the unit kept its own key, which its database knows")
        lines = hba_path.read_text(encoding="utf-8").splitlines()
        rules = [ln.split() for ln in lines if ln.startswith("hostssl")]
        self.assertEqual([rule[3] for rule in rules], ["192.168.10.1/32", "192.168.10.2/32", "10.10.0.0/24"])
        self.assertNotIn("192.168.1.1/32", hba_path.read_text(encoding="utf-8"))
        self.assertEqual(lines[:3], RENDERED_HBA.splitlines()[:3])
        self.assertEqual(lines[-2:], RENDERED_HBA.splitlines()[-2:], "the reject lines stay last")

        again = cfg_lib.reconcile_appliance(self.paths, wait_seconds=0)
        self.assertEqual(again["checks"]["protect_access"]["state"], "ok")

    def test_access_file_that_the_image_has_not_finished_is_left_alone(self) -> None:
        initdb_default = "local all all trust\nhost all all all scram-sha-256\n"
        hba_path = init_pgdata(self.paths, initdb_default) / "pg_hba.conf"
        result = self._run(FakeRunner(cfg_lib._scram_build_verifier(self.key)))
        self.assertEqual(result["checks"]["protect_access"]["state"], "waiting")
        self.assertEqual(hba_path.read_text(encoding="utf-8"), initdb_default)

        hba_path.write_text(RENDERED_HBA, encoding="utf-8")
        cfg_lib.update_env_file(self.paths.env_path, {"KEYSTONE_CONTROLLER_IP": "not-an-address"})
        result = self._run(FakeRunner(cfg_lib._scram_build_verifier(self.key)))
        self.assertEqual(result["checks"]["protect_access"]["state"], "failed")
        self.assertIn("PROTECT CONSOLE ADDRESS IN .env IS NOT VALID", result["checks"]["protect_access"]["message"])
        self.assertEqual(hba_path.read_text(encoding="utf-8"), RENDERED_HBA)
        self.assertEqual(result["checks"]["db_admin"]["state"], "ok", "one check failing does not stop the other")

    def test_console_address_saved_while_waiting_for_the_database_is_followed(self) -> None:
        hba_path = init_pgdata(self.paths) / "pg_hba.conf"

        def save_on_tty1(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            if "pg_isready" in argv and runner.ready_probes == 0:
                # The operator saves a new console address on tty1 while this check waits for the database.
                cfg_lib.update_env_file(self.paths.env_path, {"KEYSTONE_CONTROLLER_IP": "192.168.50.1"})
                cfg_lib.sync_postgres_protect_access(self.paths, "192.168.50.1", "")
            return None

        runner = FakeRunner(cfg_lib._scram_build_verifier(self.key), ready_after=1, hook=save_on_tty1)
        with mock.patch.object(cfg_lib.time, "sleep", lambda seconds: None):
            result = self._run(runner, wait_seconds=30)
        rules = [ln.split()[3] for ln in hba_path.read_text(encoding="utf-8").splitlines() if ln.startswith("hostssl")]
        self.assertEqual(rules, ["192.168.50.1/32"], "the access rule must follow .env as it is after the wait")
        self.assertEqual(
            result["checks"]["protect_access"],
            {"state": "ok", "message": "Database access rule matches Protect console 192.168.50.1."},
        )
        self.assertEqual(result["checks"]["db_admin"]["state"], "ok")

    def test_the_key_is_checked_before_the_access_rule(self) -> None:
        # First start: until the image has finished, pg_hba.conf is initdb's own. The wait for the database is
        # also the wait for that file, so the rule is looked at afterwards and one run settles both checks.
        hba_path = init_pgdata(self.paths, "local all all trust\nhost all all all scram-sha-256\n") / "pg_hba.conf"

        def image_finishes(argv: list[str], timeout: float, stdin_text: str | None) -> None:
            if "pg_isready" in argv and runner.ready_probes == 1:
                hba_path.write_text(RENDERED_HBA, encoding="utf-8")

        runner = FakeRunner(cfg_lib._scram_build_verifier(self.key), ready_after=1, hook=image_finishes)
        with mock.patch.object(cfg_lib.time, "sleep", lambda seconds: None):
            result = self._run(runner, wait_seconds=30)
        self.assertEqual(result["checks"]["db_admin"]["state"], "ok")
        self.assertEqual(result["checks"]["protect_access"]["state"], "ok", "not left waiting for the next start")
        self.assertEqual(list(result["checks"]), ["protect_access", "db_admin"], "reported in the documented order")

    def test_only_the_postgres_row_of_the_answer_is_used(self) -> None:
        init_pgdata(self.paths)
        mine = cfg_lib._scram_build_verifier(self.key)
        other = cfg_lib._scram_build_verifier("some-other-role")

        def noisy_answer(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            if "psql" in argv and (stdin_text or "").startswith("SELECT"):
                return cfg_lib.CmdResult(0, f"unifi-protect|{other}\nNOTICE\npostgresql|{other}\npostgres|{mine}\n", "")
            return None

        runner = FakeRunner(other, hook=noisy_answer)
        self.assertEqual(self._run(runner)["checks"]["db_admin"]["state"], "ok")
        self.assertEqual(runner.alters(), [])

    def test_key_change_whose_answer_was_lost_is_not_called_refused(self) -> None:
        init_pgdata(self.paths)
        old = cfg_lib._scram_build_verifier("the-other-units-key")

        # The client timed out after the server had applied the change: the read-back shows it.
        def alter_times_out(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            altered = re.fullmatch(r"ALTER ROLE postgres PASSWORD '([^']*)';\n", stdin_text or "")
            if altered:
                late.verifier = altered.group(1)
                return cfg_lib.CmdResult(124, "", "timed out after 20s")
            return None

        late = FakeRunner(old, hook=alter_times_out)
        result = self._run(late)
        self.assertEqual(result["checks"]["db_admin"]["state"], "repaired")
        self.assertTrue(cfg_lib._scram_matches(self.key, late.verifier))

        # The change went through but the read-back did not answer: not known, so checked again, not "refused".
        def read_back_times_out(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            if "psql" in argv and (stdin_text or "").startswith("SELECT") and lost.alters():
                return cfg_lib.CmdResult(124, "", "timed out after 20s")
            return None

        lost = FakeRunner(old, hook=read_back_times_out)
        result = self._run(lost)
        self.assertEqual(result["checks"]["db_admin"]["state"], "deferred")
        self.assertIn("COULD NOT BE CONFIRMED", result["checks"]["db_admin"]["message"])
        self.assertNotIn("REFUSED", result["checks"]["db_admin"]["message"])
        lost.hook = None
        self.assertTrue(self._run(lost, only_if_pending=True)["ran"], "the open question is picked up by --if-pending")
        self.assertEqual(cfg_lib.load_reconcile_status(self.paths)["checks"]["db_admin"]["state"], "ok")

        # A timed-out change that the server did not apply is not known to be refused either.
        def alter_hangs(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            if "ALTER" in (stdin_text or ""):
                return cfg_lib.CmdResult(124, "", "timed out after 20s")
            return None

        self.assertEqual(self._run(FakeRunner(old, hook=alter_hangs))["checks"]["db_admin"]["state"], "deferred")

        # The server said no: that is a refusal.
        def alter_fails(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            if "ALTER" in (stdin_text or ""):
                return cfg_lib.CmdResult(3, "", "ERROR:  permission denied")
            return None

        result = self._run(FakeRunner(old, hook=alter_fails))
        self.assertEqual(result["checks"]["db_admin"]["state"], "failed")
        self.assertIn("DATABASE REFUSED THE NEW KEY", result["checks"]["db_admin"]["message"])

    def test_access_file_that_cannot_be_read_or_written_is_a_failed_check(self) -> None:
        hba_path = init_pgdata(self.paths) / "pg_hba.conf"
        cfg_lib.update_env_file(self.paths.env_path, {"KEYSTONE_CONTROLLER_IP": "192.168.10.1"})
        real_write = cfg_lib._atomic_write_text

        def read_only_pgdata(path: Path, content: str, **kwargs: object) -> None:
            if Path(path) == hba_path:
                raise PermissionError(13, "Permission denied")
            real_write(path, content, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(cfg_lib, "_atomic_write_text", read_only_pgdata):
            result = self._run(FakeRunner(cfg_lib._scram_build_verifier(self.key)))
        self.assertEqual(result["checks"]["protect_access"]["state"], "failed")
        self.assertIn("DATABASE ACCESS RULE COULD NOT BE WRITTEN", result["checks"]["protect_access"]["message"])
        self.assertEqual(hba_path.read_text(encoding="utf-8"), RENDERED_HBA)
        self.assertEqual(result["checks"]["db_admin"]["state"], "ok")
        self.assertEqual(json.loads(self.status_path.read_text(encoding="utf-8"))["checks"], result["checks"])

        for label, spoil in (
            ("not text", lambda: hba_path.write_bytes(b"\xff\xfe\x00")),
            ("a directory", lambda: (hba_path.unlink(), hba_path.mkdir())),
        ):
            with self.subTest(case=label):
                spoil()
                result = self._run(FakeRunner(cfg_lib._scram_build_verifier(self.key)))
                self.assertEqual(result["checks"]["protect_access"]["state"], "failed")
                self.assertIn("pg_hba.conf not readable", result["checks"]["protect_access"]["message"])

    def test_only_if_pending_runs_again_unless_both_checks_are_settled(self) -> None:
        init_pgdata(self.paths)
        own = cfg_lib._scram_build_verifier(self.key)
        self.status_path.parent.mkdir(parents=True, exist_ok=True)

        def recorded(db_admin: object, protect_access: object = "ok") -> None:
            checks = {
                name: {"state": state, "message": "m"} if isinstance(state, str) else state
                for name, state in (("protect_access", protect_access), ("db_admin", db_admin))
            }
            self.status_path.write_text(json.dumps({"updated": "2026-12-24T10:00:00+00:00", "checks": checks}), encoding="utf-8")

        for state in ("ok", "repaired"):
            with self.subTest(settled=state):
                recorded(state)
                runner = FakeRunner(own)
                self.assertFalse(self._run(runner, only_if_pending=True)["ran"])
                self.assertEqual(runner.calls, [])
        # Everything else is looked at again, also a state this version does not know and an entry that is not one.
        for state in ("waiting", "deferred", "failed", "something-newer", "", None, ["ok"], {"message": "no state"}):
            with self.subTest(pending=state):
                recorded(state)
                self.assertTrue(self._run(FakeRunner(own), only_if_pending=True)["ran"])
                recorded("ok", protect_access=state)
                self.assertTrue(self._run(FakeRunner(own), only_if_pending=True)["ran"])
        self.status_path.write_text(json.dumps({"updated": "x", "checks": {"db_admin": {"state": "ok"}}}), encoding="utf-8")
        self.assertTrue(self._run(FakeRunner(own), only_if_pending=True)["ran"], "a check that was never recorded")


class EnvFileTests(SandboxCase):
    def test_update_rewrites_the_first_duplicate_and_drops_the_rest(self) -> None:
        env = self.root / ".env"
        env.write_text(
            "# header\n"
            "KEYSTONE_CONTROLLER_IP=10.0.0.1\n"
            "OTHER=keep\n"
            "  KEYSTONE_CONTROLLER_IP=10.0.0.2\n"
            "UNTOUCHED=a\n"
            "UNTOUCHED=b\n"
            "KEYSTONE_CONTROLLER_IP = 10.0.0.3\n",
            encoding="utf-8",
        )
        cfg_lib.update_env_file(env, {"KEYSTONE_CONTROLLER_IP": "192.168.10.1", "NEW_KEY": "n"})
        self.assertEqual(
            env.read_text(encoding="utf-8"),
            "# header\nKEYSTONE_CONTROLLER_IP=192.168.10.1\nOTHER=keep\nUNTOUCHED=a\nUNTOUCHED=b\nNEW_KEY=n\n",
        )
        self.assertEqual(cfg_lib.read_env_map(env)["KEYSTONE_CONTROLLER_IP"], "192.168.10.1")
        self.assertEqual(stat.S_IMODE(env.stat().st_mode), 0o600)

    def test_duplicate_in_the_target_env_cannot_outlive_a_restore(self) -> None:
        source = self.unit_a()
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(source, arc)
        target = self.unit_b()
        with target.env_path.open("a", encoding="utf-8") as fh:
            fh.write("KEYSTONE_CONTROLLER_IP=192.168.99.77\n")
        cfg_lib.restore_identity_archive(target, arc)
        self.assertEqual(cfg_lib._env_key_values(target.env_path, "KEYSTONE_CONTROLLER_IP"), ["192.168.10.1"])


class FailedWriteTests(SandboxCase):
    def _prepare(self) -> tuple[cfg_lib.AppliancePaths, Path, dict[str, object]]:
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        # Two files the backup has and this unit does not: a failed restore must not leave them behind.
        (target.state_dir / "controller-search.pem").unlink()
        (target.state_dir / "aiport/device.key").unlink()
        self.env_before = snapshot(target.keystone_dir)[".env"]
        return target, arc, contents(target.keystone_dir)

    def _assert_put_back(self, target: cfg_lib.AppliancePaths, before: dict[str, object]) -> None:
        self.assertEqual(contents(target.keystone_dir), before, "every file is there with its previous bytes, and no other")
        self.assertEqual(snapshot(target.keystone_dir)[".env"], self.env_before, ".env is untouched, mode included")
        for rel in STATE_FILES:
            if (target.keystone_dir / rel).exists():
                self.assertEqual((target.keystone_dir / rel).read_text(encoding="utf-8"), f"B:{rel}\n")
        self.assertIn("# config of unit B", target.config_path.read_text(encoding="utf-8"))

    def test_failure_while_writing_files_puts_the_previous_identity_back(self) -> None:
        target, arc, before = self._prepare()
        real_install = cfg_lib._install_restored_file
        seen: list[str] = []

        def failing_install(src: Path, dest: Path, **kwargs: object) -> None:
            seen.append(dest.name)
            if len(seen) == 8:  # after config.yaml and six state files, two of them new to this unit
                raise OSError(28, "No space left on device")
            real_install(src, dest, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(cfg_lib, "_install_restored_file", failing_install):
            with self.assertRaises(RuntimeError) as caught:
                cfg_lib.restore_identity_archive(target, arc)
        self.assertIn("previous identity put back", str(caught.exception))
        self.assertGreater(len(seen), 8, "the put-back went through the same install code")
        self._assert_put_back(target, before)
        self.assertFalse((target.state_dir / "controller-search.pem").exists())
        self.assertFalse((target.state_dir / "aiport/device.key").exists())
        self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"], "Keystone is started again")
        rollbacks = list((target.appliance_state_path.parent / "identity-rollback").glob("pre-restore-*.tar.zst"))
        self.assertEqual(len(rollbacks), 1)

    def test_failure_while_writing_env_puts_the_previous_identity_back(self) -> None:
        target, arc, before = self._prepare()

        def failing_update(env_path: Path, updates: dict[str, str]) -> None:
            raise OSError(30, "Read-only file system")

        with mock.patch.object(cfg_lib, "update_env_file", failing_update):
            with self.assertRaises(RuntimeError) as caught:
                cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        self.assertIn("previous identity put back", str(caught.exception))
        self._assert_put_back(target, before)
        self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"])

    def test_keystone_is_not_started_if_it_could_not_be_stopped(self) -> None:
        target, arc, before = self._prepare()
        target.runner = FakeRunner(stop_rc=1, keystone="absent")  # nothing to stop, so the restore goes on
        with mock.patch.object(cfg_lib, "update_env_file", mock.Mock(side_effect=OSError("disk"))):
            with self.assertRaises(RuntimeError):
                cfg_lib.restore_identity_archive(target, arc)
        self._assert_put_back(target, before)
        self.assertEqual(target.runner.verbs(), ["docker stop", "docker inspect"])

    def test_restore_is_refused_while_keystone_cannot_be_stopped_and_still_runs(self) -> None:
        def no_answer_in_time(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            return cfg_lib.CmdResult(124, "", "timed out") if argv[:2] == ["docker", "inspect"] else None

        # The last case: a Docker that hangs answers neither the stop nor the question. That counts as still running.
        for stop_rc, hook in ((1, None), (124, None), (124, no_answer_in_time)):
            with self.subTest(stop_rc=stop_rc, answered=hook is None):
                shutil.rmtree(self.root / "unit-a", ignore_errors=True)
                shutil.rmtree(self.root / "unit-b", ignore_errors=True)
                target, arc, _ = self._prepare()
                folder = cfg_lib._identity_rollback_dir(target)  # there before, so that any change to the unit shows
                unit_root = self.root / "unit-b"
                before = snapshot(unit_root)
                target.runner = FakeRunner(stop_rc=stop_rc, hook=hook)  # the container keeps running
                inspected = cfg_lib.inspect_identity_archive(target, arc)
                with self.assertRaises(ValueError) as caught:
                    cfg_lib.apply_identity_restore(target, inspected)
                self.assertEqual(
                    str(caught.exception), f"Keystone could not be stopped (docker stop exit code {stop_rc}). Nothing was changed."
                )
                self.assert_tree_unchanged(unit_root, before, "a running Keystone would rewrite device-state.json: nothing is written")
                self.assertEqual(list(folder.iterdir()), [], "no rollback copy is taken")
                self.assertEqual(
                    target.runner.calls,
                    [
                        (["docker", "stop", "-t", "20", "keystone"], 60, None),
                        (["docker", "inspect", "-f", "{{.State.Running}}", "keystone"], 15, None),
                    ],
                    "asked once whether it still runs; never started, because it was never stopped",
                )
                self.assertTrue(lock_is_free(folder), "the lock is released")
                with self.assertRaises(ValueError):
                    cfg_lib.apply_identity_restore(target, inspected)  # the inspect result is used up, as after any refusal
                # Once Keystone can be stopped the same backup restores.
                target.runner = FakeRunner()
                cfg_lib.restore_identity_archive(target, arc)
                self.assertEqual((target.state_dir / "device.key").read_text(encoding="utf-8"), "A:state/device.key\n")

    def test_failed_stop_does_not_block_the_restore_when_keystone_is_not_running(self) -> None:
        def no_answer(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult | None:
            return cfg_lib.CmdResult(0, "\n", "") if argv[:2] == ["docker", "inspect"] else None

        def no_docker(argv: list[str], timeout: float, stdin_text: str | None) -> cfg_lib.CmdResult:
            return cfg_lib.CmdResult(127, "", "docker: not found")

        for label, runner, verbs in (
            ("no such container", FakeRunner(stop_rc=1, keystone="absent"), ["docker stop", "docker inspect"]),
            ("the container is not running", FakeRunner(stop_rc=1, keystone="exited"), ["docker stop", "docker inspect"]),
            ("an answer that is not true", FakeRunner(stop_rc=1, hook=no_answer), ["docker stop", "docker inspect"]),
            ("no docker", FakeRunner(hook=no_docker), ["docker stop", "docker inspect"]),
            ("a sandbox without a runner", None, []),
        ):
            with self.subTest(case=label):
                shutil.rmtree(self.root / "unit-a", ignore_errors=True)
                shutil.rmtree(self.root / "unit-b", ignore_errors=True)
                target, arc, _ = self._prepare()
                target.runner = runner
                report = cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
                self.assertIs(report["keystone_stopped"], False)
                self.assertEqual(report["files_restored"], ["config.yaml", *STATE_FILES])
                self.assertEqual((target.state_dir / "device.key").read_text(encoding="utf-8"), "A:state/device.key\n")
                self.assertTrue(Path(report["rollback_path"]).is_file())
                if runner is not None:
                    self.assertEqual(runner.verbs(), verbs, "nothing was stopped, so nothing is started")

    def test_no_rollback_copy_means_no_write(self) -> None:
        target, arc, before = self._prepare()
        with mock.patch.object(cfg_lib, "_write_identity_archive", mock.Mock(side_effect=OSError("no room in /etc"))):
            with self.assertRaises(RuntimeError) as caught:
                cfg_lib.apply_identity_restore(target, cfg_lib.inspect_identity_archive(target, arc))
        self.assertIn("Nothing was changed", str(caught.exception))
        self._assert_put_back(target, before)
        self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"])

    def _failing_at(self, count: int, error: BaseException) -> object:
        """_install_restored_file that raises `error` at its count-th call and works otherwise."""
        real_install = cfg_lib._install_restored_file
        seen: list[str] = []

        def install(src: Path, dest: Path, **kwargs: object) -> None:
            seen.append(dest.name)
            if len(seen) == count:
                raise error
            real_install(src, dest, **kwargs)  # type: ignore[arg-type]

        return install

    def test_interrupt_while_writing_puts_the_previous_identity_back(self) -> None:
        for label, interrupt in (("Ctrl-C", KeyboardInterrupt()), ("exit", SystemExit(3))):
            with self.subTest(interrupt=label):
                shutil.rmtree(self.root / "unit-a", ignore_errors=True)
                shutil.rmtree(self.root / "unit-b", ignore_errors=True)
                target, arc, before = self._prepare()
                with mock.patch.object(cfg_lib, "_install_restored_file", self._failing_at(4, interrupt)):
                    with self.assertRaises(type(interrupt)) as caught:
                        cfg_lib.restore_identity_archive(target, arc)
                self.assertIs(caught.exception, interrupt, "the interrupt itself goes on to the caller")
                self._assert_put_back(target, before)
                self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"], "Keystone is started again")
                self.assertFalse(list(target.keystone_dir.glob(".identity-*")))

    def test_interrupt_right_after_a_file_was_renamed_puts_that_file_back_too(self) -> None:
        # The window between the rename of a file and the next statement: the file is in place, the call has not returned.
        for label, at in (("a file the unit had", 4), ("a file new to the unit", 7)):
            with self.subTest(interrupted=label):
                shutil.rmtree(self.root / "unit-a", ignore_errors=True)
                shutil.rmtree(self.root / "unit-b", ignore_errors=True)
                target, arc, before = self._prepare()
                real_install = cfg_lib._install_restored_file
                renamed: list[str] = []

                def install_then_interrupt(src: Path, dest: Path, **kwargs: object) -> None:
                    real_install(src, dest, **kwargs)  # type: ignore[arg-type]
                    renamed.append(dest.name)
                    if len(renamed) == at:
                        raise KeyboardInterrupt

                with mock.patch.object(cfg_lib, "_install_restored_file", install_then_interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        cfg_lib.restore_identity_archive(target, arc)
                self.assertEqual(renamed[at - 1], Path(cfg_lib.IDENTITY_FILES[at - 1]).name, "fixture: that file was in place")
                self._assert_put_back(target, before)
                self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"], "Keystone is started again")
                self.assertFalse(list(target.keystone_dir.glob(".identity-*")))

    def test_interrupt_right_after_env_was_replaced_puts_env_back_too(self) -> None:
        for label, crlf in (("as the tooling writes it", False), ("with CRLF line ends", True)):
            with self.subTest(env=label):
                shutil.rmtree(self.root / "unit-a", ignore_errors=True)
                shutil.rmtree(self.root / "unit-b", ignore_errors=True)
                target, arc, before = self._prepare()
                if crlf:
                    target.env_path.write_bytes(target.env_path.read_bytes().replace(b"\n", b"\r\n"))
                    self.env_before = snapshot(target.keystone_dir)[".env"]
                    before = contents(target.keystone_dir)
                real_update = cfg_lib.update_env_file
                replaced: list[str] = []

                def update_then_interrupt(env_path: Path, updates: dict[str, str]) -> None:
                    real_update(env_path, updates)
                    if "KEYSTONE_CONTROLLER_API_KEY" in updates:
                        replaced.append(cfg_lib.read_env_map(env_path)["KEYSTONE_CONTROLLER_IP"])
                        raise KeyboardInterrupt

                with mock.patch.object(cfg_lib, "update_env_file", update_then_interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        cfg_lib.restore_identity_archive(target, arc)
                self.assertEqual(replaced, ["192.168.10.1"], "fixture: .env held the backup's settings when the interrupt came")
                self._assert_put_back(target, before)  # every file and .env, byte for byte
                self.assertEqual(cfg_lib.read_env_map(target.env_path)["KEYSTONE_CONTROLLER_IP"], "192.168.99.1")
                self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"], "Keystone is started again")
                self.assertFalse(list(target.keystone_dir.glob(".identity-*")))

    def test_failure_at_an_entry_that_was_never_replaced_is_not_called_lost(self) -> None:
        # A write is noted before it starts. An entry that has no rollback copy (a link, a directory) and is still
        # what it was has not been replaced: the put-back is complete, and Keystone is started again.
        for label, plant in (
            ("a link", lambda path, secret: path.symlink_to(secret)),
            ("a directory", lambda path, secret: path.mkdir()),
        ):
            with self.subTest(entry=label):
                shutil.rmtree(self.root / "unit-a", ignore_errors=True)
                shutil.rmtree(self.root / "unit-b", ignore_errors=True)
                target, arc, _ = self._prepare()
                secret = self.root / "outside-secret"
                secret.write_text("NOT-PART-OF-THE-IDENTITY", encoding="utf-8")
                (target.state_dir / "device.key").unlink()
                plant(target.state_dir / "device.key", secret)
                before = contents(target.keystone_dir)
                real_install = cfg_lib._install_restored_file

                def failing_at_the_entry(src: Path, dest: Path, **kwargs: object) -> None:
                    if dest.name == "device.key" and dest.parent == target.state_dir:
                        raise OSError(28, "No space left on device")  # before the rename: the entry is untouched
                    real_install(src, dest, **kwargs)  # type: ignore[arg-type]

                with mock.patch.object(cfg_lib, "_install_restored_file", failing_at_the_entry):
                    with self.assertRaises(RuntimeError) as caught:
                        cfg_lib.restore_identity_archive(target, arc)
                self.assertIn("previous identity put back", str(caught.exception))
                self.assertNotIn("no rollback copy", str(caught.exception))
                self.assertEqual(contents(target.keystone_dir), before)
                self.assertEqual(secret.read_text(encoding="utf-8"), "NOT-PART-OF-THE-IDENTITY")
                self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"])

    def test_interrupt_before_anything_is_written_starts_keystone_again(self) -> None:
        target, arc, before = self._prepare()

        def interrupted_stop(argv: list[str], timeout: float, stdin_text: str | None) -> None:
            if argv[:2] == ["docker", "stop"] and target.runner.verbs().count("docker stop") == 1:
                raise KeyboardInterrupt

        target.runner = FakeRunner(hook=interrupted_stop)
        with self.assertRaises(KeyboardInterrupt):
            cfg_lib.restore_identity_archive(target, arc)
        self._assert_put_back(target, before)
        self.assertEqual(
            target.runner.verbs(), ["docker stop", "docker stop", "docker start"],
            "the interrupted stop may still go through: it is left to finish, then Keystone is started again",
        )
        self.assertFalse(list(target.keystone_dir.glob(".identity-*")))

        # If the stop cannot be finished either, nothing is started.
        target.runner = FakeRunner(hook=interrupted_stop, stop_rc=1)
        with self.assertRaises(KeyboardInterrupt):
            cfg_lib.restore_identity_archive(target, arc)
        self.assertEqual(target.runner.verbs(), ["docker stop", "docker stop"])

        target.runner = FakeRunner()
        with mock.patch.object(cfg_lib, "_write_identity_archive", mock.Mock(side_effect=KeyboardInterrupt)):
            with self.assertRaises(KeyboardInterrupt):
                cfg_lib.restore_identity_archive(target, arc)
        self._assert_put_back(target, before)
        self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"])

    def test_put_back_does_not_judge_the_contents_of_the_rollback_copy(self) -> None:
        # The unit's own config.yaml may be the broken file a restore is meant to replace.
        for label, broken in (("not YAML", b"aiport: [unclosed\n  x: {\n"), ("not text", b"\xff\xfe\x00\x01")):
            with self.subTest(config=label):
                shutil.rmtree(self.root / "unit-a", ignore_errors=True)
                shutil.rmtree(self.root / "unit-b", ignore_errors=True)
                target, arc, _ = self._prepare()
                target.config_path.write_bytes(broken)
                before = contents(target.keystone_dir)
                error = OSError(28, "No space left on device")
                with mock.patch.object(cfg_lib, "_install_restored_file", self._failing_at(4, error)):
                    with self.assertRaises(RuntimeError) as caught:
                        cfg_lib.restore_identity_archive(target, arc)
                self.assertIn("previous identity put back", str(caught.exception))
                self.assertEqual(contents(target.keystone_dir), before)
                self.assertEqual(target.config_path.read_bytes(), broken)
                self.assertEqual(target.runner.verbs(), ["docker stop", "docker start"])

    def test_file_that_was_there_but_is_not_in_the_rollback_copy_is_reported_and_kept(self) -> None:
        target, arc, _ = self._prepare()
        secret = self.root / "outside-secret"
        secret.write_text("NOT-PART-OF-THE-IDENTITY", encoding="utf-8")
        (target.state_dir / "device.key").unlink()
        (target.state_dir / "device.key").symlink_to(secret)  # a backup never follows a link, so no copy of it exists

        error = OSError(28, "No space left on device")
        with mock.patch.object(cfg_lib, "_install_restored_file", self._failing_at(8, error)):
            with self.assertRaises(RuntimeError) as caught:
                cfg_lib.restore_identity_archive(target, arc)
        message = str(caught.exception)
        self.assertIn("could not be put back", message)
        self.assertIn("no rollback copy of state/device.key", message)
        self.assertIn("identity-rollback", message, "the message names the rollback copy")
        # What could be put back was: files with a copy are back, files new to this unit are gone.
        self.assertEqual((target.state_dir / "device.crt").read_text(encoding="utf-8"), "B:state/device.crt\n")
        self.assertFalse((target.state_dir / "controller-search.pem").exists())
        # The file that had no copy is not deleted, and Keystone is not started on a mixed identity.
        self.assertTrue((target.state_dir / "device.key").is_file())
        self.assertEqual(secret.read_text(encoding="utf-8"), "NOT-PART-OF-THE-IDENTITY")
        self.assertEqual(target.runner.verbs(), ["docker stop"])


class DurabilityAndLockTests(SandboxCase):
    """The archive that saves an identity is on the disk before that identity is overwritten or cleared."""

    @contextlib.contextmanager
    def _archive_events(self, folder: Path, probe: object):  # type: ignore[no-untyped-def]
        """Record, in order, the sync of an archive being written in `folder`, its rename and the sync of `folder`.

        Each event carries what probe() said at that moment. Syncs and renames of other files are let through unseen.
        """
        events: list[tuple[str, object]] = []
        real_fsync, real_replace = os.fsync, os.replace

        def fsync(fd: int) -> None:
            st = os.fstat(fd)
            if stat.S_ISDIR(st.st_mode):
                if folder.is_dir() and os.path.samestat(st, os.stat(folder)):
                    events.append(("sync folder", probe()))  # type: ignore[operator]
            elif folder.is_dir() and any(os.path.samestat(st, os.stat(part)) for part in folder.glob("*.tar.zst.part")):
                events.append(("sync file", probe()))  # type: ignore[operator]
            real_fsync(fd)

        def replace(src: object, dst: object, **kwargs: object) -> None:
            if Path(os.fspath(dst)).parent == folder and os.fspath(dst).endswith(".tar.zst"):  # type: ignore[arg-type,union-attr]
                events.append(("rename", probe()))  # type: ignore[operator]
            real_replace(src, dst, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(cfg_lib.os, "fsync", fsync), mock.patch.object(cfg_lib.os, "replace", replace):
            yield events

    def test_archive_is_synced_before_its_rename_and_the_folder_after_it(self) -> None:
        source = self.unit_a()
        arc = self.root / "stick/keystone-identity-a.tar.zst"
        arc.parent.mkdir()
        with self._archive_events(arc.parent, lambda: sorted(p.name for p in arc.parent.iterdir())) as events:
            cfg_lib.create_identity_archive(source, arc)
        self.assertEqual(
            events,
            [("sync file", [f"{arc.name}.part"]), ("rename", [f"{arc.name}.part"]), ("sync folder", [arc.name])],
            "the bytes first, then the name, then the folder entry",
        )

    def test_stick_that_cannot_sync_a_folder_still_gets_its_backup(self) -> None:
        source = self.unit_a()
        arc = self.root / "stick/keystone-identity-a.tar.zst"
        real_fsync = os.fsync

        def no_folder_sync(fd: int) -> None:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError(22, "Invalid argument")  # what some filesystems on a stick answer
            real_fsync(fd)

        open_before = len(os.listdir("/proc/self/fd"))
        with mock.patch.object(cfg_lib.os, "fsync", no_folder_sync):
            members = cfg_lib.create_identity_archive(source, arc)
        self.assertIn("manifest.json", members)
        self.assertEqual([p.name for p in arc.parent.iterdir()], [arc.name])
        self.assertEqual(len(os.listdir("/proc/self/fd")), open_before, "the folder's descriptor is closed again")
        cfg_lib._fsync_directory(self.root / "no-such-folder")  # nothing to sync is not an error either

    def test_archive_that_cannot_be_synced_is_not_a_backup(self) -> None:
        source = self.unit_a()
        stick = self.root / "stick"
        stick.mkdir()
        older = stick / "keystone-identity-a.tar.zst"
        cfg_lib.create_identity_archive(source, older)
        good_bytes = older.read_bytes()
        real_fsync = os.fsync

        def failing_file_sync(fd: int) -> None:
            if any(os.path.samestat(os.fstat(fd), os.stat(part)) for part in stick.glob("*.part")):
                raise OSError(5, "Input/output error")
            real_fsync(fd)

        with mock.patch.object(cfg_lib.os, "fsync", failing_file_sync):
            for dest in (stick / "keystone-identity-newer.tar.zst", older):
                with self.assertRaises(OSError):
                    cfg_lib.create_identity_archive(source, dest)
        self.assertEqual([p.name for p in stick.iterdir()], [older.name], "nothing is left under the final or the temporary name")
        self.assertEqual(older.read_bytes(), good_bytes)

    def test_rollback_copy_is_on_the_disk_before_the_first_file_is_overwritten(self) -> None:
        arc = self.root / "usb/a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        target = self.unit_b()
        folder = cfg_lib._identity_rollback_dir(target)
        identity_before = {rel: (target.keystone_dir / rel).read_bytes() for rel in cfg_lib.IDENTITY_FILES}
        env_before = target.env_path.read_bytes()

        def untouched() -> bool:
            return (
                all((target.keystone_dir / rel).read_bytes() == data for rel, data in identity_before.items())
                and target.env_path.read_bytes() == env_before
            )

        inspected = cfg_lib.inspect_identity_archive(target, arc)
        real_install = cfg_lib._install_restored_file
        with self._archive_events(folder, untouched) as events:

            def install(src: Path, dest: Path, **kwargs: object) -> None:
                events.append((f"write {dest.name}", untouched()))
                real_install(src, dest, **kwargs)  # type: ignore[arg-type]

            with mock.patch.object(cfg_lib, "_install_restored_file", install):
                report = cfg_lib.apply_identity_restore(target, inspected)
        self.assertEqual(
            events[:4],
            [("sync file", True), ("rename", True), ("sync folder", True), ("write config.yaml", True)],
            "the copy that undoes the restore is on the disk, file and name, before the first overwrite",
        )
        self.assertEqual(len([kind for kind, _ in events if kind.startswith("write ")]), len(cfg_lib.IDENTITY_FILES))
        self.assertFalse(untouched(), "fixture: the restore did overwrite the identity afterwards")
        self.assertEqual(Path(report["rollback_path"]).parent, folder)

    def test_pre_reset_archive_is_on_the_disk_before_a_factory_reset_removes_a_file(self) -> None:
        paths = self.unit_a()
        folder = cfg_lib._identity_rollback_dir(paths)

        def all_there() -> bool:
            return all((paths.keystone_dir / rel).is_file() for rel in STATE_FILES)

        with self._archive_events(folder, all_there) as events:
            rollback = cfg_lib.factory_reset_adoption_identity(paths)
        self.assertEqual(events, [("sync file", True), ("rename", True), ("sync folder", True)])
        assert rollback is not None
        self.assertTrue(rollback.is_file())
        self.assertFalse(any((paths.keystone_dir / rel).exists() for rel in STATE_FILES), "fixture: the reset then cleared them")

    def test_factory_reset_is_refused_while_a_restore_holds_the_lock(self) -> None:
        paths = self.unit_a()
        folder = cfg_lib._identity_rollback_dir(paths)
        before = snapshot(self.root / "unit-a")
        held = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # what a running restore holds
            with self.assertRaises(ValueError) as caught:
                cfg_lib.factory_reset_adoption_identity(paths)
            self.assertEqual(str(caught.exception), "A restore is running on this unit. Nothing was changed.")
            self.assert_tree_unchanged(self.root / "unit-a", before, "no archive is written and no file is cleared")
        finally:
            os.close(held)
        self.assertTrue(lock_is_free(folder))
        self.assertIsNotNone(cfg_lib.factory_reset_adoption_identity(paths), "once the restore is done the reset runs")

    def test_factory_reset_holds_the_lock_to_its_end_and_always_releases_it(self) -> None:
        paths = self.unit_a()
        folder = cfg_lib._identity_rollback_dir(paths)
        real_create = cfg_lib.create_identity_archive
        seen: list[bool] = []

        def failing_create(unit: cfg_lib.AppliancePaths, dest: Path) -> list[str]:
            seen.append(lock_is_free(folder))
            raise OSError(28, "No space left on device")

        with mock.patch.object(cfg_lib, "create_identity_archive", failing_create):
            with self.assertRaises(OSError):
                cfg_lib.factory_reset_adoption_identity(paths)
        self.assertEqual(seen, [False], "the lock is held while the reset works")
        self.assertTrue(lock_is_free(folder), "and released when the reset raises")
        self.assertTrue(all((paths.keystone_dir / rel).is_file() for rel in STATE_FILES), "a reset that cannot save clears nothing")

        # A restore that starts while the reset is at work is refused, and the lock is still held when the files go.
        arc = self.root / "usb/a.tar.zst"
        real_create(paths, arc)
        refused: list[str] = []
        real_unlink = Path.unlink

        def create_while_a_restore_tries(unit: cfg_lib.AppliancePaths, dest: Path) -> list[str]:
            other = cfg_lib.AppliancePaths(
                keystone_dir=paths.keystone_dir, appliance_state_path=paths.appliance_state_path,
                root_prefix=paths.root_prefix, runner=FakeRunner(),
            )
            try:
                cfg_lib.apply_identity_restore(other, cfg_lib.inspect_identity_archive(other, arc))
            except ValueError as exc:
                refused.append(str(exc))
            self.assertEqual(other.runner.calls, [], "the refused restore does not stop Keystone")
            return real_create(unit, dest)

        def unlink(path: Path, missing_ok: bool = False) -> None:
            if path.parent in (paths.state_dir, paths.state_dir / "aiport"):
                seen.append(lock_is_free(folder))
            real_unlink(path, missing_ok=missing_ok)

        del seen[:]
        with mock.patch.object(cfg_lib, "create_identity_archive", create_while_a_restore_tries), \
                mock.patch.object(cfg_lib.Path, "unlink", unlink):
            rollback = cfg_lib.factory_reset_adoption_identity(paths)
        self.assertEqual(refused, ["Another restore is running on this unit. Nothing was changed."])
        self.assertEqual(seen, [False] * len(STATE_FILES), "held until the last file is cleared")
        self.assertTrue(lock_is_free(folder), "and released when the reset is done")
        assert rollback is not None
        self.assertTrue(rollback.is_file())
        self.assertFalse(any((paths.keystone_dir / rel).exists() for rel in STATE_FILES))

        # With nothing to reset there is nothing to save, and the lock is free again.
        self.assertIsNone(cfg_lib.factory_reset_adoption_identity(paths))
        self.assertTrue(lock_is_free(folder))

    def test_a_reset_that_stops_keystone_does_it_under_the_lock_and_before_a_file_goes(self) -> None:
        paths = self.unit_a()
        folder = cfg_lib._identity_rollback_dir(paths)
        seen: list[tuple[str, bool, bool]] = []

        def note(argv: list[str], _timeout: float, _stdin: str | None) -> None:
            all_there = all((paths.keystone_dir / rel).is_file() for rel in STATE_FILES)
            seen.append((" ".join(argv[:2]), lock_is_free(folder), all_there))

        paths.runner = FakeRunner(hook=note)
        rollback = cfg_lib.factory_reset_adoption_identity(paths, stop_keystone=True)
        self.assertEqual(seen, [("docker stop", False, True)], "one stop, under the lock, with every file still there")
        self.assertEqual(paths.runner.calls, [(["docker", "stop", "-t", "20", "keystone"], 60, None)], "and no start: the caller reloads")
        assert rollback is not None
        self.assertTrue(rollback.is_file())
        self.assertFalse(any((paths.keystone_dir / rel).exists() for rel in STATE_FILES))
        self.assertTrue(lock_is_free(folder))

        # Without the option nothing is run: the tty1 console stops Keystone itself.
        write_identity(paths, "A")
        paths.runner = FakeRunner()
        self.assertIsNotNone(cfg_lib.factory_reset_adoption_identity(paths))
        self.assertEqual(paths.runner.calls, [])

    def test_a_reset_changes_nothing_when_keystone_cannot_be_stopped_or_a_restore_runs(self) -> None:
        paths = self.unit_a()
        folder = cfg_lib._identity_rollback_dir(paths)
        before = snapshot(self.root / "unit-a")

        def hangs(argv: list[str], _timeout: float, _stdin: str | None) -> cfg_lib.CmdResult | None:
            return cfg_lib.CmdResult(124, "", "timed out after 15s") if argv[:2] == ["docker", "inspect"] else None

        for label, runner in (
            ("still running", FakeRunner(stop_rc=1, keystone="running")),
            ("docker gives no answer", FakeRunner(stop_rc=124, keystone="absent", hook=hangs)),
        ):
            with self.subTest(case=label):
                paths.runner = runner
                with self.assertRaises(ValueError) as caught:
                    cfg_lib.factory_reset_adoption_identity(paths, stop_keystone=True)
                self.assertEqual(
                    str(caught.exception),
                    f"Keystone could not be stopped (docker stop exit code {runner.stop_rc}). Nothing was changed.",
                )
                self.assertEqual(runner.verbs(), ["docker stop", "docker inspect"])
                self.assert_tree_unchanged(self.root / "unit-a", before, "no archive is written and no file is cleared")
                self.assertTrue(lock_is_free(folder))

        # While a restore holds the lock Keystone is not even asked to stop: the restore has stopped it, and starts it.
        paths.runner = FakeRunner()
        held = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(ValueError) as caught:
                cfg_lib.factory_reset_adoption_identity(paths, stop_keystone=True)
        finally:
            os.close(held)
        self.assertEqual(str(caught.exception), "A restore is running on this unit. Nothing was changed.")
        self.assertEqual(paths.runner.calls, [])
        self.assert_tree_unchanged(self.root / "unit-a", before, "a refused reset changes nothing")

        # No such container (docker says so), or no docker at all: there is nothing to stop, and the reset goes ahead.
        paths.runner = FakeRunner(stop_rc=1, keystone="absent")
        self.assertIsNotNone(cfg_lib.factory_reset_adoption_identity(paths, stop_keystone=True))
        self.assertEqual(paths.runner.verbs(), ["docker stop", "docker inspect"])
        self.assertFalse(any((paths.keystone_dir / rel).exists() for rel in STATE_FILES))

    def test_a_reset_that_fails_after_the_stop_starts_keystone_again(self) -> None:
        paths = self.unit_a()
        folder = cfg_lib._identity_rollback_dir(paths)

        def no_room(unit: cfg_lib.AppliancePaths, dest: Path) -> list[str]:
            raise OSError(28, "No space left on device")

        def interrupted(unit: cfg_lib.AppliancePaths, dest: Path) -> list[str]:
            raise KeyboardInterrupt

        for label, create, error, runner, verbs in (
            ("no room for the copy", no_room, OSError, FakeRunner(), ["docker stop", "docker start"]),
            ("Ctrl-C", interrupted, KeyboardInterrupt, FakeRunner(), ["docker stop", "docker start"]),
            ("nothing was stopped", no_room, OSError, FakeRunner(stop_rc=1, keystone="absent"), ["docker stop", "docker inspect"]),
        ):
            with self.subTest(case=label):
                paths.runner = runner
                with mock.patch.object(cfg_lib, "create_identity_archive", create), self.assertRaises(error):
                    cfg_lib.factory_reset_adoption_identity(paths, stop_keystone=True)
                self.assertEqual(runner.verbs(), verbs)
                self.assertTrue(all((paths.keystone_dir / rel).is_file() for rel in STATE_FILES), "a reset that cannot save clears nothing")
                self.assertTrue(lock_is_free(folder))

        # A file that cannot be removed: Keystone is started again as well, and the failure is passed on as it is.
        real_unlink = Path.unlink

        def unlink(path: Path, missing_ok: bool = False) -> None:
            if path == paths.state_dir / "device-state.json":
                raise OSError(30, "Read-only file system")
            real_unlink(path, missing_ok=missing_ok)

        paths.runner = FakeRunner()
        with mock.patch.object(cfg_lib.Path, "unlink", unlink), self.assertRaises(OSError) as caught:
            cfg_lib.factory_reset_adoption_identity(paths, stop_keystone=True)
        self.assertEqual(caught.exception.errno, 30)
        self.assertEqual(paths.runner.calls[-1], (["docker", "start", "keystone"], 60, None))
        self.assertEqual(paths.runner.verbs(), ["docker stop", "docker start"])
        self.assertTrue(lock_is_free(folder))

    def test_stopping_keystone_tells_stopped_from_nothing_to_stop_from_still_running(self) -> None:
        paths = self.unit_a()
        for runner, want in (
            (FakeRunner(), True),
            (FakeRunner(stop_rc=1, keystone="exited"), False),
            (FakeRunner(stop_rc=1, keystone="absent"), False),
            (FakeRunner(stop_rc=127, keystone="absent"), False),
        ):
            paths.runner = runner
            self.assertIs(cfg_lib.stop_keystone_container(paths), want, (runner.stop_rc, runner.keystone))
        paths.runner = None
        self.assertIs(cfg_lib.stop_keystone_container(paths), False, "a sandbox without a runner runs nothing")
        paths.runner = FakeRunner(stop_rc=1, keystone="running")
        with self.assertRaises(ValueError):
            cfg_lib.stop_keystone_container(paths)

        # Ctrl-C while it stops: the stop is allowed to finish, Keystone is started again, and the interrupt goes on.
        calls: list[list[str]] = []

        def interrupted_once(argv: list[str], _timeout: float, _stdin: str | None) -> None:
            calls.append(list(argv))
            if len(calls) == 1:
                raise KeyboardInterrupt

        paths.runner = FakeRunner(hook=interrupted_once)
        with self.assertRaises(KeyboardInterrupt):
            cfg_lib.stop_keystone_container(paths)
        self.assertEqual([call[:2] for call in calls], [["docker", "stop"], ["docker", "stop"], ["docker", "start"]])


class RunnerTests(SandboxCase):
    def test_sandbox_runs_nothing_without_a_runner(self) -> None:
        paths = make_unit(self.root)
        marker = self.root / "must-not-exist"
        result = cfg_lib._run(paths, ["touch", str(marker)], 5)
        self.assertEqual(result, cfg_lib.CmdResult(127, "", "sandbox: command not run"))
        self.assertFalse(marker.exists())
        self.assertEqual((result.rc, result.out, result.err), (127, "", "sandbox: command not run"))

    def _no_process(self, *args: object, **kwargs: object) -> None:
        raise AssertionError(f"a command was started: {args[:1]}")

    def test_sandboxed_root_prefix_runs_nothing_even_as_root(self) -> None:
        paths = make_unit(self.root)
        self.assertNotEqual(paths.root_prefix, Path("/"))
        with mock.patch.object(cfg_lib.os, "geteuid", return_value=0), \
                mock.patch.object(cfg_lib.subprocess, "run", self._no_process), \
                mock.patch.object(cfg_lib.subprocess, "Popen", self._no_process):
            result = cfg_lib._run(paths, ["docker", "stop", "-t", "20", "keystone"], 5)
        self.assertEqual(result, cfg_lib.CmdResult(127, "", "sandbox: command not run"))

    def test_unprivileged_user_on_a_real_root_runs_nothing(self) -> None:
        paths = cfg_lib.AppliancePaths(keystone_dir=self.root / "k", appliance_state_path=self.root / "e/appliance.json")
        self.assertEqual(paths.root_prefix, Path("/"))
        with mock.patch.object(cfg_lib.os, "geteuid", return_value=1000), \
                mock.patch.object(cfg_lib.subprocess, "run", self._no_process), \
                mock.patch.object(cfg_lib.subprocess, "Popen", self._no_process):
            result = cfg_lib._run(paths, ["systemctl", "reload", "keystone.service"], 5)
        self.assertEqual(result, cfg_lib.CmdResult(127, "", "sandbox: command not run"))

    def test_real_branch_passes_results_through_and_maps_timeout_and_missing_tool(self) -> None:
        # As root on a real root _run starts the command. Only this interpreter is started here, never a system tool.
        paths = cfg_lib.AppliancePaths(keystone_dir=self.root / "k", appliance_state_path=self.root / "e/appliance.json")
        py = [sys.executable, "-B", "-c"]
        with mock.patch.object(cfg_lib.os, "geteuid", return_value=0):
            echo = cfg_lib._run(paths, [*py, "import sys; sys.stdout.write(sys.stdin.read()); sys.stderr.write('E'); sys.exit(3)"], 30, "SQL;\n")
            self.assertEqual(echo, cfg_lib.CmdResult(3, "SQL;\n", "E"))
            # Without SQL the command reads end-of-file, never what this process has on its own standard input.
            typed = self.root / "typed-on-the-terminal"
            typed.write_text("TYPED", encoding="utf-8")
            try:
                own_stdin: int | None = os.dup(0)
            except OSError:
                own_stdin = None
            try:
                with typed.open("rb") as fh:
                    os.dup2(fh.fileno(), 0)
                    no_stdin = cfg_lib._run(paths, [*py, "import sys; print(repr(sys.stdin.read()))"], 30)
            finally:
                if own_stdin is None:
                    os.close(0)
                else:
                    os.dup2(own_stdin, 0)
                    os.close(own_stdin)
            self.assertEqual(no_stdin, cfg_lib.CmdResult(0, "''\n", ""))
            odd = cfg_lib._run(paths, [*py, "import sys; sys.stdout.buffer.write(b'ok\\xff\\n')"], 30)
            self.assertEqual((odd.rc, odd.out), (0, "ok\ufffd\n"), "bytes that are not text cannot raise")
            started = time.monotonic()
            slow = cfg_lib._run(paths, [*py, "import time; time.sleep(60)"], 0.3)
            self.assertEqual((slow.rc, slow.out), (124, ""))
            self.assertIn("timed out", slow.err)
            self.assertLess(time.monotonic() - started, 30)
            missing = cfg_lib._run(paths, [str(self.root / "no-such-tool")], 5)
            self.assertEqual((missing.rc, missing.out), (127, ""))
            self.assertTrue(missing.err)

    def test_runner_receives_argv_timeout_and_stdin(self) -> None:
        paths = make_unit(self.root)
        paths.runner = FakeRunner(unit_active=True)
        self.assertEqual(cfg_lib._run(paths, ["systemctl", "is-active", "x"], 7, "in").rc, 0)
        self.assertEqual(paths.runner.calls, [(["systemctl", "is-active", "x"], 7, "in")])
        self.assertIsNone(cfg_lib.AppliancePaths().runner)
        self.assertEqual([f for f in cfg_lib.AppliancePaths.__dataclass_fields__], ["keystone_dir", "appliance_state_path", "root_prefix", "runner"])

    def test_reload_keystone_service(self) -> None:
        paths = make_unit(self.root)
        paths.runner = FakeRunner(unit_active=False)
        self.assertEqual(cfg_lib.reload_keystone_service(paths), ("inactive", "Start or reload keystone.service to finish."))
        self.assertEqual(paths.runner.verbs(), ["systemctl is-active"])

        paths.runner = FakeRunner(unit_active=True)
        self.assertEqual(cfg_lib.reload_keystone_service(paths)[0], "reloaded")
        self.assertEqual([argv for argv, _, _ in paths.runner.calls][-1], ["systemctl", "reload", "keystone.service"])

        paths.runner = FakeRunner(unit_active=True, reload_rc=1)
        self.assertEqual(cfg_lib.reload_keystone_service(paths)[0], "failed")
        paths.runner = None
        self.assertEqual(cfg_lib.reload_keystone_service(paths)[0], "inactive")


@unittest.skipIf(os.geteuid() == 0, "as root the CLI would run docker and systemctl for real")
class CliTests(SandboxCase):
    STUBBED = ("docker", "systemctl", "sudo", "pkexec", "mount", "umount")

    def setUp(self) -> None:
        super().setUp()
        # These tests run the CLI on the real root prefix, where only the checks inside _run stand between it and
        # docker and systemctl. Stand-ins first in PATH make sure of it, and record anything that gets that far.
        self.stub_dir = self.root / "stub-bin"
        self.stub_dir.mkdir()
        self.stub_log = self.root / "stub-calls.log"
        for tool in self.STUBBED:
            stub = self.stub_dir / tool
            stub.write_text(f"#!/bin/sh\necho \"{tool} $*\" >> '{self.stub_log}'\nexit 97\n", encoding="utf-8")
            stub.chmod(0o755)

    def _ctl(self, paths: cfg_lib.AppliancePaths, *args: str) -> subprocess.CompletedProcess[str]:
        res = subprocess.run(
            [
                sys.executable, "-B", str(BIN_DIR / "keystone-config-ctl.py"),
                "--keystone-dir", str(paths.keystone_dir),
                "--state-json", str(paths.appliance_state_path),
                *args,
            ],
            capture_output=True,
            text=True,
            timeout=120,
            env=dict(os.environ, PATH=f"{self.stub_dir}{os.pathsep}{os.environ.get('PATH', '')}"),
        )
        started = self.stub_log.read_text(encoding="utf-8") if self.stub_log.exists() else ""
        self.assertEqual(started, "", "an unprivileged CLI run must not start docker, systemctl or sudo")
        return res

    def test_reconcile_always_exits_zero(self) -> None:
        paths = make_unit(self.root)
        init_pgdata(paths)
        before = snapshot(self.root)
        res = self._ctl(paths, "reconcile")
        self.assertEqual((res.returncode, res.stdout.strip()), (0, "reconcile needs root and docker; nothing was changed"), res.stderr)

        res = self._ctl(paths, "reconcile", "--if-pending", "--wait", "not-a-number", "--json")
        self.assertEqual(res.returncode, 0, res.stderr)
        doc = json.loads(res.stdout)
        self.assertEqual(set(doc["checks"]), {"protect_access", "db_admin"})
        self.assertFalse(doc["ran"])
        self.assert_tree_unchanged(self.root, before, "an unprivileged reconcile changes nothing")

        gone = bare_unit(self.root)
        self.assertEqual(self._ctl(gone, "reconcile").returncode, 0)

    def test_restore_prints_the_report_and_says_how_to_finish(self) -> None:
        source = self.unit_a()
        target = self.unit_b()
        arc = self.root / "a.tar.zst"
        self.assertEqual(self._ctl(source, "backup", str(arc)).returncode, 0)

        res = self._ctl(target, "restore", str(arc))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Restored files: config.yaml, state/device.crt", res.stdout)
        self.assertIn("Protect console: 192.168.10.1 (was 192.168.99.1)", res.stdout)
        self.assertIn(f"Kept from this unit: {', '.join(sorted(host_values('B')))}", res.stdout)
        self.assertIn("Rollback copy of the previous identity:", res.stdout)
        self.assertEqual(res.stdout.strip().splitlines()[-1], "Start or reload keystone.service to finish.")
        for secret in ("A-protect-api-key_123", "sk-A-vision.key+/=", host_values("B")[PG_KEY]):
            self.assertNotIn(secret, res.stdout + res.stderr)
        self.assertEqual(cfg_lib.read_env_map(target.env_path)[PG_KEY], host_values("B")[PG_KEY])
        self.assertEqual((target.state_dir / "device.key").read_text(encoding="utf-8"), "A:state/device.key\n")

    def test_restore_replaces_a_value_no_copy_can_hold_only_with_yes(self) -> None:
        source = self.unit_a()
        target = self.unit_b()
        odd = "sk-live!key#1"
        cfg_lib.update_env_file(target.env_path, {"KEYSTONE_VISION_API_KEY": odd})
        arc = self.root / "a.tar.zst"
        self.assertEqual(self._ctl(source, "backup", str(arc)).returncode, 0)
        before = snapshot(self.root / "unit-b")
        res = self._ctl(target, "restore", str(arc))
        self.assertEqual((res.returncode, res.stdout), (1, ""))
        self.assertEqual(
            res.stderr,
            "Restore refused, nothing was changed: the rollback copy cannot keep this unit's KEYSTONE_VISION_API_KEY, so "
            "restoring replaces it for good. Note it down from .env, then run the same command with --yes.\n",
        )
        self.assertNotIn(odd, res.stderr)
        self.assert_tree_unchanged(self.root / "unit-b", before, "refused: nothing replaced, no private copy left behind")

        res = self._ctl(target, "restore", str(arc), "--yes")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(
            cfg_lib.read_env_map(target.env_path)["KEYSTONE_VISION_API_KEY"], A_PORTABLE["KEYSTONE_VISION_API_KEY"]
        )
        self.assertIn("cannot be kept in the rollback copy", res.stdout, "the report still names it")

    def test_the_refusal_names_every_value_no_copy_can_hold(self) -> None:
        source = self.unit_a()
        target = self.unit_b()
        cfg_lib.update_env_file(
            target.env_path, {"KEYSTONE_VISION_API_KEY": "sk-live!key#1", "KEYSTONE_CONTROLLER_API_KEY": "protect key#2"}
        )
        arc = self.root / "a.tar.zst"
        self.assertEqual(self._ctl(source, "backup", str(arc)).returncode, 0)
        before = snapshot(self.root / "unit-b")
        res = self._ctl(target, "restore", str(arc))
        self.assertEqual((res.returncode, res.stdout), (1, ""))
        self.assertIn(
            "cannot keep this unit's KEYSTONE_CONTROLLER_API_KEY, KEYSTONE_VISION_API_KEY, so restoring replaces it for good",
            res.stderr,
        )
        self.assert_tree_unchanged(self.root / "unit-b", before, "refused: nothing replaced, no private copy left behind")

    def test_backup_says_on_stderr_what_it_left_out(self) -> None:
        source = self.unit_a()
        res = self._ctl(source, "backup", str(self.root / "plain.tar.zst"))
        self.assertEqual((res.returncode, res.stderr), (0, ""), "nothing left out, nothing to warn about")
        self.assertRegex(res.stdout, r"^Backed up 15 files to ")  # 13 identity files, the settings, the manifest

        odd = "sk-live!key#1"
        cfg_lib.update_env_file(source.env_path, {"KEYSTONE_VISION_API_KEY": odd})
        real_config = self.root / "config-kept-elsewhere.yaml"
        shutil.move(str(source.config_path), real_config)
        source.config_path.symlink_to(real_config)
        arc = self.root / "partial.tar.zst"
        res = self._ctl(source, "backup", str(arc))
        self.assertEqual(res.returncode, 0, "a backup that leaves something out is still a backup: the exit status stays 0")
        self.assertEqual(res.stdout, f"Backed up 14 files to {arc}\n")
        self.assertEqual(
            res.stderr.splitlines(),
            [
                "Warning: The backup does not hold KEYSTONE_VISION_API_KEY: its value cannot be stored in a backup. "
                "Note it down separately.",
                "Warning: The backup does not hold config.yaml: it is a symbolic link or not a regular file.",
            ],
        )
        self.assertEqual(res.stderr.splitlines(), [f"Warning: {line}" for line in cfg_lib.identity_backup_warnings(source)])
        self.assertNotIn(odd, res.stdout + res.stderr)
        self.assertTrue(arc.is_file())

        # A backup that fails says nothing about what it would have left out.
        res = self._ctl(bare_unit(self.root), "backup", str(self.root / "none.tar.zst"))
        self.assertNotEqual(res.returncode, 0)
        self.assertNotIn("Warning:", res.stderr)

    def test_reset_adoption_waits_for_no_restore_and_says_so_in_one_line(self) -> None:
        paths = self.unit_a()
        folder = cfg_lib._identity_rollback_dir(paths)
        before = snapshot(self.root / "unit-a")
        held = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # what a restore running in another process holds
            res = self._ctl(paths, "reset-adoption")
        finally:
            os.close(held)
        self.assertEqual((res.returncode, res.stdout), (1, ""))
        self.assertEqual(res.stderr, "A restore is running on this unit. Nothing was changed.\n", "one line, no traceback")
        self.assert_tree_unchanged(self.root / "unit-a", before, "a refused reset changes nothing")

        res = self._ctl(paths, "reset-adoption")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Protect adoption reset complete (rollback archive: ", res.stdout)
        # ... and then what the reload said; here, where nothing can be run, that the unit is not active.
        self.assertEqual(res.stdout.splitlines()[1:], ["Start or reload keystone.service to finish."])
        self.assertFalse(any((paths.keystone_dir / rel).exists() for rel in STATE_FILES))

    def test_a_command_on_an_install_directory_that_is_not_there_is_refused(self) -> None:
        # A unit installed with --install-dir: without --keystone-dir a command looks at the default directory.
        bare = bare_unit(self.root)
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        refusal = f"{bare.keystone_dir} does not exist. Name the install directory with --keystone-dir.\n"
        for args in (
            ("show",), ("set", "detect_fps=3.0"), ("restore", str(arc)), ("restore", str(arc), "--yes"), ("reset-adoption",),
            ("backup", str(self.root / "b.tar.zst")),
        ):
            with self.subTest(command=" ".join(args[:1])):
                res = self._ctl(bare, *args)
                self.assertEqual((res.returncode, res.stdout, res.stderr), (1, "", refusal))
                self.assertEqual(sorted(p.name for p in (self.root / "bare").iterdir()), ["opt", "rootfs"], "nothing is built there")
                self.assertEqual(list((self.root / "bare/opt").iterdir()), [])
        # A plain file under that name is no install directory either.
        bare.keystone_dir.write_text("", encoding="utf-8")
        res = self._ctl(bare, "show")
        self.assertEqual((res.returncode, res.stdout, res.stderr), (1, "", refusal))
        bare.keystone_dir.unlink()
        # What does not act on an installation, or makes one, is not held up: reconcile must not fail keystone.service.
        res = self._ctl(bare, "reconcile")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("does not exist", res.stdout + res.stderr)
        res = self._ctl(bare, "pin", "--set", "2580")
        self.assertNotIn("does not exist", res.stdout + res.stderr)
        self.assertNotIn("does not exist", self._ctl(bare, "init").stderr)
        shutil.rmtree(bare.keystone_dir)  # init has made one

    def test_restore_of_a_hostile_archive_is_refused(self) -> None:
        target = self.unit_b()
        before = snapshot(self.root / "unit-b")
        arc = craft_archive(self.root / "bad.tar.zst", with_manifest({**good_entries(), ".env": b"X=1\n"}))
        res = self._ctl(target, "restore", str(arc))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Restore refused, nothing was changed", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assert_tree_unchanged(self.root / "unit-b", before, "a refused restore changes nothing")


class CliInProcessTests(SandboxCase):
    """The CLI's main() run in this process, with its AppliancePaths sandboxed and given a fake runner."""

    def _load_ctl(self) -> object:
        saved_path = list(sys.path)
        try:
            spec = importlib.util.spec_from_file_location("keystone_config_ctl_under_test", BIN_DIR / "keystone-config-ctl.py")
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            with mock.patch.object(sys, "dont_write_bytecode", True):
                spec.loader.exec_module(module)
        finally:
            sys.path[:] = saved_path
        self.assertIs(module.reconcile_appliance, cfg_lib.reconcile_appliance, "the CLI must use the library under test")
        return module

    def _main(self, ctl: object, runner: object, *args: str) -> tuple[int, str]:
        def sandboxed_paths() -> cfg_lib.AppliancePaths:
            return cfg_lib.AppliancePaths(root_prefix=self.root / "rootfs", runner=runner)

        out = io.StringIO()
        with mock.patch.object(ctl, "AppliancePaths", sandboxed_paths), mock.patch.object(sys, "argv", ["keystone-config-ctl", *args]):
            with contextlib.redirect_stdout(out):
                code = ctl.main()  # type: ignore[attr-defined]
        return code, out.getvalue()

    def test_the_network_commands_do_not_wait_for_the_install_directory(self) -> None:
        # The network's records lie beside appliance.json: the way back from a bad change does not wait for the directory.
        ctl = self._load_ctl()
        bare = bare_unit(self.root)
        where = ("--keystone-dir", str(bare.keystone_dir), "--state-json", str(bare.appliance_state_path))
        for command, status in (("net-status", 0), ("net-revert", 1)):
            with self.subTest(command=command), contextlib.redirect_stderr(io.StringIO()):
                try:
                    code, text = self._main(ctl, None, *where, command)  # a sandboxed root and no runner: nothing is run
                except SystemExit as exc:
                    self.fail(f"{command} ended with: {exc.code}")
                self.assertEqual(code, status, text)
                self.assertNotIn("does not exist", text)
                self.assertFalse(bare.keystone_dir.exists(), f"{command} builds no install directory")

    def test_restore_exit_code_follows_the_reload(self) -> None:
        ctl = self._load_ctl()
        arc = self.root / "a.tar.zst"
        cfg_lib.create_identity_archive(self.unit_a(), arc)
        for label, runner, want_code, last_line in (
            ("reloaded", FakeRunner(unit_active=True), 0, "keystone.service reloaded: database checked, Keystone recreated."),
            ("reload failed", FakeRunner(unit_active=True, reload_rc=1), 1, "keystone.service did not reload. Check: journalctl -u keystone"),
            ("still reloading", FakeRunner(unit_active=True, reload_rc=124), 1, "keystone.service is still reloading. Check: systemctl status keystone.service"),
            ("unit not running", FakeRunner(unit_active=False), 0, "Start or reload keystone.service to finish."),
        ):
            with self.subTest(case=label):
                shutil.rmtree(self.root / "unit-b", ignore_errors=True)
                target = self.unit_b()
                code, text = self._main(
                    ctl, runner, "--keystone-dir", str(target.keystone_dir), "--state-json", str(target.appliance_state_path),
                    "restore", str(arc),
                )
                self.assertEqual(code, want_code, text)
                self.assertEqual(text.strip().splitlines()[-1], last_line)
                self.assertIn("Restored files: config.yaml, state/device.crt", text)
                self.assertEqual(runner.verbs()[:2], ["docker stop", "systemctl is-active"])
                self.assertEqual("systemctl reload" in runner.verbs(), runner.unit_active)
                self.assertEqual((target.state_dir / "device.key").read_text(encoding="utf-8"), "A:state/device.key\n")

    def test_reset_adoption_stops_keystone_first_and_its_exit_code_follows_the_reload(self) -> None:
        ctl = self._load_ctl()
        for label, runner, want_code, last_line in (
            ("reloaded", FakeRunner(unit_active=True), 0, "keystone.service reloaded: database checked, Keystone recreated."),
            ("reload failed", FakeRunner(unit_active=True, reload_rc=1), 1, "keystone.service did not reload. Check: journalctl -u keystone"),
            ("still reloading", FakeRunner(unit_active=True, reload_rc=124), 1, "keystone.service is still reloading. Check: systemctl status keystone.service"),
            ("unit not running", FakeRunner(unit_active=False), 0, "Start or reload keystone.service to finish."),
        ):
            with self.subTest(case=label):
                shutil.rmtree(self.root / "unit-a", ignore_errors=True)
                paths = self.unit_a()
                code, text = self._main(
                    ctl, runner, "--keystone-dir", str(paths.keystone_dir), "--state-json", str(paths.appliance_state_path),
                    "reset-adoption",
                )
                self.assertEqual(code, want_code, text)
                lines = text.splitlines()
                self.assertRegex(
                    lines[0], r"^Protect adoption reset complete \(rollback archive: \S+/identity-rollback/pre-reset-identity-\d{8}-\d{6}\.tar\.zst\)$"
                )
                self.assertEqual(lines[1:], [last_line])
                # Stopped before a file goes, never started by hand, and reloaded when the unit is active.
                self.assertEqual(runner.verbs()[:2], ["docker stop", "systemctl is-active"])
                self.assertEqual(runner.verbs()[2:], ["systemctl reload"] if runner.unit_active else [])
                self.assertFalse(any((paths.keystone_dir / rel).exists() for rel in STATE_FILES))

    def test_reset_adoption_that_cannot_go_ahead_says_so_on_one_line_and_reloads_nothing(self) -> None:
        ctl = self._load_ctl()
        paths = self.unit_a()
        folder = cfg_lib._identity_rollback_dir(paths)
        before = snapshot(self.root / "unit-a")
        args = ("--keystone-dir", str(paths.keystone_dir), "--state-json", str(paths.appliance_state_path), "reset-adoption")

        runner = FakeRunner(stop_rc=1, keystone="running", unit_active=True)
        with self.assertRaises(SystemExit) as stopped:
            self._main(ctl, runner, *args)
        self.assertEqual(stopped.exception.code, "Keystone could not be stopped (docker stop exit code 1). Nothing was changed.")
        self.assertEqual(runner.verbs(), ["docker stop", "docker inspect"], "no reload: Keystone runs on as it was")
        self.assert_tree_unchanged(self.root / "unit-a", before, "a refused reset changes nothing")

        def no_room(unit: cfg_lib.AppliancePaths, dest: Path) -> list[str]:
            raise OSError(28, "No space left\non device")

        runner = FakeRunner(unit_active=True)
        with mock.patch.object(cfg_lib, "create_identity_archive", no_room), self.assertRaises(SystemExit) as failed:
            self._main(ctl, runner, *args)
        self.assertEqual(failed.exception.code, "Protect adoption reset failed: [Errno 28] No space left on device")
        self.assertEqual(runner.verbs(), ["docker stop", "docker start"], "Keystone runs again with its identity; nothing to reload")
        self.assert_tree_unchanged(self.root / "unit-a", before, "a reset that cannot save its copy changes nothing")

        runner = FakeRunner(unit_active=True)
        held = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)  # what a running restore holds
            with self.assertRaises(SystemExit) as refused:
                self._main(ctl, runner, *args)
        finally:
            os.close(held)
        self.assertEqual(refused.exception.code, "A restore is running on this unit. Nothing was changed.")
        self.assertEqual(runner.calls, [], "the restore has Keystone stopped and starts it itself")
        self.assert_tree_unchanged(self.root / "unit-a", before, "a refused reset changes nothing")

    def test_reconcile_wait_is_clamped_and_the_command_always_exits_zero(self) -> None:
        ctl = self._load_ctl()
        paths = make_unit(self.root)
        where = ("--keystone-dir", str(paths.keystone_dir), "--state-json", str(paths.appliance_state_path))
        settled = {"updated": "", "ran": True, "checks": {name: {"state": "ok", "message": "fine"} for name in cfg_lib.RECONCILE_CHECKS}}
        for given, want in (
            (["--wait", "99999"], 600.0), (["--wait=-5"], 0.0), (["--wait", "12.5"], 12.5), (["--wait", "soon"], 60.0),
            (["--wait", "inf"], 600.0), (["--wait", "nan"], 0.0), ([], 60.0),
        ):
            with self.subTest(wait=given):
                seen = mock.Mock(return_value=settled)
                with mock.patch.object(ctl, "reconcile_appliance", seen):
                    code, _ = self._main(ctl, FakeRunner(), *where, "reconcile", *given)
                self.assertEqual(code, 0)
                self.assertEqual(seen.call_args.kwargs["wait_seconds"], want)
                self.assertIs(seen.call_args.kwargs["only_if_pending"], False)

        with mock.patch.object(ctl, "reconcile_appliance", mock.Mock(side_effect=RuntimeError("library broke"))):
            code, text = self._main(ctl, FakeRunner(), *where, "reconcile", "--if-pending")
        self.assertEqual((code, text.strip()), (0, "reconcile: stopped: library broke"))

    def test_if_pending_is_passed_on_to_the_library(self) -> None:
        ctl = self._load_ctl()
        paths = make_unit(self.root)
        where = ("--keystone-dir", str(paths.keystone_dir), "--state-json", str(paths.appliance_state_path))
        settled = {"updated": "", "ran": False, "checks": {name: {"state": "ok", "message": "fine"} for name in cfg_lib.RECONCILE_CHECKS}}
        seen = mock.Mock(return_value=settled)
        with mock.patch.object(ctl, "reconcile_appliance", seen):
            code, text = self._main(ctl, FakeRunner(), *where, "reconcile", "--if-pending")
        self.assertEqual((code, text.strip()), (0, "reconcile: nothing pending"))
        self.assertIs(seen.call_args.kwargs["only_if_pending"], True)

        # The whole way: a unit that is settled is left alone by --if-pending, and checked again without it.
        init_pgdata(paths)
        verifier = cfg_lib._scram_build_verifier(cfg_lib.read_env_map(paths.env_path)[PG_KEY])
        first = FakeRunner(verifier)
        code, text = self._main(ctl, first, *where, "reconcile", "--wait", "0")
        self.assertEqual(code, 0)
        self.assertIn("reconcile: db_admin: ok: Database key matches this unit.", text)
        self.assertTrue(first.calls)
        quiet = FakeRunner(verifier)
        code, text = self._main(ctl, quiet, *where, "reconcile", "--wait", "0", "--if-pending")
        self.assertEqual((code, text.strip()), (0, "reconcile: nothing pending"))
        self.assertEqual(quiet.calls, [], "nothing pending: the database is not asked")
        again = FakeRunner(verifier)
        self._main(ctl, again, *where, "reconcile", "--wait", "0")
        self.assertTrue(again.calls, "without --if-pending the check runs every time")

    def test_reconcile_prints_the_reload_hint_only_after_a_repaired_key(self) -> None:
        ctl = self._load_ctl()
        paths = make_unit(self.root)
        init_pgdata(paths)
        where = ("--keystone-dir", str(paths.keystone_dir), "--state-json", str(paths.appliance_state_path))
        hint = (
            "If you changed .env by hand, reload now (tty1: Reload All Models, or "
            "systemctl reload keystone.service) so Keystone starts with the new key."
        )
        runner = FakeRunner(cfg_lib._scram_build_verifier("the-key-of-another-unit"))
        code, text = self._main(ctl, runner, *where, "reconcile", "--wait", "0")
        self.assertEqual(code, 0)
        self.assertEqual(len(runner.alters()), 1)
        lines = text.strip().splitlines()
        self.assertIn("reconcile: db_admin: repaired: " + cfg_lib._MSG_DB_REPAIRED, lines)
        self.assertEqual(lines[-1], hint, "Keystone still runs with the old key until it is recreated")

        matching = FakeRunner(runner.verifier)
        code, text = self._main(ctl, matching, *where, "reconcile", "--wait", "0")
        self.assertEqual(code, 0)
        self.assertIn("reconcile: db_admin: ok: Database key matches this unit.", text)
        self.assertNotIn("reload now", text, "no hint when nothing was repaired")


class UnitFileTests(unittest.TestCase):
    UNIT = FILES_ROOT / "systemd/keystone.service"
    CHAIN = (
        "/usr/bin/docker compose --project-directory /opt/keystone -f /opt/keystone/docker-compose.yml "
        "-f /opt/keystone/docker-compose.cuda.yml -f /opt/keystone/docker-compose.ollama.yml "
        "-f /opt/keystone/docker-compose.whisper.yml"
    )
    CTL = "/usr/bin/python3 /usr/local/bin/keystone-config-ctl"

    def _values(self, key: str) -> list[str]:
        prefix = f"{key}="
        return [ln[len(prefix):] for ln in self.UNIT.read_text(encoding="utf-8").splitlines() if ln.startswith(prefix)]

    def test_exec_lines_order_and_dash_prefixes(self) -> None:
        self.assertEqual(self._values("Type"), ["oneshot"], "several ExecStart lines need Type=oneshot")
        self.assertEqual(self._values("Environment"), ["KEYSTONE_DIR=/opt/keystone"], "keystone-config-ctl finds its directory here")
        self.assertEqual(self._values("ExecStartPre"), ["/usr/bin/python3 /usr/local/bin/keystone-gpu-autoconfig"])
        self.assertEqual(
            self._values("ExecStart"),
            [
                f"-{self.CHAIN} up -d postgres",
                f"-{self.CTL} reconcile",
                f"{self.CHAIN} up -d",
            ],
        )
        self.assertEqual(
            self._values("ExecStartPost"),
            [
                f"-{self.CTL} reconcile --if-pending",
                "-/usr/bin/python3 /usr/local/bin/keystone-vram-warmup --keystone-dir /opt/keystone",
            ],
        )
        self.assertEqual(
            self._values("ExecReload"),
            [
                "/usr/bin/python3 /usr/local/bin/keystone-gpu-autoconfig",
                f"-{self.CHAIN} up -d postgres",
                f"-{self.CTL} reconcile",
                f"{self.CHAIN} up -d --force-recreate keystone ollama whisper",
                "-/usr/bin/python3 /usr/local/bin/keystone-vram-warmup --keystone-dir /opt/keystone",
            ],
        )
        self.assertEqual(self._values("ExecStop"), [f"{self.CHAIN} stop"])
        text = self.UNIT.read_text(encoding="utf-8")
        self.assertNotIn("--wait", text, "an older Compose plugin has no `up --wait`")
        for line in text.splitlines():
            if "docker compose" in line:
                self.assertIn(self.CHAIN, line, "every compose line keeps the whole -f chain")

    def test_systemd_accepts_the_unit(self) -> None:
        analyze = shutil.which("systemd-analyze")
        if not analyze:
            self.skipTest("systemd-analyze is not installed")
        with tempfile.TemporaryDirectory() as td:
            good_dir, control_dir = Path(td) / "good", Path(td) / "control"
            good_dir.mkdir()
            control_dir.mkdir()
            text = self.UNIT.read_text(encoding="utf-8")
            (good_dir / "keystone.service").write_text(text, encoding="utf-8")
            (good_dir / "keystone.service").chmod(0o644)
            (control_dir / "keystone.service").write_text(text.replace("Type=oneshot", "Type=simple"), encoding="utf-8")
            (control_dir / "keystone.service").chmod(0o644)

            def verify(unit_dir: Path) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [analyze, "verify", str(unit_dir / "keystone.service")], capture_output=True, text=True, timeout=60
                )

            control = verify(control_dir)
            if "more than one ExecStart" not in control.stdout + control.stderr:
                self.skipTest("systemd-analyze verify does not check unit files here")
            res = verify(good_dir)
            output = res.stdout + res.stderr
            self.assertNotIn("more than one ExecStart", output)
            self.assertNotIn(str(good_dir), output, "no complaint may point at a line of the unit file")
            self.assertNotIn("bad unit file setting", output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
