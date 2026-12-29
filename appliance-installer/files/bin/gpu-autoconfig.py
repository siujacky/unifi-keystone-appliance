#!/usr/bin/env python3
"""Parameterized NVIDIA GPU topology & CDI configurator for the Keystone AI Appliance.

Supports any 1-GPU, 2-GPU, or N-GPU NVIDIA machine (both nvdriver/nvidia_rs and stock nvidia-open):
  1. Refreshes /var/run/cdi/nvidia.yaml and runs /usr/local/sbin/nvdriver-cdi-patch when nvidia_rs is active.
  2. Respects KEYSTONE_GPU_PIN_MODE=manual when an operator pins specific GPUs in tty1 [Configure -> GPUs].
  3. In automatic mode (KEYSTONE_GPU_PIN_MODE=auto, default):
     - Dual/Multi-GPU: largest-VRAM GPU (tie-broken by widest PCIe link) runs Ollama VLM + Whisper Large-v3 FP16;
       secondary dedicated GPU runs Keystone NVDEC + 12 real-time ONNX camera/audio pipelines.
       Automatically unlocks vision.provider: ollama (qwen3.5:9b) once on first >=11 GB second GPU boot.
     - Single-GPU: pins Keystone, Whisper, and Ollama to the installed GPU UUID (auto-selecting float16 on >=11 GB
       cards or int8_float16 with 300s idle unload on 8 GB cards).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import socket
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any


def get_keystone_dir(cli_dir: str = "") -> Path:
    if cli_dir:
        return Path(cli_dir).resolve()
    return Path(os.environ.get("KEYSTONE_DIR", "/opt/keystone")).resolve()


def refresh_cdi(dry_run: bool = False) -> None:
    if dry_run:
        return
    cdi_dir = Path("/var/run/cdi")
    try:
        cdi_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        return
    cdi_file = cdi_dir / "nvidia.yaml"
    subprocess.run(
        ["/usr/bin/nvidia-ctk", "cdi", "generate", f"--output={cdi_file}"],
        check=False,
    )
    patch_bin = Path("/usr/local/sbin/nvdriver-cdi-patch")
    if patch_bin.is_file() and Path("/sys/module/nvidia_rs").exists():
        subprocess.run([str(patch_bin), str(cdi_file)], check=False)


def query_installed_gpus() -> list[dict[str, Any]]:
    fields = "index,name,uuid,memory.total,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
    try:
        res = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus: list[dict[str, Any]] = []
    if res.returncode != 0:
        return gpus
    for line in res.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        try:
            vram_mib = float(parts[3])
        except ValueError:
            vram_mib = 0.0
        try:
            w_cur = int(parts[7])
        except ValueError:
            w_cur = 0
        try:
            w_max = int(parts[8])
        except ValueError:
            w_max = 0
        gpus.append(
            {
                "index": int(parts[0]) if parts[0].isdigit() else 0,
                "name": parts[1],
                "uuid": parts[2],
                "vram_mib": vram_mib,
                "bus_id": parts[4],
                "gen_cur": parts[5],
                "gen_max": parts[6],
                "width_cur": w_cur,
                "width_max": w_max,
            }
        )
    return gpus


def read_env_map(env_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not env_path.is_file():
        return out
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, _, v = stripped.partition("=")
        val = v.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]  # as the settings library and Compose read it
        out[k.strip()] = val
    return out


def detect_lan_ip_toward(target_host: str) -> str:
    if not target_host:
        return ""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((target_host, 7442))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return ""


def advertise_updates(cur_env: dict[str, str]) -> dict[str, str]:
    """The advertise address follows the LAN address as long as this script chose it (flag 1) or it is empty.

    Any other address was typed by the operator and stays. Nothing detected (network not up yet) changes nothing."""
    if cur_env.get("KEYSTONE_DEVICE_ADVERTISE_IP") and cur_env.get("KEYSTONE_DEVICE_ADVERTISE_IP_AUTO") != "1":
        return {}
    env_updates: dict[str, str] = {}
    lan_ip = detect_lan_ip_toward(cur_env.get("KEYSTONE_CONTROLLER_IP", ""))
    if lan_ip:
        env_updates = {"KEYSTONE_DEVICE_ADVERTISE_IP": lan_ip, "KEYSTONE_DEVICE_ADVERTISE_IP_AUTO": "1"}
    return env_updates


def update_env_vars(env_path: Path, updates: dict[str, str]) -> None:
    if not env_path.is_file():
        env_path.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        st = None
    else:
        st = env_path.stat()
        lines = env_path.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        key, _, _ = stripped.partition("=")
        k = key.strip()
        if k in remaining:
            new_lines.append(f"{k}={remaining.pop(k)}")
        else:
            new_lines.append(line)
    for k, v in remaining.items():
        new_lines.append(f"{k}={v}")

    content = "\n".join(new_lines) + "\n"
    with NamedTemporaryFile("w", dir=env_path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(content)
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = Path(tmp.name)
    if st is not None:
        try:
            os.chown(tmp_path, st.st_uid, st.st_gid)
        except PermissionError:
            pass
        os.chmod(tmp_path, st.st_mode & 0o777)
    else:
        os.chmod(tmp_path, 0o600)
    tmp_path.replace(env_path)


def maybe_auto_enable_vision(
    config_path: Path,
    state_dir: Path,
    ollama_gpu: dict[str, Any],
    *,
    is_dedicated_gpu: bool,
) -> bool:
    """One-time automatic unlock of Ollama captions when a >=11GB dedicated (or >=15GB solo) GPU is detected."""
    min_vram = 11_000 if is_dedicated_gpu else 15_000
    if ollama_gpu["vram_mib"] < min_vram or not config_path.is_file():
        return False
    marker = state_dir / ".vision-auto-enabled"
    if marker.exists():
        return False

    st = config_path.stat()
    cfg = config_path.read_text(encoding="utf-8")
    # A line of blanks is read in one way only ("(?!  )"): read in two, a search that fails takes twice as long
    # with every such line in the section.
    m = re.search(r"(?m)^(vision:\n(?:(?:  .*|(?!  )[ \t]*)\n)*?  provider:)[ \t]+disabled\b(.*)$", cfg)
    if m:
        cfg = cfg[: m.start()] + f"{m.group(1)} ollama{m.group(2)}" + cfg[m.end() :]
        cfg = re.sub(
            r"(?m)^(vision:\n(?:(?:  .*|(?!  )[ \t]*)\n)*?  model:)[ \t]+\S+(.*)$",
            r"\1 qwen3.5:9b\2",
            cfg,
            count=1,
        )
        with NamedTemporaryFile("w", dir=config_path.parent, delete=False, encoding="utf-8") as tmp:
            tmp.write(cfg)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp_path = Path(tmp.name)
        try:
            os.chown(tmp_path, st.st_uid, st.st_gid)
        except PermissionError:
            pass
        os.chmod(tmp_path, st.st_mode & 0o777)
        tmp_path.replace(config_path)

    if state_dir.is_dir():
        try:
            marker.write_text(
                f"Auto-enabled vision=ollama (qwen3.5:9b) for {ollama_gpu['name']} ({ollama_gpu['uuid']})\n",
                encoding="utf-8",
            )
        except OSError:
            pass
    return bool(m)


def choose_gpu_assignment(gpus: list[dict[str, Any]]) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Select (mode, keystone_gpu, ollama_whisper_gpu) across 1..N GPUs."""
    if len(gpus) >= 2:
        ranked = sorted(gpus, key=lambda g: (g["vram_mib"], g["width_cur"], -g["index"]))
        ol_gpu = ranked[-1]
        # Pick the strongest remaining card for Keystone real-time camera pipelines
        others = [g for g in ranked[:-1]]
        ks_gpu = others[-1]
        return "dual-gpu-dedicated", ks_gpu, ol_gpu
    return "single-gpu-shared", gpus[0], gpus[0]


def sync_inprocess_aiport_ip(cur_env: dict[str, str], state_dir: Path, *, dry_run: bool = False) -> None:
    if dry_run or os.geteuid() != 0:
        return
    marker = state_dir / ".aiport2-ip-alias"
    old_cidr, old_iface = "", ""
    if marker.is_file():
        parts = marker.read_text(encoding="utf-8", errors="ignore").strip().split()
        if len(parts) == 2:
            old_cidr, old_iface = parts[0], parts[1]
    on = cur_env.get("KEYSTONE_AIPORT2_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}
    inproc = cur_env.get("KEYSTONE_AIPORT2_INPROC", "true").strip().lower() not in {"0", "false", "no", "off"}
    ap2_ip = cur_env.get("KEYSTONE_AIPORT_IP", "").strip()
    if not (on and inproc and ap2_ip):
        if old_cidr and old_iface:
            subprocess.run(["ip", "addr", "del", old_cidr, "dev", old_iface], check=False)
            marker.unlink(missing_ok=True)
        return
    try:
        ipaddress.IPv4Address(ap2_ip)
    except ValueError:
        return
    iface = cur_env.get("KEYSTONE_AIPORT_PARENT_IFACE", "").strip()
    if not iface:
        r = subprocess.run(["ip", "-j", "-4", "route", "show", "default"], capture_output=True, text=True, check=False)
        if r.returncode == 0 and r.stdout.strip():
            routes = json.loads(r.stdout)
            iface = str((routes[0] if routes else {}).get("dev") or "")
    if not iface:
        return
    prefix = 24
    sub_s = cur_env.get("KEYSTONE_AIPORT_SUBNET", "").strip()
    if sub_s:
        try:
            prefix = ipaddress.IPv4Network(sub_s, strict=False).prefixlen
        except ValueError:
            prefix = 24
    new_cidr = f"{ap2_ip}/{prefix}"
    if old_cidr and old_iface and (old_cidr, old_iface) != (new_cidr, iface):
        subprocess.run(["ip", "addr", "del", old_cidr, "dev", old_iface], check=False)
    if subprocess.run(["ip", "addr", "replace", new_cidr, "dev", iface, "noprefixroute"], check=False).returncode == 0:
        if state_dir.is_dir():
            marker.write_text(f"{new_cidr} {iface}\n", encoding="utf-8")
        try:
            with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0806)) as gs:
                gs.bind((iface, 0x0806))
                mac, ip_b = gs.getsockname()[4][:6], socket.inet_aton(ap2_ip)
                for op, dst in ((1, b"\x00" * 6), (2, b"\xff" * 6)):
                    gs.send(b"\xff" * 6 + mac + struct.pack("!H", 0x0806) + struct.pack("!HHBBH6s4s6s4s", 1, 0x0800, 6, 4, op, mac, ip_b, dst, ip_b))
        except OSError:
            pass


def ensure_mediamtx_state(kdir: Path, *, dry_run: bool = False) -> None:
    if dry_run:
        return
    for cand in (
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent / "lib",
        Path("/usr/local/lib/keystone-appliance"),
        kdir / "scripts",
    ):
        if (cand / "mediamtx_hub_lib.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            try:
                import mediamtx_hub_lib as mtx_lib

                mtx_lib.ensure_mediamtx_files(kdir)
            except Exception:
                pass
            break


def main() -> int:
    parser = argparse.ArgumentParser(description="Keystone Appliance GPU Topology & CDI Autoconfigurator")
    parser.add_argument("--keystone-dir", default="", help="Override /opt/keystone path")
    parser.add_argument("--dry-run", action="store_true", help="Print detected topology without writing files")
    args = parser.parse_args()

    kdir = get_keystone_dir(args.keystone_dir)
    env_path = kdir / ".env"
    config_path = kdir / "config.yaml"
    state_dir = kdir / "state"
    topo_json = state_dir / "gpu-topology.json"

    ensure_mediamtx_state(kdir, dry_run=args.dry_run)
    refresh_cdi(dry_run=args.dry_run)
    gpus = query_installed_gpus()
    if not gpus:
        print("gpu-autoconfig: WARNING: no NVIDIA GPUs detected by nvidia-smi", file=sys.stderr)
        return 0

    cur_env = read_env_map(env_path)
    pin_mode = cur_env.get("KEYSTONE_GPU_PIN_MODE", "auto").strip().lower()
    installed_uuids = {g["uuid"]: g for g in gpus}

    vision_unlocked = False
    if pin_mode == "manual":
        # Validate pinned UUIDs still exist; fall back cleanly to auto if a card was removed
        ks_u = cur_env.get("KEYSTONE_VISIBLE_DEVICES", "")
        ol_u = cur_env.get("OLLAMA_VISIBLE_DEVICES", "")
        wh_u = cur_env.get("WHISPER_VISIBLE_DEVICES", "")
        ap2_u = cur_env.get("AIPORT2_VISIBLE_DEVICES", "")
        pinned = (ks_u, ol_u, wh_u, *((ap2_u,) if ap2_u else ()))
        # "all" is the configurator's default for every pin, Keystone's included, and must not count as removed.
        if all(ol_gpu_ok(u, installed_uuids) for u in pinned):
            ks_gpu = installed_uuids.get(ks_u, gpus[0])
            ol_gpu = installed_uuids.get(ol_u, gpus[0])
            mode = "manual-pinned"
            advertise = {} if args.dry_run else advertise_updates(cur_env)
            if advertise:
                update_env_vars(env_path, advertise)
            wh_pin = cur_env.get("WHISPER_COMPUTE_PIN")
            # Manual pins skip the auto block below, so the Whisper precision is settled here: an explicit
            # pin wins, "auto" follows the card Whisper is pinned to. Without the key the .env predates this
            # setting and WHISPER_COMPUTE_TYPE may be the operator's own choice: leave it alone.
            if not args.dry_run and wh_pin is not None:
                wh_gpu = installed_uuids.get(wh_u)  # None when the pin is "all"
                wh_vram = wh_gpu["vram_mib"] if wh_gpu else min(g["vram_mib"] for g in gpus)
                wh_dedicated = wh_gpu is not None and ks_u not in ("all", wh_u)
                wh_compute = "float16" if (wh_dedicated and wh_vram >= 11_000) or wh_vram >= 15_000 else "int8_float16"
                if wh_pin in ("float16", "int8_float16"):
                    wh_compute = wh_pin
                if cur_env.get("WHISPER_COMPUTE_TYPE") != wh_compute:
                    update_env_vars(env_path, {"WHISPER_COMPUTE_TYPE": wh_compute})
            sync_inprocess_aiport_ip(cur_env, state_dir, dry_run=args.dry_run)
            print(f"gpu-autoconfig: mode=manual-pinned | Keystone -> {ks_u} | Ollama -> {ol_u} | Whisper -> {wh_u}")
            return 0

    mode, ks_gpu, ol_gpu = choose_gpu_assignment(gpus)
    is_ded = len(gpus) >= 2
    if not args.dry_run:
        vision_unlocked = maybe_auto_enable_vision(config_path, state_dir, ol_gpu, is_dedicated_gpu=is_ded)

    whisper_compute = "float16" if (is_ded and ol_gpu["vram_mib"] >= 11_000) or ol_gpu["vram_mib"] >= 15_000 else "int8_float16"
    whisper_ttl = "-1" if (is_ded and ol_gpu["vram_mib"] >= 11_000) or ol_gpu["vram_mib"] >= 15_000 else "300"
    # An explicit operator choice (tty1 "Whisper GPU Precision") beats the hardware default; "auto" keeps it.
    pin = cur_env.get("WHISPER_COMPUTE_PIN", "auto")
    if pin in ("float16", "int8_float16"):
        whisper_compute = pin

    env_updates: dict[str, str] = {
        "KEYSTONE_AUTOCONFIG_MODE": mode,
        "KEYSTONE_VISIBLE_DEVICES": ks_gpu["uuid"],
        "AIPORT2_VISIBLE_DEVICES": ks_gpu["uuid"],
        "OLLAMA_VISIBLE_DEVICES": ol_gpu["uuid"],
        "WHISPER_VISIBLE_DEVICES": ol_gpu["uuid"],
        "WHISPER_COMPUTE_TYPE": whisper_compute,
        "WHISPER_MODEL_TTL": whisper_ttl,
        **advertise_updates(cur_env),
    }

    warnings: list[str] = []
    for g in gpus:
        if g["width_max"] >= 8 and 0 < g["width_cur"] <= 2:
            warnings.append(
                f"{g['name']} ({g['bus_id']}) is running at PCIe x{g['width_cur']} (max x{g['width_max']})! "
                "Move it to a x16/x4 slot if LLM/Whisper throughput feels constrained."
            )

    summary = {
        "mode": mode,
        "gpuCount": len(gpus),
        "keystoneGpu": ks_gpu,
        "ollamaGpu": ol_gpu,
        "visionAutoUnlocked": vision_unlocked,
        "warnings": warnings,
        "gpus": gpus,
    }

    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0

    update_env_vars(env_path, env_updates)
    sync_inprocess_aiport_ip({**cur_env, **env_updates}, state_dir, dry_run=args.dry_run)
    if state_dir.is_dir():
        try:
            topo_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

    print(
        f"gpu-autoconfig: mode={mode} | Keystone -> {ks_gpu['name']} ({ks_gpu['uuid']}) | "
        f"Ollama+Whisper -> {ol_gpu['name']} ({ol_gpu['uuid']})"
    )
    for w in warnings:
        print(f"gpu-autoconfig: WARNING: {w}", file=sys.stderr)
    return 0


def ol_gpu_ok(val: str, installed_uuids: dict[str, dict[str, Any]]) -> bool:
    return val == "all" or val in installed_uuids


if __name__ == "__main__":
    raise SystemExit(main())
