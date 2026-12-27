#!/usr/bin/env python3
"""Automatic NVIDIA GPU topology & CDI configurator for Keystone + Ollama.

Runs automatically via systemd (ExecStartPre & ExecReload of keystone.service) and
on `tty8` [1 / R : RELOAD ALL MODELS]:
  1. Refreshes /var/run/cdi/nvidia.yaml (plus nvdriver-cdi-patch when nvidia_rs is loaded)
     so container CDI device nodes match whichever driver & PCIe slots are active.
  2. Detects all installed NVIDIA GPUs by UUID, VRAM size, and PCIe link width:
     - Dual-GPU (e.g. RTX 5070 12GB in PCI_E1 + RTX 4060 8GB in PCI_E3):
         * Pins `keystone`        -> secondary / RTX 4060 UUID
         * Pins `keystone-ollama` -> primary / largest-VRAM RTX 5070 UUID
         * On first detection of a dedicated >=11 GB second GPU, automatically unlocks
           `vision.provider: ollama` (`qwen3.5:9b`) in config.yaml (one-time marker so
           subsequent manual edits are always respected).
     - Single-GPU (e.g. RTX 4060 solo tonight, OR RTX 5070 solo during bench testing):
         * Pins both `keystone` and `keystone-ollama` to the installed GPU's UUID so
           containers never fail to start if a card is removed or swapped.
  3. Writes topology metadata to state/gpu-topology.json for diagnostics.
"""

from __future__ import annotations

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

KEYSTONE_DIR = Path("/opt/keystone")
ENV_PATH = KEYSTONE_DIR / ".env"
CONFIG_PATH = KEYSTONE_DIR / "config.yaml"
STATE_DIR = KEYSTONE_DIR / "state"
TOPOLOGY_JSON = STATE_DIR / "gpu-topology.json"
AUTO_VISION_MARKER = STATE_DIR / ".vision-auto-enabled-5070"
KNOWN_4060_UUID = ""


def refresh_cdi() -> None:
    cdi_dir = Path("/var/run/cdi")
    cdi_dir.mkdir(parents=True, exist_ok=True)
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
            ["/usr/bin/nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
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


def read_env_map() -> dict[str, str]:
    out: dict[str, str] = {}
    if not ENV_PATH.is_file():
        return out
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, _, v = stripped.partition("=")
        out[k.strip()] = v.strip()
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


def update_env_vars(updates: dict[str, str]) -> None:
    if not ENV_PATH.is_file():
        return
    st = ENV_PATH.stat()
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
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
    with NamedTemporaryFile("w", dir=ENV_PATH.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    os.chown(tmp_path, st.st_uid, st.st_gid)
    os.chmod(tmp_path, st.st_mode & 0o777)
    tmp_path.replace(ENV_PATH)


def maybe_auto_enable_vision_for_dual_gpu(ollama_gpu: dict[str, Any]) -> bool:
    """One-time automatic unlock of Ollama qwen3.5:9b captions when a >=11GB 2nd GPU arrives."""
    if ollama_gpu["vram_mib"] < 11_000 or not CONFIG_PATH.is_file():
        return False
    if AUTO_VISION_MARKER.exists():
        return False

    st = CONFIG_PATH.stat()
    cfg = CONFIG_PATH.read_text(encoding="utf-8")
    # Only auto-switch if vision.provider is currently disabled (tolerating blank/comment lines). A line of blanks
    # is read in one way only ("(?!  )"): read in two, a search that fails takes twice as long with every such line.
    m = re.search(r"(?m)^(vision:\n(?:(?:  .*|(?!  )[ \t]*)\n)*?  provider:)[ \t]+disabled\b(.*)$", cfg)
    if m:
        cfg = cfg[: m.start()] + f"{m.group(1)} ollama{m.group(2)}" + cfg[m.end() :]
        cfg = re.sub(
            r"(?m)^(vision:\n(?:(?:  .*|(?!  )[ \t]*)\n)*?  model:)[ \t]+\S+(.*)$",
            r"\1 qwen3.5:9b\2",
            cfg,
            count=1,
        )
        with NamedTemporaryFile("w", dir=CONFIG_PATH.parent, delete=False, encoding="utf-8") as tmp:
            tmp.write(cfg)
            tmp_path = Path(tmp.name)
        os.chown(tmp_path, st.st_uid, st.st_gid)
        os.chmod(tmp_path, st.st_mode & 0o777)
        tmp_path.replace(CONFIG_PATH)

    already_enabled = bool(
        re.search(r"(?m)^vision:\n(?:(?:  .*|(?!  )[ \t]*)\n)*?  provider:[ \t]+(?!disabled\b)\S+", cfg)
    )
    if STATE_DIR.is_dir() and (m or already_enabled):
        AUTO_VISION_MARKER.write_text(
            f"Auto-enabled vision=ollama (qwen3.5:9b) for {ollama_gpu['name']} ({ollama_gpu['uuid']})\n",
            encoding="utf-8",
        )
    return bool(m)


def sync_inprocess_aiport_ip(cur_env: dict[str, str]) -> None:
    if os.geteuid() != 0:
        return
    marker = STATE_DIR / ".aiport2-ip-alias"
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
        if STATE_DIR.is_dir():
            marker.write_text(f"{new_cidr} {iface}\n", encoding="utf-8")
        try:
            with socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(0x0806)) as gs:
                gs.bind((iface, 0x0806))
                mac, ip_b = gs.getsockname()[4][:6], socket.inet_aton(ap2_ip)
                for op, dst in ((1, b"\x00" * 6), (2, b"\xff" * 6)):
                    gs.send(b"\xff" * 6 + mac + struct.pack("!H", 0x0806) + struct.pack("!HHBBH6s4s6s4s", 1, 0x0800, 6, 4, op, mac, ip_b, dst, ip_b))
        except OSError:
            pass


def main() -> int:
    refresh_cdi()
    gpus = query_installed_gpus()
    if not gpus:
        print("gpu-autoconfig: WARNING: no NVIDIA GPUs detected by nvidia-smi", file=sys.stderr)
        return 0

    vision_unlocked = False
    if len(gpus) >= 2:
        # Dual-GPU mode: largest VRAM GPU (RTX 5070) -> Ollama + Full Whisper Large-v3 FP16;
        # secondary GPU (RTX 4060) -> Keystone real-time camera & audio pipelines.
        known_4060 = next((g for g in gpus if g["uuid"] == KNOWN_4060_UUID), None)
        if known_4060 is not None:
            ks_gpu = known_4060
            others = [g for g in gpus if g["uuid"] != KNOWN_4060_UUID]
            ol_gpu = max(others, key=lambda g: g["vram_mib"])
        else:
            sorted_gpus = sorted(gpus, key=lambda g: (g["vram_mib"], -g["index"]))
            ks_gpu = sorted_gpus[0]
            ol_gpu = sorted_gpus[-1]
        mode = "dual-gpu-dedicated"
        vision_unlocked = maybe_auto_enable_vision_for_dual_gpu(ol_gpu)
        whisper_compute = "float16" if ol_gpu["vram_mib"] >= 11_000 else "int8_float16"
        whisper_ttl = "-1" if ol_gpu["vram_mib"] >= 11_000 else "300"
    else:
        ks_gpu = gpus[0]
        ol_gpu = gpus[0]
        mode = "single-gpu-shared"
        whisper_compute = "float16" if ol_gpu["vram_mib"] >= 11_000 else "int8_float16"
        whisper_ttl = "300"

    env_Updates: dict[str, str] = {
        "KEYSTONE_AUTOCONFIG_MODE": mode,
        "KEYSTONE_VISIBLE_DEVICES": ks_gpu["uuid"],
        "AIPORT2_VISIBLE_DEVICES": ks_gpu["uuid"],
        "OLLAMA_VISIBLE_DEVICES": ol_gpu["uuid"],
        "WHISPER_VISIBLE_DEVICES": ol_gpu["uuid"],
        "WHISPER_COMPUTE_TYPE": whisper_compute,
        "WHISPER_MODEL_TTL": whisper_ttl,
    }
    cur_env = read_env_map()
    if not cur_env.get("KEYSTONE_DEVICE_ADVERTISE_IP"):
        lan_ip = detect_lan_ip_toward(cur_env.get("KEYSTONE_CONTROLLER_IP", "192.168.1.1"))
        if lan_ip:
            env_Updates["KEYSTONE_DEVICE_ADVERTISE_IP"] = lan_ip

    update_env_vars(env_Updates)
    sync_inprocess_aiport_ip({**cur_env, **env_Updates})

    warnings: list[str] = []
    for g in gpus:
        if g["width_max"] >= 8 and 0 < g["width_cur"] <= 2:
            warnings.append(
                f"{g['name']} ({g['bus_id']}) is running at PCIe x{g['width_cur']}! "
                "Move it to PCI_E3 for PCIe 4.0 x4 (avoid PCI_E2/E4/E5 which are PCIe 3.0 x1)."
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
    if STATE_DIR.is_dir():
        try:
            TOPOLOGY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass

    print(
        f"gpu-autoconfig: mode={mode} | Keystone -> {ks_gpu['name']} ({ks_gpu['uuid']}) | "
        f"Ollama -> {ol_gpu['name']} ({ol_gpu['uuid']})"
    )
    for w in warnings:
        print(f"gpu-autoconfig: WARNING: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
