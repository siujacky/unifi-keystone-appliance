#!/usr/bin/env python3
"""Headless CLI companion for Keystone Appliance configuration, probing, PIN, and backups."""

from __future__ import annotations

import argparse
import dataclasses
import ipaddress
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

LIB_CANDIDATES = (
    Path("/usr/local/lib/keystone-appliance"),
    Path(__file__).resolve().parents[1] / "lib",
)
for _cand in LIB_CANDIDATES:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from keystone_config_lib import (  # noqa: E402
    NETWORK_FIELDS,
    AppliancePaths,
    NetReport,
    apply_host_network_and_firewall,
    apply_identity_restore,
    apply_network,
    clear_admin_pin,
    create_identity_archive,
    discard_inspected_identity,
    factory_reset_adoption_identity,
    factory_reset_full_deployment,
    format_factory_reset_report,
    format_identity_restore_report,
    hold_signals,
    identity_backup_warnings,
    inspect_identity_archive,
    is_address_in_use,
    load_all_settings,
    load_appliance_meta,
    netlib,
    network_change_report,
    network_env,
    network_status,
    network_status_line,
    prefill_network,
    probe_network,
    probe_protect_controller,
    read_env_map,
    reconcile_appliance,
    reload_keystone_service,
    revert_network,
    save_all_settings,
    save_appliance_meta,
    set_admin_pin,
    update_env_file,
    validate_settings,
)


def _save_or_exit(paths: AppliancePaths, s) -> None:
    """Save; a refused setting ends as its message on one stderr line with exit status 1, not as a traceback."""
    try:
        save_all_settings(paths, s, check_network=False)
    except ValueError as exc:
        # The message quotes the refused value, which may hold a line break.
        raise SystemExit(" ".join(str(exc).splitlines()))


def _load_or_exit(paths: AppliancePaths):
    """The settings; a file that is not UTF-8 text ends as one stderr line with exit status 1, not as a traceback."""
    try:
        return load_all_settings(paths)
    except UnicodeDecodeError as exc:
        raise SystemExit(
            f"{paths.env_path} or {paths.config_path} is not UTF-8 text ({exc.reason} at byte {exc.start}); "
            "nothing was changed. Correct the file by hand."
        )


def _write_switch_asked_by_name(paths: AppliancePaths, s, values: dict) -> None:
    """`set device_enabled=...` on a line that Compose expands ("${X:-true}"): it reads as off here whatever Keystone
    gets, so the save cannot tell that it was switched and leaves the line alone. Asked for by name, it is written."""
    if "device_enabled" in values and "$" in read_env_map(paths.env_path).get("KEYSTONE_DEVICE_ENABLED", ""):
        update_env_file(paths.env_path, {"KEYSTONE_DEVICE_ENABLED": "true" if s.device_enabled else "false"})


def _firewall_inputs(paths: AppliancePaths) -> tuple[str, bool] | None:
    """What the firewall step reads and a backup can bring: the trusted peers and the LAN web switch.

    None when the settings cannot be read. Asked around a restore, so it must never be what stops one.
    """
    try:
        s = load_all_settings(paths)
    except Exception:  # noqa: BLE001
        return None
    return s.trusted_peers.strip(), bool(s.web_lan_enabled)


def _say(*lines: str) -> None:
    """Print what the terminal still takes: after a hang-up a failed write must not stop what has to follow."""
    try:
        for line in lines:
            print(line)
        sys.stdout.flush()
    except OSError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())  # nor fail again when Python exits


def _exit_status(arrived: list[int], status: int) -> int:
    """The exit status of a command that held signals back: the first one that arrived decides."""
    return 128 + arrived[0] if arrived else status


def _ssh_server_address() -> str:
    """The address of this box that the SSH session arrives on, or ''."""
    text = os.environ.get("SSH_CONNECTION", "")
    pid = os.getpid()
    while not text and pid > 1:  # sudo drops the variable: the shell it was called from still has it
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
            text = next((v[15:].decode("ascii", "replace") for v in env if v.startswith(b"SSH_CONNECTION=")), "")
            pid = int(Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace").rpartition(")")[2].split()[1])
        except (OSError, ValueError, IndexError):
            break
    fields = text.split()  # client address, client port, server address, server port
    return fields[2].partition("%")[0].removeprefix("::ffff:") if len(fields) == 4 else ""


def _session_uses(paths: AppliancePaths, iface: str) -> bool:
    """True when the SSH session this command runs in arrives on an address of the interface, IPv4 or IPv6."""
    own = {address.partition("/")[0] for address in probe_network(paths, iface).addresses}
    try:
        for line in (paths.root_prefix / "proc/net/if_inet6").read_text(encoding="ascii").splitlines():
            words = line.split()  # the address as 32 hex digits comes first, the interface last
            if words[-1] == iface:
                own.add(str(ipaddress.IPv6Address(int(words[0], 16))))
    except (OSError, ValueError, IndexError):  # no IPv6 on this box
        pass
    return _ssh_server_address() in own


def _reload_hint(paths: AppliancePaths) -> list[str]:
    """Keystone reads the address it announces only when it starts. tty1 restarts it after a change; this does not."""
    try:
        env = read_env_map(paths.env_path)
    except (OSError, ValueError):  # the change is reported all the same; the hint is right for an address that follows
        env = {}
    if env.get("KEYSTONE_DEVICE_ADVERTISE_IP") and env.get("KEYSTONE_DEVICE_ADVERTISE_IP_AUTO") != "1":
        return []  # pinned: it stays as typed
    return ["Keystone announces the new address only after: systemctl reload keystone.service"]


def _parse_pairs(s, pairs: list[str]) -> dict[str, Any]:
    known = {f.name for f in dataclasses.fields(s)}
    values: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"Expected key=value, got {pair!r}")
        k, _, v = pair.partition("=")
        if k not in known:
            raise SystemExit(f"Unknown setting {k!r}. Valid keys: {', '.join(sorted(known))}")
        cur_val = getattr(s, k)
        try:
            if isinstance(cur_val, bool):
                values[k] = v.strip().lower() in {"1", "true", "yes", "on"}
            elif isinstance(cur_val, int):
                values[k] = int(v)
            elif isinstance(cur_val, float):
                values[k] = float(v)
            else:
                values[k] = v
        except ValueError:
            raise SystemExit(f"{k} must be a {'whole ' if isinstance(cur_val, int) else ''}number, got {v!r}")
    return values


def _set_command(paths: AppliancePaths, args: argparse.Namespace) -> int:
    s = _load_or_exit(paths)
    values = _parse_pairs(s, args.pairs)
    names_network = not values.keys().isdisjoint(NETWORK_FIELDS)
    before: list[str] = []
    if names_network:
        # appliance.json may hold a default nobody chose: what is not given stays as the interface's manager has it.
        s.network_iface = s.network_iface or netlib.default_route_iface(network_env(paths))
        prefill_network(s, probe_network(paths, s.network_iface))
        before = [getattr(s, name) for name in NETWORK_FIELDS]
        if values.get("network_iface", s.network_iface) != s.network_iface:
            prefill_network(s, probe_network(paths, values["network_iface"]), other_card=True)
    hostname_before = s.system_hostname.strip()
    for k, v in values.items():
        setattr(s, k, v)
    if names_network and not args.apply_network and [getattr(s, name) for name in NETWORK_FIELDS] != before:
        print(
            "Network settings are stored only after they have been applied and confirmed; add --apply-network.",
            file=sys.stderr,
        )
        return 2
    errs = validate_settings(s, check_network=names_network and args.apply_network, env=read_env_map(paths.env_path))
    if errs:
        raise SystemExit(" ".join("; ".join(errs).splitlines()))
    if not args.apply_network:
        _save_or_exit(paths, s)
        _write_switch_asked_by_name(paths, s, values)
        print("Saved settings successfully.")
        if s.system_hostname.strip() != hostname_before:
            # Nothing stores a hostname: it is read from the system, and set by the step that --apply-network runs.
            print("The hostname was not changed: it is set only together with --apply-network.", file=sys.stderr)
        return 0

    if names_network and not args.yes and _session_uses(paths, s.network_iface):
        plan = network_change_report(lambda: apply_network(paths, s, dry_run=True))
        if plan.status == "planned" and plan.backend in netlib.enabled_backends(network_env(paths)):  # else it is refused
            print(
                f"This session arrives through {s.network_iface}. Changing it will drop the session; the result will be in "
                f"{network_env(paths).state_dir / netlib.JOURNAL_FILE_NAME}. Repeat with --yes.",
                file=sys.stderr,
            )
            return 2

    net: NetReport | None = None
    # Held until everything is saved: a session dropped by the change itself must not leave half of it recorded.
    with hold_signals() as arrived:
        if names_network:
            policy = "warn" if args.keep_unreachable else "rollback"
            net = network_change_report(lambda: apply_network(
                paths, s, gateway_policy=policy, allow_address_in_use=args.allow_address_in_use
            ))
        saved = net is None or net.ok
        lines = net.lines() if net else []
        result: dict[str, Any] = net.to_dict() if net else {"status": "unchanged"}
        if saved:
            try:
                save_all_settings(paths, s, check_network=names_network)
                _write_switch_asked_by_name(paths, s, values)
            except Exception as exc:  # noqa: BLE001 - the network is changed by now: its result must be shown all the same
                saved = False
                result["save_error"] = " ".join(str(exc).splitlines())
                lines.append(f"SAVE ERROR: {result['save_error']}")
            else:
                report = apply_host_network_and_firewall(paths, s, network=False)
                report.network = net
                lines = [*report.lines(), "Saved settings successfully."]
                result.update(hostname=report.hostname.lines, firewall=report.firewall.lines)
        elif net is not None:
            lines += [f"Step: {step}" for step in net.steps]
            if is_address_in_use(net):
                lines.append("With keystone-config-ctl, repeat with --allow-address-in-use.")
        if net is not None and net.status in ("applied", "applied_warn"):
            lines += _reload_hint(paths)
        _say(*([json.dumps({**result, "saved": saved}, indent=2, sort_keys=True)] if args.json else lines))
    status = 1 if not saved else 3 if net is not None and net.status == "applied_warn" else 0
    return _exit_status(arrived, status)


def _net_status_command(paths: AppliancePaths, args: argparse.Namespace) -> int:
    state_dir = paths.appliance_state_path.parent
    if state_dir.is_dir() and not os.access(state_dir, os.R_OK | os.X_OK):
        # Read as nothing, the switch file and the saved settings would show a back end as off that is on.
        raise SystemExit(f"{state_dir} can only be read as root: run sudo keystone-config-ctl net-status")
    if args.line:
        print(network_status_line(paths))
        return 0
    status = network_status(paths)
    if args.json:
        print(json.dumps(status, indent=2, sort_keys=True))
        return 0
    saved, last = status["saved"], status["last_apply"]
    owner = status["manager"] or "none this appliance can drive"
    print(f"Interface: {status['iface'] or 'none carries a default route'}")
    print(f"Network manager: {owner}{'' if status['drivable'] else ' - ' + status['reason']}")
    if status["drivable"]:
        print(f"Changes through it: {'switched on' if status['switched_on'] else 'switched off in this build'}")
    if saved is None:
        print("Saved: not readable")
    elif saved["mode"] == "dhcp":
        print("Saved: DHCP")
    else:
        print(f"Saved: {saved['address']} via {saved['gateway'] or 'no gateway'}, DNS {', '.join(saved['dns']) or 'none'}")
    print(f"Kernel: {', '.join(status['addresses']) or 'no IPv4 address'}, gateway {status['gateway'] or 'none'}")
    if last is None:
        print("Last change: none")
    elif last.get("state") == "in-progress":
        print(f"Last change: started {last.get('started')} and never finished")
    else:
        print(f"Last change: {last.get('finished')}: {(last.get('report') or {}).get('headline')}")
    return 0


def _net_revert_command(paths: AppliancePaths) -> int:
    with hold_signals() as arrived:
        report = network_change_report(lambda: revert_network(paths))
        reverted = report.status == "rolled_back"
        _say(*report.lines(), *(_reload_hint(paths) if reverted else [f"Step: {step}" for step in report.steps]))
    return _exit_status(arrived, 0 if reverted else 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Keystone Appliance Configuration Controller")
    parser.add_argument("--keystone-dir", default="", help="Override /opt/keystone directory")
    parser.add_argument("--state-json", default="", help="Override /etc/keystone-appliance/appliance.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("show", help="Print current merged settings as JSON")

    p_init = sub.add_parser("init", help="Initialize .env, config.yaml, and appliance.json")
    p_init.add_argument("--controller-ip", default="", help="Pre-seed UniFi Protect IPv4")
    p_init.add_argument("--advertise-ip", default="", help="Pre-seed Advertise IPv4")
    p_init.add_argument("--mark-configured", action="store_true", help="Skip First-Boot Setup Wizard on tty1")

    p_set = sub.add_parser("set", help="Update one or more ApplianceSettings fields (key=value)")
    p_set.add_argument("pairs", nargs="+", help="Field assignments, e.g. controller_ip=192.168.1.1 detect_fps=2.0")
    p_set.add_argument("--apply-network", action="store_true", help="Also apply hostname/network/UFW rules")
    p_set.add_argument("--keep-unreachable", action="store_true", help="Keep a static address whose gateway does not answer")
    p_set.add_argument("--allow-address-in-use", action="store_true", help="Use the address although another device answers for it")
    p_set.add_argument("--yes", action="store_true", help="Go ahead although this SSH session arrives through the interface")
    p_set.add_argument("--json", action="store_true", help="With --apply-network: print the result as JSON")

    p_nst = sub.add_parser("net-status", help="Show who configures the network interface and what is saved (read-only)")
    p_nst_as = p_nst.add_mutually_exclusive_group()
    p_nst_as.add_argument("--json", action="store_true", help="Print everything as JSON")
    p_nst_as.add_argument("--line", action="store_true", help="Print one line")
    sub.add_parser("net-revert", help="Put back the settings from before the last network change")

    p_probe = sub.add_parser("probe", help="Test reachability of a UniFi Protect Console IP")
    p_probe.add_argument("ip", help="UniFi Protect Console IPv4")

    p_pin = sub.add_parser("pin", help="Set or clear the tty1 4-8 digit Admin PIN")
    p_pin.add_argument("--set", dest="pin_val", default="", help="New 4-8 digit PIN")
    p_pin.add_argument("--clear", action="store_true", help="Disable tty1 Admin PIN")

    p_bkp = sub.add_parser("backup", help="Export 11 KB Protect adoption identity + config to .tar.zst")
    p_bkp.add_argument("archive", help="Output .tar.zst path")

    p_rst = sub.add_parser("restore", help="Restore 11 KB Protect adoption identity + config from .tar.zst")
    p_rst.add_argument("archive", help="Input .tar.zst path")
    p_rst.add_argument(
        "--yes", action="store_true", help="Go ahead although a setting it replaces cannot be kept in the rollback copy"
    )

    sub.add_parser("reset-adoption", help="Archive backup and reset Protect adoption identity")

    p_fdef = sub.add_parser(
        "factory-reset",
        help="Wipe ALL previous deployment certs, settings, PIN, DB, transcripts & history for a new deployment (keeps AI models)",
    )
    p_fdef.add_argument("--yes", action="store_true", help="Confirm permanently wiping all previous setup data")
    p_fdef.add_argument("--keep-network", action="store_true", help="Keep current OS static IP instead of resetting NIC to DHCP")

    p_rec = sub.add_parser("reconcile", help="Make the search database follow this unit's .env (always exits 0)")
    p_rec.add_argument("--if-pending", action="store_true", help="Only when the last run left something unfinished")
    p_rec.add_argument("--wait", default="60", metavar="N", help="Seconds to wait for the database to accept connections")
    p_rec.add_argument("--json", action="store_true", help="Print the result as JSON")

    args = parser.parse_args()
    paths = AppliancePaths()
    if args.keystone_dir:
        paths.keystone_dir = Path(args.keystone_dir)
    if args.state_json:
        paths.appliance_state_path = Path(args.state_json)
    # net-status and net-revert work beside appliance.json: a revert must not wait for the right --keystone-dir.
    if args.cmd not in ("init", "probe", "pin", "reconcile", "net-status", "net-revert") and not paths.keystone_dir.is_dir():
        # A unit installed with --install-dir: restore and set would otherwise build a second one in the default place.
        raise SystemExit(f"{paths.keystone_dir} does not exist. Name the install directory with --keystone-dir.")

    if args.cmd == "show":
        print(json.dumps(dataclasses.asdict(_load_or_exit(paths)), indent=2, sort_keys=True))
        return 0

    if args.cmd == "init":
        probe = _load_or_exit(paths)  # checked before anything is written: a bad address in .env would stay there
        probe.controller_ip = args.controller_ip.strip() or probe.controller_ip
        if not args.controller_ip.strip() and not read_env_map(paths.env_path).get("KEYSTONE_CONTROLLER_IP"):
            # .env names no console, so this is config.yaml's. A blank or a host name there must not stop an installer
            # run: the placeholder of a first install, as before, and tty1 asks for the address.
            try:
                ipaddress.IPv4Address(probe.controller_ip.strip())
            except ValueError:
                probe.controller_ip = "192.168.1.1"
        probe.advertise_ip = args.advertise_ip.strip() or probe.advertise_ip
        seeded = args.controller_ip or args.advertise_ip
        errs = validate_settings(probe, check_network=False, env=read_env_map(paths.env_path)) if seeded else []
        if errs:
            raise SystemExit(" ".join("; ".join(errs).splitlines()))
        if not paths.config_path.is_file() and paths.default_config_path.is_file():
            paths.config_path.write_text(paths.default_config_path.read_text(encoding="utf-8"), encoding="utf-8")
        s = probe  # seeded above; the save creates .env itself, after it has checked config.yaml
        if args.mark_configured:
            s.setup_completed = True
        _save_or_exit(paths, s)
        print(f"Initialized Keystone config in {paths.keystone_dir} (setup_completed={s.setup_completed})")
        return 0

    if args.cmd == "set":
        return _set_command(paths, args)

    if args.cmd == "net-status":
        return _net_status_command(paths, args)

    if args.cmd == "net-revert":
        return _net_revert_command(paths)

    if args.cmd == "probe":
        print(json.dumps(probe_protect_controller(args.ip), indent=2))
        return 0

    if args.cmd == "pin":
        meta = load_appliance_meta(paths)
        if args.clear:
            clear_admin_pin(meta)
            save_appliance_meta(paths, meta)
            print("tty1 Admin PIN disabled.")
        elif args.pin_val:
            set_admin_pin(meta, args.pin_val)
            save_appliance_meta(paths, meta)
            print("tty1 Admin PIN updated.")
        else:
            raise SystemExit("Specify --set <PIN> or --clear")
        return 0

    if args.cmd == "backup":
        try:
            files = create_identity_archive(paths, Path(args.archive))
        except UnicodeDecodeError as exc:  # the portable settings are read from .env
            raise SystemExit(
                f"{paths.env_path} is not UTF-8 text ({exc.reason} at byte {exc.start}); no backup was made. "
                "Correct the file by hand."
            )
        print(f"Backed up {len(files)} files to {args.archive}")
        for line in identity_backup_warnings(paths):  # what the backup had to leave out; the exit status stays 0
            print(f"Warning: {line}", file=sys.stderr)
        return 0

    if args.cmd == "restore":
        try:
            inspected = inspect_identity_archive(paths, Path(args.archive))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Restore refused, nothing was changed: {exc}")
        lost = inspected.get("unkept_settings") or []
        if lost and not args.yes:
            # The report comes after the restore: too late to say "note it down first".
            discard_inspected_identity(paths, inspected)
            raise SystemExit(
                f"Restore refused, nothing was changed: the rollback copy cannot keep this unit's {', '.join(lost)}, so "
                "restoring replaces it for good. Note it down from .env, then run the same command with --yes."
            )
        rules_from = _firewall_inputs(paths)  # as they are before the backup's settings are in place
        # A dropped SSH session must not cut the restore in half, nor leave Keystone stopped after it.
        with hold_signals(signal.SIGTERM, signal.SIGHUP) as arrived:
            try:
                report = apply_identity_restore(paths, inspected)
            except RuntimeError as exc:
                raise SystemExit(str(exc))  # says whether the previous identity was put back
            except (OSError, ValueError) as exc:
                raise SystemExit(f"Restore failed before anything was written: {exc}")
            # Keystone is stopped now. The unit's reload brings the database up, reconciles, then recreates Keystone.
            # A Ctrl-C is held from here on as well: it must not come between the stop and the reload.
            with hold_signals(signal.SIGINT) as late:
                _say(*format_identity_restore_report(report))
                console = report.get("controller_ip") or ""
                moved = console != (report.get("controller_ip_before") or "")
                rules_now = _firewall_inputs(paths)
                if console and (moved or (rules_now is not None and rules_now != rules_from)):
                    # No restore runs the firewall step: what a backup brought has not been through the checks of a save.
                    stale = f"are not updated for {console}" if moved else "are still those from before the restore"
                    _say(
                        f"Firewall: the ufw rules {stale}. Update them with: "
                        f"keystone-config-ctl set controller_ip={console} --apply-network"
                    )
                outcome, message = reload_keystone_service(paths)
                _say(message)
        return _exit_status(arrived + late, 1 if outcome == "failed" else 0)

    if args.cmd == "reconcile":
        # Runs from keystone.service and the installer: whatever happens, it must not fail them.
        try:
            try:
                wait = min(600.0, max(0.0, float(args.wait)))
            except ValueError:
                wait = 60.0
            status = reconcile_appliance(paths, wait_seconds=wait, only_if_pending=args.if_pending)
            checks = status.get("checks") or {}
            if args.json:
                print(json.dumps(status, indent=2, sort_keys=True))
            elif not status.get("ran") and checks and all(c.get("state") in ("ok", "repaired") for c in checks.values()):
                print("reconcile: nothing pending")
            elif len({c.get("message") for c in checks.values()}) == 1:
                reason = str(next(iter(checks.values())).get("message"))  # one reason for every check, e.g. not root
                print(reason if reason.startswith("reconcile") else f"reconcile: {reason}")
            else:
                for name, chk in checks.items():
                    print(f"reconcile: {name}: {chk.get('state')}: {chk.get('message')}")
                if (checks.get("db_admin") or {}).get("state") == "repaired":
                    print(
                        "If you changed .env by hand, reload now (tty1: Reload All Models, or "
                        "systemctl reload keystone.service) so Keystone starts with the new key."
                    )
        except Exception as exc:  # noqa: BLE001
            print(f"reconcile: stopped: {exc}")
        return 0

    if args.cmd == "reset-adoption":
        with hold_signals(signal.SIGTERM, signal.SIGHUP) as arrived:
            try:
                # Keystone is stopped first, as on tty1: one that runs on writes the identity back from its memory.
                bkp = factory_reset_adoption_identity(paths, stop_keystone=True)
            except UnicodeDecodeError as exc:  # .env, which the rollback archive reads; Keystone runs again
                raise SystemExit(
                    f"{paths.env_path} is not UTF-8 text ({exc.reason} at byte {exc.start}); nothing was reset. "
                    "Correct the file by hand."
                )
            except ValueError as exc:  # a restore holds the lock, or Keystone could not be stopped
                raise SystemExit(str(exc))
            except Exception as exc:  # noqa: BLE001 - e.g. no room for the rollback archive; Keystone runs again
                raise SystemExit(f"Protect adoption reset failed: {' '.join(str(exc).split()) or type(exc).__name__}")
            # Keystone is stopped now. The unit's reload recreates it, and it starts without the old identity. A Ctrl-C
            # is held from here on as well: it must not come between the stop and the reload.
            with hold_signals(signal.SIGINT) as late:
                _say(f"Protect adoption reset complete (rollback archive: {bkp})")
                outcome, message = reload_keystone_service(paths)
                _say(message)
        return _exit_status(arrived + late, 1 if outcome == "failed" else 0)

    if args.cmd == "factory-reset":
        if not args.yes:
            raise SystemExit(
                "Factory reset refused: pass --yes to permanently wipe all Protect certs, DB, transcripts, PIN & settings."
            )
        with hold_signals(signal.SIGTERM, signal.SIGHUP) as arrived:
            try:
                report = factory_reset_full_deployment(paths, stop_services=True, reset_network=not args.keep_network)
            except ValueError as exc:
                raise SystemExit(str(exc))
            except Exception as exc:  # noqa: BLE001
                raise SystemExit(f"Factory default reset failed: {' '.join(str(exc).split()) or type(exc).__name__}")
            with hold_signals(signal.SIGINT) as late:
                _say("Factory default reset complete (ready for new deployment):", *format_factory_reset_report(report))
                outcome, message = reload_keystone_service(paths)
                _say(message)
        return _exit_status(arrived + late, 1 if outcome == "failed" else 0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
