"""The `dgxm` command handlers and their narrow user-facing error handling.

Every stage is idempotent (DESIGN.md §11 rule 5). Bring-up is one command per
stage: install, then setup, then doctor.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from .. import TORCHMONARCH_PIN, __version__
from ..config import (
    ClusterConfig,
    ClusterConfigError,
    find_config_path,
    load_cluster_config,
)
from ..tui.data import poll_interval_is_valid
from . import (
    actor_sweep,
    arguments,
    comfy_ports,
    doctor_repair,
    gate_last,
    legacy_init,
    legacy_update,
    lifecycle,
    loopback_http,
    mesh_health_row,
    pincheck,
    probe_certainty,
)
from . import doctor as doctor_mod
from .ask import ask
from .config_removal import remove_exact_config
from .setup_config_io import read_snapshot
from .setup_config_lock import SetupConfigLock, SetupConfigLockUnavailable
from .update_types import DEFAULT_TARGET

# A day: many times the longest gated render on record, and far past any grace
# a sweep needs. A larger value would only hold the gate's wait, or make a reap
# spare everything. Studio bounds the same two fields at the same day.
GATE_TIMEOUT_MAX_S = 86400
REAP_GRACE_MAX_S = 86400


def _load_config(args) -> ClusterConfig | None:
    try:
        path = find_config_path(getattr(args, "config", None))
        if path is None:
            return None
        return load_cluster_config(path)
    except ClusterConfigError as exc:
        # A found-but-malformed cluster.toml (unknown fabric_profile, hostname
        # bind, bad TOML) must print its actionable message, not a raw traceback.
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


def _require_config(args):
    config = _load_config(args)
    if config is None:
        print(
            "no cluster.toml found (searched $DGXM_CLUSTER_TOML if set, ./cluster.toml and "
            "~/.config/dgx-monarch/cluster.toml). "
            "Run `dgxm setup` (or the legacy `dgxm init`), or pass --config.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return config


def cmd_version(_args) -> int:
    print(f"dgx-monarch {__version__} (torchmonarch pin {TORCHMONARCH_PIN})")
    return 0


def cmd_diagnostics(args) -> int:
    from .diagnostics_command import run

    # The same HOST:PORT rule as gate, top and update, port included.
    if getattr(args, "host", None) is not None and not _host_ok(args.host):
        return 2
    return run(args, resolve_host=_resolve_driver_host)


def cmd_doctor(args) -> int:
    config = _load_config(args)
    if getattr(args, "repair", False):
        if args.json:
            print("error: --repair cannot be combined with --json", file=sys.stderr)
            return 2
        if config is None or not config.source:
            print("error: --repair needs a loaded cluster.toml", file=sys.stderr)
            return 2
        repaired, receipt = doctor_repair.run_config_permission_repair(
            config.source,
            assume_yes=bool(getattr(args, "yes", False)),
            receipt_path=getattr(args, "receipt", None),
            output=sys.stdout,
        )
        if receipt is not None:
            print(f"repair receipt: {receipt}")
        if not repaired:
            return 1
    elif getattr(args, "yes", False) or getattr(args, "receipt", None):
        print("error: --yes and --receipt require --repair", file=sys.stderr)
        return 2
    return doctor_mod.doctor_exit(config, as_json=args.json)


def cmd_init(args) -> int:
    return legacy_init.run(args)


def cmd_setup(args) -> int:
    from .setup_cli import run

    return run(args)


def _lifecycle_exit(result: bool | None) -> int:
    """The exit code of a Worker operation; None, an unconfirmed outcome, is never a plain failure."""
    return 0 if result is True else (probe_certainty.UNKNOWN_EXIT if result is None else 1)


def cmd_up(args) -> int:
    config = _require_config(args)
    # Run the start refusals that need no host before the pin probe, which reaches every host.
    if not lifecycle.start_preflight(config):
        return 1
    pincheck.warn_on_pin_mismatch(config, TORCHMONARCH_PIN)
    return _lifecycle_exit(lifecycle.up(config, sync=not args.no_sync))


def cmd_down(args) -> int:
    return _lifecycle_exit(lifecycle.down(_require_config(args)))


def cmd_restart(args) -> int:
    config = _require_config(args)
    if not lifecycle.start_preflight(config):
        return 1
    pincheck.warn_on_pin_mismatch(config, TORCHMONARCH_PIN)
    return _lifecycle_exit(lifecycle.restart(config, sync=not args.no_sync))


def cmd_reap(args) -> int:
    """Sweep actor processes that outlived their client.

    Needs no cluster.toml: a local-mode fleet spawns its actors from the
    ComfyUI process itself, so it has no hosts for `down` or `up` to iterate
    and this is its only sweep.
    """
    if not (math.isfinite(args.grace) and 0 <= args.grace <= REAP_GRACE_MAX_S):
        print(f"error: --grace must be between 0 and {REAP_GRACE_MAX_S} seconds (a day)",
              file=sys.stderr)
        return 2
    ok = actor_sweep.reap_command(
        _load_config(args), dry_run=args.dry_run, grace_s=args.grace)
    return 0 if ok else 1


def cmd_status(args) -> int:
    config = _require_config(args)
    rows, mesh_block = mesh_health_row.status_report(config, as_json=args.json)
    # A port another process holds is a Worker that cannot serve, and no row
    # at all for a configured host is a refused status (another account's entry).
    bad = [r for r in rows if r["loop"] == "stopped" or r["port"] in ("closed", "foreign")]
    if bad or (config.hosts and not rows) or mesh_health_row.doctor_verdict(mesh_block)[0] == "fail":
        return 1
    # Exit 0 requires an observed, healthy mesh. Missing ComfyUI or unreadable
    # loop/port state gets a separate unknown code, not a stopped or failed verdict.
    blind = [r for r in rows if "unknown" in (r["loop"], r["port"])]
    return (probe_certainty.UNKNOWN_EXIT
            if blind or mesh_health_row.unobserved(mesh_block) else 0)


def _cmd_gate_impl(args) -> int:
    """Gate the last-executed prompt without touching the user's workflow:
    pull it from /history, swap the sampler for the Identity Gate node in the
    API copy, queue, and report the verdict."""
    import json
    import urllib.request
    import uuid

    action = getattr(args, "gate_action", "list" if getattr(args, "list", False) else "last")
    if action == "list":  # disk-only: no driver, no probe
        from ..gate_audit import trust_rows
        from ..gate_contexts import context_label, latest_by_context
        from ..gate_ledger import GateLedger

        # One line per combination and context: a verdict holds in the context it was read in.
        latest = latest_by_context(trust_rows(GateLedger(args.report_dir).entries()))
        if not latest:
            print(f"no gate verdicts recorded yet ({args.report_dir})")
            return 0
        for (_key, context), e in latest.items():
            print(f"{e.get('verdict', '?'):12s} {e.get('model', '?'):45s} "
                  f"loras={e.get('loras', '?')} comfy={e.get('comfy', '?')} {e.get('time', '')} "
                  f"[{context_label(context)}]")
        return 0

    if getattr(args, "apply", False) and action != "repair":
        print("error: --apply needs --repair", file=sys.stderr)
        return 2
    if action == "repair":  # disk-only: no driver, no probe
        from . import gate_repair

        return gate_repair.repair(
            args.report_dir, apply=getattr(args, "apply", False))

    def fetch(target, timeout: float, whole: float = args.timeout):
        # ``timeout`` ends a silent driver, ``whole`` a reply in slow pieces.
        return loopback_http.read_json(target, timeout=timeout, whole=max(timeout, whole))

    args.host = _resolve_driver_host(args.host)
    base = f"http://{args.host}"
    newest = gate_last.latest_entry(fetch(f"{base}/history?max_items=1", 15))
    if newest is None:
        print("nothing in ComfyUI history; render your workflow once, then re-run")
        return 2
    run_id = uuid.uuid4().hex
    built = gate_last.identity_gate(gate_last.source_graph(newest[1]), run_id)
    if built is None:
        print("the last prompt has no DGX Monarch sampler node to gate")
        return 2
    _, prompt = built
    req = urllib.request.Request(f"{base}/prompt", data=json.dumps({"prompt": prompt}).encode(),
                                 headers={"Content-Type": "application/json"})
    pid = fetch(req, 60)["prompt_id"]
    print(f"gating the last prompt (id {pid}) ...")
    h = gate_last.wait_for_run(lambda left: fetch(f"{base}/history/{pid}", min(15.0, left), left), args.timeout)
    if h is None:
        print("gate timed out; check the driver log, or raise --timeout")
        return 2
    ok = h[pid].get("status", {}).get("status_str") == "success"
    report = _find_gate_report(args.report_dir, run_id)
    if not ok or report is None:
        print("gate run failed; check the driver log")
        return 2
    verdict = report.get("verdict")
    print(json.dumps(report, indent=1))
    print(f"VERDICT: {verdict}")
    return {"PASS": 0, "FAIL": 1}.get(verdict if isinstance(verdict, str) else "", 3)


def cmd_gate(args) -> int:
    """Run `dgxm gate`; a driver or network failure, or a JSON, key, type or value
    error in a response, prints one error and returns 2."""
    import http.client
    import json
    import urllib.error

    if not 1 <= args.timeout <= GATE_TIMEOUT_MAX_S:
        print(f"error: --timeout must be between 1 and {GATE_TIMEOUT_MAX_S} seconds (a day)",
              file=sys.stderr)
        return 2
    if args.host is not None and not _host_ok(args.host):
        return 2
    try:
        return _cmd_gate_impl(args)
    except (OSError, urllib.error.URLError, http.client.HTTPException, json.JSONDecodeError,
            KeyError, TypeError, ValueError) as exc:
        print(f"gate could not reach ComfyUI, or could not read its response or the gate ledger: {exc}",
              file=sys.stderr)
        return 2


# The entry choice and graph rewrite live in gate_last, which Studio shares.
_find_gate_report = gate_last.find_gate_report
_prompt_input = gate_last.prompt_input


def _host_ok(host: str) -> bool:
    """Print the refusal and return False for an explicit --host that is not HOST:PORT."""
    try:
        comfy_ports.checked_host(host)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return False
    return True


def _resolve_driver_host(host: str | None) -> str:
    """Return an explicit host as given; otherwise ask the shared schema-confirming local-driver probe."""
    return host or comfy_ports.resolve_driver_host(None, doctor_mod._find_comfy_ports())


def _driver_probe(host: str | None = None) -> tuple[str | None, bool]:
    """The driver that has this node pack loaded, and True when a driver confirmed or every candidate answered.

    An explicit host is checked first, but never suppresses local discovery: otherwise ``dgxm update
    --host <stopped-instance>`` could miss a different live driver that will retain the old modules.
    The second value keeps a box whose probe never answered apart from an idle one.
    """
    addresses = doctor_mod._find_comfy_ports()
    if not host and (gap := comfy_ports.scan_gap(addresses)):
        print(f"note: {gap}, so this check can miss a ComfyUI that uses another port than 8188 or 8191. "
              "Run this again with --host and the address it uses, whether it runs or is stopped", file=sys.stderr)
    return comfy_ports.driver_probe(host, addresses)


def cmd_top(args) -> int:
    """Live cluster dashboard (read-only; HTTP + sysfs, never a mesh client)."""
    if not poll_interval_is_valid(args.interval):
        print("error: --interval must be between 0.1 and 3600 seconds", file=sys.stderr)
        return 2
    if args.host is not None and not _host_ok(args.host):
        return 2
    try:
        from ..tui.app import run

        # Textual loads only when run() builds the app, so a missing [tui] extra can
        # raise from this call as well as from the import above.
        run(driver=_resolve_driver_host(args.host), interval=args.interval,
            replay=args.replay, record=args.record, theme=args.theme,
            config_path=getattr(args, "config", None))
    except ImportError as exc:
        print(f"dgxm top needs the TUI extra ({exc}). Use the constrained optional-extra installation "
              "procedure in docs/INSTALL.md with the Python that runs ComfyUI; preserve its working Torch build.")
        print("note: dgxm update installs with --no-deps, which keeps torch and NCCL in place "
              "and never adds this extra; install it once on each driver box")
        return 2
    except (OSError, ValueError) as exc:
        print(f"dgxm top could not start: {exc}", file=sys.stderr)
        return 2
    return 0


def cmd_install_service(args) -> int:
    return _lifecycle_exit(lifecycle.install_systemd(_require_config(args)))


def cmd_update(args) -> int:
    # The same HOST:PORT as gate and top; checked before any config or host is touched.
    if getattr(args, "host", None) is not None and not _host_ok(args.host):
        return 2
    if getattr(args, "verify", False):
        from .update_command import run_verified_update

        config = _require_config(args)
        repo = Path(__file__).resolve().parents[3]
        return run_verified_update(
            config,
            repo=repo,
            target_ref=args.target,
            assume_yes=bool(args.yes),
            driver_host=args.host,
            receipt_path=args.receipt,
            privileged_process_inspection=bool(getattr(args, "privileged_process_inspection", False)),
        )
    if args.target != DEFAULT_TARGET or args.yes or args.receipt or getattr(args, "privileged_process_inspection", False):
        print("error: --target, --yes, --receipt, and --privileged-process-inspection require --verify", file=sys.stderr)
        return 2
    return legacy_update.run(args, load_config=_load_config, driver_probe=_driver_probe)


def cmd_uninstall(args) -> int:
    # An installed Studio service would outlive the dgxm that removes it.
    from ..studio import unit as studio_unit

    studio = studio_unit.owned_unit_state()
    if studio in ("ours", "unknown"):
        print(("" if studio == "ours" else "note: ") + studio_unit.UNINSTALL_STUDIO_FIRST, file=sys.stderr)
        if studio == "ours":
            return 1
    config = _load_config(args)
    acted = config is not None and bool(config.hosts)
    ok: bool | None = True
    if config is not None and config.hosts and config.source:
        source = Path(config.source).expanduser().absolute()
        try:
            with SetupConfigLock(source):
                current = load_cluster_config(source)
                if current != config:
                    print("uninstall refused: the cluster config changed after it was loaded; nothing was removed",
                          file=sys.stderr)
                    return 1
                snapshot = read_snapshot(source)
                ok = _uninstall_cluster(config, source, snapshot)
        except (ClusterConfigError, OSError, SetupConfigLockUnavailable):
            print("uninstall refused: config serialization is unavailable; another config operation "
                  "may hold the lock, or the config could not be read again", file=sys.stderr)
            return 1
    elif config is not None and config.hosts:
        ok = _uninstall_cluster(config, None, None)
    if not acted:
        print("no cluster config was found; no worker services or units were changed.")
    elif ok:
        print("worker services and units removed. The node pack, venvs and models were left alone;")
        print("remove the custom_nodes/dgx-monarch checkout to finish uninstalling.")
    elif ok is None:
        print(
            "uninstall outcome unknown: a host did not answer or did not confirm its Worker stop or unit "
            "removal, so the config was kept; review the lines above, then run dgxm uninstall again once that "
            "host answers.",
            file=sys.stderr,
        )
    else:
        print(
            "uninstall incomplete: a worker service, unit or the config file could not be removed; "
            "review the errors above and retry.",
            file=sys.stderr,
        )
    return _lifecycle_exit(ok)


def _uninstall_cluster(config, source, snapshot) -> bool | None:
    """Refuse on every host first, then remove services and the bound config.

    The check of the units has to come before `down`, or a worker is already
    stopped and its generation record already cleared when it refuses. None means
    a host did not answer that check, or a stop or a removal was not confirmed.
    """
    removable = lifecycle.units_are_removable(config)
    if removable is not True:
        return removable
    stopped = lifecycle.down(config)
    if stopped is not True:
        return stopped
    ok = lifecycle.uninstall_systemd(config)
    if ok and source is not None and snapshot is not None:
        try:
            answer = ask(f"remove {source}? [y/N] ")
        except EOFError:
            print(f"\n{source} was kept: no answer could be read")
            return ok
        if answer.strip().lower() == "y" and not remove_exact_config(snapshot):
            print("could not remove the config: it changed after it was read, or its removal failed "
                  "or could not be verified", file=sys.stderr)
            return False
    return ok


def cmd_launcher(args) -> int:
    from .launcher import run

    return run(args)


def cmd_studio(args) -> int:
    from .studio_command import run

    return run(args)


def cmd_sol_install(args) -> int:
    from .sol_install import run

    return run(
        _require_config(args), apply=args.apply, plan=args.plan,
        plan_digest=args.plan_digest, allow_change=tuple(args.allow_change),
        idle_maintenance=args.idle_maintenance,
    )


def cmd_sol_smoke(args) -> int:
    from .sol_smoke import cmd_sol_smoke as run

    return run(_require_config(args), idle_maintenance=args.idle_maintenance, timeout_s=args.timeout_s)


def main(argv: list[str] | None = None) -> int:
    parser = arguments.build_parser({
        "version": cmd_version,
        "diagnostics": cmd_diagnostics,
        "launcher": cmd_launcher,
        "sol_install": cmd_sol_install,
        "sol_smoke": cmd_sol_smoke,
        "doctor": cmd_doctor,
        "init": cmd_init,
        "setup": cmd_setup,
        "up": cmd_up,
        "down": cmd_down,
        "reap": cmd_reap,
        "top": cmd_top,
        "gate": cmd_gate,
        "restart": cmd_restart,
        "status": cmd_status,
        "install_service": cmd_install_service,
        "update": cmd_update,
        "uninstall": cmd_uninstall,
        "studio": cmd_studio,
    })
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted before it finished; if it was changing something, its last step may be half done, "
              "and dgxm status shows which Workers run", file=sys.stderr)
        sys.excepthook = lambda *_error: None  # no stack; Python still ends by SIGINT, which callers look for
        raise


if __name__ == "__main__":
    raise SystemExit(main())
