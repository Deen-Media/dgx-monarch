"""Argument parser for the lightweight :command:`dgxm` entry point."""
from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping

from ..restart_words import OTHERS_FIRST
from . import json_report
from .update_types import DEFAULT_TARGET

Command = Callable[[argparse.Namespace], int]


def build_parser(commands: Mapping[str, Command]) -> argparse.ArgumentParser:
    """Build the public CLI while command implementations stay in leaf modules."""
    parser = argparse.ArgumentParser(
        prog="dgxm",
        description="dgx-monarch cluster CLI. To bring up a cluster, install the pack, run setup, "
        "then doctor.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="cluster.toml path (default: the first that exists of $DGXM_CLUSTER_TOML if set, "
        "./cluster.toml and ~/.config/dgx-monarch/cluster.toml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "version", help="print the dgx-monarch version and its torchmonarch pin"
    ).set_defaults(func=commands["version"])
    diagnostics = sub.add_parser("diagnostics", help="capture bounded sanitized telemetry without changing runtime state")
    diagnostics.add_argument(
        "--host",
        default=None,
        help="existing ComfyUI HOST:PORT, the port required (default: a local driver, your account's first, then one "
        "with a live mesh; else 127.0.0.1:8188)",
    )
    diagnostics.add_argument("--duration-s", type=float, default=30, help="capture window, 0.1-300 seconds")
    diagnostics.add_argument("--max-events", type=int, default=4096, help="maximum retained phase events, 1-20000")
    diagnostics.add_argument("--max-bytes", type=int, default=1048576, help="artifact byte limit, 65536-8388608")
    diagnostics.add_argument("--output", help="new private JSON artifact in an existing directory")
    diagnostics.add_argument("--capabilities", action="store_true", help="show support and exact-runtime limitations without connecting")
    diagnostics.set_defaults(func=commands["diagnostics"])
    p_launcher = sub.add_parser("launcher", help="plan a local environment-bound dgxm launcher; --apply installs it")
    p_launcher.add_argument("--executable", required=True, help="absolute path to the selected environment's dgxm")
    p_launcher.add_argument("--cluster-config", required=True, help="absolute cluster config path to bind")
    p_launcher.add_argument("--destination", default="~/.local/bin/dgxm", help="absolute launcher path (default: ~/.local/bin/dgxm)")
    launcher_mode = p_launcher.add_mutually_exclusive_group()
    launcher_mode.add_argument("--apply", action="store_true", help="install the reviewed launcher locally")
    launcher_mode.add_argument("--check", action="store_true", help="validate and show the local plan without writing (default)")
    p_launcher.set_defaults(func=commands["launcher"])
    p_sol = sub.add_parser("sol-install", help="plan optional Sol-Attention packages on every configured Worker host")
    p_sol.add_argument("--apply", action="store_true", help="apply an exact reviewed package plan")
    p_sol.add_argument("--plan", default=None, help="private plan token to inspect or apply")
    p_sol.add_argument("--plan-digest", default=None, help="exact digest printed for the reviewed fleet plan")
    p_sol.add_argument("--allow-change", action="append", default=[], metavar="DISTRIBUTION",
                       help="explicitly permit a named existing compiler dependency to change; core runtime stays protected")
    p_sol.add_argument("--idle-maintenance", action="store_true",
                       help="authorize package mutation during idle maintenance; live idle checks still apply")
    p_sol.set_defaults(func=commands["sol_install"])
    p_sol_smoke = sub.add_parser("sol-smoke", help="explicit model-free Sol GPU compilation and dense-control check on every host")
    p_sol_smoke.add_argument("--idle-maintenance", action="store_true",
                             help="authorize this GPU check during idle maintenance; never implied by Doctor")
    p_sol_smoke.add_argument("--timeout-s", type=int, default=300, help="per-host compilation/execution deadline (default: 300)")
    p_sol_smoke.set_defaults(func=commands["sol_smoke"])
    p_doctor = json_report.subcommand(
        sub, "doctor", "run preflight checks on the driver and every host"
    )
    p_doctor.add_argument(
        "--repair",
        action="store_true",
        help="set cluster.toml to mode 0600 (the only allowlisted repair), then run the checks",
    )
    p_doctor.add_argument(
        "--yes", action="store_true", help="apply the repair without asking"
    )
    p_doctor.add_argument(
        "--receipt", default=None, help="absolute path for the sanitized repair receipt"
    )
    p_doctor.set_defaults(func=commands["doctor"])
    sub.add_parser("init", help="write cluster.toml interactively (legacy; use setup)").set_defaults(
        func=commands["init"]
    )

    p_setup = sub.add_parser(
        "setup", help="probe the hosts you name and print the plan; --apply applies it"
    )
    p_setup.add_argument(
        "--host",
        action="append",
        default=[],
        help="a host as NAME,FABRIC_IP[,GPUS[,SSH_USER[,COMFY_DIR]]] (repeatable; omit to be asked)",
    )
    p_setup.add_argument("--client-ip", default=None, help="the driver's fabric IP, as a literal address")
    p_setup.add_argument(
        "--profile", choices=("safe", "balanced", "advanced"), default="balanced"
    )
    p_setup.add_argument("--fabric-profile", default=None)
    p_setup.add_argument("--python-bin", default="python3")
    p_setup.add_argument("--ssh-key", default="")
    p_setup.add_argument("--comfy-dir", default="")
    p_setup.add_argument(
        "--artifact",
        action="append",
        default=[],
        help="a path relative to ComfyUI whose bytes must match on every host (repeatable)",
    )
    p_setup.add_argument(
        "--output",
        dest="setup_config_path",
        default=None,
        help="where to write cluster.toml (default: --config, else ~/.config/dgx-monarch/cluster.toml)",
    )
    p_setup.add_argument("--apply", action="store_true", help="apply the plan (asks first unless --yes)")
    p_setup.add_argument("--yes", action="store_true", help="with --apply, skip the confirmation prompt")
    p_setup.add_argument(
        "--acknowledge-trusted-fabric",
        action="store_true",
        help="confirm the dedicated fabric is source-restricted to trusted peers",
    )
    p_setup.add_argument(
        "--install-service",
        action="store_true",
        help="install the worker service as a systemd user unit, but do not enable or start it",
    )
    p_setup.add_argument(
        "--start-worker-service",
        action="store_true",
        help="allow setup to enable and start the worker service; needs --install-service, "
        "and --verify needs this flag",
    )
    p_setup.add_argument(
        "--privileged-process-inspection",
        action="store_true",
        help="use the root process-inspection helper an administrator already started (docs/INSTALL.md)",
    )
    p_setup.add_argument(
        "--verify",
        action="store_true",
        help="after setup starts the workers, run doctor, then the attach, NCCL and source smoke",
    )
    p_setup.add_argument("--receipt", default=None, help="absolute path for the sanitized receipt")
    p_setup.add_argument(
        "--json", action="store_true", help="print the sanitized plan and result as JSON (an apply needs --yes)"
    )
    p_setup.set_defaults(func=commands["setup"])

    p_up = sub.add_parser(
        "up", help="sync the package, then start the worker service on every host, restarting one that already "
        f"runs; first {OTHERS_FIRST}"
    )
    p_up.add_argument(
        "--no-sync", action="store_true", help="skip rsyncing the package to hosts"
    )
    p_up.set_defaults(func=commands["up"])

    sub.add_parser(
        "down", help="stop the worker service and its actors on every host"
    ).set_defaults(func=commands["down"])

    p_reap = sub.add_parser(
        "reap", help="kill actor processes that outlived their client, on every host and this box"
    )
    p_reap.add_argument("--dry-run", action="store_true", help="print the plan, signal nothing")
    p_reap.add_argument(
        "--grace",
        type=float,
        default=0.0,
        help="only processes orphaned this many seconds, or alive that long "
        "when nothing recorded a dwell clock for them; 0 to 86400 (a day)",
    )
    p_reap.set_defaults(func=commands["reap"])

    p_top = sub.add_parser("top", help="live cluster dashboard (UMA pool, rails, renders, gates)")
    p_top.add_argument(
        "--host",
        default=None,
        help="driver ComfyUI HOST:PORT, the port required (default: a local driver, your account's first, then one "
        "with a live mesh; else 127.0.0.1:8188)",
    )
    p_top.add_argument(
        "--interval", type=float, default=1.0, help="seconds between polls, 0.1 to 3600 (default: 1)"
    )
    p_top.add_argument("--replay", default=None, help="play back a recorded .jsonl file instead of live data")
    p_top.add_argument("--record", default=None, help="also append every tick to this .jsonl file")
    p_top.add_argument("--theme", default="spark", choices=["spark", "ember", "mono"])
    p_top.set_defaults(func=commands["top"])

    p_gate = sub.add_parser(
        "gate", help="identity-gate the last prompt you ran; your workflow is not changed"
    )
    p_gate.add_argument(
        "--host",
        default=None,
        help="driver ComfyUI HOST:PORT, the port required (default: a local driver, your account's first, then one "
        "with a live mesh; else 127.0.0.1:8188)",
    )
    p_gate.add_argument(
        "--report-dir",
        default=os.path.expanduser("~/ComfyUI/output"),
        help="ComfyUI output directory that holds the gate ledger and reports",
    )
    p_gate.add_argument("--timeout", type=int, default=1800,
                        help="seconds to wait for the gate run, 1 to 86400 (a day; default: 1800)")
    gate_action = p_gate.add_mutually_exclusive_group()
    gate_action.add_argument(
        "--last",
        dest="gate_action",
        action="store_const",
        const="last",
        help="gate the most recent prompt (default)",
    )
    gate_action.add_argument(
        "--list",
        dest="gate_action",
        action="store_const",
        const="list",
        help="print the newest recorded verdict for each gate key and exit",
    )
    gate_action.add_argument(
        "--repair",
        dest="gate_action",
        action="store_const",
        const="repair",
        help="list open RETESTING rows that no terminal row superseded",
    )
    p_gate.add_argument(
        "--apply",
        action="store_true",
        help="with --repair, append the missing terminal INCONCLUSIVE rows",
    )
    p_gate.set_defaults(func=commands["gate"], gate_action="last")

    p_restart = sub.add_parser(
        "restart",
        help=f"run down, then up; if a stop fails, the Workers it stopped are started again; first {OTHERS_FIRST}",
    )
    p_restart.add_argument("--no-sync", action="store_true")
    p_restart.set_defaults(func=commands["restart"])

    json_report.subcommand(
        sub, "status", "show each host's worker service and listener, and the attached mesh"
    ).set_defaults(func=commands["status"])
    sub.add_parser(
        "install-service",
        help="install, enable and start the worker service as a systemd user unit on every host, restarting one "
        f"that already runs; first {OTHERS_FIRST}",
    ).set_defaults(func=commands["install_service"])
    p_update = sub.add_parser(
        "update",
        help=f"pull, reinstall and restart worker services, then run doctor; first {OTHERS_FIRST}; "
        "--verify stages and proves an exact release",
    )
    p_update.add_argument(
        "--host",
        default=None,
        help="ComfyUI HOST:PORT, the port required, to check first; the update refuses while a driver runs there "
        "(local ports are checked too), and with --verify an explicit --host always refuses",
    )
    p_update.add_argument(
        "--verify",
        action="store_true",
        help="stage an exact release on every host and verify it before declaring success",
    )
    p_update.add_argument(
        "--target", default=DEFAULT_TARGET, help="exact commit or ref for --verify (default: origin default branch)"
    )
    p_update.add_argument(
        "--yes", action="store_true", help="with --verify, activate the staged release without asking"
    )
    p_update.add_argument("--privileged-process-inspection", action="store_true",
                         help="with --verify, require existing read-only root inspectors on every host")
    p_update.add_argument("--receipt", default=None, help="absolute path for the sanitized --verify receipt")
    p_update.set_defaults(func=commands["update"])
    sub.add_parser(
        "uninstall",
        help="stop and remove the worker services and units, and offer to delete cluster.toml; "
        "models and venvs stay",
    ).set_defaults(func=commands["uninstall"])
    _add_studio(sub, commands["studio"])
    return parser


def _add_studio(sub, command: Command) -> None:
    """``dgxm studio`` and its five actions.

    Every default is a constant, because inventory discovery records it. Each
    ``--config`` uses SUPPRESS, so the global ``--config`` (and the launcher
    wrapper that prepends it) stays in force unless one is typed after the
    word it belongs to.
    """
    studio = sub.add_parser("studio", help="start Studio with settings from cluster.toml, or manage its user service")
    studio.add_argument("--config", default=argparse.SUPPRESS,
                        help="cluster.toml to read instead of the usual search; the same as dgxm --config")
    studio.add_argument("--driver", default=None, help="driver origin to use instead of [studio] driver")
    studio.add_argument("--state-dir", default=None,
                        help="absolute state directory to use instead of the default")
    studio.add_argument("--allow-management", action="store_true",
                        help="authorize individually confirmed owner management operations; "
                        "the token is then typed into the page, never sent by link")
    studio.add_argument("--no-open", action="store_true", help="print the sign-in link and never start a browser")
    studio.set_defaults(func=command, studio_action=None)
    actions = studio.add_subparsers(dest="studio_action", required=False)
    up = actions.add_parser("up", help="install dgxm-studio.service with settings from cluster.toml, "
                            "then start or restart it")
    up.add_argument("--config", default=argparse.SUPPRESS,
                    help="cluster.toml to write into the service instead of the usual search")
    up.add_argument("--allow-management", dest="up_allow_management", action="store_true",
                    help="write --allow-management into the service; its token is then code execution "
                    "as the worker account on every host")
    actions.add_parser("down", help="stop and remove the dgxm-studio user service; Studio's records stay")
    actions.add_parser("open", help="print the sign-in link of the running Studio and open it "
                       "when this session has a display")
    token = actions.add_parser("token", help="print where the running Studio keeps its owner token")
    token_mode = token.add_mutually_exclusive_group()
    token_mode.add_argument("--value", action="store_true", help="print the token itself; terminal only")
    token_mode.add_argument("--rotate", action="store_true",
                            help="restart dgxm-studio.service and read its new token")
    tunnel = actions.add_parser("tunnel", help="print the ssh command that brings the Studio port "
                                "to another computer, and the address to browse there")
    tunnel.add_argument("--config", default=argparse.SUPPRESS, help="cluster.toml to read the Studio port from")
    tunnel.add_argument("host", nargs="?", default=None, metavar="HOST",
                        help="SSH destination of the Studio host, as [user@]host; inside an SSH session "
                        "the default is the address you connected to")
    tunnel.add_argument("--port", type=int, default=None, help="Studio port (default: [studio] port, then 8220)")
    tunnel.add_argument("--run", action="store_true", help="run the ssh command instead of printing it")
