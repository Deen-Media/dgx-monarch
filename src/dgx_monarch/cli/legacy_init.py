"""Compatibility implementation for the original interactive ``dgxm init``."""
from __future__ import annotations

import functools
import os
import shlex
from pathlib import Path

from ..config import (
    FABRIC_PROFILES,
    find_config_path,
    is_literal_ip,
    load_cluster_config,
    render_cluster_toml,
)
from ..config_schema import ClusterConfigError, home_path, validate_ssh_host
from ..constants import DEFAULT_NCCL_MASTER_PORT, DEFAULT_WORKER_PORT
from ..restart_words import OTHERS_FIRST
from . import lifecycle, probe_certainty
from .ask import ask
from .setup_config_carry import review_replacement
from .setup_config_io import apply_config, private_roundtrip, read_snapshot, rollback_config
from .setup_config_lock import SetupConfigLock, SetupConfigLockUnavailable
from .setup_config_transaction import ConfigTransaction
from .setup_config_types import ConfigFileRefused

# `dgxm up` and `dgxm install-service` start a loop that already runs again, so both questions say it.
_ENDS_RENDERS = "(a Worker that already runs is restarted, which ends every render on it)"


def _reason(exc: Exception) -> str:
    """The loader's sentence without the file name it starts with (a private temporary)."""
    text = str(exc)
    return text.split(": ", 1)[1] if text.startswith(os.sep) and ": " in text else text


def dgxm_command(dest: Path) -> str:
    """The command that reads the config just written: plain ``dgxm`` where its own search finds that file."""
    try:
        found = find_config_path()
        if found is not None and found.samefile(dest):
            return "dgxm"
    except (ClusterConfigError, OSError):
        pass  # the search ends at another file, which it cannot read
    return f"dgxm --config {shlex.quote(str(dest))}"


def run(args: object) -> int:
    """Generate the legacy config; new installations should use ``setup``."""
    try:
        return _run(args)
    except EOFError:
        print("\naborted: no answer could be read, so nothing was written; run `dgxm init` in a terminal")
        return 2


def _run(args: object) -> int:
    print("dgx-monarch cluster init. Enter hosts in rank order; the first host is the NCCL master.")
    hosts: list[tuple[str, str, int]] = []
    while True:
        name = ask(f"host {len(hosts)} ssh name/IP (empty to finish): ").strip()
        if not name:
            if hosts:
                break
            print("enter at least one host")
            continue
        try:  # the loader's own check, so a name it refuses is asked again here
            validate_ssh_host(name, "host name", Path("cluster.toml"))
        except ClusterConfigError as exc:
            print(f"  {exc}")
            continue
        while True:
            fabric_ip = ask(f"  fabric IP for {name} (worker bind + NCCL): ").strip() or name
            if is_literal_ip(fabric_ip):
                break
            print(
                f"  {fabric_ip!r} is not a literal IP; worker bind addresses must be "
                "fabric IPs, never hostnames (docs/CLUSTER.md)"
            )
        while True:
            gpus_raw = ask("  gpus [1]: ").strip() or "1"
            try:
                gpus = int(gpus_raw)
                if gpus <= 0:
                    raise ValueError
                break
            except ValueError:
                print(f"  {gpus_raw!r} is not a positive GPU count (e.g. 1)")
        hosts.append((name, fabric_ip, gpus))

    profiles = ", ".join(FABRIC_PROFILES)
    while True:
        profile = ask(f"fabric profile [{profiles}] (default generic-roce): ").strip() or "generic-roce"
        if profile in FABRIC_PROFILES:
            break
        print(f"  unknown profile {profile!r}; choose one of: {profiles}")
    while True:
        client_ip = ask("driver fabric IP (client_bind; empty = first host's IP): ").strip() or hosts[0][1]
        if is_literal_ip(client_ip):
            break
        print(f"  {client_ip!r} is not a literal IP (the client advertises this address)")
    python_bin = ask("worker python (venv with torchmonarch+comfy deps) [python3]: ").strip() or "python3"
    ssh_key = ask("ssh key path (empty = default agent/keys): ").strip()
    print("worker transports have no peer authentication: a client that reaches the fabric can "
          "execute actor code (SECURITY.md).")
    acknowledgement = ask(
        "after source-restricting all traffic on the dedicated fabric to trusted "
        "driver/cluster peers, type trusted_fabric: "
    ).strip()
    if acknowledgement != "trusted_fabric":
        print("aborted: network isolation was not acknowledged")
        return 2

    config_arg = getattr(args, "config", None)
    try:  # as a relative path a ~name that no account has would name a new folder of that name here
        selected = home_path(config_arg, "--config") if config_arg else Path.home() / ".config" / "dgx-monarch" / "cluster.toml"
    except ClusterConfigError as exc:
        print(f"aborted: {exc}")
        return 2
    dest = Path(os.path.abspath(os.fspath(selected)))
    try:
        snapshot = read_snapshot(dest)
    except ConfigFileRefused as exc:
        by_path = "run `dgxm --config PATH init` with its real path"
        print(f"aborted: {exc}; {exc.next_step('dgxm init', by_path)}")
        return 1
    except OSError:
        print("aborted: the config destination could not be inspected safely")
        return 1
    try:
        # The whole file goes through the loader before anything is published,
        # so a config that would not load never replaces an earlier one.
        review = review_replacement(
            functools.partial(
                render_cluster_toml,
                hosts=hosts,
                client_ip=client_ip,
                fabric_profile=profile,
                master_addr=hosts[0][1],
                master_port=DEFAULT_NCCL_MASTER_PORT,
                ssh_key=ssh_key,
                worker_port=DEFAULT_WORKER_PORT,
                python_bin=python_bin,
                transport_security=acknowledgement,
            ), snapshot, [name for name, _ip, _gpus in hosts])
        private_roundtrip(review.text)
    except (ClusterConfigError, ValueError) as exc:
        print(f"aborted: the config would not load, so nothing was written: {_reason(exc)}")
        return 2
    except OSError as exc:
        print(f"aborted: the config could not be checked before writing, so nothing was written: {exc}")
        return 1
    if snapshot.existed:
        print(f"what changes in {dest}:")
        print(review.diff.rstrip("\n") or "(no config changes)")
        for note in review.notes():
            print(note)
        if ask(f"{dest} exists. Overwrite? [y/N] ").strip().lower() != "y":
            print("aborted")
            return 1
    # A new installation has no Worker to end; behind an earlier config some may run.
    first = f"{OTHERS_FIRST}, then " if snapshot.existed else ""
    transaction = ConfigTransaction(dest, review.text, snapshot, apply_config)
    try:
        with SetupConfigLock(dest):
            try:
                mutation = transaction.publish()
            except BaseException:
                recovered = transaction.recover_mutation()
                if recovered is not None:
                    rollback_config(recovered)
                raise
            if not mutation.durable:
                if not rollback_config(mutation):
                    print("aborted: config durability was not confirmed and rollback is uncertain")
                else:
                    print("aborted: config durability was not confirmed")
                return 1
            try:
                config = load_cluster_config(dest)
            except ClusterConfigError as exc:  # the file changed after the check above
                restored = rollback_config(mutation)
                print(f"aborted: the written config did not load ({_reason(exc)}); "
                      + ("the earlier state is restored" if restored else "restoring the earlier state is uncertain"))
                return 1
            dgxm = dgxm_command(dest)
            print(f"wrote {dest}" + (f"; the earlier file is kept as {mutation.backup_path}" if mutation.backup_path else ""))

            try:
                install = ask(
                    f"install and start the worker services as systemd user units now {_ENDS_RENDERS}? [y/N] "
                ).strip().lower() == "y"
                start = not install and ask(
                    "start the worker service now, through its systemd unit if one exists, else nohup "
                    f"{_ENDS_RENDERS}? [Y/n] "
                ).strip().lower() in ("", "y")
            except EOFError:
                print(f"\nno answer could be read: {dest} is written, and no worker service was installed or "
                      f"started; next: {first}{dgxm} up && {dgxm} doctor && {dgxm} status")
                return 2
            settled: bool | None = True
            if install:
                settled = lifecycle.install_systemd(config)
            elif start:
                settled = lifecycle.up(config)
            if settled is None:
                print(f"the worker start is not confirmed and may still finish; read `{dgxm} status` before you "
                      "start it again")
                return probe_certainty.UNKNOWN_EXIT
            if not settled:
                print(f"worker setup failed; fix the error above, then {first}run `{dgxm} install-service` "
                      f"or `{dgxm} up`")
                return 1
    except SetupConfigLockUnavailable as exc:
        print(f"aborted: {exc}")
        return 1
    except OSError:
        print("aborted: the config changed or could not be published safely")
        return 1
    if install:
        print(f"next: {dgxm} doctor && {dgxm} status (the systemd worker units are already active)")
    elif start:
        print(f"next: {dgxm} doctor && {dgxm} status (the worker services already run)")
    else:
        print(f"next: {first}{dgxm} up && {dgxm} doctor && {dgxm} status")
    return 0
