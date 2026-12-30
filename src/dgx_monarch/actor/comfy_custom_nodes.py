"""Headless custom-node discovery for Comfy worker processes."""
from __future__ import annotations

import importlib.util
import os
import re
import sys
from typing import Any

from ..log import get_logger
from ..transfer_utils import failure_summary, safe_call
from .comfy_start import add_comfy_modules_path
from .server_stub import ensure_prompt_server_stub

log = get_logger(__name__)

# Read-only after import: default exclusions reused for every worker preload.
_SKIP_NODE_PACKS = {
    "ComfyUI-Manager",
    "comfyui-manager",
    "dgx-monarch",
}


# ComfyUI runs this file of every pack before it loads the packs (main.py). A
# Worker does not: such a script can install packages or change the process.
PRESTARTUP_FILE = "prestartup_script.py"
_PRESTARTUP_HINT = (
    f"this pack has a {PRESTARTUP_FILE}, which ComfyUI runs before it loads packs and a Worker "
    "does not run. If the import needs what that script sets up, the pack's samplers work only "
    "in ComfyUI's own sampling nodes"
)


def _package_or_prestartup_hint() -> str:
    return (f"{_PRESTARTUP_HINT}; if it needs a package, install the pack's requirements into this "
            f"python ({sys.executable})")


# Read here, and taken from the Worker's own file by worker_switches: a managed unit clears
# every variable set for it, so the hint names the file. One name or several with commas.
SKIP_ENV = "DGXM_SKIP_NODE_PACKS"
_SKIP_HINT = (f"write {SKIP_ENV}=<the pack's folder name> into ~/.config/dgx-monarch/worker.env on this "
              "box, give that file mode 0600 and reset the attached mesh, so the worker skips it")


def _import_hint(cause: ImportError, prestartup: bool = False) -> str:
    """The fix for one import failure, by what its words say happened."""
    also = f"; {_PRESTARTUP_HINT}" if prestartup else ""
    try:
        text = str(cause)
    except BaseException:
        text = ""
    circular = re.search(r"partially initialized module '([^']+)'", text)
    if circular or "circular import" in text:
        module = circular.group(1) if circular else "a module"
        return (
            f"a circular import: {module} was imported while it was still loading. That is a "
            "load-order fault, not a missing package, so installing requirements does not fix it. "
            "Where the module is ComfyUI's own (comfy_extras), the Worker's load of ComfyUI's "
            "extras failed first and its journal line says why; otherwise report it to the pack, "
            f"or {_SKIP_HINT}{also}"
        )
    missing_name = re.search(r"cannot import name '([^']+)' from '([^']+)'", text)
    if missing_name:
        name, module = missing_name.groups()
        return (
            f"the installed {module} has no {name}, so the pack expects another version of it; "
            f"install the pack's own requirements into this python ({sys.executable}), or update "
            f"ComfyUI where the module is ComfyUI's{also}"
        )
    if "shared object file" in text or "undefined symbol" in text:  # the dynamic loader's own words
        return (
            "a compiled extension failed to load; reinstall or rebuild it for this python "
            f"({sys.executable}) and its CUDA{also}"
        )
    if prestartup:
        return _package_or_prestartup_hint()
    return (
        "a python dependency is missing in the worker env; install the "
        f"pack's requirements into this python ({sys.executable})"
    )


def preload_failure_hint(exc: BaseException, prestartup: bool = False) -> str:
    """Name the likely fix for a worker-side custom-node import failure, by its cause.

    ``prestartup`` says the pack has a script ComfyUI ran first and this Worker
    did not. That can be behind any of these failures, so every hint then names
    the script, and it takes the place of the hint for a missing requirement.
    """
    seen: set[int] = set()
    cause: BaseException | None = exc
    stub_gap = False
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, ImportError):
            return _import_hint(cause, prestartup)
        if isinstance(cause, AttributeError):
            try:
                stub_gap = stub_gap or "PromptServer" in str(cause)
            except BaseException:
                pass
        try:
            linked = cause.__cause__
            cause = linked if linked is not None else cause.__context__
        except BaseException:
            break
    if stub_gap:
        return (
            "the pack uses PromptServer surface the worker's headless stub does not "
            "implement; report it or extend _HeadlessPromptServer (actor/server_stub.py)"
            + (f"; {_PRESTARTUP_HINT}" if prestartup else "")
        )
    if prestartup:
        return _package_or_prestartup_hint()
    return _SKIP_HINT


def preload_builtin_extras() -> None:
    """Load ComfyUI's built-in extra nodes with ComfyUI's own loader. Never raises.

    ComfyUI's startup (``nodes.init_extra_nodes``) loads every ``comfy_extras``
    module before the first custom pack, and packs rely on that order. A pack
    that imports ``comfy_extras.nodes_latent`` first meets a circular import
    inside ComfyUI's own extras (``nodes_latent`` imports
    ``nodes_post_processing``, which imports back from ``nodes_latent``), so
    it loads in ComfyUI and fails in a Worker that skipped this step. The
    Worker runs the same two steps ComfyUI runs before its packs, so the same
    modules are in the same state when the packs load. A file that fails here
    fails in ComfyUI too, and is named once.
    """
    try:
        import asyncio

        import nodes

        steps = [getattr(nodes, name, None) for name in ("init_public_apis", "init_builtin_extra_nodes")]

        async def run() -> list:
            failed: list = []
            for step in steps:
                if step is not None:
                    failed = await step() or []
            return list(failed)

        failed = asyncio.run(run())
    except Exception as exc:
        safe_call(log.warning, "ComfyUI's built-in extra nodes were not loaded before the custom node "
                  "packs (%s); a pack that imports one of them may fail here", failure_summary(exc))
        return
    if failed:
        safe_call(log.info, "%d of ComfyUI's built-in extra node files did not import in the worker, as "
                  "ComfyUI reports at its own start: %s", len(failed), ", ".join(str(name) for name in failed))


class _PolicyUnavailable(Exception):
    """This ComfyUI build requires a pack policy, and it could not be applied or asked."""


def _pack_policy() -> Any:
    """ComfyUI's pack policy where this build requires one, set up as main.py does, else None.

    A build an organization ships can refuse packs by a signed policy, and ComfyUI
    then asks it before every pack. A stock build requires none, and a ComfyUI
    without the module has none.
    """
    try:
        import app.governance as governance
    except ModuleNotFoundError as exc:
        if exc.name in ("app", "app.governance"):
            return None
        raise _PolicyUnavailable(failure_summary(exc)) from exc
    except Exception as exc:
        raise _PolicyUnavailable(failure_summary(exc)) from exc
    if not getattr(governance, "GOVERNANCE_REQUIRED", False):
        return None
    try:
        governance.initialize()
    except SystemExit as exc:  # how ComfyUI ends its own start here, after it logged the cause
        raise _PolicyUnavailable("ComfyUI's own line above says why") from exc
    except Exception as exc:
        raise _PolicyUnavailable(failure_summary(exc)) from exc
    return governance


def _policy_refusal(policy: Any, module_path: str) -> str | None:
    """Why the policy refuses this pack, or None when it may load."""
    try:
        refusal = policy.pack_refusal(module_path)
    except Exception as exc:
        raise _PolicyUnavailable(failure_summary(exc)) from exc
    return None if refusal is None else str(refusal)


def load_custom_node_modules() -> None:
    """Import host custom-node packs, unless this ComfyUI build's pack policy cannot be asked."""
    try:
        _load_packs()
    except _PolicyUnavailable as exc:
        safe_call(
            log.error,
            "this ComfyUI build requires its organization's custom-node policy, and this Worker could "
            "not apply it (%s), so it loads no further custom node pack; a sampler or guider from a "
            "pack does not work here until it can (docs/TROUBLESHOOTING.md #11)",
            exc,
        )


def _load_packs() -> None:
    """Import host custom-node packs under ComfyUI's exact module keys.

    ComfyUI's built-in extra nodes load first, as ComfyUI loads them before
    its packs (``preload_builtin_extras``), once and only when a pack will
    load: about 1.7 s on a Spark's CPU, which a host with no pack does not pay.
    ComfyUI's ``comfy`` folder goes on ``sys.path`` between the two, also as
    ComfyUI has it (``comfy_start.add_comfy_modules_path``).
    """
    if os.environ.get("DGXM_NO_CUSTOM_NODES"):
        safe_call(
            log.info,
            "custom node preload disabled by DGXM_NO_CUSTOM_NODES",
        )
        return
    try:
        import folder_paths

        bases = folder_paths.get_folder_paths("custom_nodes")
    except Exception as exc:
        safe_call(
            log.warning,
            "custom node preload skipped (%s)",
            failure_summary(exc),
        )
        return

    ensure_prompt_server_stub()
    extras_loaded = False
    skip = _SKIP_NODE_PACKS | {
        value.strip()
        for value in os.environ.get(SKIP_ENV, "").split(",")
        if value.strip()
    }
    eligible = 0
    already_loaded = 0
    refused = 0
    policy = None
    failed = 0
    loaded = 0
    for base in bases:
        if not os.path.isdir(base):
            continue
        for entry in sorted(os.listdir(base)):
            if (
                entry.startswith((".", "__"))
                or entry.endswith(".disabled")
                or entry in skip
            ):
                continue
            module_path = os.path.join(base, entry)
            if os.path.isfile(module_path) and module_path.endswith(".py"):
                sys_name = os.path.splitext(module_path)[0]
                init_file = module_path
            elif os.path.isdir(module_path) and os.path.isfile(
                os.path.join(module_path, "__init__.py")
            ):
                sys_name = module_path.replace(".", "_x_")
                init_file = os.path.join(module_path, "__init__.py")
            else:
                continue
            eligible += 1
            if sys_name in sys.modules:
                already_loaded += 1
                continue
            if not extras_loaded:
                policy = _pack_policy()
                preload_builtin_extras()
                add_comfy_modules_path()
                extras_loaded = True
            if policy is not None and (refusal := _policy_refusal(policy, module_path)) is not None:
                refused += 1
                safe_call(log.warning, "%s This Worker does not load it either.", refusal)
                continue
            try:
                make_spec = (importlib.util.spec_from_file_location if policy is None
                             else policy.pack_module_spec)
                spec = make_spec(sys_name, init_file)
                if spec is None or spec.loader is None:
                    raise ImportError(
                        f"could not construct an import spec for custom node {init_file}"
                    )
                module = importlib.util.module_from_spec(spec)
                sys.modules[sys_name] = module
                spec.loader.exec_module(module)
                loaded += 1
            except BaseException as exc:
                sys.modules.pop(sys_name, None)
                if not isinstance(exc, Exception):
                    raise
                failed += 1
                try:
                    log.warning(
                        "custom node pack %s failed to import in the worker (%s); "
                        "its samplers/guiders will not deserialize here and its "
                        "sampler/scheduler names will not resolve "
                        "(docs/TROUBLESHOOTING.md #11); %s",
                        entry,
                        failure_summary(exc),
                        preload_failure_hint(
                            exc, os.path.isfile(os.path.join(module_path, PRESTARTUP_FILE))),
                    )
                except BaseException:
                    pass
    if loaded:
        safe_call(
            log.info,
            "preloaded %d custom node pack(s) for by-reference deserialization",
            loaded,
        )
    elif eligible == 0:
        safe_call(
            log.info,
            "custom node preload found no eligible packs; custom-node "
            "directories were empty or every entry was skipped/disabled",
        )
    else:
        safe_call(
            log.info,
            "preloaded 0 custom node pack(s) for by-reference deserialization "
            "(%d already loaded, %d failed%s)",
            already_loaded,
            failed,
            f", {refused} refused by this ComfyUI build's policy" if refused else "",
        )
