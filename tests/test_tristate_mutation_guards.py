"""Keep observed yes, observed no and unobserved distinct before mutation.

Stop, restart, pull, pin and bind decisions must not treat a failed probe as an
observed absence. For example, a driver timeout cannot authorize an update, and
an unanswered SSH request cannot authorize restarting persistent Worker services.

These source scans reject helpers and call sites that collapse probe results
to booleans, while allowing reviewed predicates about static properties.
"""

from __future__ import annotations

import ast
import functools
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "dgx_monarch"

# The two probes that answer "is the driver up" and "is this loop up".
_ACTIVITY_MODULES = ("cli/comfy_ports.py", "cli/worker_health.py")

# Studio drives stop, restart, update and package changes from a browser. Every
# module in it is a sink, and what its commands report is read as they document.
_STUDIO = "studio/"

# The folders scanned for a collapsing call before a stop, pull, pin, install or
# restart. Everything that changes a machine lives in one of the two: the
# updater, the setup services, the Worker lifecycle and the actor reaper in
# `cli/`. Whole folders, so a new module is scanned from its first day; a module
# elsewhere is scanned once it imports from `cli/`, as the automatic restart does.
_MUTATION_SINK_TREES = ("cli/", _STUDIO)

# A helper spelled this way answers a yes/no question about a live thing.
_COLLAPSING = re.compile(r"^_?(running_\w+|is_\w+|healthy)$")

# Legitimate non-mutation readers. Every entry is a predicate about something
# static, never about whether a driver or a loop is alive, so none of them can
# collapse a probe. Adding a name here is the reviewed way past the guard.
_NON_MUTATION_READERS = frozenset({
    "is_dir",     # pathlib: this checkout carries a .git directory
    "is_file",    # pathlib: this checkout carries a pyproject.toml
    "is_local",   # lifecycle_host: which host this process is, not who is up
    "_is_local",  # the same function under the alias lifecycle.py imports
    "is_absolute",     # pathlib: the spelling of a path, not a live process
    "is_relative_to",  # pathlib: one path lies under another, by spelling
    "is_symlink",      # pathlib: a file's type on disk, not a live process
    "is_api_prompt",   # studio.workflows: the shape of a JSON document
    "is_link",         # studio.widget_values: the [node_id, slot] shape of a prompt value
    "_is_widget",      # studio.widget_values: whether a schema row draws a widget
    "_is_combo",       # studio.widget_values: whether a schema row is a list of choices
    "is_widget",       # studio.subgraph_compile: whether a saved inner socket is marked as a widget
    "is_integer",      # float: whether a number is whole
    "is_set",          # threading.Event: a flag this process sets itself
    "is_available",    # torch.cuda: whether this process has a CUDA device
    "is_literal_ip",   # config: the spelling of an address
    "_is_loopback",    # cli.advertised_address: the range an address lies in
    "is_value",        # worker_proc_id: the spelling of an id
    "_is_inert",       # cli.gate_repair: the kind of a ledger row
    "_is_safe_dotted",   # cli.receipt_sanitize: the spelling of a version number
    "_is_plain_name",    # cli.receipt_sanitize: the spelling of a name
    "_is_model_file",    # cli.receipt_sanitize: the spelling of a model file's name
    "_is_model_folder",  # cli.receipt_sanitize: the spelling of a folder's name
})

# Calls that do ask about a live process, each read and allowed at its one place.
_REVIEWED_LIVE_READERS = frozenset({
    # Compares two numbers of a parent that was read already; one that could not
    # be read holds the actor before this is asked.
    ("cli/actor_reaper.py", "is_driver"),
    # Raises where a record cannot be read, and the caller then proves nothing.
    ("cli/update_retire_proof.py", "is_ssh_agent"),
    # None is a unit the manager says is stopped; anything unclear raises.
    ("cli/update_retire_remote.py", "running_source"),
    # A thread of this process, which always answers.
    ("client_lease.py", "is_alive"),
    ("mesh_liveness.py", "is_alive"),
})

# `_driver_probe` is cli.main's wrapper, which returns the same pair.
_TRI_STATE_READERS = ("driver_probe", "_driver_probe", "passive_unhealthy_workers")


@functools.cache
def _modules() -> tuple[tuple[str, ast.Module], ...]:
    # Parsed once per run: the checks below read the same source tree and none
    # of them mutates a node, so one parse of every module serves them all.
    trees = []
    for path in sorted(SRC.rglob("*.py")):
        trees.append((
            path.relative_to(SRC).as_posix(),
            ast.parse(path.read_text(encoding="utf-8")),
        ))
    return tuple(trees)


@pytest.fixture(scope="module", autouse=True)
def _parsed_tree_ends_with_this_module():
    # The cached trees hold every node of the source; let them go once the
    # checks are done rather than carry them through the rest of the run.
    yield
    _modules.cache_clear()


def _with_parents(tree: ast.Module) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _called_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else ""


def _bound_name(node: ast.Call, parents: dict[ast.AST, ast.AST]) -> str | None:
    """The name this call's whole result is bound to, if it is bound at all."""
    parent = parents.get(node)
    if isinstance(parent, ast.Assign) and parent.value is node:
        target = parent.targets[0]
        if isinstance(target, ast.Name):
            return target.id
    return None


def _keeps_the_whole_answer(node: ast.Call, parents: dict[ast.AST, ast.AST]) -> bool:
    """Whether this call's result travels on intact.

    Two shapes keep all three answers: an assignment binding the pair or the
    record, and a return handing it to the caller. Every other parent narrows
    the result before anyone branches on it, so this is an allow list rather
    than a list of bad spellings. A subscript (`driver_probe(host)[0]`), a
    comparison, a wrapper call and a plain `if` all fail the same way: the
    collapse has more spellings than a deny list can name.
    """
    parent = parents.get(node)
    if isinstance(parent, ast.Assign) and parent.value is node:
        target = parent.targets[0]
        if isinstance(target, ast.Name):
            return True
        return isinstance(target, ast.Tuple) and len(target.elts) == 2
    return isinstance(parent, ast.Return) and parent.value is node


def test_running_driver_is_gone_and_stays_gone():
    """The named collapse cannot come back under its own name.

    `running_driver` dropped `driver_probe`'s observed flag and returned None
    for both "no driver" and "no answer". `legacy_update` read that None as
    "ComfyUI is not running" and pulled, pinned, installed and restarted.
    """
    from dgx_monarch.cli import comfy_ports

    assert not hasattr(comfy_ports, "running_driver")

    for relative, tree in _modules():
        defined = {
            node.name for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert "running_driver" not in defined, relative


def _asks_the_cli(tree: ast.Module) -> bool:
    """Whether a module imports from the command line package, anywhere in its code."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = (node.module or "").removeprefix("dgx_monarch").removeprefix(".")
            if module.split(".")[0] == "cli" or (not module and any(name.name == "cli" for name in node.names)):
                return True
    return False


def _collapsing_calls(relative: str, tree: ast.Module) -> list[tuple[int, str]]:
    """The yes/no helpers a module calls, in its own code and in the scripts it sends as text."""
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            names = [_called_name(node)]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = re.findall(r"\b([A-Za-z_]\w*)\(", node.value)
        else:
            continue
        calls += [(node.lineno, name) for name in names
                  if _COLLAPSING.fullmatch(name) and name not in _NON_MUTATION_READERS
                  and (relative, name) not in _REVIEWED_LIVE_READERS]
    return calls


def test_no_collapsing_helper_is_called_on_a_mutation_path():
    """A yes/no helper cannot reach a stop, pull, pin, install or restart.

    The names say so: `running_*`, `is_*`, and `healthy` answer with one
    bit, and one bit cannot carry "the probe never answered". A new
    `is_up()` in front of these mutations fails here until someone either
    gives it a tri-state or records it as a static predicate.
    """
    offenders = []
    exported = []
    outside = set()
    for relative, tree in _modules():
        if relative in _ACTIVITY_MODULES:
            exported.extend(
                f"{relative}:{node.lineno} {node.name}"
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and _COLLAPSING.fullmatch(node.name)
                and node.name not in _NON_MUTATION_READERS
            )
        inside = relative.startswith(_MUTATION_SINK_TREES)
        if not inside and _asks_the_cli(tree):
            outside.add(relative)
        if inside or relative in outside:
            offenders += [f"{relative}:{line} {name}" for line, name in _collapsing_calls(relative, tree)]
    # Nothing calls one on a mutation path, and the probe modules do not offer
    # one to call. The second half is why the rule says delete, not annotate.
    assert offenders == []
    assert exported == []
    # The two outside the folders that stop or start a Worker themselves.
    assert {"automatic_restart.py", "mesh_attach.py"} <= outside


@pytest.mark.parametrize("module,line", [
    ("cli/update_driver_pin.py", "if not is_up(host): install()"),
    ("cli/update_worker_lifecycle.py", "if running_loop(host): stop()"),
    ("cli/setup_services_activation_scripts.py", "SCRIPT = 'if not is_up(unit): start(unit)'"),
    ("cli/actor_reaper.py", "if not running_driver(parent): kill(pid)"),
    ("cli/actor_reaper.py", "running_source(unit)"),   # reviewed for another module
])
def test_the_scan_sees_a_collapse_in_every_module_that_changes_a_machine(module, line):
    assert module in dict(_modules()) and module.startswith(_MUTATION_SINK_TREES)
    assert len(_collapsing_calls(module, ast.parse(line))) == 1


def test_driver_activity_and_worker_health_reach_callers_as_tri_states():
    """Every production call site keeps all three answers.

    `driver_probe` is unpacked as a pair or returned whole; the fleet health
    record is bound or returned whole. Anything that narrows the result at
    the call itself fails, because narrowing is where the third answer goes
    missing: `driver_probe(host)[0]` reads exactly like the deleted
    `running_driver` did, and no name in it matches `_COLLAPSING`.
    """
    offenders = []
    for relative, tree in _modules():
        parents = _with_parents(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if _called_name(node) not in _TRI_STATE_READERS:
                continue
            if not _keeps_the_whole_answer(node, parents):
                offenders.append(f"{relative}:{node.lineno} answer narrowed")
    assert offenders == []


def test_the_fleet_health_result_is_read_by_field():
    """A module that asks for fleet health reads both collections.

    Reading only `dead` is the old collapse with a new spelling: the unknown
    hosts would vanish and the restart would fire on the remainder. The
    fields are checked against the name this call was bound to, not against
    every attribute in the module, so a module that happens to spell
    `probe_certainty.unobserved` somewhere else cannot satisfy it.
    """
    offenders = []
    for relative, tree in _modules():
        parents = _with_parents(tree)
        reads: dict[str, set[str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                reads.setdefault(node.value.id, set()).add(node.attr)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if _called_name(node) != "passive_unhealthy_workers":
                continue
            if isinstance(parents.get(node), ast.Return):
                continue  # the record travels on whole
            bound = _bound_name(node, parents)
            if bound is None:
                offenders.append(f"{relative}:{node.lineno} not bound to a name")
                continue
            if not {"dead", "unobserved"} <= reads.get(bound, set()):
                offenders.append(f"{relative}:{node.lineno} {bound}")
    assert offenders == []


def test_probe_certainty_owns_the_only_unknown_vocabulary():
    """One home for "the probe never answered", spelled once.

    An alias that points back at `probe_certainty` is fine; a second literal
    is a fourth vocabulary, and the operator surfaces would drift apart. Both
    ways of minting one are checked: a module constant that spells the value
    itself, and a command that returns the bare exit code without naming it.
    """
    from dgx_monarch.cli import probe_certainty

    offenders = []
    for relative, tree in _modules():
        if relative == "cli/probe_certainty.py":
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    continue
                if "UNKNOWN_EXIT" not in target.id and "UNOBSERVED" not in target.id:
                    continue
                if not isinstance(node.value, (ast.Name, ast.Attribute)):
                    offenders.append(f"{relative}:{node.lineno} {target.id}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                # Reading the code back by its bare value is the same second
                # literal as returning it bare.
                if any(_int_literal(operand) == probe_certainty.UNKNOWN_EXIT
                       for operand in _compared(node)):
                    offenders.append(f"{relative}:{node.lineno} bare unknown exit compared")
                continue
            if not isinstance(node, ast.Return):
                continue
            value = node.value
            if not isinstance(value, ast.Constant) or value.value is True:
                continue
            if value.value == probe_certainty.UNKNOWN_EXIT:
                offenders.append(f"{relative}:{node.lineno} bare unknown exit")
    assert offenders == []


_EXIT_CODE_NAMES = frozenset({"code", "returncode", "exit_code"})


def _int_literal(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _compared(node: ast.Compare) -> list[ast.AST]:
    """Every operand of a comparison, with set, tuple and list members unpacked."""
    operands: list[ast.AST] = []
    for operand in (node.left, *node.comparators):
        if isinstance(operand, (ast.Set, ast.Tuple, ast.List)):
            operands.extend(operand.elts)
        else:
            operands.append(operand)
    return operands


def _names_an_exit_code(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _EXIT_CODE_NAMES
    return isinstance(node, ast.Attribute) and node.attr in _EXIT_CODE_NAMES


def test_studio_reads_child_exit_codes_only_through_documented_values():
    """Studio turns a spawned command's exit code into a receipt state.

    A comparison against a bare number other than 0 gives that number a
    meaning the command never documented. Studio once read exit 3 as unknown
    and every other failure as definite, while each spawned command reports an
    unanswered probe as `probe_certainty.UNKNOWN_EXIT`. That turned an
    unobserved status, doctor or repair result into a recorded failure.
    """
    offenders = []
    for relative, tree in _modules():
        if not relative.startswith(_STUDIO):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare):
                continue
            operands = _compared(node)
            if not any(_names_an_exit_code(operand) for operand in operands):
                continue
            if any(_int_literal(operand) not in (None, 0) for operand in operands):
                offenders.append(f"{relative}:{node.lineno} exit code compared to a bare number")
    assert offenders == []
