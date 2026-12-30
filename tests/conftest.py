"""Shared pytest settings, fixtures, and isolation guards.

Autouse fixtures isolate placeholder DNS, source-only imports, gate state,
and family memo files, and reject unexpected SSH calls. Plugins detect and
restore leaked ComfyUI modules, sys.path entries, environment variables, and
process-wide logging (the root and dgx_monarch loggers, logging.disable).
The sp, isolated_environ and yunchang_loads fixtures are opt-in. Collection excludes canary
scripts and the modules whose optional test dependencies are missing, and
freezes imported objects; settings also configure Hypothesis and filter SWIG
warnings.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import fnmatch
import gc
import importlib.util
import json
import logging
import os
import re
import socket
import stat as stat_module
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import unquote as _guard_unquote

import pytest
from hypothesis import settings

_TESTS = Path(__file__).resolve().parent
# The operator's home, read before the live state guard below gives the
# session a private one; the guard protects its folders.
_OPERATOR_HOME = os.path.abspath(os.path.expanduser("~"))


def _importable(name: str) -> bool:
    """Whether a top-level module can be imported, without importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# Test modules that import an optional dependency at module scope, with no
# importorskip guard of their own. When the dependency is missing, collection
# leaves the modules out instead of stopping the whole run with import errors,
# and the terminal summary names what it left out.
_OPTIONAL_IMPORTS = (
    # The Studio companion imports aiohttp and Pillow at module scope. The glob
    # also covers the Studio tooling tests, which need neither package.
    (("aiohttp", "PIL"), "test_studio_*.py"),
    # The bundled demo inputs are checked as pictures.
    (("PIL",), "test_demo_inputs.py"),
    # The sweep's media generator draws its pictures.
    (("PIL",), "test_sweep_media.py"),
    # The brand and card tests load the tools that draw those pictures.
    (("PIL", "cairosvg", "fontTools"), "test_brand_assets.py"),
    (("PIL", "cairosvg"), "test_template_cards.py"),
    # The TUI record helpers import rich at module scope.
    (("rich",), "test_tui_record_security.py"),
    # The presentation parity test imports dgx_monarch.tui.app, which imports rich.
    (("rich",), "test_studio_presentation_parity.py"),
    # The memory breakdown test drives dgx_monarch.tui.app and its data poller.
    (("rich",), "test_tui_memory_breakdown.py"),
)
_LEFT_OUT = tuple(
    (pattern, missing)
    for names, pattern in _OPTIONAL_IMPORTS
    if (missing := tuple(name for name in names if not _importable(name)))
)
# Canaries are CI scripts the workflows run directly, not unit tests.
collect_ignore_glob = ["canary/*", *(pattern for pattern, _missing in _LEFT_OUT)]
_LEFT_OUT_COUNTS = dict.fromkeys((pattern for pattern, _missing in _LEFT_OUT), 0)


def _requested_directory(config, directory: Path) -> bool:
    """Whether a directory argument (or testpaths) asks pytest to collect this directory."""
    for argument in config.args:
        target = (config.invocation_params.dir / argument.split("::", 1)[0]).resolve()
        if target.is_dir() and (target == directory or target in directory.parents):
            return True
    return False


@pytest.hookimpl(tryfirst=True)
def pytest_ignore_collect(collection_path, config):
    """Count the modules the glob above leaves out; pytest's own hook ignores them.

    pytest also asks about the siblings of an explicitly named file, so only
    modules in a requested directory count.
    """
    for pattern in _LEFT_OUT_COUNTS:
        if fnmatch.fnmatch(collection_path.name, pattern):
            directory = collection_path.parent.resolve()
            if directory == _TESTS and _requested_directory(config, directory):
                _LEFT_OUT_COUNTS[pattern] += 1
    return None


def pytest_terminal_summary(terminalreporter):
    """Say which modules a missing optional dependency kept out of the run, and what changed
    under the operator's live state folders without a test to charge (the live state guard)."""
    for pattern, missing in _LEFT_OUT:
        if _LEFT_OUT_COUNTS[pattern]:
            terminalreporter.write_line(
                f"Left out {_LEFT_OUT_COUNTS[pattern]} module(s) matching tests/{pattern}: "
                f"{' and '.join(missing)} not installed; install the dev extra to run them."
            )
    for line in live_state_notice(LIVE_STATE_SEEN):
        terminalreporter.write_line(line)


COLLECTION_FREEZE_PLUGIN = "dgx_monarch_collection_freeze"


def _has_caller_freeze() -> bool:
    """Whether user or outer-session code already called ``gc.freeze()``.

    Python 3.12 freezes a few hundred internal bootstrap objects before user
    code runs while keeping ``sys.modules`` in the tracked generations; any
    explicit ``gc.freeze()`` moves ``sys.modules`` out of ``gc.get_objects()``.
    """
    if gc.get_freeze_count() == 0:
        return False
    return not any(obj is sys.modules for obj in gc.get_objects())


class _CollectionFreezeGuard:
    """Freeze collection-time objects for one session and unfreeze on every exit.

    Unload tests call ``gc.collect()``. Freezing objects already retained by the
    session avoids rescanning torch, the node pack, and test modules on each
    call. Objects created by tests remain collectable. Because ``gc.unfreeze()``
    is process-global, skip freezing when caller or outer-session code has
    already called ``gc.freeze()``. Register idempotent cleanup before freezing
    so normal exits, failures, ``--collect-only``, partial collection errors,
    interrupts, and abnormal exits all release a session-owned freeze cleanly.
    """

    def __init__(self, config) -> None:
        self._config = config
        self.owns_freeze = False

    def release(self) -> None:
        self._config = None
        if not self.owns_freeze:
            return
        self.owns_freeze = False
        try:
            atexit.unregister(self.release)
        finally:
            gc.unfreeze()

    @pytest.hookimpl(specname="pytest_collection_finish", trylast=True)
    def pytest_collection_freeze_finish(self, session) -> None:
        if self.owns_freeze or _has_caller_freeze():
            return
        gc.collect()
        if _has_caller_freeze():
            return
        if self._config is not None:
            self._config.add_cleanup(self.release)
        atexit.register(self.release)
        self.owns_freeze = True
        try:
            gc.freeze()
        except BaseException:
            self.release()
            raise

    @pytest.hookimpl(specname="pytest_sessionfinish", wrapper=True)
    def pytest_collection_freeze_sessionfinish(self, session):
        try:
            return (yield)
        finally:
            self.release()

    @pytest.hookimpl(specname="pytest_unconfigure", wrapper=True)
    def pytest_collection_freeze_unconfigure(self, config):
        try:
            return (yield)
        finally:
            self.release()


@pytest.hookimpl(specname="pytest_configure")
def pytest_collection_freeze_configure(config) -> None:
    """Register the collection freeze guard as its own plugin."""
    if not config.pluginmanager.has_plugin(COLLECTION_FREEZE_PLUGIN):
        config.pluginmanager.register(_CollectionFreezeGuard(config), name=COLLECTION_FREEZE_PLUGIN)

# SWIG can warn during interpreter finalization, after pytest's per-item
# filters expire. A process-wide filter covers only these three messages.
warnings.filterwarnings(
    "ignore",
    message=(r"builtin type (SwigPyObject|SwigPyPacked|swigvarlink) "
             r"has no __module__ attribute"),
    category=DeprecationWarning,
)

settings.register_profile(
    "ci",
    max_examples=64,
    derandomize=True,
    database=None,
    deadline=None,
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

# Read once at import, before any test patches gethostname: this box's own
# name keeps reaching the real resolver.
_THIS_HOST = socket.gethostname().lower()
_SOURCE_ONLY_ENV = ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")


def _is_placeholder_host(host: object) -> bool:
    """A single-label name other than localhost, this box, or a numeric address."""
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if not isinstance(host, str) or not host or "." in host or ":" in host:
        return False
    if host.lower() in {"localhost", _THIS_HOST}:
        return False
    try:
        socket.inet_aton(host)  # a parse, not a lookup: "1" and "0x7f000001"
    except OSError:
        return True
    return False


@pytest.fixture(autouse=True)
def _placeholder_hosts_get_the_hosted_runner_answer(monkeypatch):
    """Reject single-label placeholder hosts without network lookups.

    Names such as ``worker`` should be unresolvable in these tests. Returning
    ``gaierror`` immediately avoids resolver search-domain timeouts. Dotted
    names, addresses, ``localhost``, and this host's name use the real resolver.
    Tests can override either patched function for their own duration.
    """
    real_getaddrinfo = socket.getaddrinfo
    real_gethostbyname = socket.gethostbyname

    def unresolvable(host: object) -> socket.gaierror:
        return socket.gaierror(socket.EAI_NONAME, f"placeholder host {host!r} does not resolve")

    def getaddrinfo(host, *args, **kwargs):
        if _is_placeholder_host(host):
            raise unresolvable(host)
        return real_getaddrinfo(host, *args, **kwargs)

    def gethostbyname(host):
        if _is_placeholder_host(host):
            raise unresolvable(host)
        return real_gethostbyname(host)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(socket, "gethostbyname", gethostbyname)


@pytest.fixture(autouse=True)
def _the_decode_reliefs_note_of_a_fleet_ends_with_the_test():
    """``vae_decode_relief`` keeps a weak note of the fleet a render was last submitted to: process state.

    A fake fleet a render-submit test left in it would reach the relief's own tests in another order.
    """
    yield
    relief = sys.modules.get("dgx_monarch.vae_decode_relief")
    if relief is not None:
        relief.note_serving(None)


@pytest.fixture(autouse=True)
def _a_split_decode_is_tested_on_the_python_at_hand(request, monkeypatch):
    """The tests of the split VAE decode show what it does on this Python, whether or not a user's decode splits on it.

    Which versions those are is ``vae_decode_pythons.PROVEN``, which its own tests hold.
    """
    name = request.module.__name__
    if name.startswith(("test_vae_decode", "test_vae_weight")) and name != "test_vae_decode_pythons":
        from dgx_monarch import vae_decode_pythons

        monkeypatch.setattr(vae_decode_pythons, "PROVEN", (sys.version_info[:2],))


@pytest.fixture(autouse=True)
def _a_split_decode_is_tested_at_any_size(request, monkeypatch):
    """The tests of the split VAE decode use tiny latents, which stay on one Spark for a user.

    From which size on a user's decode splits is ``vae_decode_families.LEAST_MEGAPIXELS``, which its own tests hold.
    """
    name = request.module.__name__
    if name.startswith(("test_vae_decode", "test_vae_weight")) and name != "test_vae_decode_least_size":
        from dgx_monarch import vae_decode_families

        monkeypatch.setattr(vae_decode_families, "LEAST_MEGAPIXELS",
                            dict.fromkeys(vae_decode_families.LEAST_MEGAPIXELS, 0.0))


@pytest.fixture(autouse=True)
def _a_stamped_cfg_pair_ends_with_the_test():
    """``cfg_pad_rows`` notes the render whose pair the cfg pad stamped: process state.

    A Worker clears it at every render (``actor/sample_protocol.run_sample``);
    a test that pads a pair leaves it set, and a later test's unstamped call
    with text would then meet the lost-stamp refusal.
    """
    yield
    pad_rows = sys.modules.get("dgx_monarch.adapters.cfg_pad_rows")
    if pad_rows is not None:
        pad_rows.record_render(None)


@pytest.fixture(autouse=True)
def _no_test_takes_the_switches_left_on_this_box(monkeypatch):
    """A Worker reads ``~/.config/dgx-monarch/worker.env`` as it starts (``actor/worker_switches.py``).

    A test that builds a Worker must not take the diagnostic switches a person left on this box.
    """
    from dgx_monarch.actor import worker_switches

    monkeypatch.setattr(worker_switches, "FILE", Path("/nonexistent-dgxm-test") / "worker.env")


@pytest.fixture(autouse=True)
def _source_only_imports_end_with_the_test():
    """Restore import flags and environment after source-only worker tests.

    ``worker_loop.main()`` enables source-only imports before parsing argv.
    Without restoration, even a CLI refusal changes subsequent tests and child
    processes. Deleting an absent variable with ``monkeypatch.delenv`` cannot
    undo a later write by production code, so this fixture saves both states.
    """
    flags = (sys.dont_write_bytecode, sys.pycache_prefix)
    saved = {name: os.environ.get(name) for name in _SOURCE_ONLY_ENV}
    yield
    sys.dont_write_bytecode, sys.pycache_prefix = flags
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


# pytest's package setup imports the repository-root __init__.py, the pack
# entrypoint, before any fixture runs, so the switch is set when conftest loads.
os.environ["DGXM_DEMO_INPUTS"] = "off"


@pytest.fixture(autouse=True)
def _the_battery_places_no_demo_inputs(monkeypatch):
    """No test, and no process a test starts, copies demo inputs into ComfyUI.

    The pack entrypoint copies the templates' demo inputs into ComfyUI's input
    folder at import (``demo_inputs.py``), and a shell may export any value of
    its switch. The assignment above covers pytest's own import of the
    entrypoint. This second guard covers a test that changed the switch and a
    later test that runs the entrypoint in this process or in a child.
    ``tests/test_demo_inputs.py`` clears it to point the copy at scratch
    folders.
    """
    monkeypatch.setenv("DGXM_DEMO_INPUTS", "off")


@pytest.fixture(autouse=True)
def _doctor_reads_no_live_drivers_memory(monkeypatch):
    """No test asks a ComfyUI running on this box how it reads memory.

    Doctor's ``driver memory reading`` row finds every local ComfyUI and reads
    its ``/system_stats``, and a dozen harnesses run every doctor row. Left
    alone, the row would send a GET to a live driver and its status would
    follow this box's memory. A test that names its candidates still probes.
    """
    from dgx_monarch.cli import driver_memory_row

    fetch = driver_memory_row.fetch
    monkeypatch.setattr(driver_memory_row, "fetch",
                        lambda candidates=None: [] if candidates is None else fetch(candidates))


@pytest.fixture(autouse=True)
def _monarch_policy_starts_unadmitted(monkeypatch):
    """Process policy persists in production, but separate tests own separate runtimes."""
    from dgx_monarch import monarch_policy

    monkeypatch.setattr(monarch_policy, "_ACTIVE", None)


@pytest.fixture(autouse=True)
def _loaded_monarch_identity_starts_unread(monkeypatch):
    """The torchmonarch a process loaded is read once and kept for its life
    (``monarch_capabilities.loaded_version``); each test starts unread, as a fresh process."""
    from dgx_monarch import monarch_capabilities

    monkeypatch.setattr(monarch_capabilities, "_LOADED", None)


@pytest.fixture(autouse=True)
def _loaded_comfy_commit_starts_unread(monkeypatch):
    """The ComfyUI commit a process loaded is read once and kept for its life
    (``gate_ledger.pin_comfy_commit``), as a Worker's bootstrap does in a test too;
    each test starts unread, as a fresh process."""
    from dgx_monarch import gate_ledger

    monkeypatch.setattr(gate_ledger, "_LOADED_COMFY", [])


@pytest.fixture(autouse=True)
def _attach_dial_history_starts_empty(monkeypatch):
    """The ids a driver last dialed live as long as its process; each test starts fresh.

    A test that dials a changed id meets ``worker_proc_id.prime``, which talks to
    Monarch, so it must stand that function in itself.
    """
    from dgx_monarch import mesh_attach

    monkeypatch.setattr(mesh_attach, "_LAST_DIALED", {})


@pytest.fixture(autouse=True)
def _a_stops_liveness_proof_reaches_no_host(monkeypatch):
    """A stop after a reported Worker death asks every host whether its processes are gone.

    mesh_stop.stop_procs asks mesh_liveness.fleet_gone once such a stop outlasts
    its first slice. No test may reach a real host scan through it: this box may
    run actors and CI runs none, so one test could end two ways. A test of that
    proof puts the real function back itself.
    """
    from dgx_monarch import mesh_liveness

    monkeypatch.setattr(mesh_liveness, "fleet_gone", lambda *_args, **_kwargs: False)


@pytest.fixture(autouse=True)
def _liveness_release_note_starts_disarmed(monkeypatch):
    """A liveness release's note lives as long as a driver process; each test
    starts with none. A test that arms it and never attaches would otherwise
    leave the next test's attach to the same hosts without its retry."""
    from dgx_monarch import mesh_teardown

    monkeypatch.setattr(mesh_teardown, "_RELEASED_PREDECESSOR", None)
    monkeypatch.setattr(mesh_teardown, "_RELEASED_ADDRESSES", None)


@pytest.fixture(autouse=True)
def _delivery_fault_record_starts_empty():
    """The fault hook's delivery record lives as long as a driver process; each test starts fresh."""
    from dgx_monarch import delivery_faults

    delivery_faults.clear()
    yield
    delivery_faults.clear()


@pytest.fixture(autouse=True)
def _an_actors_fresh_floor_starts_unread():
    """An actor reads its memory at its first load once and keeps it for its life (``actor/actor_footprint.py``).

    A load in one test would leave this process's own figure, and a price in a
    later test could then report 0 for the arena that the test put in.
    """
    from dgx_monarch.actor import actor_footprint

    actor_footprint.forget()


@contextlib.contextmanager
def torch_threads_put_back():
    """Give torch the thread count back that it had before the body."""
    torch = sys.modules.get("torch")
    before = None if torch is None else torch.get_num_threads()
    try:
        yield
    finally:
        if before is not None and torch.get_num_threads() != before:
            torch.set_num_threads(before)


@pytest.fixture(autouse=True)
def _torch_threads_end_with_the_test():
    """A Worker's setup sets torch's thread count for its whole process (``actor/worker_env.py``).

    A test that runs it would leave that count to every later test in this process.
    """
    with torch_threads_put_back():
        yield


@pytest.fixture(autouse=True)
def _native_return_latch_starts_clear(monkeypatch):
    """The latch lives as long as a driver process; each test starts as a fresh one."""
    from dgx_monarch import native_return_latch

    monkeypatch.setattr(native_return_latch, "_STATE", native_return_latch.clear_state())


@pytest.fixture(autouse=True)
def _pending_load_marks_start_clear():
    """The loader's deferrals and a ceremony's unload mark live as long as a driver
    process (``nodes/pending_load_relief.py``); each test starts as a fresh one."""
    from dgx_monarch.nodes import pending_load_relief

    pending_load_relief.reset()
    yield
    pending_load_relief.reset()


@pytest.fixture(autouse=True)
def _quarantine_scope_starts_empty():
    """Isolate quarantine records and cached class-K denials between tests.

    These process-local records retain policy dictionaries and must not let one
    test's aborted ceremony deny a later test's render.
    """
    from dgx_monarch.nodes import gate_inconclusive, gate_quarantine_scope

    gate_quarantine_scope.reset_quarantine_scope()
    gate_inconclusive.forget_known_wrong_aborts()
    yield
    gate_quarantine_scope.reset_quarantine_scope()
    gate_inconclusive.forget_known_wrong_aborts()


@pytest.fixture(autouse=True)
def _family_memo_stays_out_of_the_operator_cache(monkeypatch, tmp_path):
    """Redirect family memo writes to a separate file for each test.

    ``ModelStore.ensure`` can memoize a family when a real checkpoint clears the
    size floor. Such writes must never modify the operator's worker cache.
    Patch the attribute for an already-imported module and the environment for
    later imports and child processes. Function scope prevents cross-test rows
    and contention on a shared memo lock.
    """
    memo = tmp_path / "family_memo.json"
    monkeypatch.setenv("DGXM_FAMILY_MEMO_PATH", str(memo))
    module = sys.modules.get("dgx_monarch.actor.model_store")
    if module is not None:
        # Import order decides this: a module imported later reads the
        # variable above, so a missing module here is already redirected.
        monkeypatch.setattr(module, "_FAMILY_MEMO_PATH", str(memo))


def _operator_memo_stamp() -> tuple[str, int | None]:
    """The default family memo's path and its mtime, or None when it is absent."""
    path = os.path.join(_OPERATOR_HOME, ".cache/dgx-monarch/family_memo.json")
    try:
        return path, os.stat(path).st_mtime_ns
    except OSError:
        return path, None


@pytest.fixture(scope="session", autouse=True)
def _the_battery_cannot_write_the_operator_memo():
    """Check whether the operator's family memo changed during the session.

    The mtime check covers indirect writes through ``ModelStore.ensure``. A
    concurrent worker or benchmark may also change the file, so the failure
    reports the change without attributing it to a test.
    """
    path, before = _operator_memo_stamp()
    yield
    _path, after = _operator_memo_stamp()
    assert after == before, (
        f"the family memo at {os.path.basename(path)} changed during this run "
        f"(mtime {before} -> {after}). Either a test wrote the cache a worker "
        "reads, or another process on this box did; check the autouse redirect "
        "above before trusting the second reading."
    )


@pytest.fixture(scope="session", autouse=True)
def _no_driver_exit_hook_at_pytest_exit():
    """Unregister the exit hook a test's mesh build registered (driver_exit.install).

    At pytest's own exit it would log its notice to a stream pytest has closed,
    a "Logging error" traceback after the summary. Probe subprocesses keep theirs.
    A session that never imported driver_exit registered nothing and imports nothing here.
    """
    yield
    module = sys.modules.get("dgx_monarch.driver_exit")
    if module is not None:
        atexit.unregister(module._begin)  # nothing to do when no test registered it


@pytest.fixture(autouse=True)
def _driver_exit_flag_never_leaks():
    """Every test starts and ends with the driver's exit flag clear.

    Once it is set, every new call to the Workers refuses (driver_exit), so one
    test that left it set would fail every later test that dispatches, far from
    its cause. A test that sets the flag through ``driver_exit._begin`` must
    clear it; one that swaps in its own ``_EXITING`` through monkeypatch leaves
    the process's flag alone, which is the one checked here (monkeypatch may put
    the swap back after this runs). A leak is cleared and fails the test that left it.
    The entry's hold at exit (``hold_at_entry``) is bounded at 0.5 s here, and an
    entry after the one refusal at 2 s, so a test that reaches the entry with the
    flag set fails in moments, not 30 s or never; the one-refusal mark starts
    clear and is cleared after each test.
    """
    module = sys.modules.get("dgx_monarch.driver_exit")
    flag = getattr(module, "_EXITING", None)
    if flag is not None:
        assert not flag.is_set(), "an earlier test left the driver's exit flag set"
    bounds = {name: getattr(module, name) for name in ("HOLD_AT_EXIT_S", "HOLD_AFTER_REFUSAL_S")
              if module is not None and hasattr(module, name)}
    if bounds:
        module.HOLD_AT_EXIT_S, module.HOLD_AFTER_REFUSAL_S = 0.5, 2.0
    try:
        yield
    finally:
        for name, value in bounds.items():
            setattr(module, name, value)
        refused = getattr(module, "_REFUSED_AT_BOUND", None)
        if refused is not None:
            refused.clear()
    if flag is None:
        module = sys.modules.get("dgx_monarch.driver_exit")
        flag = getattr(module, "_EXITING", None)
    if flag is not None and flag.is_set():
        flag.clear()
        pytest.fail("this test left the driver's exit flag set (driver_exit.reset clears it)")


@pytest.fixture
def sp(monkeypatch):
    """Patch the xfuser rank accessors read by ``base.shard_seq``.

    Only ``base.sp_world`` and ``base.sp_rank`` are patched. Adapters that import
    those names into their own modules need local fixtures that patch those
    bindings too; pytest selects the closest fixture. Lens currently tests only
    rank 0, so a rank-1 Lens case would also need an override.
    """
    from dgx_monarch.adapters import base

    def set_rank(world, rank):
        monkeypatch.setattr(base, "sp_world", lambda: world)
        monkeypatch.setattr(base, "sp_rank", lambda: rank)

    return set_rank


@pytest.fixture
def forget_modules_imported_here():
    """Drop every ``dgx_monarch`` module first imported during the test, after it.

    A test that imports the TUI under stand-in ``rich`` and ``textual`` modules
    binds every TUI module it loads for the first time to the stand-ins. Its
    monkeypatch restores ``rich`` and ``textual`` but not those modules, so a
    later test that reloads only ``dgx_monarch.tui.app`` would draw with the
    stand-ins, and whether it does depends on which test files the run
    collected. Modules loaded before the test, with the real libraries, stay,
    and each is again the one its package names, although the test imported a
    second copy.
    """
    before = {name: module for name, module in sys.modules.items() if name.split(".")[0] == "dgx_monarch"}
    named = [(before[parent], child, module) for name, module in before.items()
             for parent, _, child in (name.rpartition("."),)
             if parent in before and getattr(before[parent], child, None) is module]
    yield
    for name in [name for name in sys.modules if name not in before and name.split(".")[0] == "dgx_monarch"]:
        module = sys.modules.pop(name, None)
        parent, _, child = name.rpartition(".")
        if parent in sys.modules and getattr(sys.modules[parent], child, None) is module:
            delattr(sys.modules[parent], child)
    for package, child, module in named:
        setattr(package, child, module)


@pytest.fixture(autouse=True)
def _isolate_service_telemetry(monkeypatch):
    """Consumer tests must not probe the developer's configured Workers.

    Producer tests use their own collector with a mocked probe. Integration
    tests can override this snapshot with explicit fixture observations.
    """
    from dgx_monarch.service_observations import services

    monkeypatch.setattr(services, "snapshot", lambda: {"state": "unavailable"})


def _refused_ssh(args, kwargs):
    """What ssh returns when it cannot connect, exit 255 with no output, sent nowhere.

    Output streams follow the call's own capture and text options, and
    ``check=True`` raises ``CalledProcessError`` as the real call would.
    """
    text = any(kwargs.get(key) for key in ("text", "universal_newlines", "encoding", "errors"))
    empty = "" if text else b""
    captured = bool(kwargs.get("capture_output"))
    stdout = empty if captured or kwargs.get("stdout") is subprocess.PIPE else None
    stderr = empty if captured or kwargs.get("stderr") is subprocess.PIPE else None
    if kwargs.get("check"):
        raise subprocess.CalledProcessError(255, args, stdout, stderr)
    return subprocess.CompletedProcess(args, 255, stdout, stderr)


# The unguarded call, for a test that puts its own fake ssh first on PATH and
# runs the real rsync against it, so nothing leaves the box.
REAL_SUBPROCESS_RUN = subprocess.run


def _remote_shell(args) -> bool:
    """An ``ssh`` argv, or an ``rsync`` argv that names a remote shell, which
    rsync would start as ssh to reach the other end."""
    if not isinstance(args, (list, tuple)) or not args or not isinstance(args[0], str):
        return False
    program = os.path.basename(args[0])
    if program == "ssh":
        return True
    return program == "rsync" and any(
        isinstance(arg, str) and (arg in ("-e", "--rsh") or arg.startswith("--rsh=")
                                  or (arg.startswith("-e") and not arg.startswith("--")))
        for arg in args[1:])


def _ssh_refusing_run(real, spawned: list[str]):
    """``subprocess.run`` that records a remote-shell call and refuses it before dispatch."""
    def record(args, *rest, **kwargs):
        if _remote_shell(args):
            spawned.append(" ".join(map(str, args)))
            return _refused_ssh(args, kwargs)
        return real(args, *rest, **kwargs)

    return record


@pytest.fixture(autouse=True)
def _the_battery_never_shells_out_to_ssh(monkeypatch):
    """Fail a test that spawned ssh instead of standing in for the runner.

    The guard covers every ``ssh`` the battery spawns through
    ``subprocess.run``, which is how ``lifecycle.run_on_host`` reaches a host
    that is not this box, and every ``rsync`` there whose argv names a remote
    shell (``-e`` or ``--rsh``), as the package sync, setup's copy and the
    release copy do. A test that leaves such a seam unpatched would send real
    traffic at the placeholder addresses the battery configures. The guard
    refuses the call before dispatch: nothing is sent, and the caller sees exit
    255, which ssh itself returns when it cannot connect, so no tested path
    changes. The callers read that as an unobserved probe or a failed copy, so
    the test fails at teardown. A remote shell started another way, such as
    through ``Popen``, is outside it. A test whose own fake ssh stands first on
    PATH calls ``REAL_SUBPROCESS_RUN`` instead.

    It records instead of raising: the attach reads its listener generations
    inside a ``try`` that swallows every exception, so a guard that raised
    would be absorbed by the code it is guarding and the test would still pass.
    """
    spawned: list[str] = []
    monkeypatch.setattr(subprocess, "run", _ssh_refusing_run(subprocess.run, spawned))
    yield
    assert not spawned, (
        "this test spawned ssh; patch the host runner seam it reaches "
        f"({len(spawned)} call(s), first: {spawned[0][:120] if spawned else ''})"
    )


# --- session folders -------------------------------------------------------
#
# A session's own temporary folders (the service guard's stand-ins, the
# private HOME) go with its atexit handler; a session killed before that
# leaves them behind. Each holds a lock file its session keeps locked
# (flock, exclusive) for its whole life. A later session removes a folder of
# this account, by its name, only when it can take that lock without waiting;
# a folder whose lock is held stays, and so does one with no lock file. The
# lock, not a pid, decides: a pid lookup misreads a session in another pid
# namespace that shares /tmp, and needs /proc.

_SESSION_LOCK = ".dgxm-session.lock"
# The open lock descriptors, held for the session's whole life; the process's
# exit releases them. Not inherited by child processes (os.open's default).
_SESSION_LOCKS: list[int] = []


def hold_session_lock(folder: str) -> None:
    """Create ``folder``'s lock file and keep it locked until this process ends.

    The file is locked under a temporary name and only then renamed to the
    name a cleanup looks for: a cleanup that runs in between finds no lock
    file and leaves the folder, never a free lock it may take.
    """
    import fcntl

    final = os.path.join(folder, _SESSION_LOCK)
    temporary = f"{final}.{os.getpid()}.tmp"
    fd = os.open(temporary, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.rename(temporary, final)
    _SESSION_LOCKS.append(fd)


def remove_abandoned_session_folders(root: str, name: re.Pattern[str]) -> list[str]:
    """Remove this account's folders under ``root`` named by ``name`` whose session lock is free.

    rmtree removes links, never what they name.
    """
    import fcntl
    import shutil

    removed: list[str] = []
    try:
        names = os.listdir(root)
    except OSError:
        return removed
    for entry in names:
        path = os.path.join(root, entry)
        try:
            info = os.lstat(path)
        except OSError:
            continue
        if name.fullmatch(entry) is None or not stat_module.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
            continue
        try:
            fd = os.open(os.path.join(path, _SESSION_LOCK), os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
        except OSError:
            continue  # no lock file: not a folder this rule may judge
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            continue  # its session runs
        try:
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path)
        finally:
            os.close(fd)
    return removed


# --- service manager guard -------------------------------------------------
#
# Lifecycle, setup and update scripts call systemctl, systemd-run, loginctl and
# journalctl. A test that runs one with the session's environment would reach
# the real user manager of the machine running the battery (one did, and
# reloaded it), and a hosted runner has none to answer. So, from the moment
# this conftest loads, before collection: a stand-in for each tool sits first
# on PATH, records the call with the test that made it and exits 97 with a
# message, and the two variables that locate the user bus are removed, so even
# a real systemctl found through an explicit PATH cannot connect ("No medium
# found"). A test that needs a service manager installs its own fake ahead of
# the guard, explicitly; any call that reaches the guard fails its test.

_SERVICE_MANAGER_TOOLS = ("systemctl", "systemd-run", "loginctl", "journalctl")
_SERVICE_MANAGER_EXIT = 97


_SERVICE_GUARD_NAME = re.compile(r"dgxm-service-guard-[A-Za-z0-9_]{8}")


def _install_service_manager_guard() -> Path:
    import shutil
    import tempfile

    # A killed session's guard folders, whose lock no session holds, go first (session folders above).
    remove_abandoned_session_folders(tempfile.gettempdir(), _SERVICE_GUARD_NAME)
    guard = Path(tempfile.mkdtemp(prefix="dgxm-service-guard-"))
    hold_session_lock(str(guard))
    log = guard / "calls.log"
    log.touch()
    for name in _SERVICE_MANAGER_TOOLS:
        tool = guard / name
        tool.write_text(
            "#!/bin/sh\n"
            f'printf "%s\\t%s %s\\n" "${{PYTEST_CURRENT_TEST:-no test}}" {name} "$*" >> "{log}"\n'
            f'echo "test guard: {name} is not available to tests (${{PYTEST_CURRENT_TEST:-no test}}); '
            f'install an explicit fake ahead of the guard" >&2\n'
            f"exit {_SERVICE_MANAGER_EXIT}\n",
            encoding="utf-8",
        )
        tool.chmod(0o755)
    os.environ["PATH"] = f"{guard}{os.pathsep}{os.environ.get('PATH', '')}"
    for name in ("DBUS_SESSION_BUS_ADDRESS", "XDG_RUNTIME_DIR"):
        os.environ.pop(name, None)
    atexit.register(shutil.rmtree, guard, True)
    return log


SERVICE_MANAGER_GUARD_LOG = _install_service_manager_guard()


@pytest.fixture(autouse=True)
def _no_test_reaches_a_service_manager(request):
    """Fail a test whose subprocess reached the guard's stand-in for a service manager tool.

    A test that checks the guard itself reads its calls through
    ``service_manager_guard_calls`` and clears them there.
    """
    request.node.service_manager_guard_start = _service_manager_guard_size()
    yield
    verdict = _service_manager_guard_verdict(request.node)
    assert verdict is None, verdict


def _service_manager_guard_verdict(node) -> str | None:
    """The failure for the guard calls logged since ``node``'s mark, or None when there were none."""
    calls = _service_manager_guard_calls_since(node)
    if not calls:
        return None
    return (f"this test ran a service manager tool through the test guard ({len(calls)} call(s), first: "
            f"{calls[0][:200]}); install an explicit fake ahead of the guard")


# The guard reads its log with the open and stat this conftest found when it
# loaded, never names a test can replace: tests monkeypatch Path's reads (one
# fails any Path.read_bytes), builtins.open (one fails any open, another hands
# back text for "rb") and os functions, and an autouse fixture that requests
# monkeypatch keeps such a patch in place until after this guard's teardown.
_GUARD_OPEN = open
_GUARD_STAT = os.stat


def _service_manager_guard_size() -> int:
    return _GUARD_STAT(SERVICE_MANAGER_GUARD_LOG).st_size


def _service_manager_guard_calls_since(node) -> list[str]:
    """The guard calls logged since ``node``'s mark, which then moves to the end of the log."""
    with _GUARD_OPEN(SERVICE_MANAGER_GUARD_LOG, "rb") as handle:
        data = handle.read()
    start, node.service_manager_guard_start = node.service_manager_guard_start, len(data)
    return [line for line in data[start:].decode("utf-8", "replace").splitlines() if line]


@pytest.fixture
def no_user_manager(tmp_path_factory, monkeypatch):
    """An explicit fake for a test whose code asks a user manager that is not there.

    Each guarded tool answers as on a machine with no user manager, such as a
    hosted CI runner: a message on stderr and exit 1. Production reads take
    that as "absent" or "unavailable". The guard stays behind it on PATH.
    """
    folder = tmp_path_factory.mktemp("no-user-manager")
    for name in _SERVICE_MANAGER_TOOLS:
        tool = folder / name
        tool.write_text('#!/bin/sh\necho "Failed to connect to bus: No medium found" >&2\nexit 1\n',
                        encoding="utf-8")
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return folder


@pytest.fixture
def service_manager_guard_calls(request):
    """Return a reader of the guard calls this test made; it also clears them, for the guard's own test."""
    return lambda: _service_manager_guard_calls_since(request.node)


# --- live state guard ------------------------------------------------------
#
# The operator's own Worker, Studio and installs keep their state in four
# folders of the home this session starts with. A test that writes there can
# break the live pair: one left the actor ledger tracker running, which wrote
# the real ledger with the test process as the loop, and every attach on the
# pair refused until the run ended.
#
# First, the session gets a home of its own: a private folder, set as HOME
# before any test module loads, so every default under ~ (the state, config
# and share folders, the ~/.cache memos, the Studio files) lands there, in this
# process and in every process a test starts. The checkouts tests find through
# the home, ~/ComfyUI and ~/monarch-env, are links to the operator's, so the
# real-model tests still run. The XDG folder variables are removed so they
# follow HOME. What the stand-in changes: git reads no ~/.gitconfig, ~/.cache
# (Hugging Face, Triton, pip) starts empty, a system Python started by a test
# sees no user site-packages, and the password database still names the real
# home, so code that reads the account's home from it (Studio's %h, the
# verified update's "home") still sees the operator's. The folder is
# /tmp/dgxm-h<pid>-<random>; a session killed before its atexit handler
# leaves it behind, and a later session removes it once no session holds its
# lock (session folders, above).
#
# Then a guard on the operator's own four folders, for the paths that do not
# go through HOME (one built from the password database, a test that sets HOME
# back, an absolute path). A test fails, by name, only for what is certainly
# its own:
# - In this process, an audit hook refuses each write under those folders
#   (an open for writing, a create, a rename or replace into them, a remove,
#   mkdir, link, chmod, utime or truncate) from any thread, before it
#   happens, with PermissionError, and records it. The test fails at
#   teardown, since code that swallows the error, as the ledger writer does,
#   would otherwise pass. An os.open relative to a dir_fd carries no folder
#   in its audit event, so the hook cannot judge it.
# - The real ledger names its writer: a ledger rewritten during the test
#   whose loop is this process or a live descendant of it fails the test.
# Any other change under those folders during a test is not charged to it. A
# file carries no writer, so the live Worker, another test run on this
# machine, an operator command and a child of this test all look the same;
# with the private HOME, a child reaches them only by such a path.
# Each test ends with a look at the folders (an entry added, removed or
# changed directly in one of them or in one of its subfolders; a file
# rewritten in place two levels down is not seen), and what changed goes into
# one notice at the end of the session. The live Worker's own places are left
# out: its ledger with the ledger's writer lock file, its runtime folder and
# the hardware-evidence folder. The ledger is judged by the loop it names
# instead: when a test ends with another loop in the record than it began
# with, and the test is not charged, the notice names both loops; the
# Worker's own rewrites keep the loop and add nothing.

_LIVE_STATE_RELS = (".local/state/dgx-monarch", ".config/systemd/user", ".config/dgx-monarch",
                    ".local/share/dgx-monarch")
_REAL_HOME = _OPERATOR_HOME
_HOME_CHECKOUTS = ("ComfyUI", "monarch-env")


_STAND_IN_NAME = re.compile(r"dgxm-h\d+-[A-Za-z0-9_]{8}")


def _install_stand_in_home() -> str:
    """Give this session a private HOME, with links to the checkouts tests find through it.

    A short folder under /tmp, ``dgxm-h<pid>-<random>``: socket paths built
    under the home must stay within the 108-byte limit of a Unix socket
    address. The session's atexit handler removes it; a session killed before
    that leaves it behind, and a later session removes it once its session
    lock is free (session folders above). The pid in the name is for people.
    """
    import shutil
    import tempfile

    # The same short root as the Worker's own runtime fallback (worker_process_env).
    root = "/tmp" if os.path.isdir("/tmp") else tempfile.gettempdir()  # noqa: S108
    remove_abandoned_session_folders(root, _STAND_IN_NAME)
    home = tempfile.mkdtemp(prefix=f"dgxm-h{os.getpid()}-", dir=root)
    hold_session_lock(home)
    for name in _HOME_CHECKOUTS:
        if os.path.isdir(os.path.join(_REAL_HOME, name)):
            os.symlink(os.path.join(_REAL_HOME, name), os.path.join(home, name))
    for name in (
        "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME",
        "DGXM_CLUSTER_TOML", "DGXM_FAMILY_MEMO_PATH",
    ):
        os.environ.pop(name, None)
    os.environ["HOME"] = home
    atexit.register(shutil.rmtree, home, True)  # removes the links, never what they name
    return home


STAND_IN_HOME = _install_stand_in_home()
REAL_STATE = os.path.join(_REAL_HOME, _LIVE_STATE_RELS[0])
REAL_LEDGER = os.path.join(REAL_STATE, "actor-procs.json")
# The folders the hook refuses, as written and as resolved; the guard's own
# test adds a folder of its own for the length of a check.
LIVE_STATE_ROOTS: list[str] = sorted({
    form for rel in _LIVE_STATE_RELS
    for form in (os.path.join(_REAL_HOME, rel), os.path.realpath(os.path.join(_REAL_HOME, rel)))})
# The live Worker writes these itself; the ledger is judged by the loop it names.
_LIVE_WRITERS_OWN = re.compile(
    r"actor-procs\.json(\.lock|\.\d+\.(\d+|nostat)\.\d+\.tmp)?|runtime|hardware-evidence")
LIVE_STATE_WRITES: list[str] = []
# (test, change) for each change under the folders that no test is charged with.
LIVE_STATE_SEEN: list[tuple[str, str]] = []
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# Audit event: the (path index, dir_fd index or None, follows) triples it
# writes. A path is always judged by where its entry stands: its folder with
# every link followed, then its last name. ``follows`` marks an operation that
# goes on through a link in the last name to what the link names (an open, a
# truncate, a change of mode, owner or times); such a path is judged by that
# target too. Removing, renaming or creating an entry acts on the entry, so
# an alias outside the folders may itself be removed or renamed. chmod and
# chown raise one event for both forms, so the no-follow forms are judged as
# the forms that follow.
_WRITE_EVENTS = {
    "os.mkdir": ((0, 2, False),), "os.remove": ((0, 1, False),), "os.rmdir": ((0, 1, False),),
    "os.rename": ((0, 2, False), (1, 3, False)), "os.symlink": ((1, 2, False),), "os.link": ((1, 3, False),),
    "os.chmod": ((0, 2, True),), "os.chown": ((0, 3, True),), "os.utime": ((0, 3, True),),
    "os.truncate": ((0, None, True),), "os.mkfifo": ((0, 2, False),), "os.mknod": ((0, 3, False),),
    "os.setxattr": ((0, None, True),), "os.removexattr": ((0, None, True),),
    "shutil.copyfile": ((1, None, True),), "shutil.rmtree": ((0, 1, False),),
    "shutil.move": ((0, None, False), (1, None, False)),
}
# Bound at load, like the guard's other reads: tests replace these names.
_GUARD_LSTAT_LINKS = os.lstat
_GUARD_READLINK = os.readlink
_GUARD_GETCWD = os.getcwd
_GUARD_AF_UNIX = socket.AF_UNIX
_LINKS_FOLLOWED_AT_MOST = 40


def _resolved(path: str) -> str:
    """``path`` made absolute with every symbolic link followed, as the kernel walks it.

    A name that does not exist stays as written, with the names after it.
    """
    pending = [part for part in path.split(os.sep) if part not in ("", ".")][::-1]
    done: list[str] = [] if os.path.isabs(path) else [part for part in _GUARD_GETCWD().split(os.sep) if part]
    links, missing = 0, False
    while pending:
        part = pending.pop()
        if part == "..":
            if done:
                done.pop()
            continue
        done.append(part)
        if missing:
            continue
        here = os.sep + os.sep.join(done)
        try:
            if not stat_module.S_ISLNK(_GUARD_LSTAT_LINKS(here).st_mode):
                continue
            target = _GUARD_READLINK(here)
        except OSError:
            missing = True
            continue
        links += 1
        if links > _LINKS_FOLLOWED_AT_MOST:
            raise OSError(errno.ELOOP, "too many links", path)
        done.pop()
        if os.path.isabs(target):
            done.clear()
        pending.extend(part for part in target.split(os.sep)[::-1] if part not in ("", "."))
    return os.sep + os.sep.join(done)


def _in_live_state(full: str) -> bool:
    return any(full == root or full.startswith(root + os.sep) for root in LIVE_STATE_ROOTS)


def _live_state_path(path: object, dir_fd: object = None, follows: bool = True) -> str | None:
    """The absolute path when the operation lands in a guarded folder, else None.

    Judged as written, then by where the entry stands (its folder resolved),
    then, for an operation that follows a link in the last name, by the
    resolved target: a write through an alias outside the folders is a write
    in them.
    """
    if isinstance(path, int) or path is None:
        return None
    try:
        text = os.fsdecode(path)
        if not os.path.isabs(text) and isinstance(dir_fd, int) and dir_fd >= 0:
            text = os.path.join(_GUARD_READLINK(f"/proc/self/fd/{dir_fd}"), text)
        full = os.path.abspath(text)
        if _in_live_state(full):
            return full
        folder, name = os.path.split(text.rstrip(os.sep))
        whole = name in ("", ".", "..") or text.endswith(os.sep)  # the kernel follows these to the end
        stands = _resolved(text) if whole else os.path.join(_resolved(folder or "."), name)
        if _in_live_state(stands):
            return stands
        target = _resolved(text) if follows and not whole else stands
    except (OSError, TypeError, ValueError):
        return None
    return target if _in_live_state(target) else None


def _sqlite_connect_path(target: object) -> str | None:
    if not isinstance(target, (str, bytes, os.PathLike)):
        return None
    text = os.fsdecode(target)
    if not text or text == ":memory:":
        return None
    if text.startswith("file:"):
        raw = text[5:].split("?", 1)[0]
        if raw.startswith("//localhost/"):
            raw = raw[len("//localhost"):]
        elif raw.startswith("///"):
            raw = raw[2:]
        text = _guard_unquote(raw)
        if not text or text == ":memory:":
            return None
    return text


def _live_state_target(event: str, args: tuple) -> str | None:
    if event == "open":
        if not (isinstance(args[2], int) and args[2] & _WRITE_FLAGS):
            return None
        triples: tuple = ((0, None, True),)
    elif event == "sqlite3.connect":
        db_path = _sqlite_connect_path(args[0]) if args else None
        return None if db_path is None else _live_state_path(db_path, None, True)
    elif event == "socket.bind":
        if len(args) < 2 or getattr(args[0], "family", None) != _GUARD_AF_UNIX:
            return None
        address = args[1]
        if not isinstance(address, (str, bytes)):
            return None
        text = os.fsdecode(address)
        if not text or text.startswith("\x00"):
            return None
        return _live_state_path(text, None, False)
    else:
        triples = _WRITE_EVENTS.get(event, ())
    for index, fd_index, follows in triples:
        full = _live_state_path(args[index], args[fd_index] if fd_index is not None else None, follows)
        if full is not None:
            return full
    return None


def _refuse_live_state_writes(event: str, args: tuple) -> None:
    try:
        full = _live_state_target(event, args)
    except Exception:  # an event shaped otherwise, or interpreter shutdown: never break the caller
        return
    if full is not None:
        test = os.environ.get("PYTEST_CURRENT_TEST", "collection or session set-up")
        LIVE_STATE_WRITES.append(f"{test}: {event} {full} (thread {threading.current_thread().name})")
        raise PermissionError(errno.EACCES, "test guard: this is the operator's live state; "
                              "write under tmp_path instead", full)


sys.addaudithook(_refuse_live_state_writes)


# Like the service manager guard, this guard reads with the functions found at
# load, never names a test can replace until after its teardown.
_GUARD_LSTAT = os.lstat
_GUARD_LISTDIR = os.listdir


def _entry_mark(path: str) -> tuple | None:
    try:
        info = _GUARD_LSTAT(path)
    except OSError:
        return None
    return (info.st_ino, info.st_mtime_ns, info.st_size, stat_module.S_ISDIR(info.st_mode))


def live_state_marks(roots: Sequence[str], live_writer: str | None = None) -> dict[str, tuple | None]:
    """Each folder and each entry directly in it, then in each subfolder of it, with its mark.

    A folder's own mark is the list of its entries, not its mtime: the live
    Worker's ledger write renames a temporary file into ``live_writer`` (the
    real state folder by default), which changes that folder's mtime alone,
    and its own entries are left out. A subfolder's mark changes when an entry
    in it is added, removed or renamed, so its contents need no listing.
    """
    live_writer = REAL_STATE if live_writer is None else live_writer
    marks: dict[str, tuple | None] = {}
    for root in roots:
        info = _entry_mark(root)
        marks[root] = info
        if info is None or not info[3]:
            continue
        try:
            names = _GUARD_LISTDIR(root)
        except OSError:
            continue
        kept = sorted(name for name in names if not (root == live_writer and _LIVE_WRITERS_OWN.fullmatch(name)))
        marks[root] = ("folder", info[0], tuple(kept))
        for name in kept:
            marks[os.path.join(root, name)] = _entry_mark(os.path.join(root, name))
    return marks


def live_state_changes(before: dict[str, tuple | None], roots: Sequence[str],
                       live_writer: str | None = None) -> list[str]:
    after = live_state_marks(roots, live_writer)
    return sorted(
        f"{'added' if before.get(path) is None else 'removed' if after.get(path) is None else 'changed'} {path}"
        for path in before.keys() | after.keys() if before.get(path) != after.get(path))


def ledger_loop(path: str, mark_before: tuple | None) -> int | None:
    """The loop pid of the ledger at ``path`` when it was rewritten since ``mark_before``, else None."""
    if _entry_mark(path) == mark_before:
        return None
    try:
        with _GUARD_OPEN(path, encoding="utf-8") as handle:
            return int(json.load(handle)["loop"]["pid"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


# The ledger's own file mark says nothing about who holds the record: the live
# Worker rewrites it every minute and keeps the same loop. So the loop it names
# is read before and after each test, as (pid, starttime), and a change of loop
# that the test is not charged with goes into the end notice. The file is read
# again only when its mark moved since the last read.
_LEDGER_LAST_READ: dict[str, tuple] = {}


def ledger_holder(path: str) -> tuple[int | None, int | None] | None:
    """The (pid, starttime) of the loop the ledger at ``path`` names; None when it names none or does not read."""
    mark = _entry_mark(path)
    last = _LEDGER_LAST_READ.get(path)
    if last is not None and last[0] == mark:
        return last[1]
    holder = None
    try:
        with _GUARD_OPEN(path, encoding="utf-8") as handle:
            loop = json.load(handle)["loop"]
        if loop is not None:
            starttime = loop.get("starttime")
            holder = (int(loop["pid"]), None if starttime is None else int(starttime))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        holder = None
    _LEDGER_LAST_READ[path] = (mark, holder)
    return holder


def ledger_loop_change(before: tuple | None, after: tuple | None) -> str | None:
    """The notice line for a ledger whose loop is another than before the test, else None.

    A rewrite that names the same loop, as the live Worker's heartbeat does, is no change.
    """
    if before == after:
        return None

    def named(holder: tuple | None) -> str:
        if holder is None:
            return "no loop"
        pid, starttime = holder
        try:  # field 22 of stat, after the command name: the start time
            with _GUARD_OPEN(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as handle:
                runs = starttime is None or int(handle.read().rpartition(")")[2].split()[19]) == starttime
        except (OSError, ValueError, IndexError):
            runs = False
        return f"loop {pid} (start {starttime}, {'running' if runs else 'not running'})"

    return f"the real ledger's loop changed from {named(before)} to {named(after)}"


def ledger_names_a_test_process(pid: int, root: int | None = None) -> str | None:
    """Why a loop pid is this test process (``root``) or a live descendant of it, or None."""
    root = os.getpid() if root is None else root
    if pid == root:
        return f"the real ledger names this test process ({pid}) as the loop"
    ancestor = pid
    for _ in range(64):
        try:
            with _GUARD_OPEN(f"/proc/{ancestor}/stat", encoding="utf-8", errors="replace") as handle:
                ancestor = int(handle.read().rpartition(")")[2].split()[1])
        except (OSError, ValueError, IndexError):
            return None  # gone, or unreadable: it cannot be tied to this test
        if ancestor == root:
            return f"the real ledger names a process this test started ({pid}) as the loop"
        if ancestor <= 1:
            return None
    return None


def _live_tracker_threads() -> set[threading.Thread]:
    """Return currently alive actor-ledger tracker daemon threads."""
    return {
        thread for thread in threading.enumerate()
        if thread.name == "dgxm-actor-ledger" and thread.is_alive()
    }


# A guard's verdict stays a failure for a test marked xfail. pytest's skipping
# plugin turns every failed phase of such a test into an expected failure,
# teardown included, which would report the verdict as XFAIL and never print
# it. The live state guard runs in an unconditional teardown hook wrapper (so
# even a module fixture that catches a write and skips cannot bypass it); the
# environment, comfy and logging guards run beside it and add their verdicts
# as notes when another error is already on its way, so one error can hold
# several verdicts, and so can a group of teardown errors. Guards mark an error
# they add a note to (the attribute below), and this guard's report hook keeps
# the outcome failed for any teardown error that holds a verdict of any guard.

LIVE_STATE_GUARD_PLUGIN = "dgx_monarch_live_state_guard"
_HOLDS_VERDICT = "_dgxm_holds_guard_verdict"


class LiveStateWrite(pytest.fail.Exception):
    """The guard's verdict, kept a failure for a test marked xfail as well."""


def holds_guard_verdict(error: BaseException | None) -> bool:
    """Whether a teardown error is a guard's verdict, carries one as a note, or groups one that does."""
    if error is None:
        return False
    if (isinstance(error, (LiveStateWrite, ComfyLeak, EnvironmentLeak, LoggingLeak))
            or getattr(error, _HOLDS_VERDICT, False)):
        return True
    return isinstance(error, BaseExceptionGroup) and any(holds_guard_verdict(each) for each in error.exceptions)


def keep_guard_verdict_failed(call, report):
    """Put a teardown report that holds a guard's verdict back to failed, with every verdict in its text.

    pytest prints a failure raised without a traceback as its message alone,
    so a verdict that a later guard added to such an error as a note would
    never be read; the notes are added to the report here.
    """
    if call.when == "teardown" and call.excinfo is not None and holds_guard_verdict(call.excinfo.value):
        report.outcome = "failed"
        if hasattr(report, "wasxfail"):
            del report.wasxfail
        error = call.excinfo.value
        notes = getattr(error, "__notes__", None)
        if notes and isinstance(error, pytest.fail.Exception) and not error.pytrace:
            text = str(report.longrepr)
            missing = [note for note in notes if note not in text]
            if missing:
                report.longrepr = "\n".join([text, *missing])
    return report


class _LiveStateGuard:
    """The live state guard's setup, teardown, and report hooks, registered as one plugin."""

    def __init__(self) -> None:
        self.consumed_writes = len(LIVE_STATE_WRITES)
        self.reported_trackers: set[threading.Thread] = set()

    @pytest.hookimpl(specname="pytest_runtest_setup", wrapper=True, tryfirst=True)
    def pytest_live_state_guard_setup(self, item):
        """Snapshot live state before any session, module, or function fixture runs."""
        roots = (REAL_STATE, *(os.path.join(_REAL_HOME, rel) for rel in _LIVE_STATE_RELS[1:]))
        item.live_state_writes_start = self.consumed_writes
        item._dgxm_live_state_before = (
            roots,
            live_state_marks(roots),
            _entry_mark(REAL_LEDGER),
            ledger_holder(REAL_LEDGER),
            _live_tracker_threads() | self.reported_trackers,
        )
        return (yield)

    def _verdict(self, item) -> str | None:
        pre = getattr(item, "_dgxm_live_state_before", None)
        if pre is None:
            return None
        item._dgxm_live_state_before = None
        roots, marks, ledger, holder, trackers_before = pre
        LIVE_STATE_SEEN.extend((item.nodeid, change) for change in live_state_changes(marks, roots))
        start = getattr(item, "live_state_writes_start", self.consumed_writes)
        found = LIVE_STATE_WRITES[start:]
        self.consumed_writes = len(LIVE_STATE_WRITES)
        leaked_trackers = _live_tracker_threads() - trackers_before
        if leaked_trackers:
            self.reported_trackers.update(leaked_trackers)
            found = [*found, f"this test left {len(leaked_trackers)} live dgxm-actor-ledger tracker thread(s) running"]
        pid = ledger_loop(REAL_LEDGER, ledger)
        named = None if pid is None else ledger_names_a_test_process(pid)
        if named:
            found = [*found, named]
        else:  # another loop than before, by a process that cannot be tied to this test: into the notice
            change = ledger_loop_change(holder, ledger_holder(REAL_LEDGER))
            if change:
                LIVE_STATE_SEEN.append((item.nodeid, change))
        if not found:
            return None
        return (f"this test wrote, or a process it started wrote, under the operator's live state "
                f"({len(found)}; the first: {found[0][:300]}). Point HOME or the path at tmp_path")

    @pytest.hookimpl(specname="pytest_runtest_teardown", wrapper=True)
    def pytest_live_state_guard_teardown(self, item):
        """Verify live state unconditionally after every test, including setup skips and failures."""
        try:
            result = yield
        except BaseException as error:
            verdict = self._verdict(item)
            if verdict:
                error.add_note(verdict)
                setattr(error, _HOLDS_VERDICT, True)
            raise
        verdict = self._verdict(item)
        if verdict:
            # With its traceback: pytest prints notes added by later guards cleanly.
            raise LiveStateWrite(verdict)
        return result

    @pytest.hookimpl(specname="pytest_runtest_makereport", wrapper=True, tryfirst=True)
    def pytest_live_state_guard_makereport(self, call):
        """Keep the verdict a failure for a test marked xfail (see the environment guard)."""
        return keep_guard_verdict_failed(call, (yield))


@pytest.hookimpl(specname="pytest_configure")
def pytest_live_state_guard_configure(config):
    """Register the report hook as a plugin of its own, which no node's hook proxy can drop."""
    if not config.pluginmanager.has_plugin(LIVE_STATE_GUARD_PLUGIN):
        config.pluginmanager.register(_LiveStateGuard(), name=LIVE_STATE_GUARD_PLUGIN)


def live_state_notice(seen: Sequence[tuple[str, str]]) -> list[str]:
    """The end-of-session lines for changes under the live folders that no test was charged with."""
    if not seen:
        return []
    by_path: dict[str, list[str]] = {}
    for test, change in seen:
        by_path.setdefault(change, []).append(test)
    lines = ["Changes under the operator's live state folders during this run, charged to no test:"]
    for change, tests in sorted(by_path.items()):
        lines.append(f"  {change}: {len(tests)} time(s), during {tests[0]}"
                     + (f" .. {tests[-1]}" if len(tests) > 1 else ""))
    lines.append("If nothing else on this machine was writing there (a live Worker, another test run, "
                 "an operator command), a child process of those tests did.")
    return lines


@pytest.fixture
def live_state_guard_writes(request):
    """Return a reader of the writes the hook refused in this test; it also clears them, for the guard's own test."""
    def read() -> list[str]:
        start = request.node.live_state_writes_start
        now = len(LIVE_STATE_WRITES)
        request.node.live_state_writes_start = now
        plugin = request.config.pluginmanager.get_plugin(LIVE_STATE_GUARD_PLUGIN)
        if plugin is not None:
            plugin.consumed_writes = now
        return LIVE_STATE_WRITES[start:now]

    return read


# --- comfy module guard ----------------------------------------------------
#
# Real-ComfyUI imports and stubs share module names. Leaking either can change
# later imports or make ImportError branches unreachable. At each module
# boundary, after fixture teardown, compare watched modules and sys.path with
# the post-collection baseline. Report leaks on the module's last test and
# restore the baseline before the next module runs.
#
# Watch comfy/comfy.*, all modules loaded from a ComfyUI checkout, and local
# copies or stubs using its top-level names (including folder_paths and comfy_*).
# Installed comfy_* distributions are ordinary lazy imports and are exempt, and
# so are the suite's own comfy_* helpers beside this conftest.
# Session/package fixtures temporarily extend the baseline; their finalizers
# must restore their own changes or the final test reports the fixture's leak.
#
# Exempt the checkout root, its ancestors, and src by resolved path. pytest's
# Package setup inserts the root (or its parent for an identifier-named root)
# after collection, and __init__.py may then insert src. This exemption also
# means the guard cannot detect a test removing one of those entries.
#
# Register a separate plugin: the hook proxy for session/package fixtures
# excludes this conftest because it is not visible from the repository root.
# Use specname with distinct configure-function names so registering the
# environment guard below cannot replace this guard's registration hook.

COMFY_GUARD_PLUGIN = "dgx_monarch_comfy_guard"
_COMFY_GUARD_TOP_NAMES = frozenset({
    "folder_paths", "node_helpers", "nodes", "server", "execution", "latent_preview",
    "protocol", "utils", "app", "api_server", "middleware", "alembic_db", "cuda_malloc",
    "hook_breaker_ac10a0", "comfyui_version", "main",
})
_COMFY_GUARD_ABSENT = object()


_COMFY_HOLDS_VERDICT = "_dgxm_holds_guard_verdict"


class ComfyLeak(pytest.fail.Exception):
    """The guard's verdict, kept a failure for a test marked xfail as well."""


def _comfy_holds_verdict(error: BaseException | None) -> bool:
    if error is None:
        return False
    if isinstance(error, ComfyLeak) or getattr(error, _COMFY_HOLDS_VERDICT, False):
        return True
    return isinstance(error, BaseExceptionGroup) and any(
        _comfy_holds_verdict(each) for each in error.exceptions)


class _ComfyGuard:
    """The guard's hooks and the state they share, registered as one plugin.

    ``baseline`` is the watched part of sys.modules, by name, and ``path`` the
    sys.path, that every module must hand back; both are None until collection
    has finished. ``root`` and ``root_src`` are the resolved paths the path
    comparison skips, with the root's ancestors. A wider fixture's claim is what the baseline held, or
    that it held nothing, for each name its setup changed, the path to return
    to once it finishes, and the live path before and after its setup, so
    its own entries can be told from another fixture's. ``notes`` names the
    wider fixtures that finished without putting their entries back, for the
    next verdict.
    """

    def __init__(self) -> None:
        self.baseline: dict[str, object] | None = None
        self.baseline_attrs: dict[str, dict[str, object]] = {}
        self.path: list[str] | None = None
        self.root = ""
        self.root_src = ""
        self.seconds = 0.0
        self.checkout_dirs: dict[str, bool] = {}
        self.verdicts: dict[str, tuple[int, bool]] = {}
        self.resolved: dict[str, bool] = {}
        self.claims: dict[object, tuple[dict[str, object], dict[str, dict[str, object] | None], list[str], list[str], list[str]]] = {}
        self.notes: list[str] = []

    @staticmethod
    def _module_attrs(module: object) -> dict[str, object] | None:
        try:
            return dict(vars(module))
        except TypeError:
            return None

    @staticmethod
    def own(module: object, attribute: str) -> object:
        """A module's own attribute, read without running a module-level __getattr__.

        Lazy packages such as transformers answer any name their namespace
        lacks by importing a submodule, so a plain getattr over sys.modules
        would run imports from inside the guard. A hosted runner hit this on
        2026-10-05: the import failed on a missing optional dependency.
        Objects without a namespace, and names the namespace lacks, read None.
        """
        try:
            return vars(module).get(attribute)
        except TypeError:
            return None

    @staticmethod
    def location(module: object) -> str | None:
        """The file, or first package directory, a module came from; None for a stub."""
        location = _ComfyGuard.own(module, "__file__")
        if not location:
            paths = _ComfyGuard.own(module, "__path__")
            if paths is not None:
                try:
                    location = next(iter(paths), None)
                except (KeyError, TypeError):
                    # A namespace package's path re-resolves through its parent
                    # in sys.modules, and raises once the parent is gone. The
                    # entries it last resolved are still on the object.
                    inner = getattr(paths, "_path", None)
                    location = inner[0] if isinstance(inner, list) and inner else None
        return location if isinstance(location, str) else None

    def under_checkout(self, directory: str) -> bool:
        """Does this directory, or one above it, hold comfy/options.py? Memoized."""
        known = self.checkout_dirs.get(directory)
        if known is None:
            parent = os.path.dirname(directory)
            known = os.path.isfile(os.path.join(directory, "comfy", "options.py")) or (
                parent != directory and self.under_checkout(parent))
            self.checkout_dirs[directory] = known
        return known

    def watches(self, name: str, module: object) -> bool:
        top = name.partition(".")[0]
        if top == "comfy":
            return True
        named = top in _COMFY_GUARD_TOP_NAMES or top.startswith("comfy_")
        location = self.location(module)
        if location is None:
            return named
        directory = os.path.dirname(os.path.abspath(location))
        if self.under_checkout(directory):
            return True
        if directory == os.path.dirname(os.path.abspath(__file__)):
            return False
        parts = directory.split(os.sep)
        return named and "site-packages" not in parts and "dist-packages" not in parts

    def snapshot(self) -> dict[str, object]:
        """The watched entries of sys.modules, by name. Verdicts are memoized per module object."""
        watched: dict[str, object] = {}
        for name, module in list(sys.modules.items()):
            cached = self.verdicts.get(name)
            if cached is None or cached[0] != id(module):
                cached = (id(module), self.watches(name, module))
                self.verdicts[name] = cached
            if cached[1]:
                watched[name] = module
        return watched

    def describe(self, module: object) -> str:
        location = self.location(module)
        return "stub, no file" if location is None else location

    def is_own(self, entry: str) -> bool:
        """Is this sys.path entry the root, a directory above it, or the root's src? Memoized."""
        own = self.resolved.get(entry)
        if own is None:
            resolved = os.path.realpath(entry)
            own = self.resolved[entry] = (
                resolved == self.root_src or os.path.commonpath([self.root, resolved]) == resolved)
        return own

    def compared_path(self, path: list[str]) -> list[str]:
        """sys.path without the checkout's own entries."""
        return [entry for entry in path if not self.is_own(entry)]

    @pytest.hookimpl(specname="pytest_collection_finish")
    def pytest_comfy_guard_baseline(self, session):
        """Take the baseline after collection: every import collection made is in it."""
        self.root = os.path.realpath(str(session.config.rootpath))
        self.root_src = os.path.join(self.root, "src")
        self.resolved.clear()
        self.baseline = self.snapshot()
        self.baseline_attrs = {}
        for name, mod in self.baseline.items():
            attrs = self._module_attrs(mod)
            if attrs is not None:
                self.baseline_attrs[name] = attrs
        self.path = list(sys.path)

    @pytest.hookimpl(specname="pytest_fixture_setup", wrapper=True)
    def pytest_comfy_guard_fixture_setup(self, fixturedef):
        """Credit a session- or package-scoped fixture with what its setup installs.

        Its modules and path entries join the baseline until it is finalized;
        the claim remembers what the baseline held before, or that it held
        nothing.
        """
        if fixturedef.scope in ("function", "class", "module") or self.baseline is None:
            return (yield)
        assert self.path is not None
        before = self.snapshot()
        live_path_before = list(sys.path)
        try:
            return (yield)
        finally:
            after = self.snapshot()
            held: dict[str, object] = {}
            held_attrs: dict[str, dict[str, object] | None] = {}
            for name in before.keys() | after.keys():
                if before.get(name, _COMFY_GUARD_ABSENT) is not after.get(name, _COMFY_GUARD_ABSENT):
                    held[name] = self.baseline.get(name, _COMFY_GUARD_ABSENT)
                    held_attrs[name] = self.baseline_attrs.get(name)
                    if name in after:
                        self.baseline[name] = after[name]
                        attrs = self._module_attrs(after[name])
                        if attrs is not None:
                            self.baseline_attrs[name] = attrs
                        else:
                            self.baseline_attrs.pop(name, None)
                    else:
                        self.baseline.pop(name, None)
                        self.baseline_attrs.pop(name, None)
            if held or list(sys.path) != live_path_before:
                # The baseline path becomes the path as this fixture left it;
                # the claim keeps the one to return to once it is finalized.
                self.claims[fixturedef] = (held, held_attrs, list(self.path), live_path_before, list(sys.path))
                self.path = list(sys.path)

    @pytest.hookimpl(specname="pytest_fixture_post_finalizer")
    def pytest_comfy_guard_fixture_finished(self, fixturedef):
        """A finished wider-scoped fixture's claim ends: the baseline wants its earlier entries back.

        pytest calls this after the fixture's own teardown, so an entry still
        different from what the baseline held is one the fixture did not put
        back; the next verdict names the fixture beside it.
        """
        claim = self.claims.pop(fixturedef, None)
        if claim is None or self.baseline is None:
            return
        held, held_attrs, path_before, live_before, live_after = claim
        left: list[str] = []
        for name, earlier in held.items():
            if earlier is _COMFY_GUARD_ABSENT:
                self.baseline.pop(name, None)
                self.baseline_attrs.pop(name, None)
                if name in sys.modules:
                    left.append(name)
            else:
                self.baseline[name] = earlier
                if held_attrs.get(name) is not None:
                    self.baseline_attrs[name] = held_attrs[name]
                else:
                    self.baseline_attrs.pop(name, None)
                if sys.modules.get(name) is not earlier:
                    left.append(name)
        # Only the entries this fixture's own setup added or removed, by
        # count, so a leak by another fixture still live is not laid on it.
        before, after, now = (self.compared_path(path) for path in (live_before, live_after, sys.path))
        for entry in sorted(set(before) | set(after)):
            was, became, is_now = before.count(entry), after.count(entry), now.count(entry)
            if (became > was and is_now > was) or (became < was and is_now < was):
                left.append(f"sys.path entry {entry}")
        self.path = path_before
        if left:
            self.notes.append(
                f"the {fixturedef.scope}-scoped fixture {fixturedef.argname!r} finished here "
                "without putting back " + ", ".join(sorted(left)))

    def verdict(self, item, nextitem) -> str | None:
        """At a module boundary, the difference from the baseline, after restoring it."""
        if self.baseline is None or self.path is None:
            return None
        module = item.getparent(pytest.Module)
        if nextitem is not None and nextitem.getparent(pytest.Module) is module:
            return None
        started = time.perf_counter()
        try:
            baseline = self.baseline
            notes, self.notes = self.notes, []
            now = self.snapshot()
            added = sorted(name for name in now if name not in baseline)
            removed = sorted(name for name in baseline if name not in now)
            replaced = sorted(name for name in now if name in baseline and now[name] is not baseline[name])
            path_now = self.compared_path(sys.path)
            path_base = self.compared_path(self.path)
            if not (added or removed or replaced) and path_now == path_base:
                return None
            where = item.nodeid.split("::", 1)[0]
            lines = [f"{where} left comfy modules or sys.path changed after its last test; "
                     "the guard has put the baseline back:"]
            if added:
                lines.append("  added: " + ", ".join(
                    f"{name} ({self.describe(now[name])})" for name in added))
            if removed:
                lines.append("  removed: " + ", ".join(removed))
            if replaced:
                lines.append("  replaced: " + ", ".join(
                    f"{name} (now {self.describe(now[name])})" for name in replaced))
            path_added = [entry for entry in path_now if path_now.count(entry) > path_base.count(entry)]
            path_removed = [entry for entry in path_base if path_base.count(entry) > path_now.count(entry)]
            if path_added:
                lines.append("  sys.path added: " + ", ".join(sorted(set(path_added))))
            if path_removed:
                lines.append("  sys.path removed: " + ", ".join(sorted(set(path_removed))))
            if path_now != path_base and not path_added and not path_removed:
                lines.append("  sys.path reordered")
            lines.extend("  " + note for note in notes)
            lines.append(
                "A test or fixture in this module installed or imported these and did not take "
                "them back. Restore exactly what you removed, drop what you inserted, and leave "
                "sys.path as you found it (tests/test_auto_latent_downscale.py::real_comfy shows "
                "the shape).")
            for name in added:
                sys.modules.pop(name, None)
            for name in removed + replaced:
                sys.modules[name] = baseline[name]
            # Restore parent module attributes for added, removed, and replaced
            # dotted submodules without touching unrelated attributes or running
            # lazy __getattr__ hooks.
            for name in sorted(added, key=lambda item: item.count("."), reverse=True):
                if "." not in name:
                    continue
                parent_name, attr = name.rsplit(".", 1)
                parent = sys.modules.get(parent_name)
                if parent is None:
                    continue
                try:
                    parent_vars = vars(parent)
                except TypeError:
                    continue
                if parent_vars.get(attr, _COMFY_GUARD_ABSENT) is not now[name]:
                    continue
                orig_parent_vars = self.baseline_attrs.get(parent_name)
                if orig_parent_vars is not None and attr in orig_parent_vars:
                    parent_vars[attr] = orig_parent_vars[attr]
                else:
                    parent_vars.pop(attr, None)
            for name in sorted(removed + replaced, key=lambda item: item.count(".")):
                if "." not in name:
                    continue
                parent_name, attr = name.rsplit(".", 1)
                parent = sys.modules.get(parent_name)
                if parent is None or parent is not baseline.get(parent_name):
                    continue
                try:
                    parent_vars = vars(parent)
                except TypeError:
                    continue
                orig_parent_vars = self.baseline_attrs.get(parent_name)
                if orig_parent_vars is not None and attr in orig_parent_vars:
                    parent_vars[attr] = orig_parent_vars[attr]
                elif name in now and parent_vars.get(attr, _COMFY_GUARD_ABSENT) is now[name]:
                    parent_vars.pop(attr, None)
            if path_now != path_base:
                own = [entry for entry in sys.path if self.is_own(entry)]
                sys.path[:] = own + path_base
            return "\n".join(lines)
        finally:
            self.seconds += time.perf_counter() - started

    @pytest.hookimpl(specname="pytest_runtest_teardown", wrapper=True)
    def pytest_comfy_guard_teardown(self, item, nextitem):
        """Check the comfy namespace once pytest has torn down the module's fixtures.

        The comparison runs after the yield, so every fixture of the finished
        module, monkeypatch and module-scoped ones included, has been
        finalized, and so has every session-scoped fixture when the item is
        the last. The restore comes first, so one leak cannot reach the files
        after it.
        """
        try:
            result = yield
        except BaseException as error:
            verdict = self.verdict(item, nextitem)
            if verdict:
                error.add_note(verdict)
                setattr(error, _COMFY_HOLDS_VERDICT, True)
            raise
        verdict = self.verdict(item, nextitem)
        if verdict:
            raise ComfyLeak(verdict, pytrace=False)
        return result

    @pytest.hookimpl(specname="pytest_runtest_makereport", wrapper=True, tryfirst=True)
    def pytest_comfy_guard_makereport(self, call):
        """Keep the verdict a failure for a test marked xfail, including attached notes."""
        report = yield
        if (call.when == "teardown" and call.excinfo is not None
                and _comfy_holds_verdict(call.excinfo.value)):
            report.outcome = "failed"
            if hasattr(report, "wasxfail"):
                del report.wasxfail
            error = call.excinfo.value
            notes = getattr(error, "__notes__", None)
            if notes and isinstance(error, pytest.fail.Exception) and not error.pytrace:
                text = str(report.longrepr)
                missing = [note for note in notes if note not in text]
                if missing:
                    report.longrepr = "\n".join([text, *missing])
        return report


@pytest.hookimpl(specname="pytest_configure")
def pytest_comfy_guard_configure(config):
    """Register the guard as a plugin of its own, which no node's hook proxy can drop."""
    if not config.pluginmanager.has_plugin(COMFY_GUARD_PLUGIN):
        config.pluginmanager.register(_ComfyGuard(), name=COMFY_GUARD_PLUGIN)
# --- end comfy module guard -------------------------------------------------


# The environment guard, and the fixture that satisfies it.
#
# Environment changes affect later tests and child processes. Hook wrappers
# enclose pytest's setup and teardown, so checks run outside every fixture's
# lifetime, including monkeypatch and wider-scoped fixtures. A fixture cannot
# provide those ordering guarantees. Use a separately registered plugin for
# the same session/package hook-proxy reason as the ComfyUI guard above.
#
# Only PYTEST_CURRENT_TEST is exempt. The guard reads os.environ, so direct
# os.putenv writes are invisible (none exist in this repository). Wider fixtures
# own variables changed during setup; teardown-only writes are attributed to
# the finishing test without a fixture owner.

ENVIRON_GUARD_PLUGIN = "dgx_monarch_environ_guard"


def _environ_now() -> dict[str, str]:
    """os.environ without PYTEST_CURRENT_TEST, which pytest rewrites at every phase."""
    return {name: value for name, value in os.environ.items() if name != "PYTEST_CURRENT_TEST"}


def _environ_changes(
    before: dict[str, str], after: dict[str, str],
) -> dict[str, tuple[str | None, str | None]]:
    """Each variable that differs, with its value on both sides; None is unset."""
    if before == after:
        return {}
    return {name: (before.get(name), after.get(name))
            for name in sorted(before.keys() | after.keys())
            if before.get(name) != after.get(name)}


def _environ_put(target, name: str, value: str | None) -> None:
    if value is None:
        target.pop(name, None)
    else:
        target[name] = value


def _restore_environ(saved: dict[str, str]) -> dict[str, tuple[str | None, str | None]]:
    """Put os.environ back to ``saved`` exactly, and return what had changed."""
    changes = _environ_changes(saved, _environ_now())
    for name, (was, _now) in changes.items():
        _environ_put(os.environ, name, was)
    return changes


def _environ_change_kind(was: str | None, now: str | None) -> str:
    """Describe how an environment variable changed without printing any value."""
    if was is None:
        return "added"
    if now is None:
        return "removed"
    return "changed"


@pytest.fixture
def isolated_environ():
    """Let this test's in-process code write os.environ, then put it all back.

    For a test that runs production code which sets the environment on purpose,
    as a worker does for its own process: a mesh bring-up plants the driver
    marker, ``setup_impl`` pins the CUDA device and the NCCL launch order.
    Every variable added is removed, and every one changed or removed gets its
    old value back.

    ``monkeypatch.setenv`` is still the tool for one variable the test sets
    itself. ``monkeypatch.delenv`` of a variable that is absent records nothing
    to undo, so it does not contain production code that sets the variable
    afterwards; this fixture does.
    """
    saved = _environ_now()
    yield
    _restore_environ(saved)


@pytest.fixture
def yunchang_loads(monkeypatch):
    """Worker setup reads that yunchang loads here, whatever torch is installed.

    For a test that runs ``setup_impl`` with stand-ins and is about something else. On a torch
    without ``torch.jit.script`` setup would refuse the installed yunchang before it got there
    (``yunchang_load``). Only the reading is replaced: the check itself still runs. Never for a
    test about that refusal, so no test gets this without its name.
    """
    from dgx_monarch import yunchang_load

    reading = f"{yunchang_load.LINE_PREFIX}{yunchang_load.OK} torch=stand-in yunchang=stand-in"
    monkeypatch.setattr(yunchang_load, "setup_reading", lambda: reading)


class EnvironmentLeak(pytest.fail.Exception):
    """The guard's verdict, kept a failure for a test marked xfail as well."""


class _EnvironGuard:
    """The guard's hooks and the state they share, registered as one plugin.

    ``expected`` is the environment the running test must hand back. A wider
    fixture's claim is each variable its setup changed with the value due back
    when the fixture finishes; ``tainted`` holds, for such a variable, a value
    the test had written before the fixture set it, which the fixture may hand
    back believing it the original. ``before_claim`` is this test's share of
    those, for its own verdict, and ``notes`` the owner clause the verdict adds
    to a variable.
    """

    def __init__(self) -> None:
        self.expected: dict[str, str] | None = None
        self.claims: dict[object, dict[str, str | None]] = {}
        self.tainted: dict[object, dict[str, str | None]] = {}
        self.setups: list[dict[str, str]] = []
        self.before_claim: dict[str, tuple[str | None, str | None, object]] = {}
        self.notes: dict[str, str] = {}
        self.baseline_imported = False

    @staticmethod
    def _describe(fixturedef) -> str:
        return f"{fixturedef.scope}-scoped fixture {fixturedef.argname!r}"

    def _baseline_imports(self) -> None:
        """Import environment-writing libraries before recording the baseline.

        The node pack sets attach timeout and compile-cache variables, and Monarch's
        own import sets the execution id; importing both here makes them part of
        every test's baseline. The node pack does not import Monarch (the driver
        loads it after policy admission), so Monarch is imported separately. The
        quarantine fixture would otherwise import them during the first test's setup.

        ComfyUI or xfuser may lazily import cv2, which changes LD_LIBRARY_PATH.
        Import it once here and restore that variable so later tests and child
        processes do not inherit an import-order-dependent library path.
        """
        if self.baseline_imported:
            return
        import dgx_monarch.nodes  # noqa: F401

        try:
            import monarch  # noqa: F401
        except ImportError:
            pass

        library_path = os.environ.get("LD_LIBRARY_PATH")
        try:
            import cv2  # noqa: F401
        except ImportError:
            pass
        finally:
            _environ_put(os.environ, "LD_LIBRARY_PATH", library_path)
        self.baseline_imported = True

    @pytest.hookimpl(specname="pytest_runtest_setup", wrapper=True)
    def pytest_environ_guard_setup(self):
        """Record the environment this test must hand back, before any fixture runs."""
        self._baseline_imports()
        self.notes.clear()
        self.before_claim.clear()
        self.expected = _environ_now()
        return (yield)

    @pytest.hookimpl(specname="pytest_fixture_setup", wrapper=True)
    def pytest_environ_guard_fixture_setup(self, fixturedef):
        """Book what a module-, class-, package- or session-scoped fixture sets.

        Such a fixture owns its variables for its own lifetime, which spans
        tests: they appear during the first test that uses it and go during the
        last. So its setup's changes join what the running test must hand back,
        and each variable is due back, when the fixture finishes, as the test
        found it. A variable the test had already changed when the outermost
        wider fixture in flight started is the test's own leak, booked for its
        verdict: the fixture may hand that value back as if it were the
        original.
        """
        if fixturedef.scope == "function":
            return (yield)
        before = _environ_now()
        self.setups.append(before)
        try:
            return (yield)
        finally:
            self.setups.pop()
            changes = _environ_changes(before, _environ_now())
            if changes and self.expected is not None:
                outermost = self.setups[0] if self.setups else before
                claim = self.claims.setdefault(fixturedef, {})
                for name, (_was, now) in changes.items():
                    if name not in claim:
                        owed = self.expected.get(name)
                        claim[name] = owed
                        found = outermost.get(name)
                        if found != owed:
                            self.tainted.setdefault(fixturedef, {})[name] = found
                            self.before_claim[name] = (owed, found, fixturedef)
                    _environ_put(self.expected, name, now)
                    # A fixture that set this one up from inside its own body
                    # did not make the change, so it must not claim it as well.
                    for outer in self.setups:
                        _environ_put(outer, name, now)

    @pytest.hookimpl(specname="pytest_fixture_post_finalizer")
    def pytest_environ_guard_fixture_finished(self, fixturedef):
        """A finished fixture's claim ends: its variables are due back as they were.

        pytest calls this after the fixture's own teardown. A fixture that did
        not put back what it set while setting up therefore fails the test it
        finished in, by name. One that hands back the value a test had written
        before it set the variable has done its part; that test was failed for
        the write, so the original goes back without a second verdict.
        """
        claim = self.claims.pop(fixturedef, None)
        tainted = self.tainted.pop(fixturedef, {})
        if not claim or self.expected is None:
            return
        for name, owed in claim.items():
            _environ_put(self.expected, name, owed)
            if name in tainted and os.environ.get(name) == tainted[name]:
                _environ_put(os.environ, name, owed)
            else:
                self.notes[name] = f"the {self._describe(fixturedef)} finished here without putting it back"

    def _verdict(self) -> str | None:
        """Restore whatever the finished test left changed, and say what it was."""
        expected, self.expected = self.expected, None
        if expected is None:
            return None
        changes = _restore_environ(expected)
        for name, (owed, found, fixturedef) in self.before_claim.items():
            if name in changes:
                self.notes[name] = (
                    f"the {self._describe(fixturedef)} set it during this test, after the test had "
                    f"{_environ_change_kind(owed, found)} it; the teardown of that change removed the "
                    "fixture's value")
            else:
                changes[name] = (owed, found)
                self.notes[name] = (
                    f"changed before the {self._describe(fixturedef)} set it"
                    + (", which holds it until it finishes" if fixturedef in self.claims else ""))
        if not changes:
            return None
        for name in changes:
            if name not in self.notes:
                for fixturedef, claim in self.claims.items():
                    if name in claim:
                        self.notes[name] = f"the {self._describe(fixturedef)} holds it until it finishes"
        lines = ["this test left os.environ changed; the guard has put it back:"]
        for name in sorted(changes):
            was, now = changes[name]
            note = self.notes.get(name)
            lines.append(f"  {name}: {_environ_change_kind(was, now)}"
                         + (f" ({note})" if note else ""))
        lines.append(
            "Request the isolated_environ fixture in a test that runs code which writes the "
            "environment, or use monkeypatch.setenv for one variable the test sets itself. "
            "A wider fixture puts back what it set in its own teardown.")
        return "\n".join(lines)

    @pytest.hookimpl(specname="pytest_runtest_teardown", wrapper=True)
    def pytest_environ_guard_teardown(self):
        """Restore the environment a test changed, and fail that test.

        The comparison runs after every fixture of the test has been torn down,
        monkeypatch included, and after any wider fixture that ends with this
        test. The restore comes first, so one leak cannot reach the tests after
        it.
        """
        try:
            result = yield
        except BaseException as error:
            verdict = self._verdict()
            if verdict:
                error.add_note(verdict)
                error._dgxm_holds_guard_verdict = True  # type: ignore[attr-defined]  # kept failed under xfail
            raise
        verdict = self._verdict()
        if verdict:
            raise EnvironmentLeak(verdict, pytrace=False)
        return result

    @pytest.hookimpl(specname="pytest_runtest_makereport", wrapper=True, tryfirst=True)
    def pytest_environ_guard_makereport(self, call):
        """Keep the verdict a failure for a test marked xfail, including attached notes."""
        return keep_guard_verdict_failed(call, (yield))


@pytest.hookimpl(specname="pytest_configure")
def pytest_environ_guard_configure(config):
    """Register the guard as a plugin of its own, which no node's hook proxy can drop."""
    if not config.pluginmanager.has_plugin(ENVIRON_GUARD_PLUGIN):
        config.pluginmanager.register(_EnvironGuard(), name=ENVIRON_GUARD_PLUGIN)


# --- logging guard -----------------------------------------------------------
#
# Logging is process state. A test that leaves the root logger or a node-pack
# logger changed (a level, logging.disable, disabled, propagate, a handler)
# changes what every later test's caplog sees, far from the cause. Each test
# must hand back the root logger, the dgx_monarch loggers and logging.disable
# as it found them; the guard puts back what one left changed, so the leak
# stops there, and fails that test by name.
#
# pytest's own capture handlers come and go with each phase and are left out.
# A node-pack logger that get_logger configures for the first time (its one
# handler, INFO, no propagation) is the package's own setup, not a leak. A
# module-, class-, package- or session-scoped fixture owns what its setup
# changed until it finishes, then must have put it back. The session also
# ends as its first test found it. Registered as a plugin of its own for the
# hook-proxy reason the guards above give.

LOGGING_GUARD_PLUGIN = "dgx_monarch_logging_guard"
_LOGGING_DISABLE = "logging.disable"
_LOGGING_ROOT = "root logger"
_LOGGER_UNTOUCHED = (logging.NOTSET, False, True, (), False)


_LOGGING_HOLDS_VERDICT = "_dgxm_holds_guard_verdict"


def _handler_kept(handler: logging.Handler) -> tuple:
    return (handler.level, handler.formatter, tuple(handler.filters))


def _logger_kept(logger: logging.Logger) -> tuple:
    """What a later test meets on one logger: level, disabled, propagate, the
    handlers code attached (not pytest's), and whether get_logger configured it."""
    handlers = tuple(handler for handler in logger.handlers
                     if not type(handler).__module__.startswith("_pytest."))
    return (logger.level, logger.disabled, logger.propagate, handlers,
            bool(getattr(logger, "_dgxm_configured", False)))


def _logging_now() -> dict[object, tuple]:
    """logging.disable, root and dgx_monarch loggers, and each unique attached handler once."""
    state: dict[object, tuple] = {_LOGGING_DISABLE: (logging.root.manager.disable,)}
    loggers: list[tuple[str, logging.Logger]] = [(_LOGGING_ROOT, logging.root)]
    for name, logger in list(logging.root.manager.loggerDict.items()):
        if (name == "dgx_monarch" or name.startswith("dgx_monarch.")) and isinstance(logger, logging.Logger):
            loggers.append((name, logger))
    for name, logger in loggers:
        kept = _logger_kept(logger)
        state[name] = kept
        for handler in kept[3]:
            if handler not in state:
                state[handler] = _handler_kept(handler)
    return state


def _first_configuration(was: tuple, now: tuple) -> bool:
    """A node-pack logger meeting get_logger for the first time (log.get_logger).

    get_logger sets INFO. The level may also read as the test found it: a
    caplog level set on the logger before its module was first imported in
    the same test hands back that level (NOTSET) after the import set INFO.
    """
    if len(now) != len(_LOGGER_UNTOUCHED):
        return False  # logging.disable or handler state
    level, disabled, propagate, handlers, configured = now
    return (was == _LOGGER_UNTOUCHED and configured and level in (logging.INFO, was[0])
            and not disabled and propagate is False and len(handlers) == 1)


def _logging_changes(before: dict[object, tuple], after: dict[object, tuple]) -> dict[object, tuple]:
    """Each entry that differs, as (was, now); shared handlers are checked once."""
    changes: dict[object, tuple] = {}
    for key in before.keys() | after.keys():
        if isinstance(key, logging.Handler):
            if key in before:
                live = _handler_kept(key)
                if before[key] != live:
                    changes[key] = (before[key], live)
            continue
        was = before.get(key, _LOGGER_UNTOUCHED)
        now = after.get(key, _LOGGER_UNTOUCHED)
        if was != now and not _first_configuration(was, now):
            changes[key] = (was, now)
    return changes


def _logging_put(key: object, state: tuple) -> None:
    if isinstance(key, logging.Handler):
        h_level, h_formatter, h_filters = state
        key.setLevel(h_level)
        key.setFormatter(h_formatter)
        key.filters[:] = list(h_filters)
        return
    if key == _LOGGING_DISABLE:
        logging.disable(state[0])
        return
    assert isinstance(key, str)
    logger = logging.root if key == _LOGGING_ROOT else logging.getLogger(key)
    level, disabled, propagate, handlers, configured = state
    logger.setLevel(level)
    logger.disabled, logger.propagate = disabled, propagate
    pytests_own = [handler for handler in logger.handlers
                   if type(handler).__module__.startswith("_pytest.")]
    logger.handlers[:] = [*handlers, *pytests_own]
    if configured:
        logger._dgxm_configured = True  # type: ignore[attr-defined]
    else:
        logger.__dict__.pop("_dgxm_configured", None)


def _logging_key_label(key: object) -> str:
    if isinstance(key, logging.Handler):
        return f"handler {type(key).__name__}"
    return str(key)


def _logging_describe(key: object, state: tuple) -> str:
    if isinstance(key, logging.Handler):
        h_level, h_formatter, h_filters = state
        fmt = type(h_formatter).__name__ if h_formatter is not None else "none"
        return f"level {logging.getLevelName(h_level)}, formatter {fmt}, filters {len(h_filters)}"
    if len(state) == 1:
        return logging.getLevelName(state[0]) if state[0] else "off"
    level, disabled, propagate, handlers, _configured = state
    named = ", ".join(type(handler).__name__ for handler in handlers) or "none"
    return (f"level {logging.getLevelName(level)}, disabled {disabled}, "
            f"propagate {propagate}, handlers [{named}]")


class LoggingLeak(pytest.fail.Exception):
    """The guard's verdict, kept a failure for a test marked xfail as well."""


def _logging_holds_verdict(error: BaseException | None) -> bool:
    if error is None:
        return False
    if isinstance(error, LoggingLeak) or getattr(error, _LOGGING_HOLDS_VERDICT, False):
        return True
    return isinstance(error, BaseExceptionGroup) and any(
        _logging_holds_verdict(each) for each in error.exceptions)


class _LoggingGuard:
    """The guard's hooks and the state they share, registered as one plugin.

    ``expected`` is what the running test must hand back: the state its setup
    began with, plus what a wider fixture's setup changed, which that fixture
    holds (``claims``: each entry with the value due back when it finishes).
    ``first`` is the state the session's first test found.
    """

    def __init__(self) -> None:
        self.expected: dict[object, tuple] | None = None
        self.claims: dict[object, dict[object, tuple | None]] = {}
        self.notes: dict[object, str] = {}
        self.first: dict[object, tuple] | None = None

    @pytest.hookimpl(specname="pytest_runtest_setup", wrapper=True)
    def pytest_logging_guard_setup(self):
        """Record the logging this test must hand back, before any fixture runs."""
        self.notes.clear()
        self.expected = _logging_now()
        if self.first is None:
            self.first = dict(self.expected)
        return (yield)

    @pytest.hookimpl(specname="pytest_fixture_setup", wrapper=True)
    def pytest_logging_guard_fixture_setup(self, fixturedef):
        """Book what a wider fixture's setup changed: it holds that until it finishes."""
        if fixturedef.scope == "function":
            return (yield)
        before = _logging_now()
        try:
            return (yield)
        finally:
            after = _logging_now()
            changes = _logging_changes(before, after)
            if changes and self.expected is not None:
                claim = self.claims.setdefault(fixturedef, {})
                for key, (was, now) in changes.items():
                    claim.setdefault(key, was)
                    self.expected[key] = now
                for key, value in after.items():
                    if isinstance(key, logging.Handler) and key not in self.expected:
                        claim.setdefault(key, None)
                        self.expected[key] = value

    @pytest.hookimpl(specname="pytest_fixture_post_finalizer")
    def pytest_logging_guard_fixture_finished(self, fixturedef):
        """A finished fixture's claim ends: what it changed is due back as it found it."""
        claim = self.claims.pop(fixturedef, None)
        if not claim or self.expected is None:
            return
        for key, owed in claim.items():
            if owed is None:
                self.expected.pop(key, None)
                continue
            self.expected[key] = owed
            self.notes[key] = (f"the {fixturedef.scope}-scoped fixture {fixturedef.argname!r} "
                               "finished here without putting it back")

    def _verdict(self, nodeid: str) -> str | None:
        """Put back whatever the finished test left changed, and say what it was."""
        expected, self.expected = self.expected, None
        if expected is None:
            return None
        changes = _logging_changes(expected, _logging_now())
        for key, (was, _now) in changes.items():
            _logging_put(key, was)
        if not changes:
            return None
        lines = [f"{nodeid} left process-wide logging changed (before -> after); "
                 "the guard has put it back:"]
        for key in sorted(changes, key=lambda item: (isinstance(item, logging.Handler), _logging_key_label(item))):
            was, now = changes[key]
            note = self.notes.get(key)
            lines.append(
                f"  {_logging_key_label(key)}: {_logging_describe(key, was)} -> {_logging_describe(key, now)}"
                + (f" ({note})" if note else ""))
        lines.append("Code that runs in this process hands back what it changes: a "
                     "level raised for one call is lowered again when the call ends, "
                     "and a test that must change logging restores what it found. "
                     "If a library adds a handler to the root logger when it is first "
                     "imported, the test named is the one that imported it first.")
        return "\n".join(lines)

    @pytest.hookimpl(specname="pytest_runtest_teardown", wrapper=True)
    def pytest_logging_guard_teardown(self, item):
        """Compare after every fixture of the test is torn down; restore, then fail it."""
        try:
            result = yield
        except BaseException as error:
            verdict = self._verdict(item.nodeid)
            if verdict:
                error.add_note(verdict)
                error._dgxm_holds_guard_verdict = True  # type: ignore[attr-defined]  # kept failed under xfail
            raise
        verdict = self._verdict(item.nodeid)
        if verdict:
            raise LoggingLeak(verdict, pytrace=False)
        return result

    @pytest.hookimpl(specname="pytest_runtest_makereport", wrapper=True, tryfirst=True)
    def pytest_logging_guard_makereport(self, call):
        """Keep the verdict a failure for a test marked xfail, including attached notes."""
        report = yield
        if (call.when == "teardown" and call.excinfo is not None
                and _logging_holds_verdict(call.excinfo.value)):
            report.outcome = "failed"
            if hasattr(report, "wasxfail"):
                del report.wasxfail
            error = call.excinfo.value
            notes = getattr(error, "__notes__", None)
            if notes and isinstance(error, pytest.fail.Exception) and not error.pytrace:
                text = str(report.longrepr)
                missing = [note for note in notes if note not in text]
                if missing:
                    report.longrepr = "\n".join([text, *missing])
        return report

    @pytest.hookimpl(specname="pytest_sessionfinish")
    def pytest_logging_guard_sessionfinish(self, session):
        """The session ends with logging as its first test found it, or it fails."""
        if self.first is None:
            return
        changes = _logging_changes(self.first, _logging_now())
        if not changes:
            return
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line("logging guard: the session ends with process-wide logging "
                                "changed outside every test (before -> after):")
            for key in sorted(changes, key=lambda item: (isinstance(item, logging.Handler), _logging_key_label(item))):
                was, now = changes[key]
                reporter.write_line(
                    f"  {_logging_key_label(key)}: {_logging_describe(key, was)} -> {_logging_describe(key, now)}")
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.hookimpl(specname="pytest_configure")
def pytest_logging_guard_configure(config):
    """Register the guard as a plugin of its own, which no node's hook proxy can drop."""
    if not config.pluginmanager.has_plugin(LOGGING_GUARD_PLUGIN):
        config.pluginmanager.register(_LoggingGuard(), name=LOGGING_GUARD_PLUGIN)
# --- end logging guard -------------------------------------------------------


@pytest.hookimpl(specname="pytest_configure")
def pytest_swallowed_trap_guard_configure(config):
    """A trap that the code under test swallows fails its test (``swallowed_trap_guard``)."""
    import swallowed_trap_guard

    swallowed_trap_guard.install(config)
