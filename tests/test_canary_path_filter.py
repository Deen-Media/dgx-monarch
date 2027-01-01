"""The comfy canary's pull-request filter lists what its steps import.

A pull request runs the canary only when it touches a path in the filter. The
real-ComfyUI cases skip in ordinary CI, so a change to a harness they import
reaches comfy master only through this job. Every repo file outside src/ that
a step's test file imports, directly or through another such file, must be in
the filter. In the other direction, a test file in the filter must be one a
step runs or one of those imports, so the list carries no dead entries.

The check reads import statements, so it sees an import by name and nothing
loaded another way. It reads each file a step names whole. In a file the steps
only import, it skips the bodies of test functions, since pytest runs those
only in the files a step names.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOW = REPO / ".github" / "workflows" / "comfy-canary.yml"
# pytest loads conftest.py itself; no step names it and nothing imports it.
_IMPLICIT = {"tests/conftest.py"}
_STEP_FILE = re.compile(r"(?<![\w/])(tests/[\w/]+\.py)")
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def _path_filter(workflow: dict) -> list[str]:
    # PyYAML reads the bare key `on` as the boolean True.
    triggers = workflow.get("on", workflow.get(True))
    return list(triggers["pull_request"]["paths"])


def _step_files(workflow: dict) -> set[str]:
    files = set()
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            run = step.get("run") or ""
            code = "\n".join(line for line in run.splitlines()
                             if not line.strip().startswith("#"))
            files.update(_STEP_FILE.findall(code))
    return files


def _resolve(parts: list[str], bases: list[Path]) -> str | None:
    for base in bases:
        for candidate in (base.joinpath(*parts).with_suffix(".py"),
                          base.joinpath(*parts, "__init__.py")):
            if candidate.is_file():
                return candidate.relative_to(REPO).as_posix()
    return None


def _unrun_tests(tree: ast.Module) -> set[int]:
    """The test functions pytest collects, by node id. pytest runs them only
    in a file a step names, never in a file a step merely imports."""
    tests = {id(node) for node in tree.body
             if isinstance(node, _FUNCTIONS) and node.name.startswith("test")}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            tests.update(id(member) for member in node.body
                         if isinstance(member, _FUNCTIONS) and member.name.startswith("test"))
    return tests


def _nodes(tree: ast.Module, skipped: set[int]):
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        if id(node) not in skipped:
            yield node
            pending.extend(ast.iter_child_nodes(node))


def _imported_files(relative: str, *, root: bool) -> set[str]:
    """Repo files one file imports, at any depth in its body.

    pytest puts tests/ on sys.path and the sweep tests add the repo root, so a
    bare name resolves beside the file, then under tests/, then at the root.
    Canary code also puts benchmark/ on sys.path (the cfg combine seam in
    comfy_seam_contracts.py, for gates.py) and tools/ (template_widget_canary.py
    and benchmark/sweep/convert.py, for gen_templates.py), so a bare name
    resolves there last. The installed package lives under src/, which the
    filter covers whole but for the engine, so its imports resolve to nothing here.

    A step root is read whole. In any other file the bodies of its test
    functions are skipped; its module level, helpers and fixtures are still
    read, because a step can call them.
    """
    path = REPO / relative
    bare_bases = [path.parent, REPO / "tests", REPO, REPO / "benchmark", REPO / "tools"]
    tree = ast.parse(path.read_text())
    found = set()
    for node in _nodes(tree, set() if root else _unrun_tests(tree)):
        if isinstance(node, ast.Import):
            names = [(alias.name.split("."), bare_bases) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                package = path.parent
                for _ in range(node.level - 1):
                    package = package.parent
                stem = list(package.relative_to(REPO).parts)
                bases = [REPO]
            else:
                stem, bases = [], bare_bases
            module = stem + (node.module.split(".") if node.module else [])
            names = [(module, bases)] + [
                ([*module, alias.name], bases) for alias in node.names]
        else:
            continue
        for parts, bases in names:
            for depth in range(1, len(parts) + 1):
                resolved = _resolve(parts[:depth], bases)
                if resolved is not None:
                    found.add(resolved)
    return found


def _closure(roots: set[str]) -> set[str]:
    seen: set[str] = set()
    pending = sorted(roots)
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        pending.extend(sorted(_imported_files(current, root=current in roots) - seen))
    return seen


def _covered(path: str, patterns: list[str]) -> bool:
    return any(path == pattern
               or (pattern.endswith("/**") and path.startswith(pattern[:-2]))
               for pattern in patterns)


def test_every_import_of_a_canary_step_triggers_the_canary():
    workflow = _workflow()
    patterns = _path_filter(workflow)
    roots = _step_files(workflow)
    assert "tests/test_ideogram4_stock_equivalence.py" in roots, (
        "the step parser found no pytest files; the check would pass vacuously")
    missing = sorted(path for path in _closure(roots)
                     if not _covered(path, patterns))
    assert not missing, (
        "a canary step imports these files, so a change to them can break the "
        f"canary, but the pull-request filter does not list them: {missing}")


_ENGINE = "dgx_monarch.engine"


def _names_the_engine(path: Path, package: list[str]) -> bool:
    """Whether a file imports the engine, by its full name or relative to ``package``, or holds its name as a text."""
    for node in ast.walk(ast.parse(path.read_text())):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            above = package[:len(package) - node.level + 1] if node.level else []
            stem = ".".join([*above, *([node.module] if node.module else [])])
            names = [stem, *(f"{stem}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value]
        if any(name == _ENGINE or name.startswith(f"{_ENGINE}.") for name in names):
            return True
    return False


def test_the_canary_leaves_out_the_engine_only_while_nothing_else_imports_it(tmp_path):
    """A change to the engine alone cannot break a ComfyUI render, so it does not start the
    canary. Once another part of the pack imports the engine, that line in the filter must go."""
    workflow = _workflow()
    patterns = _path_filter(workflow)
    left_out = [pattern for pattern in patterns if pattern.startswith("!")]
    assert left_out == ["!src/dgx_monarch/engine/**"]
    assert patterns.index(left_out[0]) == patterns.index("src/**") + 1  # GitHub lets the last match win
    source = REPO / "src"
    files = [path for path in source.rglob("*.py") if not path.is_relative_to(source / "dgx_monarch" / "engine")]
    assert len(files) > 200, "the scan found too few files; the check would pass vacuously"
    others = [(path, list(path.parent.relative_to(source).parts)) for path in files]
    others += [(REPO / path, []) for path in sorted(_closure(_step_files(workflow)) | {"__init__.py"})]
    users = [path.relative_to(REPO).as_posix() for path, package in others if _names_the_engine(path, package)]
    assert not users, f"these files use the engine, so a change to it can reach a ComfyUI render: {users}"
    for line in ("import dgx_monarch.engine", "from dgx_monarch import engine", "from . import engine",
                 "from .engine.api import jobs", 'load("dgx_monarch.engine.api")'):
        probe = tmp_path / "probe.py"
        probe.write_text(line + "\n")
        assert _names_the_engine(probe, ["dgx_monarch"]), line
    probe.write_text("from .engines import one\nfrom ..engine import two\n")
    assert not _names_the_engine(probe, ["dgx_monarch", "nodes", "deep"])


def test_every_listed_test_file_is_run_or_imported_by_a_step():
    workflow = _workflow()
    reachable = _closure(_step_files(workflow)) | _IMPLICIT
    dead = sorted(
        pattern for pattern in _path_filter(workflow)
        if pattern.endswith(".py")
        and pattern.startswith(("tests/", "benchmark/"))
        and pattern not in reachable)
    assert not dead, (
        f"no canary step runs or imports these filter entries: {dead}")


def test_the_pad_exclusion_harness_is_a_trigger_for_its_importers():
    """The 2026-10-12 review read this entry as a file no step runs. It is the
    two-rank harness that many real-comfy files import, the seven below among
    them, so it stays a trigger."""
    roots = _step_files(_workflow())
    importers = {
        root for root in roots
        if "tests/test_flux_pad_exclusion.py" in _imported_files(root, root=True)}
    assert importers >= {
        "tests/test_ernie_stock_equivalence.py",
        "tests/test_flux3_comfy_exactness.py",
        "tests/test_hunyuan_stock_equivalence.py",
        "tests/test_ideogram4_stock_equivalence.py",
        "tests/test_lens_comfy_exactness.py",
        "tests/test_moss_image_comfy_exactness.py",
        "tests/test_moss_image_skip_end_to_end.py",
    }
    assert "tests/test_flux_pad_exclusion.py" not in roots
    assert "tests/test_flux_pad_exclusion.py" in _path_filter(_workflow())


def test_a_path_loaded_module_triggers_and_an_unrun_test_import_does_not():
    """The cfg combine seam loads benchmark/gates.py with benchmark/ on sys.path.
    test_sweep_matrix.py imports report.py only inside test functions, so a step
    that runs that file needs report.py as a trigger, and a step that merely
    imports the file does not."""
    workflow = _workflow()
    closure = _closure(_step_files(workflow))
    assert "benchmark/gates.py" in closure
    assert "tools/gen_templates.py" in closure
    assert "benchmark/sweep/report.py" in _imported_files("tests/test_sweep_matrix.py", root=True)
    assert "benchmark/sweep/report.py" not in _imported_files("tests/test_sweep_matrix.py", root=False)
    importer = _closure({"tests/test_auto_latent_downscale.py"})
    assert "tests/test_sweep_matrix.py" in importer and "benchmark/sweep/report.py" not in importer
    assert "benchmark/sweep/report.py" in closure
    assert {"benchmark/gates.py", "benchmark/sweep/report.py"} <= set(_path_filter(workflow))


_ONE_PROCESS = "Real-comfy test files in one process (cross-file leaks, CPU)"
_VAE_JOB = "vae-decode-split-against-comfy"
_PYTEST_FILE = re.compile(r"(?<![\w/])(tests/test_\w+\.py)")


def _pytest_steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job["steps"]
            if "pytest" in (step.get("run") or "")]


def _split_decode_files(workflow: dict) -> set[str]:
    """What the one test step of the split VAE decode's job runs."""
    (alone,) = [run for step in workflow["jobs"][_VAE_JOB]["steps"] if _PYTEST_FILE.search(run := step.get("run") or "")]
    return set(_PYTEST_FILE.findall(alone))


def test_the_one_process_step_runs_every_test_file_the_other_steps_of_its_job_run():
    """The one-process step exists to show what a file breaks beside the others,
    so a file another step runs and this one leaves out is a leak it cannot see.
    The job of the split VAE decode has one step, so its files share a process too."""
    workflow = _workflow()
    assert len(_split_decode_files(workflow)) > 10
    del workflow["jobs"][_VAE_JOB]
    steps = _pytest_steps(workflow)
    (together,) = [step for step in steps if step.get("name") == _ONE_PROCESS]
    listed = set(_PYTEST_FILE.findall(together["run"]))
    others = {path for step in steps if step is not together
              for path in _PYTEST_FILE.findall(step["run"])}
    assert len(others) > 40, "the step parser found too few pytest files; the check would pass vacuously"
    missing = sorted(others - listed)
    assert not missing, f"other canary steps run these files, but the one-process step does not: {missing}"


def test_the_split_decode_job_runs_every_file_about_it_that_needs_comfyui():
    """These files skip in the ordinary CI job, so one that no step names runs nowhere."""
    listed = _split_decode_files(_workflow())
    harness = "tests/test_vae_decode_split_comfy.py"
    needing = {harness} | {
        path for path in (file.relative_to(REPO).as_posix() for file in (REPO / "tests").glob("test_vae_*.py"))
        if "import comfy as comfy" in (REPO / path).read_text() and harness in _imported_files(path, root=True)}
    assert len(needing) > 10
    assert not needing - listed, f"these files need a ComfyUI and no canary step runs them: {sorted(needing - listed)}"


def test_both_canary_jobs_set_up_comfyui_the_same_way():
    jobs = _workflow()["jobs"]
    main, split = jobs["import-against-comfy"], jobs[_VAE_JOB]
    each = {**split["strategy"], "matrix": dict(split["strategy"]["matrix"])}
    assert each["matrix"].pop("python") == ["3.12"]
    assert all(more["comfy"] == "release" for more in each["matrix"].pop("include"))  # the other Pythons a decode splits on
    assert each == main["strategy"] and split["env"] == main["env"]
    steps = [{**step, "with": {"python-version": "3.12"}} if "setup-python" in step.get("uses", "") else step
             for step in split["steps"]]
    ready = [step.get("name") for step in steps].index("Install") + 1
    assert steps[:ready] == main["steps"][:ready]


def test_the_driver_reading_and_the_load_renames_run_against_comfy():
    """These files hold real-ComfyUI cases that the ordinary CI job skips: the
    term of stock's free-memory reading the driver's wrapper adds, the key
    renames ComfyUI's model configs make at load, what Load VAE leaves the
    split, and the VAE weight digest over ComfyUI's own VAE builds."""
    workflow = _workflow()
    run = {path for step in _pytest_steps(workflow) for path in _PYTEST_FILE.findall(step["run"])}
    for path in ("tests/test_driver_uma_memory.py", "tests/test_load_renames.py",
                 "tests/test_vae_decode_driver_side.py", "tests/test_vae_weight_fingerprint.py"):
        assert path in run, path


# What a test does where no ComfyUI checkout is found, as its skip says it. An
# importorskip of ComfyUI's own modules, or of the two packages it brings, counts too.
_NO_COMFY = re.compile(r"no (?:real[- ])?(?:Comfy(?:UI)?|COMFYUI_DIR)\b|needs a ComfyUI|ComfyUI [\w ]*is unavailable|requires COMFY_DIR|set COMFY(?:UI)?_DIR")
# Files that skip a case without ComfyUI and stay out of the canary on purpose.
_FAKE = "it tests the skip and the import helpers themselves, on a checkout it makes up"
_GPU = "the cases that need comfy-kitchen need a GPU too, which no hosted runner has"
_LARGE = "one check in a file that reads every template; run it with COMFYUI_DIR before a release"
_NOT_IN_THE_CANARY = {
    "tests/test_collection_freeze_isolation.py": _FAKE,
    "tests/test_comfy_dir_resolution.py": _FAKE,
    "tests/test_real_comfy_restores_modules.py": _FAKE,
    "tests/test_example_workflows.py": _LARGE,
    "tests/test_int8_gemm_triton_equality.py": _GPU,
}


def _skips_without_comfy(call: ast.Call, constants: dict[str, str]) -> bool:
    name = ast.unparse(call.func).rsplit(".", 1)[-1]
    words = " ".join([node.value for node in ast.walk(call)
                      if isinstance(node, ast.Constant) and isinstance(node.value, str)]
                     + [constants.get(node.id, "") for node in ast.walk(call) if isinstance(node, ast.Name)])
    if name == "importorskip":
        return bool(re.match(r"(?:comfy(?:_extras|_kitchen|_aimdo)?|folder_paths|nodes)(?:\.|$| )", words))
    return name in ("skip", "skipif", "skipTest") and bool(_NO_COMFY.search(words))


def _names_that_skip(relative: str, seen: dict[str, set[str]]) -> set[str]:
    """The functions of one file that skip without ComfyUI, by a skip of their own or
    through a helper or fixture they name; "" stands for the module's own level."""
    if relative in seen:
        return seen[relative]
    seen[relative] = found = set()
    path = REPO / relative
    tree = ast.parse(path.read_text())
    constants = {target.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
                 for target in node.targets if isinstance(target, ast.Name)}
    skipping = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom | ast.Import):
            for alias in node.names:
                module = alias.name if isinstance(node, ast.Import) else node.module or ""
                source = _resolve(module.split("."), [path.parent, REPO / "tests"])
                if source is None:
                    continue
                inner = _names_that_skip(source, seen)
                if isinstance(node, ast.Import):
                    skipping |= {f"{alias.asname or alias.name}.{name}" for name in inner if name}
                elif alias.name in inner:
                    skipping.add(alias.asname or alias.name)
    found |= skipping  # an importer can take a helper from here that this file imports itself
    parts: dict[str, list[ast.AST]] = {"": []}
    for node in tree.body:
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            parts.setdefault(node.name, []).append(node)
        elif not isinstance(node, ast.Import | ast.ImportFrom):
            parts[""].append(node)
    used = {name: {ast.unparse(node) for top in nodes for node in ast.walk(top)
                   if isinstance(node, ast.Name | ast.Attribute)}
            | {node.arg for top in nodes for node in ast.walk(top) if isinstance(node, ast.arg)}
            | {node.value for top in nodes for node in ast.walk(top)
               if isinstance(node, ast.Constant) and isinstance(node.value, str)}  # usefixtures("comfy")
            for name, nodes in parts.items()}
    found |= {name for name, nodes in parts.items() for top in nodes for node in ast.walk(top)
              if isinstance(node, ast.Call) and _skips_without_comfy(node, constants)}
    while more := {name for name, names in used.items() if names & (found - {""})} - found:
        found |= more
    return found


def _tests_that_skip(relative: str, seen: dict[str, set[str]]) -> set[str]:
    return {name for name in _names_that_skip(relative, seen) if name == "" or name.lower().startswith("test")}


def test_every_file_that_skips_without_comfy_runs_in_the_canary():
    """The ordinary CI jobs have no ComfyUI, so such a case runs on GitHub in the canary or nowhere.
    A file that starts the canary reads as one it checks, so no exception may be a trigger."""
    workflow = _workflow()
    steps = {path for step in _pytest_steps(workflow) for path in _PYTEST_FILE.findall(step["run"])}
    seen: dict[str, set[str]] = {}
    skipping = {relative: names for path in sorted((REPO / "tests").glob("test_*.py"))
                if (names := _tests_that_skip(relative := path.relative_to(REPO).as_posix(), seen))}
    assert len(skipping) > 60, "the scan found too few such files; the check would pass vacuously"
    missing = {path: sorted(names)[:2] for path, names in skipping.items()
               if path not in steps and path not in _NOT_IN_THE_CANARY}
    assert not missing, f"these files have cases that skip without ComfyUI, and no canary step runs them: {missing}"
    stale = sorted(path for path in _NOT_IN_THE_CANARY if path in steps or path not in skipping)
    assert not stale, f"these exceptions are not needed: {stale}"
    idle = sorted(set(_NOT_IN_THE_CANARY) & set(_path_filter(workflow)))
    assert not idle, f"a change to these files starts the canary, and no step of it runs their case: {idle}"
