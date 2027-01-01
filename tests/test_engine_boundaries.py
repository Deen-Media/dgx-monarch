"""The engine's borders: what it may import, and that its core knows no model.

Both scans read the syntax tree, so an import inside a rarely taken branch
counts like one at the top of a file, and a new engine file joins by itself.
"""
from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
ENGINE = SRC / "dgx_monarch" / "engine"
PACKAGE = "dgx_monarch"

# The leaf modules an engine file may import. Nothing behind them may reach
# ComfyUI, and the walk below proves that for each.
LEAVES = frozenset({
    "dgx_monarch.refusal", "dgx_monarch.safetensors_header", "dgx_monarch.fabric_rails", "dgx_monarch.config",
    "dgx_monarch.actor.rendezvous", "dgx_monarch.actor.fabric_env", "dgx_monarch.actor.worker_io",
    "dgx_monarch.actor_lifetime",
})
# What the leaves themselves import from this package. An engine file may not
# name these; a leaf that grows a new one has to be looked at here.
BEHIND_THE_LEAVES = frozenset({
    "dgx_monarch.log", "dgx_monarch.constants", "dgx_monarch.config_schema",
    "dgx_monarch.monarch_policy", "dgx_monarch.monarch_policy_io",
})
OUTSIDE = frozenset({"torch", "monarch", "safetensors"})
# What builds the fast kernels. Only the files under engine/kernels/ may name them.
KERNEL_LIBRARIES = frozenset({"triton", "sageattention"})
# The records, the planner, a model's own planning, and the sizes and costs of a part answer without a GPU,
# so they load nothing heavy.
PLAIN_PLACES = (
    "api", "planner", "models/tiny/planning.py", "models/magi2/planning.py", "models/magi2/given.py", "rows.py",
    "parts/shapes.py",
    *(f"parts/{part}/{name}.py" for part in ("picture", "qwen", "sound") for name in ("costs", "published", "sizes")),
    *(f"parts/picture/{name}.py" for name in ("chain", "geometry", "names", "windows")),
    "session/record.py", "session/job_file.py", "session/refused.py", "unbuilt.py",
)
# The one module of a part that may name its model and hold its numbers.
NAMED_PLACES = "parts/*/published.py"
# What each folder of the engine may import from the others: whole folders, or single modules with a dot. The table
# of DESIGN 12.3. ``parts`` has rules of its own below.
EVERYWHERE = ("rows", "unbuilt")
LAYERS: dict[str, tuple[str, ...]] = {
    "api": (), "ops": (), "formats": (), "weights": (),
    "planner": ("api",),
    "link": ("pending",),
    "pending.py": (), "rows.py": (), "unbuilt.py": (), "__init__.py": (),
    "kernels": ("weights.buffers",),
    "kernels/streams_plain.py": ("ops",),  # records and plain sums, no kernel
    "maths/contract.py": ("ops", "kernels.streams_plain"),  # the second holds records and no kernel
    "maths/plain.py": ("ops", "maths.contract", "kernels.streams_plain"),
    "maths": ("ops", "kernels", "api"),
    "loop/contract.py": ("maths.contract", "pending"),
    "loop": ("link", "maths.contract", "pending"),
    "models": ("ops", "loop.contract", "maths.contract", "api", "planner", "parts", "formats", "weights"),
    "output": ("parts.sound.wav",),
    "session": ("api", "planner", "ops", "link", "loop", "maths", "kernels", "weights", "formats", "models", "output",
                "pending"),
}


def module_name(path: Path, src: Path = SRC) -> str:
    parts = path.relative_to(src).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def module_file(name: str, src: Path = SRC) -> Path | None:
    base = src.joinpath(*name.split("."))
    return next((path for path in (base.with_suffix(".py"), base / "__init__.py") if path.is_file()), None)


def imported(path: Path, src: Path = SRC) -> list[tuple[int, str]]:
    """Every module a file imports, as (line, absolute name). An unreadable target is "?"."""
    found: list[tuple[int, str]] = []
    name = module_name(path, src)
    home = name if path.name == "__init__.py" else name.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = home.split(".")[:len(home.split(".")) - node.level + 1]
                base = ".".join([*up, *filter(None, [node.module])])
            for alias in node.names:
                inner = f"{base}.{alias.name}"
                found.append((node.lineno, inner if module_file(inner, src) else base))
        elif isinstance(node, ast.Call):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if called in {"import_module", "__import__", "run_module", "run_path"}:
                target = node.args[0] if node.args else None
                plain = called in {"import_module", "__import__"} and isinstance(target, ast.Constant)
                text = str(target.value) if plain and isinstance(target, ast.Constant) else "?"
                found.append((node.lineno, "?" if text.startswith(".") else text))
    return found


def in_engine(name: str) -> bool:
    return name == f"{PACKAGE}.engine" or name.startswith(f"{PACKAGE}.engine.")


def is_outside(name: str, allowed: frozenset[str] = OUTSIDE) -> bool:
    """Whether a name is neither this package, nor the standard library, nor allowed."""
    top = name.partition(".")[0]
    return top != PACKAGE and top not in sys.stdlib_module_names and top not in allowed


def refused_imports(path: Path, src: Path = SRC) -> list[str]:
    """The imports of one engine file that the allow list does not have."""
    place = path.relative_to(src).as_posix()
    allowed = OUTSIDE | KERNEL_LIBRARIES if place.startswith(f"{PACKAGE}/engine/kernels/") else OUTSIDE
    return [f"{place}:{line} {name}" for line, name in imported(path, src)
            if (name.partition(".")[0] == PACKAGE and not in_engine(name) and name not in LEAVES)
            or is_outside(name, allowed)]


def engine_files() -> list[Path]:
    found = sorted(ENGINE.rglob("*.py"))
    assert found, f"no engine files under {ENGINE}; the scan proved nothing"
    return found


def test_every_engine_file_keeps_to_the_allow_list():
    offenders = [entry for path in engine_files() for entry in refused_imports(path)]
    assert not offenders, (
        "an engine file may import the engine, the standard library, torch, monarch, safetensors and "
        f"{', '.join(sorted(LEAVES))}, and nothing else: {'; '.join(offenders)}")


def test_the_leaves_reach_nothing_else():
    """Follow each leaf through this package, imports inside functions included."""
    reached: set[str] = set()
    waiting = sorted(LEAVES)
    while waiting:
        name = waiting.pop()
        if name in reached:
            continue
        reached.add(name)
        path = module_file(name)
        assert path is not None, f"the allow list names {name}, which does not exist"
        for line, target in imported(path):
            assert not is_outside(target), f"{name}:{line} imports {target}"
            if target.partition(".")[0] == PACKAGE and target != PACKAGE:
                waiting.append(target)
    assert reached == LEAVES | BEHIND_THE_LEAVES, (
        "the modules behind the allow list changed. Look at each new one for ComfyUI, then name it here: "
        f"{sorted(reached ^ (LEAVES | BEHIND_THE_LEAVES))}")


def test_the_parent_packages_load_nothing_by_themselves():
    """Importing a leaf runs its parents' __init__. Those import only when asked for a name."""
    for name in (PACKAGE, f"{PACKAGE}.actor"):
        path = module_file(name)
        assert path is not None
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.If):
                assert ast.unparse(node.test) == "TYPE_CHECKING", f"{name}:{node.lineno}"
            elif not isinstance(node, ast.FunctionDef):
                targets = [alias.name for part in ast.walk(node) if isinstance(part, ast.Import) for alias in part.names]
                targets += [part.module or "." for part in ast.walk(node) if isinstance(part, ast.ImportFrom)]
                assert all(target in {"os", "typing", "__future__"} for target in targets), f"{name}:{node.lineno}"


@pytest.mark.parametrize("place", PLAIN_PLACES)
def test_the_records_and_the_planner_need_no_torch(place):
    path = ENGINE / place
    waiting = [path] if path.is_file() else sorted(path.rglob("*.py"))
    assert waiting
    seen: set[Path] = set()
    while waiting:
        path = waiting.pop()
        if path in seen:
            continue
        seen.add(path)
        for line, name in imported(path):
            assert not is_outside(name, frozenset()), f"{path.relative_to(SRC)}:{line} imports {name}"
            target = module_file(name) if name.startswith(f"{PACKAGE}.") else None
            if target is not None:
                waiting.append(target)


def test_describing_and_planning_a_model_loads_no_torch():
    """The scan above reads files one by one; this runs the import, parent packages included."""
    plain = [module_name(ENGINE / place) for place in PLAIN_PLACES]
    code = ("import sys\n"
            "from dgx_monarch.engine.models.tiny import TinyJob, TinyConfig, planning\n"
            "planning.description(), planning.planner_sheet(TinyJob(), TinyConfig())\n"
            f"import {', '.join(sorted(plain))}\n"
            "from fractions import Fraction\n"
            "from dgx_monarch.engine.models.magi2 import Magi2Job, Magi2Sheet, given, planning, prompt\n"
            "planning.description()\n"
            "planning.planner_sheet(Magi2Job(1280, 720, Fraction(25), Fraction(10), 19, 7, 16), Magi2Sheet())\n"
            "sys.exit('torch' in sys.modules)\n")
    done = subprocess.run([sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": str(SRC)}, check=False)
    assert done.returncode == 0


def test_an_operation_has_no_numbers_of_its_own():
    """Rule 1 of DESIGN 12.2 for fractions too: a default such as an epsilon would reach a model that forgot to pass its own."""
    offenders = []
    for path in sorted((ENGINE / "ops").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            values: list[ast.expr | None] = []
            if isinstance(node, ast.arguments):
                values = [*node.defaults, *node.kw_defaults]
            elif isinstance(node, ast.ClassDef):
                values = [part.value for part in node.body if isinstance(part, ast.AnnAssign)]
            offenders += [f"{path.name}:{value.lineno}" for value in values
                          if isinstance(value, ast.Constant) and type(value.value) in (int, float)]
    assert not offenders


def test_no_engine_file_loads_a_pickle():
    """A downloaded file is read as bytes and never unpickled. A restricted loader is no exception."""
    for path in engine_files():
        where = path.relative_to(ENGINE).as_posix()
        for line, name in imported(path):
            assert name.partition(".")[0] not in {"pickle", "_pickle", "pickletools", "shelve", "dill"}, f"{where}:{line}"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                called = ast.unparse(node.func)
                assert called not in {"torch.load", "torch.jit.load", "eval", "exec"}, f"{where}:{node.lineno}"


def foreign_parts(where: str, names: list[tuple[int, str]]) -> list[str]:
    """The imports that the file ``where`` may not have, because of what it or its target is."""
    place = where.split("/")
    found = []
    for line, name in names:
        target = name.removeprefix(f"{PACKAGE}.engine.").split(".")
        if place[0] == "models" or not in_engine(name):
            continue  # a model folder chooses parts and hands them their published numbers
        if place[0] == "parts":
            shared = target in (["rows"], ["parts", "shapes"], ["parts", "weights"]) or target[0] == "ops"
            own = target[:2] == place[:2] and target[2:] != ["published"]
            if shared or own:
                continue
        elif target[0] != "parts" or (place[0] == "output" and target == ["parts", "sound", "wav"]):
            continue
        found.append(f"{where}:{line} {name}")
    return found


def test_a_part_stands_alone_and_only_a_model_folder_takes_it():
    """A part knows the operations and itself: no loop, no link, no other part, and no published number of its own model."""
    offenders = [entry for path in engine_files()
                 for entry in foreign_parts(path.relative_to(ENGINE).as_posix(), imported(path))]
    assert not offenders, "; ".join(offenders)
    engine = f"{PACKAGE}.engine"
    for where, name, allowed in (
            ("parts/sound/coder.py", "parts.sound.sizes", True), ("parts/sound/coder.py", "parts.sound.published", False),
            ("parts/sound/coder.py", "parts.picture.sizes", False), ("parts/sound/coder.py", "parts.weights", True),
            ("parts/sound/coder.py", "loop.contract", False), ("parts/sound/coder.py", "ops", True),
            ("output/mp4.py", "parts.sound.wav", True), ("output/mp4.py", "parts.sound.coder", False),
            ("loop/steps.py", "parts.sound.coder", False), ("planner/sheet.py", "parts.sound.costs", False),
            ("models/some/clip.py", "parts.sound.published", True)):
        assert (foreign_parts(where, [(1, f"{engine}.{name}")]) == []) is allowed, (where, name)


def wrong_way(where: str, names: list[tuple[int, str]]) -> list[str]:
    """The imports of the engine file ``where`` that go against LAYERS. A file's own line stands before its folder's."""
    folder = where.split("/")[0]
    if folder == "parts":
        return []
    line_of = where if where in LAYERS else folder
    # A file with a line of its own may not reach into the rest of its folder.
    allowed = (*EVERYWHERE, *LAYERS[line_of], *(() if line_of != folder else (folder,)))
    found = []
    for line, name in names:
        target = name.removeprefix(f"{PACKAGE}.engine.")
        if in_engine(name) and not any(target == each or target.startswith(f"{each}.") for each in allowed):
            found.append(f"{where}:{line} {name}")
    return found


def test_the_folders_of_the_engine_stand_on_each_other_in_one_direction():
    offenders = [entry for path in engine_files()
                 for entry in wrong_way(path.relative_to(ENGINE).as_posix(), imported(path))]
    assert not offenders, "DESIGN 12.3 does not allow: " + "; ".join(offenders)
    engine = f"{PACKAGE}.engine"
    for where, name, allowed in (
            ("kernels/streams_plain.py", "ops", True), ("kernels/streams_plain.py", "kernels.streams", False),
            ("kernels/streams.py", "ops", False), ("kernels/streams.py", "kernels.streams_plain", True),
            ("kernels/streams.py", "maths.contract", False), ("kernels/unpack.py", "weights.reader", False),
            ("models/some/forward.py", "maths.contract", True), ("models/some/forward.py", "maths.fast", False),
            ("models/some/forward.py", "kernels.plain", False), ("models/some/forward.py", "loop.work", False),
            ("models/some/source.py", "weights.fill_stream", True), ("models/some/clip.py", "link", False),
            ("models/some/clip.py", "session.rank", False), ("models/some/decoding.py", "output.mp4", False),
            ("maths/contract.py", "maths.fast", False), ("maths/contract.py", "kernels.plain", False),
            ("maths/plain.py", "kernels.plain", False), ("maths/fast.py", "kernels.experts_bf16", True),
            ("maths/fast.py", "loop.contract", False), ("loop/contract.py", "link.base", False),
            ("loop/work.py", "maths.fast", False), ("loop/steps.py", "session.record", False),
            ("output/mp4.py", "loop", False), ("session/rank.py", "output.mp4", True),
            ("session/rank.py", "parts.sound.coder", False), ("link/cable.py", "loop.contract", False)):
        assert (wrong_way(where, [(1, f"{engine}.{name}")]) == []) is allowed, (where, name)


def test_only_the_output_starts_a_program():
    """DESIGN 12.3: ffmpeg is an outside program. Nothing else in the engine runs one."""
    starters = {path.relative_to(ENGINE).parts[0] for path in engine_files()
                for _, name in imported(path) if name.partition(".")[0] in {"subprocess", "multiprocessing", "pty"}}
    assert starters <= {"output"}


def test_the_import_scan_sees_every_spelling(tmp_path):
    folder = tmp_path / PACKAGE / "engine" / "api"
    folder.mkdir(parents=True)
    for name in ("mesh", "refusal", "log"):
        (tmp_path / PACKAGE / f"{name}.py").write_text("")
    (folder / "other.py").write_text("")
    path = folder / "probe.py"
    path.write_text(
        "import comfy.utils\n"
        "from ...mesh import thing\n"
        "from ... import mesh\n"
        "from dgx_monarch import mesh as bound\n"
        "def rarely():\n"
        "    import xfuser\n"
        "import importlib\n"
        "importlib.import_module('nodes')\n"
        "importlib.import_module(chosen)\n"
        "from ...log import get_logger\n"
        "from ... import __version__\n"
        # Everything below is allowed.
        "from ...refusal import RefusalClass\n"
        "from ... import refusal\n"
        "from . import other\n"
        "from .other import thing\n"
        "import json, torch.distributed\n", encoding="utf-8")
    at = "dgx_monarch/engine/api/probe.py"
    assert sorted(refused_imports(path, tmp_path), key=lambda row: int(row.split(":")[1].split()[0])) == [
        f"{at}:1 comfy.utils", f"{at}:2 dgx_monarch.mesh", f"{at}:3 dgx_monarch.mesh", f"{at}:4 dgx_monarch.mesh",
        f"{at}:6 xfuser", f"{at}:8 nodes", f"{at}:9 ?", f"{at}:10 dgx_monarch.log", f"{at}:11 dgx_monarch"]


def test_only_the_kernels_may_name_the_kernel_libraries(tmp_path):
    for place, refused in (("kernels", []), ("ops", ["triton", "sageattention.core"])):
        path = tmp_path / PACKAGE / "engine" / place / "probe.py"
        path.parent.mkdir(parents=True)
        path.write_text("import triton\nfrom sageattention.core import call\n", encoding="utf-8")
        assert [row.split()[1] for row in refused_imports(path, tmp_path)] == refused


# Names of model families, this package's own and others. A folder under
# engine/models/ adds its name by itself.
FAMILIES = frozenset({
    "chroma", "ear", "flux", "hunyuan", "ideogram", "krea", "ltx", "magi", "magihuman", "minimax", "mochi", "qwen", "sana",
    "vaed", "wan",
})
# Words that make a number a model's size or step count when it is written into the core.
SIZE_WORDS = frozenset({
    "channels", "experts", "fps", "frames", "heads", "height", "hidden", "layers", "sigmas", "steps", "streams", "tokens",
    "width",
})
_PICTURE = re.compile(r"\b\d{3,4}(?:p|x\d{3,4})\b")
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


def words(text: str) -> set[str]:
    return {word.lower() for word in _WORD.findall(text)}


def model_knowledge(source: str, families: frozenset[str]) -> list[str]:
    """Model names and sizes in one core file, as `line: what`."""
    found = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in {tokenize.NAME, tokenize.STRING, tokenize.COMMENT} or "STRING" in tokenize.tok_name[token.type]:
            found += [f"{token.start[0]}: the name {word}" for word in sorted(words(token.string) & families)]
            found += [f"{token.start[0]}: the size {size}" for size in _PICTURE.findall(token.string)]
    for node in ast.walk(ast.parse(source)):
        for name, value in _named_values(node):
            number = value.value if isinstance(value, ast.Constant) else None
            if type(number) is int and number > 1 and words(name) & SIZE_WORDS:
                found.append(f"{value.lineno}: {name} is {number}")
    return sorted(found)


def _named_values(node: ast.AST) -> list[tuple[str, ast.expr]]:
    """Each value a node gives to, or compares with, a name."""
    pairs: list[tuple[ast.AST, ast.expr]] = []
    if isinstance(node, ast.Assign):
        pairs = [(target, node.value) for target in node.targets]
    elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
        pairs = [(node.target, node.value)]
    elif isinstance(node, ast.Compare):
        sides = [node.left, *node.comparators]
        pairs = [(a, b) for a in sides for b in sides if a is not b]
    elif isinstance(node, ast.keyword) and node.arg:
        return [(node.arg, node.value)]
    elif isinstance(node, ast.arguments):
        late = [*node.posonlyargs, *node.args][-len(node.defaults):] if node.defaults else []
        return [(arg.arg, value) for arg, value in zip(
            [*late, *node.kwonlyargs], [*node.defaults, *node.kw_defaults], strict=True) if value is not None]
    return [(target.attr if isinstance(target, ast.Attribute) else target.id, value)
            for target, value in pairs if isinstance(target, (ast.Attribute, ast.Name))]


def test_the_core_knows_no_model():
    """Rule 1 of DESIGN 12.2: names, sizes and step counts of a model live under engine/models/ and in a part's published.py."""
    models = ENGINE / "models"
    families = FAMILIES | {path.name for path in models.glob("*") if path.is_dir() and not path.name.startswith("_")}
    offenders = []
    for path in engine_files():
        if models in path.parents or path.relative_to(ENGINE).match(NAMED_PLACES):
            continue
        where = path.relative_to(ENGINE).as_posix()
        offenders += [f"{where}:{entry}" for entry in model_knowledge(path.read_text(encoding="utf-8"), families)]
        # The package engine.models may hand out a model by name; reaching into one folder is knowledge of it.
        offenders += [f"{where}:{line}: {name}" for line, name in imported(path)
                      if name.startswith(f"{PACKAGE}.engine.models.")]
    assert not offenders, "model knowledge belongs in engine/models/ or a part's published.py: " + "; ".join(offenders)


def test_the_model_scan_finds_names_and_sizes():
    source = (
        '"""Made for Wan clips."""\n'
        "STEPS = 16\n"
        "def run(layers=40, *, slots=3, head_count=2): ...\n"
        "run(num_layers=36)\n"
        "ready = plan.steps == 16\n"
        "label = '720p'\n"
        "class MagiPlan: ...\n"
        "GIB = 1024**3\n"  # a unit, no size
        "STREAMS = 4\n"
        "first_steps = 1\n"
        "wanted = 'what the user wants'\n")
    assert model_knowledge(source, FAMILIES) == [
        "1: the name wan", "2: STEPS is 16", "3: layers is 40", "4: num_layers is 36", "5: steps is 16",
        "6: the size 720p", "7: the name magi", "9: STREAMS is 4"]


def test_no_engine_file_is_over_500_lines():
    lengths = {path.relative_to(ENGINE).as_posix(): len(path.read_text(encoding="utf-8").splitlines())
               for path in engine_files()}
    assert not {name: count for name, count in lengths.items() if count > 500}
