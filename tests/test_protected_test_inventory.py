"""Focused fixtures for the protected-test inventory guard."""
from __future__ import annotations

import ast
import importlib.util
import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
TOOL = REPO / "tools" / "check_protected_tests.py"
SPEC = importlib.util.spec_from_file_location("check_protected_tests", TOOL)
assert SPEC is not None and SPEC.loader is not None
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)

GATE = "tests/test_gate_ledger.py"


def _root(tmp_path: Path) -> Path:
    (tmp_path / "tests" / "canary").mkdir(parents=True)
    for rel in guard.REQUIRED_FILES:
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# required\n", encoding="utf-8")
    for rel in (*guard.SUITE_MODULES, *guard.CAPACITY_MODULES):
        path = tmp_path / rel
        path.write_text("def test_baseline(): pass\n", encoding="utf-8")
    return tmp_path


def _write_manifest(root: Path) -> Path:
    manifest = root / "tests" / "protected_test_inventory.json"
    assert guard.main(["--root", str(root), "--manifest", str(manifest), "--write"]) == 0
    return manifest


def _digest(source: str, name: str = "test_case") -> str:
    return guard.digest_tests(ast.parse(source))[name]


def test_check_detects_a_deleted_required_file(tmp_path):
    root = _root(tmp_path)
    (root / GATE).write_text("def test_present(): pass\n", encoding="utf-8")
    manifest = _write_manifest(root)

    (root / "tests" / "canary" / "import_canary.py").unlink()

    assert "protected file is missing: tests/canary/import_canary.py" in guard.check(root, manifest)


def test_check_detects_a_renamed_protected_test(tmp_path):
    root = _root(tmp_path)
    module = root / GATE
    module.write_text("def test_kept(): pass\n", encoding="utf-8")
    manifest = _write_manifest(root)

    module.write_text("def test_renamed(): pass\n", encoding="utf-8")

    assert f"protected test is missing, renamed or no longer collected: {GATE}::test_kept" in guard.check(root, manifest)


_TWO = ("def test_kept():\n    assert True\n\n\ndef test_other():\n    assert True\n\n\n"
        "class TestHeld:\n    LIMIT = 1\n\n    def test_in_class(self):\n        assert self.LIMIT\n\n"
        "    def test_beside(self):\n        assert True\n")
_OF_CLASS = {"TestHeld.test_in_class", "TestHeld.test_beside"}
_SWITCHED_OFF = {
    "del test_kept": {"test_kept"},
    "test_kept = None": {"test_kept"},
    "test_kept: object = None": {"test_kept"},
    "test_kept = pytest.mark.skip(test_kept)": {"test_kept"},
    "test_kept.__test__ = False": {"test_kept"},
    "test_kept.__test__ = 0": {"test_kept"},
    "test_kept, rows = None, []": {"test_kept"},
    "for test_kept in (1, 2):\n    pass": {"test_kept"},
    "if True:\n    del test_kept": {"test_kept"},
    "from somewhere import test_kept": {"test_kept"},
    "__test__ = False": {"test_kept", "test_other", *_OF_CLASS},
    "del TestHeld": _OF_CLASS,
    "TestHeld = None": _OF_CLASS,
    "TestHeld.__test__ = False": _OF_CLASS,
    "TestHeld.__init__ = lambda self: None": _OF_CLASS,
    "del TestHeld.test_in_class": {"TestHeld.test_in_class"},
    "TestHeld.test_in_class = None": {"TestHeld.test_in_class"},
    "TestHeld.test_in_class.__test__ = False": {"TestHeld.test_in_class"},
}


@pytest.mark.parametrize("line", _SWITCHED_OFF)
def test_a_protected_test_that_is_switched_off_counts_as_gone(tmp_path, capsys, line):
    root = _root(tmp_path)
    (root / GATE).write_text("import pytest\n" + _TWO, encoding="utf-8")
    manifest = _write_manifest(root)
    (root / GATE).write_text("import pytest\n" + _TWO + "\n\n" + line + "\n", encoding="utf-8")

    gone = {error.rpartition("::")[2] for error in guard.check(root, manifest) if "no longer collected" in error}

    assert gone == _SWITCHED_OFF[line]
    capsys.readouterr()
    _write_manifest(root)  # a new baseline names them as removed, never as kept
    assert {name.rpartition("::")[2] for name in capsys.readouterr().out.splitlines()
            if name.startswith("removed: ")} == _SWITCHED_OFF[line]


@pytest.mark.parametrize("member", [
    "__test__ = False", "def __init__(self):\n        self.rows = []",
    "def __new__(cls):\n        return object.__new__(cls)", "__init__ = None",
])
def test_a_class_that_pytest_does_not_collect_has_no_protected_tests(member):
    source = _TWO.replace("    LIMIT = 1\n", f"    LIMIT = 1\n    {member}\n")

    assert set(guard.digest_tests(ast.parse(_TWO))) == {"test_kept", "test_other", *_OF_CLASS}
    assert set(guard.digest_tests(ast.parse(source))) == {"test_kept", "test_other"}


@pytest.mark.parametrize("line", [
    "test_kept.__test__ = True", "TestHeld.__test__ = True", "__test__ = True", "rows = [test_kept, TestHeld]",
    "def _helper():\n    test_kept = None\n    return test_kept", "class Holder:\n    test_kept = None",
    "TestHeld.LIMIT = 2",
])
def test_a_line_that_leaves_every_test_collected_drops_none(line):
    assert set(guard.digest_tests(ast.parse(_TWO + "\n\n" + line + "\n"))) == {"test_kept", "test_other", *_OF_CLASS}


def test_a_name_bound_before_its_definition_or_defined_twice_is_the_last_definition():
    twice = "def test_kept():\n    assert 1\n\n\ntest_kept = None\n\n\n" + _TWO
    assert guard.digest_tests(ast.parse(twice)).keys() == guard.digest_tests(ast.parse(_TWO)).keys()
    assert _digest(twice, "test_kept") == _digest(_TWO, "test_kept")


def test_a_class_base_counts_for_the_tests_of_the_class():
    base = "class Off:\n    __test__ = True\n\n\n"
    plain, with_base = base + _TWO, base + _TWO.replace("class TestHeld:", "class TestHeld(Off):")
    switched = with_base.replace("__test__ = True", "__test__ = False")
    digests = [_digest(source, "TestHeld.test_beside") for source in (plain, with_base, switched)]
    assert len(set(digests)) == 3
    assert _digest(plain, "test_kept") == _digest(switched, "test_kept")


def test_check_discovers_new_refusal_modules_and_new_tests(tmp_path):
    root = _root(tmp_path)
    module = root / GATE
    module.write_text("def test_kept(): pass\n", encoding="utf-8")
    manifest = _write_manifest(root)

    module.write_text("def test_kept(): pass\ndef test_added(): pass\n", encoding="utf-8")
    refusal = root / "tests" / "test_new_refusal.py"
    refusal.write_text("from dgx_monarch.refusal import RefusalClass\ndef test_guard(): pass\n", encoding="utf-8")

    errors = guard.check(root, manifest)
    assert f"unrecorded protected test: {GATE}::test_added" in errors
    assert "unrecorded protected test module: tests/test_new_refusal.py" in errors


def test_write_refuses_to_rebaseline_a_missing_hard_suite_or_canary(tmp_path):
    root = _root(tmp_path)
    (root / "tests" / "canary" / "import_canary.py").unlink()

    assert guard.main(["--root", str(root), "--write"]) == 1


def test_check_rejects_a_manifest_that_drops_a_hard_file(tmp_path):
    root = _root(tmp_path)
    (root / GATE).write_text("def test_present(): pass\n", encoding="utf-8")
    manifest = _write_manifest(root)
    manifest.write_text(
        '{"version": 3, "required_files": [], "protected_tests": {}}',
        encoding="utf-8",
    )

    assert "manifest required_files does not match the tool's REQUIRED_FILES list" in guard.check(root, manifest)


def test_a_presence_only_manifest_must_be_rebaselined(tmp_path):
    root = _root(tmp_path)
    manifest = root / "tests" / "protected_test_inventory.json"
    manifest.write_text(json.dumps({
        "version": 1, "required_files": list(guard.REQUIRED_FILES), "protected_tests": {},
    }), encoding="utf-8")

    [error] = guard.check(root, manifest)
    assert "manifest version must be 3" in error


def test_a_manifest_of_the_sorted_set_digests_must_be_rebaselined(tmp_path, capsys):
    """Version 2 digests held the reached definitions as a sorted set; they prove nothing here."""
    root = _root(tmp_path)
    (root / GATE).write_text("def test_kept(): pass\n", encoding="utf-8")
    manifest = root / "tests" / "protected_test_inventory.json"
    manifest.write_text(json.dumps({
        "version": 2, "required_files": list(guard.REQUIRED_FILES),
        "protected_tests": {GATE: {"test_kept": "0" * 16, "test_gone": "1" * 16}},
    }), encoding="utf-8")

    [error] = guard.check(root, manifest)
    assert "manifest version must be 3" in error
    assert guard.main(["--root", str(root), "--manifest", str(manifest), "--write"]) == 0
    report = capsys.readouterr().out.splitlines()
    assert report[0] == f"removed: {GATE}::test_gone"
    assert not any(line.startswith("changed:") for line in report)
    assert "digest format changed (manifest version 2 to 3)" in report[-1]
    assert guard.check(root, manifest) == []


def test_recomputing_digests_can_leave_some_values_unchanged():
    old = {GATE: {"test_same": "a" * 16, "test_other": "b" * 16, "test_gone": "c" * 16}}
    current = {GATE: {"test_same": "a" * 16, "test_other": "d" * 16, "test_new": "e" * 16}}
    removed, added, summary = guard.rebaseline_report(old, current, previous_version=2)
    assert removed == f"removed: {GATE}::test_gone"
    assert added == f"added: {GATE}::test_new"
    assert "manifest version 2 to 3" in summary
    assert "recomputed for 2 retained tests" in summary
    assert "cannot identify body edits" in summary
    assert guard.rebaseline_report(old, current) == [removed, added, f"changed: {GATE}::test_other"]


def test_every_canary_file_is_a_required_file():
    """The list is held to the folder, so a canary added later cannot be left out of it."""
    canaries = {f"tests/canary/{path.name}" for path in (REPO / "tests" / "canary").glob("*.py")}
    listed = {rel for rel in guard.REQUIRED_FILES if rel.startswith("tests/canary/")}
    assert canaries and listed == canaries
    recorded = json.loads((REPO / "tests" / "protected_test_inventory.json").read_text(encoding="utf-8"))
    assert recorded["required_files"] == list(guard.REQUIRED_FILES)


def test_an_edited_protected_body_fails_until_the_same_diff_rebaselines_it(tmp_path, capsys):
    root = _root(tmp_path)
    module = root / GATE
    module.write_text(
        "def test_kept():\n    assert 1 + 1 == 2\n    assert 2 * 2 == 4\n"
        "def test_other():\n    assert True\n",
        encoding="utf-8",
    )
    manifest = _write_manifest(root)
    capsys.readouterr()

    module.write_text(
        "def test_kept():\n    assert 1 + 1 == 2\n"
        "def test_other():\n    assert True\n",
        encoding="utf-8",
    )
    assert guard.check(root, manifest) == [
        f"protected test changed without an inventory re-baseline: {GATE}::test_kept",
    ]

    assert guard.main(["--root", str(root), "--manifest", str(manifest), "--write"]) == 0
    assert capsys.readouterr().out.splitlines() == [f"changed: {GATE}::test_kept"]
    assert guard.check(root, manifest) == []


def test_write_names_every_added_and_removed_protected_test(tmp_path, capsys):
    root = _root(tmp_path)
    module = root / GATE
    module.write_text("def test_old(): pass\n", encoding="utf-8")
    manifest = _write_manifest(root)
    capsys.readouterr()

    module.write_text("def test_new(): pass\n", encoding="utf-8")
    assert guard.main(["--root", str(root), "--manifest", str(manifest), "--write"]) == 0

    assert capsys.readouterr().out.splitlines() == [
        f"removed: {GATE}::test_old",
        f"added: {GATE}::test_new",
    ]


def test_removing_a_row_from_a_parametrize_table_changes_the_digest():
    template = (
        "import pytest\n"
        "ROWS = [{rows}]\n"
        "EXTRA = ROWS + [(9, 9)]\n"
        "@pytest.mark.parametrize(('a', 'b'), EXTRA, ids=['one', 'two', 'three'])\n"
        "def test_case(a, b):\n"
        "    assert a <= b\n"
    )
    full = _digest(template.format(rows="(1, 2), (3, 4)"))

    assert _digest(template.format(rows="(1, 2)")) != full
    assert _digest(template.replace("'three'", "'third'").format(rows="(1, 2), (3, 4)")) != full


@pytest.mark.parametrize("change", [
    "ROWS.append([4])", "ROWS[0].append(1)", "CASES['a'].clear()", "CASES['a']['b'].rows.clear()",
    "assert ROWS.pop()", "[ROWS.pop() for _ in range(2)]", "ROWS.pop() and None", "if True:\n    ROWS[1].clear()",
])
def test_a_table_changed_in_place_by_a_method_changes_the_digest(change):
    source = ("import pytest\nROWS = [[1], [2]]\nCASES = {{'a': {{}}}}\n{change}\n"
              "@pytest.mark.parametrize('row', ROWS)\ndef test_case(row):\n    assert row and CASES\n"
              "def test_other():\n    pass\n")
    before, after = source.format(change="pass"), source.format(change=change)
    assert _digest(after) != _digest(before)
    assert _digest(after, "test_other") == _digest(before, "test_other")


def test_reached_helpers_fixtures_and_marks_count_but_unrelated_code_does_not():
    base = (
        "import pytest\n"
        "from helpers import build, unrelated\n"
        "pytestmark = pytest.mark.slow\n"
        "@pytest.fixture(autouse=True)\n"
        "def _isolated():\n"
        "    yield\n"
        "@pytest.fixture\n"
        "def store():\n"
        "    return build()\n"
        "def _check(value):\n"
        "    assert value.ok\n"
        "    assert value.size == 2\n"
        "def _unused():\n"
        "    return 1\n"
        "def test_case(store):\n"
        "    _check(store)\n"
    )
    digest = _digest(base)

    for edit in (
        ("    assert value.size == 2\n", ""),
        ("    return build()\n", "    return build(lazy=True)\n"),
        ("    yield\n", "    yield None\n"),
        ("pytest.mark.slow", "pytest.mark.skip"),
        ("from helpers import build,", "from other import build,"),
    ):
        assert _digest(base.replace(*edit)) != digest, edit

    for edit in (
        ("    return 1\n", "    return 2\n"),
        ("import build, unrelated", "import build, unrelated, added"),
        ("def test_case(store):\n", "def test_case(store):\n    '''Docstrings and # comments are not semantics.'''\n"),
        ("    _check(store)\n", "    _check(\n        store,  # reformatted\n    )\n"),
    ):
        assert _digest(base.replace(*edit)) == digest, edit


def test_the_order_of_reached_statements_counts():
    """Two statements in the other order can give the test other inputs."""
    rebound = "LIMIT = 1\nLIMIT = 2\ndef test_case():\n    assert LIMIT == 2\n"
    assert _digest(rebound) != _digest(rebound.replace("LIMIT = 1\nLIMIT = 2\n", "LIMIT = 2\nLIMIT = 1\n"))

    table = ("import pytest\nCASES = []\nCASES.append(1)\nCASES.insert(0, 2)\n"
             "@pytest.mark.parametrize('c', CASES)\ndef test_case(c):\n    assert c\n")
    assert _digest(table) != _digest(table.replace(
        "CASES.append(1)\nCASES.insert(0, 2)\n", "CASES.insert(0, 2)\nCASES.append(1)\n"))

    helpers = ("def _limit():\n    return 1\ndef _limit():\n    return 2\n"
               "def test_case():\n    assert _limit() == 2\n")
    assert _digest(helpers) != _digest(helpers.replace(
        "def _limit():\n    return 1\ndef _limit():\n    return 2\n",
        "def _limit():\n    return 2\ndef _limit():\n    return 1\n"))

    in_class = ("class TestGroup:\n    LIMIT = 1\n    LIMIT = 2\n"
                "    def test_case(self):\n        assert self.LIMIT == 2\n")
    assert _digest(in_class, "TestGroup.test_case") != _digest(in_class.replace(
        "    LIMIT = 1\n    LIMIT = 2\n", "    LIMIT = 2\n    LIMIT = 1\n"), "TestGroup.test_case")


@pytest.mark.parametrize("where", ["module", "class", "method", "class body", "default"])
def test_a_rebinding_across_a_definition_changes_the_protected_digest(tmp_path, where):
    start = "import pytest\nROWS = [1, 2]\n"
    change = "ROWS = [1]\n"
    decorator = "@pytest.mark.parametrize('row', ROWS)\n"
    case = decorator + "def test_case(row): assert row == 1\n"
    name = "test_case"
    if where == "class":
        name = "TestRows.test_case"
        case = decorator + "class TestRows:\n    def test_case(self, row): assert row == 1\n"
    elif where == "method":
        name = "TestRows.test_case"
        case = "class TestRows:\n    " + decorator + "    def test_case(self, row): assert row == 1\n"
    elif where == "class body":
        name = "TestRows.test_case"
        start = "import pytest\nclass TestRows:\n    ROWS = [1, 2]\n"
        change = "    " + change
        case = "    " + decorator + "    def test_case(self, row): assert row == 1\n"
    elif where == "default":
        case = "def test_case(rows=ROWS): assert rows == [1]\n"
    before, after = start + change + case, start + case + change

    def observed(source):
        path = tmp_path / "rows.py"
        path.write_text(source)
        module = runpy.run_path(str(path))
        if where == "default":
            return module["test_case"].__defaults__[0]
        target = module["test_case"] if where == "module" else module["TestRows"]
        if where in ("method", "class body"):
            target = target.test_case
        return target.pytestmark[0].args[1]

    assert observed(before) == [1]
    assert observed(after) == [1, 2]
    root = _root(tmp_path)
    (root / GATE).write_text(before)
    manifest = _write_manifest(root)
    assert guard.check(root, manifest) == []
    (root / GATE).write_text(after)
    assert guard.check(root, manifest) == [
        f"protected test changed without an inventory re-baseline: {GATE}::{name}"]
    assert _digest(before, name) != _digest(after, name)


def test_a_repeated_reached_statement_counts_each_time():
    twice = ("import pytest\nCASES = [1]\nCASES.append(2)\nCASES.append(2)\n"
             "@pytest.mark.parametrize('c', CASES)\ndef test_case(c):\n    assert c\n")
    once = twice.replace("CASES.append(2)\nCASES.append(2)\n", "CASES.append(2)\n")
    thrice = twice.replace("CASES.append(2)\nCASES.append(2)\n", "CASES.append(2)\n" * 3)
    assert len({_digest(once), _digest(twice), _digest(thrice)}) == 3


def test_order_means_order_in_the_file_not_line_numbers_or_unreached_code():
    base = ("import pytest\nfrom helpers import build\n"
            "LIMIT = 3\n"
            "def _check(value):\n    assert value < LIMIT\n"
            "def test_case():\n    _check(build())\n")
    digest = _digest(base)
    # Blank lines, comments and code the test never reaches move every line number.
    assert _digest(base.replace("LIMIT = 3\n", "\n\n# a comment\nUNUSED = 1\n\nLIMIT = 3\n")) == digest
    assert _digest("def _unused():\n    return 1\n" + base) == digest
    # A second name on the same import line is another definition, as before.
    assert _digest(base.replace("import build", "import build, other")) == digest


def test_the_digest_does_not_depend_on_the_hash_seed():
    """Names are followed through sets of strings, whose order changes with the hash seed."""
    source = ("import pytest\nfrom helpers import alpha, beta, gamma\n"
              "A = alpha()\nB = beta(A)\nC = gamma(B)\nD = [A, B, C]\nD.append(A)\nD.append(A)\n"
              "@pytest.fixture\ndef one():\n    return A\n"
              "@pytest.fixture\ndef two(one):\n    return B\n"
              "def test_case(one, two):\n    assert D and C\n")
    script = ("import ast, sys\nsys.path.insert(0, sys.argv[1])\nimport check_protected_tests as guard\n"
              "print(guard.digest_tests(ast.parse(sys.argv[2]))['test_case'])\n")
    seen = set()
    for seed in ("0", "1", "2", "3", "4", "5", "6", "7"):
        done = subprocess.run([sys.executable, "-c", script, str(REPO / "tools"), source],
                              env={"PYTHONHASHSEED": seed, "PYTHONDONTWRITEBYTECODE": "1"},
                              capture_output=True, text=True, check=True)
        seen.add(done.stdout.strip())
    assert len(seen) == 1 and seen == {_digest(source)}


def test_a_renamed_test_keeps_its_digest_so_rename_and_edit_stay_distinct():
    source = "def test_case():\n    assert True\n"

    assert _digest(source) == _digest(source.replace("test_case", "test_other"), "test_other")


def test_class_methods_reach_their_hooks_and_the_members_they_name():
    base = (
        "class TestGroup:\n"
        "    LIMIT = 3\n"
        "    OTHER = 4\n"
        "    def setup_method(self):\n"
        "        self.items = []\n"
        "    def test_case(self):\n"
        "        assert len(self.items) < self.LIMIT\n"
    )
    digest = _digest(base, "TestGroup.test_case")

    assert _digest(base.replace("LIMIT = 3", "LIMIT = 2"), "TestGroup.test_case") != digest
    assert _digest(base.replace("self.items = []", "self.items = [1]"), "TestGroup.test_case") != digest
    assert _digest(base.replace("OTHER = 4", "OTHER = 5"), "TestGroup.test_case") == digest


# Python 3.12 parses a nested f-string format spec with a trailing empty
# literal that 3.11 and 3.13 omit, and 3.12 added an empty type_params field.
# CI runs this file under 3.11 and 3.12, so a pinned value proves the
# normalized digest is the same on both.
_PINNED_SOURCE = '''
import pytest
from helpers import build, ROWS as CASES

LIMIT = 3


def _expect(value, width):
    assert f"{value!r:>{width}}" == f"{value=}"[6:] or value


@pytest.mark.parametrize("row", CASES, ids=lambda row: f"{row:{LIMIT}.{LIMIT}}")
async def test_pinned(row, tmp_path, *args, key: int = 0, **kwargs) -> None:
    """Docstrings never change a digest."""
    match row:
        case {"k": [1, *rest]} | None:
            _expect(build(row, rest), LIMIT)
    return [item async for item in row] if key else None
'''


def test_normalized_digest_is_identical_across_supported_interpreters():
    assert guard.digest_tests(ast.parse(_PINNED_SOURCE)) == {"test_pinned": "ca0dcf963b5288ca"}
