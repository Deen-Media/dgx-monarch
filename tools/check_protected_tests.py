#!/usr/bin/env python3
"""Guard the review-required test inventory against unreviewed removal or edits.

Each protected test is recorded with a digest of its normalized source: its
decorators (parametrize names, rows and ids included), signature and body
without the docstring, plus every module-level definition it reaches by name
inside its own module (case tables, helpers, same-module fixtures, autouse
fixtures and ``pytestmark``), and every module-level hook or statement pytest
applies to it unnamed: the xunit module and function hooks
(``setup_module``, ``setUpModule``, ``setup_function`` and their teardowns),
``__test__``, ``pytest_generate_tests``, and a ``pytest.skip`` or
``pytest.importorskip`` (by any name the module imports or assigns them to,
or through a function of the module that calls one) or a ``raise`` that runs
at import: in a statement at module level or in a class body, or in a
definition's decorators, argument defaults, or a class's bases and keywords.
A skip mark (``pytest.mark.skip``, by any name) skips one test, never the
module, and does not count. Removing a row from a table that
a protected test is parametrized over therefore changes that test's digest, and
so does a hook that skips every test of a module. A table changed in place
counts by an assignment to it, or by a call of its own method or of an
element's (``ROWS.append(...)``, ``CASES["a"].clear()``) anywhere in a statement
that is an expression or an ``assert``. Not seen are ``del ROWS[0]``, a function
that is given the table (``random.shuffle(ROWS)``), a call whose result is kept
(``x = ROWS.pop()``) and one in the head of an ``if``, ``while``, ``for`` or
``with``. The reached definitions
enter the digest in the order the file holds them, each as often as it stands
there, so swapping two statements that build a shared table, or removing one of
two equal lines, changes the digest too. The digest includes where the test
stands among those definitions, since a decorator or default can read an
earlier binding. Comments and unrelated code can move line numbers freely.

A test that pytest would not collect counts as gone, though its source still
stands there: when its name, or its class's, is deleted or bound again after the
definition (``del test_a``, ``test_a = None``, ``test_a = pytest.mark.skip(test_a)``),
when ``__test__`` is set to anything but ``True`` on the function, the class or
the module, and when the class has an ``__init__`` or a ``__new__``. A class's
bases enter the digests of its tests, as its decorators do. Not seen are the
same steps through ``setattr``, ``globals()`` or a function the module calls,
a mark put on a test or its class in place (``pytest.mark.skip(test_a)``,
``test_a.pytestmark = ...``), and a class attribute set from outside the class
(``TestB.LIMIT = 0``).

The import-time part is a tripwire for the common ways a module gets switched
off, not a proof that none happened. These import-time skips are not seen: one
through ``getattr(pytest, "skip")(...)``; one reached through an attribute call
on a module the test module imports (``helpers.require()``); one reached
through a class of the module: its constructor or a method called at import,
that method used as a decorator, or the class given as a metaclass; and one in
a function or lambda that a module function defines and calls itself.

CI runs ``--check`` (the default): a missing, renamed or edited protected test
fails until ``--write`` re-baselines the inventory in the same diff. ``--write``
prints which protected tests it added, removed or changed, so the reviewer sees
which tests to read. A digest detects change; it does not prove an
edited test equivalent to the one it replaced, and it does not follow helpers
imported from other modules, conftest fixtures or the source under test.

The normalized form renders the syntax tree as JSON without positions,
load/store context, string-prefix kinds or empty optional fields, and folds the
literal pieces of f-strings. Python 3.11, 3.12 and 3.13 therefore produce the
same digest, and comments, formatting and docstrings never change one.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

MANIFEST = Path("tests/protected_test_inventory.json")
# 3: ordered definitions, including repetitions, and the test position among
# them. Version 2 held the definitions as a sorted set.
MANIFEST_VERSION = 3
# 64 bits: the guard detects accidental or unreviewed edits, and a reviewer
# reads every re-baselined test, so a longer digest adds nothing.
DIGEST_HEX_CHARS = 16
REQUIRED_FILES = (
    "tests/refusal_class_ledger.json",
    # Every file of tests/canary; tests/test_protected_test_inventory.py holds
    # this list to the folder, so a new canary cannot be left out.
    "tests/canary/bake_equivalence_canary.py",
    "tests/canary/canary_sessions.py",
    "tests/canary/comfy_entrypoint_canary.py",
    "tests/canary/comfy_seam_contracts.py",
    "tests/canary/import_canary.py",
    "tests/canary/monarch_cpu_smoke.py",
    "tests/canary/monarch_lost_rank_smoke.py",
    "tests/canary/monarch_surface_canary.py",
    "tests/canary/slab_hook_canary.py",
    "tests/canary/template_widget_canary.py",
    "tests/canary/video_export_canary.py",
    "tests/canary/xfuser_import_surface.py",
)
SUITE_MODULES = (
    "tests/test_capacity_quote.py",
    "tests/test_gate_ledger.py",
    "tests/test_gate_ledger_linked_output.py",
    "tests/test_gate_ledger_properties.py",
    "tests/test_int8_gemm_kitchen_version.py",
    "tests/test_int8_gemm_option.py",
    "tests/test_refusal_classes.py",
    "tests/test_sweep_matrix.py",
    "tests/test_sweep_run.py",
    # Worker-assisted VAE decode: the byte identity with ComfyUI's tiled
    # decode, and the decode VAE an actor holds in its accounting.
    "tests/test_vae_decode_split_comfy.py",
    "tests/test_vae_decode_worker.py",
)
CAPACITY_MODULES = (
    "tests/test_capacity_agreement.py",
    "tests/test_capacity_lora_bake.py",
    "tests/test_capacity_memory.py",
    "tests/test_capacity_quote.py",
    "tests/test_cast_load_price.py",
    "tests/test_comfy_managed_pricing.py",
    "tests/test_design_capacity_table.py",
    "tests/test_driver_footprint_preflight.py",
    "tests/test_fsdp_capacity.py",
    "tests/test_fsdp_reload_price.py",
    "tests/test_render_memory_price.py",
    "tests/test_residency_ladder.py",
    "tests/test_rescue_card_need.py",
    "tests/test_slab.py",
    "tests/test_slab_certificate.py",
    "tests/test_store_slab_routing.py",
)

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_DOCUMENTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# Fields with no test semantics, or whose spelling differs between interpreter
# versions. Positions never appear because only ``_fields`` are walked; ``ctx``
# follows from the syntax, ``kind`` records a redundant ``u`` prefix and
# ``type_comment`` is a comment.
_OMITTED_FIELDS = frozenset({"ctx", "kind", "type_comment"})
# Names pytest applies to a test without the test naming them: marks, the
# xunit module and function hooks it runs as autouse fixtures, the flag that
# turns collection off and the hook that parametrizes a module's tests.
_IMPLICIT_MODULE_NAMES = frozenset({
    "pytestmark", "setup_module", "teardown_module", "setUpModule", "tearDownModule",
    "setup_function", "teardown_function", "__test__", "pytest_generate_tests",
})
# A module-level call of either skips the whole module at import, whatever
# name, if any, takes its result.
_IMPORT_TIME_SKIPS = frozenset({"skip", "importorskip"})
_IMPLICIT_CLASS_NAMES = frozenset({
    "pytestmark", "setup_method", "teardown_method", "setup_class", "teardown_class",
})

# One definition a test can reach by name: a whole statement, or one imported
# alias rendered alone, so adding an unrelated name to an import line does not
# change every digest that uses that line.
_Unit = ast.AST | tuple[str, ...]
# id(unit) to (line, column, index on the line) for the units that are not syntax nodes.
_Positions = dict[int, tuple[int, int, int]]


def _valid_relative_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and not Path(value).is_absolute()
        and ".." not in Path(value).parts
    )


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _is_explicit_refusal_module(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == "RefusalClass":
            return True
        if isinstance(node, ast.alias) and node.name.endswith("RefusalClass"):
            return True
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "[dgxm:" in node.value:
            return True
    return False


def _dotted(target: ast.AST) -> str | None:
    """``TestA.test_b.__test__`` for a name or a chain of attributes on one, else None."""
    parts: list[str] = []
    while isinstance(target, ast.Attribute):
        parts.append(target.attr)
        target = target.value
    return ".".join([target.id, *reversed(parts)]) if isinstance(target, ast.Name) else None


def _set_names(statements: Iterable[ast.AST], prefix: str = "") -> Iterator[tuple[str, int, ast.expr | None]]:
    """Each name the statements bind or delete as they run, with its line and, for a plain
    assignment, its value. ``prefix`` is the class they stand in. The bodies of functions and of
    nested classes bind names of their own and are not read."""
    for node in statements:
        if isinstance(node, _DOCUMENTED):
            yield prefix + node.name, node.lineno, None
            continue
        targets: list[ast.AST] = []
        value: ast.expr | None = None
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        elif isinstance(node, (ast.AugAssign, ast.For, ast.AsyncFor, ast.NamedExpr)):
            targets = [node.target]
        elif isinstance(node, ast.Delete):
            targets = list(node.targets)
        elif isinstance(node, ast.withitem) and node.optional_vars is not None:
            targets = [node.optional_vars]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                yield prefix + (alias.asname or alias.name.split(".")[0]), node.lineno, None
        elif isinstance(node, ast.ExceptHandler) and node.name:
            yield prefix + node.name, node.lineno, None
        for target in targets:
            whole = _dotted(target)
            if whole is not None:
                yield prefix + whole, getattr(target, "lineno", 0), value
                continue
            if isinstance(target, (ast.Tuple, ast.List)):
                for child in ast.walk(target):
                    if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
                        yield prefix + child.id, child.lineno, None
        if not isinstance(node, ast.Lambda):
            yield from _set_names(ast.iter_child_nodes(node), prefix)


def _is_collected(module: list[tuple[str, int, ast.expr | None]], node: ast.AST, owner: ast.ClassDef | None) -> bool:
    """Whether pytest still finds a test under its name once the module has been imported."""
    settings = list(module)
    parts: list[tuple[str, int]] = []  # the class and the test, each with the line it is defined on
    if owner is not None:
        parts.append((owner.name, owner.lineno))
        settings += _set_names(owner.body, f"{owner.name}.")
    prefix = f"{owner.name}." if owner is not None else ""
    parts.append((f"{prefix}{getattr(node, 'name', '')}", getattr(node, "lineno", 0)))
    settings.sort(key=lambda setting: setting[1])
    flags: dict[str, ast.expr | None] = {}
    for name, line, value in settings:
        if name.endswith("__test__"):
            flags[name] = value
        if any(name == part and line > defined for part, defined in parts):
            return False
        if owner is not None and line >= owner.lineno and name in {f"{owner.name}.__init__", f"{owner.name}.__new__"}:
            return False
    return all(isinstance(flags[name], ast.Constant) and flags[name].value is True  # type: ignore[union-attr]
               for name in ("__test__", *(f"{part}.__test__" for part, _ in parts)) if name in flags)


def _test_nodes(tree: ast.Module) -> Iterator[tuple[str, ast.AST, ast.ClassDef | None]]:
    """The tests pytest collects from the module, in file order."""
    module = list(_set_names(tree.body))
    for name, node, owner in _defined_tests(tree):
        if _is_collected(module, node, owner):
            yield name, node, owner


def _defined_tests(tree: ast.Module) -> Iterator[tuple[str, ast.AST, ast.ClassDef | None]]:
    for node in tree.body:
        if isinstance(node, _FUNCTIONS) and node.name.startswith("test_"):
            yield node.name, node, None
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for member in node.body:
                if isinstance(member, _FUNCTIONS) and member.name.startswith("test_"):
                    yield f"{node.name}.{member.name}", member, node


def _without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _literal(text: str) -> list[object]:
    return ["Constant", ["value", ["str", repr(text)]]]


def _folded_fstring(values: list[ast.expr]) -> list[object]:
    # Python 3.12 appends an empty literal to a nested format spec, which 3.11
    # and 3.13 do not; the rendered text is the same, so adjacent literal
    # pieces are joined and empty ones dropped.
    folded: list[object] = []
    pending = ""
    for value in values:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            pending += value.value
            continue
        if pending:
            folded.append(_literal(pending))
            pending = ""
        folded.append(_canonical(value))
    if pending:
        folded.append(_literal(pending))
    return folded


def _canonical(node: object, *, omit_name: bool = False) -> object:
    if isinstance(node, ast.AST):
        rendered: list[object] = [type(node).__name__]
        for field in node._fields:
            if field in _OMITTED_FIELDS or (omit_name and field == "name"):
                continue
            value = getattr(node, field, None)
            if field == "body" and isinstance(node, _DOCUMENTED):
                value = _without_docstring(value)
            if field == "values" and isinstance(node, ast.JoinedStr):
                rendered.append([field, _folded_fstring(value)])
                continue
            # 3.12 added empty ``type_params`` and 3.13 fills absent optional
            # fields with None; an absent and an empty field render alike.
            if (value is None or value == []) and not isinstance(node, ast.Constant):
                continue
            rendered.append([field, _canonical(value)])
        return rendered
    if isinstance(node, list):
        return [_canonical(item) for item in node]
    if node is None:
        return None
    if node is Ellipsis or isinstance(node, (bool, int, float, complex, str, bytes)):
        return [type(node).__name__, repr(node)]
    raise TypeError(f"unexpected syntax tree value: {type(node).__name__}")


def _render(node: object, *, omit_name: bool = False) -> str:
    return json.dumps(_canonical(node, omit_name=omit_name), separators=(",", ":"))


def _render_unit(unit: _Unit) -> str:
    return json.dumps(list(unit)) if isinstance(unit, tuple) else _render(unit)


def _target_names(targets: Iterable[ast.AST]) -> set[str]:
    # Every name in a target counts, so ``TABLE[0] = row`` and ``a, b = rows``
    # both mark the statement as a definition of the names they touch.
    return {child.id for target in targets for child in ast.walk(target) if isinstance(child, ast.Name)}


def _mutated_names(statement: ast.Expr | ast.Assert) -> set[str]:
    # ``ROWS.append(...)``, ``ROWS[0].append(...)`` and ``assert ROWS.pop()`` change a case table.
    names: set[str] = set()
    for call in ast.walk(statement):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
            base = call.func.value
            while isinstance(base, (ast.Attribute, ast.Subscript)):
                base = base.value
            if isinstance(base, ast.Name):
                names.add(base.id)
    return names


def _bound_names(statement: ast.stmt) -> set[str]:
    """Names one module- or class-level statement defines or mutates."""
    if isinstance(statement, _DOCUMENTED):
        return {statement.name}
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return {alias.asname or alias.name.split(".")[0] for alias in statement.names}
    if isinstance(statement, ast.Assign):
        return _target_names(statement.targets)
    if isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        return _target_names([statement.target])
    if isinstance(statement, (ast.Expr, ast.Assert)):
        return _mutated_names(statement)
    names: set[str] = set()
    if isinstance(statement, (ast.For, ast.AsyncFor)):
        names |= _target_names([statement.target])
    if isinstance(statement, (ast.With, ast.AsyncWith)):
        names |= _target_names(item.optional_vars for item in statement.items if item.optional_vars)
    for field in ("body", "orelse", "finalbody", "handlers", "cases"):
        for child in getattr(statement, field, None) or ():
            if isinstance(child, ast.ExceptHandler) and child.name:
                names.add(child.name)
            nested = child.body if isinstance(child, (ast.ExceptHandler, ast.match_case)) else [child]
            for inner in nested:
                names |= _bound_names(inner)
    return names


def _position(unit: _Unit, positions: _Positions) -> tuple[int, int, int]:
    """Where a unit stands in the file, for ordering only: it never reaches a digest."""
    if isinstance(unit, tuple):
        return positions[id(unit)]
    return (getattr(unit, "lineno", 0), getattr(unit, "col_offset", 0), 0)


def _definitions(statements: Iterable[ast.stmt], positions: _Positions) -> dict[str, list[_Unit]]:
    """The units that bind each name. An imported name is a unit of its own with
    no syntax node, so its place in the file is noted in ``positions``."""
    definitions: dict[str, list[_Unit]] = {}
    for statement in statements:
        if isinstance(statement, ast.ImportFrom):
            for index, alias in enumerate(statement.names):
                unit: _Unit = ("ImportFrom", statement.module or "", str(statement.level or 0),
                               alias.name, alias.asname or "")
                positions[id(unit)] = (statement.lineno, statement.col_offset, index)
                definitions.setdefault(alias.asname or alias.name, []).append(unit)
            continue
        if isinstance(statement, ast.Import):
            for index, alias in enumerate(statement.names):
                unit = ("Import", alias.name, alias.asname or "")
                positions[id(unit)] = (statement.lineno, statement.col_offset, index)
                definitions.setdefault(alias.asname or alias.name.split(".")[0], []).append(unit)
            continue
        for name in _bound_names(statement):
            definitions.setdefault(name, []).append(statement)
    return definitions


def _is_autouse_fixture(unit: _Unit) -> bool:
    if not isinstance(unit, _FUNCTIONS):
        return False
    return any(
        isinstance(decorator, ast.Call)
        and any(
            keyword.arg == "autouse"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in decorator.keywords
        )
        for decorator in unit.decorator_list
    )


def _references(unit: _Unit) -> set[str]:
    """Names a definition may resolve in its enclosing scope, over-approximated."""
    names: set[str] = set()
    if isinstance(unit, tuple):
        return names
    for child in ast.walk(unit):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.arg):
            # A parameter names the fixture pytest injects for it.
            names.add(child.arg)
        elif (
            isinstance(child, ast.Attribute)
            and isinstance(child.value, ast.Name)
            and child.value.id in {"self", "cls"}
        ):
            names.add(child.attr)
        elif isinstance(child, ast.Constant) and isinstance(child.value, str):
            # usefixtures("x") and request.getfixturevalue("x") name fixtures.
            names.add(child.value)
    return names


def _from_pytest(statement: ast.stmt) -> list[ast.alias]:
    if isinstance(statement, ast.ImportFrom) and (statement.module or "").split(".")[0] in {"pytest", "_pytest"}:
        return list(statement.names)
    return []


class _ImportSkips:
    """How one module can skip itself as it imports.

    ``names`` are pytest's skip and importorskip by every name the module gives them: a
    name imported from pytest and a module-level assignment of one (``_off = pytest.skip``).
    ``marks`` are pytest's ``mark`` by every name the module gives it: an attribute reached
    through one, such as ``pytest.mark.skip``, skips one test and never the module, so it
    never counts. ``functions`` are the module's own functions that call a skip, directly or
    through each other.
    """

    def __init__(self, statements: Iterable[ast.stmt]):
        statements = list(statements)
        self.marks = frozenset({"mark"} | {alias.asname or alias.name for statement in statements
                                           for alias in _from_pytest(statement) if alias.name == "mark"}
                               | self._assigned(statements, lambda value: isinstance(value, ast.Attribute)
                                                and value.attr == "mark"))
        self.names = frozenset(_IMPORT_TIME_SKIPS | {alias.asname or alias.name for statement in statements
                                                     for alias in _from_pytest(statement)
                                                     if alias.name in _IMPORT_TIME_SKIPS})
        while found := self._assigned(statements, lambda value: self._names(value, self.names)) - self.names:
            self.names |= found
        defined = {statement.name: statement for statement in statements if isinstance(statement, _FUNCTIONS)}
        self.functions: frozenset[str] = frozenset()
        while found := {name for name, function in defined.items()
                        if name not in self.functions and self.skips_when_called(function)}:
            self.functions |= found

    def skips_when_called(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """Whether a call of ``function`` calls a skip as it runs. A function, lambda or method
        it defines runs only when called, so of each only the decorators, applied as calls, and
        the defaults count; a class it defines runs its body, as at import. A runtime-skip
        decorator, whose returned wrapper skips, therefore skips only the test it wraps."""
        pending: list[ast.AST] = list(function.body)
        while pending:
            node = pending.pop()
            if isinstance(node, ast.Call) and self.calls(node.func):
                return True
            decorators: list[ast.expr] = list(getattr(node, "decorator_list", ()))
            if any(self.calls(decorator) for decorator in decorators):
                return True
            if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
                pending += [*decorators, *node.args.defaults, *(default for default in node.args.kw_defaults if default)]
            else:
                pending.extend(ast.iter_child_nodes(node))
        return False

    @staticmethod
    def _assigned(statements: list[ast.stmt], wanted: Callable[[ast.expr], bool]) -> frozenset[str]:
        return frozenset(target.id for statement in statements if isinstance(statement, ast.Assign)
                         and wanted(statement.value)
                         for target in statement.targets if isinstance(target, ast.Name))

    def _names(self, value: ast.expr, names: frozenset[str]) -> bool:
        """Whether an expression is one of ``names``, bare or as an attribute not reached through a mark."""
        if isinstance(value, ast.Name):
            return value.id in names
        if not isinstance(value, ast.Attribute) or value.attr not in names:
            return False
        base = value.value
        return not ((isinstance(base, ast.Attribute) and base.attr == "mark")
                    or (isinstance(base, ast.Name) and base.id in self.marks))

    def calls(self, func: ast.expr) -> bool:
        """Whether calling ``func`` calls a skip: one of its names, or one of the module's skipping functions."""
        return self._names(func, self.names) or (isinstance(func, ast.Name) and func.id in self.functions)

    def called_in(self, node: ast.AST) -> bool:
        return any(isinstance(child, ast.Call) and self.calls(child.func) for child in ast.walk(node))


def _definition_skips(statement: ast.stmt, skips: _ImportSkips) -> bool:
    """Whether the part of a definition that runs as the module imports calls a skip: its
    decorators, each applied as a call, its argument defaults, positional and keyword-only, and
    a class's bases and keywords. A function's body runs later, if at all."""
    decorators: list[ast.expr] = list(getattr(statement, "decorator_list", ()))
    if isinstance(statement, _FUNCTIONS):
        evaluated = [*statement.args.defaults, *(default for default in statement.args.kw_defaults if default)]
    else:
        assert isinstance(statement, ast.ClassDef)  # noqa: S101  # the only other definition here
        evaluated = [*statement.bases, *(keyword.value for keyword in statement.keywords)]
    return (any(skips.calls(decorator) or skips.called_in(decorator) for decorator in decorators)
            or any(skips.called_in(part) for part in evaluated))


def _import_time_units(statements: Iterable[ast.stmt], skips: _ImportSkips) -> Iterator[ast.stmt]:
    """The module-level and class-body statements whose import-time code can skip the module:
    a plain statement run whole, or a definition by the part of it that runs at import. A
    class's body runs at import too, so its statements are read in turn."""
    for statement in statements:
        if isinstance(statement, (*_FUNCTIONS, ast.ClassDef)):
            if _definition_skips(statement, skips):
                yield statement
            if isinstance(statement, ast.ClassDef):
                yield from _import_time_units(statement.body, skips)
        elif _skips_at_import(statement, skips):
            yield statement


def _is_main_guard(statement: ast.stmt) -> bool:
    """``if __name__ == "__main__":``, its operands either way round; ``!=`` and any other
    comparison run their body at import."""
    test = statement.test if isinstance(statement, ast.If) else None
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1):
        return False
    operands = (test.left, test.comparators[0])
    return (any(isinstance(operand, ast.Name) and operand.id == "__name__" for operand in operands)
            and any(isinstance(operand, ast.Constant) and operand.value == "__main__" for operand in operands))


def _skips_at_import(statement: ast.stmt, skips: _ImportSkips) -> bool:
    """Whether a plain statement, which runs whole at import, can skip the module: a call of
    pytest's skip or importorskip by any name the module gives them, a call of one of the
    module's own functions that calls one, or any raise, such as ``raise unittest.SkipTest(...)``.
    """
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return False
    if _is_main_guard(statement):  # its body runs only as a script, never as pytest imports it
        return any(_skips_at_import(child, skips) for child in statement.orelse)
    return any(isinstance(child, ast.Raise) for child in ast.walk(statement)) or skips.called_in(statement)


class _Scope:
    """The definitions of one module or class body, with per-unit memos.

    Every unit stays referenced by ``definitions`` or by the parsed tree for
    the scope's lifetime, so ``id(unit)`` is a stable memo key.
    """

    def __init__(self, statements: Iterable[ast.stmt], implicit_names: frozenset[str],
                 positions: _Positions, *, module: bool = False):
        statements = list(statements)
        self.definitions = _definitions(statements, positions)
        self.implicit = [
            unit for name, units in self.definitions.items() for unit in units
            if name in implicit_names or _is_autouse_fixture(unit)
        ]
        if module:
            self.implicit += list(_import_time_units(statements, _ImportSkips(statements)))
        self._names: dict[int, set[str]] = {}

    def references(self, unit: _Unit) -> set[str]:
        key = id(unit)
        if key not in self._names:
            self._names[key] = _references(unit)
        return self._names[key]

    def reach(self, roots: Iterable[_Unit], skip: ast.AST) -> list[_Unit]:
        """Every definition the roots reach by name, transitively, plus those
        pytest applies without a name (marks, hooks and autouse fixtures)."""
        reached: dict[int, _Unit] = {id(unit): unit for unit in self.implicit if unit is not skip}
        pending: list[_Unit] = [*roots, *reached.values()]
        while pending:
            for name in self.references(pending.pop()):
                for unit in self.definitions.get(name, ()):
                    if unit is skip or id(unit) in reached:
                        continue
                    reached[id(unit)] = unit
                    pending.append(unit)
        return list(reached.values())


def digest_tests(tree: ast.Module) -> dict[str, str]:
    """Digest every collected test in one parsed test module."""
    positions: _Positions = {}
    module = _Scope(tree.body, _IMPLICIT_MODULE_NAMES, positions, module=True)
    classes: dict[int, _Scope] = {}
    texts: dict[int, str] = {}
    digests: dict[str, str] = {}
    for name, node, owner in _test_nodes(tree):
        reached: list[_Unit] = []
        if owner is not None:
            # A method also reaches its class's decorators, bases, marks, hooks,
            # autouse fixtures and the members it names; all of those then
            # resolve their own names against the module.
            if id(owner) not in classes:
                classes[id(owner)] = _Scope(owner.body, _IMPLICIT_CLASS_NAMES, positions)
            scope = classes[id(owner)]
            reached += scope.reach([node], node)
            reached += [*owner.decorator_list, *owner.bases, *owner.keywords]
            reached += module.reach([node, *reached], owner)
        else:
            reached += module.reach([node], node)
        for unit in reached:
            if id(unit) not in texts:
                texts[id(unit)] = _render_unit(unit)
        # In the order the file holds them, each as often as it stands there:
        # two statements in the other order, or one of two equal lines removed,
        # can give the test other inputs. The walk above follows names through
        # sets, so its own order means nothing and is not used.
        unique = {id(unit): unit for unit in reached}.values()
        ordered = sorted(unique, key=lambda unit: _position(unit, positions))
        rendered = [texts[id(unit)] for unit in ordered]
        # Record only the relative position. Moving a binding past a decorator
        # or argument default changes its value without reordering helpers.
        at = _position(node, positions)
        before = sum(_position(unit, positions) < at for unit in ordered)
        payload = json.dumps([_render(node, omit_name=True), before, rendered], separators=(",", ":"))
        digests[name] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:DIGEST_HEX_CHARS]
    return dict(sorted(digests.items()))


def _parse(root: Path, rel: str) -> ast.Module:
    return ast.parse((root / rel).read_text(encoding="utf-8"), filename=rel)


def discover(root: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    protected = {*SUITE_MODULES, *CAPACITY_MODULES}
    errors: list[str] = []
    parsed: dict[str, ast.Module] = {}
    for path in sorted((root / "tests").glob("test_*.py")):
        rel = _relative(root, path)
        try:
            tree = _parse(root, rel)
        except (OSError, UnicodeError, SyntaxError) as exc:
            errors.append(f"cannot inspect {rel}: {exc}")
            continue
        parsed[rel] = tree
        if rel.startswith("tests/test_capacity_") or _is_explicit_refusal_module(tree):
            protected.add(rel)
    for rel in (*REQUIRED_FILES, *SUITE_MODULES, *CAPACITY_MODULES):
        if not (root / rel).is_file():
            errors.append(f"required protected path is missing: {rel}")
    return ({rel: digest_tests(parsed[rel]) for rel in sorted(protected) if rel in parsed}, errors)


def build_inventory(root: Path) -> tuple[dict[str, object], dict[str, dict[str, str]], list[str]]:
    protected_tests, errors = discover(root)
    return ({
        "version": MANIFEST_VERSION,
        "required_files": list(REQUIRED_FILES),
        "protected_tests": protected_tests,
    }, protected_tests, errors)


def _load(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("manifest must be a JSON object")
    if value.get("version") != MANIFEST_VERSION:
        raise ValueError(f"manifest version must be {MANIFEST_VERSION}; re-baseline it with --write")
    if not isinstance(value.get("required_files"), list):
        raise ValueError("manifest required_files must be a list")
    if not isinstance(value.get("protected_tests"), dict):
        raise ValueError("manifest protected_tests must be an object")
    return value


def check(root: Path, manifest_path: Path) -> list[str]:
    errors: list[str] = []
    try:
        manifest = _load(manifest_path)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as exc:
        return [f"cannot read protected-test inventory {manifest_path}: {exc}"]

    required = manifest["required_files"]
    if required != list(REQUIRED_FILES):
        errors.append("manifest required_files does not match the tool's REQUIRED_FILES list")
    for rel in REQUIRED_FILES:
        if not (root / rel).is_file():
            errors.append(f"protected file is missing: {rel}")
    for rel in required:
        if not _valid_relative_path(rel):
            errors.append(f"invalid required file entry: {rel!r}")

    discovered, discovery_errors = discover(root)
    recorded = manifest["protected_tests"]
    if not isinstance(recorded, dict):
        return [*errors, "manifest protected_tests must be an object"]
    for rel, digests in recorded.items():
        if not _valid_relative_path(rel) or not isinstance(digests, dict):
            errors.append(f"invalid protected test entry: {rel!r}")
            continue
        path = root / rel
        if not path.is_file():
            errors.append(f"protected test module is missing: {rel}")
            continue
        actual = discovered.get(rel)
        if actual is None:
            try:
                actual = digest_tests(_parse(root, rel))
            except (OSError, UnicodeError, SyntaxError) as exc:
                errors.append(f"cannot inspect {rel}: {exc}")
                continue
        for name, digest in digests.items():
            if name not in actual:
                errors.append(f"protected test is missing, renamed or no longer collected: {rel}::{name}")
            elif actual[name] != digest:
                errors.append(f"protected test changed without an inventory re-baseline: {rel}::{name}")

    errors.extend(discovery_errors)
    for rel, digests in discovered.items():
        known = recorded.get(rel)
        if not isinstance(known, dict):
            errors.append(f"unrecorded protected test module: {rel}")
            continue
        for name in digests:
            if name not in known:
                errors.append(f"unrecorded protected test: {rel}::{name}")
    return errors


def _flatten(protected: object) -> dict[str, str | None]:
    """Map rel::name to its digest; a version 1 list recorded names only."""
    flat: dict[str, str | None] = {}
    if not isinstance(protected, dict):
        return flat
    for rel, tests in protected.items():
        if isinstance(tests, dict):
            flat.update({f"{rel}::{name}": digest for name, digest in tests.items()})
        elif isinstance(tests, list):
            flat.update({f"{rel}::{name}": None for name in tests if isinstance(name, str)})
    return flat


def rebaseline_report(previous: object, current: dict[str, dict[str, str]],
                      previous_version: object = MANIFEST_VERSION) -> list[str]:
    """Name each protected test a re-baseline removes, adds or changes.

    Across formats a recomputed digest may equal the old string or differ.
    Neither outcome identifies which test bodies changed.
    """
    old = _flatten(previous)
    new = _flatten(current)
    lines = [f"removed: {key}" for key in sorted(old.keys() - new.keys())]
    lines += [f"added: {key}" for key in sorted(new.keys() - old.keys())]
    if previous_version != MANIFEST_VERSION and isinstance(previous, dict):
        kept = len(old.keys() & new.keys())
        return [*lines, f"digest format changed (manifest version {previous_version!r} to "
                        f"{MANIFEST_VERSION}): digests recomputed for {kept} retained tests. "
                        "Comparing different algorithms cannot identify body edits."]
    lines += [
        f"{'changed' if old[key] is not None else 'first digest'}: {key}"
        for key in sorted(old.keys() & new.keys())
        if old[key] != new[key]
    ]
    return lines


def _previous_tests(manifest: Path) -> tuple[object, object]:
    """The protected tests the manifest on disk records, and its version."""
    try:
        value = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None, MANIFEST_VERSION
    if not isinstance(value, dict):
        return None, MANIFEST_VERSION
    return value.get("protected_tests"), value.get("version")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true",
                      help="re-baseline the inventory and print each protected test it adds, removes or changes")
    mode.add_argument("--check", action="store_true", help="check the inventory (default)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else root / args.manifest
    if args.write:
        inventory, protected_tests, errors = build_inventory(root)
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        previous, previous_version = _previous_tests(manifest)
        report = rebaseline_report(previous, protected_tests, previous_version)
        # discover() builds every mapping in sorted order, so the file is
        # byte-stable while version stays the first key a reader sees.
        manifest.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
        print("\n".join(report) if report else "protected-test inventory unchanged")
        return 0
    errors = check(root, manifest)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
