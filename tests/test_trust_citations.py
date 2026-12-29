"""Unit tests of tools/repin_trust_citations.py on fixtures; CI runs its --check on the real TRUST.md."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_named_spans_include_decorators():
    repin = _repin_tool()
    assert ("target", 1, 3) in repin.named_spans("@decorator\ndef target():\n    pass\n")


def test_citation_range_must_not_escape_its_named_anchor():
    repin = _repin_tool()
    spans = [("target", 10, 20)]
    assert repin.range_within_named_span(spans, "target", 10, 20)
    assert not repin.range_within_named_span(spans, "target", 9, 20)
    assert not repin.range_within_named_span(spans, "target", 10, 21)


def _repin_tool():
    """The repin script as a module, without adding tools/ to the import path."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "repin_trust_citations", REPO / "tools" / "repin_trust_citations.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_check_fails_but_write_repairs_a_moved_citation(tmp_path, monkeypatch):
    repin = _repin_tool()
    trust = tmp_path / "docs" / "TRUST.md"
    source = tmp_path / "src" / "sample.py"
    trust.parent.mkdir()
    source.parent.mkdir()
    citation = '[`sample.py:1-2`](../src/sample.py#L1-L2 "anchor:target")\n'
    document = citation * 100
    trust.write_text(document)
    source.write_text("\n\n\ndef target():\n    pass\n")
    monkeypatch.setattr(repin, "TRUST", trust)
    monkeypatch.setattr(
        repin,
        "baseline_source",
        lambda _base, relative: (
            document if relative == "../docs/TRUST.md"
            else "def target():\n    pass\n" if relative == "../src/sample.py"
            else None
        ),
    )

    assert repin.repin("baseline", check=True) == 1
    assert trust.read_text() == document
    assert repin.repin("baseline", check=False) == 0
    assert trust.read_text() == (
        '[`sample.py:4-5`](../src/sample.py#L4-L5 "anchor:target")\n' * 100
    )


def test_valid_manual_citation_edit_is_not_remapped(tmp_path, monkeypatch):
    repin = _repin_tool()
    trust = tmp_path / "docs" / "TRUST.md"
    source = tmp_path / "src" / "sample.py"
    trust.parent.mkdir()
    source.parent.mkdir()
    baseline = '[`sample.py:1-1`](../src/sample.py#L1-L1 "anchor:target")\n' * 100
    manual = '[`sample.py:2-2`](../src/sample.py#L2-L2 "anchor:target")\n' * 100
    trust.write_text(manual)
    source.write_text("def target():\n    first = 1\n    return first\n")
    monkeypatch.setattr(repin, "TRUST", trust)
    monkeypatch.setattr(
        repin,
        "baseline_source",
        lambda _base, relative: (
            baseline if relative == "../docs/TRUST.md"
            else "def target():\n    return 1\n" if relative == "../src/sample.py"
            else None
        ),
    )

    assert repin.repin("baseline", check=True) == 0
    assert repin.repin("baseline", check=False) == 0
    assert trust.read_text() == manual


def test_check_ignores_baseline_when_citation_count_changes(tmp_path, monkeypatch):
    repin = _repin_tool()
    trust = tmp_path / "docs" / "TRUST.md"
    source = tmp_path / "src" / "sample.py"
    trust.parent.mkdir()
    source.parent.mkdir()
    citation = '[`sample.py:4-5`](../src/sample.py#L4-L5 "anchor:target")\n'
    trust.write_text(citation * 101)
    source.write_text("\n\n\ndef target():\n    pass\n")
    monkeypatch.setattr(repin, "TRUST", trust)
    monkeypatch.setattr(
        repin,
        "baseline_source",
        lambda *_args: (_ for _ in ()).throw(AssertionError("check read a baseline")),
    )

    assert repin.repin("shallow-or-different-baseline", check=True) == 0
    monkeypatch.setattr(repin, "merge_base", lambda: (_ for _ in ()).throw(AssertionError("check read git")))
    monkeypatch.setattr(repin.sys, "argv", ["repin_trust_citations.py", "--check"])
    assert repin.main() == 0


def test_a_narrower_citation_keeps_both_insets_when_its_anchor_grows():
    """A range that crosses an inserted line has to grow with it.

    Keeping only the distance from the anchor start loses a line every time the
    span grows below the range, which left three gate_ceremony citations one line
    short of what they meant until the 2026-09-09 fix.
    """
    repin = _repin_tool()

    grown, clamped = repin.remapped((240, 245), (236, 247), (236, 248))

    assert grown == (240, 246)
    assert clamped is False


def test_a_whole_span_citation_still_means_the_whole_definition():
    repin = _repin_tool()

    assert repin.remapped((236, 247), (236, 247), (240, 260)) == ((240, 260), False)


def _cited(tmp_path, monkeypatch, before: str, after: str, start: int, end: int, anchor: str = "g"):
    """The tool, and a runner: exit code and lines cited after a rewrite of a document that cites start-end."""
    repin = _repin_tool()
    trust, source = tmp_path / "docs" / "TRUST.md", tmp_path / "src" / "sample.py"
    trust.parent.mkdir()
    source.parent.mkdir()
    document = f'[`sample.py:{start}-{end}`](../src/sample.py#L{start}-L{end} "anchor:{anchor}")\n' * 100
    trust.write_text(document)
    source.write_text(after)
    monkeypatch.setattr(repin, "TRUST", trust)
    monkeypatch.setattr(repin, "REPO", tmp_path)
    files = {"../docs/TRUST.md": document, "../src/sample.py": before}
    monkeypatch.setattr(repin, "baseline_source", lambda _base, relative: files.get(relative))

    def run(base: str = "baseline") -> tuple[int, set[tuple[int, int]]]:
        code = repin.repin(base, check=False)
        return code, set(repin.citation_ranges(trust.read_text())[("../src/sample.py", anchor)])

    return repin, run


_CLASS_B = "class B:\n    def f(self):\n        return 0\n\n    def g(self):\n        a = 1\n        return a\n"
_CLASS_A = "class A:\n    def g(self):\n        a = 2\n        return a\n\n"
_MODULE_G = "def g():\n    a = 3\n    return a\n\n"


@pytest.mark.parametrize(("before", "after", "cited", "expected"), [
    (_CLASS_B, _CLASS_A + _CLASS_B, (6, 7), (11, 12)),
    (_CLASS_A + _CLASS_B, _CLASS_B + "\n" + _CLASS_A, (11, 12), (6, 7)),
    (_CLASS_A + _CLASS_B, _CLASS_B + "\n" + _CLASS_A, (3, 4), (11, 12)),
    (_CLASS_B, _MODULE_G + _CLASS_B, (6, 7), (10, 11)),
    (_CLASS_B, _MODULE_G + _CLASS_B, (5, 7), (9, 11)),
], ids=["a namesake is added above", "the cited class moves up", "the other class moves down",
        "a function of the name is added", "the whole method is cited"])
def test_a_citation_stays_with_its_definition_beside_a_namesake(
        tmp_path, monkeypatch, before, after, cited, expected):
    _, run = _cited(tmp_path, monkeypatch, before, after, *cited)

    assert run() == (0, {expected})


@pytest.mark.parametrize(("before", "after"), [
    (_CLASS_B, _CLASS_A + _CLASS_B.replace("class B", "class C")),
    (_CLASS_B, _CLASS_A + "\n\n\n"),
    ("x = 1\n" * 8, "\n\n" + _CLASS_A + _CLASS_B),
    (None, "\n\n" + _CLASS_A + _CLASS_B),
], ids=["its class has another name", "only a namesake is left", "the baseline lacks the name", "the baseline lacks the file"])
def test_a_citation_that_cannot_be_followed_is_reported_and_never_widened(
        tmp_path, monkeypatch, capsys, before, after):
    _, run = _cited(tmp_path, monkeypatch, before, after, 6, 7)

    # The lines stay as written: neither a namesake's lines nor a whole definition.
    assert run() == (1, {(6, 7)})
    assert "set the range by hand" in capsys.readouterr().err


_GROWN_B = _CLASS_B.replace("        a = 1\n", "        z = 9\n        a = 1\n")
_PROPERTY = "class B:\n    @property\n    def g(self):\n        a = 1\n        return a\n"
_SETTER = "\n    @g.setter\n    def g(self, value):\n        self.a = value\n"


@pytest.mark.parametrize(("before", "after", "cited", "code"), [
    (_CLASS_B, _GROWN_B.replace("class B", "class C"), (6, 7), 1),
    (_PROPERTY, _PROPERTY.replace("        a = 1\n", "        z = 9\n        a = 1\n") + _SETTER, (4, 5), 1),
    (_CLASS_B.replace("def g", "def h"), _CLASS_B, (6, 7), 0),
    (_CLASS_B, _CLASS_B + "\n\nx = 1\n", (6, 7), 0),
], ids=["its class has another name", "a setter stands beside it", "the baseline lacks the name", "nothing moved"])
def test_a_citation_with_no_pair_is_reported_when_its_definition_has_none(
        tmp_path, monkeypatch, capsys, before, after, cited, code):
    repin, run = _cited(tmp_path, monkeypatch, before, after, *cited)
    document = repin.TRUST.read_text()
    repin.TRUST.write_text(document + document.splitlines(keepends=True)[0])  # one citation more than the baseline

    assert run() == (code, {cited})
    assert ("check it by hand" in capsys.readouterr().err) == bool(code)


def test_two_definitions_in_one_place_pair_in_file_order(tmp_path, monkeypatch):
    pair = ("class A:\n    @property\n    def g(self):\n        return 1\n\n"
            "    @g.setter\n    def g(self, value):\n        self.v = value\n")
    _, run = _cited(tmp_path, monkeypatch, pair, "\n\n" + pair, 8, 8)

    assert run() == (0, {(10, 10)})


def test_an_unknown_base_is_refused_before_anything_is_read(tmp_path, monkeypatch):
    repin, _ = _cited(tmp_path, monkeypatch, _CLASS_B, "\n\n" + _CLASS_B, 6, 7)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    before = repin.TRUST.read_text()
    monkeypatch.setattr(repin.sys, "argv", ["repin_trust_citations.py", "--base", "nosuchrev"])

    with pytest.raises(SystemExit, match=r"nosuchrev.*no such commit"):
        repin.main()

    assert repin.TRUST.read_text() == before


@pytest.mark.parametrize("link", [
    '[`sample.py:4-5`](../src/missing.py#L4-L5 "anchor:Class.method")',
    "[`sample.py:900`](../src/sample.py#L900)",
    '[`sample.py:4`](../src/sample.py#L4 "anchor:target")',
    "[`sample.py`](../tools/sample.py#L4-L5)",
])
def test_a_link_in_another_form_is_a_problem_and_not_passed_over(tmp_path, monkeypatch, link):
    repin = _repin_tool()
    trust, source = tmp_path / "docs" / "TRUST.md", tmp_path / "src" / "sample.py"
    trust.parent.mkdir()
    source.parent.mkdir()
    source.write_text("\n\n\ndef target():\n    pass\n")
    good = '[`sample.py:4-5`](../src/sample.py#L4-L5 "anchor:target")\n' * 100
    monkeypatch.setattr(repin, "TRUST", trust)

    assert repin.live_citation_problems(good + "[a file](../src/sample.py)\n") == []
    assert [problem.split(":")[0].split("#")[0] for problem in repin.live_citation_problems(good + link + "\n")] == [
        link.partition("](")[2].partition("#")[0]]


def test_a_range_the_new_anchor_cannot_hold_reports_the_cut():
    """A range the new anchor cannot hold comes back flagged as clamped, so the
    caller reports the cut instead of writing a silently shortened range."""
    repin = _repin_tool()

    (start, end), clamped = repin.remapped((240, 260), (236, 300), (100, 120))

    assert clamped is True
    assert (start, end) == (104, 104)


_TEN_LINES = "def target():\n" + "    value = 1\n" * 9


@pytest.mark.parametrize(("line", "now", "copies", "reported"), [
    ("5-9", "def target():\n    value = 1\n    return value\n", 100, "'target' can no longer hold 5-9"),
    ("1-10", "def another():\n    pass\n", 100, "anchor 'target' no longer exists"),
    # The document gained a citation, so none pairs with the baseline, and the anchor grew by a line.
    ("2-4", _TEN_LINES + "    return value\n", 101, "this citation has no baseline pair, so 2-4 was left alone"),
], ids=["cut", "anchor-gone", "unpaired"])
def test_the_write_reports_a_range_it_cannot_carry_over_and_writes_nothing(
        tmp_path, monkeypatch, capsys, line, now, copies, reported):
    repin = _repin_tool()
    trust = tmp_path / "docs" / "TRUST.md"
    source = tmp_path / "src" / "sample.py"
    trust.parent.mkdir()
    source.parent.mkdir()
    start, end = line.split("-")
    citation = f'[`sample.py:{line}`](../src/sample.py#L{start}-L{end} "anchor:target")\n'
    # This one could be carried over, and is not written either.
    moved, other = "def moved():\n    return 1\n", '[`moved.py:1-2`](../src/moved.py#L1-L2 "anchor:moved")\n'
    trust.write_text(citation * copies + other)
    source.write_text(now)
    (source.parent / "moved.py").write_text("\n" + moved)
    monkeypatch.setattr(repin, "TRUST", trust)
    monkeypatch.setattr(repin, "baseline_source", lambda _base, relative: {
        "../docs/TRUST.md": citation * 100 + other, "../src/sample.py": _TEN_LINES,
        "../src/moved.py": moved}.get(relative))

    assert repin.repin("baseline", check=False) == 1
    said = capsys.readouterr()
    assert reported in said.err and "moved: 1-2 -> 2-3" in said.out
    assert trust.read_text() == citation * copies + other


def test_citation_ranges_group_by_file_and_anchor_in_document_order():
    """The baseline document is the source of coordinates, so its groups pair
    with the working copy's by position."""
    repin = _repin_tool()
    document = (
        '[`a.py:1-2`](../src/dgx_monarch/a.py#L1-L2 "anchor:one")\n'
        '[`b.py:5-6`](../src/dgx_monarch/b.py#L5-L6 "anchor:two")\n'
        '[`a.py:3-4`](../src/dgx_monarch/a.py#L3-L4 "anchor:one")\n'
    )

    grouped = repin.citation_ranges(document)

    assert grouped[("../src/dgx_monarch/a.py", "one")] == [(1, 2), (3, 4)]
    assert grouped[("../src/dgx_monarch/b.py", "two")] == [(5, 6)]


def test_baseline_follows_main_or_master_without_remote(tmp_path, monkeypatch):
    repin = _repin_tool()
    monkeypatch.setattr(repin, "REPO", tmp_path)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()
    git("init", "-b", "main")
    git("-c", "user.name=Test", "-c", "user.email=test@example.test",
        "commit", "--allow-empty", "-m", "base")
    base = git("rev-parse", "HEAD")
    git("checkout", "-b", "feature")
    git("-c", "user.name=Test", "-c", "user.email=test@example.test",
        "commit", "--allow-empty", "-m", "feature")
    assert repin.merge_base() == base
    git("branch", "-m", "main", "master")
    assert repin.merge_base() == base
    assert repin.merge_base("HEAD") == git("rev-parse", "HEAD")
    git("branch", "-D", "master")
    assert repin.merge_base() == git("rev-parse", "HEAD")


def test_baseline_remote_head_resolves_ambiguous_local_branches(tmp_path, monkeypatch):
    repin = _repin_tool()
    monkeypatch.setattr(repin, "REPO", tmp_path)
    def git(*args):
        return subprocess.check_output(["git", "-C", str(tmp_path), *args], text=True).strip()
    git("init", "-b", "main")
    git("-c", "user.name=Test", "-c", "user.email=test@example.test",
        "commit", "--allow-empty", "-m", "base")
    base = git("rev-parse", "HEAD")
    git("branch", "master")
    with pytest.raises(SystemExit, match="pass --base"):
        repin.merge_base()
    git("update-ref", "refs/remotes/origin/main", base)
    git("symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
    assert repin.merge_base() == base
