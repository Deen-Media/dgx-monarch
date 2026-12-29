"""Update docs/TRUST.md citation ranges after source lines move.

``--check`` validates Python citations against the current tree: each needs an
``anchor:<name>`` title, matching displayed and linked ranges, and a range
inside the named definition, class, or module-level assignment. Any other
inline link that opens with ``](../`` and names a place in a Python file is
reported, not passed over. A link by URL, one that opens with ``./``, a target
in angle brackets and a reference link are not read.

Rewrite mode pairs current and baseline citations by file, anchor, and order
when group sizes match. It preserves each range's inset from both ends of the
anchor. Whole-anchor citations remain whole; narrower ranges grow or shrink
with the anchor. Paired ranges edited since the baseline are left unchanged.
Where a file defines the name more than once, the class or function around it
tells the definitions apart.

Unpaired ranges remain unchanged while inside their anchor and are reported
if the anchor moved, or if the baseline has the name but not in the same
place. An unpaired range outside its anchor is relocated using
its current coordinates as the baseline. Any problem, including a range the
new anchor cannot hold and a definition the baseline does not have in the same
place, prevents the write.

    python tools/repin_trust_citations.py --check
    python tools/repin_trust_citations.py --base <rev>

The default baseline is the merge base with the locally known default branch.
Without a remote HEAD, a sole local main or master branch is used; otherwise
pass --base to select a baseline. A checkout with neither uses HEAD.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parents[1]
TRUST = REPO / "docs" / "TRUST.md"

PYTHON_LINK = re.compile(
    r"\[(?P<label>[^]]+)\]\("
    r"(?P<relative>\.\./(?:src|tests)/[^)#]+\.py)"
    r"#L(?P<start>\d+)-L(?P<end>\d+)"
    r'(?: "anchor:(?P<anchor>[A-Za-z_][A-Za-z0-9_]*)")?'
    r"\)"
)
# Any inline link through "../" to a place in a Python file, whatever the form behind the "#".
PYTHON_PLACE_LINK = re.compile(r"\]\((?P<target>\.\./[^)#\s]+\.py#[^)]*)\)")
PYTHON_LABEL = re.compile(r"`[^`]+\.py:(?P<start>\d+)-(?P<end>\d+)`")
CITATION = re.compile(
    r"\[`(?P<label_file>[^`]+\.py):(?P<label_start>\d+)-(?P<label_end>\d+)`\]\("
    r"(?P<relative>\.\./(?:src|tests)/[^)#]+\.py)"
    r"#L(?P<start>\d+)-L(?P<end>\d+)"
    r' "anchor:(?P<anchor>[A-Za-z_][A-Za-z0-9_]*)"\)'
)


def live_citation_problems(text: str) -> list[str]:
    """Return every TRUST citation contract violation, read against the current tree."""
    citations = list(PYTHON_LINK.finditer(text))
    problems: list[str] = []
    if len(citations) < 100:
        problems.append(f"TRUST.md has only {len(citations)} Python citations (expected at least 100)")
    read = {match.end() for match in citations}
    for link in PYTHON_PLACE_LINK.finditer(text):
        if link.end() not in read:
            problems.append(
                f"{link.group('target')}: this link has another form than "
                '../src/FILE.py#L1-L2 "anchor:name", so nothing holds it to its lines')
    parsed: dict[Path, tuple[int, list[tuple[str, int, int]]]] = {}
    for match in citations:
        relative = match.group("relative")
        start, end = int(match.group("start")), int(match.group("end"))
        anchor = match.group("anchor")
        displayed = PYTHON_LABEL.fullmatch(match.group("label"))
        if anchor is None:
            problems.append(f"{relative}#L{start}-L{end}: citation needs an anchor title")
            continue
        if displayed is None:
            problems.append(f"{relative}#L{start}-L{end}: displayed label needs its line range")
        elif (int(displayed.group("start")), int(displayed.group("end"))) != (start, end):
            problems.append(f"{relative}#L{start}-L{end}: displayed range does not match href")
        path = (TRUST.parent / relative).resolve()
        if not path.is_file():
            problems.append(f"{relative}: cited file does not exist")
            continue
        if path not in parsed:
            source = path.read_text()
            parsed[path] = (len(source.splitlines()), named_spans(source))
        line_count, spans = parsed[path]
        if not 1 <= start <= end <= line_count:
            problems.append(f"{relative}#L{start}-L{end}: range exceeds 1-{line_count}")
        elif not range_within_named_span(spans, anchor, start, end):
            problems.append(
                f"{relative}#L{start}-L{end}: named anchor {anchor!r} does not contain the cited range")
    return problems


class Definition(NamedTuple):
    name: str
    place: str  # the name with the classes and functions around it, as in "A.g"
    start: int
    end: int

    @property
    def span(self) -> tuple[int, int]:
        return self.start, self.end

    def holds(self, start: int, end: int) -> bool:
        return self.start <= start <= end <= self.end


def definitions(source: str) -> list[Definition]:
    """The defs and classes at any depth, and the module's own assignments, in file order."""
    found: list[Definition] = []

    def visit(node: ast.AST, around: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = min([child.lineno, *(decorator.lineno for decorator in child.decorator_list)])
                place = f"{around}{child.name}"
                found.append(Definition(child.name, place, start, child.end_lineno or child.lineno))
                visit(child, f"{place}.")
            else:
                visit(child, around)

    tree = ast.parse(source)
    visit(tree, "")
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                found.append(Definition(target.id, target.id, node.lineno, node.end_lineno or node.lineno))
    return sorted(found, key=lambda item: item.start)


def named_spans(source: str) -> list[tuple[str, int, int]]:
    """Return (name, start, end) spans for defs, classes and module assignments."""
    return [(item.name, item.start, item.end) for item in definitions(source)]


def range_within_named_span(
    spans: list[tuple[str, int, int]], anchor: str, start: int, end: int
) -> bool:
    return any(name == anchor and low <= start <= end <= high
               for name, low, high in spans)


def baseline_source(rev: str, relative: str) -> str | None:
    path = relative.replace("../", "", 1)
    result = subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )
    return result.stdout if result.returncode == 0 else None


def holder(found: list[Definition], anchor: str, start: int, end: int) -> Definition | None:
    """The innermost definition of ``anchor`` that holds the range."""
    holding = [item for item in found if item.name == anchor and item.holds(start, end)]
    return min(holding, key=lambda item: item.end - item.start, default=None)


def counterpart(item: Definition, own: list[Definition], other: list[Definition]) -> Definition | None:
    """The same definition in the other version of the file, or None where that cannot be told.

    Its place names it. A place can hold several, such as a property and its
    setter: they pair in file order while both versions have as many.
    """
    here = [found for found in own if found.place == item.place]
    there = [found for found in other if found.place == item.place]
    return there[here.index(item)] if len(here) == len(there) else None


def citation_ranges(text: str) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Every citation range in one TRUST.md, grouped by file and anchor in document order."""
    grouped: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for match in CITATION.finditer(text):
        key = (match.group("relative"), match.group("anchor"))
        grouped.setdefault(key, []).append(
            (int(match.group("start")), int(match.group("end"))))
    return grouped


def remapped(source: tuple[int, int], old_span: tuple[int, int],
             new_span: tuple[int, int]) -> tuple[tuple[int, int], bool]:
    """Where a baseline range lands in the current anchor, and whether it was cut.

    A range equal to its whole baseline span means "this definition", so it
    becomes the whole current span.
    Any narrower range keeps both insets: the lines it left at the top of the
    span, and the lines it left at the bottom. Keeping only the top inset leaves
    a range that crosses an inserted line one line short (seen 2026-09-09), and
    moves a range one line early when the line lands inside the span above it.
    Both insets err in a way the result cannot show: each line inserted inside
    the span but outside the range widens the range by one line, and each such
    line deleted drops one cited line. Nothing reports that drop unless the
    range would hold no line, in which case a clamp moves an end.

    The second value says a clamp moved an end. The caller reports that range
    and does not write it: only an author can say what an anchor that can no
    longer hold the range should cite.
    """
    start, end = source
    if (start, end) == old_span:
        return new_span, False
    wanted_start = new_span[0] + (start - old_span[0])
    wanted_end = new_span[1] - (old_span[1] - end)
    new_start = min(max(wanted_start, new_span[0]), new_span[1])
    new_end = min(max(wanted_end, new_start), new_span[1])
    return (new_start, new_end), (new_start, new_end) != (wanted_start, wanted_end)


def default_branch() -> str:
    remote = subprocess.run(
        ["git", "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )
    if remote.returncode == 0:
        ref = remote.stdout.strip()
        exists = subprocess.run(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
            cwd=REPO, capture_output=True, text=True, check=False,
        )
        if exists.returncode == 0:
            return ref
    branches = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname)", "refs/heads/main", "refs/heads/master"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )
    refs = [ref for ref in branches.stdout.splitlines() if ref in {"refs/heads/main", "refs/heads/master"}]
    if len(refs) > 1:
        raise SystemExit("both main and master exist without a known remote default; pass --base")
    return refs[0] if refs else "HEAD"


def merge_base(rev: str | None = None) -> str:
    result = subprocess.run(
        ["git", "merge-base", "HEAD", rev or default_branch()],
        cwd=REPO, capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() or "HEAD"


def known_revision(rev: str) -> str:
    """``rev``, once git resolves it to a commit here. A revision it does not know would read as one without files."""
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "--end-of-options", f"{rev}^{{commit}}"],
        cwd=REPO, capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"--base {rev}: this clone has no such commit; fetch it or name another. Nothing was changed.")
    return rev


def repin(base: str, check: bool) -> int:
    text = TRUST.read_text()
    if check:
        # Read no baseline: a shallow CI clone can lack the merge base, and a
        # valid document must pass even when its citation count or order
        # changed while an anchor moved.
        live_problems = live_citation_problems(text)
        for line in live_problems:
            print(f"PROBLEM {line}", file=sys.stderr)
        if not live_problems:
            print("every TRUST.md citation is already pinned to its anchor")
        return 1 if live_problems else 0

    sources: dict[str, str] = {}
    baselines: dict[str, str | None] = {}
    changes: list[str] = []
    remap_problems: list[str] = []
    # Source coordinates come from the baseline's TRUST.md, which writing the
    # working copy cannot move, so a second run does not shift a shifted range
    # again. Citations of one file and anchor pair in document order, and only
    # when the group has the same size in both documents.
    baseline_doc = baseline_source(base, "../docs/TRUST.md")
    baseline_ranges = citation_ranges(baseline_doc) if baseline_doc is not None else {}
    current_ranges = citation_ranges(text)
    seen: dict[tuple[str, str], int] = {}

    def replace(match: re.Match[str]) -> str:
        relative = match.group("relative")
        anchor = match.group("anchor")
        start, end = int(match.group("start")), int(match.group("end"))
        key = (relative, anchor)
        index = seen.get(key, 0)
        seen[key] = index + 1
        path = (TRUST.parent / relative).resolve()
        if not path.is_file():
            remap_problems.append(f"{relative}: cited file does not exist")
            return match.group(0)
        if relative not in sources:
            sources[relative] = path.read_text()
            baselines[relative] = baseline_source(base, relative)
        paired = len(baseline_ranges.get(key, ())) == len(current_ranges.get(key, ()))
        baseline_range = (
            baseline_ranges[key][index]
            if paired and key in baseline_ranges else None
        )
        # A paired range that differs from its baseline range changed after the
        # baseline, by hand or through an earlier run: keep it. The tool rewrites
        # a paired range only while it equals its baseline range, and an unpaired
        # one only once it has left its anchor, from its current range.
        if baseline_range is not None and (start, end) != baseline_range:
            return match.group(0)
        source = baseline_range or (start, end)
        current = definitions(sources[relative])
        if not any(item.name == anchor for item in current):
            remap_problems.append(f"{relative}: anchor {anchor!r} no longer exists")
            return match.group(0)
        old_source = baselines[relative]
        previous = definitions(old_source) if old_source is not None else []
        now = holder(current, anchor, start, end)
        if now is not None and (not paired or not any(item.name == anchor for item in previous)):
            # No baseline range pairs with this citation (its group changed size,
            # or the baseline has no TRUST.md), or the baseline's file lacks the
            # name. It still sits inside its anchor, so keep it as written, and
            # report it if the anchor moved.
            was = counterpart(now, current, previous)
            if was is None and any(item.name == anchor for item in previous):
                remap_problems.append(
                    f"{relative}: {anchor!r} {start}-{end} has no baseline pair, and {base} does not "
                    f"have {now.place!r} in the same place, so it was left alone; check it by hand")
            if was is not None and was.span != now.span:
                remap_problems.append(
                    f"{relative}: {anchor!r} moved from {was.start}-{was.end} to "
                    f"{now.start}-{now.end} and this citation has no baseline "
                    f"pair, so {start}-{end} was left alone; check it by hand")
            return match.group(0)
        old = holder(previous, anchor, *source)
        new = counterpart(old, previous, current) if old is not None else None
        if old is None or new is None:
            # The range means nothing without the definition it was read
            # against: any guess could cite another one, or more than was meant.
            why = (f"{base} has no {anchor!r} around these lines" if old is None
                   else f"{old.place!r} no longer stands in the same place")
            remap_problems.append(
                f"{relative}: {anchor!r} {source[0]}-{source[1]} cannot be followed: {why}; set the range by hand")
            return match.group(0)
        new_span = new.span
        (new_start, new_end), clamped = remapped(source, old.span, new_span)
        if clamped:
            remap_problems.append(
                f"{relative}: {anchor!r} can no longer hold {source[0]}-{source[1]}, "
                f"which lands outside {new_span[0]}-{new_span[1]}; the range was "
                "not rewritten")
            return match.group(0)
        if (new_start, new_end) == (start, end):
            return match.group(0)
        changes.append(
            f"{relative} {anchor}: {start}-{end} -> {new_start}-{new_end}"
        )
        label_file = match.group("label_file")
        return (
            f"[`{label_file}:{new_start}-{new_end}`]"
            f"({relative}#L{new_start}-L{new_end} \"anchor:{anchor}\")"
        )

    updated = CITATION.sub(replace, text)
    live_problems = live_citation_problems(updated)
    for line in changes:
        print(f"repin {line}")
    for line in [*live_problems, *remap_problems]:
        print(f"PROBLEM {line}", file=sys.stderr)
    if changes and not check and not live_problems and not remap_problems:
        TRUST.write_text(updated)
        print(f"rewrote {len(changes)} citation(s) in {TRUST}")
    elif not changes:
        print("no TRUST.md citation was rewritten")
    return 1 if live_problems or remap_problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=None, help="baseline revision (default: merge-base with the locally known default branch)")
    parser.add_argument("--check", action="store_true",
                        help="check every Python citation in TRUST.md against this tree; change nothing")
    args = parser.parse_args()
    if args.check:
        return repin("", True)
    return repin(known_revision(args.base) if args.base else merge_base(), False)


if __name__ == "__main__":
    raise SystemExit(main())
