"""Advice to restart the Workers names the other renders first.

``dgxm restart``, ``dgxm up``, ``dgxm install-service`` and the restart in a plain
``dgxm update`` end every actor on every host, whoever started it. The scan reads
every message in the package from the AST, docstrings left out, with an f-string's
shared words filled in. A message that names one of them must say the words before
it, or stand below with the reason it needs none.
"""
from __future__ import annotations

import argparse
import ast
import re
from collections import defaultdict
from pathlib import Path

import pytest

from dgx_monarch import restart_words

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src" / "dgx_monarch"
WORDS = {name: getattr(restart_words, name) for name in ("OTHERS_FIRST", "RESTART", "START")}
# A verified update refuses while an actor runs, so it ends no render.
# "{dgxm}" is the command with its --config, as `dgxm init` prints it.
COMMAND = re.compile(r"(?:dgxm|\{dgxm\}) (?:restart|up|install-service)\b|dgxm update(?! --verify)")

# Whole files whose messages reach only a person whose own command ends, or has
# just ended, every actor.
OWN_COMMAND = {
    "cli/legacy_update.py": "printed by a plain `dgxm update` that stopped, to the person who ran it",
    "cli/pincheck.py": "printed by `dgxm up` and `dgxm restart` right before they restart every Worker",
    "cli/loop_lookup.py": "printed by the start or stop that has just told every Worker loop to end",
}
# One message each: a part of its text, and why the shared words are not in it.
NO_WORDS = {
    ("restart_pinned.py", "the loops restarted under this attached mesh"): "says what happened",
    ("cli/doctor_worker_context.py", "Plain `dgxm update` never changes a release slot"): "advises only --verify",
    ("cli/main.py", "note: dgxm update installs with --no-deps"): "says what the command does",
    ("cli/update_lock.py", "another dgxm update is already active"): "says what runs now",
    ("studio/management_update.py", "Another dgxm update holds this checkout's update lock"): "says what runs now",
    ("cli/stray_actors.py", "every other render on these Workers with them, so finish those first"): "its own words",
    ("failed_bring_up.py", "which ends the queued spawn with its loop"): "hold_parts puts _OTHERS_FIRST before it",
    ("failed_bring_up.py", "clears only a live loop the check could not name"): "hold_parts does the same",
    ("failed_bring_up.py", "though {_OTHERS_FIRST}, an unsettled spawn"): "names them in its own words",
    ("failed_bring_up.py", "once the other renders are finished or stopped"): "names them in its own words",
    ("failed_bring_up.py", "so {_OTHERS_FIRST}, an unsettled spawn"): "names them in its own words",
    ("failed_bring_up.py", "so dgxm restart is not needed for it"): "advises against it",
    ("cli/doctor.py", "`dgxm up` cannot push the package"): "says what the command cannot do",
    ("cli/lifecycle_managed.py", "so dgxm up and restart refuse it"): "says what the commands do",
    ("cli/lifecycle_units.py", "# A nohup loop from `dgxm up` would hold the bind address"): "a comment in a script",
    ("cli/sol_smoke.py", "holds that host's lifecycle lock (a `dgxm up`"): "says what may run now",
    ("restart_reattach.py", "the loops restarted under this attached mesh"): "says what happened",
    ("restart_reattach.py", "That happens when the Worker loop on that box restarted"): "says what happened",
    ("cli/legacy_init.py", "then {first}run `{dgxm} install-service` or `{dgxm} up`"): "first holds the words",
    ("cli/legacy_init.py", "next: {first}{dgxm} up && {dgxm} doctor"): "first holds the words",
    ("cli/update_end_state.py", "every Worker stopped: when every host's link names the old"): "no Worker runs",
    ("cli/update_end_state.py", "every host keeps the release it had, every Worker stopped"): "no Worker runs",
    ("cli/update_release_report.py", "every Worker is stopped: on "): "no Worker runs",
}
# The same for the documents, where the advice reads "run `dgxm restart`" or "rerun `dgxm install-service`".
NO_WORDS_IN_DOCUMENTS = {
    ("INSTALL.md", "After a hand-edited or `dgxm init` config, run `dgxm up`"):
        "the first start of a new installation, whose hosts run no Worker yet",
    ("TROUBLESHOOTING.md", "once no other ComfyUI renders on these Workers, run `dgxm up`"): "its own words",
    ("INSTALL.md", "so finish or stop the others first."): "its own words",
    ("TROUBLESHOOTING.md", "Finish or stop the other renders"): "its own words",
    ("TROUBLESHOOTING.md", "once no other ComfyUI, on any machine, renders on these Workers"): "its own words",
    ("TROUBLESHOOTING.md", "**restart worker loops together (`dgxm restart`)"): "a rule for whoever restarts, no advice to do it",
}
# Also "restart the Workers (`dgxm restart`)", but not "a Worker restart on that host (`dgxm restart`) clears", which advises nothing.
ADVICE = re.compile(
    r"(?:\b(?:re)?run `|(?<!Worker )\brestart (?:[^\s`|]+ ){1,6}\(`)dgxm (?:restart|up|install-service|update(?! --verify))\b",
    re.IGNORECASE)


def _advice_without_the_words(text: str) -> re.Match[str] | None:
    """The first place in one block of a document that advises a start before the words on other renders."""
    advice = ADVICE.search(text)
    said = advice and restart_words.OTHERS_FIRST in text[:advice.start()].replace("Finish", "finish")
    return None if said else advice


def _text(node: ast.AST, rest: list[ast.AST]) -> str | None:
    """A string expression as its reader sees it, or None. A part that is no string joins ``rest``."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name | ast.Attribute):
        return WORDS.get(ast.unparse(node).removeprefix("restart_words."))
    if isinstance(node, ast.JoinedStr):
        parts = [part.value if isinstance(part, ast.FormattedValue) else part for part in node.values]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = [node.left, node.right]
    else:
        return None
    texts = [_text(part, rest) for part in parts]
    if isinstance(node, ast.BinOp) and texts == [None, None]:
        return None
    rest += [part for part, text in zip(parts, texts, strict=True) if text is None]
    return "".join("{" + (ast.unparse(part) if isinstance(part, ast.Name) else "...") + "}" if text is None else text
                   for part, text in zip(parts, texts, strict=True))


def _messages(source: str) -> list[str]:
    tree = ast.parse(source)
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
                  and node.body and isinstance(node.body[0], ast.Expr)}
    found: list[str] = []
    left: list[ast.AST] = [tree]
    while left:
        node = left.pop()
        if id(node) in docstrings:
            continue
        text = _text(node, left)
        if text is None:
            left += ast.iter_child_nodes(node)
        else:
            found.append(text)
    return found


def _lacks_words(text: str) -> bool:
    """Whether a command stands in ``text`` with no shared words before it."""
    named = COMMAND.search(text)
    return named is not None and restart_words.OTHERS_FIRST not in text[:named.start()]


def _package_messages() -> list[tuple[str, str]]:
    return [(path.relative_to(PACKAGE_ROOT).as_posix(), text)
            for path in sorted(PACKAGE_ROOT.rglob("*.py")) for text in _messages(path.read_text())]


def test_every_message_that_advises_a_restart_names_the_other_renders_first():
    unexplained, used = [], set()
    for relative, text in _package_messages():
        if relative in OWN_COMMAND or not _lacks_words(text):
            continue
        reasons = {key for key in NO_WORDS if key[0] == relative and key[1] in text}
        used |= reasons
        if not reasons:
            unexplained.append(f"{relative}: {text}")
    assert not unexplained, "say restart_words.OTHERS_FIRST before the command: " + "; ".join(unexplained)
    assert used == set(NO_WORDS), f"rows without a message: {set(NO_WORDS) - used}"


def test_every_message_that_sends_a_render_to_single_says_how_one_gpu_runs_it():
    """On two GPUs or more `single` is data parallel, which refuses the batch of one most renders are."""
    # The two constants of skip_layer_guidance.py go into a sentence that says it.
    advice = re.compile(r"topology '?single\b|\bsingle(?: or dp)? topology|to single or dp2")
    lacking = [f"{relative}: {text[:200]}" for relative, text in _package_messages()
               if advice.search(text) and "gpus_per_host=1" not in text]
    assert not lacking, "; ".join(lacking)


def test_the_exempt_files_still_name_a_command():
    named = {relative for relative, text in _package_messages() if COMMAND.search(text)}
    assert set(OWN_COMMAND) <= named


@pytest.mark.parametrize(("source", "lacks"), [
    ('x = "run `dgxm restart`"', True),
    ('x = f"then run `dgxm " f"restart` on {host}"', True),
    ('x = "run `dgxm restart`, and finish or stop every other render on these Workers"', True),
    ('x = "run `dgxm update`"', True),
    ('x = "run `dgxm up`"', True),
    ('x = "next: dgxm up && dgxm doctor"', True),
    ('x = f"{reached}; rerun dgxm install-service."', True),
    ('x = "run `dgxm studio up`"', False),
    ('x = f"{START}, which syncs it"', False),
    ('x = f"next: {dgxm} up"', True),
    ('x = f"pin {pin}" + ("" if same else "; run `dgxm update`")', True),
    ('x = f"pin {pin}{' + "'; run `dgxm restart`' if skew else ''" + '}"', True),
    ('x = "run `dgxm update --verify`"', False),
    ('x = f"if it repeats, {RESTART}"', False),
    ('x = "if it repeats, " + RESTART + "."', False),
    ('x = f"{restart_words.OTHERS_FIRST}, then run `dgxm update`"', False),
    ('def f():\n    """Run `dgxm restart`."""', False),
])
def test_the_scan_sees_a_command_without_the_words(source, lacks):
    assert any(map(_lacks_words, _messages(source))) is lacks


def test_the_command_help_names_the_other_renders():
    """These commands typed by a person ask nothing, so their help says it."""
    from dgx_monarch.cli.arguments import build_parser

    parser = build_parser(defaultdict(lambda: lambda _args: 0))
    commands = next(action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    helps = {choice.dest: choice.help or "" for choice in commands._choices_actions}
    named = {name for name, text in helps.items() if f"first {restart_words.OTHERS_FIRST}" in text}
    assert named == {"install-service", "restart", "up", "update"}
    assert all("restarting one that already runs" in helps[name] for name in ("install-service", "up"))


def test_the_documents_name_the_other_renders_before_they_advise_a_start():
    root = PACKAGE_ROOT.parents[1]
    unexplained, used = [], set()
    for path in [root / "README.md", *sorted((root / "docs").glob("*.md"))]:
        # Each paragraph, list item and table row is read by itself.
        for block in re.split(r"\n(?=\s*(?:\n|[-*|] ?|\d+\. ))", path.read_text()):
            text = " ".join(block.split())
            advice = _advice_without_the_words(text)
            if advice is None:
                continue
            reasons = {key for key in NO_WORDS_IN_DOCUMENTS if key[0] == path.name and key[1] in text}
            used |= reasons
            if not reasons:
                unexplained.append(f"{path.name}: {text[max(0, advice.start() - 80):advice.end() + 40]}")
    assert not unexplained, "; ".join(unexplained)
    assert used == set(NO_WORDS_IN_DOCUMENTS)


@pytest.mark.parametrize(("text", "lacks"), [
    ("| `a cause` | a custom node made it | restart ComfyUI and the Workers (`dgxm restart`); if it comes back |", True),
    ("| `a cause` | a custom node made it | finish or stop every other render on these Workers, then restart "
     "ComfyUI and the Workers (`dgxm restart`) |", False),
    ("Restart the Worker service there (`dgxm restart`).", True),
    ("Rerun `dgxm install-service`.", True),
    ("| `a cause` | restart ComfyUI | the Workers (`dgxm restart`) end every render |", False),
    ("A Worker restart on that host alone (`dgxm restart`) clears a live loop.", False),
    ("Restart ComfyUI.", False),
])
def test_the_document_scan_sees_a_restart_named_in_brackets(text, lacks):
    assert (_advice_without_the_words(text) is not None) is lacks
