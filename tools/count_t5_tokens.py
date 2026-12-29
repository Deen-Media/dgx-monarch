#!/usr/bin/env python3
"""Count the T5 tokens a Chroma prompt sends to the model.

Ulysses pads odd text lengths and excludes those pad rows from attention
(since 2026-09-03). Ring and hybrid lack that full-sequence exclusion point;
padding requires the ring_pad waiver. Shipped prompts remain even.

ComfyUI's PixArtTokenizer uses no start token, no maximum-length padding,
and a minimum length of one. For plain text, its count is the tokenizer's
length including one end token. Weighted text and embeddings are tokenized
in separate segments; this script refuses them rather than reporting an
incorrect count. A text input that takes its prompt from a link is read from
the end of its string primitive chain. A file that cannot be read, a workflow
with no prompt at all and a text encoder inside a subgraph, whose text this
script does not follow, give exit 2.

Requires ``tokenizers`` and ComfyUI's ``comfy/text_encoders/t5_tokenizer/
tokenizer.json``. Set --tokenizer or COMFYUI_DIR (default ~/ComfyUI).

    python tools/count_t5_tokens.py                    # Chroma workflows
    python tools/count_t5_tokens.py example_workflows/dgx-monarch-chroma-t2i.json
    python tools/count_t5_tokens.py --text "a prompt"
    python tools/count_t5_tokens.py --require-even     # exit 1 on odd counts
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# The graphs whose prompts must count even. Radiance is in the set because
# ChromaRadiance subclasses Chroma and runs the same adapter
# (src/dgx_monarch/adapters/flux_family.py), so its text stream takes the same
# pad and the same row exclusion.
CHROMA_TEMPLATES = (
    REPO / "example_workflows" / "dgx-monarch-chroma-t2i.json",
    REPO / "example_workflows" / "dgx-monarch-radiance-t2i.json",
    REPO / "tests" / "fixtures" / "workflows" / "generated" / "dgx-monarch-test-chroma-even.json",
    REPO / "tests" / "fixtures" / "workflows" / "generated" / "dgx-monarch-test-chroma-lora.json",
)

TOKENIZER_SUFFIX = Path("comfy") / "text_encoders" / "t5_tokenizer" / "tokenizer.json"

# Comfy segments a prompt at weight parentheses and at `embedding:`; brackets
# split nothing in comfy, and the counter refuses them anyway.
_SEGMENTING = ("(", ")", "[", "]", "embedding:")

# The shipped positive before 2026-09-02, kept as a fixed anchor: the uly2
# divisibility refusal of that prompt named 101 tokens, so a tokenizer that
# counts it otherwise is not the one comfy loads.
CALIBRATION_TEXT = (
    "This is a nature documentary close-up photograph of the right side of "
    "the face of a tiger. The photograph is centered on it's highly detailed "
    "and speckled eye surrounded by intricately detailed fur. Overlaid at the "
    "center of the image is a title text that says \"CHROMA1-HD\" in a large "
    "white 3D letters. Amateur photography. Unfiltered. Real life. Natural "
    "light. Subtle shadows. "
)
CALIBRATION_COUNT = 101


def tokenizer_path(explicit: str | None = None) -> Path:
    """Where the T5 tokenizer file is, by argument, env var, or convention."""
    if explicit:
        return Path(os.path.expanduser(explicit))  # Path.expanduser raises for a ~name that no account has
    comfy = os.environ.get("COMFYUI_DIR", os.path.expanduser("~/ComfyUI"))
    return Path(os.path.expanduser(comfy)) / TOKENIZER_SUFFIX


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


def count_tokens(text: str, tokenizer) -> int:
    """The stream length comfy hands chroma for ``text``.

    ``tokenizer`` is anything with the ``tokenizers`` encode contract: an
    ``encode(text)`` returning an object whose ``ids`` is the token list with
    the end token on it.
    """
    for marker in _SEGMENTING:
        if marker in text:
            raise ValueError(
                f"prompt carries {marker!r}; this counter reads only prompts with no parentheses, "
                "brackets or embedding:name references, since comfy tokenizes such a prompt as one segment"
            )
    return len(tokenizer.encode(text).ids)


def calibrate(tokenizer) -> None:
    """Refuse to report counts from a tokenizer that misses the known one."""
    got = count_tokens(CALIBRATION_TEXT, tokenizer)
    if got != CALIBRATION_COUNT:
        raise RuntimeError(
            f"tokenizer counts the calibration prompt at {got}, not "
            f"{CALIBRATION_COUNT}; it is not the one comfy loads for chroma"
        )


# Nodes whose one widget is the text they send down a link.
_TEXT_SOURCES = frozenset({"PrimitiveNode", "PrimitiveString", "PrimitiveStringMultiline"})


def _index(records: list, kind: str) -> dict:
    """Keep ambiguous ids distinct from usable nodes and links."""
    if not isinstance(records, list):
        raise ValueError(f"invalid {kind} list in workflow")
    result = {}
    for record in records:
        if kind == "link" and isinstance(record, list):
            fields = ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type")
            record = dict(zip(fields, record, strict=False))
        if not isinstance(record, dict) or type(record.get("id")) not in (str, int):
            raise ValueError(f"invalid {kind} id in workflow")
        key = record["id"]
        result[key] = record if key not in result else None
    return result


def _prompt(node: dict, nodes: dict, links: dict) -> str:
    """Follow text, then value inputs. Only the final unlinked widget supplies text."""
    here = node["id"]
    seen = set()
    while True:
        current = node["id"]
        if current in seen:
            raise ValueError(f"node {here}: cycle in prompt links at node {current}")
        seen.add(current)
        if nodes[current] is None:
            raise ValueError(f"node {here}: duplicate node {current}")
        direct = current == here
        field = "text" if direct else "value"
        inputs = node.get("inputs", [])
        if not isinstance(inputs, list) or any(not isinstance(slot, dict) for slot in inputs):
            raise ValueError(f"node {here}: unreadable inputs on node {current}")
        slots = [i for i, slot in enumerate(inputs) if slot.get("name") == field]
        if len(slots) > 1 or (not direct and any(
                slot.get("link") is not None and slot.get("name") != field for slot in inputs)):
            raise ValueError(f"node {here}: ambiguous {field} input on node {current}")
        link_id = inputs[slots[0]].get("link") if slots else None
        if link_id is None:
            values = node.get("widgets_values")
            if isinstance(values, list) and values and isinstance(values[0], str):
                return values[0]
            if direct:
                raise ValueError(f"node {here}: no prompt found in this CLIPTextEncode node")
            raise ValueError(f"node {here}: node {current} has no text widget")
        link = links.get(link_id) if type(link_id) in (str, int) else None
        if (not link or type(link.get("target_id")) is not type(current) or link["target_id"] != current
                or type(link.get("target_slot")) is not int or link["target_slot"] != slots[0]
                or type(link.get("origin_slot")) is not int or link["origin_slot"] != 0
                or link.get("type") != "STRING"):
            raise ValueError(f"node {here}: missing, duplicate or invalid prompt link {link_id}")
        origin = link.get("origin_id")
        source = nodes.get(origin) if type(origin) in (str, int) else None
        if not source or not isinstance(source.get("type"), str) or source["type"] not in _TEXT_SOURCES:
            raise ValueError(f"node {here}: cannot read prompt from node {origin} via link {link_id}; "
                             "count that text with --text")
        node = source


def prompts_in(path: Path) -> list[tuple[str, str]]:
    """Every text a CLIPTextEncode sends in a UI-format workflow: the one a
    link supplies where its text input is linked, else the one typed in it."""
    with open(path, encoding="utf-8") as fh:
        document = json.load(fh)
    if not isinstance(document, dict) or "nodes" not in document:
        raise ValueError(f"{path.name}: missing workflow nodes")
    nodes = _index(document["nodes"], "node")
    links = _index(document.get("links") or [], "link")
    found = []
    for node in document["nodes"]:
        if node.get("type") != "CLIPTextEncode":
            continue
        found.append((str(node["id"]), _prompt(node, nodes, links)))
    definitions = document.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    for subgraph in subgraphs or []:
        for node in subgraph.get("nodes") or []:
            if node.get("type") == "CLIPTextEncode":
                raise ValueError(f"{path.name}: node {node.get('id')} in the subgraph {subgraph.get('name')!r} encodes "
                                 "a prompt that this script does not follow; count that text with --text")
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workflow", nargs="*",
                        help="UI-format workflow JSON (default: the chroma set, unless --text is given)")
    parser.add_argument("--text", action="append", default=[],
                        help="count this text (repeatable); it replaces the default chroma set")
    parser.add_argument("--tokenizer", help="path to the T5 tokenizer.json (default: under COMFYUI_DIR or ~/ComfyUI)")
    parser.add_argument("--require-even", action="store_true",
                        help="exit 1 when any prompt counts odd")
    args = parser.parse_args(argv)

    path = tokenizer_path(args.tokenizer)
    if not path.is_file():
        print(f"no tokenizer at {path}; pass --tokenizer or set COMFYUI_DIR",
              file=sys.stderr)
        return 2
    try:
        tokenizer = load_tokenizer(path)
    except ImportError:
        print("the tokenizers package is not installed", file=sys.stderr)
        return 2
    except Exception as bad:  # the library raises a bare Exception for a file it cannot load
        print(f"{path} is no tokenizer this script can load: {bad}", file=sys.stderr)
        return 2
    try:
        calibrate(tokenizer)
    except RuntimeError as bad:
        print(bad, file=sys.stderr)
        return 2

    files = [Path(name) for name in args.workflow]
    if not files and not args.text:
        files = list(CHROMA_TEMPLATES)

    odd = 0
    try:
        for text in args.text:
            count = count_tokens(text, tokenizer)
            odd += count % 2
            print(f"{count:>5}  {'even' if count % 2 == 0 else 'ODD '}  {text[:60]!r}")
        for workflow in files:
            print(workflow.name)
            try:
                prompts = prompts_in(workflow)
            except ValueError as bad:  # the JSON reader's own words name no file
                raise ValueError(f"{workflow}: {bad}") from bad
            if not prompts:
                # Counting nothing is not "every prompt is even".
                raise ValueError(f"{workflow.name}: no prompt found in a CLIPTextEncode node")
            for node_id, text in prompts:
                count = count_tokens(text, tokenizer)
                odd += count % 2
                print(f"  node {node_id:>3}  {count:>5}  "
                      f"{'even' if count % 2 == 0 else 'ODD '}  {text[:50]!r}")
    except (OSError, ValueError) as split:
        print(split, file=sys.stderr)
        return 2
    if odd and args.require_even:
        print(f"{odd} prompt(s) count odd", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
