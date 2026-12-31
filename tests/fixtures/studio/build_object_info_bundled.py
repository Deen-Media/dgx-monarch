"""Build object_info_bundled.json from a recorded driver /object_info response.

Usage::

    python tests/fixtures/studio/build_object_info_bundled.py RECORDING.json

The fixture keeps only the node classes the bundled Studio workflows use, keeps
only the fields Studio reads, drops tooltips and descriptions, and cuts every
file-list choice down to the names those workflows reference. A list left with
no name gets one neutral placeholder. Choices that are not file names, such as
sampler names, stay whole. Every referenced name must be in the recording,
except the example names in NOT_IN_RECORDING, which the recording rig had not
installed; the build adds those and stops on any other missing name.

It also writes stock_text_classes.json: every stock ComfyUI class in the
recording with a text input and a text or conditioning output, with its text
inputs. Studio's text-through rule must hold a row for each.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO / "src/dgx_monarch/studio/data/workflows.json"
OUTPUT = Path(__file__).with_name("object_info_bundled.json")
STOCK_OUTPUT = Path(__file__).with_name("stock_text_classes.json")
FILE_SUFFIX = re.compile(r"\.(safetensors|gguf|sft|ckpt|pt|pth|bin|onnx|png|jpe?g|webp|gif|mp4|webm|mov|mkv"
                         r"|wav|flac|mp3|ogg|opus|json|yaml|txt|glb)$", re.IGNORECASE)
KEEP = ("input", "input_order", "output", "output_is_list", "output_name", "output_node", "name", "python_module")
VIRTUAL = {"Note", "MarkdownNote", "PrimitiveNode", "Reroute"}
# Example names that public bundled workflows ship and the recording rig lacked.
NOT_IN_RECORDING = {
    "DGXMonarchLoraLoader": {"your_first_lora.safetensors", "your_second_lora.safetensors"},
}


def _nodes(graph: dict[str, Any]) -> list[dict[str, Any]]:
    found = list(graph.get("nodes", []))
    for subgraph in graph.get("definitions", {}).get("subgraphs", []):
        found.extend(_nodes(subgraph))
    return found


def referenced(workflows: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Return, per node class, every string widget value the bundled workflows set."""
    names: dict[str, set[str]] = {}
    for row in workflows:
        for node in _nodes(row["workflow"]):
            values = node.get("widgets_values") or []
            values = values.values() if isinstance(values, dict) else values
            names.setdefault(node["type"], set()).update(value for value in values if isinstance(value, str))
    return names


# Any short extension or a slash marks a file name. In a list that holds file names, every such
# choice no workflow references goes, so a recorded file of a type FILE_SUFFIX lacks, such as a
# .tif image or a .m4a sound, cannot carry a private name into the fixture. A list in which every
# choice ends so, with a letter in the ending (a number such as 1.5 has none), is one of files too.
LOOKS_LIKE_FILE = re.compile(r"\.[A-Za-z0-9]{1,5}$")


def _file_like(choice: Any) -> bool:
    return isinstance(choice, str) and (FILE_SUFFIX.search(choice) is not None or "/" in choice)


def _looks_like_file(choice: Any) -> bool:
    return _file_like(choice) or (isinstance(choice, str) and LOOKS_LIKE_FILE.search(choice) is not None)


def _holds_files(choices: list[Any]) -> bool:
    """Whether a choice list names files: one choice is surely a file, or all of them read as one."""
    return any(_file_like(choice) for choice in choices) or (bool(choices) and all(
        isinstance(choice, str) and (ending := LOOKS_LIKE_FILE.search(choice)) is not None
        and not ending.group(0)[1:].isdigit() for choice in choices))


def _is_upload_spec(options: dict[str, Any]) -> bool:
    """True when ComfyUI marks an input as a file upload selector regardless of choice suffixes."""
    return any(isinstance(key, str) and key.endswith("_upload") and bool(val) for key, val in options.items())


def _trim_choices(choices: list[Any], names: set[str], added: set[str], *, is_upload: bool = False) -> list[Any]:
    if not is_upload and not _holds_files(choices):
        return choices
    if is_upload:
        kept = [choice for choice in choices if choice in names]
    else:
        kept = [choice for choice in choices if not _looks_like_file(choice) or choice in names]
    kept.extend(sorted(added - set(kept)))
    if not kept or (not is_upload and not any(_file_like(choice) for choice in kept)):
        match = next(
            (FILE_SUFFIX.search(choice) for choice in choices if isinstance(choice, str) and FILE_SUFFIX.search(choice)),
            None,
        )
        suffix = match.group(0) if match is not None else ".bin"
        kept.append("placeholder" + suffix)
    return kept


def _file_lists(spec: Any) -> list[tuple[list[Any], bool]]:
    """Every file or upload choice list in one input spec, paired with whether it is an upload field."""
    found: list[tuple[list[Any], bool]] = []
    if not isinstance(spec, list) or not spec:
        return found
    options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    is_upload = _is_upload_spec(options)
    if isinstance(spec[0], list):
        found.append((spec[0], is_upload))
    if spec[0] == "COMBO" and isinstance(options.get("options"), list):
        found.append((options["options"], is_upload))
    if spec[0] == "COMFY_DYNAMICCOMBO_V3":
        for row in options.get("options", []):
            for group in (row.get("inputs") or {}).values():
                for child in (group or {}).values():
                    found.extend(_file_lists(child))
    elif spec[0] in ("COMFY_AUTOGROW_V3", "COMFY_DYNAMICGROUP_V3"):
        tpl = options.get("template") or {}
        if spec[0] == "COMFY_AUTOGROW_V3":
            tpl = tpl.get("input") or {}
        for group in ("required", "optional"):
            for child in (tpl.get(group) or {}).values():
                found.extend(_file_lists(child))
    return [(choices, upload) for choices, upload in found if upload or _holds_files(choices)]


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip(item) for key, item in value.items() if key not in {"tooltip", "description"}}
    if isinstance(value, list):
        return [_strip(item) for item in value]
    return value


def _validate_defaults(kind: str, spec: Any) -> None:
    """Recursively verify every top-level and nested choice default still resides in its trimmed choice list."""
    if not isinstance(spec, list) or not spec:
        return
    options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if isinstance(spec[0], list):
        pool = spec[0]
    elif spec[0] == "COMFY_DYNAMICCOMBO_V3" and isinstance(options.get("options"), list):
        pool = [row["key"] for row in options["options"] if isinstance(row, dict) and "key" in row]
    elif spec[0] == "COMBO" and isinstance(options.get("options"), list):
        pool = options["options"]
    elif spec[0] != "COMFY_AUTOGROW_V3" and isinstance(options.get("options"), list):
        pool = options["options"]
    else:
        pool = None
    if isinstance(pool, list) and "default" in options and options["default"] not in pool:
        raise SystemExit(f"{kind}: a default left its trimmed choice list")
    if spec[0] == "COMFY_DYNAMICCOMBO_V3":
        for row in options.get("options", []):
            for group in (row.get("inputs") or {}).values():
                for child in (group or {}).values():
                    _validate_defaults(kind, child)
    elif spec[0] in ("COMFY_AUTOGROW_V3", "COMFY_DYNAMICGROUP_V3"):
        tpl = options.get("template") or {}
        if spec[0] == "COMFY_AUTOGROW_V3":
            tpl = tpl.get("input") or {}
        for group in ("required", "optional"):
            for child in (tpl.get(group) or {}).values():
                _validate_defaults(kind, child)


def build(recording: dict[str, Any], workflows: list[dict[str, Any]]) -> dict[str, Any]:
    refs = referenced(workflows)
    missing_classes = sorted(kind for kind in refs if kind not in VIRTUAL and kind not in recording)
    if missing_classes:
        raise SystemExit(f"recording lacks node classes: {missing_classes}")
    fixture = {}
    for kind in sorted(set(refs) - VIRTUAL):
        row = copy.deepcopy({key: recording[kind][key] for key in KEEP if key in recording[kind]})
        names = refs[kind]
        lists = [item for group in ("required", "optional")
                 for spec in row["input"].get(group, {}).values() for item in _file_lists(spec)]
        recorded = {choice for choices, _upload in lists for choice in choices}
        wanted = {name for name in names if FILE_SUFFIX.search(name)}
        absent = wanted - recorded
        if absent - NOT_IN_RECORDING.get(kind, set()):
            raise SystemExit(f"{kind}: referenced names missing from the recording: {sorted(absent)}")
        if NOT_IN_RECORDING.get(kind, set()) & recorded:
            raise SystemExit(f"{kind}: NOT_IN_RECORDING names are in the recording; remove them from the list")
        if absent and len(lists) != 1:
            raise SystemExit(f"{kind}: cannot tell which file list takes {sorted(absent)}")
        for choices, is_upload in lists:
            choices[:] = _trim_choices(choices, names, absent, is_upload=is_upload)
        fixture[kind] = _strip(row)
        for group in ("required", "optional"):
            for spec in fixture[kind]["input"].get(group, {}).values():
                _validate_defaults(kind, spec)
    return fixture


STOCK_MODULES = re.compile(r"^(nodes|comfy_extras\..+|comfy_api_nodes\..+)$")


def _text_inputs(spec: dict[str, Any], prefix: str = "") -> dict[str, bool]:
    """Each text input's name, with whether its box is multi-line, dynamic option inputs included.

    An option input is named after its parent, as `model.prompt`; a group that grows is named by
    its parent and a dot, as `values.`.
    """
    found: dict[str, bool] = {}

    def add(name: str, wide: bool) -> None:
        found[name] = found.get(name, False) or wide

    for group in ("required", "optional"):
        for name, row in (spec.get(group) or {}).items():
            if not isinstance(row, list) or not row:
                continue
            options = row[1] if len(row) > 1 and isinstance(row[1], dict) else {}
            if row[0] == "STRING":
                add(prefix + name, bool(options.get("multiline")))
            elif row[0] == "COMFY_DYNAMICCOMBO_V3":
                for option in options.get("options", []):
                    for child, wide in _text_inputs(option.get("inputs") or {}, f"{prefix}{name}.").items():
                        add(child, wide)
            elif row[0] == "COMFY_AUTOGROW_V3":
                grown = _text_inputs((options.get("template") or {}).get("input") or {})
                if grown:
                    add(f"{prefix}{name}.", any(grown.values()))
    return found


def stock_text_classes(recording: dict[str, Any]) -> dict[str, dict[str, bool]]:
    """Every stock class with a text input and a text or conditioning output, with those inputs.

    Studio's text-through rule (studio/src/textThrough.ts) must hold a row for each of them.
    """
    classes = {}
    for kind, row in sorted(recording.items()):
        outputs = {kind for kind in row.get("output") or [] if isinstance(kind, str)}
        if not STOCK_MODULES.match(str(row.get("python_module", ""))) or not outputs & {"STRING", "CONDITIONING"}:
            continue
        texts = _text_inputs(row.get("input") or {})
        if texts:
            classes[kind] = dict(sorted(texts.items()))
    return classes


def write_stock_text_classes(classes: dict[str, dict[str, bool]], path: Path) -> None:
    """Write the list one class to a line, so a new recording's change reads as a short diff."""
    lines = [f"  {json.dumps(kind)}: {json.dumps(inputs)}" for kind, inputs in classes.items()]
    about = ("Every stock ComfyUI class with a text input and a text or conditioning output, in the ComfyUI "
             "versions that README.md names: each text input, true when its box is multi-line. "
             "build_object_info_bundled.py writes it, and Studio's text-through rule needs a row for each class.")
    path.write_text("{\n" + f' "about": {json.dumps(about)},\n "classes": {{\n' + ",\n".join(lines) + "\n }\n}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", type=Path, help="a saved /object_info JSON response")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--stock-out", type=Path, default=STOCK_OUTPUT)
    args = parser.parse_args(argv)
    workflows = json.loads(WORKFLOWS.read_text())["workflows"]
    recording = json.loads(args.recording.read_text())
    fixture = build(recording, workflows)
    args.out.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {len(fixture)} node classes to {args.out.name}")
    classes = stock_text_classes(recording)
    write_stock_text_classes(classes, args.stock_out)
    print(f"wrote {len(classes)} stock text classes to {args.stock_out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
