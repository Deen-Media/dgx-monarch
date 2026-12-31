"""Convert UI templates to API graphs and rewrite supported probe schedules.

Widget order comes from the live driver's ``/object_info`` or, offline, from
``tools/gen_templates.py``. CI compares the generator map with the frontend
schema. Multi-type inputs require ``widgetType``; see ``_draws_a_widget``. A
dynamic combo's child widgets follow it in ``widgets_values``; see
``DynamicName``.

``STEP_WIDGETS`` defines which schedules a probe can shorten and which widget
each rewrite changes.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from dgx_monarch import stock_widget_drift
from dgx_monarch.studio.widget_values import bypassed_input, saved_primitive

REPO = Path(__file__).resolve().parents[2]
CONTROL = frozenset({"fixed", "increment", "decrement", "randomize"})
# Nodes the prompt never holds: notes, a Reroute passed through, and a
# PrimitiveNode folded into the widget it feeds (_edge_source).
SKIP_TYPES = frozenset({"Note", "MarkdownNote", "Reroute", "PrimitiveNode"})
SEED_NAMES = ("seed", "noise_seed")
WIDGET_KINDS = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN"})
# The frontend draws one widget for each of these too and stores its value in
# one slot, so one read as a socket would shift every later widget. Its other
# widget types fill several slots or none, or reach the prompt changed: no
# template here holds one, and this table does not read them.
WIDGET_KINDS |= {"COLOR", "CURVE", "RANGE"}
# Comfy io types that draw a widget under a name of their own. A dynamic combo
# (COMFY_DYNAMICCOMBO_V3, comfy_api/latest/_io.py) draws a combo whose chosen
# key can reveal further inputs. The frontend stores those child widgets right
# after the combo, and the API prompt names each "<combo>.<child>"
# (DynamicName below carries them).
DYNAMIC_COMBO = "COMFY_DYNAMICCOMBO_V3"
# A dynamic group (COMFY_DYNAMICGROUP_V3) repeats a row of widgets. The frontend
# stores the number of rows and then each row's values, and the API prompt names
# each "<group>.<row>.<field>" and leaves the number out (GroupName below).
DYNAMIC_GROUP = "COMFY_DYNAMICGROUP_V3"
WIDGET_IO_TYPES = frozenset({"COMBO", DYNAMIC_COMBO, DYNAMIC_GROUP})


class DynamicName(str):
    """A dynamic combo's widget name, with the child widgets each key reveals.

    ``children`` maps an option key to the widget names that key reveals, in
    slot order and already spelled as the API prompt spells them
    (``sampling_mode.temperature``); a child that is a dynamic combo itself is
    another DynamicName. The object compares, hashes and prints as its plain
    name, so every reader of a widget list that ignores children sees the list
    it always saw. ``closed`` says the map is the whole truth: the generator's
    table lists only the keys its templates use, so a key it does not list
    stops the conversion there, where a driver's schema, which lists every
    key, reads an unknown key as revealing nothing, as ComfyUI does.
    """

    children: dict
    closed: bool

    def __new__(cls, name: str, children: dict, *, closed: bool = False) -> DynamicName:
        self = super().__new__(cls, name)
        self.children = children
        self.closed = closed
        return self

    def revealed(self, value) -> list[str]:
        """The child widgets the chosen ``value`` reveals, in slot order."""
        try:
            return list(self.children[value])
        except TypeError:   # an unhashable value names no key
            return []
        except KeyError:
            if self.closed:
                raise ValueError(
                    f"{self} is a dynamic combo and tools/gen_templates.py DYNAMIC_WIDGETS "
                    f"does not list the key {value!r}; declare its child widgets there") from None
            return []


class GroupName(str):
    """A dynamic group's name, with the fields one row of it holds.

    Its own slot stores the number of rows, which the API prompt leaves out.
    """

    fields: tuple

    def __new__(cls, name: str, fields) -> GroupName:
        self = super().__new__(cls, name)
        self.fields = tuple(fields)
        return self

    def revealed(self, value) -> list[str]:
        """The widgets of the first ``value`` rows, in slot order."""
        if type(value) is not int or value < 0:
            raise ValueError(f"{self} is a dynamic group, and its slot holds {value!r} instead of its number of rows")
        return [f"{self}.{row}.{field}" for row in range(value) for field in self.fields]


# The widget each node type keeps its step count in. A KSampler-style node
# names it `steps`. A scheduler of a family's own carries the count instead of
# the sampler, under its own first widget (Ideogram4Scheduler is
# [steps, width, height, mu, std], and alpha last since ComfyUI 0.48.0; LTXVScheduler is
# [steps, max_shift, base_shift, stretch, terminal]). The LTX pack writes the
# schedule out in full, so ManualSigmas holds a sigma list rather than a
# number and its step count is the number of intervals in it.
#
# The table decides two things at once: which graphs get a one-step probe leg
# (matrix.graph_facts) and what the probe leg rewrites (run.patch_graph). One
# table, so the two can never disagree and hand a probe leg a full schedule.
#
# The table is the only guard. A node holding its count under a name outside
# STEP_WIDGET_NAMES cannot be spotted at all, so a future scheduler calling it
# `num_steps` reads probe True and renders its full schedule under the probe
# leg. Add each such type here when it lands.
STEP_WIDGETS = {
    "DGXMonarchKSampler": "steps",
    "DGXMonarchKSamplerAdvanced": "steps",
    "DGXMonarchFleetKSampler": "steps",
    "DGXMonarchIdentityGate": "steps",
    "Ideogram4Scheduler": "steps",
    "LTXVScheduler": "steps",
    "ManualSigmas": "sigmas",
}
STEP_WIDGET_NAMES = frozenset(STEP_WIDGETS.values())
# A sampler that renders one slice of a shared schedule. A graph carrying
# these runs two stages off one step count, so the probe cuts the windows too.
STEP_WINDOW = ("start_at_step", "end_at_step")

# With one step these samplers hand the scaled starting noise back whatever the
# model answered: UniPC only corrects from the second step on, and the DPM
# solvers integrate to the last sigma above zero, which is then the first one.
# Two legs of such a probe agree however the model was split, so the probe
# samples with euler instead (tests/canary/comfy_seam_contracts.py runs all).
ONE_STEP_BLIND_SAMPLERS = frozenset({"uni_pc", "uni_pc_bh2", "dpm_fast", "dpm_adaptive"})
PROBE_SAMPLER = "euler"

WidgetNames = Callable[[str], list[str]]


def _draws_a_widget(spec) -> bool:
    """Does the frontend draw a widget for this ``/object_info`` input spec?

    The declared type answers for a plain input. A multi-type input cannot:
    comfy joins the permitted types into one comma-separated string, so
    ``LTXVEmptyLatentAudio.frame_rate`` reads ``FLOAT,INT`` since comfy
    a3572c48 and matches no single kind. Comfy sets ``widgetType`` on exactly
    the multi-type inputs that wrap a widget input (``MultiType.Input.__init__``
    in ``comfy_api/latest/_io.py``), and that is the kind the frontend draws,
    so it decides whenever the type string cannot.

    Dropping a widget here does more than lose it: the remaining names take the
    dropped one's value, so every later widget of that node is set from its
    neighbour. tests/canary/template_widget_canary.py guards both halves.
    """
    kind = spec[0] if isinstance(spec, (list, tuple)) else spec
    options = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 else None
    if isinstance(options, dict) and options.get("forceInput"):
        # A forced input is a socket, never a widget, and holds no
        # widgets_values slot: TextGenerateV2's system_prompt (Studio's
        # widget_values._is_widget reads it the same way).
        return False
    widget_type = options.get("widgetType") if isinstance(options, dict) else None
    return _is_widget_kind(kind) or _is_widget_kind(widget_type)


def _is_widget_kind(kind) -> bool:
    return isinstance(kind, list) or kind in WIDGET_IO_TYPES or kind in WIDGET_KINDS


def _schema_name(name: str, spec, taken: frozenset[str]) -> str:
    """``name``, or a DynamicName when ``spec`` is a dynamic combo that reveals widgets,
    or a GroupName when it is a dynamic group.

    ``taken`` holds the node's own top-level input names. An option's child
    that shares a name with one of them is left to it: SaveVideo declares
    ``codec`` both under each ``format`` option and as a hidden top-level
    input, the slot graphs saved before the option revealed it still fill, and
    every committed MP4 template's third value has always been read as that
    top-level ``codec``. Reading it as ``format.codec`` instead would rename an
    input of every such graph; SaveVideo's own execute takes either.
    """
    kind = spec[0] if isinstance(spec, (list, tuple)) else spec
    options = spec[1] if isinstance(spec, (list, tuple)) and len(spec) > 1 else None
    if kind == DYNAMIC_GROUP and isinstance(options, dict):
        template = options.get("template") or {}
        return GroupName(name, [field for section in ("required", "optional") for field in template.get(section) or {}])
    if kind != DYNAMIC_COMBO or not isinstance(options, dict):
        return name
    children: dict = {}
    for row in options.get("options") or ():
        key = row.get("key") if isinstance(row, dict) else None
        if isinstance(key, (list, dict)) or not isinstance(row, dict) or "key" not in row:
            continue
        revealed = row.get("inputs") if isinstance(row.get("inputs"), dict) else {}
        children[key] = [_schema_name(f"{name}.{child}", child_spec, taken)
                         for section in ("required", "optional")
                         for child, child_spec in (revealed.get(section) or {}).items()
                         if child not in taken and _draws_a_widget(child_spec)]
    return DynamicName(name, children) if any(children.values()) else name


def object_info_widget_names(inputs: dict) -> list[str]:
    """Non-connection inputs in declaration order, required then optional.

    ``inputs`` is one node's ``/object_info`` ``input`` block, which is that
    node's ``INPUT_TYPES()``. A dynamic combo whose options reveal widgets
    comes back as a DynamicName carrying them.
    """
    taken = frozenset(name for section in ("required", "optional")
                      for name in (inputs.get(section) or {}))
    return [_schema_name(name, spec, taken) for section in ("required", "optional")
            for name, spec in (inputs.get(section) or {}).items()
            if _draws_a_widget(spec)]


def driver_widget_names(driver: str) -> WidgetNames:
    """Widget order read from a live driver's ``/object_info``."""
    cache: dict[str, list[str]] = {}

    def names(node_class: str) -> list[str]:
        if node_class not in cache:
            # The sweep's one reader of a driver answer: one urllib cannot parse is a ConnectionError.
            from .driver import address, get

            info = get(address(driver, f"/object_info/{node_class}"), timeout=30)[node_class]
            cache[node_class] = object_info_widget_names(info["input"])
        return cache[node_class]

    return names


def repo_widget_names(repo: Path = REPO) -> WidgetNames:
    """Widget order read from the template generator, no driver needed.

    The tools directory is on sys.path only for the import. The generator
    installs its comfy stubs around each widget read and puts them back, so a
    caller's sys.modules and sys.path read afterwards as they did before.
    """
    tools = str(repo / "tools")
    added = tools not in sys.path
    if added:
        sys.path.insert(0, tools)
    try:
        import gen_templates
    finally:
        if added:
            sys.path.remove(tools)

    def names(node_class: str) -> list[str]:
        declared = gen_templates._widget_names(node_class)
        dynamic = gen_templates.DYNAMIC_WIDGETS.get(node_class, {})
        groups = gen_templates.DYNAMIC_GROUPS.get(node_class, {})
        return [GroupName(name, groups[name]) if name in groups else
                DynamicName(name, {key: [f"{name}.{child}" for child in children]
                                   for key, children in dynamic[name].items()}, closed=True)
                if name in dynamic else name
                for name in declared if name != gen_templates.CONTROL_WIDGET]

    return names


def widget_source(driver: str | None, repo: Path = REPO) -> tuple[WidgetNames, str]:
    """The widget map and where it came from. A live driver wins."""
    if driver:
        try:
            names = driver_widget_names(driver)
            names("DGXMonarchInit")
            return names, "driver"
        except (OSError, KeyError, ValueError):
            # No answer, one that is not JSON, or one without the class: ComfyUI
            # answers {} for a node it did not load, so a driver whose pack
            # failed to import knows no widget order either.
            pass
    return repo_widget_names(repo), "repo"


# LiteGraph's node modes the prompt leaves out: a muted node runs nothing, and
# a bypassed one hands its input through to whatever reads its output.
MUTED, BYPASSED = 2, 4
SOURCE_DEPTH = 256


def _linked_source(nodes: dict, links: dict, node_id: str, socket: dict,
                   seen: frozenset, reader: object = None) -> object:
    """What the link into ``socket`` reads in the prompt: [node id, output slot],
    or the value of a PrimitiveNode folded in. ``reader`` is the type of the input
    that asked, where a Reroute stands between."""
    link_id = socket["link"]
    if not isinstance(link_id, (int, str)) or isinstance(link_id, bool):
        raise ValueError(f"node {node_id} input {socket.get('name')!r} has malformed link id")
    link = links.get(link_id)
    if link is None:
        raise ValueError(f"node {node_id} input {socket.get('name')!r} names link "
                         f"{link_id}, which the workflow does not hold")
    return _edge_source(nodes, links, str(link[1]), link[2], seen, reader or socket.get("type"))


def _edge_source(nodes: dict, links: dict, node_id: str, slot: int, seen: frozenset,
                 reader: object) -> object:
    """Output ``slot`` of ``node_id`` as the prompt reads it, past Reroutes and bypasses.

    A Reroute passes on its one input, a bypassed node the one input that fits
    its output and the reader, and a PrimitiveNode hands over its value. ComfyUI's page and
    Studio (studio/subgraph_compile.py) go further: they pick one of several
    inputs by the node's schema, and leave the wire out where a muted node or an
    input with no wire stands behind it. The sweep has no schema of every node,
    so it names each of those shapes here and leaves the graph out, rather than
    render another graph than the page does. An output of type ``*`` or an input
    that takes several types (``IMAGE,MASK``) often leaves several inputs to pick from.
    """
    if (node_id, slot) in seen or len(seen) > SOURCE_DEPTH:
        raise ValueError(f"node {node_id}: the links through it loop or run too deep")
    seen = seen | {(node_id, slot)}
    node = nodes.get(node_id)
    if node is None:
        # A node the workflow does not list passes as the link names it, as it
        # always did; ComfyUI names it when it validates the prompt.
        return [node_id, slot]
    kind = node.get("type")
    if node.get("mode") == MUTED:
        raise ValueError(f"node {node_id} ({kind}) is muted and feeds a node that runs")
    if node.get("mode") == BYPASSED:
        raw_outputs, raw_sockets = node.get("outputs"), node.get("inputs")
        outputs = [] if raw_outputs is None else raw_outputs
        sockets = [] if raw_sockets is None else raw_sockets
        if not isinstance(outputs, list) or not isinstance(sockets, list):
            raise ValueError(f"node {node_id} ({kind}) has malformed sockets")
        wanted = (outputs[slot].get("type")
                  if 0 <= slot < len(outputs) and isinstance(outputs[slot], dict) else None)
        # Studio's rule, asked of each input alone, tells which of them the page could hand on. To a reader of
        # any type it hands the input at the output's place, so there the output's own type is asked for.
        by_place = reader in ("*", "")
        through = [place for place, socket in enumerate(sockets)
                   if isinstance(socket, dict) and wanted is not None and bypassed_input(
                       [(None, socket.get("type"))], wanted, 1, wanted if by_place else reader) is not None]
        if len(through) != 1 or sockets[through[0]].get("link") is None or (by_place and through != [slot]):
            raise ValueError(f"node {node_id} ({kind}) is bypassed, and its output {slot} has no "
                             f"one linked input of type {wanted} that alone can be passed on")
        source = _linked_source(nodes, links, node_id, sockets[through[0]], seen)
        if not isinstance(source, list):
            raise ValueError(f"node {node_id} ({kind}) is bypassed, and a PrimitiveNode's value does not pass it")
        return source
    if kind == "Reroute":
        raw_sockets = node.get("inputs")
        sockets = [] if raw_sockets is None else raw_sockets
        if (slot != 0 or not isinstance(sockets, list) or len(sockets) != 1
                or not isinstance(sockets[0], dict) or sockets[0].get("link") is None):
            raise ValueError(f"node {node_id} (Reroute) has no one connected input to pass on")
        return _linked_source(nodes, links, node_id, sockets[0], seen, reader)
    if kind == "PrimitiveNode":
        return _primitive_value(node_id, node, slot)
    return [node_id, slot]


def _primitive_value(node_id: str, node: dict, slot: int) -> object:
    """The value a PrimitiveNode hands the widget it feeds, folded in as Studio folds it.

    The node stores its value first in ``widgets_values``, then at most its
    control word and, for a combo, the text that filters the choices. Anything
    else, or a value that is not a scalar and would read as a link, is named
    rather than guessed.
    """
    try:
        value = saved_primitive(node)
    except ValueError:
        value = []
    if slot != 0 or isinstance(value, list | dict):
        raise ValueError(f"node {node_id} (PrimitiveNode) does not hold one value and at most "
                         "its control and a filter, so the converter cannot fold it into its widget")
    return value


def convert(ui: dict, names: WidgetNames) -> dict:
    """UI workflow dict to the API graph the /prompt endpoint takes."""
    if not isinstance(ui, dict):
        raise ValueError(f"workflow root must be an object, got {type(ui).__name__}")
    raw_nodes = ui.get("nodes")
    if not isinstance(raw_nodes, list):
        raise ValueError("workflow 'nodes' must be a list")
    raw_links = ui.get("links", [])
    if not isinstance(raw_links, list):
        raise ValueError("workflow 'links' must be a list")
    links: dict = {}
    for link in raw_links:
        if (not isinstance(link, list) or len(link) < 3
                or not isinstance(link[0], (int, str)) or isinstance(link[0], bool)
                or link[1] is None or isinstance(link[1], (bool, list, dict))
                or not isinstance(link[2], int) or isinstance(link[2], bool)):
            raise ValueError("workflow link entry must be a list with id, source node, and integer slot")
        links[link[0]] = link
    nodes: dict[str, dict] = {}
    for node in raw_nodes:
        if not isinstance(node, dict):
            raise ValueError(f"workflow node entry must be an object, got {type(node).__name__}")
        node_id = node.get("id")
        if node_id is None or isinstance(node_id, (bool, list, dict)):
            raise ValueError("workflow node is missing a valid id")
        if not isinstance(node.get("type"), str) or not node["type"]:
            raise ValueError(f"node {node_id} is missing a string type")
        nodes[str(node_id)] = node
    api: dict[str, dict] = {}
    for node in raw_nodes:
        node_class = node["type"]
        if node_class in SKIP_TYPES or node.get("mode") in (MUTED, BYPASSED):
            continue
        raw_inputs = node.get("inputs")
        if raw_inputs is not None and not isinstance(raw_inputs, list):
            raise ValueError(f"node {node['id']} ({node_class}) 'inputs' must be a list")
        inputs: dict = {}
        for slot in raw_inputs or []:
            if not isinstance(slot, dict):
                raise ValueError(f"node {node['id']} ({node_class}) has a non-object input slot")
            if slot.get("link") is not None:
                if not isinstance(slot.get("name"), str) or not slot["name"]:
                    raise ValueError(f"node {node['id']} ({node_class}) linked input is missing a name")
                inputs[slot["name"]] = _linked_source(nodes, links, str(node["id"]), slot,
                                                      frozenset())
        raw_values = node.get("widgets_values")
        if raw_values is not None and not isinstance(raw_values, list):
            raise ValueError(f"node {node['id']} ({node_class}) 'widgets_values' must be a list")
        values = list(raw_values or [])
        order = names(node_class)
        linked = dict(inputs)
        absent = stock_widget_drift.missing(node_class, order)
        if _read_widgets(order, values, inputs) < len(values) and absent:
            # Master-shaped values on a ComfyUI without a newer widget: read
            # them in master's order, then drop that widget where it holds its
            # template value (dgx_monarch/stock_widget_drift.py).
            inputs = linked
            _read_widgets(stock_widget_drift.with_newer(node_class, order), values, inputs)
            inputs = stock_widget_drift.without_defaults(inputs, absent)
        api[str(node["id"])] = {"class_type": node_class, "inputs": inputs}
    return api


def _read_widgets(order: list[str], values: list, inputs: dict) -> int:
    """Set ``inputs`` from ``values`` in widget order; return the slots read.

    A dynamic combo's chosen key puts the child widgets it reveals next in
    line, under their dotted names, before the widget that follows the combo:
    that is where the frontend stores them. A linked combo selects no option,
    as in ComfyUI, so none of its children is set; the frontend still stores
    the children its own widget value reveals, so their slots are passed over.
    A dynamic group's slot holds its number of rows, and the rows come next.
    """
    index = 0
    pending = list(order)
    while pending:
        name = pending.pop(0)
        if name in inputs:
            # A linked V3 widget still owns its positional serialization
            # slot.  Keep the link as the API value, but consume that slot
            # before reading the next widget; otherwise CreateVideo with a
            # linked FPS turns [fps, bit_depth, color_space, codec] into
            # [fps, "", 8, "sRGB"].
            if index < len(values):
                index += 1
                follower = values[index] if index < len(values) else None
                if name in SEED_NAMES and isinstance(follower, str) and follower in CONTROL:
                    index += 1
                if isinstance(name, DynamicName):
                    # The stored key's children sit in the next slots, read by nobody.
                    index += _read_widgets(name.revealed(values[index - 1]), values[index:], {})
            continue
        if index >= len(values):
            break
        if isinstance(name, GroupName):
            pending[:0] = name.revealed(values[index])
            index += 1
            continue
        value = inputs[str(name)] = values[index]
        index += 1
        follower = values[index] if index < len(values) else None
        if name in SEED_NAMES and isinstance(follower, str) and follower in CONTROL:
            index += 1
        if isinstance(name, DynamicName):
            pending[:0] = name.revealed(value)
    return index


def _step_widget(node: dict) -> str:
    """The widget this node keeps a step count in, or "" for none.

    A widget the node reads off a link is not a widget the probe can set, so a
    connected input answers "" the same way an absent one does.
    """
    widget = STEP_WIDGETS.get(node["class_type"], "")
    value = node["inputs"].get(widget) if widget else None
    if widget == "sigmas":
        return widget if isinstance(value, str) else ""
    return widget if isinstance(value, int) and not isinstance(value, bool) else ""


def step_nodes(graph: dict) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Return writable step widgets, unknown types, and blocked known types.

    The first list contains ``(node id, widget)`` pairs. The second contains
    unlisted node types with a recognized step-widget name. The third contains
    known types whose step widget is missing or linked. Either unresolved list
    disables the graph's probe to avoid leaving part of its schedule at full length.
    """
    known, unknown, unsettable = [], set(), set()
    for node_id, node in sorted(graph.items(), key=lambda item: int(item[0])):
        widget = _step_widget(node)
        if widget:
            known.append((node_id, widget))
            continue
        inputs = node["inputs"]
        if node["class_type"] in STEP_WIDGETS:
            unsettable.add(node["class_type"])
        elif any(isinstance(inputs.get(name), (int, str))
                 and not isinstance(inputs.get(name), bool)
                 for name in STEP_WIDGET_NAMES):
            unknown.add(node["class_type"])
    return known, sorted(unknown), sorted(unsettable)


def probe_support(graph: dict) -> tuple[bool, str]:
    """Return whether every stage supports a probe, with a reason when it does not.

    One unsupported node disables the whole probe. The reason identifies each
    node type and whether its step count is unknown, missing, or linked.
    """
    known, unknown, unsettable = step_nodes(graph)
    reasons = []
    if unknown:
        reasons.append("the step count lives in " + ", ".join(unknown)
                       + ", which the probe rewrite does not know")
    if unsettable:
        reasons.append(", ".join(unsettable) + " reads its step count off a link, "
                       "which the probe rewrite cannot set")
    if reasons:
        return False, "; ".join(reasons)
    if not known:
        return False, "no node in this graph carries a step count the probe rewrite can set"
    return True, ""


def probe_sigmas(text: str, steps: int) -> str:
    """The same schedule cut to ``steps`` intervals, in the template's own values.

    The values travel as the strings the template wrote, never as re-formatted
    floats: the candidate and its reference have to be handed the identical
    schedule, and a round trip through float would be one more difference to
    account for. A schedule already at or under the probe length is left alone.
    """
    values = [part.strip() for part in text.split(",") if part.strip()]
    if steps < 1 or len(values) <= steps + 1:
        return text
    picks = [round(index * (len(values) - 1) / steps) for index in range(steps + 1)]
    return ", ".join(values[index] for index in picks)


def blind_samplers(graph: dict) -> list[str]:
    """The samplers this graph names that show nothing of the model in one step."""
    return sorted({name for node in graph.values()
                   if isinstance(name := node["inputs"].get("sampler_name"), str)
                   and name in ONE_STEP_BLIND_SAMPLERS})


def set_probe_steps(graph: dict, steps: int) -> None:
    """Rewrite every sampler stage to take ``steps`` steps.

    Staged graphs retain all stages. Set the shared schedule to ``steps`` per
    stage and recut windows in execution order, even if the template lists the
    refiner first. Allocating ``steps`` to the whole graph could empty later windows.

    ``probe_support`` rejects graphs with step counts this rewrite cannot reach.
    A staged probe takes more than ``steps`` total sampler steps; the one-step
    NRMS floor needs separate calibration for that case (see sweep.example.toml).

    At one step a sampler that shows nothing of the model there gives way to
    PROBE_SAMPLER. Both legs of a compare are rewritten the same way.
    """
    if steps == 1 and blind_samplers(graph):
        for node in graph.values():
            name = node["inputs"].get("sampler_name")
            if isinstance(name, str) and name in ONE_STEP_BLIND_SAMPLERS:
                node["inputs"]["sampler_name"] = PROBE_SAMPLER
    known = step_nodes(graph)[0]
    windowed = [node_id for node_id, widget in known
                if widget == "steps"
                and all(isinstance(graph[node_id]["inputs"].get(name), int)
                        for name in STEP_WINDOW)]
    windowed.sort(key=lambda node_id: (graph[node_id]["inputs"]["start_at_step"], int(node_id)))
    for node_id, widget in known:
        inputs = graph[node_id]["inputs"]
        if widget == "sigmas":
            inputs["sigmas"] = probe_sigmas(inputs["sigmas"], steps)
        else:
            inputs["steps"] = steps * len(windowed) if node_id in windowed else steps
    for index, node_id in enumerate(windowed):
        graph[node_id]["inputs"].update({"start_at_step": index * steps,
                                         "end_at_step": (index + 1) * steps})


def convert_dir(template_dirs: list[Path], out_dir: Path,
                names: WidgetNames) -> tuple[dict[str, Path], list[str]]:
    """Convert every template. Returns the written graphs and the ones that failed.

    The matrix derives cells from every graph in ``out_dir``, so a graph must
    never outlive its template: one whose template failed to convert goes, and
    when every template folder was read, so does one whose template is gone.
    An absent template folder is a failure, and then a graph this run did not
    write stays, since it may be that folder's and still current.
    """
    graphs: dict[str, Path] = {}
    failed: list[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for directory in template_dirs:
        if not directory.is_dir():
            failed.append(f"{directory.name}: the template folder is absent ({directory})")
            continue
        for path in sorted(directory.glob("*.json")):
            try:
                api = convert(json.loads(path.read_text()), names)
            except (KeyError, OSError, TypeError, ValueError) as exc:
                failed.append(f"{path.stem}: {type(exc).__name__}: {exc}")
                if path.stem not in graphs:
                    (out_dir / f"{path.stem}.json").unlink(missing_ok=True)
                continue
            target = out_dir / f"{path.stem}.json"
            target.write_text(json.dumps(api, indent=1))
            graphs[path.stem] = target
    if all(directory.is_dir() for directory in template_dirs):
        for stale in out_dir.glob("*.json"):
            if stale.stem not in graphs:
                stale.unlink()
    return graphs, failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark.sweep.convert",
        description="Convert UI-format templates to API graphs under <out_dir>/graphs.")
    parser.add_argument("--config", required=True, help="sweep TOML (see sweep.example.toml)")
    parser.add_argument("--source", choices=("auto", "driver", "repo"), default="auto",
                        help="where widget order comes from: driver (its /object_info), repo "
                             "(tools/gen_templates.py), or auto (the driver if it answers, else repo)")
    args = parser.parse_args(argv)
    from .matrix import read_config

    config = read_config(parser, args.config)
    names, source = widget_source(None if args.source == "repo" else config["driver"])
    if args.source == "driver" and source != "driver":
        parser.error(f"driver {config['driver']} did not answer /object_info for DGXMonarchInit")
    graphs, failed = convert_dir(config["template_dirs"], config["out_dir"] / "graphs", names)
    print(f"widget order from the {source}; wrote {len(graphs)} graphs to "
          f"{config['out_dir'] / 'graphs'}")
    for line in failed:
        print(f"not converted: {line}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
