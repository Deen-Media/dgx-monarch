"""What auto reads off a render's tagged calls (nodes/called_rows.py), for resolve_topology.

- ``cfg_refused``: on a pixel-space grid the Worker's equalizer pads a cfg
  pair whose entries carry text rows of different lengths and refuses the
  pad (cfg_parallel.pixel_space_pad_refused), so auto skips the cfg rows for
  it. A pair in which an entry ships its own keep-mask the equalizer leaves
  unpadded (actor/sampling.equalize_cond_lengths), and cfg2 runs it, each
  side on its own GPU where the per-cond dispatch takes it
  (adapters/cfg_dispatch.py). So it does two sides of the same lengths, such
  as two combined prompts and their zeroed copy, and the ranks split each of
  ComfyUI's calls. Where the single-entry pair tag
  (cfg_pair.text_rows_differ) reads one plain entry a side, its answer
  stands, as before; where it cannot, the tag of every entry answers as the
  equalizer would (``cfg_pair_refused``). Without that tag, the pair tag
  answers. A list of prompts that cfg2 cannot be shown to run at every step
  skips the cfg rows too (adapters/cfg_list_plan.py).
- ``stream_rows`` and ``header_heads``: at four Sparks, the rows each
  sharded stream holds on the calls the render makes whole
  (adapters/stream_rows.py), and the head counts of the model the file's
  header builds, for topology_fold.padded_ulysses_fold. The heads are read
  only where a stream pads at four ranks, the one case the fold reads them.
  A dual-model guider's render gets neither, so it keeps its route: it runs
  a second file on every rank, whose heads nothing here reads, and the fold's
  proof is one model's forward.
- ``undivided``: two GPUs cannot share a stream of the render evenly in a family
  whose forward takes no pad rows (``stream_rows.undivided_rows``), so ring2 would
  refuse it. Not for a dual-model guider, whose second file no record measured.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from ..adapters import cfg_cond_padding_for, cfg_list_plan, cfg_list_rule_for, family_supports_dual_model_cfg
from ..adapters.cfg_parallel import pixel_space_pad_refused
from ..adapters.ring_refusals import head_counts, refuse_indivisible_ulysses_heads, ulysses_head_counts
from ..log import get_logger
from ..topology import PRESETS, REFUSED_LIST
from ..topology_cfg_evidence import nvfp4_scales_each_call
from ..topology_fold import PADDED_FOLD_WORLD
from .called_rows import CUSTOM_NEGATIVE, MASK, SIDES_ALIKE, UNCOND_MODEL, Entry, extras_of, list_plan_of, runs_whole

log = get_logger(__name__)


def _dual_model(entries: tuple[Entry, ...]) -> bool:
    """Whether a dual-model guider made these calls (its negative runs on its second model)."""
    return any(entry[0] == UNCOND_MODEL for entry in entries)


def _rows_differ(entries: tuple[Entry, ...]) -> bool:
    """Whether the pair's entries, both sides, carry text rows of more than one length."""
    rows = {entry[1] for entry in entries if entry[1] is not None}
    return len(rows) > 1


def cfg_pair_refused(rule: str, shape: tuple[int, ...], pair_differs: bool,
                     entries: tuple[Entry, ...] | None) -> bool:
    """Whether a cfg row's equalizer would pad this pair and refuse the pad here.

    ``rule`` is the family's ``cfg_cond_padding``, ``pair_differs`` the single-entry
    pair tag's answer, which stands where it reads the pair (where it reads equal
    rows, the entries agree), and ``entries`` the tag of every entry, read where it
    cannot: rows of more than one length, not the same on both sides, and no entry
    whose keep-mask is set (the tag holds its shape), as
    actor/sampling.equalize_cond_lengths reads them. A dual-model guider's pair the
    Worker never pads. tests/test_uly4_padded_fold.py runs the two over one grid of
    pairs.
    """
    if not pixel_space_pad_refused(rule, shape):
        return False
    if pair_differs or entries is None:
        return pair_differs
    if _dual_model(entries) or SIDES_ALIKE in extras_of(entries[0]):
        return False
    return _rows_differ(entries) and all(extras_of(entry).get(MASK) is None for entry in entries)


def call_tags(path: str, family: str, shape: tuple[int, ...], world: int, pair_differs: bool,
              entries: tuple[Entry, ...] | None) -> dict[str, Any]:
    """The choose_auto_topology arguments read from the tagged calls."""
    tags: dict[str, Any] = {}
    if cfg_pair_refused(cfg_cond_padding_for(family), shape, pair_differs, entries):
        tags["cfg_refused"] = True
    elif cfg_list_plan.leaves_cfg2(list_plan_of(entries), cfg_list_rule_for(family), world,
                                   lambda: nvfp4_scales_each_call(path)):
        tags["cfg_refused"] = REFUSED_LIST
    if entries is None or _dual_model(entries):
        return tags
    from ..adapters.stream_rows import sharded_stream_rows, undivided_rows

    whole = runs_whole(entries)
    if undivided_rows(family, path, shape, whole, 2) is not None:
        tags["undivided"] = True
    if world != PADDED_FOLD_WORLD:
        return tags
    if family != "minimax_h3_image":
        # Only the H3 image fold uses a Custom negative forced at CFG one.
        whole = [entry for entry in whole if entry[0] != CUSTOM_NEGATIVE]
    rows = sharded_stream_rows(family, path, shape, whole)
    if not rows:
        return tags
    tags["stream_rows"] = rows
    if any(count % world for count in rows):
        heads = header_heads(path)
        if heads:
            tags["header_heads"] = heads
    return tags


def header_heads(path: str) -> tuple[int, ...]:
    """Every head count the model this header builds carries, or () where unread.

    The stock class comfy's detection names for the header, built on the
    meta device from the header's shapes and its metadata, as comfy's loader
    hands them over (a class such as MiniMax-H3-Image's takes a value only the
    metadata holds), with every attention module's head attributes walked: an
    over-count (a module no forward shards counts too), so the fold can only
    decline where it might have run. Cached by the file's identity.
    """
    return _header_heads(path, query_only=False)


def header_ulysses_heads(path: str) -> tuple[int, ...]:
    """Query attention head counts the model this header builds carries, or () where unread."""
    return _header_heads(path, query_only=True)


def _header_heads(path: str, *, query_only: bool) -> tuple[int, ...]:
    try:
        st = os.stat(path)
    except OSError:
        return ()
    return _heads_by_identity(
        str(path), st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size,
        query_only)


@lru_cache(maxsize=32)
def _heads_by_identity(path: str, _dev: int, _ino: int,
                       _mtime_ns: int, _ctime_ns: int, _size: int,
                       query_only: bool = False) -> tuple[int, ...]:
    kind = "header"
    try:
        import torch

        from ..render_memory_price import loader_config

        # The class comfy's loader builds, from the header and its metadata.
        config, sd = loader_config(path)
        if config is None:
            return ()
        kind = type(config).__name__
        with torch.device("meta"):
            model = config.get_model(sd, "", device=torch.device("meta"))
        reader = ulysses_head_counts if query_only else head_counts
        return reader(model.diffusion_model)
    except Exception as exc:  # comfy absent, a class that will not build on meta
        # Declining keeps the render's route; the line says which file and why, once
        # per file identity (the cache), so a class this cannot build is seen.
        log.warning("auto read no attention heads from %s (%s, %s: %s), so a padded "
                    "four-Spark render of it keeps the ring fold", os.path.basename(path),
                    kind, type(exc).__name__, str(exc)[:200])
        return ()


def _diffusion_model_path(unet_name: Any) -> str | None:
    if not isinstance(unet_name, str) or not unet_name:
        return None
    try:
        import folder_paths

        return folder_paths.get_full_path("diffusion_models", unet_name)
    except Exception:
        return None


def _model_unet_name(target: Any) -> str | None:
    name = target.get("unet_name") if isinstance(target, Mapping) else getattr(target, "unet_name", None)
    return name if isinstance(name, str) and name else None


def _ulysses_degree_for(mesh: Any, topo: Any) -> int:
    if topo is not None:
        return int(getattr(topo, "ulysses", 1))
    preset = getattr(mesh, "topology_preset", None)
    if not isinstance(preset, str) or preset == "auto":
        return 1
    return int(PRESETS.get(preset, {}).get("ulysses", 1))


def preflight_explicit_ulysses_dual_heads_names(
    degree: int,
    cond_name: str | None,
    uncond_name: str | None,
) -> None:
    """Refuse dual-model explicit uly4/uly8 when either named checkpoint's query heads do not divide."""
    if degree < 4:
        return
    cond_path = _diffusion_model_path(cond_name)
    uncond_path = _diffusion_model_path(uncond_name)
    cond_heads = header_ulysses_heads(cond_path) if cond_path else ()
    uncond_heads = header_ulysses_heads(uncond_path) if uncond_path else ()
    cond_label = f"the conditional model {cond_name!r}" if cond_name else "the conditional model"
    uncond_label = f"the unconditional model {uncond_name!r}" if uncond_name else "the unconditional model"
    refuse_indivisible_ulysses_heads(
        degree,
        ((cond_label, cond_heads), (uncond_label, uncond_heads)),
    )


def _loader_node_unet_name(nodes: Mapping[str, Mapping], link: object) -> str | None:
    """Resolve one unambiguous loader checkpoint name backwards, honoring literal switches."""
    from .graph_live import SWITCH_CLASSES, is_link, skipped_branch
    from .loader_gate_defer import _LOADERS, _LORA, _PASSTHROUGH

    seen: set[str] = set()
    for _hop in range(64):
        if not is_link(link):
            return None
        node_id = str(link[0])  # type: ignore[index]
        if node_id in seen or node_id not in nodes:
            return None
        seen.add(node_id)
        node = nodes[node_id]
        kind = node.get("class_type")
        inputs = node.get("inputs") or {}
        if kind in _LOADERS:
            value = inputs.get("unet_name")
            return value if isinstance(value, str) and value else None
        if kind == _LORA or kind in _PASSTHROUGH:
            link = inputs.get("model")
            continue
        if kind in SWITCH_CLASSES:
            dead = skipped_branch(node)
            if dead is None:
                return None  # dynamic/unproven switch: peer checkpoint is unknown
            link = inputs.get("on_true" if dead == "on_false" else "on_false")
            continue
        return None
    return None


def _reachable_loader_names(nodes: Mapping[str, Mapping], link: object) -> tuple[frozenset[str], bool]:
    """Return ``(loader_unet_names, uncertain)`` reachable backwards, skipping dead switch branches."""
    from .graph_live import BRANCH_INPUTS, SWITCH_CLASSES, is_link, links_in, skipped_branch
    from .loader_gate_defer import _LOADERS, _LORA, _PASSTHROUGH

    names: set[str] = set()
    uncertain = False
    pending: list[object] = [link]
    seen: set[str] = set()
    while pending:
        current = pending.pop()
        if not is_link(current):
            uncertain = True
            continue
        node_id = str(current[0])  # type: ignore[index]
        if node_id in seen:
            continue
        if node_id not in nodes:
            uncertain = True
            continue
        seen.add(node_id)
        node = nodes[node_id]
        kind = node.get("class_type")
        inputs = node.get("inputs") or {}
        if kind in _LOADERS:
            value = inputs.get("unet_name")
            if isinstance(value, str) and value:
                names.add(value)
            else:
                uncertain = True
        elif kind == _LORA or kind in _PASSTHROUGH:
            pending.append(inputs.get("model"))
        elif kind in SWITCH_CLASSES:
            dead = skipped_branch(node)
            for branch in sorted(BRANCH_INPUTS):
                if branch != dead and branch in inputs:
                    pending.append(inputs.get(branch))
        else:
            uncertain = True
            for value in inputs.values() if isinstance(inputs, Mapping) else ():
                pending.extend(links_in(value))
    return frozenset(names), uncertain


def _dual_guider_inputs(nodes: Mapping[str, Mapping], live: frozenset[str],
                        loader_id: str) -> list[tuple[str, str, bool]]:
    """Reachable live DGXMonarchDualModelGuider inputs as ``(guider_id, slot_input, exact)``.

    ``exact`` is True only along deterministic LoRA, passthrough, and literal-selected
    switch-branch paths; dynamic switches and unknown intermediate nodes remain reachable
    for conservative deferral with ``exact=False``.
    """
    from .graph_live import BRANCH_INPUTS, SWITCH_CLASSES, links_in, skipped_branch
    from .loader_gate_defer import _LORA, _PASSTHROUGH

    found: dict[tuple[str, str], bool] = {}
    pending: list[tuple[str, bool]] = [(loader_id, True)]
    seen: set[tuple[str, bool]] = set()
    while pending:
        source, exact = pending.pop()
        if (source, exact) in seen:
            continue
        seen.add((source, exact))
        for key, node in nodes.items():
            if key not in live:
                continue
            inputs = node.get("inputs")
            if not isinstance(inputs, Mapping):
                continue
            kind = node.get("class_type")
            dead = skipped_branch(node) if kind in SWITCH_CLASSES else None
            for name, value in inputs.items():
                if kind in SWITCH_CLASSES:
                    if name not in BRANCH_INPUTS or (dead is not None and name == dead):
                        continue
                if not any(str(link[0]) == source for link in links_in(value)):
                    continue
                if kind == "DGXMonarchDualModelGuider" and name in ("model", "model_negative"):
                    target = (key, name)
                    # Only mark exact if the path is deterministic; any uncertain path
                    # reaching the same guider input stays conservative unless exact also proves it.
                    found[target] = found.get(target, False) or exact
                elif (kind == _LORA or kind in _PASSTHROUGH) and name == "model":
                    pending.append((key, exact))
                elif kind in SWITCH_CLASSES:
                    pending.append((key, exact and dead is not None))
                else:
                    pending.append((key, False))
    return [(gid, slot_input, exact) for (gid, slot_input), exact in sorted(found.items())]


def _dual_model_loader_matches(
    slot: str,
    unet_name: str,
    prompt: object,
    unique_id: object,
) -> tuple[tuple[tuple[str | None, str | None], ...], bool]:
    """Return ``(exact_pairs, has_any_dual_association)`` for this loader."""
    if not isinstance(prompt, Mapping):
        return (), False
    from .graph_live import is_link, live_nodes

    nodes = {str(key): node for key, node in prompt.items() if isinstance(node, Mapping)}
    live = live_nodes(nodes)
    sure = live_nodes(nodes, sure=True)
    targets: list[tuple[str, str, bool]] = []
    if unique_id is not None and str(unique_id) in nodes:
        targets = _dual_guider_inputs(nodes, live, str(unique_id))
    else:
        from .loader_gate_defer import _LOADERS

        same_slot = [
            key for key in sorted(live)
            if _LOADERS.get(str(nodes[key].get("class_type") or "")) == slot
        ]
        definite = [
            key for key in same_slot
            if (nodes[key].get("inputs") or {}).get("unet_name") == unet_name
        ]
        ambiguous = [
            key for key in same_slot
            if not isinstance((nodes[key].get("inputs") or {}).get("unet_name"), str)
        ]
        if len(definite) == 1 and not ambiguous:
            targets = _dual_guider_inputs(nodes, live, definite[0])
        else:
            seen_targets: set[tuple[str, str]] = set()
            for candidate in definite + ambiguous:
                for gid, slot_input, _exact in _dual_guider_inputs(nodes, live, candidate):
                    if (gid, slot_input) not in seen_targets:
                        seen_targets.add((gid, slot_input))
                        targets.append((gid, slot_input, False))
            expected_input = "model_negative" if slot == "uncond" else "model"
            for key in sorted(live):
                node = nodes.get(key)
                if not node or node.get("class_type") != "DGXMonarchDualModelGuider":
                    continue
                inputs = node.get("inputs") or {}
                if not (is_link(inputs.get("model")) and is_link(inputs.get("model_negative"))):
                    continue
                if (key, expected_input) in seen_targets:
                    continue
                names, uncertain = _reachable_loader_names(nodes, inputs[expected_input])
                if unet_name in names or uncertain:
                    seen_targets.add((key, expected_input))
                    targets.append((key, expected_input, False))
    exact_pairs: list[tuple[str | None, str | None]] = []
    seen_pairs: set[tuple[str | None, str | None]] = set()
    any_dual = False
    for guider_id, slot_input, exact in targets:
        inputs = nodes[guider_id].get("inputs") or {}
        if not (is_link(inputs.get("model")) and is_link(inputs.get("model_negative"))):
            continue
        any_dual = True
        if not exact or guider_id not in sure:
            continue
        pair: tuple[str | None, str | None]
        if slot_input == "model":
            pair = (unet_name, _loader_node_unet_name(nodes, inputs["model_negative"]))
        else:
            pair = (_loader_node_unet_name(nodes, inputs["model"]), unet_name)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            exact_pairs.append(pair)
    return tuple(exact_pairs), any_dual


def preflight_loader_explicit_ulysses_dual_heads(
    mesh: Any,
    topo: Any,
    unet_name: str,
    *,
    slot: str,
    prompt: object,
    unique_id: object,
) -> None:
    """Refuse dual-model explicit uly4/uly8 at loader execution before spawn or eager load."""
    degree = _ulysses_degree_for(mesh, topo)
    if degree < 4:
        return
    pairs, any_dual = _dual_model_loader_matches(slot, unet_name, prompt, unique_id)
    for cond_name, uncond_name in pairs:
        preflight_explicit_ulysses_dual_heads_names(degree, cond_name, uncond_name)
    if not pairs and not any_dual and slot == "uncond":
        preflight_explicit_ulysses_dual_heads_names(degree, None, unet_name)


def loader_defers_for_dual_model_ulysses(
    mesh: Any,
    unet_name: str,
    topo: Any,
    *,
    slot: str,
    prompt: object,
    unique_id: object,
) -> bool:
    """Defer dual-model explicit uly4/uly8 eager loads to the sample path for both-model admission."""
    if _ulysses_degree_for(mesh, topo) < 4:
        return False
    if slot == "uncond":
        return True
    _pairs, any_dual = _dual_model_loader_matches(slot, unet_name, prompt, unique_id)
    if any_dual:
        return True
    if prompt is not None:
        return False
    try:
        from ..adapters.detect import CheckpointSniffError, sniff_checkpoint
        from ..family_select import effective_family, override_from_worker_args

        path = _diffusion_model_path(unet_name)
        if path is None:
            return False
        forced = override_from_worker_args(getattr(mesh, "worker_args", None))
        try:
            family = effective_family(sniff_checkpoint(str(path))[0], forced)
        except CheckpointSniffError:
            return False
        return family_supports_dual_model_cfg(family)
    except Exception:
        return False


def preflight_explicit_ulysses_dual_heads(
    model: Any,
    topo: Any,
    request: Mapping[str, Any],
) -> None:
    """Refuse dual-model explicit uly4/uly8 when either checkpoint's header heads do not divide.

    Checks both actual header-derived head sets before either load or Gate ceremony.
    An unreadable header is kept unknown (never proves fit) so only a smaller preset
    dividing both known sets is suggested; Worker admission enforces the loaded models
    again before attention. Preserves auto dual-model exclusion.
    """
    uncond = request.get("uncond_model")
    if uncond is None:
        return
    degree = _ulysses_degree_for(getattr(model, "mesh", None), topo)
    if degree < 4:
        return
    preflight_explicit_ulysses_dual_heads_names(
        degree,
        _model_unet_name(model),
        _model_unet_name(uncond),
    )
