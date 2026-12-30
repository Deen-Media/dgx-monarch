"""Per-render step marks for the render-progress tracker in telemetry.py.

Several senders feed the one tracker. In a dp>1 render, each data-parallel
group's result leader sends every step of the same render, and a Fleet wave
runs several renders at once, each with its own token. If a step were timed
from the last message of any sender, the rate would be the gap between two
senders, often a few milliseconds, and not the render's time per step.

So each render keeps a mark: the highest step it has reported and when. A
step is timed from its own render's mark, and only a step past that mark
counts. A second leader that repeats a step changes nothing.

Stdlib only and stateless. The marks live under `_step_marks` in the
tracker's state dict, and the tracker calls these under its lock. The same
keying holds each render's attention pin fields under `_pins`
(attention_pins.py), so an overlapping render cannot lend its pins to another.
"""
from __future__ import annotations


def seeded(previous: dict, key: object, now: float) -> dict:
    """The marks a start publishes, given the tracker's state before it.

    Renders still running keep theirs. The new render starts at step 0 now, so
    its first step is timed from its own start, not from another render's step.
    """
    kept = dict(previous.get("_step_marks", {})) if previous.get("active") else {}
    kept[key] = (0, now)
    return kept


def advance(state: dict, key: object, step: int, now: float) -> tuple[dict, float | None]:
    """Return the new marks and this step's seconds, given the tracker's state.

    The seconds are None, and the marks unchanged, when the step does not pass
    the render's mark. A render with no mark is timed from the last step that
    counted, as the tracker did before it kept marks. ``now`` and every mark are
    monotonic times, so a wall clock set during a render changes no step time.
    """
    marks = state.get("_step_marks", {})
    done, since = marks.get(key, (0, state.get("_last_step_m", now)))
    if step <= done:
        return marks, None
    return {**marks, key: (step, now)}, round(now - since, 3)


def retired(state: dict, *keys: object) -> dict:
    """The tracker's marks without those of renders that finished."""
    marks = state.get("_step_marks", {})
    return {key: mark for key, mark in marks.items() if all(key is not gone for gone in keys)}


def ended(state: dict, token: object, legacy_token: object, live: set, legacy_count: int) -> dict:
    """The per-render records a finish publishes while other renders still run.

    The marks go as ``retired`` says. A step count, a sampler wall and a pin
    record stay for the renders in ``live``, for the unkeyed ones while one of
    them runs, and for the last start's render: the summary at the end publishes
    that render's facts, though it may finish before the others.
    """
    held = {*live, state.get("_facts_key"), *((legacy_token,) if legacy_count else ())}
    return {"_step_marks": retired(state, token, legacy_token),
            **{name: {key: value for key, value in state.get(name, {}).items() if key in held}
               for name in ("_render_steps", "_samples", "_pins")}}


def steps_kept(previous: dict, key: object, steps: int) -> dict:
    """The per-render step counts a start publishes: running renders keep theirs."""
    kept = dict(previous.get("_render_steps", {})) if previous.get("active") else {}
    kept[key] = int(steps)
    return kept


def counted(state: dict, token: object | None, legacy_token: object, total: int | None) -> dict:
    """The step counts a step publishes: the tracker's ``steps`` and its own render's count.

    A start knows only the count the request asks for. The Worker reports the
    sampler's own total, which differs when KSampler Advanced runs a part of
    the schedule or a scheduler gives another count. An unkeyed step belongs to
    a render as an unkeyed sampler wall does (``sample_owner``).
    """
    if not total:
        return {}
    key = sample_owner(state, token, legacy_token)
    own = {} if key is None else {"_render_steps": {**state.get("_render_steps", {}), key: int(total)}}
    return {"steps": int(total), **own}


def steps_for(state: dict, key: object) -> int | None:
    """One render's own step count: the tracker's ``steps`` is that of whichever render stepped last."""
    return state.get("_render_steps", {}).get(key, state.get("steps"))


def sample_owner(state: dict, token: object | None, legacy_token: object) -> object | None:
    """The render an incoming sampler wall belongs to, or None when no single render owns it.

    A keyed wall belongs to its render while that render is live. An unkeyed
    wall belongs to the only render in flight; with several in flight, or
    none, it has no owner and is dropped rather than published under another
    render's settings.
    """
    tokens = set(state.get("_tokens", ()))
    legacy_count = int(state.get("_legacy_count", 0))
    if token is not None and token is not legacy_token:
        return token if token in tokens else None
    if len(tokens) + legacy_count != 1:
        return None
    return next(iter(tokens)) if tokens else legacy_token


def sampled(state: dict, key: object, sample_s: float) -> dict:
    """The tracker's state with one render's sampler wall, keyed by render.

    ``sample_s`` is the slowest rank's sampler wall from the render's results,
    so ``mean_step_s`` excludes the load and Gate time a cold ``wall_s`` holds.
    The finish record publishes a sample only for the render whose facts it
    carries (``sample_for``), so two renders in flight cannot lend each other
    a time.
    """
    return {**state, "_samples": {**state.get("_samples", {}), key: float(sample_s)}}


def sample_for(state: dict, key: object) -> tuple[float | None, float | None]:
    """The sampler wall noted for one render and its mean step, or unknown.

    The mean divides by that render's own step count, never the latest start's.
    It is taken here, at the finish, because the results can arrive before the
    render's last step message.
    """
    wall = state.get("_samples", {}).get(key)
    if wall is None:
        return None, None
    steps = state.get("_render_steps", {}).get(key)
    return round(wall, 3), round(wall / steps, 3) if steps else None


def pins_kept(previous: dict) -> dict:
    """The per-render pin records a start keeps: those of renders still running."""
    return dict(previous.get("_pins", {})) if previous.get("active") else {}


def pinned(state: dict, key: object, pins: dict) -> dict:
    """The tracker's state with one render's attention pin fields, keyed by render."""
    return {**state, "_pins": {**state.get("_pins", {}), key: dict(pins)}}


def pins_for(state: dict, key: object) -> dict:
    """The pin fields noted for one render; each None when it noted none.

    A dual-model cfg2 render whose two models both pin adds each model's own
    fields (attention_pins.MODELS_FIELD); any other render's record is as before.
    """
    from .attention_pins import MODELS_FIELD, RECORD_FIELDS

    noted = state.get("_pins", {}).get(key, {})
    fields = {name: noted.get(name) for name in RECORD_FIELDS}
    if noted.get(MODELS_FIELD):
        fields[MODELS_FIELD] = noted[MODELS_FIELD]
    return fields
