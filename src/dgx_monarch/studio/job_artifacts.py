"""Import driver-reported outputs as artifacts of one reconciled job."""
from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

from .comfy import safe_descriptor
from .contracts import StudioError, clean_text, digest, timestamp
from .library_values import optional_project_id
from .store import Store

MEDIA_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".exr",
                            ".mp4", ".webm", ".mov", ".mkv"})
VIDEO_SUFFIXES = frozenset({".mp4", ".webm", ".mov", ".mkv"})
# The keys ComfyUI and node packs report images and videos under, previews among them.
MEDIA_KEYS = ("images", "gifs", "videos", "video")
# A job names at most this many of the files it left out; its count has them all.
SKIPPED_FILES = 32
_NAME_REASON = "Studio cannot open a file with this name or folder."
_KIND_REASON = "Studio lists images and videos only."


def _words(value: Any) -> str:
    """Every key and value of a record as plain text, one space apart, for the gallery's text search.

    The text of a whole dict would hold Python's escapes, so a phrase with a backslash or with both
    kinds of quote would not be found as it is typed.
    """
    words: list[str] = []
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key, child in reversed(item.items()):
                pending.extend((child, str(key)))
        elif isinstance(item, (list, tuple)):
            pending.extend(reversed(item))
        else:
            words.append(str(item))
    return " ".join(words)


def _reported(outputs: dict[Any, Any]) -> list[tuple[Any, str, dict[str, Any]]]:
    """Each row a history entry lists, with its node and the key the node reported it under."""
    return [(node_id, key, value) for node_id, output in outputs.items() if isinstance(output, dict)
            for key in dict.fromkeys((*MEDIA_KEYS, *output)) if isinstance(output.get(key), list)
            for value in output[key] if isinstance(value, dict)]


def _skipped(files: list[dict[str, Any]]) -> dict[str, Any]:
    """The record of saved files Studio leaves out, with the sentence the page shows."""
    first = "/".join(filter(None, (files[0]["subfolder"], files[0]["filename"])))
    message = (f"This job saved a file that Studio does not list: {first}. It is where ComfyUI saved it."
               if len(files) == 1 else
               f"This job saved {len(files)} files that Studio does not list, the first {first}. "
               "They are where ComfyUI saved them.")
    return {"count": len(files), "message": message, "files": files[:SKIPPED_FILES]}


def import_artifacts(store: Store, job_id: str, outputs: Any, *, state: str | None = None,
                     completed_at: float | None = None, prompt_id: str | None = None) -> None:
    """Record each safe output once, and on the job each saved file that is not an output Studio lists.

    `created_at` is the driver's completion time when its history reports one,
    and `observed_at` is when the companion imported the output.
    """
    if not isinstance(outputs, dict):
        return
    job = store.get("jobs", job_id)
    observed_at = timestamp()
    created_source = "driver_completion" if completed_at is not None else "companion_observation"
    submission = job["submission"]
    requested = submission.get("requested") or {}
    try:
        project = optional_project_id(submission.get("project_id"))
    except StudioError as exc:
        if exc.code != "invalid_key":
            raise
        # Keep the output of an old malformed submission available without
        # assigning it to a project or changing the original job.
        project = None
    # A node may report one file under two keys, so both are held by the file, with the first key.
    skipped: dict[tuple[str, str], dict[str, Any]] = {}
    listed: dict[str, tuple[Any, str, dict[str, Any], dict[str, str], str]] = {}
    for node_id, key, value in _reported(outputs):
        # Only the output store holds saved files. Under a key of a node's own, a file in the temporary
        # store is a preview, such as either side of an image comparison. A file in the input store is
        # never the job's: ComfyUI's Load Video reports the video it was given under images.
        saved = value.get("type", "output") == "output"
        if value.get("type") == "input" or (not saved and key not in MEDIA_KEYS):
            continue
        try:
            descriptor = safe_descriptor(value)
        except StudioError:
            reason = _NAME_REASON
        else:
            suffix = PurePosixPath(descriptor["filename"]).suffix.lower()
            if suffix in MEDIA_SUFFIXES:
                listed.setdefault(digest([job_id, node_id, descriptor]), (node_id, key, value, descriptor, suffix))
                continue
            reason = _KIND_REASON
        if saved and isinstance(filename := value.get("filename"), str) and filename:
            place = clean_text(filename, 255) or "", clean_text(value.get("subfolder"), 255) or ""
            skipped.setdefault(place, {"node_id": clean_text(node_id, 128), "filename": place[0],
                                       "subfolder": place[1], "reason": reason})
    # The viewer shows the output stored last. So EXR images, which no browser draws, go first, and
    # what a node reports under a key of its own goes before what it reports as its images.
    rows = sorted(listed.items(), key=lambda item: (item[1][4] != ".exr", item[1][1] in MEDIA_KEYS))
    search_text = _words(submission.get("effective", {})) if rows else ""
    for identity, (node_id, _, value, descriptor, suffix) in rows:
        artifact = {"id": identity, "job_id": job_id, "node_id": node_id,
                    "kind": "video" if suffix in VIDEO_SUFFIXES else "image", **descriptor,
                    "metadata": {key: value.get(key) for key in ("width", "height", "frame_rate", "duration", "format")},
                    "created_at": observed_at if completed_at is None else completed_at,
                    "observed_at": observed_at, "created_at_source": created_source,
                    "intermediate": descriptor["type"] == "temp",
                    "operation": requested.get("operation", "workflow"), "project_id": project,
                    "status": state or job["state"], "model_ids": submission.get("model_identities", []),
                    "search_text": search_text + " " + descriptor["filename"],
                    "provenance": {"submission_digest": submission.get("digest"), "prompt_id": prompt_id or job.get("prompt_id"),
                                   "parent_artifact_ids": submission.get("parent_artifact_ids", []),
                                   "content_sha256": None, "source": "driver_history"}}
        try:
            store.create("artifacts", artifact)
        except StudioError as exc:
            if exc.code != "exists":
                raise
    if skipped:
        store.update("jobs", job_id, {"skipped_outputs": _skipped(list(skipped.values()))})
