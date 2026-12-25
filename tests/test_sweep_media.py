"""The sweep's media generator never leaves a cut fixture under its real name.

A plain run keeps every file already there, so a writer that dies part way
(ffmpeg on an MP4, a kill during a PNG save) must leave nothing the next run
would keep. Every test writes into its own folder; none runs ffmpeg or touches
the live ComfyUI input folder.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import matrix, media  # noqa: E402


def _comfy(tmp_path: Path) -> Path:
    comfy = tmp_path / "comfy"
    for folder in ("input", "output", "temp"):
        (comfy / folder).mkdir(parents=True)
    return comfy


@pytest.mark.parametrize("folder", ["input", "output", "temp"])
def test_annotated_media_is_looked_up_in_the_folder_its_annotation_names(tmp_path, folder):
    comfy = _comfy(tmp_path)
    (comfy / folder / "earlier.png").write_bytes(b"x")
    graph = {"9": {"class_type": "LoadImage", "inputs": {"image": f"earlier.png [{folder}]"}}}
    assert matrix.missing_media(graph, comfy / "input") == []


def test_an_output_name_found_only_under_input_is_missing(tmp_path):
    comfy = _comfy(tmp_path)
    (comfy / "input" / "earlier.png").write_bytes(b"x")
    graph = {"9": {"class_type": "LoadImage", "inputs": {"image": "earlier.png [output]"}}}
    assert matrix.missing_media(graph, comfy / "input") == ["earlier.png [output]"]


def test_a_plain_name_still_reads_the_input_folder(tmp_path):
    comfy = _comfy(tmp_path)
    (comfy / "output" / "only_in_output.png").write_bytes(b"x")
    graph = {"9": {"class_type": "LoadImage", "inputs": {"image": "only_in_output.png"}},
             "8": {"class_type": "LoadVideo", "inputs": {"file": "clips/a.mp4 [input]"}}}
    assert matrix.missing_media(graph, comfy / "input") == ["clips/a.mp4", "only_in_output.png"]


def test_a_writer_that_dies_part_way_leaves_nothing_the_next_run_keeps(tmp_path, monkeypatch,
                                                                         capsys):
    calls = []

    def writer(path):
        calls.append(path)
        Path(path).write_bytes(b"truncated")
        if len(calls) == 1:
            raise SystemExit(f"ffmpeg failed writing {path}")
        Path(path).write_bytes(b"complete fixture")

    monkeypatch.setattr(media, "JOBS", (("dgxm_test_video.mp4", writer),))
    with pytest.raises(SystemExit):
        media.main(["--out-dir", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.iterdir()) == []
    assert media.main(["--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "dgxm_test_video.mp4").read_bytes() == b"complete fixture"
    assert "wrote" in capsys.readouterr().out
    # The writer is handed a sibling whose last suffix is the real one, so PIL
    # and ffmpeg still pick the format from the name.
    assert all(Path(path).parent == tmp_path and Path(path).suffix == ".mp4"
               and Path(path).name != "dgxm_test_video.mp4" for path in calls)


def test_an_interrupt_mid_write_leaves_the_kept_file_whole(tmp_path, monkeypatch):
    (tmp_path / "dgxm_test_audio.wav").write_bytes(b"earlier fixture")

    def writer(path):
        Path(path).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(media, "JOBS", (("dgxm_test_audio.wav", writer),))
    with pytest.raises(KeyboardInterrupt):
        media.main(["--out-dir", str(tmp_path), "--force"])
    assert (tmp_path / "dgxm_test_audio.wav").read_bytes() == b"earlier fixture"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dgxm_test_audio.wav"]


def test_a_finished_write_lands_under_its_name_and_a_plain_run_keeps_it(tmp_path, monkeypatch,
                                                                         capsys):
    monkeypatch.setattr(media, "JOBS", (
        ("dgxm_test_portrait.png", lambda path: Path(path).write_bytes(b"png")),))
    assert media.main(["--out-dir", str(tmp_path)]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dgxm_test_portrait.png"]
    assert media.main(["--out-dir", str(tmp_path)]) == 0
    assert "kept" in capsys.readouterr().out


def test_each_writer_gets_a_partial_of_its_own_made_exclusively(tmp_path, monkeypatch):
    """Two generators writing one fixture at once must not fill one partial file."""
    import os

    handed: list[str] = []
    opened: list[tuple[str, int]] = []
    real = os.open

    def spy(path, flags, mode=0o777, **kwargs):
        opened.append((str(path), flags))
        return real(path, flags, mode, **kwargs)

    def writer(path):
        handed.append(path)
        Path(path).write_bytes(b"fixture")

    monkeypatch.setattr(media.os, "open", spy)
    target = tmp_path / "dgxm_test_portrait.png"
    media.write_whole(str(target), writer)
    media.write_whole(str(target), writer)
    assert len(set(handed)) == 2 and all(Path(path).suffix == ".png" for path in handed)
    made = dict(opened)
    assert all(made[path] & os.O_EXCL and made[path] & os.O_NOFOLLOW for path in handed)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["dgxm_test_portrait.png"]


def test_a_symlink_at_the_name_is_replaced_and_not_written_through(tmp_path):
    """The write lands under the name; the file a symlink there pointed at keeps its bytes."""
    target = tmp_path / "elsewhere.png"
    target.write_bytes(b"keep-me")
    path = tmp_path / "input" / "dgxm_test_portrait.png"
    path.parent.mkdir()
    path.symlink_to(target)
    seen: list[bool] = []

    def write(partial):
        Path(partial).write_bytes(b"half")
        seen.append(path.is_symlink() and target.read_bytes() == b"keep-me")
        Path(partial).write_bytes(b"whole")

    media.write_whole(str(path), write)
    assert seen == [True]
    assert target.read_bytes() == b"keep-me"
    assert not path.is_symlink() and path.read_bytes() == b"whole"
    assert [p.name for p in path.parent.iterdir()] == ["dgxm_test_portrait.png"]


@pytest.mark.parametrize("umask, mode", [(0o022, 0o644), (0o002, 0o664), (0o077, 0o600)])
def test_a_fixture_has_the_mode_a_plain_open_gives_under_the_umask(tmp_path, umask, mode):
    """The media land in ComfyUI's input folder, which a ComfyUI under another account reads."""
    import os

    target = tmp_path / "dgxm_test_portrait.png"
    old = os.umask(umask)
    try:
        media.write_whole(str(target), lambda path: Path(path).write_bytes(b"fixture"))
    finally:
        os.umask(old)
    assert target.stat().st_mode & 0o777 == mode


def _walk_to_loader(document: dict, node: dict, socket: str, stop_types: tuple[str, ...]) -> dict:
    by_id = {entry["id"]: entry for entry in document["nodes"]}
    links = {entry[0]: entry for entry in document.get("links", [])}
    link_id = next((inp.get("link") for inp in node.get("inputs", []) if inp.get("name") == socket), None)
    assert link_id is not None, (node["type"], socket)
    current = by_id[links[link_id][1]]
    seen: set[int] = set()
    while current["type"] not in stop_types:
        assert current["id"] not in seen
        seen.add(current["id"])
        linked = [inp["link"] for inp in current.get("inputs", []) if inp.get("link") is not None]
        assert len(linked) == 1, current
        current = by_id[links[linked[0]][1]]
    return current


def test_testing_scail2_and_ltx_workflows_route_distinct_masks_with_matching_channels(tmp_path):
    """SCAIL-2's synthetic reference is blue on black while LTX's guide mask stays red-channel grayscale."""
    import json

    import numpy as np
    from PIL import Image

    generated = REPO / "tests" / "fixtures" / "workflows" / "generated"
    scail_doc = json.loads((generated / "dgx-monarch-test-wan-scail2.json").read_text(encoding="utf-8"))
    ltx_doc = json.loads((generated / "dgx-monarch-test-ltx25-guide-mask.json").read_text(encoding="utf-8"))

    scail_node = next(n for n in scail_doc["nodes"] if n["type"] == "WanSCAILToVideo")
    assert scail_node["widgets_values"][-1] is True  # replacement_mode
    scail_drive = _walk_to_loader(scail_doc, scail_node, "pose_video_mask", ("LoadVideo",))
    scail_ref = _walk_to_loader(scail_doc, scail_node, "reference_image_mask", ("LoadImage",))
    scail_drive_name = scail_drive["widgets_values"][0]
    scail_ref_name = scail_ref["widgets_values"][0]

    ltx_guide = next(n for n in ltx_doc["nodes"] if n["type"] == "LTXVAddGuide")
    ltx_to_mask = _walk_to_loader(ltx_doc, ltx_guide, "attention_mask", ("ImageToMask",))
    assert ltx_to_mask["widgets_values"][0] == "red"
    ltx_loader = _walk_to_loader(ltx_doc, ltx_to_mask, "image", ("LoadImage",))
    ltx_mask_name = ltx_loader["widgets_values"][0]

    assert scail_ref_name == "dgxm_test_scail2_mask.png"
    assert scail_drive_name == "dgxm_test_mask.mp4"
    assert ltx_mask_name == "dgxm_test_portrait_mask.png"
    assert scail_ref_name != ltx_mask_name

    jobs = dict(media.JOBS)
    assert {scail_drive_name, scail_ref_name, ltx_mask_name} <= set(jobs)

    # Write and inspect both synthetic PNG masks numerically in tmp_path.
    ltx_path = tmp_path / ltx_mask_name
    scail_ref_path = tmp_path / scail_ref_name
    jobs[ltx_mask_name](str(ltx_path))
    jobs[scail_ref_name](str(scail_ref_path))

    with Image.open(ltx_path) as image:
        ltx_rgb = np.asarray(image.convert("RGB"), dtype=int)
    height, width = ltx_rgb.shape[:2]
    assert ltx_rgb[4, 4].max() <= 25
    ltx_center = ltx_rgb[height // 2, width // 2]
    assert ltx_center[0] >= 230 and ltx_center[0] == ltx_center[1] == ltx_center[2]
    assert int(ltx_center[0]) - int(ltx_rgb[4, 4, 0]) >= 205

    with Image.open(scail_ref_path) as image:
        scail_rgb = np.asarray(image.convert("RGB"), dtype=int)
    s_height, s_width = scail_rgb.shape[:2]
    assert scail_rgb[4, 4].max() <= 25
    scail_center = scail_rgb[s_height // 2, s_width // 2]
    assert scail_center[0] <= 25 and scail_center[1] <= 25 and scail_center[2] >= 230

    # Check the synthetic driving video frames share the same blue identity on a white ground.
    frames = list(media._mask_frames())
    assert len(frames) == media.FRAMES
    v_width, v_height = media.VIDEO
    box_w, box_h = v_width // 4, v_height // 2
    top = (v_height - box_h) // 2
    for index in (0, len(frames) // 2, len(frames) - 1):
        frame = frames[index].astype(int)
        assert frame[4, 4].min() >= 230
        left = int(index / (media.FRAMES - 1) * (v_width - box_w))
        subject = frame[top + box_h // 2, left + box_w // 2]
        assert subject[0] <= 25 and subject[1] <= 25 and subject[2] >= 230


def test_concurrent_writers_for_one_fixture_use_distinct_partials_and_leave_clean_target(tmp_path):
    """Two threads writing the same fixture simultaneously never collide on one partial."""
    import threading

    barrier = threading.Barrier(2)
    partials: list[str] = []
    errors: list[BaseException] = []
    target = tmp_path / "dgxm_test_scail2_mask.png"

    def run_writer(payload: bytes) -> None:
        def write(partial: str) -> None:
            partials.append(partial)
            Path(partial).write_bytes(payload)
            barrier.wait(timeout=5.0)

        try:
            media.write_whole(str(target), write)
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run_writer, args=(b"writer-a",)),
        threading.Thread(target=run_writer, args=(b"writer-b",)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive()
    assert not errors
    assert len(set(partials)) == 2
    assert target.read_bytes() in (b"writer-a", b"writer-b")
    assert [p.name for p in tmp_path.iterdir()] == ["dgxm_test_scail2_mask.png"]
