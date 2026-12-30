"""The sweep converter keeps every edge connected and the graph folder current.

A Reroute and a bypassed node are not in the API prompt, so an edge through
one reads the node behind it; a shape whose answer the page takes from the
node's schema names its node at conversion. A template that does not
convert, or left its folder, leaves no graph behind for the matrix to derive
cells from, and the matrix's convert form stops on a failure. CPU only: no
driver, no ComfyUI import.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmark.sweep import convert, driver, matrix  # noqa: E402

from dgx_monarch.studio.widget_values import bypassed_input  # noqa: E402


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("a test reached the network")
    monkeypatch.setattr(driver, "_open", refuse)


def _names(_node_class: str) -> list[str]:
    return []


def _node(node_id, kind, inputs=(), outputs=(), mode=0):
    return {"id": node_id, "type": kind, "mode": mode, "widgets_values": [],
            "inputs": [{"name": name, "type": kind_, "link": link} for name, kind_, link in inputs],
            "outputs": [{"name": kind_.lower(), "type": kind_} for kind_ in outputs]}


def _loader_to_sampler(middle: list[dict], links: list[list]) -> dict:
    nodes = [_node(1, "Loader", outputs=("MODEL", "CLIP")), *middle,
             _node(9, "Sampler", inputs=(("model", "MODEL", links[-1][0]),))]
    return {"nodes": nodes, "links": links}


def test_an_edge_through_reroutes_reads_the_node_behind_them():
    ui = _loader_to_sampler(
        [_node(2, "Reroute", inputs=(("", "*", 10),), outputs=("MODEL",)),
         _node(3, "Reroute", inputs=(("", "*", 11),), outputs=("MODEL",))],
        [[10, 1, 0, 2, 0, "MODEL"], [11, 2, 0, 3, 0, "MODEL"], [12, 3, 0, 9, 0, "MODEL"]])
    api = convert.convert(ui, _names)
    assert sorted(api) == ["1", "9"]
    assert api["9"]["inputs"]["model"] == ["1", 0]


def test_an_edge_through_a_bypassed_node_reads_its_input_of_the_output_type():
    ui = _loader_to_sampler(
        [_node(2, "LoraLoader", mode=4, inputs=(("model", "MODEL", 10), ("clip", "CLIP", 11)),
               outputs=("MODEL", "CLIP"))],
        [[10, 1, 0, 2, 0, "MODEL"], [11, 1, 1, 2, 1, "CLIP"], [12, 2, 0, 9, 0, "MODEL"]])
    api = convert.convert(ui, _names)
    assert sorted(api) == ["1", "9"]
    assert api["9"]["inputs"]["model"] == ["1", 0]


def test_a_bypass_with_no_single_input_of_its_output_type_is_named():
    ui = _loader_to_sampler(
        [_node(2, "Blend", mode=4, inputs=(("a", "MODEL", 10), ("b", "MODEL", 11)),
               outputs=("MODEL",))],
        [[10, 1, 0, 2, 0, "MODEL"], [11, 1, 0, 2, 1, "MODEL"], [12, 2, 0, 9, 0, "MODEL"]])
    with pytest.raises(ValueError, match=r"node 2 \(Blend\) is bypassed"):
        convert.convert(ui, _names)


@pytest.mark.parametrize("inputs", [
    (("a", "MODEL", None), ("b", "MODEL", 11)),  # the page hands on a, which has no wire
    (("any", "*", 10), ("b", "MODEL", 11)),  # and here the input that takes any type
    (("a", "MODEL", None),),
], ids=["first unwired", "takes any type", "one unwired"])
def test_a_bypass_never_hands_on_another_input_than_the_page(inputs):
    ui = _loader_to_sampler([_node(2, "Blend", mode=4, inputs=inputs, outputs=("MODEL",))],
                            [[10, 1, 0, 2, 0, "MODEL"], [11, 1, 0, 2, 1, "MODEL"], [12, 2, 0, 9, 0, "MODEL"]])
    with pytest.raises(ValueError, match=r"node 2 \(Blend\) is bypassed"):
        convert.convert(ui, _names)


def test_a_bypass_converts_as_the_page_does_or_not_at_all():
    """Every shape of up to three wired inputs, one output and its reader, against the rule Studio compiles by."""
    kinds = ("MODEL", "CLIP", "*", "MODEL,CLIP")
    other, refused, same = [], 0, 0
    for inputs in (some for count in (1, 2, 3) for some in itertools.product(kinds, repeat=count)):
        nodes = [_node(100 + place, "Source", outputs=(kind,)) for place, kind in enumerate(inputs)]
        links = [[10 + place, 100 + place, 0, 2, place, kind] for place, kind in enumerate(inputs)]
        wired = [(f"i{place}", kind, 10 + place) for place, kind in enumerate(inputs)]
        for output, reader, slot in itertools.product(kinds, kinds, (0, 1)):
            ui = {"nodes": [*nodes, _node(2, "Mid", mode=4, inputs=wired, outputs=("X",) * slot + (output,)),
                            _node(9, "End", inputs=(("x", reader, 50),))],
                  "links": [*links, [50, 2, slot, 9, 0, output]]}
            page = bypassed_input([(name, kind) for name, kind, _ in wired], output, slot, reader)
            try:
                read = convert.convert(ui, _names)["9"]["inputs"]["x"]
            except ValueError as named:
                assert "node 2 (Mid) is bypassed" in str(named)
                refused += 1
                continue
            same += 1
            if page is None or read != [str(100 + page), 0]:
                other.append((inputs, output, slot, reader, read, page))
    assert other == [] and refused and same


@pytest.mark.parametrize("rerouted", [False, True])
def test_a_bypass_read_by_an_input_of_any_type_goes_by_place(rerouted):
    links = [[10, 1, 1, 2, 0, "CLIP"], [11, 1, 0, 2, 1, "MODEL"], [12, 2, 0, 3 if rerouted else 9, 0, "*"]]
    middle = [_node(2, "Pick", mode=4, inputs=(("clip", "CLIP", 10), ("model", "MODEL", 11)), outputs=("MODEL",))]
    if rerouted:
        middle.append(_node(3, "Reroute", inputs=(("", "*", 12),), outputs=("*",)))
        links.append([13, 3, 0, 9, 0, "*"])
    ui = _loader_to_sampler(middle, links)
    assert convert.convert(ui, _names)["9"]["inputs"]["model"] == ["1", 0]
    ui["nodes"][-1]["inputs"][0]["type"] = "*"  # the page hands this reader the clip
    with pytest.raises(ValueError, match=r"node 2 \(Pick\) is bypassed"):
        convert.convert(ui, _names)


def test_a_primitives_value_does_not_pass_a_bypassed_node():
    primitive = _node(1, "PrimitiveNode", outputs=("INT",)) | {"widgets_values": [42, "fixed"]}
    ui = {"nodes": [primitive, _node(2, "Double", mode=4, inputs=(("n", "INT", 10),), outputs=("INT",)),
                    _node(9, "Sampler", inputs=(("seed", "INT", 11),))],
          "links": [[10, 1, 0, 2, 0, "INT"], [11, 2, 0, 9, 0, "INT"]]}
    with pytest.raises(ValueError, match="a PrimitiveNode's value does not pass it"):
        convert.convert(ui, _names)


def test_a_muted_node_that_feeds_a_live_one_is_named():
    ui = _loader_to_sampler(
        [_node(2, "ModelPatch", mode=2, inputs=(("model", "MODEL", 10),), outputs=("MODEL",))],
        [[10, 1, 0, 2, 0, "MODEL"], [11, 2, 0, 9, 0, "MODEL"]])
    with pytest.raises(ValueError, match=r"node 2 \(ModelPatch\) is muted"):
        convert.convert(ui, _names)


def test_a_muted_node_nothing_reads_is_left_out():
    ui = {"nodes": [_node(1, "Loader", outputs=("MODEL",)),
                    _node(2, "Preview", mode=2, inputs=(("model", "MODEL", 10),))],
          "links": [[10, 1, 0, 2, 0, "MODEL"]]}
    assert sorted(convert.convert(ui, _names)) == ["1"]


def test_a_link_the_workflow_does_not_hold_is_named():
    ui = {"nodes": [_node(9, "Sampler", inputs=(("model", "MODEL", 77),))], "links": []}
    with pytest.raises(ValueError, match="link 77"):
        convert.convert(ui, _names)


def _primitive_into_seed(values: list) -> dict:
    primitive = _node(5, "PrimitiveNode", outputs=("INT",))
    primitive["widgets_values"] = values
    sampler = _node(9, "Sampler", inputs=(("seed", "INT", 20),))
    sampler["inputs"][0]["widget"] = {"name": "seed"}
    sampler["widgets_values"] = [7, "fixed"]
    return {"nodes": [primitive, sampler], "links": [[20, 5, 0, 9, 0, "INT"]]}


def test_a_primitive_node_is_folded_into_the_widget_it_feeds():
    api = convert.convert(_primitive_into_seed([42, "randomize"]), lambda _class: ["seed"])
    assert sorted(api) == ["9"]
    assert api["9"]["inputs"]["seed"] == 42


@pytest.mark.parametrize("values", [[], [1, 2, 3], [5, "sideways"], [[1, 2]]])
def test_a_primitive_node_the_converter_cannot_fold_is_named(values):
    with pytest.raises(ValueError, match=r"node 5 \(PrimitiveNode\)"):
        convert.convert(_primitive_into_seed(values), lambda _class: ["seed"])


@pytest.mark.parametrize("values", [
    ["16:9"], ["16:9", "fixed"], ["16:9", "increment-wrap"], ["16:9", "fixed", ""], ["16:9", "increment-wrap", "/9/"],
    [], ["16:9", "sideways"], ["16:9", "", "fixed"], ["16:9", "fixed", "", ""],
])
def test_the_converter_and_studio_read_a_saved_primitive_alike(values):
    """A combo's primitive keeps a control of its own and, behind it, the text that filters its choices."""
    from dgx_monarch.studio.widget_values import saved_primitive

    def answer(read):
        try:
            return read()
        except ValueError:
            return "refused"

    converted = answer(lambda: convert.convert(_primitive_into_seed(values), lambda _class: ["seed"])["9"]["inputs"]["seed"])
    assert converted == answer(lambda: saved_primitive({"widgets_values": values}))


def _template(path: Path, kind: str = "Loader") -> None:
    path.write_text(json.dumps({"nodes": [_node(1, kind)], "links": []}))


def test_a_failed_or_removed_template_leaves_no_graph_behind(tmp_path):
    templates, out = tmp_path / "templates", tmp_path / "graphs"
    templates.mkdir()
    _template(templates / "kept.json")
    (templates / "broken.json").write_text(json.dumps({"no_nodes_key": True}))
    out.mkdir()
    for stem in ("kept", "broken", "removed"):
        (out / f"{stem}.json").write_text("{}")
    graphs, failed = convert.convert_dir([templates], out, _names)
    assert sorted(graphs) == ["kept"]
    assert [line.split(":")[0] for line in failed] == ["broken"]
    assert sorted(path.name for path in out.glob("*.json")) == ["kept.json"]


def test_an_absent_template_folder_is_a_failure_and_removes_nothing_it_cannot_renew(tmp_path):
    present, absent, out = tmp_path / "present", tmp_path / "absent", tmp_path / "graphs"
    present.mkdir()
    _template(present / "kept.json")
    (present / "broken.json").write_text(json.dumps({"no_nodes_key": True}))
    out.mkdir()
    for stem in ("kept", "broken", "from_absent"):
        (out / f"{stem}.json").write_text("{}")
    graphs, failed = convert.convert_dir([present, absent], out, _names)
    assert sorted(graphs) == ["kept"]
    assert any("absent" in line and "folder" in line for line in failed)
    # A template that failed is stale for certain; a graph whose folder could
    # not be read may still be current, so it stays for the next conversion.
    assert sorted(path.name for path in out.glob("*.json")) == ["from_absent.json", "kept.json"]


def test_a_run_whose_cells_name_a_removed_graph_stops_before_the_fleet(tmp_path, monkeypatch,
                                                                       capsys):
    # convert removed the graph of a template that failed, and cells.jsonl was
    # not derived again: the runner names it before it recycles anything.
    from benchmark.sweep import run

    out = tmp_path / "out"
    (out / "graphs").mkdir(parents=True)
    (out / "graphs" / "kept.json").write_text("{}")
    cell = {"id": "abc", "session": "cluster", "sampled_out": False, "label": "render",
            "klass": "image", "waiver": False, "waiver_guards": [],
            "reference": {"kind": "none"}}
    (out / "cells.jsonl").write_text("\n".join(json.dumps(dict(cell, id=i, template=t))
                                               for i, t in (("a1", "kept"), ("b2", "gone"))))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      'attach_pace_s = 1.0\n')

    def no_fleet(*_args, **_kwargs):
        raise AssertionError("the runner touched the fleet")

    monkeypatch.setattr(run, "session_pin", lambda config: {})
    monkeypatch.setattr(run, "recycle", no_fleet)
    monkeypatch.setattr(run, "run_cell", no_fleet)
    assert run.main(["--config", str(config), "--session", "cluster"]) == 1
    assert "no converted graph for gone" in capsys.readouterr().out
    summary = json.loads((out / "run_summary_cluster.json").read_text())
    assert summary["missing_graphs"] == ["gone"]


def test_the_convert_form_of_the_matrix_stops_on_a_failed_template(tmp_path, monkeypatch, capsys):
    templates, out = tmp_path / "templates", tmp_path / "out"
    templates.mkdir()
    (templates / "broken.json").write_text(json.dumps({"no_nodes_key": True}))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      f'template_dirs = ["{templates}"]\nattach_pace_s = 1.0\n')
    monkeypatch.setattr(convert, "widget_source", lambda driver_url: (_names, "repo"))

    def no_build(*_args, **_kwargs):
        raise AssertionError("the matrix derived cells after a failed conversion")

    monkeypatch.setattr(matrix, "build_cells", no_build)
    assert matrix.main(["--config", str(config), "--convert"]) == 1
    assert "broken" in capsys.readouterr().err
    assert not (out / "cells.jsonl").exists()


def test_a_reroute_cycle_is_refused_by_node():
    ui = {
        "nodes": [
            _node(2, "Reroute", inputs=(("", "*", 10),), outputs=("MODEL",)),
            _node(3, "Reroute", inputs=(("", "*", 11),), outputs=("MODEL",)),
            _node(9, "Sampler", inputs=(("model", "MODEL", 11),)),
        ],
        "links": [
            [10, 3, 0, 2, 0, "MODEL"],
            [11, 2, 0, 3, 0, "MODEL"],
        ],
    }
    with pytest.raises(ValueError, match="loop or run too deep"):
        convert.convert(ui, _names)


MALFORMED_WORKFLOWS = [
    ("root_list", []),
    ("null_nodes", {"nodes": None, "links": []}),
    ("null_node_entry", {"nodes": [None], "links": []}),
    ("bad_node_inputs", {"nodes": [{"id": 1, "type": "Loader", "inputs": "bad"}], "links": []}),
    ("bad_node_slot", {"nodes": [{"id": 1, "type": "Loader", "inputs": [None]}], "links": []}),
    ("bad_widgets", {"nodes": [{"id": 1, "type": "Loader", "widgets_values": 7}], "links": []}),
    ("bad_link", {"nodes": [_node(1, "Loader")], "links": [123]}),
]


@pytest.mark.parametrize(("case_name", "payload"), MALFORMED_WORKFLOWS)
def test_malformed_workflows_fail_cleanly_remove_stale_graphs_and_preserve_neighbors(
        tmp_path, monkeypatch, capsys, case_name, payload):
    with pytest.raises(ValueError):
        convert.convert(payload, _names)

    templates, out = tmp_path / "templates", tmp_path / "out"
    graphs_dir = out / "graphs"
    templates.mkdir()
    graphs_dir.mkdir(parents=True)
    _template(templates / "good.json")
    (templates / f"{case_name}.json").write_text(json.dumps(payload))
    for stem in ("good", case_name, "deleted"):
        (graphs_dir / f"{stem}.json").write_text(json.dumps({"1": {"class_type": "Old", "inputs": {}}}))

    graphs, failed = convert.convert_dir([templates], graphs_dir, _names)
    assert sorted(graphs) == ["good"]
    assert [line.split(":")[0] for line in failed] == [case_name]
    assert sorted(p.name for p in graphs_dir.glob("*.json")) == ["good.json"]

    # Re-seed stale graphs and exercise both standalone convert.main and combined matrix --convert.
    for stem in (case_name, "deleted"):
        (graphs_dir / f"{stem}.json").write_text(json.dumps({"1": {"class_type": "Old", "inputs": {}}}))
    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
                      f'template_dirs = ["{templates}"]\nattach_pace_s = 1.0\n')
    monkeypatch.setattr(convert, "widget_source", lambda driver_url: (_names, "repo"))
    assert convert.main(["--config", str(config), "--source", "repo"]) == 1
    assert case_name in capsys.readouterr().out
    assert sorted(p.name for p in graphs_dir.glob("*.json")) == ["good.json"]

    for stem in (case_name, "deleted"):
        (graphs_dir / f"{stem}.json").write_text(json.dumps({"1": {"class_type": "Old", "inputs": {}}}))
    assert matrix.main(["--config", str(config), "--convert"]) == 1
    assert case_name in capsys.readouterr().err
    assert sorted(p.name for p in graphs_dir.glob("*.json")) == ["good.json"]
    assert not (out / "cells.jsonl").exists()


def test_standalone_matrix_rebuild_drops_cells_for_failed_and_deleted_templates(
        tmp_path, monkeypatch):
    templates, out = tmp_path / "templates", tmp_path / "out"
    graphs_dir = out / "graphs"
    templates.mkdir()
    graphs_dir.mkdir(parents=True)

    def ui_with_unet(unet_name: str) -> dict:
        return {
            "nodes": [
                {"id": 1, "type": "DGXMonarchInit", "mode": 0, "inputs": [],
                 "outputs": [{"name": "mesh", "type": "DGXM_MESH"}],
                 "widgets_values": ["local", "auto", "TORCH_FLASH", "default", "off", "default", 0, "default"]},
                {"id": 2, "type": "DGXMonarchUNETLoader", "mode": 0, "inputs": [],
                 "outputs": [{"name": "model", "type": "MODEL"}],
                 "widgets_values": [unet_name, "default"]},
                {"id": 3, "type": "KSampler", "mode": 0,
                 "inputs": [{"name": "model", "type": "MODEL", "link": 1}],
                 "outputs": [{"name": "latent", "type": "LATENT"}],
                 "widgets_values": [1, "fixed", 4, 1.0, "euler", "normal", 1.0]},
            ],
            "links": [[1, 2, 0, 3, 0, "MODEL"]],
        }

    def widget_order(node_class: str) -> list[str]:
        return {
            "DGXMonarchInit": ["mode", "preset", "attention", "precision", "auto_gate", "comfy_managed", "gpus_per_host", "compile"],
            "DGXMonarchUNETLoader": ["unet_name", "weight_dtype"],
            "KSampler": ["seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"],
        }.get(node_class, [])

    import struct

    def write_flux_safetensors(path: Path) -> None:
        header = json.dumps({
            "double_blocks.0.img_attn.qkv.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
            "single_blocks.0.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [8, 16]},
            "vector_in.a.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [16, 24]},
        }).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 24)

    models = tmp_path / "comfy" / "models" / "diffusion_models"
    models.mkdir(parents=True)
    for stem in ("good", "broken", "deleted"):
        write_flux_safetensors(models / f"{stem}_bf16.safetensors")
        (templates / f"{stem}.json").write_text(json.dumps(ui_with_unet(f"{stem}_bf16.safetensors")))
    config_path = tmp_path / "sweep.toml"
    config_path.write_text(
        f'out_dir = "{out}"\ncomfy_dir = "{tmp_path / "comfy"}"\n'
        f'model_dir = "{models}"\ntemplate_dirs = ["{templates}"]\n'
        'image_presets = ["single"]\nvideo_presets = ["single"]\n'
        'image_attention = ["TORCH_FLASH"]\nvideo_attention = ["TORCH_FLASH"]\n'
        'attach_pace_s = 1.0\n')
    monkeypatch.setattr(convert, "widget_source", lambda driver_url: (widget_order, "repo"))
    assert matrix.main(["--config", str(config_path), "--convert"]) == 0
    initial_templates = {json.loads(line)["template"] for line in (out / "cells.jsonl").read_text().splitlines()}
    assert initial_templates == {"good", "broken", "deleted"}

    # Break one template and delete another; conversion cleans stale graphs, and standalone rebuild drops their cells.
    (templates / "broken.json").write_text(json.dumps({"nodes": None, "links": []}))
    (templates / "deleted.json").unlink()
    assert convert.main(["--config", str(config_path), "--source", "repo"]) == 1
    assert sorted(p.name for p in graphs_dir.glob("*.json")) == ["good.json"]

    assert matrix.main(["--config", str(config_path)]) == 0
    rebuilt_templates = {json.loads(line)["template"] for line in (out / "cells.jsonl").read_text().splitlines()}
    assert rebuilt_templates == {"good"}


def test_a_driver_without_the_pack_falls_back_to_the_repo_order(tmp_path, monkeypatch, capsys):
    # ComfyUI answers {} for a class it did not load, so a driver whose pack
    # failed to import answers, and still knows no widget order.
    monkeypatch.setattr(driver, "get", lambda *_args, **_kwargs: {})
    names, source = convert.widget_source("http://127.0.0.1:9")
    assert source == "repo" and names("DGXMonarchInit")

    config = tmp_path / "sweep.toml"
    config.write_text(f'out_dir = "{tmp_path / "out"}"\ncomfy_dir = "{tmp_path}"\n'
                      'template_dirs = []\n')
    with pytest.raises(SystemExit) as caught:
        convert.main(["--config", str(config), "--source", "driver"])
    assert caught.value.code == 2
    assert "did not answer /object_info for DGXMonarchInit" in capsys.readouterr().err
