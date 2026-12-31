"""The recorded-schema builder keeps no file name a bundled workflow does not reference.

tests/fixtures/studio/build_object_info_bundled.py trims a recorded /object_info
before it becomes the committed fixture. A driver lists every file in its input
and model folders, private names included, and ComfyUI's image, audio and video
loaders accept more types than the builder's FILE_SUFFIX names. Any choice that
looks like a file, by a short extension or a slash, must go unless a workflow
references it. The builder also lists the stock classes Studio's text-through
rule needs a row for. CPU only.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "dgxm_build_object_info_bundled", ROOT / "tests/fixtures/studio/build_object_info_bundled.py")
assert _SPEC and _SPEC.loader
builder = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(builder)


def test_planted_file_names_of_unlisted_types_do_not_enter_the_fixture():
    recording = {
        "LoadImage": {"input": {"required": {"image": [
            ["example.png", "planted_private_scan.tif", "planted_holiday.HEIC", "planted/sub/folder.png",
             "planted_extensionless_upload"],
            {"image_upload": True}]}}, "output": ["IMAGE", "MASK"]},
        "LoadAudio": {"input": {"required": {"audio": [
            ["reference_audio.mp3", "planted_voice_memo.m4a", "planted_raw_audio"],
            {"audio_upload": True}]}}, "output": ["AUDIO"]},
        "LoadModel": {"input": {"required": {"model": [
            ["public_model.safetensors", "planted_private.gguf", "default"], {}],
            "sampler": [["euler", "dpmpp_2m"], {}]}}, "output": ["MODEL"]},
    }
    workflows = [{"workflow": {"nodes": [
        {"type": "LoadImage", "widgets_values": ["example.png", "image"]},
        {"type": "LoadAudio", "widgets_values": ["reference_audio.mp3"]},
        {"type": "LoadModel", "widgets_values": ["public_model.safetensors", "euler"]},
    ]}}]
    fixture = builder.build(recording, workflows)
    assert fixture["LoadImage"]["input"]["required"]["image"][0] == ["example.png"]
    assert fixture["LoadAudio"]["input"]["required"]["audio"][0] == ["reference_audio.mp3"]
    # Non-upload file lists keep non-file modes and ordinary enums stay whole.
    assert fixture["LoadModel"]["input"]["required"]["model"][0] == ["public_model.safetensors", "default"]
    assert fixture["LoadModel"]["input"]["required"]["sampler"][0] == ["euler", "dpmpp_2m"]
    assert "planted" not in repr(fixture)


def test_a_list_of_files_of_one_unlisted_type_is_trimmed_too():
    def kept(*choices, names=()):
        recording = {"Load": {"input": {"required": {
            "plain": [list(choices), {}], "combo": ["COMBO", {"options": list(choices)}]}}, "output": []}}
        workflows = [{"workflow": {"nodes": [{"type": "Load", "widgets_values": list(names)}]}}]
        fields = builder.build(recording, workflows)["Load"]["input"]["required"]
        assert fields["plain"][0] == fields["combo"][1]["options"]
        return fields["plain"][0]

    assert "planted" not in repr(kept("planted_a.tif", "planted_b.m4a"))
    assert kept("planted_a.tif", "public.tif", names=["public.tif"])[0] == "public.tif"
    for whole in (["euler", "dpmpp_2m"], ["1.0", "1.5"], ["v1.1", "v2"], ["default", "planted.tif"], []):
        assert kept(*whole) == whole  # an ordinary list, or one that names modes beside a word like a file


def test_upload_fields_are_trimmed_independently_of_filename_suffixes():
    """Upload inputs with unknown-only, extensionless, nested dynamic-combo, or mixed choices strip
    every unreferenced name while keeping referenced public choices and leaving ordinary enums intact."""
    recording = {
        "UnknownOnlyUpload": {
            "input": {"required": {
                "image": [["private_scan.tif", "private_photo.HEIC"], {"image_upload": True}],
                "mode": [["fast", "accurate"], {}],
            }},
            "output": ["IMAGE"],
        },
        "ExtensionlessUpload": {
            "input": {"required": {
                "clip": ["COMBO", {"options": ["public_ref", "private_unlisted_a", "private_unlisted_b"],
                                   "video_upload": True}],
            }},
            "output": ["VIDEO"],
        },
        "NestedDynamicUpload": {
            "input": {"required": {
                "source": ["COMFY_DYNAMICCOMBO_V3", {"default": "file", "options": [
                    {"key": "file", "inputs": {"required": {
                        "asset": [["keep_asset", "private_nested_item", "private_nested.raw"],
                                  {"audio_upload": True, "default": "keep_asset"}],
                        "quality": [["low", "high"], {}],
                    }}},
                ]}],
            }},
            "output": ["AUDIO"],
        },
        "NestedAutogrowUpload": {
            "input": {"required": {
                "items": ["COMFY_AUTOGROW_V3", {"template": {"input": {"required": {
                    "clip": ["COMBO", {"options": ["keep_auto", "private_auto_raw"],
                                       "video_upload": True, "default": "keep_auto"}],
                }}}}],
            }},
            "output": ["VIDEO"],
        },
    }
    workflows = [{"workflow": {"nodes": [
        {"type": "UnknownOnlyUpload", "widgets_values": ["fast"]},
        {"type": "ExtensionlessUpload", "widgets_values": ["public_ref"]},
        {"type": "NestedDynamicUpload", "widgets_values": ["file", "keep_asset", "high"]},
        {"type": "NestedAutogrowUpload", "widgets_values": ["keep_auto"]},
    ]}}]
    fixture = builder.build(recording, workflows)
    assert fixture["UnknownOnlyUpload"]["input"]["required"]["image"][0] == ["placeholder.bin"]
    assert fixture["UnknownOnlyUpload"]["input"]["required"]["mode"][0] == ["fast", "accurate"]
    assert fixture["ExtensionlessUpload"]["input"]["required"]["clip"][1]["options"] == ["public_ref"]
    nested_req = fixture["NestedDynamicUpload"]["input"]["required"]["source"][1]["options"][0]["inputs"]["required"]
    assert nested_req["asset"][0] == ["keep_asset"]
    assert nested_req["quality"][0] == ["low", "high"]
    autogrow_req = fixture["NestedAutogrowUpload"]["input"]["required"]["items"][1]["template"]["input"]["required"]
    assert autogrow_req["clip"][1]["options"] == ["keep_auto"]
    assert "private" not in repr(fixture)


def test_nested_upload_defaults_outside_trimmed_choices_are_rejected():
    """Planted private defaults inside COMFY_DYNAMICCOMBO_V3 and COMFY_AUTOGROW_V3 uploads fail build()."""
    import pytest

    dynamic_recording = {
        "DynDefault": {
            "input": {"required": {
                "source": ["COMFY_DYNAMICCOMBO_V3", {"options": [
                    {"key": "file", "inputs": {"required": {
                        "asset": [["keep_asset", "private_secret.png"],
                                  {"image_upload": True, "default": "private_secret.png"}],
                    }}},
                ]}],
            }},
            "output": ["IMAGE"],
        },
    }
    autogrow_recording = {
        "GrowDefault": {
            "input": {"required": {
                "items": ["COMFY_AUTOGROW_V3", {"template": {"input": {"required": {
                    "clip": ["COMBO", {"options": ["keep_auto", "private_secret.mp4"],
                                       "video_upload": True, "default": "private_secret.mp4"}],
                }}}}],
            }},
            "output": ["VIDEO"],
        },
    }
    selector_recording = {
        "DynSelectorDefault": {
            "input": {"required": {
                "source": ["COMFY_DYNAMICCOMBO_V3", {"default": "private_secret.png", "options": [
                    {"key": "file", "inputs": {"required": {
                        "asset": [["keep_asset"], {"image_upload": True}],
                    }}},
                ]}],
            }},
            "output": ["IMAGE"],
        },
    }
    with pytest.raises(SystemExit, match="a default left its trimmed choice list"):
        builder.build(dynamic_recording, [{"workflow": {"nodes": [{"type": "DynDefault", "widgets_values": ["keep_asset"]}]}}])
    with pytest.raises(SystemExit, match="a default left its trimmed choice list"):
        builder.build(autogrow_recording, [{"workflow": {"nodes": [{"type": "GrowDefault", "widgets_values": ["keep_auto"]}]}}])
    with pytest.raises(SystemExit, match="a default left its trimmed choice list"):
        builder.build(selector_recording, [{"workflow": {"nodes": [{"type": "DynSelectorDefault", "widgets_values": ["file", "keep_asset"]}]}}])


def test_a_dynamic_groups_file_list_is_trimmed_like_any_other():
    recording = {"Rows": {"input": {"required": {"loras": ["COMFY_DYNAMICGROUP_V3", {"min": 1, "max": 20, "template": {
        "required": {"lora_name": ["COMBO", {"options": ["private_name.safetensors", "public.safetensors"]}],
                     "enabled": ["BOOLEAN", {"default": True}]}}}]}}, "output": ["CLIP"]}}
    workflow = {"nodes": [{"type": "Rows", "widgets_values": [1, "public.safetensors", True]}]}
    built = builder.build(recording, [{"workflow": workflow}])
    template = built["Rows"]["input"]["required"]["loras"][1]["template"]
    assert template["required"]["lora_name"][1]["options"] == ["public.safetensors"]


def test_the_stock_text_class_list_keeps_stock_classes_with_text_in_and_text_out(tmp_path):
    text = ["STRING", {"multiline": True}]
    recording = {
        "StockText": {"python_module": "comfy_extras.nodes_string", "output": ["STRING"],
                      "input": {"required": {"string": text, "key": ["STRING", {}], "count": ["INT", {}]}}},
        "StockEncode": {"python_module": "nodes", "output": ["CONDITIONING"],
                        "input": {"required": {"text": text}}},
        "StockCloud": {"python_module": "comfy_api_nodes.nodes_x", "output": ["VIDEO", "STRING"],
                       "input": {"required": {"model": ["COMFY_DYNAMICCOMBO_V3", {"options": [
                           {"key": "a", "inputs": {"required": {"prompt": text}}},
                           {"key": "b", "inputs": {"required": {"prompt": ["STRING", {}]}}}]}],
                           "values": ["COMFY_AUTOGROW_V3", {"template": {"input": {"required": {
                               "value": ["STRING", {}]}}, "names": ["a", "b"]}}]}}},
        "StockLength": {"python_module": "comfy_extras.nodes_string", "output": ["INT"],
                        "input": {"required": {"string": text}}},
        "StockLatent": {"python_module": "nodes", "output": ["LATENT"], "input": {"required": {}}},
        "PackText": {"python_module": "custom_nodes.pack", "output": ["STRING"],
                     "input": {"required": {"text": text}}},
        "CombosOut": {"python_module": "comfy_extras.nodes_x", "output": [["a", "b"], "STRING"],
                      "input": {"required": {"name": ["STRING", {}]}}},
    }
    classes = builder.stock_text_classes(recording)
    assert classes == {
        "CombosOut": {"name": False},
        "StockCloud": {"model.prompt": True, "values.": False},
        "StockEncode": {"text": True},
        "StockText": {"key": False, "string": True},
    }
    out = tmp_path / "stock_text_classes.json"
    builder.write_stock_text_classes(classes, out)
    assert json.loads(out.read_text())["classes"] == classes


def test_the_committed_stock_text_class_list_is_the_builders_output(tmp_path):
    # The committed list reads back to what the builder writes from it: sorted, one class to a
    # line, so a new recording's change reads as a short diff.
    committed = ROOT / "tests/fixtures/studio/stock_text_classes.json"
    classes = json.loads(committed.read_text())["classes"]
    assert list(classes) == sorted(classes)
    out = tmp_path / "stock_text_classes.json"
    builder.write_stock_text_classes(classes, out)
    assert out.read_text() == committed.read_text()


def _compiled_builder():
    spec = importlib.util.spec_from_file_location(
        "dgxm_build_compiled_template_graphs", ROOT / "tests/fixtures/studio/build_compiled_template_graphs.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_compiled_template_graphs_are_a_fresh_build(tmp_path):
    # Each bundled template compiled as a job's preview compiles it, the form Reuse settings loads;
    # studio/src/fieldPresentation.test.ts names the fields of this form.
    compiled = _compiled_builder()
    graphs = compiled.build(json.loads(compiled.WORKFLOWS.read_text())["workflows"],
                            json.loads(compiled.SCHEMA.read_text()))
    assert len(graphs) == 77
    out = tmp_path / "compiled_template_graphs.json"
    compiled.write(graphs, out)
    assert out.read_text() == (ROOT / "tests/fixtures/studio/compiled_template_graphs.json").read_text(), (
        "a template or the recorded schema changed: run python tests/fixtures/studio/build_compiled_template_graphs.py")


def test_the_compiled_graph_keeps_links_and_empties_text_only():
    compiled = _compiled_builder()
    schema = {"Encode": {"input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP", {}],
                                                "mode": [["a", "b"], {}], "steps": ["INT", {}]}}}}
    prompt = {"5": {"class_type": "Encode", "inputs": {"text": "a red fox", "clip": ["4", 0], "mode": "a",
                                                        "steps": 20}}}
    assert compiled.graph(prompt, schema) == {"5": {"class_type": "Encode",
                                                    "inputs": {"text": "", "clip": ["4", 0]}}}
