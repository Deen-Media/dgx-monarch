"""docs/TROUBLESHOOTING.md and its neighbours say what the code prints, checks and needs."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from dgx_monarch.actor import worker_switches

ROOT = Path(__file__).resolve().parents[1]
# Read here, since a fixture of conftest.py points every test at a file that does not exist.
SWITCH_FILE = worker_switches.FILE.as_posix()
GUIDES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "skills").rglob("*.md"))]


def flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def entry(number: int) -> str:
    text = (ROOT / "docs" / "TROUBLESHOOTING.md").read_text(encoding="utf-8")
    return " ".join(re.split(r"(?m)^(?=## \d+\. )", text)[number].split())


def test_entries_are_numbered_without_a_gap():
    assert all(entry(number).startswith(f"## {number}. ") for number in (2, 51, 53, 54, 101, 124, 136))


def test_the_exit_entry_quotes_the_three_errors_of_a_hook_that_hangs():
    from dgx_monarch import driver_exit

    text = entry(2)
    for words in (driver_exit.STOPPED_HERE, driver_exit.NOT_STARTED.partition(":")[0],
                  f"{driver_exit.REFUSAL_OPENING} this render stops here"):
        assert f'"{words}"' in text, words
    assert "still alive 30 s after the first of them began to wait" in text  # test_exit_entry_hold holds the 30


def test_the_exit_entries_name_the_nodes_with_and_without_a_wrapper():
    """A wrapped method (nodes.refusal_lead) holds at exit; the entries list every other node."""
    from dgx_monarch.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

    bare = {NODE_DISPLAY_NAME_MAPPINGS[key].removesuffix(" (DGX Monarch)") for key, node in NODE_CLASS_MAPPINGS.items()
            if not hasattr(getattr(node, node.FUNCTION), "__wrapped__")}
    sampling = {name for name in bare if name.replace(" ", "").startswith("ModelSampling")}
    guiders = {name for name in bare if name.endswith("Guider")}
    reach_the_mesh = {"DGX Monarch Init", "Cluster Status", "Clear VRAM"}
    assert reach_the_mesh <= bare and len(guiders) == 3
    count = {2: "two", 3: "three", 4: "four", 5: "five"}[len(sampling)]
    for number in (2, 51):
        text = entry(number)
        assert f"the {count} Model Sampling nodes" in text and "and the guiders" in text
        assert [name for name in bare - sampling - guiders - reach_the_mesh if name not in text] == []
    assert "Only the DGX Monarch Init, Cluster Status and Clear VRAM nodes have no wrapper" in entry(2)


@pytest.mark.parametrize("path", GUIDES, ids=lambda path: path.name)
def test_a_node_of_this_pack_carries_the_name_comfyui_shows(path):
    from dgx_monarch.nodes import NODE_DISPLAY_NAME_MAPPINGS

    labels = tuple(name for name in NODE_DISPLAY_NAME_MAPPINGS.values() if name.endswith("(DGX Monarch)"))
    text = flat(path)
    assert [text[max(0, at.end() - 60):at.end()] for at in re.finditer(r"\(DGX Monarch\)", text)
            if not text[:at.end()].endswith(labels)] == []


@pytest.mark.parametrize("path", GUIDES, ids=lambda path: path.name)
def test_a_command_or_setting_to_copy_names_the_default_port(path):
    """ComfyUI serves 8188 unless told otherwise; a copied command must reach it."""
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if "8191" in line and re.search(r"curl|Origin:|^driver = |^Driver: ", line)] == []


@pytest.mark.parametrize("path", [*GUIDES, ROOT / "tools" / "gen_templates.py"], ids=lambda path: path.name)
def test_no_guide_or_note_sends_the_reader_to_a_comfyui_below_the_release_floor(path):
    floor = re.search(r"This release needs ComfyUI 0\.(\d+)\.0 or newer", flat(ROOT / "docs" / "INSTALL.md"))
    assert floor
    text = flat(path)
    assert [at.group() for at in re.finditer(r"[^.|]{0,60}\b0\.(\d+)\.\d+ or newer", text)
            if "ComfyUI" in at.group() and int(at.group(1)) < int(floor.group(1))] == []
    # A commit alone can be older than the floor, so the words that follow it name the floor.
    commits = re.finditer(r"ComfyUI[^.|]{0,20}\b(?=[a-f]*\d)[0-9a-f]{7,40}\b`? or newer(.{0,80})", text)
    assert [at.group() for at in commits if f"0.{floor.group(1)}.0" not in at.group(1)] == []


def test_the_slab_check_entry_says_how_much_is_compared():
    from dgx_monarch import safetensors_header
    from dgx_monarch.actor import slab_certificate as certificate

    text = entry(54)
    assert f"a tensor of up to {certificate.FULL_VERIFY_MAX_BYTES} bytes whole" in text
    assert f"three windows of {certificate.FINGERPRINT_WINDOW} bytes" in text
    assert f"`{certificate.SLAB_CERTIFY_ENV}={certificate.MODE_FULL}`" in text
    refusal = "data range exceeds file size"
    assert f'"{refusal}"' in text and refusal in Path(safetensors_header.__file__).read_text(encoding="utf-8")


def test_the_attach_trace_entry_lists_the_reading_of_a_restart():
    from dgx_monarch import restart_reattach

    assert f"| `{restart_reattach.CHECK_EVENT}` |" in entry(101)


def test_the_studio_entry_names_the_upload_limit():
    from dgx_monarch.studio import media_assets

    size = f"at most {media_assets.UPLOAD_BYTES // 2 ** 20} MiB"
    text = entry(124)
    assert f'"Input images must be {size}."' in text and f"a file of {size}" in text


def test_the_scail_entry_opens_as_the_refusal_does():
    from dgx_monarch.adapters.wan_variants import SCAIL_CFG_PARALLEL_REFUSAL_REASON as reason

    assert f'opens "{reason.partition(":")[0]}"' in entry(136)


@pytest.mark.parametrize("name", ["README.md", "docs/CLUSTER.md", "docs/INSTALL.md", "docs/MODELS.md", "docs/DESIGN.md"])
def test_the_split_decode_is_promised_for_the_nodes_that_split(name):
    """Plain VAE Decode splits on MiniMax H3 alone (vae_decode_families.py), and each guide says so where it offers the key."""
    from dgx_monarch import vae_decode_families as families

    assert families._H3.entries == {families.DECODE, families.DECODE_TILED} and families._TILED == {families.DECODE_TILED}
    text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
    offers = [text[found.start():found.start() + 500] for found in re.finditer(r'worker_vae_decode = "auto"', text)]
    offers = [offer for offer in offers if re.search(r"VAE [Dd]ecode.{0,60}\bsplits?\b", offer)]
    assert offers, f"{name} no longer says which node splits"
    for offer in offers:
        assert "VAE Decode (Tiled) node" in offer and "MiniMax H3" in offer and "plain VAE Decode" in offer.replace("Plain", "plain")
        assert "decode nodes split" not in offer and "VAE Decode and VAE Decode (Tiled) nodes split" not in offer


def test_the_text_length_and_ring_entries_quote_the_refusal_and_the_log_line():
    from dgx_monarch.adapters import cfg_pad_rows

    with pytest.raises(cfg_pad_rows.UnsupportedModelError) as refused:
        cfg_pad_rows.refuse_two_lengths("chroma")
    lengths = "one cfg rank's batch holds more than one real text length"
    assert lengths in str(refused.value) and f'"{lengths}"' in entry(97)
    merge = "yunchang merges the blocks of a ring in a way this release does not know"
    source = (ROOT / "src/dgx_monarch/adapters/ring_merge.py").read_text(encoding="utf-8")
    assert merge in re.sub(r'"\s*\n\s*"', "", source) and f'"{merge}"' in entry(161)


def test_the_update_and_studio_entries_name_the_refused_config_and_the_unsent_prompt():
    package = ROOT / "src/dgx_monarch"
    update = (package / "cli/update_worker_lifecycle.py").read_text(encoding="utf-8")
    for code in ("target_config_refused", "target_config_unread"):
        assert f'"{code}"' in update and f"`{code}`" in entry(118)
    unsent = "The driver was not running, so this prompt was never sent. Start the driver, then retry."
    jobs = re.sub(r'"\s*\n\s*"', "", (package / "studio/jobs.py").read_text(encoding="utf-8"))
    assert unsent in jobs and f'`driver_not_running` ("{unsent}")' in entry(124)


@pytest.mark.parametrize("number, module, words", [
    (11, "actor/comfy_custom_nodes.py", "this ComfyUI build requires its organization's custom-node policy"),
    (72, "adapters/attention_patches.py", "works on the whole token stream"),
])
def test_the_entry_quotes_the_words_of_a_worker(number, module, words):
    source = re.sub(r'"\s*\n\s*f?"', "", (ROOT / "src/dgx_monarch" / module).read_text(encoding="utf-8"))
    assert words in source and f'"{words}"' in entry(number)


def test_the_gate_entry_gives_the_waits_for_a_held_lock():
    from dgx_monarch import file_lock
    from dgx_monarch.actor import store_family

    text, source = entry(35), (ROOT / "src/dgx_monarch/file_lock.py").read_text(encoding="utf-8")
    assert '"waiting up to %.3g s for the lock on ' in source
    assert f"`waiting up to {file_lock.WRITE_DEADLINE_S:g} s for the lock on`" in text
    assert f"{file_lock.WRITE_DEADLINE_S:g} s for a row of the Gate ledger and for a consent" in text
    assert f"{store_family._MEMO_LOCK_DEADLINE_S:g} s for the memo of model families" in text


def test_the_wandancer_entry_names_sizes_the_check_refuses_and_takes():
    from dgx_monarch.adapters.wan_dancer_size import UnsupportedModelError, refuse_undivided_audio_groups

    text = entry(162)
    with pytest.raises(UnsupportedModelError, match="wan_dancer: a picture 480 wide and 848 high has") as refused:
        refuse_undivided_audio_groups(848 // 16, 480 // 16)
    assert "and with audio WanDancer needs a multiple of 8" in str(refused.value) and "480x848 is such a size" in text
    for height in (832, 896):
        refuse_undivided_audio_groups(height // 16, 480 // 16)
        assert f"480x{height}" in text
    assert "The driver refuses before the first-use check, and with layout `auto` before any Worker loads the model." in text
    # The check stands at the samplers, and a loader with a fixed layout can load before them.
    assert "or with Basic Scheduler (DGX Monarch) in the graph, the loader node loads the model first" in text
    # A Fleet job does not go through the samplers' check of a render (nodes/h3_ring_pad.py).
    assert "h3_ring_pad" not in "".join(
        path.read_text(encoding="utf-8") for path in (ROOT / "src/dgx_monarch/nodes").glob("fleet*.py"))
    assert "in the Fleet KSampler, which does not ask for the size" in text


def test_the_guides_name_the_nodes_by_their_titles_and_the_file_that_skips_a_pack():
    from dgx_monarch.actor import comfy_custom_nodes
    from dgx_monarch.driver_spend_price import GUIDE_CLASS, REFERENCE_CLASS, TITLES

    guide, cluster, install = (flat(ROOT / "docs" / name) for name in ("TROUBLESHOOTING.md", "CLUSTER.md", "INSTALL.md"))
    for text in (guide, install):
        assert TITLES[GUIDE_CLASS] in text and TITLES[REFERENCE_CLASS] in text
        assert "Add Guide (MiniMax H3)" not in text and "Reference to Video (MiniMax H3)" not in text
    name, file = comfy_custom_nodes.SKIP_ENV, f"`~/{SWITCH_FILE}`"
    assert f"`{name}=<the pack's folder name>` into {file}" in entry(11)
    count = {5: "five", 6: "six", 7: "seven"}[len(worker_switches.NAMES)]
    assert f"Only the {count} switches and `{name}` are read." in cluster and file in cluster
    assert [switch for switch in worker_switches.NAMES if f"`{switch}`" not in cluster] == []
