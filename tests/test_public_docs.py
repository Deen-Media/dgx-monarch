"""Public guides must be usable without private operator artifacts."""

import json
import re
import struct
import zlib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PUBLIC_GUIDES = ("README.md", "docs/MODELS.md", "docs/BENCHMARKS.md", "docs/VALIDATION.md")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CRITICAL_PNG_CHUNKS = {b"IHDR", b"PLTE", b"IDAT", b"IEND"}
EVIDENCE_ANCHORS = {
    "evidence-krea2-raw-turbo",
    "evidence-kroma",
    "evidence-chroma",
    "evidence-radiance",
    "evidence-ideogram4",
    "evidence-ideogram46",
    "evidence-flux-1-dev",
    "evidence-flux-1-schnell",
    "evidence-flux2",
    "evidence-flux-3-klein",
    "evidence-flux-3-klein-base",
    "evidence-moss-image-sft",
    "evidence-moss-image-base",
    "evidence-kromoss",
    "evidence-longcat-image",
    "evidence-hunyuanimage-2-1-refiner",
    "evidence-qwen-image",
    "evidence-mage-flow-t2i-edit-quality-turbo",
    "evidence-qwen-image-2-1",
    "evidence-ernie-image",
    "evidence-z-image-latent",
    "evidence-z-image-dct-pixelspace",
    "evidence-lens",
    "evidence-omnigen2",
    "evidence-anima",
    "evidence-boogu",
    "evidence-pixeldit-pid",
    "evidence-kandinsky5-image",
    "evidence-ltx-2-3-t2v",
    "evidence-ltx-2-3-i2v-av-packed",
    "evidence-ltx-2-5-t2v-av-packed",
    "evidence-wan-2-1-t2v",
    "evidence-wan-2-2-t2v-high-low",
    "evidence-wan-2-2-i2v",
    "evidence-wan-2-2-ti2v-5b",
    "evidence-p-h3-image",
    "evidence-wan-2-1-i2v",
    "evidence-wan-flowrvs",
    "evidence-wan-bernini-r",
    "evidence-wan-scail-preview",
    "evidence-wan-scail2",
    "evidence-wandancer",
    "evidence-wan-animate-2",
    "evidence-hunyuanvideo-1-5-sr",
    "evidence-cogvideox-1-5-t2v",
    "evidence-cogvideox-1-5-i2v",
    "evidence-cogvideox-1-5-inpaint",
    "evidence-kandinsky5-video-lite",
    "evidence-kandinsky5-video-pro",
    "evidence-minimax-h3-t2va-fl2va-ref2va-av",
}


def test_public_validation_preserves_all_model_evidence_destinations():
    text = (REPO / "docs/VALIDATION.md").read_text()
    anchors = re.findall(r'<a id="(evidence-[^"]+)"', text)
    assert len(anchors) == len(set(anchors)), "duplicate evidence anchors"
    assert set(anchors) == EVIDENCE_ANCHORS


@pytest.mark.parametrize("relative", PUBLIC_GUIDES)
def test_public_guides_do_not_depend_on_private_files(relative):
    text = (REPO / relative).read_text()
    assert not re.search(r"/(?:home|tmp|var/tmp)/[A-Za-z0-9_.-]", text)
    assert not re.search(r"(?:operator[- ]kit|private operator record|`acceptance-2026-)", text, re.I)
    assert "EMPIRICAL.md" not in text


@pytest.mark.parametrize("relative", PUBLIC_GUIDES)
def test_public_guide_prose_uses_plain_punctuation(relative):
    text = (REPO / relative).read_text()
    prose = re.sub(r"```.*?```", "", text, flags=re.S)
    prose = re.sub(r"`[^`]*`", "", prose)
    assert not any(char in prose for char in (chr(0x2013), chr(0x2014)))
    assert not re.search(r"\bbit[ -]for[ -]bit\b", prose, re.I)


def test_readme_links_to_installation_and_current_support():
    text = (REPO / "README.md").read_text()
    for target in ("docs/INSTALL.md", "docs/MODELS.md", "docs/BENCHMARKS.md", "docs/VALIDATION.md"):
        assert re.search(r"\]\(" + re.escape(target) + r"(?:#[^)]*)?\)", text), target


def _png_chunk_types(data: bytes) -> list[bytes]:
    """Chunk types in file order; each chunk's CRC must match and nothing may follow IEND."""
    assert data.startswith(PNG_SIGNATURE), "not a PNG"
    types: list[bytes] = []
    offset = len(PNG_SIGNATURE)
    while offset < len(data):
        (length,) = struct.unpack(">I", data[offset:offset + 4])
        kind = data[offset + 4:offset + 8]
        body = data[offset + 8:offset + 8 + length]
        (crc,) = struct.unpack(">I", data[offset + 8 + length:offset + 12 + length])
        assert zlib.crc32(kind + body) == crc, f"bad CRC in {kind!r}"
        types.append(kind)
        offset += 12 + length
        if kind == b"IEND":
            break
    assert offset == len(data), "bytes after IEND"
    return types


def test_readme_images_carry_only_critical_png_chunks():
    """Text, time and EXIF chunks can carry a capture's host, path or software, so
    the images the README shows keep only the chunks that draw pixels."""
    names = sorted(set(re.findall(r"docs/media/[A-Za-z0-9_.-]+\.png", (REPO / "README.md").read_text())))
    assert names
    for name in names:
        types = _png_chunk_types((REPO / name).read_bytes())
        assert types[0] == b"IHDR" and types[-1] == b"IEND", name
        assert set(types) <= CRITICAL_PNG_CHUNKS, (name, sorted(set(types) - CRITICAL_PNG_CHUNKS))


def test_workflow_notes_do_not_cite_private_tickets():
    for path in (REPO / "example_workflows").rglob("*.json"):
        for node in json.loads(path.read_text()).get("nodes", []):
            if node.get("type") == "Note":
                for text in node.get("widgets_values", []):
                    assert not re.search(r"\b(?:issue|PR)\s*#?\d+", str(text)), path.name


def test_adapters_guide_example_class_body_executes_without_type_error(tmp_path):
    import importlib.util

    adapters_doc = (REPO / "docs" / "ADAPTERS.md").read_text(encoding="utf-8")
    match = re.search(r"```python\n(class MyFamilyAdapter\(Adapter\):.*?)```", adapters_doc, flags=re.S)
    assert match, "MyFamilyAdapter example block missing from docs/ADAPTERS.md"
    snippet = tmp_path / "adapter_doc_example.py"
    snippet.write_text("class Adapter:\n    pass\n\n" + match.group(1), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("adapter_doc_example", snippet)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    example = module.MyFamilyAdapter
    assert isinstance(example.cfg_cond_padding, str)
    assert isinstance(example.cfg_split_seam, str)
    assert example.cfg_batch_constant is None or isinstance(example.cfg_batch_constant, str)


def test_security_fabric_anchors_point_to_actual_trust_all_connections_calls():
    security = (REPO / "SECURITY.md").read_text(encoding="utf-8")
    matches = re.findall(
        r"`(?:mesh_runtime|worker_loop)\.py:(\d+)-(\d+)`\]\((src/dgx_monarch/[^)#]+)#L(\d+)-L(\d+)",
        security,
    )
    assert len(matches) == 2, matches
    for start_s, end_s, rel_path, link_start, link_end in matches:
        assert (start_s, end_s) == (link_start, link_end)
        lines = (REPO / rel_path).read_text(encoding="utf-8").splitlines()
        cited = "\n".join(lines[int(start_s) - 1 : int(end_s)])
        assert 'ca="trust_all_connections"' in cited, (rel_path, start_s, end_s, cited)


def test_larger_cluster_issue_template_allows_presample_refusal_path():
    yaml = pytest.importorskip("yaml")
    template = yaml.safe_load(
        (REPO / ".github" / "ISSUE_TEMPLATE" / "larger-cluster-report.yml").read_text(encoding="utf-8")
    )
    fields = {item["id"]: item for item in template["body"] if "id" in item}
    for field_id in ("hashes", "identity", "shapes"):
        desc = fields[field_id]["attributes"]["description"]
        assert "refused before sampling" in desc, field_id
    first_box = fields["attestations"]["attributes"]["options"][0]["label"]
    assert "validated" in first_box and "refused before sampling" in first_box


def test_canary_unpinned_inputs_documented_in_workflow_and_design():
    workflow = (REPO / ".github" / "workflows" / "comfy-canary.yml").read_text(encoding="utf-8")
    design = (REPO / "docs" / "DESIGN.md").read_text(encoding="utf-8")
    phrase = "or in torch and ComfyUI's requirements, which the job installs unpinned"
    for text in (workflow, design):
        assert phrase in " ".join(text.replace("#", " ").split())


# The HTML the documents use on purpose. GitHub drops any other tag without a
# trace, so `<name>` outside code marks leaves a hole in the sentence. One that
# has no attribute and that the document never closes is a placeholder as well.
SHOWN_TAGS = {"a", "b", "br", "details", "div", "em", "hr", "i", "img", "kbd", "p", "picture", "source",
              "span", "strong", "sub", "summary", "sup", "table", "tbody", "td", "th", "thead", "tr"}
TAGS_WITH_ATTRIBUTES = {"a", "img", "source"}
PUBLISHED_DOCUMENTS = ("*.md", ".github/*.md", "docs/**/*.md", "scripts/*.md", "skills/**/*.md",
                       "studio/*.md", "studio/tests/*.md")


def _hidden_placeholders(text: str) -> list[tuple[int, str]]:
    """Each placeholder in angle brackets that a reader of the rendered document does not see, with its line."""
    from markdown_it import MarkdownIt

    lines, hidden = text.splitlines(keepends=True), []
    closed = {"br", "hr", *re.findall(r"</([a-z]+)>", text)}
    for block in MarkdownIt("commonmark").enable("table").enable("strikethrough").parse(text):
        found = []
        for token in [block] if block.type == "html_block" else block.children or []:
            if token.type in ("html_block", "html_inline"):
                shown = re.sub(r"<!--.*?-->", "", token.content, flags=re.S)
                for tag, closes, name, rest in re.findall(r"(<(/?)([A-Za-z][A-Za-z0-9-]*)([^>]*)>)", shown):
                    bare = not closes and "=" not in rest and (name in TAGS_WITH_ATTRIBUTES or name not in closed)
                    if name.lower() not in SHOWN_TAGS or bare:
                        found.append(tag)
            elif token.type == "link_open" and token.info == "auto":
                if not re.match(r"(?:https?|mailto):", str(token.attrs["href"])):
                    found.append(f"<{token.attrs['href']}>")
        first, last = block.map or (0, 0)
        # Blanked code marks, so that a line number is never that of a copy inside them.
        source = re.sub(r"(?<!`)(`+)(?!`).+?(?<!`)\1(?!`)", lambda code: re.sub(r"[^\n]", " ", code[0]),
                        "".join(lines[first:last]), flags=re.S)
        at = 0
        for tag in found:
            at = max(at, source.find(tag.split("\n")[0], at))
            hidden.append((first + source.count("\n", 0, at) + 1, tag))
            at += 1
    return hidden


@pytest.mark.parametrize(("text", "expected"), [
    ("The model (<name>) holds <N> GiB.", [(1, "<name>"), (1, "<N>")]),
    ('It says "the old model\n(<name>) on\n<host name>".', [(2, "<name>"), (3, "<host name>")]),
    ("Model <a1>,\n`model <a1>` or\nmodel <a1>.", [(1, "<a1>"), (3, "<a1>")]),
    ("| a |\n|---|\n| refuse:<class> |", [(3, "<class>")]),
    ("<details>\n<summary>Run <id></summary>\n</details>", [(2, "<id>")]),
    ("Read it from <source>.", [(1, "<source>")]),
    ("It ends with exit <code>.", [(1, "<code>")]),
    ("A <summary> of\n<table name>, <p> of <i>.", [(1, "<summary>"), (2, "<table name>"), (2, "<p>"), (2, "<i>")]),
    ("Dial <tcp:port>.", [(1, "<tcp:port>")]),
    ("`<name>`, `it says\n<name>`, &lt;name>, \\<name> and a <b>word</b><br>", []),
    ("```\nrun <name>\n```\n\n    run <name>\n\n<!-- <name> -->", []),
    ("<https://example.com/a>, 1 < 2 > 0, <-, <a id=\"x\"></a> and <img src=\"x\">", []),
])
def test_the_placeholder_check_finds_what_a_reader_cannot_see(text, expected):
    assert _hidden_placeholders(text) == expected


def test_no_published_document_hides_a_placeholder():
    documents = sorted({path for pattern in PUBLISHED_DOCUMENTS for path in REPO.glob(pattern)})
    assert REPO / "docs/TROUBLESHOOTING.md" in documents
    hidden = [f"{path.relative_to(REPO).as_posix()}:{line}: {tag}"
              for path in documents for line, tag in _hidden_placeholders(path.read_text(encoding="utf-8"))]
    assert not hidden, "write each in code marks, or with &lt; for <:\n" + "\n".join(hidden)


# A comment that names an entry of the record: a title in quotes, a date, or words from a capital
# letter to the next mark (the dot of a version is none). A comment that says the record holds no
# entry has no comma there.
_RECORD_CITATION = re.compile(
    r'VALIDATION\.md,\s+(?:under\s+|in\s+)?(?:"([^"]+)"|(\d{4}-\d\d-\d\d)|([A-Z](?:[^);:,."]|\.(?=\d))*))')
_AFTER_A_TITLE = re.compile(r"\s(?:has|have|holds|records|names|for|says|describes|explains)\s")
_SOURCE_SUFFIXES = {".py", ".toml", ".sh", ".mjs"}


def _cited_entries(text: str) -> list[str]:
    joined = re.sub(r"\s*\n[ \t]*(?:#|//)?[ \t]*", " ", text)
    return [(quoted or dated or _AFTER_A_TITLE.split(bare)[0]).strip()
            for quoted, dated, bare in _RECORD_CITATION.findall(joined)]


@pytest.mark.parametrize(("text", "expected"), [
    ('# see docs/VALIDATION.md, "H3\n# capacity".', ["H3 capacity"]),
    ("(docs/VALIDATION.md, 2026-08-14)", ["2026-08-14"]),
    ("    // docs/VALIDATION.md, under Flux2, has it", ["Flux2"]),
    ("docs/VALIDATION.md, Memory calibration, and VALIDATION.md, Chroma has two", ["Memory calibration", "Chroma"]),
    ("docs/VALIDATION.md, Wan 2.9 I2V. The rest", ["Wan 2.9 I2V"]),
    ("docs/VALIDATION.md holds no entry for it", []),
])
def test_the_citation_check_reads_titles_and_dates(text, expected):
    assert _cited_entries(text) == expected


def test_every_entry_that_the_sources_cite_stands_in_the_record():
    """A reader who follows a comment to docs/VALIDATION.md finds the words it names."""
    record = " ".join((REPO / "docs/VALIDATION.md").read_text(encoding="utf-8").split())
    cited = [(path.relative_to(REPO).as_posix(), entry)
             for folder in ("src", "benchmark", "scripts", "tests", "tools")
             for path in sorted((REPO / folder).rglob("*"))
             if path.suffix in _SOURCE_SUFFIXES and path != Path(__file__).resolve()
             for entry in _cited_entries(path.read_text(encoding="utf-8"))]
    assert len(cited) > 40
    missing = [f"{name}: {entry}" for name, entry in cited if entry not in record]
    assert not missing, "docs/VALIDATION.md has no such entry:\n" + "\n".join(missing)
