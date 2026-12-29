"""Packaged resource bytes are bound to a data-only, source-covered manifest."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dgx_monarch.studio_resource_validation import (
    check_packaged_studio_resources,
    studio_resource_validation_source,
    validate_studio_resources,
)

PACKAGE = Path(__file__).resolve().parents[1] / "src/dgx_monarch"


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "package"
    for relative in ("studio/data", "studio/static"):
        shutil.copytree(PACKAGE / relative, root / relative)
    shutil.copy2(PACKAGE / "studio/resource_hashes.py", root / "studio/resource_hashes.py")
    return root


def test_checked_in_manifest_covers_exact_current_bundle():
    table = validate_studio_resources(str(PACKAGE))
    assert table["studio/static/index.html"] == hashlib.sha256((PACKAGE / "studio/static/index.html").read_bytes()).hexdigest()
    assert set(table) >= {"studio/data/parity.json", "studio/data/workflows.json", "studio/data/presentation.json"}


@pytest.mark.parametrize("kind", ["extra", "changed", "symlink", "missing"])
def test_bad_packaged_resource_refuses(package, tmp_path, kind):
    target = package / "studio/data/presentation.json"
    if kind == "extra":
        (package / "studio/data/user-secret.txt").write_text("must not delete")
    elif kind == "changed":
        target.write_text("{}")
    elif kind == "missing":
        target.unlink()
    else:
        original = tmp_path / "original"
        original.write_text("must not follow")
        target.unlink()
        target.symlink_to(original)
    with pytest.raises((RuntimeError, OSError)):
        validate_studio_resources(str(package))


def test_manifest_python_is_never_executed(package, tmp_path):
    sentinel = tmp_path / "executed"
    (package / "studio/resource_hashes.py").write_text(f"RESOURCE_SHA256 = __import__('pathlib').Path({str(sentinel)!r}).touch()\n")
    with pytest.raises(RuntimeError, match="nonliteral"):
        validate_studio_resources(str(package))
    assert not sentinel.exists()


def test_partial_cleanup_can_only_accept_matching_present_resources(package):
    (package / "studio/data/presentation.json").unlink()
    assert validate_studio_resources(str(package), False)
    (package / "studio/data/parity.json").write_text("tamper")
    with pytest.raises(RuntimeError, match="content differs"):
        validate_studio_resources(str(package), False)


def test_legacy_source_only_package_does_not_need_studio_manifest(tmp_path):
    assert validate_studio_resources(str(tmp_path)) == {}


def test_packaged_check_reads_the_same_table_through_importlib_resources():
    assert check_packaged_studio_resources() == validate_studio_resources(str(PACKAGE))


def test_packaged_check_skips_only_the_ownership_policy(package, monkeypatch):
    # A correct install owned by root looks like this to the account that runs --check.
    foreign = os.geteuid() + 1
    monkeypatch.setattr(os, "geteuid", lambda: foreign)
    with pytest.raises(RuntimeError, match="unsafe Studio resource"):
        validate_studio_resources(str(package))
    assert check_packaged_studio_resources(package) == check_packaged_studio_resources()


@pytest.mark.parametrize(("kind", "message"), [
    ("extra", "unexpected studio/data/user-secret.txt"),
    ("changed", "differ from their manifest hash: studio/data/presentation.json"),
    ("missing", "missing studio/data/presentation.json"),
    ("missing_asset", "missing studio/static/assets/"),
    ("no_manifest", "studio/resource_hashes.py is missing"),
    ("unlisted_path", "unsupported path or hash"),
    ("incomplete", "incomplete inventory"),
])
def test_packaged_check_refuses_every_drift_by_name(package, kind, message):
    manifest = package / "studio/resource_hashes.py"
    if kind == "extra":
        (package / "studio/data/user-secret.txt").write_text("must be reported")
    elif kind == "changed":
        (package / "studio/data/presentation.json").write_text("{}")
    elif kind == "missing":
        (package / "studio/data/presentation.json").unlink()
    elif kind == "missing_asset":
        next((package / "studio/static/assets").glob("*.css")).unlink()
    elif kind == "no_manifest":
        manifest.unlink()
    else:
        table = validate_studio_resources(str(PACKAGE))
        if kind == "unlisted_path":
            table = {**table, "studio/data/other.json": "0" * 64}
        else:
            table.pop("studio/data/workflows.json")
        manifest.write_text(f"RESOURCE_SHA256 = {table!r}\n")
    with pytest.raises(RuntimeError, match=re.escape(message)):
        check_packaged_studio_resources(package)


def test_a_resource_that_grows_while_it_is_read_is_refused_at_once(package, monkeypatch):
    """The read stops at the size fstat gave, not after reading whatever comes."""
    real_read, calls = os.read, []

    def growing(descriptor, size):
        calls.append(size)
        return b"x" * size if len(calls) <= 40 else real_read(descriptor, size)

    monkeypatch.setattr(os, "read", growing)
    with pytest.raises(RuntimeError, match="changed during validation"):
        validate_studio_resources(str(package))
    assert len(calls) <= 2


def test_packaged_check_reads_no_resource_past_its_cap(package, monkeypatch):
    import dgx_monarch.studio_resource_validation as validation

    cap = (package / "studio/resource_hashes.py").stat().st_size   # the manifest itself still passes
    monkeypatch.setattr(validation, "_RESOURCE_BYTES", cap)
    with pytest.raises(RuntimeError, match=rf"^studio/(?:data|static)/\S+ is larger than {cap} bytes$"):
        check_packaged_studio_resources(package)


def test_packaged_check_caps_manifest_before_parse_and_stops_on_growth(package, monkeypatch):
    import ast

    import dgx_monarch.studio_resource_validation as validation

    parsed: list[str] = []
    real_parse = ast.parse

    def spy_parse(source, *args, **kwargs):
        parsed.append(source)
        return real_parse(source, *args, **kwargs)

    monkeypatch.setattr(ast, "parse", spy_parse)

    # 1. Oversized manifest on disk is refused before ast.parse runs.
    monkeypatch.setattr(validation, "_MANIFEST_BYTES", 32)
    with pytest.raises(RuntimeError, match=re.escape("studio/resource_hashes.py is larger than 32 bytes")):
        check_packaged_studio_resources(package)
    assert not parsed

    # 2. A Traversable manifest stream that keeps growing stops at the cap without parsing.
    monkeypatch.setattr(validation, "_MANIFEST_BYTES", 64)
    reads: list[int] = []

    class GrowingStream:
        def read(self, size: int = -1) -> bytes:
            reads.append(size)
            return b"#" * (size if size > 0 else 65536)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    class GrowingManifest:
        def is_file(self) -> bool:
            return True

        def open(self, mode: str = "rb"):
            assert mode == "rb"
            return GrowingStream()

    class FakeRoot:
        def joinpath(self, *parts: str):
            if parts == ("studio", "resource_hashes.py"):
                return GrowingManifest()
            return package.joinpath(*parts)

    with pytest.raises(RuntimeError, match=re.escape("studio/resource_hashes.py is larger than 64 bytes")):
        check_packaged_studio_resources(FakeRoot())
    assert not parsed
    assert len(reads) <= 2 and all(0 < size <= 65 for size in reads)

    # 3. A real manifest file that grows beyond its initial fstat size during read is refused before parse.
    monkeypatch.setattr(validation, "_MANIFEST_BYTES", 1024 * 1024)
    manifest_path = package / "studio/resource_hashes.py"
    original_manifest = manifest_path.read_bytes()
    real_open = Path.open
    grew = False

    class GrowingFileHandle:
        def __init__(self, inner):
            self._inner = inner

        def fileno(self) -> int:
            return self._inner.fileno()

        def read(self, size: int = -1) -> bytes:
            nonlocal grew
            data = self._inner.read(size)
            if not grew:
                grew = True
                with real_open(manifest_path, "ab") as appender:
                    appender.write(b"\n# grew-during-read\n")
            return data

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    def patched_open(self, mode="r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        if self == manifest_path and mode == "rb":
            return GrowingFileHandle(handle)
        return handle

    monkeypatch.setattr(Path, "open", patched_open)
    try:
        with pytest.raises(RuntimeError, match=re.escape("studio/resource_hashes.py changed during validation")):
            check_packaged_studio_resources(package)
        assert not parsed
    finally:
        monkeypatch.setattr(Path, "open", real_open)
        manifest_path.write_bytes(original_manifest)

    # 4. A non-manifest resource still hits _RESOURCE_BYTES after the manifest parses cleanly.
    monkeypatch.setattr(validation, "_MANIFEST_BYTES", 1024 * 1024)
    monkeypatch.setattr(validation, "_RESOURCE_BYTES", 2048)
    assert len(original_manifest) < 2048
    with pytest.raises(RuntimeError, match=r"studio/(?:data|static)/.*larger than 2048 bytes"):
        check_packaged_studio_resources(package)
    assert len(parsed) == 1


def test_packaged_check_never_executes_the_manifest(package, tmp_path):
    sentinel = tmp_path / "executed"
    (package / "studio/resource_hashes.py").write_text(f"RESOURCE_SHA256 = __import__('pathlib').Path({str(sentinel)!r}).touch()\n")
    with pytest.raises(RuntimeError, match="nonliteral"):
        check_packaged_studio_resources(package)
    assert not sentinel.exists()


def test_embedded_validator_source_does_not_carry_the_check_only_reader():
    source = studio_resource_validation_source()
    assert source.startswith("def validate_studio_resources(")
    assert "check_packaged_studio_resources" not in source and "_REQUIRED_RESOURCES" not in source


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO boundary")
def test_manifest_named_fifo_is_refused_without_blocking(package):
    target = package / "studio/data/parity.json"
    target.unlink()
    os.mkfifo(target)
    probe = """
import sys
from dgx_monarch.studio_resource_validation import validate_studio_resources
try:
    validate_studio_resources(sys.argv[1])
except RuntimeError as error:
    assert str(error) == 'unsafe Studio resource'
    print('refused')
else:
    raise AssertionError('FIFO accepted')
"""
    result = subprocess.run([sys.executable, "-c", probe, str(package)],
                            capture_output=True, text=True, timeout=5, check=True)
    assert result.stdout.strip() == "refused"
