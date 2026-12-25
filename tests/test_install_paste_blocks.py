"""INSTALL.md paste blocks that change the machine must stop where a step refused."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

INSTALL = Path(__file__).resolve().parents[1] / "docs" / "INSTALL.md"


def _section_blocks(heading: str) -> list[str]:
    text = INSTALL.read_text(encoding="utf-8")
    start = text.index(f"\n{heading}\n")
    end = text.find("\n## ", start + 1)
    section = text[start:end if end >= 0 else None]
    return [
        "\n".join(line.removeprefix("   ") for line in body.splitlines())
        for body in re.findall(r"^ *```bash\n(.*?)^ *```$", section, flags=re.MULTILINE | re.DOTALL)
    ]


def _commands(block: str) -> list[str]:
    return [line for line in block.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def test_the_uninstall_command_stands_alone_in_its_block():
    """Its config prompt would read a pasted next line as the answer."""
    first, _second = _section_blocks("## Uninstalling")
    assert _commands(first) == ["dgxm uninstall"]


def _uninstall_says(monkeypatch, capsys, *, config, studio: str = "absent") -> tuple[int, str]:
    """What ``dgxm uninstall`` prints, with every host effect faked to succeed."""
    from types import SimpleNamespace

    from dgx_monarch.cli import main as cli
    from dgx_monarch.studio import unit as studio_unit

    monkeypatch.setattr(studio_unit, "owned_unit_state", lambda: studio)
    monkeypatch.setattr(cli, "_load_config", lambda _args: config)
    monkeypatch.setattr(cli.lifecycle, "units_are_removable", lambda _config: True)
    monkeypatch.setattr(cli.lifecycle, "down", lambda _config: True)
    monkeypatch.setattr(cli.lifecycle, "uninstall_systemd", lambda _config: True)
    status = cli.cmd_uninstall(SimpleNamespace())
    captured = capsys.readouterr()
    return status, captured.out + captured.err


def test_the_uninstall_step_quotes_only_what_the_command_prints(monkeypatch, capsys):
    """The step goes by the exit status, and each phrase it quotes is real output."""
    from dgx_monarch.config import ClusterConfig, HostConfig

    text = INSTALL.read_text(encoding="utf-8")
    start = text.index("\n## Uninstalling\n")
    step = re.sub(r"```.*?```", "", text[start:text.index("\n2. ", start)], flags=re.DOTALL)
    assert "`echo $?`" in step and "`0` means" in step
    removed = _uninstall_says(
        monkeypatch, capsys, config=ClusterConfig(hosts=(HostConfig("one", "tcp://127.0.0.1:26600"),)))
    nothing = _uninstall_says(monkeypatch, capsys, config=None)
    studio = _uninstall_says(monkeypatch, capsys, config=None, studio="ours")
    assert removed[0] == 0 and nothing[0] == 0 and studio[0] != 0
    assert "worker services and units removed" in removed[1] and "remove the" in removed[1].splitlines()[-1]
    printed = removed[1] + nothing[1] + studio[1]
    quoted = [phrase for phrase in re.findall(r"`([^`]+)`", step) if phrase not in {"echo $?", "0"}]
    assert {"worker services and units removed", "no cluster config was found"} <= set(quoted)
    assert [phrase for phrase in quoted if phrase not in printed] == []


def _run_removal(tmp_path: Path, *, units: tuple[str, ...] = (), comfy_dir: bool = True,
                 link: bool = False, config_home: Path | None = None, dangling: bool = False,
                 ) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    _first, removal = _section_blocks("## Uninstalling")
    home = tmp_path / "home"
    unit_dir = (config_home or home / ".config") / "systemd" / "user"
    unit_dir.mkdir(parents=True)
    (home / ".config").mkdir(parents=True, exist_ok=True)
    for unit in units:
        if dangling:
            # A unit link whose file is gone still makes the manager load the unit as not-found.
            (unit_dir / unit).symlink_to(tmp_path / "gone" / unit)
        else:
            (unit_dir / unit).write_text("[Unit]\n", encoding="ascii")
    comfy = tmp_path / "ComfyUI"
    checkout = tmp_path / "checkout" if link else comfy / "custom_nodes" / "dgx-monarch"
    (checkout / "src").mkdir(parents=True)
    (checkout / "src" / "local-work.py").write_text("kept\n", encoding="ascii")
    pack = comfy / "custom_nodes" / "dgx-monarch"
    if link:
        pack.parent.mkdir(parents=True)
        pack.symlink_to(checkout, target_is_directory=True)
    environment = {"HOME": str(home), "PATH": os.defpath}
    if config_home is not None:
        environment["XDG_CONFIG_HOME"] = str(config_home)
    if comfy_dir:
        environment["COMFY_DIR"] = str(comfy)
    result = subprocess.run(["bash", "-c", removal], capture_output=True, text=True, env=environment, timeout=30)
    return result, pack, checkout


@pytest.mark.parametrize("unit", ["dgxm-studio.service", "dgxm-worker.service"])
def test_the_removal_keeps_the_checkout_while_a_service_unit_is_installed(tmp_path, unit):
    result, pack, _checkout = _run_removal(tmp_path, units=(unit,))
    assert result.returncode != 0
    assert (pack / "src" / "local-work.py").read_text(encoding="ascii") == "kept\n"
    assert "finish step 1 first" in result.stdout


@pytest.mark.parametrize(("unit", "redirected"), [
    ("dgxm-studio.service", False), ("dgxm-studio.service", True), ("dgxm-worker.service", False),
], ids=["studio", "studio-xdg-config", "worker"])
def test_the_removal_keeps_the_checkout_while_a_unit_link_dangles(tmp_path, unit, redirected):
    """A unit that is only a link to a missing file is still installed: step 1 has not finished.

    Studio writes its unit under XDG_CONFIG_HOME when that is set; the Worker's is always under ~/.config.
    """
    result, pack, _checkout = _run_removal(
        tmp_path, units=(unit,), dangling=True, config_home=tmp_path / "elsewhere" if redirected else None)
    assert result.returncode != 0
    assert (pack / "src" / "local-work.py").read_text(encoding="ascii") == "kept\n"
    assert "finish step 1 first" in result.stdout


def test_the_removal_finds_a_studio_unit_under_a_redirected_config_home(tmp_path):
    """Studio writes its unit under XDG_CONFIG_HOME when that is set."""
    result, pack, _checkout = _run_removal(
        tmp_path, units=("dgxm-studio.service",), config_home=tmp_path / "elsewhere")
    assert result.returncode != 0 and pack.is_dir()
    assert "finish step 1 first" in result.stdout


def test_the_removal_needs_comfy_dir(tmp_path):
    result, pack, _checkout = _run_removal(tmp_path, comfy_dir=False)
    assert result.returncode != 0
    assert pack.is_dir() and "set COMFY_DIR" in result.stderr


def test_the_removal_deletes_the_checkout_once_uninstall_finished(tmp_path):
    result, pack, _checkout = _run_removal(tmp_path)
    assert result.returncode == 0, result.stderr
    assert not pack.exists() and not pack.is_symlink()


def test_the_removal_of_a_linked_pack_keeps_the_folder_it_names(tmp_path):
    result, pack, checkout = _run_removal(tmp_path, link=True)
    assert result.returncode == 0, result.stderr
    assert not pack.is_symlink() and not pack.exists()
    assert (checkout / "src" / "local-work.py").read_text(encoding="ascii") == "kept\n"


def test_no_install_block_removes_a_tree_after_a_command_it_does_not_check():
    """A removal shares its block with no other command, unless chained or guarded."""
    text = INSTALL.read_text(encoding="utf-8")
    for body in re.findall(r"^ *```bash\n(.*?)^ *```$", text, flags=re.MULTILINE | re.DOTALL):
        commands = _commands(body)
        for index, line in enumerate(commands):
            if re.search(r"\brm\s+-[a-z]*r", line):
                assert "${" in line and ":?" in line, line
                earlier = commands[:index]
                assert not earlier or earlier[-1].rstrip().endswith(("&&", "\\", "else")) or any(
                    command.lstrip().startswith("if ") for command in earlier), body


def _swap_blocks() -> tuple[str, str]:
    text = INSTALL.read_text(encoding="utf-8")
    start = text.index("\n### Swap on unified-memory hosts\n")
    end = text.find("\n## ", start + 1)
    section = text[start:end if end >= 0 else None]
    blocks = re.findall(r"^ *```bash\n(.*?)^ *```$", section, flags=re.MULTILINE | re.DOTALL)
    assert len(blocks) == 2
    return blocks[0], blocks[1]


def _run_swap_block(
    tmp_path: Path,
    script: str,
    *,
    fstab_text: str = "/swap.img none swap sw 0 0\n/swap.img.bak none swap sw 0 0\n/swap.img2 none swap sw 0 0\n",
    fail_swapoff: bool = False,
) -> tuple[subprocess.CompletedProcess[str], Path, Path, Path]:
    """Run an INSTALL.md swap block exclusively against disposable fake commands and paths."""
    etc = tmp_path / "etc"
    sysctl_dir = etc / "sysctl.d"
    sysctl_dir.mkdir(parents=True, exist_ok=True)
    fstab = etc / "fstab"
    if not fstab.exists():
        fstab.write_text(fstab_text, encoding="ascii")
    log_file = tmp_path / "calls.log"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    # Disposable shims: no real system files, swap, or privileged calls ever execute.
    (fake_bin / "sudo").write_text('#!/bin/bash\nexec "$@"\n', encoding="ascii")
    swapoff_rc = "1" if fail_swapoff else "0"
    (fake_bin / "swapoff").write_text(
        f'#!/bin/bash\necho "swapoff $*" >> "{log_file}"\nexit {swapoff_rc}\n', encoding="ascii")
    (fake_bin / "swapon").write_text(
        f'#!/bin/bash\necho "swapon $*" >> "{log_file}"\nexit 0\n', encoding="ascii")
    (fake_bin / "sysctl").write_text(
        f'#!/bin/bash\necho "sysctl $*" >> "{log_file}"\nexit 0\n', encoding="ascii")
    for name in ("sudo", "swapoff", "swapon", "sysctl"):
        (fake_bin / name).chmod(0o755)
    rewritten = (
        script
        .replace("/etc/sysctl.d", str(sysctl_dir))
        .replace("/etc/fstab", str(fstab))
    )
    env = {"PATH": f"{fake_bin}:{os.defpath}", "HOME": str(tmp_path)}
    result = subprocess.run(["bash", "-c", rewritten], capture_output=True, text=True, env=env, timeout=30)
    return result, sysctl_dir, fstab, log_file


def test_swap_paste_block_fresh_repeat_near_matches_and_owned_undo(tmp_path):
    """Fresh setup, idempotent repeat, fstab near-match preservation, and conditional undo."""
    apply_block, undo_block = _swap_blocks()
    res, sysctl_dir, fstab, log_file = _run_swap_block(tmp_path, apply_block)
    assert res.returncode == 0, res.stderr
    conf = sysctl_dir / "99-dgxm-swap.conf"
    assert conf.is_file() and not conf.is_symlink()
    assert conf.read_text(encoding="ascii") == "vm.swappiness=10\n"
    fstab_after = fstab.read_text(encoding="ascii")
    assert "#/swap.img none swap sw 0 0\n" in fstab_after
    assert "\n/swap.img.bak none swap sw 0 0\n" in fstab_after
    assert "\n/swap.img2 none swap sw 0 0\n" in fstab_after
    calls = log_file.read_text(encoding="ascii").splitlines()
    assert calls == ["swapoff -a", f"sysctl -q -p {conf}", "swapon --show"]

    # Repeat run succeeds without truncating or rewriting existing matching config.
    inode_before = conf.stat().st_ino
    res2, _, _, _ = _run_swap_block(tmp_path, apply_block)
    assert res2.returncode == 0, res2.stderr
    assert conf.stat().st_ino == inode_before
    assert conf.read_text(encoding="ascii") == "vm.swappiness=10\n"

    # Conditional undo removes owned 99-dgxm-swap.conf and owned legacy 99-swap.conf,
    # uncomments only /swap.img, and preserves near-match commented lines.
    legacy = sysctl_dir / "99-swap.conf"
    legacy.write_text("vm.swappiness=10\n", encoding="ascii")
    fstab.write_text(
        "#/swap.img none swap sw 0 0\n#/swap.img.bak none swap sw 0 0\n", encoding="ascii")
    res_undo, _, _, _ = _run_swap_block(tmp_path, undo_block)
    assert res_undo.returncode == 0, res_undo.stderr
    assert not conf.exists() and not legacy.exists()
    assert fstab.read_text(encoding="ascii") == (
        "/swap.img none swap sw 0 0\n#/swap.img.bak none swap sw 0 0\n")


@pytest.mark.parametrize("kind", ["different_file", "live_symlink", "dangling_symlink", "directory"])
def test_swap_paste_block_refuses_unsafe_target_before_any_mutation(tmp_path, kind):
    """Pre-existing differing file, symlink, or directory stops before swapoff or fstab edit."""
    apply_block, _undo_block = _swap_blocks()
    sysctl_dir = tmp_path / "etc" / "sysctl.d"
    sysctl_dir.mkdir(parents=True)
    conf = sysctl_dir / "99-dgxm-swap.conf"
    target = tmp_path / "outside.conf"
    if kind == "different_file":
        conf.write_text("vm.swappiness=20\n", encoding="ascii")
    elif kind == "live_symlink":
        target.write_text("vm.swappiness=10\n", encoding="ascii")
        conf.symlink_to(target)
    elif kind == "dangling_symlink":
        conf.symlink_to(tmp_path / "missing.conf")
    elif kind == "directory":
        conf.mkdir()

    initial_fstab = "/swap.img none swap sw 0 0\n"
    res, _, fstab, log_file = _run_swap_block(tmp_path, apply_block, fstab_text=initial_fstab)
    assert res.returncode != 0
    assert not log_file.exists()  # swapoff/sysctl/swapon never ran
    assert fstab.read_text(encoding="ascii") == initial_fstab  # fstab untouched
    if kind == "different_file":
        assert conf.read_text(encoding="ascii") == "vm.swappiness=20\n"
    elif kind == "live_symlink":
        assert conf.is_symlink() and target.read_text(encoding="ascii") == "vm.swappiness=10\n"


def test_swap_paste_block_stops_on_swapoff_failure_and_undo_keeps_unowned_files(tmp_path):
    """A failing swapoff stops before editing fstab; undo preserves modified files and symlinks."""
    apply_block, undo_block = _swap_blocks()
    initial_fstab = "/swap.img none swap sw 0 0\n"
    res, sysctl_dir, fstab, log_file = _run_swap_block(
        tmp_path, apply_block, fstab_text=initial_fstab, fail_swapoff=True)
    assert res.returncode != 0
    assert fstab.read_text(encoding="ascii") == initial_fstab
    assert log_file.read_text(encoding="ascii").splitlines() == ["swapoff -a"]

    # Undo refuses to delete a symlink (even to matching content) or a modified legacy file.
    target = tmp_path / "real.conf"
    target.write_text("vm.swappiness=10\n", encoding="ascii")
    conf = sysctl_dir / "99-dgxm-swap.conf"
    conf.unlink()
    conf.symlink_to(target)
    legacy = sysctl_dir / "99-swap.conf"
    legacy.write_text("vm.swappiness=10\nvm.vfs_cache_pressure=50\n", encoding="ascii")
    res_undo, _, _, _ = _run_swap_block(tmp_path, undo_block, fstab_text="#/swap.img none swap sw 0 0\n")
    assert res_undo.returncode == 0, res_undo.stderr
    assert conf.is_symlink() and target.exists()
    assert legacy.read_text(encoding="ascii") == "vm.swappiness=10\nvm.vfs_cache_pressure=50\n"
