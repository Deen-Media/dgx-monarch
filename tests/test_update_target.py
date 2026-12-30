from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from dgx_monarch.cli import main
from dgx_monarch.cli.update_command import SystemUpdateOps
from dgx_monarch.cli.update_types import DEFAULT_TARGET, Certainty
from dgx_monarch.cli.update_worktree import remove_worktree
from dgx_monarch.config import ClusterConfig


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _git_runner(repo: Path, *, fail_first_remove: bool = False):
    removes = []

    def run(*args: str, timeout: float = 60) -> subprocess.CompletedProcess[str]:
        if fail_first_remove and args[:2] == ("worktree", "remove") and not removes:
            removes.append(args)
            return subprocess.CompletedProcess(list(args), 128, "", "fatal: cannot remove")
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=timeout)

    return run


def test_update_cleanup_removes_its_registration_under_a_symlinked_root(tmp_path: Path):
    """git lists the real path; the cleanup still removes its own registration and nothing else."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-q", "--allow-empty", "-m", "base")
    (tmp_path / "real-root").mkdir()
    root = tmp_path / "update-worktrees"
    root.symlink_to(tmp_path / "real-root", target_is_directory=True)
    checkout = Path(tempfile.mkdtemp(prefix="update-", dir=root))
    git(repo, "worktree", "add", "-q", "--detach", str(checkout), "HEAD")
    assert f"worktree {checkout.resolve()}" in git(repo, "worktree", "list", "--porcelain")

    result = remove_worktree(checkout, root, _git_runner(repo, fail_first_remove=True))

    assert result.certainty == Certainty.SUCCEEDED
    listed = git(repo, "worktree", "list", "--porcelain")
    assert f"worktree {checkout.resolve()}" not in listed and f"worktree {checkout}" not in listed
    assert [line for line in listed.splitlines() if line.startswith("worktree ")] == [f"worktree {repo}"]


def test_a_registration_left_under_its_real_path_is_never_read_as_removed(tmp_path: Path):
    """Both removes fail, so only the listing decides: it names the real path, not the symlinked one."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-q", "--allow-empty", "-m", "base")
    (tmp_path / "real-root").mkdir()
    root = tmp_path / "update-worktrees"
    root.symlink_to(tmp_path / "real-root", target_is_directory=True)
    checkout = Path(tempfile.mkdtemp(prefix="update-", dir=root))
    git(repo, "worktree", "add", "-q", "--detach", str(checkout), "HEAD")
    real = _git_runner(repo)

    def removes_fail(*args: str, timeout: float = 60) -> subprocess.CompletedProcess[str]:
        if args[:2] == ("worktree", "remove"):
            return subprocess.CompletedProcess(list(args), 128, "", "fatal: cannot remove")
        return real(*args, timeout=timeout)

    assert remove_worktree(checkout, root, removes_fail).certainty == Certainty.FAILED
    assert not checkout.exists()
    assert f"worktree {checkout.resolve()}" in git(repo, "worktree", "list", "--porcelain")


@pytest.mark.parametrize("registered", [False, True])
def test_update_cleanup_never_prunes_another_worktree(tmp_path: Path, registered: bool):
    """A worktree on a disk that is not mounted keeps its registration through an update's cleanup."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-q", "--allow-empty", "-m", "base")
    disk = tmp_path / "other-disk"
    disk.mkdir()
    other = disk / "feature"
    git(repo, "worktree", "add", "-q", "-b", "feature", str(other))
    disk.rename(tmp_path / "unmounted")
    root = tmp_path / "update-worktrees"
    root.mkdir()
    checkout = Path(tempfile.mkdtemp(prefix="update-", dir=root))
    if registered:
        git(repo, "worktree", "add", "-q", "--detach", str(checkout), "HEAD")

    result = remove_worktree(checkout, root, _git_runner(repo, fail_first_remove=registered))

    assert result.certainty == Certainty.SUCCEEDED
    assert not checkout.exists()
    listed = git(repo, "worktree", "list", "--porcelain")
    assert f"worktree {other}" in listed
    assert f"worktree {checkout}" not in listed


@pytest.mark.parametrize("branch", ["main", "master"])
def test_default_follows_remote_head_not_stale_tracking_ref(tmp_path: Path, branch: str):
    remote = tmp_path / "origin"
    remote.mkdir()
    git(remote, "init", "-b", "old")
    git(remote, "-c", "user.name=Test", "-c", "user.email=test@example.test",
        "commit", "--allow-empty", "-m", "old")
    local = tmp_path / "local"
    subprocess.run(["git", "clone", str(remote), str(local)], check=True, capture_output=True)
    git(remote, "checkout", "-b", branch)
    git(remote, "-c", "user.name=Test", "-c", "user.email=test@example.test",
        "commit", "--allow-empty", "-m", "new")
    assert git(local, "symbolic-ref", "refs/remotes/origin/HEAD").endswith("/old")
    # A clone restricted to its original branch must also follow a changed default.
    git(local, "config", "remote.origin.fetch", "+refs/heads/old:refs/remotes/origin/old")
    ops = SystemUpdateOps(local, ClusterConfig())
    assert ops.resolve_target(DEFAULT_TARGET) == git(remote, "rev-parse", "HEAD")
    with pytest.raises(RuntimeError, match="repeated"):
        ops.resolve_target(DEFAULT_TARGET)


def test_explicit_reference_still_uses_normal_fetch(tmp_path: Path):
    calls = []
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, "a" * 40 + "\n", "")
    ops = SystemUpdateOps(tmp_path, ClusterConfig(), command_runner=run)
    assert ops.resolve_target("origin/master") == "a" * 40
    assert len(calls) == 2
    assert calls[1][0][-1] == "origin/master^{commit}"
    assert calls[1][1]["env"]["GIT_CONFIG_GLOBAL"] == "/dev/null"


@pytest.mark.parametrize("advertisement", [
    "a" * 40 + "\tHEAD\n",
    "ref: refs/tags/main\tHEAD\n" + "a" * 40 + "\tHEAD\n",
    "ref: refs/heads/main\tHEAD\nnot-a-sha\tHEAD\n",
    "ref: refs/heads/main\tHEAD\n" + ("a" * 40 + "\tHEAD\n") * 2,
])
def test_default_rejects_missing_or_ambiguous_remote_head(tmp_path: Path, advertisement: str):
    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, advertisement, "")
    ops = SystemUpdateOps(tmp_path, ClusterConfig(), command_runner=run)
    with pytest.raises(RuntimeError, match="advertised exactly"):
        ops.resolve_target(DEFAULT_TARGET)


def test_default_rejects_remote_branch_change_during_fetch(tmp_path: Path):
    def run(argv, **kwargs):
        output = "ref: refs/heads/main\tHEAD\n" + "a" * 40 + "\tHEAD\n"
        if "rev-parse" in argv:
            output = "b" * 40 + "\n"
        return subprocess.CompletedProcess(argv, 0, output, "")
    ops = SystemUpdateOps(tmp_path, ClusterConfig(), command_runner=run)
    with pytest.raises(RuntimeError, match="changed during"):
        ops.resolve_target(DEFAULT_TARGET)


@pytest.fixture
def behind_a_setting(tmp_path: Path, monkeypatch):
    """A checkout whose origin answers only through the account's own git configuration, as behind a proxy."""
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.test")
    remote = tmp_path / "origin"
    remote.mkdir()
    git(remote, "init", "-b", "main")
    (remote / "lines").write_bytes(b"one\ntwo\n")
    git(remote, "add", ".")
    git(remote, *identity, "commit", "-m", "base")
    local = tmp_path / "local"
    subprocess.run(["git", "clone", str(remote), str(local)], check=True, capture_output=True)
    git(local, "remote", "set-url", "origin", "https://origin.invalid/repository.git")
    home = tmp_path / "home"
    home.mkdir()
    # A checkout with the second setting would write other bytes than the commit holds.
    (home / ".gitconfig").write_text(
        f'[url "{remote}"]\n\tinsteadOf = https://origin.invalid/repository.git\n[core]\n\tautocrlf = true\n')
    for name in ("XDG_CONFIG_HOME", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_NOSYSTEM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    return remote, local


@pytest.mark.parametrize("ref", [DEFAULT_TARGET, "origin/main"])
def test_the_fetch_reaches_origin_as_the_accounts_own_git_does(tmp_path: Path, behind_a_setting, ref: str):
    remote, local = behind_a_setting
    git(remote, "-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "--allow-empty", "-m", "new")
    target = git(remote, "rev-parse", "HEAD")
    ops = SystemUpdateOps(local, ClusterConfig())
    assert ops.resolve_target(ref) == target
    checkout = tmp_path / "staged"
    assert ops._git("worktree", "add", "--detach", str(checkout), target).returncode == 0
    assert (checkout / "lines").read_bytes() == b"one\ntwo\n"  # that setting has no say in what is checked out


def test_only_the_commands_that_talk_to_origin_get_the_accounts_settings(tmp_path: Path, monkeypatch):
    own = {"https_proxy": "http://proxy.invalid:3128", "NO_PROXY": "localhost", "SSH_AUTH_SOCK": "/agent",
           "HOME": "/home/user", "SSL_CERT_FILE": "/ca.pem", "GIT_SSH_COMMAND": "ssh -i key", "PATH": "/own/bin"}
    foreign = {"GIT_DIR": "/elsewhere", "GIT_WORK_TREE": "/elsewhere", "GIT_INDEX_FILE": "/elsewhere",
               "GIT_CONFIG_COUNT": "1", "GIT_ASKPASS": "/bin/ask", "SSH_ASKPASS": "/bin/ask", "LD_PRELOAD": "x.so"}
    for name, value in {**own, **foreign}.items():
        monkeypatch.setenv(name, value)
    seen = {}

    def run(argv, **kwargs):
        command = argv[argv.index("-C") + 2]
        seen[command] = kwargs["env"]
        head = "ref: refs/heads/main\tHEAD\n" + "a" * 40 + "\tHEAD\n"
        return subprocess.CompletedProcess(argv, 0, head if command == "ls-remote" else "a" * 40 + "\n", "")

    ops = SystemUpdateOps(tmp_path, ClusterConfig(), command_runner=run)
    ops.resolve_target(DEFAULT_TARGET)
    ops._git("merge", "--ff-only", "a" * 40)
    ops._git("worktree", "add", "x")
    assert set(seen) == {"ls-remote", "check-ref-format", "fetch", "rev-parse", "merge", "worktree"}
    for command, env in seen.items():
        assert not set(foreign) & set(env)
        if command in ("ls-remote", "fetch"):
            assert {name: env[name] for name in own if name != "PATH"} == {
                name: value for name, value in own.items() if name != "PATH"}
            assert env["PATH"].endswith(":/own/bin") and env["GIT_TERMINAL_PROMPT"] == "0"
        else:
            assert not (set(own) - {"PATH"}) & set(env) and "/own/bin" not in env["PATH"]
            assert (env["GIT_CONFIG_GLOBAL"], env["GIT_CONFIG_NOSYSTEM"]) == ("/dev/null", "1")


@pytest.mark.parametrize("ref", [DEFAULT_TARGET, "origin/main"])
def test_an_origin_that_cannot_be_read_is_a_refusal_with_gits_own_words(tmp_path: Path, ref: str):
    from dgx_monarch.cli.update_types import UpdatePreconditionError

    local = tmp_path / "local"
    local.mkdir()
    git(local, "init", "-b", "main")
    git(local, "remote", "add", "origin", str(tmp_path / "gone"))
    with pytest.raises(UpdatePreconditionError) as refused:
        SystemUpdateOps(local, ClusterConfig()).resolve_target(ref)
    assert (refused.value.code, refused.value.exit_code) == ("target_fetch_failed", 2)
    said = refused.value.message
    assert "nothing was changed" in said and "does not appear to be a git repository" in said
    assert "`git fetch origin`" in said


def test_a_silent_origin_and_a_login_in_its_address_are_told_cleanly(tmp_path: Path):
    from dgx_monarch.cli.update_types import UpdatePreconditionError

    def silent(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    login = "someone:" + "pass" + "phrase"

    def refused(argv, **_kwargs):
        return subprocess.CompletedProcess(argv, 128, "", (
            f"fatal: unable to access 'https://{login}@origin.invalid/r.git/': \x1b[31mCould not resolve proxy\n"))

    with pytest.raises(UpdatePreconditionError, match="git ls-remote did not end within 180 s"):
        SystemUpdateOps(tmp_path, ClusterConfig(), command_runner=silent).resolve_target(DEFAULT_TARGET)
    with pytest.raises(UpdatePreconditionError) as told:
        SystemUpdateOps(tmp_path, ClusterConfig(), command_runner=refused).resolve_target(DEFAULT_TARGET)
    assert "'https://origin.invalid/r.git/': ?[31mCould not resolve proxy" in told.value.message
    assert "someone" not in told.value.message


def test_plain_update_default_keeps_legacy_path(monkeypatch):
    monkeypatch.setattr(main.legacy_update, "run", lambda *args, **kwargs: 17)
    assert main.main(["update"]) == 17


def test_verified_update_git_steps_work_from_a_linked_worktree(tmp_path: Path):
    """Plain update refuses a linked worktree and names `dgxm update --verify`
    as the way on. The git steps the verified path runs there work: it resolves
    and fetches origin's default branch, adds and removes the detached staging
    worktree as ``stage`` and its cleanup do, and fast-forwards the linked
    worktree, not the main checkout, as ``commit_driver`` does."""
    identity = ("-c", "user.name=Test", "-c", "user.email=test@example.test")
    remote = tmp_path / "origin"
    remote.mkdir()
    git(remote, "init", "-b", "main")
    git(remote, *identity, "commit", "--allow-empty", "-m", "base")
    local = tmp_path / "local"
    subprocess.run(["git", "clone", str(remote), str(local)], check=True, capture_output=True)
    linked = tmp_path / "linked"
    git(local, "worktree", "add", "-q", "-b", "linked", str(linked), "origin/main")
    assert (linked / ".git").is_file()
    base = git(linked, "rev-parse", "HEAD")
    git(remote, *identity, "commit", "--allow-empty", "-m", "target")
    target = git(remote, "rev-parse", "HEAD")

    ops = SystemUpdateOps(linked, ClusterConfig())
    assert ops.resolve_target(DEFAULT_TARGET) == target

    root = tmp_path / "update-worktrees"
    root.mkdir()
    staged = Path(tempfile.mkdtemp(prefix="update-", dir=root))
    added = ops._git("worktree", "add", "--detach", str(staged), target)
    assert added.returncode == 0, added.stderr
    assert git(staged, "rev-parse", "HEAD") == target
    assert remove_worktree(staged, root, ops._git).certainty == Certainty.SUCCEEDED
    assert not staged.exists()

    merged = ops._git("merge", "--ff-only", target)
    assert merged.returncode == 0, merged.stderr
    assert git(linked, "rev-parse", "HEAD") == target
    assert git(local, "rev-parse", "HEAD") == base
