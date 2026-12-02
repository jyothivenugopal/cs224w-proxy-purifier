"""Colab notebook helpers: commands stop on failure, clones never reveal the token."""


import pytest

from experiments.colab import colab_helpers as helpers


def test_run_stops_on_failure(capsys):
    helpers.python("-c", "print('hello')")
    assert "hello" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="exit code 3"):
        helpers.python("-c", "import sys; sys.exit(3)")


def test_clone_failure_never_reveals_the_token(tmp_path):
    secret = "github_pat_SECRET_VALUE_123"
    with pytest.raises(RuntimeError) as error:
        helpers.clone_or_update("nobody/does-not-exist-xyz", "main", secret, tmp_path / "repo")
    text = str(error.value)
    assert secret not in text and "git clone failed" in text
    with pytest.raises(RuntimeError, match="No GITHUB_TOKEN"):
        helpers.clone_or_update("a/b", "main", "", tmp_path / "repo2")


def test_pull_uses_header_not_stored_credentials(tmp_path):
    import subprocess
    origin = tmp_path / "origin"
    subprocess.run(["git", "init", "-q", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "-C", str(origin), "-c", "user.name=t", "-c", "user.email=t@t",
                    "commit", "-q", "--allow-empty", "-m", "first"], check=True)
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(clone)], check=True)
    head = helpers.clone_or_update("unused/unused", "main", "tok", clone)   # existing clone: pull path
    assert head.endswith("first")
    assert "tok" not in (clone / ".git" / "config").read_text()
