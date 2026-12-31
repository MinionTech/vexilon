"""The merge deployment refuses an image built from other app code (.github/scripts/check_image_is_current.sh)."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "check_image_is_current.sh"
LABEL = "org.opencontainers.image.revision"


def _git(cwd, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _commit(repo, **files):
    for name, text in files.items():
        path = repo / name.replace("__", "/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "x")
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    """A clone of main, whose origin also holds a pull request commit the clone never fetched."""
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-qb", "main")
    _git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    old = _commit(origin, app__main="1", app__tests__t="1", README="1")
    _git(origin, "checkout", "-qb", "pr")
    built = _commit(origin, app__main="2")
    _git(origin, "checkout", "-q", "main")
    merged = _commit(origin, app__main="2", app__tests__t="2", README="2")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", "--single-branch", "--no-local", str(origin), str(clone))
    return clone, {"old": old, "built": built, "merged": merged}


def _check(tmp_path, clone, image, commit):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text('#!/bin/bash\n[ -n "$FAKE_IMAGE" ] || exit 1\nprintf "%s" "$FAKE_IMAGE"\n')
    (bin_dir / "docker").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_IMAGE": json.dumps(image) if image else ""}
    return subprocess.run([str(SCRIPT), "img@sha256:1", commit], cwd=clone, env=env, capture_output=True, text=True, timeout=60)


def _image(revision):
    return {"architecture": "amd64", "config": {"Labels": {LABEL: revision}}}


def test_accepts_an_image_whose_app_code_matches(tmp_path, repo):
    """The squash merge has another commit ID, and may differ in tests and docs outside app/."""
    clone, commits = repo
    result = _check(tmp_path, clone, _image(commits["built"]), commits["merged"])
    assert result.returncode == 0, result.stderr


def test_accepts_a_multi_platform_image(tmp_path, repo):
    clone, commits = repo
    result = _check(tmp_path, clone, {"linux/amd64": _image(commits["built"])}, commits["merged"])
    assert result.returncode == 0, result.stderr


def test_refuses_an_image_older_than_the_merged_code(tmp_path, repo):
    """Regression: Merge runs 53039646617 and 53039910489 put an image from before the benefits removal on TEST."""
    clone, commits = repo
    result = _check(tmp_path, clone, _image(commits["old"]), commits["merged"])
    assert result.returncode == 1
    assert "does not match" in result.stderr
    assert "app/main" in result.stderr and "app/tests" not in result.stderr


@pytest.mark.parametrize("image", [None, {"config": {}}, _image("main"), {"a": _image("a" * 40), "b": _image("b" * 40)}])
def test_refuses_an_image_of_unknown_origin(tmp_path, repo, image):
    clone, commits = repo
    assert _check(tmp_path, clone, image, commits["merged"]).returncode != 0


def test_merge_checks_the_image_before_touching_test():
    steps = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "merge.yml").read_text())["jobs"]["deploy-test"]["steps"]
    names = [step.get("name") for step in steps]
    check = names.index("Check the image matches the merged code")
    assert names.index("Resolve image") < check < names.index("Apply Hugging Face Space settings")
    assert steps[check]["if"] == "${{ !inputs.image_tag }}"
