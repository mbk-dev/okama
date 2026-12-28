"""Keep the promotion workflow tied to the PR merge and all mandatory jobs."""

from pathlib import Path

import pytest
import yaml


@pytest.fixture
def release() -> dict:
    path = Path(__file__).resolve().parents[1] / ".github/workflows/tests.yml"
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_release_runs_only_on_promotion_prs(release: dict) -> None:
    assert release["on"] == {
        "pull_request": {"branches": ["master"], "types": ["opened", "synchronize", "reopened", "edited"]}
    }
    source = release["jobs"]["source"]["steps"][0]
    assert source["env"]["HEAD_REPO"] == "${{ github.event.pull_request.head.repo.full_name }}"
    assert '"$HEAD_REPO" == "$GITHUB_REPOSITORY" && "$GITHUB_HEAD_REF" == dev' in source["run"]


def test_gate_requires_every_release_job(release: dict) -> None:
    jobs = release["jobs"]
    gate = jobs["gate"]
    assert gate["if"] == "always()"
    assert (
        set(gate["needs"])
        == set(jobs) - {"gate"}
        == {"source", "tests", "lint", "package", "preparation", "audit", "codeql"}
    )
    assert jobs["audit"]["with"]["full"] == "true"
    assert jobs["tests"]["strategy"]["matrix"]["python-version"] == ["3.11", "3.12", "3.13", "3.14"]
    for name in set(gate["needs"]) - {"source"}:
        assert jobs[name]["needs"] == "source"
    step = gate["steps"][0]
    assert step["env"]["NEEDS"] == "${{ toJSON(needs) }}"
    assert 'length == 7 and all(.[]; .result == "success")' in step["run"]


def test_gate_attests_the_exact_candidate(release: dict) -> None:
    jobs = release["jobs"]
    for name in ("preparation", "package"):
        assert jobs[name]["env"]["SOURCE_SHA"] == "${{ github.sha }}"
    step = jobs["gate"]["steps"][0]
    assert step["env"]["MERGE"] == "${{ github.sha }}"
    for key, path in (("PR", "number"), ("HEAD", "head.sha"), ("BASE", "base.sha")):
        assert step["env"][key] == "${{ github.event.pull_request." + path + " }}"
    assert "title=Release candidate::pr=%s base=%s head=%s merge=%s" in step["run"]
    assert '"$PR" "$BASE" "$HEAD" "$MERGE"' in step["run"]
