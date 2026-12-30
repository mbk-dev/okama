"""Keep the promotion workflow tied to the PR merge and all mandatory jobs."""

import json
import subprocess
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


def workflow(name: str) -> dict:
    path = Path(__file__).resolve().parents[1] / ".github/workflows" / name
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


@pytest.mark.parametrize(
    ("repo", "ref", "allowed"),
    [
        ("org/project", "dev", True),
        ("fork/project", "dev", False),
        ("org/project", "feature", False),
        ("org/project", "DEV", False),
    ],
)
def test_execute_source_guard(release: dict, repo: str, ref: str, allowed: bool) -> None:
    script = release["jobs"]["source"]["steps"][0]["run"]
    result = subprocess.run(
        ["bash", "-ec", script],
        check=False,
        env={"GITHUB_REPOSITORY": "org/project", "HEAD_REPO": repo, "GITHUB_HEAD_REF": ref},
    )
    assert (result.returncode == 0) is allowed


@pytest.mark.parametrize("job", ["source", "tests", "package", "lint", "preparation", "audit", "codeql"])
@pytest.mark.parametrize("outcome", ["success", "skipped", "failure", "cancelled", "missing", "replacement"])
def test_execute_gate(release: dict, job: str, outcome: str) -> None:
    gate = release["jobs"]["gate"]
    needs = {name: {"result": "success"} for name in gate["needs"]}
    if outcome == "missing":
        del needs[job]
    elif outcome == "replacement":
        needs["unrelated"] = needs.pop(job)
    else:
        needs[job]["result"] = outcome
    result = subprocess.run(
        ["bash", "-ec", gate["steps"][0]["run"]],
        check=False,
        capture_output=True,
        text=True,
        env={"NEEDS": json.dumps(needs), "PR": "7", "BASE": "base", "HEAD": "head", "MERGE": "merge"},
    )
    assert (result.returncode == 0) is (outcome == "success"), result.stderr
    assert ("::pr=7 base=base head=head merge=merge" in result.stdout) is (outcome == "success")


def test_only_scan_runs_on_development_prs_and_no_workflow_runs_on_push() -> None:
    directory = Path(__file__).resolve().parents[1] / ".github/workflows"
    pr_workflows = set()
    for path in directory.iterdir():
        if path.suffix not in {".yml", ".yaml"}:
            continue
        triggers = workflow(path.name)["on"]
        assert "push" not in triggers, path.name
        assert "pull_request_target" not in triggers, path.name
        if "pull_request" in triggers:
            pr_workflows.add(path.name)
    assert pr_workflows == {"security-audit.yml", "tests.yml"}


def test_reuse_scheduled_audits(release: dict) -> None:
    jobs = release["jobs"]
    for job, filename, cron in [
        ("codeql", "codeql-analysis.yml", "41 2 * * 1"),
        ("audit", "security-audit.yml", "41 3 * * 1"),
    ]:
        data = workflow(filename)
        assert jobs[job]["uses"] == f"./.github/workflows/{filename}"
        assert "workflow_call" in data["on"] and "push" not in data["on"]
        assert data["on"]["schedule"] == [{"cron": cron}]
        if job == "codeql":
            assert set(data["on"]) == {"workflow_call", "schedule"}
            assert (
                jobs[job]["permissions"]
                == data["permissions"]
                == {"contents": "read", "security-events": "write", "actions": "read"}
            )
        else:
            assert data["on"]["workflow_call"]["inputs"]["full"] == {"required": "true", "type": "boolean"}
            assert data["permissions"] == {"contents": "read"}


def test_candidate_packages_are_artifacts_only(release: dict) -> None:
    package = release["jobs"]["package"]
    assert package["permissions"] == {"contents": "read"}
    steps = package["steps"]
    assert [step["uses"].split("@")[0] for step in steps if "uses" in step] == [
        "actions/checkout",
        "astral-sh/setup-uv",
        "actions/upload-artifact",
    ]
    scripts = [step["run"] for step in steps if "run" in step]
    assert len(scripts) == 1
    assert "uv build " in scripts[0] and "twine check --strict" in scripts[0]
    assert steps[-1]["with"]["name"] == "okama-distributions-${{ env.SOURCE_SHA }}"
    for job in release["jobs"].values():
        assert job.get("permissions", {}).get("id-token") != "write"
        for step in job.get("steps", []):
            assert "pypi-publish" not in step.get("uses", "").lower()
            command = " ".join(step.get("run", "").lower().split())
            for upload in ("twine upload", "uv publish", "poetry publish", "flit publish", "pypi.org/legacy"):
                assert upload not in command


def test_pr_scanner_stays_independent_of_full_release_audit(release: dict) -> None:
    scan = workflow("security-audit.yml")
    assert scan["on"]["pull_request"] == {"types": ["opened", "synchronize", "reopened", "edited"]}
    assert release["jobs"]["audit"]["with"] == {"full": "true"}
    audit = scan["jobs"]["audit"]
    assert (
        audit["name"]
        == "${{ github.event_name == 'pull_request' && !inputs.full && 'Gitleaks' || 'Full source audit' }}"
    )
    (scanner,) = [step for step in audit["steps"] if "./gitleaks git" in step.get("run", "")]
    assert scanner["if"] == "${{ github.event_name == 'pull_request' && !inputs.full }}"
    assert "--exit-code 1" in scanner["run"]
    assert not scanner.get("continue-on-error")
