"""Exercise audit routing for direct events and reusable workflow callers."""

import re
from pathlib import Path

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/security-audit.yml"
FULL_ACTION = "mbk-dev/cbrapi/.github/actions/security-audit@08be62bd91bcc85c04605889701a4bcd34e25a07"


@pytest.fixture
def workflow() -> dict:
    # Keep GitHub's "on" key as text instead of a YAML 1.1 boolean.
    return yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def enabled(guard: str, event: str, full: bool) -> bool:
    """Evaluate the two predicates supported by this workflow, without eval."""
    match = re.fullmatch(r"\$\{\{\s*github\.event_name (==|!=) '([a-z_]+)' (&&|\|\|) (!?)inputs\.full\s*\}\}", guard)
    assert match, f"Unsupported audit expression {guard}"
    comparison, trigger, operator, negation = match.groups()
    left = (event == trigger) == (comparison == "==")
    right = full != bool(negation)
    return (left and right) if operator == "&&" else (left or right)


def test_all_prs_and_full_audit_triggers_without_push(workflow: dict) -> None:
    triggers = workflow["on"]
    assert set(triggers) == {"pull_request", "workflow_dispatch", "schedule", "workflow_call"}
    assert triggers["pull_request"] == {"types": ["opened", "synchronize", "reopened", "edited"]}
    assert triggers["workflow_call"]["inputs"]["full"] == {"type": "boolean", "required": "true"}


@pytest.mark.parametrize(
    ("event", "full", "expected"),
    [
        ("pull_request", False, "scan"),
        ("pull_request", True, "audit"),
        ("schedule", False, "audit"),
        ("workflow_dispatch", False, "audit"),
        ("workflow_dispatch", True, "audit"),
    ],
)
def test_select_one_stage(workflow: dict, event: str, full: bool, expected: str) -> None:
    steps = workflow["jobs"]["audit"]["steps"]
    selected = []
    for step in steps:
        if "if" in step and not enabled(step["if"], event, full):
            continue
        if "./gitleaks git" in step.get("run", ""):
            selected.append("scan")
        if step.get("uses") == FULL_ACTION:
            assert "stage" not in step["with"]
            selected.append("audit")
    assert selected == [expected]


def test_scanner_fixture_and_pr_use_the_same_blocking_step(workflow: dict) -> None:
    job = workflow["jobs"]["audit"]
    (step,) = [s for s in job["steps"] if "./gitleaks git" in s.get("run", "")]
    assert "continue-on-error" not in job and "continue-on-error" not in step
    commands = [line.strip() for line in step["run"].splitlines()]
    checksum = "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"
    assert f"echo '{checksum}  scan.tar.gz' | sha256sum -c -" in commands
    assert commands.index("verify_scanner") < commands.index('scan "$GITHUB_WORKSPACE" "$BASE" "$HEAD"')
    assert "|| true" not in step["run"]
    assert "openssl rand" not in step["run"], "Use reproducible fixture input"
