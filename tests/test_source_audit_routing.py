"""Check the source audit selected for each supported GitHub Actions event."""

import re
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/security-audit.yml"
FULL_ACTION = "mbk-dev/cbrapi/.github/actions/security-audit@08be62bd91bcc85c04605889701a4bcd34e25a07"
SCANNER_SHA256 = "551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"


class TestSourceAuditRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.workflow = WORKFLOW.read_text(encoding="utf-8")
        self.steps = re.split(r"^      - ", self.workflow, flags=re.MULTILINE)[1:]

    def test_all_prs_and_full_audit_triggers_without_push(self) -> None:
        triggers = self.workflow.split("\non:\n")[1].split("\npermissions:")[0]
        self.assertCountEqual(
            re.findall(r"^  (\w+):", triggers, re.MULTILINE),
            ["pull_request", "workflow_dispatch", "schedule", "workflow_call"],
        )
        self.assertNotIn("paths", triggers)
        self.assertIn("types: [opened, synchronize, reopened, edited]", triggers)
        self.assertIn("full:\n        type: boolean\n        required: true", triggers)

    def test_pr_scan_and_full_audit_have_exclusive_guards(self) -> None:
        scan, audit = [step for step in self.steps if "./gitleaks git" in step or "actions/security-audit@" in step]
        self.assertIn("if: ${{ github.event_name == 'pull_request' && !inputs.full }}", scan)
        self.assertIn("if: ${{ github.event_name != 'pull_request' || inputs.full }}", audit)
        self.assertIn(f"uses: {FULL_ACTION}", audit)
        self.assertNotIn("stage:", audit)

    def test_pr_scan_pins_scanner_and_blocks_findings(self) -> None:
        (scan,) = [step for step in self.steps if "./gitleaks git" in step]
        self.assertIn(f"{SCANNER_SHA256}  scan.tar.gz' | sha256sum -c -", scan)
        self.assertIn("./gitleaks git --redact --exit-code 1", scan)
        self.assertIn("$BASE..$HEAD", scan)
        self.assertNotIn("continue-on-error", self.workflow)
        self.assertNotIn("|| true", scan)

    def test_pr_scan_attests_both_merge_parents(self) -> None:
        (scan,) = [step for step in self.steps if "./gitleaks git" in step]
        notice = scan.index("AI Inspector checkout evidence::pr=$PR base=$BASE head=$HEAD")
        self.assertIn('test "$(git rev-parse HEAD^1)" = "$BASE"', scan[:notice])
        self.assertIn('test "$(git rev-parse HEAD^2)" = "$HEAD"', scan[:notice])


if __name__ == "__main__":
    unittest.main()
