# Release gate implementation plan

> **For agentic workers:** Use superpowers:executing-plans or superpowers:subagent-driven-development. Track each step below.

**Goal:** Run scoped development checks, automatically merge accepted PRs into dev and require full validation for promotion.
**Architecture:** Run the PR scan independently. Aggregate all release jobs on the PR merge revision. Keep review and evidence validation in the external service.
**Tech Stack:** GitHub Actions, rulesets, uv, Python 3.11–3.14.
**Spec:** [Issue 256](https://github.com/mbk-dev/okama/issues/256)

## Global Constraints

Keep both branches PR-only. Never publish from CI. Preserve scheduled audits, private configuration and tagged artifact checks.

## Review Focus

- Reject a fork named dev and a feature branch with the same commit.
- Reject skipped or absent jobs even when other jobs pass.
- Invalidate results on base and head changes.
- Run Gitleaks even for documentation PRs.
- Prevent old open PRs from merging under stale checks.

### Task 1: Route workflows

Files: .github/workflows/{tests,ruff,security-audit,codeql-analysis}.yml.
Interface: Gitleaks on PRs and Release gate for master.
- [x] Exercise push and PR routing with parsed YAML. Expect no push jobs and only Gitleaks for dev. Verify failure before editing.
- [x] Combine release jobs on the merge SHA, including provenance and an always-running result check. Preserve scheduled scans.
- [x] Exercise the gate with success, skipped, missing, cancelled, failed and foreign inputs. Only all-success from local dev passes. Validate workflow syntax.

### Task 2: Bind development evidence

Interface: linked issue criteria, exact PR, base, source, task set, author results and three PASS reviews.
- [x] In the private service test the project policy against missing, stale, failed, skipped and valid evidence, BLOCK and UNKNOWN, and zero calls for master. Verify failures.
- [x] Configure the development policy and disable release processing. Run service tests and both Ruff checks.
- [x] Align AGENTS.md, CONTRIBUTING.md and .agents/skills/make-release/SKILL.md. Run uv run python scripts/check_release_skill.py and both Ruff checks. Review both diffs before committing.

### Task 3: Automatically merge accepted PRs into dev

Interface: current PR, live dev SHA, reviewed head, author evidence, three primary PASS receipts, published acceptance and Gitleaks.
- [x] Start with an offline test that expects exactly one merge of the approved head. Verify that it fails before implementing automatic merge.
- [x] Implement opt-in automatic merge only for the configured repository and dev target. The session model posts its evidence without human sign-off. A separate, trusted merge identity must respect branch protection.
- [x] Recollect the evidence immediately before merging. Require current checks from their configured publishers, use the exact head SHA and record the returned merge SHA. Pin the scanner workflow on both revisions and verify the PR, attempt, job and checkout notice. Keep shadow advisory.
- [x] Test drafts, other branches including master, failed or missing checks, stale inputs, concurrent changes, a duplicate notification and an uncertain response. Never replay an uncertain merge without reconciliation.
- [ ] Verify a representative PR merged automatically into dev and record the PR, reviewed head and resulting commit. Never promote to master automatically.

### Task 4: Verify the promotion independently

- [x] Isolate development merge permissions. Keep existing PR and issue comments available. Exclude the development merge App from the master push allowlist and enforce restrictions for administrators.
- [x] Stage the release candidate on master PRs and preserve the existing Python and Lint checks for dev PRs during transition.
- [ ] Require an independent, model-free Promotion source check from the configured publisher on the test merge. Validate the repository, source and target refs, both parents, approved workflow digests and the latest successful Release gate attempt with its PR, base, head and merge notice.
- [ ] Exercise fork, feature, stale, changed workflow and missing evidence cases. Confirm live branch requirements before retiring the old release check.

### Task 5: Transition and demonstrate

Keep the current requirements throughout staging. Land the new scan and
release jobs with the previous required producers still available. Verify
the new results on updated open PRs before removing redundant producers.
Use an independently enforced release source and workflow identity. A check
name from a PR-controlled workflow alone is insufficient. Require strict
branch protection and deny the development merge identity updates to
master. Verify the denial before enabling automatic merging. The merge API
pins the head but cannot atomically pin the target branch.

If a new check cannot run or the inspection service is unavailable, pause
automatic merging and retain the previous protections. Restore the previous
producers before reverting any required check names.

Interface: effective rules and current PR checks.
- [ ] Snapshot rules and open PRs. Stage new producers before retiring old requirements. Revalidate every open PR and keep protection if any prerequisite fails.
- [ ] Verify a code PR and its pushes with gh run list and gh pr checks. Verify branch rules with gh api repos/mbk-dev/okama/rules/branches/{dev,master}.
- [ ] Record the dev to master dry run, candidate SHA, checks and distribution digests without merging or publishing. Close only with complete evidence.
