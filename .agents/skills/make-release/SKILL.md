---
name: make-release
description: Prepare, validate and publish an okama Python release through protected dev and master branches, GitHub, Read the Docs and PyPI. Use for requests such as “выпусти версию”, “сделай релиз okama” or “release okama”.
---

# Release okama

Use the version and scope requested by the owner. A full release request covers
normal integration, tagging, publication and post-release sync. A draft, audit
or version assessment leaves remote state unchanged. Respect explicit limits.
Follow the project's TDD and retry rules for any implementation fixes.

## 0. Preflight and recovery

Work in the task worktree of `mbk-dev/okama`. Identify the main checkout with
`git worktree list --porcelain`. Keep other checkouts and their environments intact.
Check status, outgoing history, GitHub identity, current branch protections and
open release PRs. Fetch origin/dev, origin/master and tags. Start a dedicated
preparation branch named `release/<version>` at verified dev. Record both base SHAs and the last published tag.

Check the local and remote tag, GitHub release, exact PyPI version JSON and existing
artifacts before creating anything. Resume from the last verified step for this
version. Resolve any mismatched commit, tag, digest or unknown upload outcome
before continuing. Preserve published history, partial uploads and recovery files.
Use ordinary pushes and required reviews throughout. Destructive recovery needs
separate authorization.

Run `uv sync`, then check `sys.executable`, Python version, `okama.__file__` and
`okama.__version__` with `uv run --no-sync python`. Confirm this worktree and
its installed metadata. Check `gh auth status`, `command -v pandoc` and
`uv run --no-sync python scripts/with_pypi_token.py --check`. Confirm the PyPI
credential is intended for this project and registry. Presence alone does not
establish registry acceptance. Read READTHEDOCS_TOKEN privately from the main
checkout's ignored .env if available. Keep credentials out of arguments, logs
and tracked files.

## 1. Resolve dependencies

Run `uv lock --upgrade` and `uv sync`. Keep uv.lock local. Record significant
changes for the notes and preserve declared dependency ranges.

## 2. Test before changing the version

Check host capacity and limit nested parallelism. Run the full suite in the
worktree environment and execute every notebook serially with its own temporary
kernel registration. Run this block in one shell and check the exit status.

```bash
set -e
uv run --no-sync pytest tests -q
uv run --no-sync python - <<'PY'
import os
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as root:
    os.environ["JUPYTER_PATH"] = f"{root}/share/jupyter"
    subprocess.run([sys.executable, "-m", "ipykernel", "install", "--prefix", root,
                    "--name", "python3", "--display-name", "Python 3"], check=True)
    subprocess.run([sys.executable, "-m", "pytest", "--nbmake", "--nbmake-kernel=python3",
                    "-n=1", "examples", "-q"], check=True)
PY
```

Read the minimum Python from project.requires-python. Test imports and the full
unit suite on that interpreter using a fresh separate environment. The main
run covers this step only when it already uses the minimum. Keep the main
environment intact. For the current constraint format use the following.

```bash
set -e
MIN=$(uv run --no-sync python -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["requires-python"].split(">=")[1].split(",")[0])')
MIN_ENV=$(mktemp -d)/minimum
UV_PROJECT_ENVIRONMENT="$MIN_ENV" uv sync --python "$MIN" --no-default-groups --group test
"$MIN_ENV/bin/python" -c 'import sys, okama; print(sys.version, okama.__file__, okama.__version__)'
"$MIN_ENV/bin/python" -m pytest tests -q
uv run --no-sync python -V
```

Confirm the minimum interpreter and import path. Check that the Tests workflow
covers every supported Python version. Resolve failures before proceeding.

## 3–4. Lint and documentation

Run both Ruff checks and all pre-commit hooks. Review any fixes, rerun both
checks after edits and keep unrelated changes separate.

```bash
set -e
uv run ruff check .
uv run ruff format --check .
uv run pre-commit run --all-files
uv run python -m sphinx -E -b html docs docs/_build/html
```

Inspect Sphinx output for tracebacks, failed plots and new warnings even on a
zero exit. Use the existing autosummary configuration. Check .readthedocs.yml
for parity with hosted builds. Resolve missing Pandoc before retrying.

## 5–7. Version, CHANGELOG.md and requirements

Use the requested version or explain the SemVer choice from the public API diff.
Edit only project.version in pyproject.toml for the version bump. Run `uv sync`
and verify the imported version matches the requested version.

Review the complete diff and non-merge history since the last published tag.
Reconcile existing Unreleased entries with all changes, including fixes and
user-visible performance improvements. Preserve unrelated pending entries.
Add a dated version section below Unreleased with a short introduction and
applicable Added, Changed, Fixed and Docs sections. Name specific classes and
methods. Link each referenced notebook. Explain migration steps and changed
numerical results. Write in English. Present the theme and upgrade impact
to the user. Extract the version body into a private temporary notes file
for GitHub. Preserve prior entries. Check direct runtime requirements against
requirements.txt and the docs group against docs/requirements.txt.

## 8. Integrate through protected branches

Inspect staged paths, secrets and the complete outgoing range. For the
preparation PR, build local candidates from the reviewed worktree in a
temporary directory and run the metadata and strict Twine checks in step 11.
Only the final tagged artifacts qualify for publication.

```bash
set -e
CANDIDATE_DIR=$(mktemp -d)
uv build --no-sources --out-dir "$CANDIDATE_DIR"
uvx --from twine twine check --strict "$CANDIDATE_DIR"/*.whl "$CANDIDATE_DIR"/*.tar.gz
```

Commit with `chore(release): prepare vX.Y.Z`. Push the preparation branch.
Use a PR into dev with the linked release task, acceptance criteria and evidence.
Verify required checks on the exact head, including the Python matrix, Lint,
package build and ai-inspector/acceptance. Confirm the Release preparation
job actually passed on this head. A skipped job leaves the notebook and
pre-commit checks unverified. Merge normally with the checked head
SHA. Fetch and verify the resulting dev commit and its CI.

Compare fresh origin/master..origin/dev with the reviewed changes. Reconcile
any intervening commits. Promote dev to master by PR. Verify all applicable
checks including ai-inspector/release according to project policy. Respect
any selected full review. Inspect CodeQL and other applicable workflows.
Merge the verified head through branch protection. Check the final master SHA,
its tree against the approved release tree, package metadata and its own CI.
Use the project CI waiting policy. A stale result or pending gate blocks publication.

Create an annotated vX.Y.Z tag on that exact master SHA. Push only that tag.
Verify its peeled remote commit before creating the release.

## 9. GitHub Release

Check for an existing release before creating or retrying. Use the verified
tag and the reviewed notes. Set VER to the tag including v and NOTES to the file.

```bash
gh release create "$VER" --verify-tag --target master --title "$VER" --notes-file "$NOTES"
gh release view "$VER" --json url,tagName,isDraft,isPrerelease
```

## 10. Verify Read the Docs before PyPI

Use the Read the Docs v3 project endpoint
`https://readthedocs.org/api/v3/projects/okama/` with private Token authentication.
Inspect `builds/?limit=30` by exact version slug vX.Y.Z and verify the commit.
A successful latest build can coexist with a cancelled tag build on the same SHA.
Poll pending builds at 30-second intervals. Check timestamps and command results
on the specific build page for long waits. Report a failed build with its URL
and resolve the cause before proceeding.

For a cancelled duplicate, verify no replacement is running and POST once to
`versions/{slug}/builds/`. If inactive, activate the version via PATCH on
`versions/{slug}/` with `{"active":true}` and check for an automatic build first.
Reconcile uncertain responses before retrying. Confirm HTTP 200 and the expected
content at both `https://okama.readthedocs.io/en/latest/` and the version's own
`https://okama.readthedocs.io/en/vX.Y.Z/`. Without API access use both public pages.
A redirect to another version is insufficient.

## 11. Verify and publish the final artifacts

Set VERSION to the bare version from the tagged project metadata, VER to
v followed by VERSION and ARTIFACT_DIR to a fresh directory. Reuse that
directory for verification and publication, including any recovery.

```bash
set -e
VERSION=$(uv run --no-sync python -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
VER="v$VERSION"
test "$(git rev-parse HEAD)" = "$(git rev-parse "$VER^{commit}")"
ARTIFACT_DIR=$(mktemp -d)
```

Use the validated Tests workflow artifact for the exact tagged master push
or build from a clean checkout of that commit with
`uv build --no-sources --out-dir "$ARTIFACT_DIR"`. Use a fresh version-specific
directory. Check the workflow source-sha.txt and SHA256SUMS when downloading.
Inspect wheel METADATA and sdist PKG-INFO for name, version and Requires-Python.
Verify archive contents and preserve both files and their digests.

```bash
set -e
WHEEL="$ARTIFACT_DIR/okama-$VERSION-py3-none-any.whl"
SDIST="$ARTIFACT_DIR/okama-$VERSION.tar.gz"
uvx --from twine twine check --strict "$WHEEL" "$SDIST"
shasum -a 256 "$WHEEL" "$SDIST"
```

After all gates pass, confirm the destination and check exact-version PyPI JSON
again. Upload only the verified files using the repository credential wrapper.

```bash
uv run --no-sync python scripts/with_pypi_token.py -- uv publish "$WHEEL" "$SDIST"
```

Compare filename and SHA-256 for each file at
`https://pypi.org/pypi/okama/{version}/json` with the preserved artifacts.
On partial success, reconcile registry state and upload only a missing file
from that same verified pair. A digest mismatch blocks further uploads.

## 12. Synchronize and report

Fetch both branches. Check master contains the released commit and dev has
no unreviewed divergence. Fast-forward dev when permitted. Where protection
requires a PR, use the normal master-to-dev sync PR with required checks.
Verify ancestry and content, reporting the actual merge method. Pause on
divergence for the owner's decision. Preserve existing branches and kernels.

Run `uv sync` in the retained release worktree and confirm the installed version.
Check for an existing kernel before registering
`uv run --no-sync python -m ipykernel install --user --name="okama$VERSION" --display-name="okama$VERSION"`.
Verify its executable and imported version. Retain its backing environment.

Report version, tag, GitHub and PyPI links, hosted docs, branch sync and kernel.
For a partial release state exactly what was published, the blocker and remaining
steps. Preserve evidence and obtain authorization before destructive cleanup.
