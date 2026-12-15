# Contributing to Okama

Thank you for your interest in _okama_ and wanting to contribute. Your help is much appreciated.

Here are some guidelines for contributing.

Please refer to the [RoadMap](https://github.com/mbk-dev/okama/blob/master/README.md#roadmap) for a list of areas where _okama_ could benefit
from. In addition, the following is always welcome:

- Read [how to report a bug](#bugsissues) and [open a bug report](https://github.com/mbk-dev/okama/issues/new/choose)
- Request new functionality and enhancement in [Discussions](https://github.com/mbk-dev/okama/discussions)
- Improve performance of existing code
- Help us to write tests. If you learn about quantitative finance and/or unit testing in python it's a good place to start. Test coverage of _okama_ could be verified at [Coveralls](https://coveralls.io/github/mbk-dev/okama?branch=dev).

## Guidelines

### Seek early feedback

Before you start coding your contribution, it may be wise to raise an issue on GitHub to discuss whether the contribution is appropriate for the project.

### Create a fork
First off, you should create a fork. Within your fork, create a new branch. Depending on what you want to do, choose one of the following prefixes for your branch:
- fix: <name of your fix> to be used for bug fixes
- feat: <name of new feature> to be used for adding a new feature

### Commit your changes
Make your changes to the code, and write sensible commit messages.

In general [Conventional Commits specification](https://www.conventionalcommits.org/en/v1.0.0/) is recommended for the commits.

### Development environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
`uv sync` from your clone. Python 3.14 is the contributor default; the library
supports Python 3.11–3.14. The test, docs, Jupyter and dev groups are installed
by default. Each worktree uses its own `.venv`; `uv.lock` stays local and is
not committed for this library.

Use `uv add <package>` for runtime dependencies and mirror their direct ranges
in `requirements.txt`; use `uv add --group <group> <package>` for development
dependencies. Run tests with `uv run pytest tests -q`.

### Code style

To keep everything consistent, the project uses [Ruff](https://github.com/astral-sh/ruff)
for linting and formatting. The configuration lives in `pyproject.toml` under
`[tool.ruff]` — treat it as the authoritative style guide.

Before committing, run:

```bash
uv run ruff check .
uv run ruff format --check .
```

Use `uv run ruff format .` to apply formatting. Fix every reported issue. If a warning is truly unavoidable, silence it with a
targeted `# noqa: <CODE>` comment on the offending line together with a short
rationale. Never disable rules globally or use a bare `# noqa`.

### Pre-commit hooks

We use [pre-commit](https://pre-commit.com/) to run Ruff automatically on every
`git commit`. The hook configuration is in [.pre-commit-config.yaml](.pre-commit-config.yaml)
and currently runs `ruff --fix` and `ruff-format` on the staged files.

**First-time setup** (once per clone):

```bash
uv sync --group dev                     # install declared development tools
uv run pre-commit install            # register the git hook
```

After this, `pre-commit` will run automatically on every `git commit` and
block the commit if any check fails. Ruff will auto-fix what it can — just
re-stage the modified files (`git add -u`) and commit again.

**Useful commands:**

```bash
# run all hooks against every file in the repo (not just staged ones)
uv run pre-commit run --all-files

# run a specific hook
uv run pre-commit run ruff --all-files

# update hook versions pinned in .pre-commit-config.yaml
uv run pre-commit autoupdate

# bypass hooks for a single commit (discouraged — use only when justified)
git commit --no-verify
```

If a hook fails on CI but passes locally, make sure your local hooks are
installed and up to date (`pre-commit install && pre-commit autoupdate`).

### Testing

Any contributions **must** be accompanied by unit tests (written with `pytest`). These are very simple to write. Just find the relevant test file (or create a new one), and write some `assert` statements. If you need a data presets please use [tests/conftests.py](tests/conftests.py) fixtures. Tests should cover core functionality, warnings/errors (check that they are raised as expected), and limiting behaviour or edge cases.

### Documentation

We would appreciate if changes are accompanied by relevant documentation.

Inline comments (and docstrings!) are great when needed, but don't go overboard. A lot of the explanation can and should be offloaded to ReadTheDocs. Docstrings should follow [PEP257](https://stackoverflow.com/questions/2557110/what-to-put-in-a-python-module-docstring) semantically. Okama uses `sphinx` and "numpy" style generate Documentation automatically from docstrings.

### Create a Pull Request
Create a new [Pull Request](https://github.com/mbk-dev/okama/pulls). Describe what your changes are in the Pull Request. If your contribution fixes a bug, or adds a features listed under [issues](https://github.com/mbk-dev/okama/issues) as "#12", please add "fixes #12" or "closes #12". 

## Questions

If you have any questions related to the project, it is probably easiest to ask it in [Discussions](https://github.com/mbk-dev/okama/discussions).

## Bugs/issues

**Suspected security vulnerability?** Please keep the details out of public
issues and discussions. Contact the project author privately using the email
listed in [pyproject.toml](pyproject.toml).

[Search open and closed issues](https://github.com/mbk-dev/okama/issues?q=is%3Aissue)
before filing a report. If someone has already reported the same bug, add any
new details there. Use [Discussions](https://github.com/mbk-dev/okama/discussions)
for usage questions and feature ideas.

[Open a bug report](https://github.com/mbk-dev/okama/issues/new/choose) for each
distinct problem. Reports are public. Replace private holdings with sample data
and remove credentials, account identifiers and personal details from logs.

- **Title.** Name the affected operation and the symptom. For example,
  `Portfolio.drawdowns returns zero after a first-month loss`.
- **Steps to reproduce.** Share the smallest example someone else can run,
  including imports and sample inputs. If the result depends on market data,
  include the symbols, currency and date range. For simulations, include the
  random seed if known. If the problem occurs during installation, share the
  command instead.
- **Actual result.** Paste the relevant output or traceback as text. For an
  intermittent problem, say how often it happens.
- **Expected result (Definition of Done).** Describe how someone can tell the
  bug is fixed using your example. Give a value, a tolerance or an observable
  outcome. A short sentence is enough. You do not need to propose a fix or
  write a test.
- **Environment.** Include the okama and Python versions and operating system.
  Mention relevant dependencies such as pandas or NumPy and the last working
  version if you know it.

### Example of a checkable outcome

With an opening value of 100, a 25% loss in the first month and a flat second
month, the portfolio is worth 75 at both month ends. In this example, the observed drawdowns
are `[0.0, 0.0]`. The fix is complete when `Portfolio.drawdowns`
returns `[-0.25, -0.25]` for those two months, with no extra row.
