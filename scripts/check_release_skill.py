"""Verify the shared release workflow in a Git checkout with symlinks enabled."""

import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
skill = root / ".agents/skills/make-release/SKILL.md"
entry = root / ".claude/skills/make-release"

if skill.resolve() != skill or not skill.is_file():
    raise SystemExit("Expected a regular native make-release skill")
if not skill.read_text(encoding="utf-8").startswith("---\nname: make-release\ndescription: "):
    raise SystemExit("Invalid make-release skill metadata")
if not entry.is_symlink() or os.readlink(entry) != "../../.agents/skills/make-release":
    raise SystemExit("Expected a relative link to the native make-release skill")
if not (entry / "SKILL.md").samefile(skill):
    raise SystemExit("The release skill paths must identify the same file")
