"""The bonus feature must stay completely outside the interview harness."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BONUS_REFERENCE = re.compile(r"\bbonus(?:\.sourcing)?\b", re.IGNORECASE)


def _iter_python_files():
    for relative in ("interviewer", "harness", "ranking", "scripts"):
        directory = ROOT / relative
        if not directory.exists():
            continue
        for path in sorted(directory.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            yield path
    copilot = ROOT / "copilot.py"
    if copilot.exists():
        yield copilot


def test_no_core_module_imports_or_mentions_bonus():
    offenders = []
    for path in _iter_python_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        if BONUS_REFERENCE.search(text):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], f"core modules reference the bonus tree: {offenders}"


def test_bonus_does_not_import_core_packages():
    forbidden = re.compile(
        r"^\s*(?:from|import)\s+(?:interviewer|harness|ranking|copilot)\b", re.MULTILINE
    )
    offenders = []
    for path in sorted((ROOT / "bonus" / "sourcing").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if forbidden.search(text):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == [], f"bonus tree imports core packages: {offenders}"
