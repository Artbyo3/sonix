"""Enforce Poteto pstack no-comments (comment-sicko) rule across sonix/."""
from __future__ import annotations

import io
from pathlib import Path
import tokenize


_ALLOWED_PREFIXES = (
    "#!",
    "# SPDX-",
    "# noqa",
    "# type: ignore",
    "# pragma:",
    "# fmt:",
    "# pylint:",
    "# EXTERNAL:",
)


def _is_allowed_comment(line_no: int, text: str) -> bool:
    stripped = text.strip()
    if stripped.startswith("#!") and line_no == 1:
        return True
    if any(stripped.startswith(prefix) for prefix in _ALLOWED_PREFIXES):
        return True
    if "http://" in stripped or "https://" in stripped:
        return True
    return False


def test_no_disallowed_agent_comments():
    root = Path(__file__).resolve().parent.parent / "sonix"
    violations = []
    for py_file in sorted(root.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(src).readline)
        for tok in tokens:
            if tok.type == tokenize.COMMENT and not _is_allowed_comment(tok.start[0], tok.string):
                rel = py_file.relative_to(root.parent)
                violations.append(f"{rel}:{tok.start[0]}: {tok.string}")
    assert not violations, "Disallowed comments found (pstack no-comments rule):\n" + "\n".join(violations)
