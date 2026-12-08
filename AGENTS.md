# Sonix Engineering Standards (`pstack` / `poteto-mode`)

All agents and contributors modifying this repository must follow these principles.

## Core Principles (`poteto-mode`)

1. **Evidence Before Confidence**: Inspect real source files and observed runtime/audio output before claiming a root cause or fix. Passing unit tests or validation never proves an audio render sounds good.
2. **Smallest Change First**: Make the minimum blast-radius change that solves the problem cleanly. Keep every feature universal across genres and SFX classes — never add one-off genre or asset hacks.
3. **Data Shape First**: Define Pydantic schemas (`sonix/schema.py`) before writing DSP or orchestration logic.
4. **Prove It Works**: Write automated tests and audition rendered audio before reporting completion.
5. **Deslop Before Shipping**: Strip dead code, redundant abstractions, and agent/narrative comments before committing.

## Strict `no-comments` (`comment-sicko`) Rule

Code must explain itself through descriptive symbol names, shallow cohesive helpers, and typed Pydantic models.

**Inline `#` comments are forbidden anywhere under `sonix/**/*.py`**, except for these narrow cases:
1. Legal or license headers (`SPDX-License-Identifier`)
2. Tool or linter pragmas (`# noqa`, `# type: ignore`, `# pragma:`, `# fmt:`, `# pylint:`)
3. External vendor, OS, or protocol constraints that code cannot reshape (must begin with `# EXTERNAL:` or cite an `http://` / `https://` issue or RFC URL)

Do NOT leave narrative, section-numbering, workaround, or explainer comments (`# 1. ...`, `# Helper`, `# Fast path`, `# TODO`). If code is unclear without a comment, extract a well-named helper function or fix the underlying smell instead.

This rule is mechanically enforced by `tests/test_no_comments.py`.
