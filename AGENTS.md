# AGENTS.md

This codebase changes quickly: learn it from the source, the tests, and the plans in `docs/dev/features/`, not from this file. Favor clarity and simplicity over existing patterns; backward compatibility is not a concern.

## Commands

- run `make help` to list the targets; prefer them over calling tools directly
- before finishing, run the checks that fit the change; report what you ran and what failed or was skipped:
  - code: `make lint-fix`, `make check`, and the affected tests with `make test TESTS="<files or node ids>"`; `make testq` for broad changes
  - new files: `make license-check`
  - docs: `make test TESTS=tests/test_doc_links.py`
- **always** ask before running `make bench` or other long jobs

<!-- <only-python> -->

### Python environment

- **never** run `uv sync`, `uv add`, `uv remove`, `uv lock`, or `pip`; `.venv` belongs to the user, so ask if a dependency must change
- run commands without a `make` target with `uv run --no-sync`; plain `uv run` re-syncs `.venv`

<!-- </only-python> -->

## Git

- **never** commit, stash, or use worktrees without the user's explicit permission

## Code rules

- name variables after the domain: math symbols in numerical code (e.g. `n1d`, `D`), descriptive names in APIs (e.g. `input_size`)
- label each block of code with a short phrase that starts with a lowercase verb and has no final period, e.g. `sweep over message sizes`; capitalize a comment that starts with a noun
- keep comments short: say what the code does and why, not how
- add an SPDX header to each new file as `docs/dev/guides/reuse.md` describes

<!-- <only-python> -->

### Python

- reject invalid arguments with `ValueError` or `TypeError`; name the bad value and the valid choices
- check expected properties (e.g. tensor shapes, positive values) with `assert` and a message `expected ..., got ...`
- write docstrings in Google style and Markdown: single backticks for code, never double
- write explanatory bullets in docstrings tersely: subject, colon, reason, in one line

<!-- </only-python> -->

<!-- <only-project> -->
- name layer options `<layer>_activation` and `<layer>_kwargs`
<!-- </only-project> -->

## Docs

- **never** wrap lines in `.md` files
- follow `docs/AGENTS.md` when writing docs
