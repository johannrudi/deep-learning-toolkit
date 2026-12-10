<!--
SPDX-FileCopyrightText: 2024-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md

This codebase changes quickly. Learn the code from the source, the tests, and from the history of plans in `docs/dev/features/`, not from this file. When suggesting changes, aim for clarity and simplicity, not to preserve existing patterns in code; backward compatibility is not a concern.

## Commands

- run `make help` to list the targets; prefer them over calling tools directly
- run `make test TESTS="<files or node ids>"` to select tests, e.g. `make test TESTS="tests/test_<module>.py::test_<name>"`; `TESTS` works with `test`, `testq`, `testv`, and `testvv`

## Before finishing a change

- run `make lint-fix` to fix lint errors and format the code
- run `make check` and `make testq`; both must pass
- run `make license-check` to check SPDX copyright and license headers of all files with `reuse lint`
- report what you ran and what failed or was skipped

## Environment

- `.venv` is set up for this machine with one accelerator group (`cpu`, `cu126`, `cu128`, `cu130`, `cu132`, or `xpu`; see `pyproject.toml`) that selects the `torch` build; do not change it
- **never run** `uv sync`, `uv add`, `uv remove`, `uv lock`, or `pip`; if a dependency is missing or must change, ask the user
- run commands without a `make` target with `uv run --no-sync`; without `--no-sync`, `uv run` re-syncs to the default groups and replaces the `torch` build

## CI

- `.github/workflows/ci.yml` runs `make check`, `make license-check`, and `make testq` on the minimum Python version (in sync with `pyproject.toml`)
- CI sets `UV_LOCKED=1`; a stale `uv.lock` fails the build
- CI runs `uv sync --group cpu` and sets `UV_NO_SYNC=1`, so `uv run` in the Makefile reuses that environment

## Release

- run `make version` to read the current version
- run `make version-patch` (or `version-minor`, `version-major`) to bump `project.version` in `pyproject.toml` and sync `CITATION.cff`
- `uv version` also updates `uv.lock`; commit `pyproject.toml`, `uv.lock`, and `CITATION.cff` together
- do not add a version to `src/dlk/__init__.py`; `__version__` is read from the installed package metadata
- run `make citation-check` to validate `CITATION.cff` after editing it
- run `make build` to build the sdist and wheel
- tag the release commit as `v{version}` and push the tag
- publish by creating a GitHub release; `.github/workflows/release.yml` uploads to PyPI with trusted publishing

## Licensing

- add an SPDX header to every new file with `uv run --no-sync reuse annotate`; `docs/dev/guides/reuse.md` gives the license per file type and the exceptions

## Git

- **never** use git worktrees without the user's explicit permission
- **never** commit without the user's explicit permission
- **never** use git stash without the user's explicit permission

## Code rules

- use descriptive parameter names (for example: `input_size`, `output_size`, `hidden_layers_sizes`)
- use `<layer>_activation` and `<layer>_kwargs` naming patterns for layer options
- label each block of code with a short phrase that starts with a lowercase verb and has no final period, e.g. `sweep over message sizes`
- capitalize a comment that starts with a noun, e.g. `Presets of variants`
- keep comments short: say what the code does and why, not how

### Python

- reject invalid constructor and function arguments with `ValueError` or `TypeError`; name the bad value and the valid choices
- check tensor shapes in `forward` with `assert` and a message that states the expected and the actual shape, e.g. `expected a 3D input tensor, got shape ...`
- write docstrings in the Google Python Style Guide format (arguments, returns, raises)
- docstrings are Markdown, not reStructuredText: mark code with single backticks, e.g. `` `net` ``, never double backticks
- use `r"""..."""` for math notation when needed
- write explanatory bullets in docstrings tersely, subject first, then a colon and the reason, in one line (two at most)

## Documentation (Markdown)

- **never** wrap lines in markdown `.md` files
- see `docs/AGENTS.md` for the rules on documentation and plan documents
