<!--
SPDX-FileCopyrightText: 2024-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md

## Setup

- use Python `>=3.11`
- use `uv` version `>=0.12.1,<0.13`
- run `uv sync` to create `.venv` and install the default `dev` dependency group
- run `uv sync --group cpu` to install the CPU-only `torch` build; use `cu126`, `cu128`, `cu130`, or `cu132` for CUDA builds, or `xpu` for Intel GPUs
- without an accelerator group, `torch` resolves from PyPI: CUDA on Linux, CPU on macOS and Windows
- enable at most one accelerator group; they are declared in `tool.uv.conflicts` and `uv sync --all-groups` fails
- run `uv lock` after changing dependencies in `pyproject.toml`
- do not run `pip install -e ".[dev]"`; `dev` is a dependency group, not an extra

## Tests

- run `make format` to format Python files in `src/dlk`, `tests`, and `examples` with `black` and `isort`
- run `make format-check` to check `isort` and `black` formatting in `src/dlk`, `tests`, and `examples` without modifying files
- run `make compile` to compile Python files in `src/dlk`, `tests`, and `examples`
- run `make lint` to run `basedpyright` across `src/dlk`, `tests`, and `examples`
- run `make license-check` to check SPDX copyright and license headers of all files with `reuse lint`
- run `make test` to run `pytest` across the codebase
- run `make testq` to run `pytest -q` across the codebase
- run `make testv` to run `pytest -v` across the codebase
- run `make testvv` to run `pytest -sv` across the codebase
- run `make test TESTS="<files or node ids>"` to run specific tests; `TESTS` works with every test target

## CI

- `.github/workflows/ci.yml` runs `make compile`, `make format-check`, `make lint`, `make license-check`, and `make test` on Python 3.11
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

- add an SPDX header to every new file with `uv run reuse annotate`; `docs/guides/dev/reuse.md` gives the license per file type and the exceptions

## Git

- **never** use git worktrees without the user's explicit permission
- **never** commit without the user's explicit permission
- **never** use git stash without the user's explicit permission

## Code rules

- use descriptive parameter names (for example: `input_size`, `output_size`, `hidden_layers_sizes`)
- use `*_activation` and `*_kwargs` naming patterns for layer options
- validate input dimensions in `forward` methods with informative assertion messages

## Comment and docstring style

- docstrings are in the Google Python Style Guide, they document arguments, returns, etc.
- use `r"""..."""` for math notation when needed
- Python comments (beginning with `#`) start with a lowercase verb in most cases; if a comment starts with a noun, capitalize the first letter
- keep comments short: say what the code does and why, not how

## Documentation (Markdown)

- **never** wrap lines in markdown `.md` files

Developer documents in `docs/`:

- file names are `YEAR.NNN__<topic>__X-<tag>.md` with `NNN` a three-digit integer starting at `001` incremented per topic, `X` a counter for tags starting at `1`
- `docs/features` has documents about new features
- `docs/migrations` has documents about migrations (e.g., build systems, docs generator, ...)
- `docs/surveys` has literature surveys

User documents in `docs/`:

- `docs/guides/` has workflows for users
- `docs/releases` has changelogs
