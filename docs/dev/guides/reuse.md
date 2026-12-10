---
title: Keeping files licensed with reuse
author: Johann Rudi
date: 2026-12-10
tags:
  - licensing
  - reuse
---

# Keeping files licensed with reuse

Every file states its copyright holder and license, following the [REUSE specification]. `make license-check` runs `reuse lint` and fails until every file is covered. While `REUSE.toml` is missing, it prints `SKIPPED` instead: licensing is not set up yet. For anything not covered here, see the [reuse tool documentation].

## Licenses

`LICENSE` holds the main license text for GitHub, and `LICENSES/` holds one text per license identifier in use. Most files carry an SPDX header; `REUSE.toml` covers the rest:

- **Files shared across repositories**: the files listed in `.agents/setup-agents.lock` carry no header, so that they stay identical in every repository.
- **Files that cannot hold a header**: notebooks, JSON files, images, and generated files such as `uv.lock`.

The entry for the shared files:

```toml
# Files shared across repositories; no header keeps them identical
[[annotations]]
path = [
    "AGENTS.md",
    "docs/AGENTS.md",
    "Makefile",
    "docs/dev/guides/releasing.md",
    "docs/dev/guides/reuse.md",
    "tests/test_doc_links.py",
    ".agents/setup-agents.lock",
]
precedence = "override"
SPDX-FileCopyrightText = "<year>-present <holder>"
SPDX-License-Identifier = "CC0-1.0"
```

<!-- <only-project> -->
Licenses in this repository:

| Files | License |
|---|---|
| Everything not listed below: code, documentation, configuration | `Apache-2.0` |
| Files shared across repositories, listed above | `CC0-1.0` |
| Images in `docs/images/` | `CC-BY-4.0` |
| `examples/opt/diffusion_flow_matching_2d_checkerboard.ipynb`, adapted from [facebookresearch/flow_matching] | `CC-BY-NC-4.0` |

[facebookresearch/flow_matching]: https://github.com/facebookresearch/flow_matching
<!-- </only-project> -->

## Add a file

Copy the holder, year, and license from the header of an existing file of the same type:

```sh
uv run --no-sync reuse annotate -c "<holder>" -y <year>-present -l <license> <files>
```

Exceptions:

- **A file that cannot hold a header**: if `reuse annotate` writes a `.license` file, delete it and add the file to an entry in `REUSE.toml` instead.
- **Generated files**: let the generator write the header, or cover the file in `REUSE.toml`; don't annotate the output by hand.
- **Unknown file types**, such as `.cff`: pass `--style python` for `#` comments.

<!-- <only-project> -->
In this repository, a new file gets:

```sh
uv run --no-sync reuse annotate -c "Johann Rudi <jrudi@vt.edu>" -y 2024-present -l Apache-2.0 <files>
```

- **Notebooks**: copy the first cell of an existing notebook; `REUSE.toml` covers `examples/**.ipynb`.
- **Generated files**: the release-notes scripts write the header into `CHANGELOG.md`, `docs/releases/index.md`, and new release notes; don't annotate these.
<!-- </only-project> -->

## Check

```sh
make license-check
uv run --no-sync reuse lint --lines  # one problem per line
```

## Contributors

Add a contributor's `SPDX-FileCopyrightText` line only for a substantial contribution, such as a new file or function. Small fixes create no copyright. Running `reuse annotate` with their `-c` adds the line.

## Change a license or copyright holder

`reuse annotate` adds tag lines and never removes them, so edit the existing line by hand. A new identifier needs its text in `LICENSES/`:

```sh
uv run --no-sync reuse download <identifier>
```

Remove a text from `LICENSES/` once no file uses it. A new holder also goes into `REUSE.toml`.

<!-- <only-project> -->
In this repository, a new holder also goes into `SPDX_COPYRIGHT` in `.agents/skills/write-release-notes/scripts/`.
<!-- </only-project> -->

<!-- REFERENCES -->

[REUSE specification]: https://reuse.software/spec/
[reuse tool documentation]: https://reuse.readthedocs.io/
