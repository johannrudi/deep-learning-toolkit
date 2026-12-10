<!--
SPDX-FileCopyrightText: 2024-present Johann Rudi <jrudi@vt.edu>

SPDX-License-Identifier: Apache-2.0
-->

# AGENTS.md

Developer and user docs, written in markdown, are stored in `docs/`.

## Developer docs

- `docs/dev/features/` has documents about new features
- `docs/dev/guides/` has workflows for developers
- `docs/dev/migrations/` has documents about migrations (e.g., build systems, docs generator, ...)
- `docs/dev/surveys/` has literature surveys
- put other kinds of future developer docs in their own subdirectory of `docs/dev/`

### General format

- name files `YEAR.NNN__<topic>__X-<tag>.md`: `NNN` is the next three-digit number after the existing docs, `X` counts tags of the topic from `1`, and `<tag>` names the kind of doc, e.g. `2026.006__compose_nets__1-plan.md`
- tags can be: `explore`, `plan`, `revision`, `impl`, `usage`, `survey`
- begin with frontmatter: `title`, `author`, `co-authored-by`, `date`, `tags`, and `links` to earlier plans it builds on

## Plan docs

- split a plan file, with `<tag> = plan` in the filename, into `# Plan` and `# Implementation`, separated by `---`

### Plan section

- keep it short: one reasoned design, deliberately chosen names, no background trivia; make the text shorter than a design proposal in chat
- leave out example lists, measured numbers, and verification details that don't change the design; findings like these belong under `Verification` or nowhere
- number the sections (`## 1. ...`); give each design choice one bullet that starts with a short bold phrase and states its reason
- end with a `Follow-ups` section: checkboxes with bold numbered titles; keep the numbers fixed, so that references like "follow-up 2 of plan 2026.003" stay valid, and check items off instead of removing them

### Implementation section

- group the changes by purpose under `##` headers, e.g. `Interface`, `Tests`, `Docstring fixes`, `Verification`
- write flat bullet lists with one fact per line; name files without full paths where that is unambiguous
- don't use wide tables, lists nested by file, or bold labels in place of headers
- under `Verification`, report what was run and its results, including what was skipped and why

### Older plans

- don't rewrite an older plan when later work changes its names or decisions; the plan body keeps the historic names
- put one `> [!NOTE]` callout directly under `# Plan`; if the plan already has one, add to it
- in the callout, list each change as old name → new name, grouped by the later plan that made it, e.g. `Renamed in plan 2026.005: ...`
- if a change was made without a plan, write `Renamed after plan 2026.NNN` with the number of the latest plan at that time
- apply the callout to every older plan that mentions the changed name, including plans whose callout already exists

---

## User docs

- `docs/guides/` has workflows for users
- `docs/releases/` has changelogs
