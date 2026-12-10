---
# SPDX-FileCopyrightText: 2024-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: Apache-2.0

name: plan-feature
description: Plan a new feature for this codebase and write the plan as a dated document in docs/dev/features/. Use when the user asks to plan, design, or scope a feature or extension (e.g. "let's plan X", "write a plan for Y", "we will work on extending Z").
---

# Feature planning workflow

Produce a concise, executable plan document in `docs/dev/features/`, in the format that `docs/AGENTS.md` describes.

## Target model tier

> **Large model.** Claude Opus / flagship GPT / Kimi K2 class

Nothing here is mechanical. Step 1 asks for gaps, meaning the operation a module lacks, which is harder to see than the one it has. Step 2 asks for a core principle that collapses many small decisions into one. Both are synthesis, and both fail quietly: a plan naming a generic principle and listing no gaps reads like a plan.

Nothing checks the result at the time it is written. The plan's `base-commit` lets `impl-feature` measure how far the code has drifted before implementing it.

## 1. Gather (do this in parallel, before designing anything)

- **Base commit**: run `.agents/skills/plan-feature/scripts/plan_base.sh <files the plan edits>` once the inventory names them. It fails if those files have uncommitted changes; ask the user to commit them first. Record its hash as `base-commit` in the frontmatter. If `published` is empty, tell the user that a rebase of the branch would drop the commit. If the code changes during planning and you refresh the anchors, rerun it and update the field. The rule: the plan's line numbers are valid at `base-commit`.
- **Code to be extended**: build a file-by-file inventory with `file:line` touch points. Look specifically for: shared utilities vs duplicated scaffolds (duplication means changes must be mirrored), Protocols or signatures that mirror other functions (lockstep invariants), and *gaps*: missing inverse operations (e.g. save without load), missing tests, unused hooks. Gaps become plan items.
- **With a user-provided consuming application** (e.g. `../neural_nets/mops_gan/`): find every call site into the toolkit and the arguments passed. This defines the migration contract: the plan must show what "small and obvious changes" look like on the caller's side.
- **External research** when a technology choice exists: prefer the option upstream actively maintains; state the conclusion and its reason in one bullet of the plan, not a survey.
- **Repo conventions**: test style in `tests/` and dependency version ranges in `pyproject.toml`; the commands and checks are in `AGENTS.md`.

## 2. Decide

- Separate decisions that are genuinely the user's (scope, tradeoffs, supported platforms) from ones derivable from the code. Ask the user's decisions early, with around five questions, each with a recommended default marked "(Recommended)". Record each answer as a bullet in the plan section it shapes.
- Find and state a **core principle** that collapses many small decisions into one, for example, "zero signature changes; behavior auto-detected; existing usage provably unchanged". Derive its consequences explicitly (what therefore needs *no* changes).
- Mid-session scope additions from the user are normal; fold them into the plan as first-class sections, not footnotes.

## 3. Write the plan document

**Target file**: use the exact filename the user gives, verbatim, even if the date part looks inconsistent. Otherwise name it as `docs/AGENTS.md` describes, with the tag `plan`, and reserve the next number of the topic for a companion `usage` doc.

**Frontmatter**: as `docs/AGENTS.md` describes, plus `base-commit` (full hash); `impl-feature` adds `branch` later.

**`# Plan`**: only the recommended approach, no alternative surveys.

- State the core principle and its consequences in the first section.
- End with the `Follow-ups`; list the unrelated improvements observed during exploration there, as report only; never apply them silently.

**`# Implementation`**: write only `## Steps`; `impl-feature` checks them off and adds the rest.

- Write each step as `- [ ] **N.** <what>`, naming its files with search anchors: a `file:line` valid at `base-commit`, plus text that finds the place after the lines shift.
- Put the regression tests first: baseline tests written and green before any edits, freezing current numeric behavior with fixed seeds, with a `__main__` entry point that regenerates the frozen constants and a note of the dependency version they were generated with.
- Name the test of the single riskiest path as the ship gate.
- Give the consumer-side migration its own step, with a short diff, when there is a consuming application.
- End with the usage doc, the checks of `AGENTS.md`, and a real end-to-end smoke run through the actual entry point; mark checks that need hardware the dev machine lacks as pending, and out-of-repo steps as such.

## Pitfalls learned

- Line numbers in the plan are valid at `base-commit` and go stale the moment edits start; that is fine, since they serve as search anchors only. Give enough text with each anchor to find it after the implementation.
- Deprecation warnings during the smoke run are findings, not noise: resolve them with version-compatible shims when the dependency range spans the deprecation.
- Frozen regression constants are machine/version-specific; the regeneration entry point is mandatory, not optional.
- When tests spawn worker processes, force them onto the hardware-independent path (e.g. hide GPUs) so the suite passes on any machine.
