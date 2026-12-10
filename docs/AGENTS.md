# AGENTS.md

## Layout

- `docs/dev/<kind>/` holds developer docs by kind, e.g. `features`, `guides`, `surveys`; start a new subdirectory for a new kind
- `docs/guides/` holds user workflows; `docs/releases/` holds release notes

## Writing

- write straightforward sentences; avoid "not X, but rather Y" formulations
- avoid n-dashes and m-dashes unless they add an important contrast or detail

## Developer docs

- name files `YEAR.NNN__<topic>__X-<tag>.md`: `NNN` is the next number in the subdirectory; `X` counts the docs of the topic from `1`; `<tag>` is one of `todo`, `explore`, `survey`, `plan`, `revision`, `impl`, `usage`; e.g. `2026.003__refgrad_consolidation__1-plan.md`
- begin with frontmatter: `title`, `author`, `co-authored-by`, `date`, and `tags`; add `links` if the plan builds on others and list them with `[[wikilinks]]`; plans may add `base-commit` and `branch`
- cite a doc by its ID ("feature plan 2026.008") or file name, not by its path; paths break when files move

## Plans

- split a plan into `# Plan` and `# Implementation`, separated by `---`
- plan: one reasoned design with deliberate names, shorter than a design proposal in chat; no background, example lists, or measurements that don't change the design
- plan: number the sections and name them by design topic, e.g. `## 1. Variant`; give each design choice one bullet that starts with a short bold phrase and states its reason
- plan: end with `## N. Follow-ups`: checkboxes with bold numbered titles; keep the numbers fixed and check items off instead of removing them
- implementation: start with `## Steps`, ordered checkboxes that are checked off during implementation; then group the changes by purpose under `##` headers, e.g. `Changes to the plan`, `Interface`, `Tests`; end with `## Verification`
- implementation: write flat bullets, one fact per line; no wide tables, lists nested by file, or bold labels as headers
- implementation: under `Verification`, report what was run, its results, and what was skipped and why

## Historic records

- treat older plans and release notes as snapshots: don't rewrite them or update their paths when later work changes names or files
- record renames in one `> [!NOTE]` callout under `# Plan` of every older plan that mentions the old name: old → new, grouped as `Renamed in plan 2026.005:`, or `Renamed after plan 2026.NNN` (the latest plan) when no plan made the change
