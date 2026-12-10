---
# SPDX-FileCopyrightText: 2024-present Johann Rudi <jrudi@vt.edu>
#
# SPDX-License-Identifier: Apache-2.0

Title: Releasing a New Version to PyPI and Zenodo
Author: Johann Rudi
Co-Authored-By: Oz, Claude Opus 5, Claude Sonnet 5
Date: 2026-08-05
tags:
  - release
  - tooling
link: "[[2026.001__build_and_tools_to_uv__1-spec]]"
---

# Releasing a New Version to PyPI and Zenodo

A release is four things produced from one commit:

1. a bumped version in `pyproject.toml`,
2. a git tag,
3. a GitHub release, and
4. the distributions uploaded to PyPI by `.github/workflows/release.yml`.

The upload uses [trusted publishing], an OpenID Connect exchange in which GitHub proves the workflow's identity to PyPI, so no API token exists anywhere in the repository or in the repository secrets. Zenodo watches the same GitHub release and archives a snapshot of the source tree under a DOI.

The step that surprises people is the trigger. Pushing a tag publishes nothing. The workflow listens only for a **published GitHub release**, which means a draft release sits inert until you publish it. Everything before that point is reversible, and everything after it becomes permanent, because PyPI refuses to reuse a filename and Zenodo cannot delete a record.

!!! note "Before you start"

    `release.yml` reacts to the release event regardless of which commit the tag names, so it will publish from any branch. Decide which branch releases come off and merge into it before you begin; nothing in the tooling enforces it. You also need `gh` authenticated against the repository, permission to push tags, and, for the archive half, the repository already enabled in Zenodo ([archiving a GitHub repository]).

    The tooling does enforce two constraints. `[tool.uv] required-version` in `pyproject.toml` pins the supported `uv` range, and a `uv` outside it refuses to run any command here. The build job compares the tag against `project.version` and fails before building if they disagree, which is what catches a mistyped tag.

## Verifying the working tree

### Step 1: Run the checks that CI will run

Fix and format first: CI runs `check`, which fails on any formatting diff or lint error it finds. Then run the read-only checks and the tests in one invocation.

```sh
make lint-fix
make check license-check testq
```

`check` runs `format-check`, `lint-check`, and `type-check` with `ruff` and `ty`. Expect clean reports from `ruff` and `ty`, a compliant `reuse lint` report, and a pytest summary with no failures:

```text
<N> passed, <W> warnings in <T>s
```

!!! info "pytest warnings"

	The profiler test reports that `torch.profiler` clears events at the end of each cycle, and that warning is expected. Read anything else `pytest` prints before you continue.

### Step 2: Confirm the lock file is current

CI sets `UV_LOCKED=1`, so a lock file that disagrees with `pyproject.toml` fails every job. Check it before you spend a release on the discovery.

```sh
uv lock --check
```

A current lock prints a resolution line and exits zero:

```text
Resolved <N> packages in <T>ms
```

A stale one exits non-zero and names its own fix. Run `uv lock` and commit the result as an ordinary change before starting the release. Keeping the lock update out of the version commit makes the release diff easy to read.

---

## Preparing the release commit

### Step 3: Bump the version

Pick the new version by what changed for people importing `dlk`:

- `make version-patch` for bug fixes and internal changes, 
- `make version-minor` for new public API, and 
- `make version-major` for a breaking change to existing API.

To see the transition before anything is written, run `uv version --bump patch --dry-run` first; it reports the same line while leaving `pyproject.toml`, `uv.lock`, and the virtual environment untouched.

Capture the outgoing version first, so the commit message in Step 5 can name both ends of the bump without you retyping either.

```sh
old=$(make version)
make version-patch
```

The target bumps `project.version` and then synchronizes the citation metadata, so the tail of the output names both effects:

```text
deep-learning-toolkit <prev_version> => <new_version>
updated CITATION.cff: version <new_version>, date-released <YYYY-MM-DD>
```

`date-released` records the day the version goes out, and `make citation` fills in today's UTC date. If you bump today and release next week, re-run `make citation` on the day you publish, or edit the field by hand.

### Step 4: Write the release notes

The notes live at `docs/releases/v<version>.md`, one page per released version, and the same text becomes the GitHub release body in Step 7. Writing them now, before the commit, means the tagged commit carries its own notes.

Hand this to an agent with the `write-release-notes` skill (`.agents/skills/write-release-notes/SKILL.md`), which fixes the range, the three-part shape, and the bullet format, so successive releases read alike.

Example:

```sh
claude --model=haiku --effort=high "Please use the skill write-release-notes, performed at step 4 of the guide docs/dev/guides/releasing.md."
```

!!! info "Target model tier"

	A small model suffices: Claude Haiku, the GPT mini models, or an open-weight model of the GLM Air class. The skill's scripts fill in every mechanical value and check the result, leaving the agent the Summary prose and the grouping of the bullets.

!!! warning "Step ordering constraint"

	Run it after Step 3 and **never before**. The skill reads the new version out of `pyproject.toml`, and a version whose tag already exists with commits on top of it leaves it nothing to write up, so it stops and says so.

!!! tip "Double-check the agent's output"

	Read the result before committing it. An agent can group and phrase the entries, and it cannot know which of them a user actually cares about, so the `## Summary` is the part worth rewriting by hand.

	The skill checks its own work with `draft_release_notes.sh --check`, which catches a leftover scaffold heading, a wrong date, and a commit no bullet cites. Whether the Summary is true is still yours to judge.

??? info "About the agent's workflow"

	The agent works from scripts in the skill directory rather than commands typed by hand. It drafts the file with

	```sh
	.agents/skills/write-release-notes/scripts/draft_release_notes.sh
	```

	which detects the commit range, drops the version-bump commits, and fills in the frontmatter, one bullet per commit, and the `## Changed files` histograms. Beyond that file and the two generated index pages below, the skill grants itself no permission, so the commit in Step 5 stays yours.

	Once the notes are final, it collects them into the index pages with

	```sh
	.agents/skills/write-release-notes/scripts/collect_changelog.sh
	```

	Run that yourself whenever the notes changed outside the skill, for instance after rewriting a `## Summary` by hand or after backfilling notes for an older tag. It rewrites `CHANGELOG.md` and `docs/releases/index.md` from every file in `docs/releases/`, so the two never drift apart. `--check` reports whether either is stale and writes nothing, and `--print` sends both to stdout.

	Because the `## Summary` is lifted verbatim into pages that carry no changelog, a sentence there pointing at "the changelog below" reads as a dangling reference. Keep the Summary self-contained.

### Step 5: Review and commit six files

Confirm the bump touched exactly what it should.

```sh
git status --short
git --no-pager diff
```

Six files must change, and a seventh would be a red flag:

1. `pyproject.toml`, where `project.version` moves.
2. `uv.lock`, where the root package entry moves. `uv version` re-locks and re-syncs the project, which is why this stays consistent without a separate `uv lock` run. The Makefile passes `--no-sync`, so the bump re-locks without rebuilding the virtual environment, and whichever accelerator group you synced survives the release.
3. `CITATION.cff`, where `version` and `date-released` move. The `cff-version` line must be untouched; the synchronizing `sed` is anchored to avoid it.
4. `CHANGELOG.md`, gaining one entry for the new version,
5. `docs/releases/index.md`, mirroring the `CHANGELOG.md`, and
6. `docs/releases/v<version>.md`, the new release notes from Step 4.

Both `CHANGELOG.md` and `docs/releases/index.md` are generated by a script (`collect_changelog.sh`); a manual edit here will be lost on the next release.

!!! note

    `src/dlk/__init__.py` is absent from that list on purpose. `__version__` is read from the installed package metadata through `importlib.metadata`, so `pyproject.toml` is the only place a version literal lives in the source tree.

    That metadata is what `--no-sync` leaves behind: until you sync again, the installed version still reads as the old one, so `dlk.__version__` reports the previous number locally. Your usual `uv sync` command brings it up to date and keeps the accelerator group you chose. Step 7 verifies the published wheel from a clean environment, so nothing downstream depends on the local number.

Validate the citation file before committing, since an invalid one breaks GitHub's citation widget quietly.

```sh
make citation-check
```

A successful output is:

```text
Citation metadata are valid according to schema version 1.2.0.
```

Commit the four together, using a consistent message convention so the history stays *greppable*.

```sh
new="$(make version)"
git add pyproject.toml uv.lock CITATION.cff CHANGELOG.md \
    docs/releases/index.md "docs/releases/v$new.md"
git commit -m "Bump version $old -> $new"
```

Push the branch and **let CI confirm the bumped state is green** before you tag anything. A tag pointing at a commit that fails CI is more annoying to withdraw than to avoid.

---

## Releasing on GitHub

### Step 6: Tag the release commit

Derive the tag from the version you just committed instead of retyping it. `make version` prints the bare version and touches nothing, so one assignment gives you a value to reuse for the rest of the release.

```sh
tag="v$(make version)"  # note the "v" prefix
git tag -a "$tag" -m "Release $tag"
git push origin "$tag"
```

Keep that shell open, because every remaining step refers to `$tag`; the same assignment reproduces it if you lose it. Deriving the tag once removes the whole class of mistake where the tag, the release, and `pyproject.toml` disagree by a digit.

The convention is `v` followed by the version. The build job's guard strips an optional leading `v` before comparing, so a bare version passes too; use the prefix anyway, since it keeps the release listing readable and sorts with the historical tags.

The pushed tag is your last cheap checkpoint. Nothing has reached PyPI yet, and `git push --delete origin "$tag"` undoes it.

### Step 7: Create the GitHub release

!!! warning

    Publishing is the irreversible step.

Create the release from the existing tag, using the notes committed in Step 4 as the body.

```sh
make release-body | gh release create "$tag" --verify-tag --notes-file -
```

`release-body` reads `docs/releases/v<version>.md` for the current version and drops everything through the page title, so the release body starts at `## Summary`; GitHub already shows the tag as the title. It fails loudly when the file is missing. Reading the notes from the committed file keeps the release page and the documentation identical by construction.

The `## Changed files` histograms travel with the body. GitHub strips the inline colors out of them, which is why the skill draws the bars with block characters that carry the same information in monochrome.

The command prints the URL of the new release. `--verify-tag` makes it fail if the tag is missing instead of creating one silently, which matters because a tag created by `gh` points at whatever the default branch currently is. See the [gh release create] manual for the remaining flags.

!!! tip "Review a release draft"

	To see the rendered result before anything publishes, add `--draft`, check it on the web, then press the publish button.

---

## Watching the release workflow

Optional; read this when you want to see the upload happen instead of learning about it from a failure notification. The `release: published` event starts `release.yml`. Follow it from the terminal.

```sh
gh run list --workflow=release.yml --limit 1
gh run watch
```

The run builds the distributions in one job and uploads them in a second, which `.github/workflows/release.yml` spells out. 

!!! note

	The part worth knowing before you watch it: the upload job targets the `pypi` deployment environment, so required reviewers configured on that environment hold the run until someone approves it.

Confirm the published package installs and imports from a clean environment, which exercises the real wheel rather than your editable checkout.

```sh
uv run --with deep-learning-toolkit --no-project --refresh-package deep-learning-toolkit python -c "import dlk; print(dlk.__version__)"
```

`--no-project` keeps uv from installing the local source tree, and `--refresh-package` bypasses a cached older wheel. Then check the Zenodo record: a new version should appear under the existing concept DOI, carrying the metadata from `.zenodo.json`.

---

## Rehearsing a release locally

Optional; read this before a release that changes packaging, licensing, or project metadata. The same backend that CI uses is bundled in the `uv` binary, so a local build produces the same artifacts.

```sh
make build
```

```text
Building source distribution...
Building wheel from source distribution...
Successfully built dist/deep_learning_toolkit-<version>.tar.gz
Successfully built dist/deep_learning_toolkit-<version>-py3-none-any.whl
```

The target runs `uv build --no-sources`; `--no-sources` disables `tool.uv.sources` resolution so the build matches what other frontends see; the [uv packaging guide] covers the build and publish commands in full. Inspect the wheel when metadata is what you changed:

```sh
uv run --no-sync python -m zipfile --list dist/*.whl
```

The wheel should contain the `dlk` tree, a `dist-info/METADATA` whose `License-Expression` matches `project.license`, and the license text at `dist-info/licenses/LICENSE`. It should not contain `tests/`, which the single-module layout excludes structurally.

!!! info

	`uv publish --dry-run` exists to walk the upload path without transferring files. It still resolves credentials, so outside a workflow with the trusted publisher available it tells you little.

---

## Recovering from a failed release

Optional; read this when a run went red. What to do depends on whether anything reached PyPI.

**The build job failed.** Nothing was published. Fix the cause, then move the tag: `git tag -d "$tag"`, `git push --delete origin "$tag"`, delete the release with `gh release delete "$tag"`, and start again from Step 6. A tag guard failure means the tag and `project.version` disagree, so check which one is wrong before re-tagging.

**The publish job failed partway.** Re-run it with `gh run rerun --failed`. Re-uploading is safe against PyPI, which ignores files identical to ones it already holds, so a partial upload completes rather than colliding.

**The upload succeeded and the artifact is wrong.** The version is spent. PyPI blocks reuse of a filename even after you delete the release, so bump to the next patch version and release again. Yanking the bad version on PyPI hides it from resolvers while leaving it installable by exact pin.

**Zenodo archived the wrong metadata.** Edit the record's metadata on Zenodo, which is permitted after publication and leaves the DOI intact. Records themselves cannot be deleted, and files on a published record cannot be replaced.

---

## Things worth knowing

**Two workflows, two triggers.** `ci.yml` runs on pushes to the long-lived branches and on pull requests to any branch. `release.yml` runs on published releases only. Adding a tag-push trigger to `release.yml` would double-fire on every release and attempt a redundant upload.

**The trusted publisher names the workflow file.** A publisher on PyPI is registered for one owner, repository, workflow file name, and environment, and the OIDC claim has to match all four. Renaming or moving `release.yml` therefore invalidates it, and the failure arrives at the upload step after a green build. Register the new file name under the project's publishing settings on PyPI before the rename reaches a release, and drop the stale entry once a release has gone through on the new one.

**Attestations are not generated.** As of uv 0.12, `uv publish` uploads PEP 740 attestation files that already sit beside the distributions, and it does not create them (see [uploading attestations]). Distributions therefore ship without provenance attestations; generating them would take an extra step ahead of `uv publish`.

**Zenodo ignores `CITATION.cff`.** As long as `.zenodo.json` exists, Zenodo reads it and disregards `CITATION.cff` entirely. The two files can drift apart without any warning, so update title, authors, and license in both. `CITATION.cff` serves GitHub's "Cite this repository" widget and other consumers of the [Citation File Format].

**The license identifier is stated in three places.** `pyproject.toml`, `CITATION.cff`, and `.zenodo.json`. A license change therefore means editing all three files, and an invalid value in `.zenodo.json` aborts the archiving for that release, which you find out only after the release is public.

**Changing your mind before you tag.** To undo an unpushed bump, `git restore pyproject.toml uv.lock CITATION.cff` and delete the new file under `docs/releases/` if the commit has not happened, or `git reset --soft HEAD~1` and do the same if it has. Re-run `make citation` afterwards if `CITATION.cff` ended up out of step with `pyproject.toml`; the target reads the version from `pyproject.toml`, so it always converges on whatever that file now says.


[trusted publishing]: https://docs.pypi.org/trusted-publishers/
[uv packaging guide]: https://docs.astral.sh/uv/guides/package/
[uploading attestations]: https://docs.astral.sh/uv/guides/package/#uploading-attestations-with-your-package
[gh release create]: https://cli.github.com/manual/gh_release_create
[archiving a GitHub repository]: https://help.zenodo.org/docs/github/archive-software/
[Citation File Format]: https://citation-file-format.github.io
