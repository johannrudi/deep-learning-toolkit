---
title: Releasing a new version
author: Johann Rudi
date: 2026-12-10
tags:
  - release
  - tooling
---

# Releasing a new version

A release is four things produced from one commit:

1. a bumped version in `pyproject.toml`,
2. release notes in `docs/releases/v<version>.md`,
3. a git tag, and
4. a GitHub release whose body is those notes.

Publishing beyond GitHub, such as an upload to PyPI or an archive on Zenodo, is triggered by the published GitHub release and is set up per repository. Everything before publishing the GitHub release is reversible; what a publishing workflow uploads after it may not be.

<!-- <only-project> -->
In this repository, `.github/workflows/release.yml` uploads the distributions to PyPI with [trusted publishing], an OpenID Connect exchange in which GitHub proves the workflow's identity to PyPI, so no API token exists anywhere in the repository or in the repository secrets. Zenodo watches the same GitHub release and archives a snapshot of the source tree under a DOI.

The step that surprises people is the trigger. Pushing a tag publishes nothing. The workflow listens only for a **published GitHub release**, which means a draft release sits inert until you publish it. Everything after that becomes permanent, because PyPI refuses to reuse a filename and Zenodo cannot delete a record.
<!-- </only-project> -->

> [!NOTE]
> **Before you start**
>
> Decide which branch releases come off and merge into it before you begin; nothing in the tooling enforces it. You need `gh` authenticated against the repository and permission to push tags. `[tool.uv] required-version` in `pyproject.toml` pins the supported `uv` range, and a `uv` outside it refuses to run.
>
> Targets that need a missing file, such as `CITATION.cff` for `make citation`, print `SKIPPED` and succeed: that part of the release is not set up in this repository.

<!-- <only-project> -->

> [!NOTE]
> **Before you start in this repository**
>
> `release.yml` reacts to the release event regardless of which commit the tag names, so it will publish from any branch. For the archive, the repository must already be enabled in Zenodo ([archiving a GitHub repository]). The build job compares the tag against `project.version` and fails before building if they disagree, which is what catches a mistyped tag.

<!-- </only-project> -->

## Verifying the working tree

### Step 1: Run the checks

Fix and format first, then run the read-only checks and the tests in one invocation:

```sh
make lint-fix
make check license-check testq
```

Expect clean reports from `ruff`, `ty`, and `reuse`, and a pytest summary with no failures.

<!-- <only-project> -->

> [!TIP]
> **pytest warnings in this repository**
>
> The profiler test reports that `torch.profiler` clears events at the end of each cycle, and that warning is expected. Read anything else `pytest` prints before you continue.

<!-- </only-project> -->

### Step 2: Confirm the lock file is current

A lock file that disagrees with `pyproject.toml` fails CI when it sets `UV_LOCKED=1`. Check it before you spend a release on the discovery:

```sh
uv lock --check
```

A stale lock exits non-zero. Run `uv lock` and commit the result as an ordinary change before starting the release, so the release diff stays easy to read.

---

## Preparing the release commit

### Step 3: Bump the version

Pick the new version by what changed for people importing the package:

- `make version-patch` for bug fixes and internal changes,
- `make version-minor` for new public API, and
- `make version-major` for a breaking change to existing API.

Capture the outgoing version first, so the commit message in Step 5 can name both ends of the bump:

```sh
old=$(make version)
make version-patch
```

The target bumps `project.version`, re-locks `uv.lock` without syncing the virtual environment, and syncs `version` and `date-released` into `CITATION.cff` if it exists. `date-released` records today's UTC date; if you release on a later day, re-run `make citation` then.

### Step 4: Write the release notes

Write `docs/releases/v<version>.md` before the commit, so the tagged commit carries its own notes. Title the page `# Release v<version>`: `make release-body` prints everything after that title, and Step 7 uses it as the body of the GitHub release. Keep the notes self-contained, since the release page shows them without the rest of the docs.

<!-- <only-project> -->
In this repository, hand this to an agent with the `write-release-notes` skill (`.agents/skills/write-release-notes/SKILL.md`), which fixes the range, the three-part shape, and the bullet format, so successive releases read alike.

Example:

```sh
claude --model=haiku --effort=high "Please use the skill write-release-notes, performed at step 4 of the guide docs/dev/guides/releasing.md."
```

> [!WARNING]
> **Step ordering constraint**
>
> Run it after Step 3 and **never before**. The skill reads the new version out of `pyproject.toml`, and a version whose tag already exists with commits on top of it leaves it nothing to write up, so it stops and says so.

> [!TIP]
> **Target model tier**
>
> A small model suffices: Claude Haiku, the GPT mini models, or an open-weight model of the GLM Air class. The skill's scripts fill in every mechanical value and check the result, leaving the agent the Summary prose and the grouping of the bullets.

> [!TIP]
> **Double-check the agent's output**
>
> Read the result before committing it. An agent can group and phrase the entries, and it cannot know which of them a user actually cares about, so the `## Summary` is the part worth rewriting by hand. The skill checks its own work with `draft_release_notes.sh --check`, which catches a leftover scaffold heading, a wrong date, and a commit no bullet cites. Whether the Summary is true is still yours to judge.

> [!NOTE]
> **About the agent's workflow**
>
> The agent drafts the file with `.agents/skills/write-release-notes/scripts/draft_release_notes.sh`, which detects the commit range, drops the version-bump commits, and fills in the frontmatter, one bullet per commit, and the `## Changed files` histograms.
>
 > Once the notes are final, it collects them into the index pages with `.agents/skills/write-release-notes/scripts/collect_changelog.sh`. Run that yourself whenever the notes changed outside the skill, for instance after rewriting a `## Summary` by hand. It rewrites `CHANGELOG.md` and `docs/releases/index.md` from every file in `docs/releases/`, so the two never drift apart. `--check` reports whether either is stale and writes nothing, and `--print` sends both to stdout.
>
  > Because the `## Summary` is lifted verbatim into pages that carry no changelog, a sentence there pointing at "the changelog below" reads as a dangling reference. Keep the Summary self-contained.

<!-- </only-project> -->

### Step 5: Review and commit

Confirm the bump touched exactly what it should:

```sh
git status --short
git --no-pager diff
```

Expect `pyproject.toml`, `uv.lock`, the new release notes, and `CITATION.cff` if it exists. Validate the citation file, since an invalid one breaks GitHub's citation widget quietly:

```sh
make citation-check
```

<!-- <only-project> -->
In this repository, also expect `CHANGELOG.md` and `docs/releases/index.md`, which `collect_changelog.sh` regenerated in Step 4; a manual edit to them is lost on the next release. Stage both before the commit:

```sh
git add CHANGELOG.md docs/releases/index.md
```
<!-- </only-project> -->

Commit with a consistent message, so the history stays greppable:

```sh
new="$(make version)"
git add pyproject.toml uv.lock "docs/releases/v$new.md"
test ! -f CITATION.cff || git add CITATION.cff
git commit -m "Bump version $old -> $new"
```

Push the branch and **let CI confirm the bumped state is green** before you tag anything.

---

## Releasing on GitHub

### Step 6: Tag the release commit

Derive the tag from the committed version instead of retyping it:

```sh
tag="v$(make version)"
git tag -a "$tag" -m "Release $tag"
git push origin "$tag"
```

Keep that shell open, because the remaining steps refer to `$tag`. The pushed tag is the last cheap checkpoint: `git push --delete origin "$tag"` undoes it.

### Step 7: Create the GitHub release

> [!WARNING]
> Publishing the release starts any publishing workflow of the repository.

```sh
make release-body | gh release create "$tag" --verify-tag --notes-file -
```

`--verify-tag` fails if the tag is missing instead of creating one at the tip of the default branch. To review the rendered release first, add `--draft`, check it on the web, then publish it there. See the [gh release create] manual for the remaining flags.

<!-- <only-project> -->
The `## Changed files` histograms of the release notes travel with the body. GitHub strips the inline colors out of them, which is why the skill draws the bars with block characters that carry the same information in monochrome.

---

## Watching the release workflow

Optional; read this when you want to see the upload happen instead of learning about it from a failure notification. The `release: published` event starts `release.yml`. Follow it from the terminal:

```sh
gh run list --workflow=release.yml --limit 1
gh run watch
```

The run builds the distributions in one job and uploads them in a second. The upload job targets the `pypi` deployment environment, so required reviewers configured on that environment hold the run until someone approves it.

Confirm the published package installs and imports from a clean environment, which exercises the real wheel rather than your editable checkout:

```sh
uv run --with deep-learning-toolkit --no-project --refresh-package deep-learning-toolkit python -c "import dlk; print(dlk.__version__)"
```

`--no-project` keeps uv from installing the local source tree, and `--refresh-package` bypasses a cached older wheel. Then check the Zenodo record: a new version should appear under the existing concept DOI, carrying the metadata from `.zenodo.json`.
<!-- </only-project> -->

---

## Rehearsing a release locally

Optional; read this before a release that changes packaging, licensing, or project metadata.

```sh
make build
uv run --no-sync python -m zipfile --list dist/*.whl
```

`make build` runs `uv build --no-sources`, which disables `tool.uv.sources` so the build matches what other frontends see; the [uv packaging guide] covers building and publishing in full. The wheel should contain the package, a `dist-info/METADATA` whose `License-Expression` matches `project.license`, and the license text, but not `tests/`.

---

## Recovering from a mistake

**Before the tag.** Undo an uncommitted bump with `git restore pyproject.toml uv.lock CITATION.cff` and delete the new release notes; undo a committed one with `git reset --soft HEAD~1` first. Re-run `make citation` if `CITATION.cff` ended up out of step: it reads the version from `pyproject.toml`.

**After the tag, before publishing.** `git tag -d "$tag"`, `git push --delete origin "$tag"`, fix the cause, and start again from Step 6.

**After publishing.** An uploaded version is spent wherever the upload is permanent, as on PyPI: bump to the next patch version and release again.

<!-- <only-project> -->
In this repository:

**The build job failed.** Nothing was published. Fix the cause, then move the tag: `git tag -d "$tag"`, `git push --delete origin "$tag"`, delete the release with `gh release delete "$tag"`, and start again from Step 6. A tag guard failure means the tag and `project.version` disagree, so check which one is wrong before re-tagging.

**The publish job failed partway.** Re-run it with `gh run rerun --failed`. Re-uploading is safe against PyPI, which ignores files identical to ones it already holds, so a partial upload completes rather than colliding.

**The upload succeeded and the artifact is wrong.** Yanking the bad version on PyPI hides it from resolvers while leaving it installable by exact pin.

**Zenodo archived the wrong metadata.** Edit the record's metadata on Zenodo, which is permitted after publication and leaves the DOI intact. Records themselves cannot be deleted, and files on a published record cannot be replaced.
<!-- </only-project> -->

---

## Things worth knowing

**One version literal.** `project.version` in `pyproject.toml` is the only place the version is written. The package reads `__version__` from its installed metadata through `importlib.metadata`, so the local `__version__` reports the old number until the next `uv sync`.

<!-- <only-project> -->
**Two workflows, two triggers.** `ci.yml` runs on pushes to the long-lived branches and on pull requests to any branch. `release.yml` runs on published releases only. Adding a tag-push trigger to `release.yml` would double-fire on every release and attempt a redundant upload.

**The trusted publisher names the workflow file.** A publisher on PyPI is registered for one owner, repository, workflow file name, and environment, and the OIDC claim has to match all four. Renaming or moving `release.yml` therefore invalidates it, and the failure arrives at the upload step after a green build. Register the new file name under the project's publishing settings on PyPI before the rename reaches a release, and drop the stale entry once a release has gone through on the new one.

**Attestations are not generated.** As of uv 0.12, `uv publish` uploads PEP 740 attestation files that already sit beside the distributions, and it does not create them (see [uploading attestations]). Distributions therefore ship without provenance attestations.

**Zenodo ignores `CITATION.cff`.** As long as `.zenodo.json` exists, Zenodo reads it and disregards `CITATION.cff` entirely. The two files can drift apart without any warning, so update title, authors, and license in both. `CITATION.cff` serves GitHub's "Cite this repository" widget and other consumers of the [Citation File Format].

**The license identifier is stated in three places.** `pyproject.toml`, `CITATION.cff`, and `.zenodo.json`. A license change therefore means editing all three files, and an invalid value in `.zenodo.json` aborts the archiving for that release, which you find out only after the release is public.
<!-- </only-project> -->

<!-- REFERENCES -->

[gh release create]: https://cli.github.com/manual/gh_release_create
[uv packaging guide]: https://docs.astral.sh/uv/guides/package/

<!-- <only-project> -->
[trusted publishing]: https://docs.pypi.org/trusted-publishers/
[archiving a GitHub repository]: https://help.zenodo.org/docs/github/archive-software/
[uploading attestations]: https://docs.astral.sh/uv/guides/package/#uploading-attestations-with-your-package
[Citation File Format]: https://citation-file-format.github.io
<!-- </only-project> -->
