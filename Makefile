# Makefile for a uv-managed Python package
#
# Author: Johann Rudi <jrudi@vt.edu>
#
# Run 'make help' to list the targets. This file is synced across repositories,
# so keep it identical: put project settings in an `<only-project>` block after
# the "Settings" section, and project targets in block at the end.

# Settings --------------------------------------------------------------------

# set the tests to run; empty runs all
# (e.g., make test TESTS="tests/<file path>.py::<test name>")
TESTS ?=

# set the directory with pytest-benchmarks
BENCHMARKS_DIR := benchmarks

# set the files whose absence means a feature is not set up; its targets then
# report SKIPPED and succeed
CITATION_FILE := CITATION.cff
DOCS_FILE     := zensical.toml
REUSE_FILE    := REUSE.toml

# set the release notes of the current version
# (use '=' instead of ':=' to read the version only when needed)
RELEASE_NOTES = docs/releases/v$(VERSION).md

# set the regex of the release notes' title; 'release-body' prints what follows
# (write '#' as '\#')
RELEASE_NOTES_TITLE := ^\# Release v

# set the files and directories to remove with 'make clean'
CLEAN_FILES := site dist .pytest_cache .ruff_cache

# set the files and directories to remove with 'make distclean', besides those
# of 'make clean'
DISTCLEAN_FILES := .venv

# Commands --------------------------------------------------------------------

# skip syncing so 'uv run' keeps the groups chosen at 'uv sync'
UV_RUN        := uv run --no-sync
COMPILE       := $(UV_RUN) python -m compileall -q
PYTEST        := $(UV_RUN) pytest
RUFF          := $(UV_RUN) ruff
TY            := $(UV_RUN) ty
LICENSE_CHECK := $(UV_RUN) reuse lint
DOCS          := $(UV_RUN) zensical
CFF           := uvx cffconvert --validate
BUILD         := uv build --no-sources
UV_VERSION    := uv version --no-sync
# bare version & no color codes (e.g., for a filename)
VERSION = $(shell NO_COLOR=1 $(UV_VERSION) --short)

SED := sed
RM  := rm -rf

# run the rest of a recipe line only if the file $(1) exists; otherwise report
# that $(2) is not set up and succeed
if_exists = test -e $(1) || { echo "SKIPPED $@: $(1) missing ($(2) not set up)"; exit 0; };

.DEFAULT_GOAL := help
MAKEFLAGS += --no-print-directory

# Help target -----------------------------------------------------------------

.PHONY: help

help: ## Show this message
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-22s %s\n", $$1, $$2}'

# Format & static check targets -----------------------------------------------

.PHONY: check format-check format-fix lint-check lint-fix type-check

check: type-check lint-check format-check ## Run all code checks (without modifying files)

format-check: ## Check formatting with ruff (without modifying files)
	$(RUFF) format --check

format-fix: ## Format Python files with ruff
	$(RUFF) format

lint-check: ## Lint with ruff, incl. import order (without modifying files)
	$(RUFF) check

lint-fix: ## Fix lint errors, incl. import order, with ruff; then reformat
	$(RUFF) check --fix
	$(RUFF) format

type-check: ## Type-check with ty
	$(TY) check

.PHONY: license-check compile

license-check: ## Check SPDX copyright and license information with reuse
	@$(call if_exists,$(REUSE_FILE),REUSE) $(LICENSE_CHECK)

compile: ## Compile all Python files to catch syntax errors (skip hidden directories)
	$(COMPILE) -x '/\.' .

# Test targets ----------------------------------------------------------------

.PHONY: test testq testv testvv bench

test:   ## Run pytest on all test targets (select with TESTS="<files or node ids>")
testq:  ## Run pytest quietly
testv:  ## Run pytest verbosely
testvv: ## Run pytest verbosely and show captured output

testq:  PYTEST_FLAGS := --quiet
testv:  PYTEST_FLAGS := --verbose
testvv: PYTEST_FLAGS := --verbose --capture=no

test testq testv testvv:
	$(PYTEST) $(PYTEST_FLAGS) $(TESTS)

bench: ## Run the benchmarks (e.g., PYTEST_FLAGS=--benchmark-autosave)
	@$(call if_exists,$(BENCHMARKS_DIR),benchmarks) $(PYTEST) $(PYTEST_FLAGS) $(BENCHMARKS_DIR)

# Documentation targets -------------------------------------------------------

.PHONY: docs serve

docs: ## Build the documentation site
	@$(call if_exists,$(DOCS_FILE),docs site) $(DOCS) build

serve: ## Serve the documentation site locally
	@$(call if_exists,$(DOCS_FILE),docs site) $(DOCS) serve

# Versioning targets ----------------------------------------------------------

.PHONY: version version-patch version-minor version-major

version: ## Print the current package version
	@echo $(VERSION)

version-patch: ## Bump the patch version and sync the citation file
version-minor: ## Bump the minor version and sync the citation file
version-major: ## Bump the major version and sync the citation file

version-patch version-minor version-major:
	$(UV_VERSION) --bump $(@:version-%=%)
	@test ! -f $(CITATION_FILE) || $(MAKE) citation

# Releasing targets -----------------------------------------------------------

.PHONY: citation citation-check build release-body

citation: ## Sync version and release date into the citation file
	@$(call if_exists,$(CITATION_FILE),citation) \
	$(SED) -i.bak \
		-e 's|^version: .*|version: "$(VERSION)"|' \
		-e "s|^date-released: .*|date-released: \"$$(date -u +%F)\"|" \
		$(CITATION_FILE) && $(RM) $(CITATION_FILE).bak && \
	grep -E '^(version|date-released):' $(CITATION_FILE)

citation-check: ## Validate the citation file against the CFF schema
	@$(call if_exists,$(CITATION_FILE),citation) $(CFF) --infile $(CITATION_FILE)

build: ## Build the sdist and wheel into dist/
	$(BUILD)

# print the release notes of the current version without frontmatter and title,
# which is the body of the GitHub release; match the full title, since an SPDX
# header in the frontmatter also starts with "# "
release-body: ## Print the current version's release notes for the GitHub release
	@test -f $(RELEASE_NOTES) || { echo "missing release notes: $(RELEASE_NOTES)" >&2; exit 1; }
	@$(SED) '1,/$(RELEASE_NOTES_TITLE)/d' $(RELEASE_NOTES)

# Cleaning targets ------------------------------------------------------------

.PHONY: clean distclean dry-clean dry-distclean

# set the command that removes files; the dry-run targets print them instead
REMOVE = $(RM)

clean: ## Remove build output and Python caches
	$(REMOVE) $(wildcard $(CLEAN_FILES))
	find . \( -path './.*' -prune \) -o \( -type d -name __pycache__ -prune -exec $(REMOVE) {} + \)

distclean: clean ## Remove everything clean does, plus the virtual environment
	$(REMOVE) $(wildcard $(DISTCLEAN_FILES))

dry-clean:     ## Print what clean would remove
dry-distclean: ## Print what distclean would remove

# print the files one per line and drop the empty line of a 'printf' without files
dry-clean dry-distclean:
	@$(MAKE) -s $(@:dry-%=%) REMOVE="printf '%s\n'" | $(SED) '/^$$/d'
