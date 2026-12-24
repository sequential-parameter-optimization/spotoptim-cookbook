# SPDX-FileCopyrightText: 2026 bartzbeielstein
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# spotoptim-cookbook - local Quarto book render and GitHub Pages publish workflow.
#
# There is no CI. Everything runs on this machine; rendered output lives in
# gitignored `_site/` and is pushed directly to the `gh-pages` branch without
# GitHub Actions. `_freeze/` is tracked so unchanged chapters are not re-executed.

# ---------------------------------------------------------------------------
# Project settings
# ---------------------------------------------------------------------------
SITE            := _site
RELEASE_BRANCH  := main

# The Quarto CLI version this book was last rendered with. Renders are not
# blocked on a mismatch, but `make doc` warns so version drift is never silent.
QUARTO_VERSION  := 1.11.9

# Documentation host (GitHub Pages branch, pushed locally without Actions).
GH_PAGES_BRANCH ?= gh-pages
DEPLOY_URL      ?= https://sequential-parameter-optimization.github.io/spotoptim-cookbook/
# ---------------------------------------------------------------------------

# Set DRY_RUN=1 to preview `make doc-publish` / `make publish-site` without pushing.
DRY_RUN         ?=
IN_PIPELINE     ?=

# macOS ships GNU Make 3.81, which ignores .SHELLFLAGS; use bash + explicit
# `set -eo pipefail` in multi-command recipes.
SHELL           := /bin/bash

.DEFAULT_GOAL := help
.PHONY: help sync upgrade-spotoptim check-quarto doc render doc-preview \
        publish-site doc-publish freeze-commit github-release clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Typical workflow:"
	@echo "    make doc             # render book (HTML + PDF) into _site/"
	@echo "    make publish-site    # push already-rendered _site/ to gh-pages (DRY_RUN=1 to preview)"
	@echo "    make doc-publish     # render + push _site/ to gh-pages in one step"
	@echo "    make freeze-commit   # commit and push _freeze/ cache updates"

sync:  ## Install the Python environment (relocks only if pyproject.toml changed)
	uv sync --group dev

upgrade-spotoptim:  ## Upgrade spotoptim in uv.lock and sync the environment
	uv lock --upgrade-package spotoptim
	uv sync --group dev
	@echo ""
	@echo "==> Next: make doc   # re-render the cookbook against the updated spotoptim"

check-quarto:
	@set -eo pipefail; \
	have=$$(quarto --version 2>/dev/null || echo "not installed"); \
	if [ "$$have" != "$(QUARTO_VERSION)" ]; then \
		echo "WARNING: quarto $$have found, $(QUARTO_VERSION) is the recorded pin"; \
	fi

doc: sync check-quarto  ## Render the Quarto book (HTML + PDF) into _site/
	uv run quarto render
	@test -n "$(IN_PIPELINE)$(filter doc-publish,$(MAKECMDGOALS))" || { \
		echo ""; \
		echo "==> Rendered: $(SITE)/index.html"; \
		echo "==> Next: open $(SITE)/index.html to preview,"; \
		echo "    then publish with: make publish-site   (DRY_RUN=1 to preview)"; }

render: doc  ## Alias for `make doc`

doc-preview: sync check-quarto  ## Serve the Quarto book locally with live reload
	uv run quarto preview

publish-site:  ## Push an already-rendered _site/ to gh-pages locally (DRY_RUN=1 to preview)
	@set -eo pipefail; \
	test -f "$(SITE)/index.html" || { \
		echo "ERROR: $(SITE)/index.html not found."; \
		echo "  Fix: run 'make doc' first (or 'make doc-publish' to render and push)."; \
		exit 1; }; \
	touch "$(SITE)/.nojekyll"; \
	sha=$$(git rev-parse --short HEAD); \
	if [ -n "$(DRY_RUN)" ]; then \
		echo "DRY_RUN: would publish $(SITE)/ to origin/$(GH_PAGES_BRANCH) (source $$sha -> $(DEPLOY_URL))"; \
		ls -la "$(SITE)/"; \
	else \
		git_dir=$$(git rev-parse --absolute-git-dir); \
		tmp_index=$$(mktemp -u /tmp/spotoptim-cookbook-gh-pages.XXXXXX); \
		trap 'rm -f "$$tmp_index"' EXIT; \
		GIT_DIR="$$git_dir" GIT_WORK_TREE="$(CURDIR)/$(SITE)" GIT_INDEX_FILE="$$tmp_index" git add -f -A; \
		tree=$$(GIT_DIR="$$git_dir" GIT_INDEX_FILE="$$tmp_index" git write-tree); \
		commit=$$(git commit-tree "$$tree" -m "docs: publish cookbook ($$sha)"); \
		git push --force origin "$${commit}:refs/heads/$(GH_PAGES_BRANCH)"; \
		echo "Published: $(DEPLOY_URL)"; \
	fi
	@test -n "$(IN_PIPELINE)" || { \
		echo ""; \
		echo "==> Next: make freeze-commit   # commit any _freeze/ churn the render left"; }

doc-publish: doc  ## Render and push _site/ to gh-pages locally (DRY_RUN=1 to preview)
	@$(MAKE) --no-print-directory publish-site IN_PIPELINE=1
	@echo ""
	@echo "==> Next: make freeze-commit   # commit any _freeze/ churn the render left"

freeze-commit:  ## Commit and push _freeze/ cache updates on main
	@set -eo pipefail; \
	if [ -z "$$(git status --porcelain -- _freeze)" ]; then \
		echo "==> freeze cache clean - nothing to commit"; \
	else \
		git add _freeze && \
		git commit -m "docs: refresh freeze cache after render" && \
		git push origin $(RELEASE_BRANCH); \
	fi

github-release:  ## Optional: create a pages-<sha12> GitHub Release for HEAD
	@set -eo pipefail; \
	sha=$$(git rev-parse HEAD); \
	short=$$(printf '%s' "$$sha" | cut -c1-12); \
	tag="pages-$$short"; \
	ts=$$(date -u +'%Y-%m-%d %H:%M:%S UTC'); \
	gh release create "$$tag" --target "$$sha" \
		--title "Pages release $$ts ($$short)" \
		--notes "Cookbook published to $(DEPLOY_URL) from commit $$sha."
	@echo "==> GitHub Release created."

clean:  ## Remove rendered site and temporary Quarto caches (keeps _freeze/)
	rm -rf "$(SITE)" .quarto
