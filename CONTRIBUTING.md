# Contributing to `spotoptim-cookbook`

Thank you for contributing.

There is no CI. The `Makefile` at the repository root is the entire render and publishing pipeline (matching `spotoptim`, `spotforecast2`, and `spotforecast2-safe`).

## Prerequisites

Use **uv only** for Python environment and dependency management.

- [uv](https://docs.astral.sh/uv/)
- [Quarto CLI](https://quarto.org/docs/get-started/) (`1.11.9` recorded in `Makefile`)
- Git with SSH push access to `git@github.com:sequential-parameter-optimization/spotoptim-cookbook.git`

## Setup

```bash
git clone git@github.com:sequential-parameter-optimization/spotoptim-cookbook.git
cd spotoptim-cookbook
make sync
```

## Makefile Targets

| Target | What it does |
| ------ | ------------ |
| `make sync` | install/refresh the uv environment (`uv sync --group dev`) |
| `make upgrade-spotoptim` | upgrade `spotoptim` in `uv.lock` and sync `.venv` |
| `make doc` | render the Quarto book (HTML + PDF) into `_site/` |
| `make doc-preview` | serve the book locally with live reload |
| `make publish-site` | push an already-rendered `_site/` to `gh-pages` (`DRY_RUN=1` to preview) |
| `make doc-publish` | render and push `_site/` to `gh-pages` (`DRY_RUN=1` to preview) |
| `make freeze-commit` | commit and push `_freeze/` cache churn on `main` |
| `make github-release` | optional: create a `pages-<sha12>` GitHub Release for `HEAD` |
| `make clean` | remove `_site/` and `.quarto/` (keeps `_freeze/`) |

## Publishing Flow

1. Edit `.qmd` / `.ipynb` source files on `main` (or a short-lived feature branch).
2. Render locally: `make doc` (or preview with `make doc-preview`).
3. Verify `_site/index.html` locally.
4. Commit and push source changes (plus `_freeze/` via `make freeze-commit`).
5. Publish to GitHub Pages: `make publish-site` (or `make doc-publish` to render and publish together; use `DRY_RUN=1` to preview first).

Rendered HTML/PDF output lives in gitignored `_site/` and is never committed to `main` — only to the `gh-pages` branch.
