# spotoptim-cookbook

[![GitHub Pages](https://img.shields.io/badge/docs-online-brightgreen)](https://sequential-parameter-optimization.github.io/spotoptim-cookbook/)

Sequential Parameter Optimization Cookbook — tutorials and worked examples for [`spotoptim`](https://github.com/sequential-parameter-optimization/spotoptim).

Live book: <https://sequential-parameter-optimization.github.io/spotoptim-cookbook/>

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full local development and publishing workflow.

## Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)
- [Quarto CLI](https://quarto.org/docs/get-started/) (`1.11.9` recorded in `Makefile`)
- SSH push access to `git@github.com:sequential-parameter-optimization/spotoptim-cookbook.git`

## Workflow

There is no CI — the `Makefile` at the repository root is the entire build and publish pipeline (matching `spotoptim`, `spotforecast2`, and `spotforecast2-safe`).

```bash
make sync               # install/refresh the uv environment
make doc                # render the book (HTML + PDF) into _site/
make doc-preview        # live preview while editing
make publish-site       # push already-rendered _site/ to gh-pages (DRY_RUN=1 to preview)
make doc-publish        # render + push _site/ to gh-pages in one step
make freeze-commit      # commit and push _freeze/ cache updates on main
make upgrade-spotoptim  # upgrade spotoptim in uv.lock and sync .venv
make help               # list all targets
```

Rendered output lives in gitignored `_site/` and is published locally to the `gh-pages` branch without GitHub Actions. `_quarto.yml` uses `execute: freeze: auto` so subsequent renders only re-execute chapters whose source changed; commit `_freeze/` updates with `make freeze-commit`.
