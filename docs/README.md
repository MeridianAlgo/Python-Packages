# Documentation source

These Markdown files are the source for
[meridianalgo.readthedocs.io](https://meridianalgo.readthedocs.io). The site is
built with MkDocs, configured in `mkdocs.yml` at the repository root.

## Build locally

```bash
pip install -r docs/requirements.txt
mkdocs serve           # live preview at http://127.0.0.1:8000
mkdocs build --strict  # what CI and Read the Docs run
```

## Files

| File | Contents |
|---|---|
| `index.md` | Home page |
| `installation.md` | Install options and extras |
| `quickstart.md` | A short tour of the main features |
| `backtesting.md` | Sample data, sizing helpers, and the vectorized backtester |
| `MODULES.md` | One section per module with an example |
| `API_REFERENCE.md` | Classes and functions by module |
| `api/` | Longer reference pages for indicators and portfolio management |
| `benchmarks.md`, `TEST_RESULTS.md` | Timing and test run notes |
| `PYPI_README.md` | The project description shown on PyPI (not part of the site) |

## Writing docs

- Keep examples short and runnable on a core install. Use
  `meridianalgo.sample_prices()` and friends instead of downloading data.
- The examples in `README.md` and `backtesting.md` run as tests. Mark one that
  needs an extra with `<!-- skip-doctest: reason -->` on the line above it.
- Add new pages to `nav` in `mkdocs.yml`.
