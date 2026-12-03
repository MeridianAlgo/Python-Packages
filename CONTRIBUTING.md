# Contributing

Thanks for taking the time to help. Bug reports, fixes, new models, and
documentation improvements are all welcome.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Reporting a bug

Open an issue with the bug report template. The most useful reports have:

- a short code example that shows the problem (use `meridianalgo.sample_prices()`
  if you cannot share your data),
- what you expected and what happened instead,
- the output of `meridianalgo versions`.

## Development setup

```bash
git clone https://github.com/MeridianAlgo/Python-Packages.git
cd Python-Packages
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install               # optional, runs ruff on every commit
```

Add extras if you are working on code that needs them, for example
`pip install -e ".[dev,ml]"`.

## Everyday commands

| Task | Command |
|---|---|
| Run the tests | `pytest` |
| Run them in parallel | `pytest -n auto` |
| Coverage report | `pytest --cov --cov-report=term` |
| Format | `ruff format .` |
| Lint | `ruff check .` (add `--fix` to apply safe fixes) |
| Build the docs locally | `pip install -r docs/requirements.txt` then `mkdocs serve` |
| Build the package | `python -m build` |

CI runs the same commands, so if they pass locally they should pass there.

## Pull requests

1. Branch from `main` with a descriptive name, such as `fix/var-confidence`.
2. Add a test for every bug fix and every new public function. Tests live in
   `tests/` and use pytest. Prefer checking a result against a known identity
   or an independent calculation over pinning a hard-coded number.
3. Tests must pass on a core install with no extras. If a test needs an
   optional dependency, skip it with `pytest.importorskip("sklearn")`.
4. Public functions need a docstring with `Args`, `Returns`, and `Raises`
   sections where they apply.
5. Add a line to `CHANGELOG.md` under "Unreleased".
6. Open the PR. CI runs lint, tests on Linux, Windows, and macOS, a package
   build, and a docs build.

Code examples in `README.md` and `docs/backtesting.md` are executed by the test
suite. If an example needs an extra or the network, put
`<!-- skip-doctest: reason -->` on the line above the code fence.

## Style

- Ruff handles formatting and import order. Line length is 88.
- Type hints on public functions.
- Keep the core install light. Anything that needs a package beyond numpy,
  pandas, and scipy belongs behind an extra and should use
  `meridianalgo.utils.require` so users get a clear install message.

## Releasing

Maintainers only.

1. Update `__version__` in `meridianalgo/__init__.py`. The package version is
   read from there, so it is the only place to change.
2. Move the "Unreleased" notes in `CHANGELOG.md` under the new version and
   update `version` in `CITATION.cff`.
3. Commit and push to `main`, and wait for CI to go green.
4. Tag and push: `git tag v7.4.0 && git push origin v7.4.0`.

The release workflow reruns CI on the tag, checks that the tag matches the
package version, publishes the wheel and sdist to PyPI, and creates a GitHub
release with generated notes.
