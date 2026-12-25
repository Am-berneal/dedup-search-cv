# Contributing to dedup-search-cv

This is a small, narrowly-scoped package (one class, no heavy dependencies).
Contributions that keep it that way are welcome.

## Before opening a PR

1. **Read `README.md`'s "Why this exists" section first.** It documents what
   was actually verified vs. assumed when this was built, including the
   scope note that this only helps distribution-based (not plain-list)
   search spaces -- see `sklearn.model_selection.ParameterSampler`. If your
   change touches that boundary, verify against the current scikit-learn
   source rather than assuming prior behavior still holds; scikit-learn's
   internals here have changed across versions before (e.g. the
   `callback_ctx` parameter added to `_run_search`/`evaluate_candidates` in
   the 1.9 callback API) and may again.
2. Run the test suite locally and add a test for whatever you're changing
   rather than only updating the example script.

## Development setup

```bash
git clone https://github.com/Am-berneal/dedup-search-cv.git
cd dedup-search-cv
pip install -e ".[test]"
pytest tests/ -v
python -m doctest dedup_search_cv/_search.py -v
python examples/example_usage.py
```

## Testing against multiple scikit-learn versions locally

CI (`.github/workflows/ci.yml`) tests against several (Python, scikit-learn)
combinations, not a full cross-product -- scikit-learn doesn't ship wheels
for every Python version on every release. If you want to reproduce one
combination locally, e.g. the oldest supported one:

```bash
python3.11 -m venv /tmp/old-sklearn-test
source /tmp/old-sklearn-test/bin/activate
pip install "numpy<2" "scikit-learn==1.2.2"  # numpy<2 avoids an ABI mismatch
pip install -e ".[test]"
pytest tests/ -v
```

## What's in scope / out of scope

In scope:
- Making deduplication more correct (e.g. handling additional unhashable
  parameter value types in `_make_hashable`).
- Compatibility fixes for newer/older scikit-learn versions.
- Better warnings/diagnostics (e.g. `n_duplicates_skipped_`-style
  attributes for additional insight).

Out of scope (see README's "Alternatives" section):
- Smarter search strategies (Bayesian optimization, bandits, etc.) -- that's
  a fundamentally bigger project with its own dependencies, not a fit for
  this package's "zero extra dependencies" design goal.
- Anything that requires changing scikit-learn itself -- if what you want
  requires a core change, it belongs in a scikit-learn core PR instead,
  and you should check scikit-learn's own issue tracker and open PRs first
  to make sure it isn't already in progress there (see the discovery
  process this package was built from, in README.md).

## License

By contributing, you agree your contribution is licensed under this
project's BSD-3-Clause license (see `LICENSE`).
