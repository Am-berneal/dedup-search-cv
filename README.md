<p align="center">
  <img src="https://raw.githubusercontent.com/Am-berneal/dedup-search-cv/main/assets/logo-wordmark.png" alt="dedup-search-cv logo" width="480">
</p>

# dedup-search-cv

[![CI](https://github.com/Am-berneal/dedup-search-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/Am-berneal/dedup-search-cv/actions/workflows/ci.yml)
[![Lint](https://github.com/Am-berneal/dedup-search-cv/actions/workflows/lint.yml/badge.svg)](https://github.com/Am-berneal/dedup-search-cv/actions/workflows/lint.yml)
[![codecov](https://codecov.io/gh/Am-berneal/dedup-search-cv/branch/main/graph/badge.svg)](https://codecov.io/gh/Am-berneal/dedup-search-cv)
[![PyPI](https://img.shields.io/pypi/v/dedup-search-cv.svg)](https://pypi.org/project/dedup-search-cv/)
[![Python versions](https://img.shields.io/pypi/pyversions/dedup-search-cv.svg)](https://pypi.org/project/dedup-search-cv/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

**[Try it on PyPI →](https://pypi.org/project/dedup-search-cv/)** &nbsp;|&nbsp; `pip install dedup-search-cv`

A small, dependency-light, drop-in replacement for scikit-learn's
`RandomizedSearchCV` that skips evaluating duplicate sampled hyperparameter
combinations.

CI runs the full test suite, the doctest, and the benchmark example against
four verified (Python, scikit-learn, numpy) combinations spanning
scikit-learn 1.2.2 through 1.9.x (`.github/workflows/ci.yml`) — see
`CONTRIBUTING.md` for how to reproduce a given combination locally.

```python
from dedup_search_cv import DedupRandomizedSearchCV
from scipy.stats import randint
from sklearn.tree import DecisionTreeClassifier

search = DedupRandomizedSearchCV(
    DecisionTreeClassifier(),
    {"max_depth": randint(2, 8), "min_samples_split": randint(2, 8)},
    n_iter=100,
    cv=5,
)
search.fit(X, y)

print(search.n_unique_candidates_, "unique candidates evaluated")
print(search.n_duplicates_skipped_, "duplicate samples skipped")
```

It is a subclass of `RandomizedSearchCV`, so everything else — `fit`,
`predict`, `best_params_`, `cv_results_`, `Pipeline`/`GridSearchCV`
composition, `clone()`, `get_params()`/`set_params()` — works exactly as it
does in scikit-learn, with two extra constructor arguments and two extra
fitted attributes (see [API](#api) below).

## Why this exists

This started from applying a "find an unclaimed, real gap" discovery process
to scikit-learn's own issue tracker rather than writing another generic
wrapper library from scratch. Here's what was actually checked, not assumed:

- **What I verified:** scikit-learn's `RandomizedSearchCV` delegates
  candidate generation to `ParameterSampler`. Reading its source
  (`sklearn.model_selection._search.ParameterSampler.__iter__`) confirms
  two distinct code paths:
  - If **every** value in `param_distributions` is a plain list, it samples
    *without* replacement from the full grid and caps `n_iter` down to the
    grid size (with a `UserWarning`) — this path can never produce a
    duplicate.
  - If **any** value is a distribution object (anything with an `.rvs`
    method, e.g. `scipy.stats.randint`), it samples *with* replacement,
    `n_iter` times, with no deduplication. This is the path where the same
    hyperparameter combination can be sampled, fit, and scored more than
    once — especially when a distribution's support is small relative to
    `n_iter` (e.g. `randint(2, 8)` has only 6 possible values).
  - I confirmed this with an actual benchmark (see [Benchmark](#benchmark)
    below) rather than just trusting the issue report.
- **What I checked and ruled out:** before building this, I checked two
  other candidate scikit-learn gaps (a Student-t Process regressor, and NaN
  support in `NearestNeighbors`) and found both already had open pull
  requests in scikit-learn core, plus (for the Student-t Process case)
  several existing standalone implementations. Building either would have
  been wasted effort, so neither is in this package.
- **What I could not verify live:** I don't have authenticated GitHub API
  access in the environment this was built in, so I read scikit-learn's
  issue tracker through a secondary/cached index rather than a live,
  first-party query. I cannot personally guarantee that the originating
  GitHub issue is still open today, or that no one has opened a PR for it
  since. **If you're relying on this for something like a hackathon
  submission or a contribution writeup, re-check the issue's live status
  yourself before claiming it's unclaimed.**
- **What's out of scope:** this package does not touch scikit-learn's
  `GridSearchCV` (which never has duplicates — it's exhaustive), does not
  implement a smarter search strategy (Bayesian optimization, bandits,
  etc. — see [Alternatives](#alternatives) if that's what you actually
  need), and does not change behavior at all for plain-list-only search
  spaces (see above — there's nothing to fix there).

## Install

Available on PyPI — **[dedup-search-cv on PyPI](https://pypi.org/project/dedup-search-cv/)**:

```bash
pip install dedup-search-cv
```

Or install the latest development version from source:

```bash
git clone https://github.com/Am-berneal/dedup-search-cv.git
cd dedup-search-cv
pip install -e .
```

## API

### `DedupRandomizedSearchCV(estimator, param_distributions, *, n_iter=10, enforce_n_iter_unique=False, max_oversample_factor=50, **kwargs)`

All constructor arguments are identical to
[`RandomizedSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html)
except:

- **`enforce_n_iter_unique`** (`bool`, default `False`): if `False`, sample
  `n_iter` candidates once, drop duplicates, and evaluate only the unique
  survivors — the number of model fits can only be *less than or equal to*
  vanilla `RandomizedSearchCV`, never more, and the sampling budget never
  changes. If `True`, keep sampling until exactly `n_iter` unique candidates
  are found, so the number of fits matches what you asked for — at the cost
  of sampling (not fitting) more candidates.
- **`max_oversample_factor`** (`int`, default `50`): only used when
  `enforce_n_iter_unique=True`. Caps total sampling attempts at
  `n_iter * max_oversample_factor`; if the search space is too small to
  supply that many unique combinations, a `UserWarning` is raised and the
  search proceeds with however many unique candidates were found.

### Fitted attributes (in addition to everything `RandomizedSearchCV` sets)

- **`n_unique_candidates_`**: number of distinct hyperparameter
  combinations actually evaluated.
- **`n_duplicates_skipped_`**: number of sampled combinations that were
  duplicates of an already-seen one, and were therefore never fit or
  scored.

## Benchmark

From `examples/example_usage.py` (144-combination search space, all three
parameters given as `scipy.stats.randint` distributions, `n_iter=100`,
`cv=5`, decision tree on a synthetic 300-sample dataset):

<p align="center">
  <img src="https://raw.githubusercontent.com/Am-berneal/dedup-search-cv/main/assets/benchmark-chart.png" alt="Bar chart: RandomizedSearchCV 500 fits, DedupRandomizedSearchCV default 345 fits (31% fewer), enforce_n_iter_unique=True 500 fits" width="560">
</p>

| | candidates evaluated | total model fits | best_score_ |
|---|---|---|---|
| `RandomizedSearchCV` | 100 | 500 | 0.9667 |
| `DedupRandomizedSearchCV` (default) | 69 | 345 | 0.9667 |
| `DedupRandomizedSearchCV` (`enforce_n_iter_unique=True`) | 100 (all unique) | 500 | 0.9667 |

Same best score, 31% fewer model fits, because 31 of the 100 sampled
combinations were exact repeats of ones already evaluated. Savings scale
with how small the distributions' support is relative to `n_iter` — see
`tests/test_dedup_search_cv.py` for smaller/larger examples (10%–50%+
savings depending on the space).

## Development

```bash
pip install -e ".[dev]"
pytest tests/ -v --cov=dedup_search_cv
ruff check . && ruff format --check .
python examples/example_usage.py
```

The test suite (`tests/test_dedup_search_cv.py`) covers:
- actual duplicate-skipping behavior (and that plain-list-only spaces are
  correctly left alone, since scikit-learn already handles those),
- `enforce_n_iter_unique` reaching the exact requested count, and warning
  when the space is too small to supply it,
- a direct fit-count comparison against vanilla `RandomizedSearchCV` on the
  same random seed,
- scikit-learn API compatibility: `clone()`, `get_params()`/`set_params()`,
  use inside a `Pipeline`, `best_params_`/`best_score_`,
- multi-metric scoring (`scoring=[...]`, `refit='metric_name'`),
- `param_distributions` given as a list of dicts (scikit-learn's documented
  per-kernel-hyperparameter pattern, e.g. different params for `SVC` with
  `kernel='linear'` vs `kernel='rbf'`),
- `verbose` output actually reporting duplicates skipped (and staying
  silent when there are none to report), so a live-watched run explains
  why fewer candidates were fit than `n_iter` asked for.
- scikit-learn's own official conformance tool,
  [`check_estimator`](https://scikit-learn.org/stable/developers/develop.html#rolling-your-own-estimator),
  run against `DedupRandomizedSearchCV` and compared directly to vanilla
  `RandomizedSearchCV` constructed the same way. Both hit the exact same
  single known limitation (`check_estimator`'s generic NaN/inf check isn't
  designed for search-CV meta-estimators) — confirmed this is shared,
  pre-existing scikit-learn behavior, not something this package
  introduced, by running `check_estimator` on unmodified
  `RandomizedSearchCV` too and diffing the result.

## Known gaps (not yet addressed)

- **`HalvingRandomSearchCV` is not covered.** It has its own independent
  `_run_search` implementation (confirmed by reading scikit-learn's source:
  `HalvingRandomSearchCV._run_search is not RandomizedSearchCV._run_search`
  evaluates to `True`), so it has the same underlying duplicate-sampling
  risk and gets no benefit from this package. Supporting it would mean
  writing a second class, not a small patch.
- Deduplication is exact-value only — two floats that are numerically very
  close but not identical (e.g. from a continuous distribution) are treated
  as distinct candidates, which is correct but means this package provides
  essentially no benefit for continuous (as opposed to small-support
  discrete) distributions.
- Savings are reported as fit-count, not wall-clock time; actual time saved
  depends on how expensive each model fit is.
- **Deduplication keys on object identity, not configuration equality, for
  values that aren't plain numbers/strings.** Verified directly: if a
  hyperparameter's value is itself an object (e.g. a different estimator
  instance for a meta-estimator parameter), two *separately-constructed*
  objects with identical configuration (e.g. two
  `DecisionTreeClassifier(max_depth=2)` instances) are **not** recognized
  as duplicates, since each has its own Python object identity.
  `_make_hashable` falls back to the object itself (hashable by identity)
  rather than attempting a deep `get_params()`-based comparison, which was
  a deliberate choice — comparing estimator configs for equality has its
  own correctness pitfalls (e.g. a fitted vs. unfitted estimator with
  identical constructor params) that seemed worse than just not
  deduplicating that case.
- `bool` and `int` values that are numerically equal collide under the
  same hash key (`True == 1`, `_make_hashable(True) == _make_hashable(1)`
  both evaluate to `1`), matching ordinary Python/numpy equality semantics.
  Not a bug in practice — a single parameter's distribution wouldn't
  normally mix `True`/`False` with `1`/`2` as alternative values for the
  same hyperparameter — but noted here since it was verified rather than
  assumed.

## Alternatives

If what you actually need is a *smarter* search (not just a wasted-fit
guard), these pull in extra dependencies but solve a bigger problem:

- [`tune-sklearn`](https://pypi.org/project/tune-sklearn/) (Ray Tune backend)
- [`sklearn-optuna`](https://pypi.org/project/sklearn-optuna/) (Optuna's TPE/CMA-ES)
- [`hpbandster-sklearn`](https://pypi.org/project/hpbandster-sklearn/) (HyperBand/BOHB)

This package intentionally does none of that — it's a narrow, zero-extra-
dependency fix for one specific waste, not a tuning algorithm.

## Project status

`dedup-search-cv` is a young, single-maintainer project (currently
`v0.1.0`). The core behavior — duplicate detection and skipping inside
`_run_search` — is stable and covered by the test matrix across
scikit-learn 1.2.2 through 1.9.x (see the CI badge above). Scope is
intentionally narrow by design (see
[Known gaps](#known-gaps-not-yet-addressed)): this is not trying to grow
into a general hyperparameter-tuning framework.

## Support this project

- 📦 **[Try it on PyPI](https://pypi.org/project/dedup-search-cv/)** — `pip install dedup-search-cv`
- ⭐ **Star this repository** to help others discover it
- 👀 **Watch releases** to get notified when new versions ship
- 🐛 **Report bugs or request features** via
  [GitHub Issues](https://github.com/Am-berneal/dedup-search-cv/issues)
- 🛠️ **Contribute** code, tests, or documentation — see
  [`CONTRIBUTING.md`](CONTRIBUTING.md) for dev setup and the
  in-scope/out-of-scope list

## License

BSD-3-Clause (matches scikit-learn's own license).
