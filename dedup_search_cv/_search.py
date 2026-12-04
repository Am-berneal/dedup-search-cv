"""DedupRandomizedSearchCV: skip evaluating duplicate sampled hyperparameter combos.

Motivation
----------
``sklearn.model_selection.RandomizedSearchCV`` samples ``n_iter`` candidate
hyperparameter combinations from ``param_distributions`` and fits/scores every
one of them. When the search space is small relative to ``n_iter`` (or a
distribution happens to produce the same combination twice), the same
candidate can be sampled more than once, and the vanilla implementation will
fit and score it again -- spending a full set of cross-validation folds on a
result it already has.

This module wraps ``RandomizedSearchCV`` and overrides candidate generation
so duplicate combinations are detected before they reach
``evaluate_candidates`` (i.e. before any model is fit), which is the single
expensive step this class exists to avoid.

Scope note (read before assuming this helps your search): scikit-learn's own
``ParameterSampler`` already samples *without* replacement, and caps
``n_iter`` down to the grid size with a warning, whenever every value in
``param_distributions`` is a plain list. That path can never produce a
duplicate. Duplicates are only possible once at least one parameter is given
as a distribution object (anything with an ``.rvs`` method, e.g.
``scipy.stats.randint``), because that branch samples *with* replacement.
This wrapper is most useful for exactly that case -- a small-support
distribution (or a mix of a small-support distribution with other
parameters) sampled many times.

Two modes are provided:

* ``enforce_n_iter_unique=False`` (default): sample ``n_iter`` candidates as
  usual, drop duplicates, and evaluate only the unique ones. This never
  samples more than the original ``RandomizedSearchCV`` would, so it strictly
  reduces (or leaves unchanged) the number of model fits compared to vanilla
  behavior, with no change to the sampling budget.
* ``enforce_n_iter_unique=True``: keep sampling additional candidates (with
  the search space's own RNG) until exactly ``n_iter`` *unique* combinations
  have been found, capped by ``max_oversample_factor`` to avoid an infinite
  loop on a search space too small to supply that many unique combinations.
"""

from __future__ import annotations

import warnings
from numbers import Real

import numpy as np
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV
from sklearn.utils import check_random_state


def _make_hashable(value):
    """Best-effort conversion of a sampled parameter value into something
    hashable, so two equal-but-unhashable values (e.g. numpy arrays) don't
    silently compare as distinct and defeat deduplication.
    """
    if isinstance(value, np.ndarray):
        return ("__ndarray__", value.tobytes(), value.shape, str(value.dtype))
    if isinstance(value, Real):
        # Normalize numpy scalar types and plain floats/ints to a common
        # representation so 3 and np.int64(3) dedupe as the same value.
        return float(value) if not float(value).is_integer() else int(value)
    try:
        hash(value)
        return value
    except TypeError:
        return ("__repr__", repr(value))


def _params_key(params: dict) -> tuple:
    """A hashable, order-independent key for a sampled parameter dict."""
    return tuple(sorted((k, _make_hashable(v)) for k, v in params.items()))


class DedupRandomizedSearchCV(RandomizedSearchCV):
    """Drop-in replacement for :class:`~sklearn.model_selection.RandomizedSearchCV`
    that skips evaluating duplicate sampled hyperparameter combinations.

    All parameters are identical to ``RandomizedSearchCV`` except for the two
    additional keyword-only arguments below. Everything else -- ``fit``,
    ``predict``, ``best_params_``, ``cv_results_``, compatibility with
    ``Pipeline``/``clone``/``get_params``/``set_params`` -- is inherited
    unchanged from scikit-learn.

    Parameters
    ----------
    enforce_n_iter_unique : bool, default=False
        If False (default), sample ``n_iter`` candidates once, drop any
        duplicates, and evaluate only the unique survivors (so the number of
        model fits can only be less than or equal to vanilla
        ``RandomizedSearchCV``, never more).
        If True, keep sampling until exactly ``n_iter`` unique candidates are
        found (so the number of model fits matches what you asked for),
        subject to ``max_oversample_factor``.

    max_oversample_factor : int, default=50
        Only used when ``enforce_n_iter_unique=True``. Upper bound, as a
        multiple of ``n_iter``, on how many total candidates may be sampled
        while searching for ``n_iter`` unique ones. If the search space is
        too small to supply that many unique combinations, a warning is
        raised and the search proceeds with however many unique candidates
        were actually found.

    Attributes
    ----------
    n_duplicates_skipped_ : int
        Number of sampled candidates that were duplicates of an
        already-seen (or already-evaluated) candidate, and were therefore
        not fit/scored. Set after calling ``fit``.

    n_unique_candidates_ : int
        Number of distinct candidates that were actually evaluated. Set
        after calling ``fit``.

    Notes
    -----
    scikit-learn's own :class:`~sklearn.model_selection.ParameterSampler`
    already samples *without* replacement (and caps ``n_iter`` down to the
    grid size, with a warning) whenever every value in
    ``param_distributions`` is a plain list. Duplicates are therefore only
    possible once at least one value is given as a distribution object
    (anything with an ``.rvs`` method, e.g. ``scipy.stats.randint``), since
    that branch samples *with* replacement. This class adds the most value
    on exactly that kind of search space -- a plain-list-only grid was
    already deduplicated by scikit-learn before this class gets involved.

    Examples
    --------
    >>> from dedup_search_cv import DedupRandomizedSearchCV
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.datasets import load_iris
    >>> from scipy.stats import randint
    >>> param_distributions = {
    ...     "n_estimators": randint(10, 12),  # {10, 11}
    ...     "max_depth": randint(2, 4),  # {2, 3}
    ... }  # only 4 unique combinations exist, but both are distributions
    >>> search = DedupRandomizedSearchCV(
    ...     RandomForestClassifier(random_state=0),
    ...     param_distributions,
    ...     n_iter=20,  # asking for more than the space can uniquely supply
    ...     random_state=0,
    ... )
    >>> X, y = load_iris(return_X_y=True)
    >>> _ = search.fit(X, y)
    >>> search.n_unique_candidates_ <= 4
    True
    """

    def __init__(
        self,
        estimator,
        param_distributions,
        *,
        n_iter=10,
        enforce_n_iter_unique=False,
        max_oversample_factor=50,
        scoring=None,
        n_jobs=None,
        refit=True,
        cv=None,
        verbose=0,
        pre_dispatch="2*n_jobs",
        random_state=None,
        error_score=np.nan,
        return_train_score=False,
    ):
        self.enforce_n_iter_unique = enforce_n_iter_unique
        self.max_oversample_factor = max_oversample_factor
        super().__init__(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=n_iter,
            scoring=scoring,
            n_jobs=n_jobs,
            refit=refit,
            cv=cv,
            verbose=verbose,
            pre_dispatch=pre_dispatch,
            random_state=random_state,
            error_score=error_score,
            return_train_score=return_train_score,
        )

    def _run_search(self, evaluate_candidates, **kwargs):
        rng = check_random_state(self.random_state)

        seen_keys = set()
        unique_candidates = []
        n_duplicates = 0
        total_sampled = 0
        max_total_samples = self.n_iter * max(int(self.max_oversample_factor), 1)

        remaining = self.n_iter
        while remaining > 0:
            batch = list(
                ParameterSampler(
                    self.param_distributions, n_iter=remaining, random_state=rng
                )
            )
            if not batch:
                break
            total_sampled += len(batch)

            for params in batch:
                key = _params_key(params)
                if key in seen_keys:
                    n_duplicates += 1
                    continue
                seen_keys.add(key)
                unique_candidates.append(params)

            remaining = self.n_iter - len(unique_candidates)

            if remaining <= 0:
                break
            if not self.enforce_n_iter_unique:
                # Single-pass mode: evaluate whatever unique candidates came
                # out of the one batch we sampled, and stop.
                break
            if total_sampled >= max_total_samples:
                warnings.warn(
                    f"DedupRandomizedSearchCV: requested n_iter={self.n_iter} "
                    f"unique candidates, but after sampling {total_sampled} "
                    f"candidates (max_oversample_factor={self.max_oversample_factor}) "
                    f"only found {len(unique_candidates)} unique ones. The "
                    "search space may be too small for this n_iter. Proceeding "
                    "with the unique candidates found so far.",
                    UserWarning,
                    stacklevel=2,
                )
                break

        self.n_duplicates_skipped_ = n_duplicates
        self.n_unique_candidates_ = len(unique_candidates)

        if self.verbose > 0 and n_duplicates > 0:
            print(
                f"DedupRandomizedSearchCV: skipped {n_duplicates} duplicate "
                f"sampled candidate(s) out of {total_sampled} sampled; "
                f"evaluating {len(unique_candidates)} unique candidate(s)."
            )

        if not unique_candidates:
            raise ValueError(
                "DedupRandomizedSearchCV sampled no candidates at all; check "
                "param_distributions."
            )

        try:
            evaluate_candidates(unique_candidates, **kwargs)
        except TypeError:
            # Older/newer sklearn versions may not accept the same extra
            # kwargs (e.g. callback_ctx); fall back to the minimal call.
            evaluate_candidates(unique_candidates)
