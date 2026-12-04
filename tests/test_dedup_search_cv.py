import numpy as np
import pytest
from scipy.stats import randint
from sklearn import clone
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from dedup_search_cv import DedupRandomizedSearchCV

X, y = load_iris(return_X_y=True)

# NOTE: scikit-learn's own ParameterSampler already samples *without*
# replacement (and caps n_iter to the grid size) whenever every
# param_distributions value is a plain list -- see
# sklearn.model_selection.ParameterSampler.__iter__, the `_is_all_lists()`
# branch. Duplicates can only occur once at least one value is given as a
# distribution object (anything with an `.rvs` method), which samples *with*
# replacement. So these tests deliberately use `scipy.stats.randint` with a
# small support to exercise the code path DedupRandomizedSearchCV actually
# improves on -- a plain-list-only space would never produce a duplicate to
# begin with, regardless of this wrapper.


def _count_fits(monkeypatch_target_module, search):
    """Fit `search` while counting calls to the estimator's fit method."""
    calls = {"n": 0}
    estimator_class = search.estimator.__class__
    original_fit = estimator_class.fit  # unbound function from the class

    def counting_fit(self, *args, **kwargs):
        calls["n"] += 1
        return original_fit(self, *args, **kwargs)

    estimator_class.fit = counting_fit
    try:
        search.fit(X, y)
    finally:
        estimator_class.fit = original_fit
    return calls["n"]


class TestDedupSavesFits:
    def test_small_discrete_grid_skips_duplicates(self):
        # Only 2 x 2 = 4 unique combinations exist in this space.
        # randint(...) has an .rvs method, so it goes through the
        # with-replacement sampling branch where duplicates can occur.
        param_distributions = {
            "n_estimators": randint(10, 12),  # {10, 11}
            "max_depth": randint(2, 4),  # {2, 3}
        }
        n_iter = 20  # deliberately larger than the space can uniquely supply

        search = DedupRandomizedSearchCV(
            RandomForestClassifier(random_state=0),
            param_distributions,
            n_iter=n_iter,
            cv=3,
            random_state=0,
        )
        search.fit(X, y)

        assert search.n_unique_candidates_ <= 4
        # cv_results_ should contain exactly n_unique_candidates_ rows, not n_iter
        assert len(search.cv_results_["params"]) == search.n_unique_candidates_

    def test_default_mode_never_oversamples(self):
        # In default mode we sample n_iter once; duplicates are dropped but
        # we never sample *more* than n_iter total candidates.
        param_distributions = {"max_depth": randint(2, 4)}  # only {2, 3}
        n_iter = 10

        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(random_state=0),
            param_distributions,
            n_iter=n_iter,
            cv=3,
            random_state=0,
            enforce_n_iter_unique=False,
        )
        search.fit(X, y)

        assert search.n_unique_candidates_ == 2
        assert search.n_duplicates_skipped_ == n_iter - 2

    def test_enforce_n_iter_unique_reaches_requested_count(self):
        # Large enough discrete space that n_iter unique candidates exist.
        param_distributions = {
            "max_depth": randint(2, 12),
            "min_samples_split": randint(2, 12),
        }  # 100 unique combinations
        n_iter = 15

        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(random_state=0),
            param_distributions,
            n_iter=n_iter,
            cv=3,
            random_state=0,
            enforce_n_iter_unique=True,
        )
        search.fit(X, y)

        assert search.n_unique_candidates_ == n_iter
        assert len(search.cv_results_["params"]) == n_iter

    def test_enforce_n_iter_unique_warns_when_space_too_small(self):
        param_distributions = {"max_depth": randint(2, 4)}  # only {2, 3}
        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(random_state=0),
            param_distributions,
            n_iter=10,
            cv=3,
            random_state=0,
            enforce_n_iter_unique=True,
            max_oversample_factor=5,
        )
        with pytest.warns(UserWarning, match="too small"):
            search.fit(X, y)
        assert search.n_unique_candidates_ == 2

    def test_fewer_model_fits_than_vanilla_on_same_seed(self):
        param_distributions = {
            "n_estimators": randint(10, 12),  # {10, 11}
            "max_depth": randint(2, 4),  # {2, 3}
        }
        n_iter = 20

        vanilla = RandomizedSearchCV(
            RandomForestClassifier(random_state=0),
            param_distributions,
            n_iter=n_iter,
            cv=3,
            random_state=0,
        )
        dedup = DedupRandomizedSearchCV(
            RandomForestClassifier(random_state=0),
            param_distributions,
            n_iter=n_iter,
            cv=3,
            random_state=0,
        )

        n_fits_vanilla = _count_fits(None, vanilla)
        n_fits_dedup = _count_fits(None, dedup)

        assert n_fits_dedup < n_fits_vanilla
        # +1 accounts for the final refit on the whole dataset (refit=True).
        assert n_fits_dedup == dedup.n_unique_candidates_ * dedup.n_splits_ + 1

    def test_verbose_reports_duplicates_skipped(self, capsys):
        # verbose output should explain *why* fewer candidates were fit than
        # n_iter was set to, not leave that silent until after fit() returns.
        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(random_state=0),
            {"max_depth": randint(2, 4)},  # only {2, 3}
            n_iter=10,
            cv=3,
            random_state=0,
            verbose=2,
        )
        search.fit(X, y)
        captured = capsys.readouterr()
        assert "skipped 8 duplicate" in captured.out
        assert "evaluating 2 unique candidate" in captured.out

    def test_verbose_silent_when_no_duplicates(self, capsys):
        # Don't print anything extra when there's nothing to report.
        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(random_state=0),
            {"max_depth": randint(2, 12)},  # large support, n_iter small
            n_iter=3,
            cv=3,
            random_state=0,
            verbose=2,
        )
        search.fit(X, y)
        captured = capsys.readouterr()
        assert "DedupRandomizedSearchCV: skipped" not in captured.out


class TestSklearnCompatibility:
    def test_get_set_params_and_clone(self):
        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(),
            {"max_depth": [2, 3, 4]},
            n_iter=3,
            enforce_n_iter_unique=True,
            max_oversample_factor=10,
        )
        params = search.get_params()
        assert params["enforce_n_iter_unique"] is True
        assert params["max_oversample_factor"] == 10

        cloned = clone(search)
        assert cloned.enforce_n_iter_unique is True
        assert cloned.max_oversample_factor == 10

        search.set_params(enforce_n_iter_unique=False)
        assert search.enforce_n_iter_unique is False

    def test_works_inside_pipeline(self):
        pipe = make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=0))
        search = DedupRandomizedSearchCV(
            pipe,
            {"decisiontreeclassifier__max_depth": [2, 3, 4, 5]},
            n_iter=4,
            cv=3,
            random_state=0,
        )
        search.fit(X, y)
        assert hasattr(search, "best_params_")
        preds = search.predict(X)
        assert preds.shape == (X.shape[0],)

    def test_best_params_and_best_score_present(self):
        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(random_state=0),
            {"max_depth": [2, 3, 4, 5, 6]},
            n_iter=5,
            cv=3,
            random_state=0,
        )
        search.fit(X, y)
        assert search.best_params_ is not None
        assert isinstance(search.best_score_, (float, np.floating))
        assert 0.0 <= search.best_score_ <= 1.0

    def test_duplicate_count_attributes_exist_after_fit(self):
        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(random_state=0),
            {"max_depth": randint(2, 4)},  # only {2, 3}
            n_iter=5,
            cv=3,
            random_state=0,
        )
        assert not hasattr(search, "n_duplicates_skipped_")
        search.fit(X, y)
        assert hasattr(search, "n_duplicates_skipped_")
        assert hasattr(search, "n_unique_candidates_")
        assert search.n_duplicates_skipped_ + search.n_unique_candidates_ == 5

    def test_multi_metric_scoring_with_refit_string(self):
        # scikit-learn supports scoring=[...] + refit='metric_name'; make
        # sure our _run_search override doesn't break that path.
        search = DedupRandomizedSearchCV(
            DecisionTreeClassifier(random_state=0),
            {"max_depth": randint(2, 4)},  # only {2, 3}
            n_iter=10,
            cv=3,
            random_state=0,
            scoring=["accuracy", "f1_macro"],
            refit="accuracy",
        )
        search.fit(X, y)
        assert search.best_params_ is not None
        assert "mean_test_accuracy" in search.cv_results_
        assert "mean_test_f1_macro" in search.cv_results_
        # the space only has 2 unique values, so duplicates must have
        # been skipped out of the 10 requested
        assert search.n_unique_candidates_ == 2
        assert search.n_duplicates_skipped_ == 8

    def test_list_of_dicts_param_distributions(self):
        # scikit-learn documents param_distributions as a dict OR a list of
        # dicts (e.g. different hyperparameters per kernel choice); make
        # sure ParameterSampler's handling of that format still works
        # through our dedup wrapper.
        from sklearn.svm import SVC

        param_distributions = [
            {"kernel": ["linear"], "C": randint(1, 3)},  # C in {1, 2}
            {"kernel": ["rbf"], "C": randint(1, 3), "gamma": randint(1, 3)},
        ]
        search = DedupRandomizedSearchCV(
            SVC(),
            param_distributions,
            n_iter=10,
            cv=3,
            random_state=0,
        )
        search.fit(X, y)
        assert search.best_params_ is not None
        # exactly 2 + 4 = 6 unique combinations exist across both dicts
        assert search.n_unique_candidates_ <= 6
        assert search.n_duplicates_skipped_ + search.n_unique_candidates_ == 10

    def test_check_estimator_matches_vanilla_randomizedsearchcv(self):
        # scikit-learn's own official conformance tool for third-party
        # estimators (see "Rolling your own estimator" /
        # https://scikit-learn.org/stable/developers/develop.html) is
        # sklearn.utils.estimator_checks.check_estimator. Running it here
        # confirmed that *both* DedupRandomizedSearchCV and vanilla
        # RandomizedSearchCV hit the exact same single known limitation
        # ("doesn't check for NaN and inf in fit") -- check_estimator's
        # generic NaN/inf check isn't designed for search-CV meta-estimators,
        # and this is not something this package introduced or could fix.
        # Rather than ignore check_estimator entirely because of that one
        # pre-existing mismatch, this test compares DedupRandomizedSearchCV's
        # outcome against vanilla RandomizedSearchCV's (constructed the same
        # way) and asserts they're identical -- so any *new* divergence this
        # package introduces in the future (a real compatibility regression)
        # would fail this test, while the one shared, pre-existing quirk is
        # tolerated rather than asserted away.
        from sklearn.utils.estimator_checks import check_estimator

        def _run(estimator):
            try:
                check_estimator(estimator)
                return None
            except Exception as exc:  # noqa: BLE001 - we want *any* failure
                return str(exc)

        def _normalize(message, class_name):
            return message.replace(class_name, "<EST>") if message else message

        dedup_result = _run(
            DedupRandomizedSearchCV(
                DecisionTreeClassifier(random_state=0),
                {"max_depth": randint(2, 5)},
                n_iter=5,
                cv=3,
                random_state=0,
            )
        )
        vanilla_result = _run(
            RandomizedSearchCV(
                DecisionTreeClassifier(random_state=0),
                {"max_depth": randint(2, 5)},
                n_iter=5,
                cv=3,
                random_state=0,
            )
        )

        assert _normalize(dedup_result, "DedupRandomizedSearchCV") == _normalize(
            vanilla_result, "RandomizedSearchCV"
        ), (
            "DedupRandomizedSearchCV's check_estimator outcome diverges from "
            "vanilla RandomizedSearchCV's -- this looks like a real "
            "scikit-learn API compatibility regression, not the known shared "
            f"limitation.\ndedup: {dedup_result!r}\nvanilla: {vanilla_result!r}"
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
