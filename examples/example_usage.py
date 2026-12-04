"""Runnable example: DedupRandomizedSearchCV vs vanilla RandomizedSearchCV.

Run with: python examples/example_usage.py
"""
import warnings

from scipy.stats import randint
from sklearn.datasets import make_classification
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier

from dedup_search_cv import DedupRandomizedSearchCV

warnings.filterwarnings("ignore")  # silence sklearn convergence/deprecation noise

X, y = make_classification(n_samples=300, n_features=10, random_state=0)

# A tight search space: 6 * 6 * 4 = 144 unique combinations, but all three
# parameters are given as distributions (scipy.stats.randint), so sklearn's
# own ParameterSampler samples WITH replacement and can repeat a combo.
param_distributions = {
    "max_depth": randint(2, 8),
    "min_samples_split": randint(2, 8),
    "min_samples_leaf": randint(1, 5),
}

N_ITER = 100
CV = 5

print(f"Search space size: 6 x 6 x 4 = 144 unique combinations")
print(f"n_iter={N_ITER}, cv={CV}\n")

# --- Vanilla scikit-learn ---
vanilla = RandomizedSearchCV(
    DecisionTreeClassifier(random_state=0),
    param_distributions,
    n_iter=N_ITER,
    cv=CV,
    random_state=0,
)
vanilla.fit(X, y)
print("Vanilla RandomizedSearchCV:")
print(f"  candidates evaluated: {len(vanilla.cv_results_['params'])}")
print(f"  total model fits:     {len(vanilla.cv_results_['params']) * CV}")
print(f"  best_score_:          {vanilla.best_score_:.4f}\n")

# --- DedupRandomizedSearchCV, default (single-pass) mode ---
dedup = DedupRandomizedSearchCV(
    DecisionTreeClassifier(random_state=0),
    param_distributions,
    n_iter=N_ITER,
    cv=CV,
    random_state=0,
)
dedup.fit(X, y)
print("DedupRandomizedSearchCV (default mode):")
print(f"  unique candidates evaluated: {dedup.n_unique_candidates_}")
print(f"  duplicates skipped:         {dedup.n_duplicates_skipped_}")
print(f"  total model fits:           {dedup.n_unique_candidates_ * CV}")
print(f"  cv fits saved vs vanilla:   {dedup.n_duplicates_skipped_ * CV}")
print(f"  best_score_:                {dedup.best_score_:.4f}\n")

# --- DedupRandomizedSearchCV, enforce_n_iter_unique mode ---
dedup_enforced = DedupRandomizedSearchCV(
    DecisionTreeClassifier(random_state=0),
    param_distributions,
    n_iter=N_ITER,
    cv=CV,
    random_state=0,
    enforce_n_iter_unique=True,
)
dedup_enforced.fit(X, y)
print("DedupRandomizedSearchCV (enforce_n_iter_unique=True):")
print(f"  unique candidates evaluated: {dedup_enforced.n_unique_candidates_}")
print(f"  (should equal n_iter={N_ITER} since the space is large enough)")
print(f"  best_score_:                {dedup_enforced.best_score_:.4f}")
