"""Compare methods on the same test set: paired bootstrap confidence intervals.

Every method is scored on the identical test sequences, so the comparison resamples
the test set once per bootstrap round and scores every method on that same resample.
For methods with several training runs (seeds), each round uses the mean AUROC over
the runs, so the interval reflects both test-set sampling and run-to-run variation.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ctcf.data import ROOT

PRED_DIR = ROOT / "results" / "predictions"


def fast_auroc(y, score):
    """AUROC from ranks (Mann-Whitney U); ties get average ranks, matching scikit-learn."""
    y = np.asarray(y)
    ranks = rankdata(score)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def load_methods(tf):
    """{method name: list of per-run score arrays} plus the shared test labels."""
    specs = {
        "PWM": ([f"{tf}_pwm.csv"], "score"),
        "One-hot CNN": ([f"{tf}_onehot_cnn_seed{s}.csv" for s in range(5)], "prob"),
        "HyenaDNA CNN": ([f"{tf}_hyena_cnn_seed{s}.csv" for s in range(5)], "prob"),
        "HyenaDNA logistic regression": ([f"{tf}_hyena_logreg.csv"], "prob"),
    }
    methods, labels = {}, None
    for name, (files, column) in specs.items():
        paths = [PRED_DIR / f for f in files]
        if not all(p.exists() for p in paths):
            continue
        runs = []
        for p in paths:
            df = pd.read_csv(p)
            if labels is None:
                labels = df["label"].to_numpy()
            elif not np.array_equal(labels, df["label"].to_numpy()):
                raise ValueError(f"{p.name} is not in the same test-set order as the other methods")
            runs.append(df[column].to_numpy())
        methods[name] = runs
    return methods, labels


def paired_bootstrap(y, methods, n_boot=1000, seed=0):
    """Bootstrap samples of each method's mean AUROC on shared resamples: {name: array (n_boot,)}."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    samples = {name: np.empty(n_boot) for name in methods}
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        for name, runs in methods.items():
            samples[name][b] = np.mean([fast_auroc(yb, r[idx]) for r in runs])
    return samples


def summarize(y, methods, samples, alpha=0.05):
    """Tables of per-method AUROC with CIs and of pairwise differences with CIs."""
    q = [alpha / 2, 1 - alpha / 2]
    rows = []
    for name, runs in methods.items():
        aucs = [fast_auroc(y, r) for r in runs]
        lo, hi = np.quantile(samples[name], q)
        rows.append({"method": name, "runs": len(runs), "auroc": np.mean(aucs),
                     "run_std": np.std(aucs, ddof=1) if len(aucs) > 1 else 0.0,
                     "ci_low": lo, "ci_high": hi})
    per_method = pd.DataFrame(rows).sort_values("auroc", ascending=False)

    order = per_method["method"].tolist()
    point = dict(zip(per_method["method"], per_method["auroc"]))
    diffs = []
    for a, b in combinations(order, 2):
        d = samples[a] - samples[b]
        lo, hi = np.quantile(d, q)
        diffs.append({"better": a, "worse": b, "difference": point[a] - point[b], "ci_low": lo, "ci_high": hi,
                      "excludes_zero": bool(lo > 0 or hi < 0)})
    return per_method, pd.DataFrame(diffs)
