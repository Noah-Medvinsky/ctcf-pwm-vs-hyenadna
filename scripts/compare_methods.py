"""Paired bootstrap comparison of every method on one TF's test set.

Writes results/tables/{TF}_method_auroc.csv (AUROC with 95% CI per method) and
results/tables/{TF}_method_differences.csv (every pairwise AUROC difference with its CI).

Usage:
    python scripts/compare_methods.py --tf CTCF
"""

import argparse

from ctcf.compare import load_methods, paired_bootstrap, summarize
from ctcf.data import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tf", default="CTCF")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    methods, y = load_methods(args.tf)
    samples = paired_bootstrap(y, methods, n_boot=args.n_boot)
    per_method, diffs = summarize(y, methods, samples)

    tables = ROOT / "results" / "tables"
    per_method.to_csv(tables / f"{args.tf}_method_auroc.csv", index=False)
    diffs.to_csv(tables / f"{args.tf}_method_differences.csv", index=False)
    print(per_method.round(4).to_string(index=False))
    print()
    print(diffs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
