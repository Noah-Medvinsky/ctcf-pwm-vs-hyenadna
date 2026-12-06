"""Error analysis: where the PWM and a CNN disagree on one TF's test set.

Each test sequence gets a yes/no call from both methods:
  PWM  best motif score >= the cutoff chosen on the validation set (pwm_summary.csv)
  CNN  mean probability over its 5 runs >= 0.5 (one-hot CNN by default, or --model hyena)
and falls into one of four groups: both correct, PWM-only error, CNN-only error,
or both wrong. For each group (split into bound and unbound sequences) the script
reports how many sequences it holds, their PWM motif score, how many contain a motif
hit, their GC content, and the CNN probability.

Writes results/error_analysis/{TF}_pwm_vs_{model}_sequences.csv and
{TF}_pwm_vs_{model}_summary.csv, and a scatter figure
results/figures/{TF}_pwm_vs_{model}.png.

Usage:
    python scripts/error_analysis.py --tf CTCF                 # PWM vs. one-hot CNN
    python scripts/error_analysis.py --tf CTCF --model hyena   # PWM vs. HyenaDNA CNN
"""

import argparse

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ctcf.data import ROOT, load_onehot  # noqa: E402

MODELS = {"onehot": "One-hot CNN", "hyena": "HyenaDNA CNN"}
GROUPS = ["both correct", "PWM-only error", "CNN-only error", "both wrong"]


def build_table(tf, model):
    pred = ROOT / "results" / "predictions"
    pwm = pd.read_csv(pred / f"{tf}_pwm.csv")
    cnn = np.mean([pd.read_csv(pred / f"{tf}_{model}_cnn_seed{s}.csv")["prob"] for s in range(5)], axis=0)
    threshold = pd.read_csv(ROOT / "results" / "tables" / "pwm_summary.csv").set_index("tf").loc[tf, "threshold"]
    x, y = load_onehot("test", ROOT / "data" / "raw" / f"{tf}_200.h5")
    if not np.array_equal(y, pwm["label"].to_numpy()):
        raise ValueError("PWM predictions are not in test-set order")

    df = pd.DataFrame({
        "index": pwm["index"], "label": y, "pwm_score": pwm["score"], "pwm_hits": pwm["n_hits"],
        "cnn_prob": cnn, "gc": x[:, 1:3, :].sum(axis=(1, 2)) / x.shape[2],
    })
    pwm_ok = (df.pwm_score >= threshold).astype(int) == df.label
    cnn_ok = (df.cnn_prob >= 0.5).astype(int) == df.label
    df["group"] = np.select([pwm_ok & cnn_ok, ~pwm_ok & cnn_ok, pwm_ok & ~cnn_ok],
                            GROUPS[:3], default=GROUPS[3])
    return df, threshold


def summarize(df):
    rows = []
    for (group, label), g in df.groupby(["group", "label"]):
        rows.append({
            "group": group, "label": "bound" if label == 1 else "unbound", "n": len(g),
            "share_of_test": len(g) / len(df), "median_pwm_score": g.pwm_score.median(),
            "with_motif_hit": (g.pwm_hits > 0).mean(), "mean_gc": g.gc.mean(),
            "median_cnn_prob": g.cnn_prob.median(),
        })
    out = pd.DataFrame(rows)
    out["group"] = pd.Categorical(out["group"], GROUPS, ordered=True)
    return out.sort_values(["group", "label"])


def scatter(df, threshold, tf, model_name, path):
    INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"
    colors = {1: "#5B3FA0", 0: "#C8742B"}
    plt.rcParams.update({"font.family": "Arial", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=300)
    for label, name in ((0, "Unbound"), (1, "Bound")):
        g = df[df.label == label]
        ax.scatter(g.pwm_score, g.cnn_prob, s=3, alpha=0.25, color=colors[label], linewidths=0,
                   label=f"{name} ({len(g):,})", rasterized=True)
    ax.axvline(threshold, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.axhline(0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(threshold, 1.02, " PWM cutoff", color=MUTED, fontsize=8.5, va="bottom",
            transform=ax.get_xaxis_transform())
    ax.text(1.0, 0.5, " CNN\n cutoff", color=MUTED, fontsize=8.5, va="center",
            transform=ax.get_yaxis_transform())
    ax.set_xlabel("PWM best motif score (log-odds)", color=INK)
    ax.set_ylabel(f"{model_name} probability (mean of 5 runs)", color=INK)
    ax.set_title(f"{tf} test set: PWM vs. {model_name}", loc="left", fontsize=11, color=INK, pad=16)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED)
    leg = ax.legend(loc="lower right", frameon=True, fontsize=9, markerscale=4)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tf", default="CTCF")
    parser.add_argument("--model", choices=list(MODELS), default="onehot")
    args = parser.parse_args()

    df, threshold = build_table(args.tf, args.model)
    stem = f"{args.tf}_pwm_vs_{args.model}"
    out = ROOT / "results" / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{stem}_sequences.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / f"{stem}_summary.csv", index=False)
    figures = ROOT / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    scatter(df, threshold, args.tf, MODELS[args.model], figures / f"{stem}.png")

    print(f"PWM cutoff {threshold:.2f}; CNN cutoff 0.5 ({MODELS[args.model]})")
    print(df.group.value_counts().reindex(GROUPS).to_string())
    print()
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
