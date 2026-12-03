import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon, ttest_rel, t as t_distribution


# paired comparison of two runs, fold by fold. every run uses the same
# cv splits, so fold k always contains the same test subjects.
# usage: python src/stats.py <run_a> <run_b>   or   python src/stats.py --all-main

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
METRICS = ["accuracy", "auc"]


def load_folds(name):
    with open(RESULTS_DIR / f"{name}.json") as file:
        return json.load(file)["folds"]


def corrected_ttest(diff, test_fraction=0.2):
    # corrected resampled t-test (Nadeau & Bengio, 2003): cv folds share
    # training data, so the plain paired t-test is overconfident
    j = len(diff)
    variance = diff.var(ddof=1)
    if variance == 0:
        return 1.0
    correction = 1 / j + test_fraction / (1 - test_fraction)
    t_value = diff.mean() / np.sqrt(correction * variance)
    return float(2 * t_distribution.sf(abs(t_value), df=j - 1))


def compare(name_a, name_b):
    folds_a, folds_b = load_folds(name_a), load_folds(name_b)
    if len(folds_a) != len(folds_b):
        print(f"  can't compare {name_a} and {name_b}: different number of folds")
        return

    print(f"\n{name_a}  vs  {name_b}  ({len(folds_a)} paired test folds)")
    for metric in METRICS:
        a = np.array([f[metric] for f in folds_a])
        b = np.array([f[metric] for f in folds_b])
        diff = a - b
        wins = int((diff > 0).sum())
        losses = int((diff < 0).sum())

        if np.allclose(diff, 0):
            p_wilcoxon = 1.0
        else:
            p_wilcoxon = wilcoxon(a, b, zero_method="zsplit").pvalue
        p_ttest = ttest_rel(a, b).pvalue if diff.std() > 0 else 1.0
        # strictest of the three, used for the verdict
        p_corrected = corrected_ttest(diff)

        verdict = "significant" if p_corrected < 0.05 else "not significant"
        print(f"  {metric:8s} mean difference {diff.mean():+.3f} | "
              f"A better in {wins}, B better in {losses} folds | "
              f"Wilcoxon p = {p_wilcoxon:.4f}, paired t p = {p_ttest:.4f}, "
              f"corrected t p = {p_corrected:.4f} -> {verdict}")


MAIN_COMPARISONS = [
    ("four_graphs_gin_median", "regular_gin_median"),
    ("two_graphs_gin_median", "regular_gin_median"),
    ("four_graphs_gin_median", "two_graphs_gin_median"),
    ("four_graphs_gcn_median", "regular_gcn_median"),
    ("two_graphs_gcn_median", "regular_gcn_median"),
    ("four_graphs_gcn_median", "two_graphs_gcn_median"),
    ("four_graphs_gin_median", "four_graphs_gin_fixed"),
    ("four_graphs_gcn_median", "four_graphs_gcn_fixed"),
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="*",
                        help="two result names (file names in results/ without .json)")
    parser.add_argument("--all-main", action="store_true",
                        help="run the main comparisons")
    parser.add_argument("--suffix", default="",
                        help="added to every name in --all-main, e.g. _repeats10")
    args = parser.parse_args()

    if args.all_main:
        for a, b in MAIN_COMPARISONS:
            if (RESULTS_DIR / f"{a}{args.suffix}.json").exists() and \
               (RESULTS_DIR / f"{b}{args.suffix}.json").exists():
                compare(a + args.suffix, b + args.suffix)
    elif len(args.experiments) == 2:
        compare(*args.experiments)
    else:
        parser.print_help()
