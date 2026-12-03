import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from load_dataset import load_dataset
from build_graphs import compute_thresholds, FIXED_THRESHOLDS


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
# saved outside the repo by default; override with --out
FIGURES_DIR = Path.home() / "Downloads" / "poster_figures"

# colorblind-checked palette
GIN_COLOR = "#257de0"
GCN_COLOR = "#f47230"
TEXT = "#191919"
TEXT_LIGHT = "#666666"
GRID = "#e6e6e6"

# red = positive, blue = negative, darker = stronger
STRONG_POS = "#b3261e"
WEAK_POS = "#f19a9b"
STRONG_NEG = "#0f4a96"
WEAK_NEG = "#84b9f3"

CORR_CMAP = LinearSegmentedColormap.from_list(
    "corr", ["#0f4a96", "#519ced", "#efefef", "#ec4647", "#8f1d16"]
)

GRAPH_TYPES = ["regular", "two_graphs", "four_graphs"]
GRAPH_LABELS = ["Regular\n(1 graph)", "Positive / negative\n(2 graphs)",
                "Sign + strength\n(4 graphs)"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT_LIGHT,
    "ytick.color": TEXT_LIGHT,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_result(representation, encoder, cutoff, suffix=""):
    path = RESULTS_DIR / f"{representation}_{encoder}_{cutoff}{suffix}.json"
    if not path.exists():
        return None
    with open(path) as file:
        return json.load(file)["summary"]


def style_axis(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def label_bars(ax, bars, means):
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, 0.035,
                f"{mean * 100:.1f}%", ha="center", va="bottom",
                fontsize=11, color="white", fontweight="bold")


# figure 1: main results
def figure_results():
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(GRAPH_TYPES))
    width = 0.36

    for offset, encoder, color, name in [(-width / 2 - 0.01, "gin", GIN_COLOR, "GIN"),
                                         (width / 2 + 0.01, "gcn", GCN_COLOR, "GCN")]:
        results = [load_result(g, encoder, "median") for g in GRAPH_TYPES]
        if any(r is None for r in results):
            print(f"  skipping {name}: missing results")
            continue
        means = [r["accuracy"]["mean"] for r in results]
        stds = [r["accuracy"]["std"] for r in results]
        bars = ax.bar(x + offset, means, width, yerr=stds, color=color, label=name,
                      capsize=4, error_kw={"ecolor": TEXT_LIGHT, "elinewidth": 1.2})
        label_bars(ax, bars, means)

    ax.axhline(0.5, color=TEXT_LIGHT, linestyle="--", linewidth=1.2)
    ax.text(len(GRAPH_TYPES) - 0.5, 0.505, "chance (50%)", ha="right",
            va="bottom", fontsize=10, color=TEXT_LIGHT)

    ax.set_xticks(x)
    ax.set_xticklabels(GRAPH_LABELS, color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_yticklabels([f"{int(t * 100)}%" for t in np.arange(0, 1.01, 0.2)])
    ax.set_ylabel("Test accuracy")
    ax.set_title("Splitting connections by sign and strength improves AD vs NC accuracy",
                 fontsize=13, color=TEXT, loc="left", pad=14)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    style_axis(ax)

    fig.text(0.01, 0.01, "5-fold cross-validation repeated 3 times (15 test folds); "
             "error bars = ± 1 standard deviation. 96 subjects (48 AD, 48 NC).",
             fontsize=9, color=TEXT_LIGHT)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES_DIR / "fig_results.png", dpi=300)
    plt.close(fig)


# figure 2: fixed vs median cutoff
def figure_cutoff(matrices, labels):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6),
                                      gridspec_kw={"width_ratios": [1, 1.2]})

    # left: subjects with an empty strong-negative graph
    off_diagonal = ~np.eye(matrices.shape[1], dtype=bool)
    median_cut = compute_thresholds(matrices)["negative"]
    counts = {}
    for name, cut in [("Fixed 0.5", FIXED_THRESHOLDS["negative"]),
                      ("Median", median_cut)]:
        empty = np.array([((m < cut) & off_diagonal).sum() == 0 for m in matrices])
        counts[name] = (int((empty & (labels == 1)).sum()),
                        int((empty & (labels == 0)).sum()))

    names = list(counts)
    ad = [counts[n][0] for n in names]
    nc = [counts[n][1] for n in names]
    y = np.arange(len(names))
    left.barh(y, ad, color=GIN_COLOR, height=0.5, label="AD")
    left.barh(y, nc, left=ad, color=GCN_COLOR, height=0.5, label="NC")
    for i, (a, n) in enumerate(zip(ad, nc)):
        total = a + n
        left.text(total + 0.8, i, f"{total} of 96", va="center", color=TEXT, fontsize=11)
        if a:
            left.text(a / 2, i, str(a), ha="center", va="center", color="white",
                      fontweight="bold")
        if n:
            left.text(a + n / 2, i, str(n), ha="center", va="center", color="white",
                      fontweight="bold")
    left.set_yticks(y)
    left.set_yticklabels([f"{names[0]}\n(r < -0.5)", f"{names[1]}\n(r < {median_cut:.3f})"],
                         color=TEXT)
    left.set_xlim(0, 45)
    left.invert_yaxis()
    left.set_xlabel("People with an empty strong-negative graph")
    left.set_title("Empty graphs", loc="left", color=TEXT, fontsize=13)
    left.legend(frameon=False, loc="lower right")
    left.xaxis.grid(True, color=GRID)
    left.set_axisbelow(True)
    left.tick_params(length=0)

    # right: four-graph accuracy under each cutoff
    x = np.arange(2)
    width = 0.36
    for offset, encoder, color, name in [(-width / 2 - 0.01, "gin", GIN_COLOR, "GIN"),
                                         (width / 2 + 0.01, "gcn", GCN_COLOR, "GCN")]:
        results = [load_result("four_graphs", encoder, c) for c in ["fixed", "median"]]
        if any(r is None for r in results):
            print(f"  skipping {name} in cutoff figure: missing results")
            continue
        means = [r["accuracy"]["mean"] for r in results]
        stds = [r["accuracy"]["std"] for r in results]
        bars = right.bar(x + offset, means, width, yerr=stds, color=color, label=name,
                         capsize=4, error_kw={"ecolor": TEXT_LIGHT, "elinewidth": 1.2})
        label_bars(right, bars, means)
    right.axhline(0.5, color=TEXT_LIGHT, linestyle="--", linewidth=1.2)
    right.set_xticks(x)
    right.set_xticklabels(["Fixed 0.5 cutoff", "Median cutoff"], color=TEXT)
    right.set_ylim(0, 1)
    right.set_yticks(np.arange(0, 1.01, 0.2))
    right.set_yticklabels([f"{int(t * 100)}%" for t in np.arange(0, 1.01, 0.2)])
    right.set_ylabel("Test accuracy (4-graph model)")
    right.set_title("Accuracy: about the same", loc="left", color=TEXT, fontsize=13)
    right.legend(frameon=False, loc="upper left", ncol=2)
    style_axis(right)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_cutoff.png", dpi=300)
    plt.close(fig)


# figure 3: one subject's matrix split into four graphs
def split_masks(matrix, thresholds):
    pos, neg = thresholds["positive"], thresholds["negative"]
    off = ~np.eye(matrix.shape[0], dtype=bool)
    return [
        ("Strong positive", (matrix > pos) & off, STRONG_POS),
        ("Weak positive", (matrix > 0) & (matrix <= pos) & off, WEAK_POS),
        ("Strong negative", (matrix < neg) & off, STRONG_NEG),
        ("Weak negative", (matrix < 0) & (matrix >= neg) & off, WEAK_NEG),
    ]


def figure_example(matrices, labels, filenames):
    index = 0
    matrix = matrices[index]
    thresholds = compute_thresholds(matrices)

    fig = plt.figure(figsize=(13, 3.3))
    grid = fig.add_gridspec(1, 5, width_ratios=[1.25, 1, 1, 1, 1], wspace=0.25)

    ax = fig.add_subplot(grid[0])
    shown = matrix.copy()
    np.fill_diagonal(shown, np.nan)
    image = ax.imshow(shown, cmap=CORR_CMAP, vmin=-1, vmax=1)
    n = matrix.shape[0]
    ax.set_title(f"Correlation matrix\n({n} × {n} brain regions)", fontsize=11, color=TEXT)
    ax.set_xticks([])
    ax.set_yticks([])
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, 0, 1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=9)

    for i, (name, mask, color) in enumerate(split_masks(matrix, thresholds)):
        ax = fig.add_subplot(grid[i + 1])
        ax.imshow(mask, cmap=ListedColormap(["#f7f7f7", color]), vmin=0, vmax=1)
        edges = int(mask.sum())
        ax.set_title(f"{name}\n{edges} edges", fontsize=11, color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#dddddd")

    subject = filenames[index].replace(".mat", "").replace("FC_", "")
    diagnosis = "AD" if labels[index] == 1 else "NC"
    fig.suptitle(f"One subject ({subject}, {diagnosis}) split into four graphs  "
                 f"(strong: r > {thresholds['positive']:.3f} or r < {thresholds['negative']:.3f})",
                 fontsize=12, color=TEXT, x=0.01, ha="left")
    fig.savefig(FIGURES_DIR / "fig_example.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# figure 4: method diagram
def box(ax, x, y, w, h, text, face="#ffffff", edge="#bbbbbb", size=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, linewidth=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            color=TEXT, fontweight="bold" if bold else "normal")


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                 color=TEXT_LIGHT, linewidth=1.3))


def figure_method(matrices):
    thresholds = compute_thresholds(matrices)
    matrix = matrices[0]

    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    inset = ax.inset_axes([0.2, 1.4, 2.0, 2.0], transform=ax.transData)
    shown = matrix.copy()
    np.fill_diagonal(shown, np.nan)
    inset.imshow(shown, cmap=CORR_CMAP, vmin=-1, vmax=1)
    inset.set_xticks([])
    inset.set_yticks([])
    ax.text(1.2, 3.75, f"1. Brain connectivity\n(correlations between\n{matrix.shape[0]} regions)",
            ha="center", va="bottom", fontsize=11, color=TEXT)

    ax.text(4.3, 4.75, "2. Split edges by\nsign and strength", ha="center",
            fontsize=11, color=TEXT, va="bottom")
    for i, (name, mask, color) in enumerate(split_masks(matrix, thresholds)):
        y = 3.75 - i * 1.05
        mini = ax.inset_axes([3.1, y, 0.8, 0.8], transform=ax.transData)
        mini.imshow(mask, cmap=ListedColormap(["#f7f7f7", color]), vmin=0, vmax=1)
        mini.set_xticks([])
        mini.set_yticks([])
        ax.text(4.05, y + 0.4, name, va="center", fontsize=10.5, color=TEXT)
        arrow(ax, (2.3, 2.4), (3.05, y + 0.4))

        box(ax, 6.55, y + 0.12, 2.0, 0.56, "GIN / GCN encoder", size=10)
        arrow(ax, (5.75, y + 0.4), (6.5, y + 0.4))
        arrow(ax, (8.6, y + 0.4), (9.25, 2.4))

    ax.text(7.55, 4.75, "3. One GNN branch\nper graph", ha="center", fontsize=11,
            color=TEXT, va="bottom")

    ax.text(10.95, 3.15, "4. Combine and classify", ha="center", fontsize=11,
            color=TEXT)
    box(ax, 9.3, 1.9, 1.6, 1.0, "Join the\n4 summaries", size=10.5)
    arrow(ax, (10.95, 2.4), (11.55, 2.4))
    box(ax, 11.6, 1.9, 1.9, 1.0, "AD or NC?", face="#eef5fd", edge=GIN_COLOR,
        size=12, bold=True)

    ax.text(0.05, 0.15, "Baselines use the same pipeline with 1 graph (all edges) "
            "or 2 graphs (positive / negative).", fontsize=10, color=TEXT_LIGHT)

    fig.savefig(FIGURES_DIR / "fig_method.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# main results table
def results_table():
    rows = []
    for encoder in ["gin", "gcn"]:
        for graph, label in zip(GRAPH_TYPES, ["Regular", "Two graphs", "Four graphs"]):
            r = load_result(graph, encoder, "median")
            if r:
                rows.append((encoder.upper(), label, "median", r))
        r = load_result("four_graphs", encoder, "fixed")
        if r:
            rows.append((encoder.upper(), "Four graphs", "fixed 0.5", r))

    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    lines = ["| Encoder | Graphs | Cutoff | Accuracy | Precision | Recall | F1 | AUC |",
             "|---|---|---|---|---|---|---|---|"]
    for encoder, graph, cutoff, r in rows:
        cells = [f"{r[m]['mean']:.3f} ± {r[m]['std']:.3f}" for m in metrics]
        lines.append(f"| {encoder} | {graph} | {cutoff} | " + " | ".join(cells) + " |")

    (FIGURES_DIR / "results_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# figure 5: robustness across settings (GIN)
SETTINGS = [
    ("Default\n(2 layers)", ""),
    ("1 layer", "_layers1"),
    ("3 layers", "_layers3"),
    ("Shared\nencoder", "_shared"),
    ("Full connection\nprofile", "_profile"),
    ("Split connection\nprofile", "_split_profile"),
    ("Contrastive\npretraining", "_pretrain_epochs50"),
    ("Pretraining\n+ MCI data", "_pretrain_epochs50_mci"),
]
GRAPH_COLORS = ["#9c9c9c", "#84b9f3", GIN_COLOR]


def figure_settings():
    fig, ax = plt.subplots(figsize=(14, 4.8))
    x = np.arange(len(SETTINGS))
    width = 0.26
    for g, (graph, label, color) in enumerate(zip(
            GRAPH_TYPES, ["Regular", "Two graphs", "Four graphs"], GRAPH_COLORS)):
        means, stds, xs = [], [], []
        for i, (_, suffix) in enumerate(SETTINGS):
            r = load_result(graph, "gin", "median", suffix)
            # shared encoder is identical to the plain model for a single graph
            if r is None and graph == "regular" and suffix == "_shared":
                r = load_result(graph, "gin", "median")
            if r:
                means.append(r["accuracy"]["mean"])
                stds.append(r["accuracy"]["std"])
                xs.append(i + (g - 1) * (width + 0.01))
        if means:
            ax.bar(xs, means, width, yerr=stds, color=color, label=label, capsize=3,
                   error_kw={"ecolor": TEXT_LIGHT, "elinewidth": 1})
    ax.axhline(0.5, color=TEXT_LIGHT, linestyle="--", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in SETTINGS], color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_yticklabels([f"{int(t * 100)}%" for t in np.arange(0, 1.01, 0.2)])
    ax.set_ylabel("Test accuracy (GIN)")
    ax.set_title("Does splitting still help under other settings?", loc="left",
                 color=TEXT, fontsize=13, pad=12)
    ax.legend(frameon=False, loc="upper left", ncol=3)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_settings.png", dpi=300)
    plt.close(fig)


# table of every saved run
def all_results_table():
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    lines = ["| Run | Accuracy | Precision | Recall | F1 | AUC |",
             "|---|---|---|---|---|---|"]
    for path in sorted(RESULTS_DIR.glob("*.json")):
        with open(path) as file:
            r = json.load(file)["summary"]
        cells = [f"{r[m]['mean']:.3f} ± {r[m]['std']:.3f}" for m in metrics]
        lines.append(f"| {path.stem} | " + " | ".join(cells) + " |")
    (FIGURES_DIR / "all_results_table.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(FIGURES_DIR),
                        help="folder to save the figures in")
    args = parser.parse_args()

    FIGURES_DIR = Path(args.out).expanduser()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    matrices, labels, filenames = load_dataset()

    print("Making figures...")
    figure_results()
    figure_cutoff(matrices, labels)
    figure_example(matrices, labels, filenames)
    figure_method(matrices)
    figure_settings()
    results_table()
    all_results_table()
    print(f"\nSaved to {FIGURES_DIR.resolve()}")
