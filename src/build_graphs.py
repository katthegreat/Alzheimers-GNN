import numpy as np
import torch
from torch_geometric.data import Data

from load_dataset import load_dataset


# the old fixed cutoffs from our proposal (|r| = 0.5)
# we keep these so we can compare against the new data-driven cutoffs
FIXED_THRESHOLDS = {"positive": 0.5, "negative": -0.5}


def compute_thresholds(matrices):
    """
    Finds the cutoffs that split strong and weak connections
    using the data itself instead of a fixed number.

    We look at every connection of every subject we are given
    and take the median of the positive correlations and the
    median of the negative correlations separately.

    Half the positive edges end up "high" and half "low",
    and the same for the negative edges.
    This makes the splitting work for any dataset,
    not just this one.

    When we train with cross validation, this should only be
    called on the training subjects so the test subjects
    do not leak into the cutoffs.
    """
    num_nodes = matrices.shape[1]

    # only use the upper triangle so each connection is counted once
    # and the diagonal (region with itself) is skipped
    upper = np.triu_indices(num_nodes, k=1)
    values = np.concatenate([matrix[upper] for matrix in matrices])

    positive = values[values > 0]
    negative = values[values < 0]

    return {
        "positive": float(np.median(positive)),
        "negative": float(np.median(negative)),
    }


def make_graph(matrix, mask, label):
    matrix = matrix.copy()
    mask = mask.copy()
    np.fill_diagonal(mask, False)

    source, target = np.where(np.triu(mask, k=1))

    edges = np.concatenate(
        [
            np.stack([source, target]),
            np.stack([target, source])
        ],
        axis=1
    )

    weights = np.concatenate(
        [matrix[source, target], matrix[source, target]]
    )

    edge_index = torch.tensor(edges, dtype=torch.long)
    edge_weight = torch.tensor(weights, dtype=torch.float32)

    x = torch.eye(matrix.shape[0], dtype=torch.float32)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=torch.tensor([label], dtype=torch.long)
    )


def construct_graphs(matrix, label, thresholds=None):
    # if no cutoffs are given we fall back to the old fixed 0.5
    if thresholds is None:
        thresholds = FIXED_THRESHOLDS

    pos_cut = thresholds["positive"]
    neg_cut = thresholds["negative"]

    regular = make_graph(
        matrix, matrix != 0, label
    )

    positive = make_graph(
        matrix, matrix > 0, label
    )

    negative = make_graph(
        matrix, matrix < 0, label
    )

    high_positive = make_graph(
        matrix, matrix > pos_cut, label
    )

    low_positive = make_graph(
        matrix, (matrix > 0) & (matrix <= pos_cut), label
    )

    high_negative = make_graph(
        matrix, matrix < neg_cut, label
    )

    low_negative = make_graph(
        matrix, (matrix < 0) & (matrix >= neg_cut), label
    )

    return {
        "regular": [regular],
        "two_graphs": [positive, negative],
        "four_graphs": [
            high_positive,
            low_positive,
            high_negative,
            low_negative
        ]
    }


if __name__ == "__main__":
    matrices, labels, filenames = load_dataset()

    thresholds = compute_thresholds(matrices)

    print("Median cutoffs from the data")
    print(f"High positive: r > {thresholds['positive']:.3f}")
    print(f"High negative: r < {thresholds['negative']:.3f}")

    example = construct_graphs(matrices[0], labels[0], thresholds)

    print("\nSubject:", filenames[0])
    print("Diagnosis:", "AD" if labels[0] == 1 else "NC")

    for representation, graphs in example.items():
        print("\n", representation)

        for i, graph in enumerate(graphs):
            print(
                "Graph", i + 1,
                "| Nodes:", graph.num_nodes,
                "| Directed edges:", graph.num_edges
            )
