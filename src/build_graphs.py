import numpy as np
import torch
from torch_geometric.data import Data

from load_dataset import load_dataset


# original cutoff from the proposal, kept for comparison
FIXED_THRESHOLDS = {"positive": 0.5, "negative": -0.5}

NODE_FEATURE_TYPES = ["identity", "profile", "split_profile"]


def compute_thresholds(matrices):
    # median of positive and of negative correlations across all subjects given.
    # only call this on training subjects so test data doesn't leak in
    upper = np.triu_indices(matrices.shape[1], k=1)
    values = np.concatenate([matrix[upper] for matrix in matrices])

    return {
        "positive": float(np.median(values[values > 0])),
        "negative": float(np.median(values[values < 0])),
    }


def make_node_features(matrix, node_features, mask=None):
    # identity: one-hot region id
    # profile: the region's full row of the correlation matrix
    # split_profile: only the part of that row belonging to this graph
    if node_features == "identity":
        return torch.eye(matrix.shape[0], dtype=torch.float32)
    if node_features == "profile":
        return torch.tensor(matrix, dtype=torch.float32)
    if node_features == "split_profile":
        return torch.tensor(np.where(mask, matrix, 0.0), dtype=torch.float32)
    raise ValueError(f"Unknown node features {node_features}")


def make_graph(matrix, mask, label, node_features="identity"):
    matrix = matrix.copy()
    mask = mask.copy()
    np.fill_diagonal(mask, False)

    # take each pair once, then add both directions
    source, target = np.where(np.triu(mask, k=1))
    edges = np.concatenate(
        [np.stack([source, target]), np.stack([target, source])], axis=1
    )
    weights = np.concatenate([matrix[source, target], matrix[source, target]])

    return Data(
        x=make_node_features(matrix, node_features, mask),
        edge_index=torch.tensor(edges, dtype=torch.long),
        edge_weight=torch.tensor(weights, dtype=torch.float32),
        y=torch.tensor([label], dtype=torch.long),
    )


def construct_graphs(matrix, label, thresholds=None, node_features="identity"):
    if thresholds is None:
        thresholds = FIXED_THRESHOLDS

    pos_cut = thresholds["positive"]
    neg_cut = thresholds["negative"]

    def graph(mask):
        return make_graph(matrix, mask, label, node_features)

    return {
        "regular": [graph(matrix != 0)],
        "two_graphs": [graph(matrix > 0), graph(matrix < 0)],
        "four_graphs": [
            graph(matrix > pos_cut),
            graph((matrix > 0) & (matrix <= pos_cut)),
            graph(matrix < neg_cut),
            graph((matrix < 0) & (matrix >= neg_cut)),
        ],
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
            print("Graph", i + 1, "| Nodes:", graph.num_nodes,
                  "| Directed edges:", graph.num_edges)
