# early prototype of the four-graph split on a toy matrix.
# the pipeline now uses build_graphs.py

import numpy as np


def construct_four_graphs(correlation_matrix):
    matrix = np.asarray(correlation_matrix, dtype=float)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Correlation matrix must be square.")
    if not np.isfinite(matrix).all():
        raise ValueError("Matrix contains NaN or infinite values.")
    if not np.allclose(matrix, matrix.T, atol=1e-5):
        raise ValueError("Correlation matrix must be symmetric.")
    if np.any((matrix < -1) | (matrix > 1)):
        raise ValueError("Correlations must be between -1 and 1.")

    num_nodes = matrix.shape[0]
    valid_edges = ~np.eye(num_nodes, dtype=bool)

    masks = {
        "high_positive": matrix > 0.5,
        "low_positive": (matrix > 0) & (matrix <= 0.5),
        "high_negative": matrix < -0.5,
        "low_negative": (matrix >= -0.5) & (matrix < 0),
    }

    graphs = {}
    for graph_name, mask in masks.items():
        source_nodes, target_nodes = np.where(mask & valid_edges)

        graphs[graph_name] = {
            "edge_index": np.vstack((source_nodes, target_nodes)).astype(np.int64),
            # keep the correlation as the edge weight, not just presence
            "edge_weight": matrix[source_nodes, target_nodes].astype(np.float32),
            "num_nodes": num_nodes,
        }

    return graphs


if __name__ == "__main__":
    # toy 5-region matrix, not real data
    example_matrix = np.array([
        [1.0,  0.8,  0.3, -0.7, -0.2],
        [0.8,  1.0, -0.4,  0.6,  0.1],
        [0.3, -0.4,  1.0, -0.8,  0.9],
        [-0.7, 0.6, -0.8,  1.0, -0.3],
        [-0.2, 0.1,  0.9, -0.3,  1.0],
    ])

    graphs = construct_four_graphs(example_matrix)

    print("Number of brain ROIs:", example_matrix.shape[0])
    for name, graph in graphs.items():
        print(f"\nGraph: {name}")
        print("Number of directed edges:", graph["edge_index"].shape[1])
        print("Edge indices:")
        print(graph["edge_index"])
        print("Edge weights:")
        print(graph["edge_weight"])
