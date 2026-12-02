import numpy as np
from load_dataset import load_dataset
from build_graphs import construct_graphs, compute_thresholds, FIXED_THRESHOLDS

matrices, labels, filenames = load_dataset()


def check_all_subjects(thresholds):
    empty_counts = {
        "regular": 0,
        "positive": 0,
        "negative": 0,
        "high_positive": 0,
        "low_positive": 0,
        "high_negative": 0,
        "low_negative": 0,
    }

    asymmetric = []
    invalid_ranges = []
    edge_mismatches = []

    for matrix, label, filename in zip(matrices, labels, filenames):

        if not np.allclose(matrix, matrix.T, atol=1e-5):
            asymmetric.append(filename)

        if matrix.min() < -1.00001 or matrix.max() > 1.00001:
            invalid_ranges.append(filename)

        graphs = construct_graphs(matrix, int(label), thresholds)

        regular = graphs["regular"][0]
        positive, negative = graphs["two_graphs"]
        high_pos, low_pos, high_neg, low_neg = graphs["four_graphs"]

        all_graphs = {
            "regular": regular,
            "positive": positive,
            "negative": negative,
            "high_positive": high_pos,
            "low_positive": low_pos,
            "high_negative": high_neg,
            "low_negative": low_neg,
        }

        for name, graph in all_graphs.items():
            if graph.num_edges == 0:
                empty_counts[name] += 1

        # every split should partition its parent graph exactly
        if regular.num_edges != positive.num_edges + negative.num_edges:
            edge_mismatches.append(filename)

        if positive.num_edges != high_pos.num_edges + low_pos.num_edges:
            edge_mismatches.append(filename)

        if negative.num_edges != high_neg.num_edges + low_neg.num_edges:
            edge_mismatches.append(filename)

    print("Subjects checked:", len(filenames))
    print("Asymmetric matrices:", len(asymmetric))
    print("Invalid correlation ranges:", len(invalid_ranges))
    print("Edge partition mismatches:", len(set(edge_mismatches)))

    print("\nEmpty graph counts:")
    for name, count in empty_counts.items():
        print(f"{name}: {count}")


print("Fixed cutoff (|r| = 0.5)")
check_all_subjects(FIXED_THRESHOLDS)

median_thresholds = compute_thresholds(matrices)
print("\nMedian cutoffs from the data")
print(f"positive > {median_thresholds['positive']:.3f}, "
      f"negative < {median_thresholds['negative']:.3f}")
check_all_subjects(median_thresholds)

print("\nDataset balance:")
print("AD:", int(np.sum(labels == 1)))
print("NC:", int(np.sum(labels == 0)))
