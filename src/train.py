import argparse
import random
import time

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from sklearn.model_selection import StratifiedKFold

from load_dataset import load_dataset
from build_graphs import construct_graphs, compute_thresholds, FIXED_THRESHOLDS
from gnn_model import AlzheimerGNN


def set_seed(seed):
    # making the random parts repeatable so we get the same results each run
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_all_graphs(matrices, labels, thresholds, representation):
    # turning every subject's matrix into the graphs for one representation
    return [
        construct_graphs(matrix, int(label), thresholds)[representation]
        for matrix, label in zip(matrices, labels)
    ]


def make_batch(subject_graphs, indices):
    # each subject has 1, 2 or 4 graphs
    # we group graph 1 of every subject together, graph 2 together, and so on
    num_graphs = len(subject_graphs[0])
    return [
        Batch.from_data_list([subject_graphs[i][g] for i in indices])
        for g in range(num_graphs)
    ]


def train_one_fold(train_graphs, train_labels, test_graphs, test_labels, args):
    model = AlzheimerGNN(
        representation=args.representation,
        hidden_dim=args.hidden,
        encoder=args.encoder
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()

    train_y = torch.tensor(train_labels, dtype=torch.long)
    num_train = len(train_graphs)

    # training: we only ever look at the training subjects here
    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(num_train)

        for start in range(0, num_train, args.batch_size):
            idx = order[start:start + args.batch_size]
            graphs = make_batch(train_graphs, idx)

            optimizer.zero_grad()
            loss = loss_fn(model(graphs), train_y[idx])
            loss.backward()
            optimizer.step()

    # testing: the model sees the test subjects only once, at the very end
    model.eval()
    with torch.no_grad():
        graphs = make_batch(test_graphs, range(len(test_graphs)))
        predictions = model(graphs).argmax(dim=1).numpy()

    return float(np.mean(predictions == test_labels))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--representation", default="four_graphs",
                        choices=["regular", "two_graphs", "four_graphs"])
    parser.add_argument("--encoder", default="gin", choices=["gin", "gcn", "gine"])
    parser.add_argument("--cutoff", default="median", choices=["median", "fixed"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--hidden", type=int, default=32)
    args = parser.parse_args()

    matrices, labels, filenames = load_dataset()

    print(f"Representation: {args.representation} | Encoder: {args.encoder} "
          f"| Cutoff: {args.cutoff}")
    print(f"{args.folds}-fold cross validation, repeated {args.repeats} times\n")

    all_accuracies = []
    start_time = time.time()

    for repeat in range(args.repeats):
        set_seed(repeat)

        # stratified means each fold keeps the same 50/50 AD and NC balance
        splitter = StratifiedKFold(
            n_splits=args.folds, shuffle=True, random_state=repeat
        )

        fold_accuracies = []

        for fold, (train_idx, test_idx) in enumerate(splitter.split(matrices, labels)):

            # the cutoffs come from the training subjects only
            # so the test subjects do not leak into how we build the graphs
            if args.cutoff == "median":
                thresholds = compute_thresholds(matrices[train_idx])
            else:
                thresholds = FIXED_THRESHOLDS

            train_graphs = build_all_graphs(
                matrices[train_idx], labels[train_idx], thresholds, args.representation
            )
            test_graphs = build_all_graphs(
                matrices[test_idx], labels[test_idx], thresholds, args.representation
            )

            accuracy = train_one_fold(
                train_graphs, labels[train_idx],
                test_graphs, labels[test_idx],
                args
            )
            fold_accuracies.append(accuracy)

        all_accuracies.extend(fold_accuracies)
        print(f"Repeat {repeat + 1}: fold accuracies "
              f"{[round(a, 2) for a in fold_accuracies]} "
              f"| mean {np.mean(fold_accuracies):.3f}")

    print(f"\nOverall accuracy: {np.mean(all_accuracies):.3f} "
          f"± {np.std(all_accuracies):.3f} "
          f"({len(all_accuracies)} test folds)")
    print(f"Time: {time.time() - start_time:.0f} seconds")


if __name__ == "__main__":
    main()
