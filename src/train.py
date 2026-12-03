import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from load_dataset import load_dataset, load_fc_matrix, DATA_DIR, ROOT
from build_graphs import construct_graphs, compute_thresholds, FIXED_THRESHOLDS
from gnn_model import AlzheimerGNN


# AD (label 1) is the positive class
METRICS = ["accuracy", "precision", "recall", "f1", "auc"]
RESULTS_DIR = ROOT / "results"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_all_graphs(matrices, labels, thresholds, representation, node_features):
    return [
        construct_graphs(matrix, int(label), thresholds, node_features)[representation]
        for matrix, label in zip(matrices, labels)
    ]


def make_batch(subject_graphs, indices):
    # one batch per graph type: graph 1 of every subject together, graph 2 together, ...
    num_graphs = len(subject_graphs[0])
    return [
        Batch.from_data_list([subject_graphs[i][g] for i in indices])
        for g in range(num_graphs)
    ]


def augment(graph, drop_edges=0.2, mask_features=0.2):
    new = graph.clone()
    keep = torch.rand(graph.edge_index.size(1)) >= drop_edges
    new.edge_index = graph.edge_index[:, keep]
    new.edge_weight = graph.edge_weight[keep]
    new.x = graph.x * (torch.rand(graph.x.size(1)) >= mask_features).float()
    return new


def make_augmented_batch(subject_graphs, indices):
    num_graphs = len(subject_graphs[0])
    return [
        Batch.from_data_list([augment(subject_graphs[i][g]) for i in indices])
        for g in range(num_graphs)
    ]


def contrastive_loss(z1, z2, temperature=0.5):
    # NT-Xent (GraphCL): each subject's other view is the positive,
    # every other subject in the batch is a negative
    z = nn.functional.normalize(torch.cat([z1, z2]), dim=1)
    similarity = z @ z.t() / temperature
    similarity.fill_diagonal_(float("-inf"))
    n = z1.size(0)
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return nn.functional.cross_entropy(similarity, targets)


def pretrain(model, train_graphs, args):
    embed_dim = args.hidden * model.num_graphs
    projection = nn.Sequential(
        nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim)
    )
    params = list(model.encoders.parameters()) + list(projection.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    model.train()
    for epoch in range(args.pretrain_epochs):
        order = np.random.permutation(len(train_graphs))
        for start in range(0, len(train_graphs), args.batch_size):
            idx = order[start:start + args.batch_size]
            if len(idx) < 2:
                continue
            view1 = make_augmented_batch(train_graphs, idx)
            view2 = make_augmented_batch(train_graphs, idx)

            optimizer.zero_grad()
            loss = contrastive_loss(
                projection(model.embed(view1)), projection(model.embed(view2))
            )
            loss.backward()
            optimizer.step()


def load_mci_matrices():
    # MCI subjects are only used as unlabeled pretraining data
    return np.stack([
        load_fc_matrix(path) for path in sorted(DATA_DIR.glob("FC_MCI*.mat"))
    ])


def train_one_fold(train_graphs, train_labels, test_graphs, test_labels, args,
                   extra_pretrain_graphs=None):
    model = AlzheimerGNN(
        input_dim=train_graphs[0][0].x.size(1),
        representation=args.representation,
        hidden_dim=args.hidden,
        encoder=args.encoder,
        num_layers=args.layers,
        shared_encoder=args.shared_encoder,
    )

    if args.pretrain_epochs > 0:
        pretrain(model, train_graphs + (extra_pretrain_graphs or []), args)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()
    train_y = torch.tensor(train_labels, dtype=torch.long)

    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(len(train_graphs))
        for start in range(0, len(train_graphs), args.batch_size):
            idx = order[start:start + args.batch_size]
            graphs = make_batch(train_graphs, idx)

            optimizer.zero_grad()
            loss = loss_fn(model(graphs), train_y[idx])
            loss.backward()
            optimizer.step()

    # fixed number of epochs and a single evaluation, so the test fold
    # is never used to pick a model
    model.eval()
    with torch.no_grad():
        scores = model(make_batch(test_graphs, range(len(test_graphs))))

    ad_probability = torch.softmax(scores, dim=1)[:, 1].numpy()
    predictions = scores.argmax(dim=1).numpy()

    fold_scores = {
        "accuracy": accuracy_score(test_labels, predictions),
        "precision": precision_score(test_labels, predictions, zero_division=0),
        "recall": recall_score(test_labels, predictions, zero_division=0),
        "f1": f1_score(test_labels, predictions, zero_division=0),
        "auc": roc_auc_score(test_labels, ad_probability),
    }
    per_subject = {
        "ad_probability": ad_probability.tolist(),
        "prediction": predictions.tolist(),
    }
    return fold_scores, per_subject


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
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--node_features", default="identity",
                        choices=["identity", "profile", "split_profile"])
    parser.add_argument("--pretrain_epochs", type=int, default=0,
                        help="contrastive pretraining epochs (0 = none)")
    parser.add_argument("--pretrain_with_mci", action="store_true",
                        help="add the MCI subjects to the pretraining data")
    parser.add_argument("--shared_encoder", action="store_true",
                        help="one gnn branch shared by all graphs")
    parser.add_argument("--data_dir", default=None,
                        help="folder with the connectivity matrices (default: MNMI_AD)")
    parser.add_argument("--labels", default=None,
                        help="csv with columns file,label for another dataset")
    args = parser.parse_args()

    if args.pretrain_with_mci and args.labels:
        parser.error("--pretrain_with_mci only works with the MNMI_AD data")

    matrices, labels, filenames = load_dataset(args.data_dir, args.labels)
    mci_matrices = load_mci_matrices() if args.pretrain_with_mci else None

    print(f"Representation: {args.representation} | Encoder: {args.encoder} "
          f"| Cutoff: {args.cutoff} | Layers: {args.layers} | Hidden: {args.hidden} "
          f"| Node features: {args.node_features} "
          f"| Pretraining epochs: {args.pretrain_epochs} "
          f"| MCI in pretraining: {args.pretrain_with_mci} "
          f"| Shared encoder: {args.shared_encoder}")
    print(f"{args.folds}-fold cross validation, repeated {args.repeats} times\n")

    all_folds = []
    all_predictions = []
    start_time = time.time()

    for repeat in range(args.repeats):
        set_seed(repeat)
        # same seed per repeat in every experiment, so folds are identical
        # across runs and can be compared pairwise in stats.py
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=repeat)
        fold_accuracies = []

        for fold, (train_idx, test_idx) in enumerate(splitter.split(matrices, labels)):
            # cutoffs come from the training subjects only
            if args.cutoff == "median":
                thresholds = compute_thresholds(matrices[train_idx])
            else:
                thresholds = FIXED_THRESHOLDS

            train_graphs = build_all_graphs(
                matrices[train_idx], labels[train_idx], thresholds,
                args.representation, args.node_features
            )
            test_graphs = build_all_graphs(
                matrices[test_idx], labels[test_idx], thresholds,
                args.representation, args.node_features
            )

            extra_graphs = None
            if mci_matrices is not None:
                extra_graphs = build_all_graphs(
                    mci_matrices, np.zeros(len(mci_matrices)), thresholds,
                    args.representation, args.node_features
                )

            fold_scores, per_subject = train_one_fold(
                train_graphs, labels[train_idx],
                test_graphs, labels[test_idx],
                args, extra_graphs
            )
            fold_accuracies.append(fold_scores["accuracy"])
            all_folds.append(fold_scores)

            for k, i in enumerate(test_idx):
                all_predictions.append({
                    "file": filenames[i],
                    "label": int(labels[i]),
                    "ad_probability": per_subject["ad_probability"][k],
                    "prediction": per_subject["prediction"][k],
                    "repeat": repeat,
                    "fold": fold,
                })

        print(f"Repeat {repeat + 1}: fold accuracies "
              f"{[round(a, 2) for a in fold_accuracies]} "
              f"| mean {np.mean(fold_accuracies):.3f}")

    summary = {
        metric: {
            "mean": float(np.mean([f[metric] for f in all_folds])),
            "std": float(np.std([f[metric] for f in all_folds])),
        }
        for metric in METRICS
    }

    print(f"\nResults over {len(all_folds)} test folds:")
    for metric in METRICS:
        print(f"  {metric:9s} {summary[metric]['mean']:.3f} "
              f"± {summary[metric]['std']:.3f}")

    seconds = time.time() - start_time
    print(f"Time: {seconds:.0f} seconds")

    # non-default settings go into the file name so test runs
    # never overwrite the main results
    name = f"{args.representation}_{args.encoder}_{args.cutoff}"
    for setting in ["folds", "repeats", "epochs", "batch_size", "lr",
                    "weight_decay", "hidden", "layers", "node_features",
                    "pretrain_epochs"]:
        value = getattr(args, setting)
        if value != parser.get_default(setting):
            name += f"_{value}" if setting == "node_features" else f"_{setting}{value}"
    if args.pretrain_with_mci:
        name += "_mci"
    if args.shared_encoder:
        name += "_shared"
    if args.labels:
        name = f"{Path(args.labels).stem}_{name}"

    RESULTS_DIR.mkdir(exist_ok=True)
    output = {
        "settings": vars(args),
        "summary": summary,
        "folds": [{k: float(v) for k, v in f.items()} for f in all_folds],
        "predictions": all_predictions,
        "seconds": seconds,
    }
    with open(RESULTS_DIR / f"{name}.json", "w") as file:
        json.dump(output, file, indent=2)
    print(f"Saved to {RESULTS_DIR / name}.json")


if __name__ == "__main__":
    main()
