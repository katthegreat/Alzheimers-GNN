import subprocess
import sys
from pathlib import Path

TRAIN = Path(__file__).resolve().parent / "train.py"

EXPERIMENTS = {
    "main": [
        ["--representation", "regular", "--encoder", "gin"],
        ["--representation", "two_graphs", "--encoder", "gin"],
        ["--representation", "four_graphs", "--encoder", "gin"],
        ["--representation", "regular", "--encoder", "gcn"],
        ["--representation", "two_graphs", "--encoder", "gcn"],
        ["--representation", "four_graphs", "--encoder", "gcn"],
    ],
    "cutoff": [
        ["--representation", "four_graphs", "--encoder", "gin", "--cutoff", "fixed"],
        ["--representation", "four_graphs", "--encoder", "gcn", "--cutoff", "fixed"],
    ],
    # regular models sized to match the four-graph models' parameter count
    "size": [
        ["--representation", "regular", "--encoder", "gin", "--hidden", "76"],
        ["--representation", "regular", "--encoder", "gcn", "--hidden", "88"],
    ],
    "depth": [
        ["--representation", r, "--encoder", "gin", "--layers", l]
        for l in ["1", "3"]
        for r in ["regular", "two_graphs", "four_graphs"]
    ],
    "features": [
        ["--representation", r, "--encoder", e, "--node_features", "profile"]
        for e in ["gin", "gcn"]
        for r in ["regular", "two_graphs", "four_graphs"]
    ],
    "pretrain": [
        ["--representation", r, "--encoder", "gin", "--pretrain_epochs", "50"]
        for r in ["regular", "two_graphs", "four_graphs"]
    ],
    # regular is left out: with one graph, shared and separate are identical
    "shared": [
        ["--representation", r, "--encoder", e, "--shared_encoder"]
        for e in ["gin", "gcn"]
        for r in ["two_graphs", "four_graphs"]
    ],
    "split_features": [
        ["--representation", r, "--encoder", e, "--node_features", "split_profile"]
        for e in ["gin", "gcn"]
        for r in ["regular", "two_graphs", "four_graphs"]
    ],
    "pretrain_mci": [
        ["--representation", r, "--encoder", "gin", "--pretrain_epochs", "50",
         "--pretrain_with_mci"]
        for r in ["two_graphs", "four_graphs"]
    ],
    "repeats10": [
        ["--representation", r, "--encoder", e, "--repeats", "10"]
        for e in ["gin", "gcn"]
        for r in ["regular", "two_graphs", "four_graphs"]
    ],
}


# anything after "--" is passed to every run, e.g. a different dataset:
# python src/experiments.py main -- --data_dir my_data --labels my_data/labels.csv
argv = sys.argv[1:]
extra = argv[argv.index("--") + 1:] if "--" in argv else []
groups = (argv[:argv.index("--")] if "--" in argv else argv) or list(EXPERIMENTS)
runs = [args for group in groups for args in EXPERIMENTS[group]]

for number, args in enumerate(runs, start=1):
    print(f"\n Experiment {number} of {len(runs)}: {' '.join(args)}")
    subprocess.run([sys.executable, str(TRAIN), *args, *extra], check=True)

print("\nAll experiments done. Results are in the results folder.")
