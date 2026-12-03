import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw" / "MNMI_AD" / "DATA" / "FC"
MATRIX_SUFFIXES = (".mat", ".npy", ".csv", ".txt")


def load_fc_matrix(file_path):
    file_path = Path(file_path)

    if file_path.suffix == ".mat":
        data = loadmat(file_path)
        matrices = [
            value
            for key, value in data.items()
            if not key.startswith("__")
            and isinstance(value, np.ndarray)
            and value.ndim == 2
            and value.shape[0] == value.shape[1]
            and np.issubdtype(value.dtype, np.number)
        ]
        if len(matrices) != 1:
            raise ValueError(
                f"Expected one square matrix in {file_path}, found {len(matrices)}"
            )
        matrix = matrices[0]
    elif file_path.suffix == ".npy":
        matrix = np.load(file_path)
    else:
        matrix = np.loadtxt(file_path, delimiter="," if file_path.suffix == ".csv" else None)

    matrix = np.asarray(matrix, dtype=np.float32)

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Matrix in {file_path} is not square: {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError(f"Invalid values in {file_path}")

    return matrix


def read_labels(labels_file):
    # csv with columns: file,label  (label 1 = patient, 0 = control)
    with open(labels_file, newline="") as file:
        return {row["file"]: int(row["label"]) for row in csv.DictReader(file)}


def load_dataset(data_dir=None, labels_file=None):
    matrices = []
    labels = []
    filenames = []

    if labels_file is None:
        # default: MNMI_AD naming, FC_AD* = 1 and FC_NC* = 0
        folder = Path(data_dir) if data_dir else DATA_DIR
        for file_path in sorted(folder.glob("FC_*.mat")):
            if file_path.name.startswith("FC_AD"):
                label = 1
            elif file_path.name.startswith("FC_NC"):
                label = 0
            else:
                continue
            matrices.append(load_fc_matrix(file_path))
            labels.append(label)
            filenames.append(file_path.name)
    else:
        folder = Path(data_dir) if data_dir else Path(labels_file).parent
        for name, label in sorted(read_labels(labels_file).items()):
            matrices.append(load_fc_matrix(folder / name))
            labels.append(label)
            filenames.append(name)

    if not matrices:
        raise RuntimeError(f"No connectivity matrices found in {folder}")

    sizes = {matrix.shape for matrix in matrices}
    if len(sizes) != 1:
        raise ValueError(f"Matrices have different sizes: {sizes}")

    return (
        np.stack(matrices),
        np.asarray(labels, dtype=np.int64),
        filenames,
    )


if __name__ == "__main__":
    X, y, filenames = load_dataset()

    print("Total subjects:", len(y))
    print("Alzheimer's subjects:", np.sum(y == 1))
    print("Normal control subjects:", np.sum(y == 0))
    print("Dataset shape:", X.shape)
    print("Label shape:", y.shape)
    print("First five files:", filenames[:5])
    print("Minimum correlation:", X.min())
    print("Maximum correlation:", X.max())
