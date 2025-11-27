import numpy as np
from sklearn.model_selection import train_test_split
import lohi_splitter as lohi


def random_split(
    X,
    y,
    smiles,
    test_size=0.2,
    val_size=0.1,
    random_state=42,
):
    X_train, X_temp, y_train, y_temp, smiles_train, smiles_temp = train_test_split(
        X, y, smiles,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    val_ratio = val_size / (1 - test_size)

    X_val, X_test, y_val, y_test, smiles_val, smiles_test = train_test_split(
        X_temp, y_temp, smiles_temp,
        test_size=1 - val_ratio,
        random_state=random_state,
        shuffle=True,
    )

    return {
        "train": {"X": X_train, "y": y_train, "smiles": smiles_train},
        "val":   {"X": X_val,   "y": y_val,   "smiles": smiles_val},
        "test":  {"X": X_test,  "y": y_test,  "smiles": smiles_test},
    }

def lohi_split(
    smiles,
    X,
    y,
    threshold=0.4,
    min_cluster_size=5,
    max_clusters=50,
    std_threshold=0.60,
    val_size=0.15,
    random_state=42,
):
    smiles_arr = np.array(smiles)
    clusters, train_smiles = lohi.lo_train_test_split(
        smiles=smiles,
        threshold=threshold,
        min_cluster_size=min_cluster_size,
        max_clusters=max_clusters,
        values=y.tolist(),
        std_threshold=std_threshold,
    )

    smile_to_idx: dict[str, list[int]] = {}
    for i, sm in enumerate(smiles_arr):
        smile_to_idx.setdefault(sm, []).append(i)

    test_indices: list[int] = []
    for cluster in clusters:
        for sm in cluster:
            test_indices.extend(smile_to_idx[sm])
    test_indices = np.array(sorted(set(test_indices)), dtype=int)

    train_indices: list[int] = []
    for sm in train_smiles:
        train_indices.extend(smile_to_idx[sm])
    train_indices = np.array(sorted(set(train_indices)), dtype=int)

    X_train_full, y_train_full, smiles_train_full = (
        X[train_indices],
        y[train_indices],
        smiles_arr[train_indices],
    )

    X_test, y_test, smiles_test = (
        X[test_indices],
        y[test_indices],
        smiles_arr[test_indices],
    )

    X_train, X_val, y_train, y_val, smiles_train, smiles_val = train_test_split(
        X_train_full,
        y_train_full,
        smiles_train_full,
        test_size=val_size,
        random_state=random_state,
        shuffle=True,
    )

    return {
        "train": {"X": X_train, "y": y_train, "smiles": smiles_train.tolist()},
        "val":   {"X": X_val,   "y": y_val,   "smiles": smiles_val.tolist()},
        "test":  {"X": X_test,  "y": y_test,  "smiles": smiles_test.tolist()},
    }
