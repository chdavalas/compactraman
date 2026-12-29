"""Evaluate one fixed-width CompactRaman variant on one eligible target.

Run with an NPZ containing a dense matrix X and a vector y, in source row order.
The three repeats are spectrum-level splits. This example does not select widths.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone, is_classifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)

from compactraman import CompactRamanClassifier, CompactRamanRegressor


def evaluate(model, X, y):
    """Return one row of predictive metrics per study seed."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(X) or len(X) < 5:
        raise ValueError(
            "Supply at least five spectra and one scalar target per spectrum."
        )
    if is_classifier(model):
        # The catalogue assigns codes in source order before permuting rows.
        y, names = pd.factorize(y, sort=False)
        if (y < 0).any() or len(names) < 2 or np.bincount(y).min() < 3:
            raise ValueError(
                "Need complete labels and at least three spectra per class."
            )
    else:
        y = y.astype(np.float32)
        if not np.isfinite(y).all():
            raise ValueError("Missing or non-finite target.")

    results = []
    for seed in (42, 43, 44):
        generator = torch.Generator().manual_seed(seed)
        rows = torch.randperm(len(X), generator=generator).numpy()
        cut = len(X) - int(0.2 * len(X))
        train, test = rows[:cut], rows[cut:]
        if is_classifier(model) and np.setdiff1d(y[test], y[train]).size:
            raise ValueError(
                f"A class occurs only in the test partition for seed {seed}."
            )

        estimator = clone(model).set_params(random_state=seed)
        estimator.fit(X[train], y[train])
        prediction = estimator.predict(X[test])
        if is_classifier(model):
            metrics = dict(
                accuracy=accuracy_score(y[test], prediction),
                macro_f1=f1_score(
                    y[test], prediction, average="macro", zero_division=0
                ),
            )
        else:
            metrics = dict(
                rmse=np.sqrt(mean_squared_error(y[test], prediction)),
                mae=mean_absolute_error(y[test], prediction),
            )
        results.append(dict(seed=seed, **metrics))
    return pd.DataFrame(results).set_index("seed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="NPZ file containing X and y")
    parser.add_argument(
        "--task", choices=["classification", "regression"], required=True
    )
    parser.add_argument("--method", choices=["pca", "pls"], default="pca")
    parser.add_argument("--n-components", type=int)
    parser.add_argument("--backbone", choices=["tabpfn3", "tabicl"], default="tabpfn3")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--model-path")
    args = parser.parse_args()
    cls = (
        CompactRamanClassifier
        if args.task == "classification"
        else CompactRamanRegressor
    )
    model = cls(
        method=args.method,
        n_components=args.n_components,
        backbone=args.backbone,
        model_path=args.model_path,
        device=args.device,
    )
    with np.load(args.data, allow_pickle=False) as data:
        results = evaluate(model, data["X"], data["y"])
    print(results)
    print(results.agg(["mean", "std"]))


if __name__ == "__main__":
    main()
