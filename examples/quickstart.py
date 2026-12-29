"""Classify synthetic spectra with a locally cached classifier checkpoint."""

import argparse

import numpy as np
from sklearn.model_selection import train_test_split

from compactraman import CompactRamanClassifier


def synthetic_spectra():
    rng = np.random.default_rng(42)
    axis = np.linspace(300, 1700, 128)
    centres = np.array([765, 980, 1275])[:, None]
    peaks = np.exp(-0.5 * ((axis - centres) / 18) ** 2)
    labels = np.repeat(["A", "B", "C"], 50)
    amplitudes = rng.uniform(0, 0.5, (150, 3)) + np.repeat(np.eye(3), 50, axis=0)
    spectra = amplitudes @ peaks + rng.normal(0.1, 0.07, (150, 128))
    return spectra, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=["tabpfn3", "tabicl"], default="tabpfn3")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--model-path", help="Path to a local classifier checkpoint")
    args = parser.parse_args()
    X, y = synthetic_spectra()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = CompactRamanClassifier(
        backbone=args.backbone, device=args.device, model_path=args.model_path
    )
    model.fit(X_train, y_train)
    print("Projected shape", model.transform(X_test).shape)
    print("First five predictions", model.predict(X_test[:5]))
    print("Synthetic test accuracy", model.score(X_test, y_test))


if __name__ == "__main__":
    main()
