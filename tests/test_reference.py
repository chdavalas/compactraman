"""Optional comparisons against the reference implementation.

Make the reference implementation importable via PYTHONPATH and run Python
with -B. The reference pipeline writes its projection audit files only to
the pytest temporary directory.
"""

import numpy as np
import pytest
import torch
from numpy.testing import assert_array_equal

from compactraman import CompactRamanClassifier, CompactRamanRegressor

pytest.importorskip("raman_pipeline", reason="optional source comparison")
from raman_pipeline.science import backends, common, representations


@pytest.mark.parametrize("method", ["pca", "pls"])
@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize("n_classes", [0, 3])
def test_original_scores(spectra, tmp_path, method, seed, n_classes, checkpoint):
    train, test = common.make_split(len(spectra), seed)
    if n_classes:
        cls, kind, width = CompactRamanClassifier, "classifier", 96
        y = np.arange(len(spectra)) % n_classes
    else:
        cls, kind, width = CompactRamanRegressor, "regressor", 48
        y = spectra[:, 0]
    context, query, _ = representations.represent(
        method, width, spectra, y, None, train, test, tmp_path, seed
    )
    model = cls(
        method=method, random_state=seed, model_path=checkpoint(kind), device="cpu"
    )
    model.fit(spectra[train], y[train])
    assert_array_equal(model.transform(spectra[train]), context)
    assert_array_equal(model.transform(spectra[test]), query)


@pytest.mark.parametrize("method", ["pca", "pls"])
@pytest.mark.parametrize(
    "backend,n_classes",
    [("tabpfn3", 3), ("tabpfn3", 30), ("tabpfn3", 0), ("tabicl", 3), ("tabicl", 0)],
)
def test_original_predictions(
    spectra, tmp_path, monkeypatch, checkpoint, method, backend, n_classes
):
    """Match evaluation.evaluate, changing the reference execution device to CPU."""
    task = "classification" if n_classes else "regression"
    kind = "classifier" if n_classes else "regressor"
    path = checkpoint(kind, backend)
    cfg = dict(
        tabpfn_estimators=8,
        tabicl_estimators=8,
        checkpoints={f"{backend}_{task}": str(path)},
    )
    seed = 42
    train, test = common.make_split(len(spectra), seed)
    y = np.arange(len(spectra)) % n_classes if n_classes else spectra[:, 0]
    context, query, _ = representations.represent(
        method, 8, spectra, y, None, train, test, tmp_path, seed
    )
    order = np.random.default_rng(seed).permutation(len(train))
    factory = backends.Backend(backend, task, cfg)
    if backend == "tabpfn3":
        factory.delegate.config["device"] = "cpu"
    else:
        import tabicl

        name = "TabICLClassifier" if n_classes else "TabICLRegressor"
        original = getattr(tabicl, name)

        def on_cpu(**options):
            options["device"] = "cpu"
            return original(**options)

        monkeypatch.setattr(tabicl, name, on_cpu)
    torch.manual_seed(seed)
    reference = factory(task, seed, n_classes)
    reference.fit(context[order], y[train][order])
    expected = reference.predict(query)
    monkeypatch.undo()

    cls = CompactRamanClassifier if n_classes else CompactRamanRegressor
    model = cls(
        method=method,
        n_components=8,
        backbone=backend,
        model_path=path,
        device="cpu",
        random_state=seed,
    )
    model.fit(spectra[train], y[train])
    assert_array_equal(model.predict(spectra[test]), expected)
    if n_classes:
        assert_array_equal(
            model.predict_proba(spectra[test]), reference.predict_proba(query)
        )
