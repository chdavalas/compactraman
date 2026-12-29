import pickle
import random

import numpy as np
import pandas as pd
import pytest
import torch
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted

from compactraman import CompactRaman, CompactRamanClassifier, CompactRamanRegressor
from compactraman import _backbones


@pytest.mark.parametrize(
    "cls,kind",
    [(CompactRamanClassifier, "classifier"), (CompactRamanRegressor, "regressor")],
)
def test_sklearn_api(checkpoint, cls, kind):
    # API checks use tiny datasets, so request one component in each fold.
    model = cls(n_components=1, model_path=str(checkpoint(kind)), device="cpu")
    check_estimator(model, legacy=False)


@pytest.mark.parametrize("method", ["pca", "pls"])
@pytest.mark.parametrize("classification", [True, False])
def test_scores_and_shuffled_context(
    spectra, tmp_path, monkeypatch, method, classification
):
    # Capture the exact values at the boundary between projection and model.
    context = {}

    def record(X, y, **kwargs):
        context.update(X=X, y=y, **kwargs)
        return object()

    monkeypatch.setattr("compactraman.estimators.fit_backbone", record)
    cls = CompactRamanClassifier if classification else CompactRamanRegressor
    y = np.arange(120) % (3 if classification else 17)
    labels = np.array(["c", "a", "b"])[y] if classification else y
    path = tmp_path / "fixture"
    path.touch()
    model = cls(method=method, model_path=path, device="cpu", random_state=43)
    X = spectra[:120].astype(np.float64)
    before = X.copy()
    assert model.fit(X, labels) is model
    assert_array_equal(X, before)
    width = 96 if classification else 48
    assert model.n_components_ == width
    assert model.n_features_in_ == X.shape[1]
    y = (
        np.unique(labels, return_inverse=True)[1]
        if classification
        else y.astype(np.float32)
    )
    if method == "pca":
        expected = PCA(
            n_components=width,
            svd_solver="randomized",
            iterated_power=7,
            random_state=43,
            whiten=False,
        ).fit(spectra[:120])
    else:
        response = np.eye(3)[y] if classification else y.astype(np.float64)[:, None]
        expected = PLSRegression(
            n_components=width, scale=False, max_iter=500, tol=1e-6
        ).fit(spectra[:120], response)
    order = np.random.default_rng(43).permutation(len(X))
    assert context["X"].dtype == np.float32
    assert context["y"].dtype == y.dtype
    assert_array_equal(
        context["X"], expected.transform(spectra[:120]).astype(np.float32)[order]
    )
    assert_array_equal(context["y"], y[order])
    assert_array_equal(
        model.transform(spectra[120:]),
        expected.transform(spectra[120:]).astype(np.float32),
    )


@pytest.mark.parametrize("backbone", ["tabpfn3", "tabicl"])
@pytest.mark.parametrize("n_classes", [0, 3])
def test_prediction_and_serialization(spectra, checkpoint, n_classes, backbone):
    kind = "classifier" if n_classes else "regressor"
    cls = CompactRamanClassifier if n_classes else CompactRamanRegressor
    y = np.array(["Z", "C", "T"] * 40) if n_classes else spectra[:120, 0]
    model = cls(
        n_components=8,
        backbone=backbone,
        device="cpu",
        model_path=checkpoint(kind, backbone),
    )
    assert is_classifier(model) == bool(n_classes)
    assert is_regressor(model) == (not n_classes)
    model.fit(spectra[:120], y)
    query = spectra[120:]
    pred = model.predict(query)
    assert pred.shape == (30,)
    if n_classes:
        assert_array_equal(model.classes_, ["C", "T", "Z"])
        proba = model.predict_proba(query)
        assert proba.shape == (30, 3)
        assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        assert_array_equal(pred, model.classes_[proba.argmax(axis=1)])
    else:
        assert not hasattr(model, "predict_proba")
        assert np.isfinite(pred).all()
    assert_array_equal(pred, pickle.loads(pickle.dumps(model)).predict(query))
    with pytest.raises(NotFittedError):
        clone(model).predict(query)


def test_ecoc_clones_keep_every_training_row(spectra, checkpoint, monkeypatch):
    sizes = []
    fit = _backbones._fit_tabpfn

    def observe(model, X, y):
        sizes.append(len(y))
        return fit(model, X, y)

    monkeypatch.setattr(_backbones, "_fit_tabpfn", observe)
    model = CompactRaman(
        method="pls", n_components=8, device="cpu", model_path=checkpoint("classifier")
    )
    model.fit(spectra[:120], np.arange(120) % 30)
    assert model.model_.alphabet_size == 10
    proba = model.predict_proba(spectra[120:])
    assert proba.shape == (30, 30)
    assert_allclose(proba.sum(axis=1), 1.0)
    assert sizes == [120] * 4


def test_sklearn_pipeline_and_refit(spectra, checkpoint):
    model = CompactRamanRegressor(device="cpu", model_path=checkpoint("regressor"))
    pipe = make_pipeline(model).set_params(compactramanregressor__n_components=8)
    X = pd.DataFrame(spectra, columns=[f"band{i}" for i in range(128)])
    y = spectra[:, 0]
    assert np.isfinite(cross_val_score(pipe, X, y, cv=3)).all()
    model.fit(X, y)
    assert_array_equal(model.feature_names_in_, X.columns)
    with pytest.raises(ValueError, match="feature names"):
        model.predict(X.iloc[:, ::-1])
    with pytest.raises(ValueError, match="n_components"):
        model.fit(X.iloc[:5], y[:5])
    with pytest.raises(NotFittedError):
        check_is_fitted(model)


@pytest.mark.parametrize("method", ["predict", "transform", "predict_proba"])
def test_unfitted(method, spectra):
    with pytest.raises(NotFittedError):
        getattr(CompactRaman(), method)(spectra)


@pytest.mark.parametrize(
    "params, message",
    [
        ({"n_components": 150}, "n_components"),
        ({"n_components": 0}, "n_components"),
        ({"random_state": -1}, "random_state"),
        ({"method": "raw"}, "method"),
        ({"backbone": "tabpfn"}, "backbone"),
        ({"device": "auto"}, "device"),
    ],
)
def test_invalid_parameters(spectra, params, message):
    with pytest.raises(ValueError, match=message):
        CompactRaman(**params).fit(spectra, np.arange(len(spectra)) % 3)


def test_invalid_data(spectra):
    model = CompactRaman(n_components=8, device="cpu")
    with pytest.raises(ValueError, match="at least two classes"):
        model.fit(spectra, np.zeros(len(spectra)))
    with pytest.raises(ValueError, match="at most 36"):
        model.fit(spectra, np.arange(len(spectra)) % 37)
    with pytest.raises(ValueError, match="n_components"):
        CompactRaman().fit(spectra[:96], np.arange(96) % 2)
    with pytest.raises(ValueError, match="continuous"):
        model.fit(spectra, spectra[:, 0])
    with pytest.raises(ValueError, match="1d"):
        CompactRamanRegressor().fit(spectra, spectra[:, :2])
    spectra[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        model.fit(spectra, np.arange(len(spectra)) % 2)


def test_offline_and_explicit_device(spectra, tmp_path, monkeypatch):
    y = np.arange(len(spectra)) % 2
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        CompactRaman().fit(spectra, y)
    with pytest.raises(FileNotFoundError, match="model_path"):
        CompactRaman(model_path=tmp_path / "missing.ckpt", device="cpu").fit(spectra, y)


def test_fit_restores_random_states(spectra, checkpoint):
    model = CompactRaman(
        n_components=8, device="cpu", model_path=checkpoint("classifier")
    )
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    model.fit(spectra, np.arange(len(spectra)) % 3)
    assert random.getstate() == python_state
    assert_array_equal(np.random.get_state()[1], numpy_state[1])
    assert np.random.get_state()[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)


@pytest.mark.parametrize("violation", ["subsampling", "estimators"])
def test_rejects_changed_tabpfn_budget(spectra, checkpoint, monkeypatch, violation):
    from tabpfn import TabPFNClassifier

    original = TabPFNClassifier.fit

    def altered_fit(self, X, y):
        original(self, X, y)
        if violation == "subsampling":
            self.inference_config_.SUBSAMPLE_SAMPLES = 20
        else:
            self.n_estimators_ = 9
        return self

    monkeypatch.setattr(TabPFNClassifier, "fit", altered_fit)
    model = CompactRaman(
        n_components=8, device="cpu", model_path=checkpoint("classifier")
    )
    with pytest.raises(RuntimeError, match=violation):
        model.fit(spectra, np.arange(len(spectra)) % 3)
