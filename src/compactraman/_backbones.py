"""Frozen predictors and the full-context checks used in the experiments."""

import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

_ENSEMBLE_SIZE = 8


def resolve_checkpoint(backbone, n_classes, model_path, device):
    """Check resources before fitting a potentially large projection."""
    import torch

    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cuda' or 'cpu'.")
    if backbone not in ("tabpfn3", "tabicl"):
        raise ValueError("backbone must be 'tabpfn3' or 'tabicl'.")
    if backbone == "tabpfn3" and n_classes > 36:
        raise ValueError(
            "The four-model TabPFN ECOC protocol supports at most 36 classes."
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Use device='cpu' explicitly for a small CPU run."
        )
    from .checkpoints import checkpoint_path

    kind = "classifier" if n_classes else "regressor"
    return checkpoint_path(backbone, kind, model_path)


@contextmanager
def _seeded_fit(seed, device):
    """Reproduce the study seeds without changing the caller's RNG streams."""
    import torch

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        devices = list(range(torch.cuda.device_count())) if device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed_all(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _fit_tabpfn(model, X, y):
    from tabpfn.architectures.tabpfn_v3 import TabPFNV3Config

    # ECOC fits clones at prediction time, possibly after deserialization.
    if not Path(model.model_path).is_file():
        raise FileNotFoundError(f"TabPFN checkpoint unavailable at {model.model_path}.")
    model.fit(X, y)
    if model.inference_config_.SUBSAMPLE_SAMPLES is not None:
        raise RuntimeError("TabPFN enabled sample subsampling.")
    if model.n_estimators_ != _ENSEMBLE_SIZE:
        raise RuntimeError(
            f"TabPFN used {model.n_estimators_} estimators, expected {_ENSEMBLE_SIZE}."
        )
    if not all(isinstance(config, TabPFNV3Config) for config in model.configs_):
        raise ValueError("The supplied checkpoint is not a TabPFN-3 model.")
    return model


class _FullContextClassifier(ClassifierMixin, BaseEstimator):
    """Check every clone fitted by the ECOC wrapper during prediction."""

    def __init__(self, estimator, n_rows):
        self.estimator = estimator
        self.n_rows = n_rows

    def fit(self, X, y):
        if len(X) != self.n_rows:
            raise RuntimeError("ECOC reduced the training context.")
        self.estimator_ = _fit_tabpfn(self.estimator, X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def _tabpfn(X, y, n_classes, path, device, seed):
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion

    cls = TabPFNClassifier if n_classes else TabPFNRegressor
    base = cls.create_default_for_version(
        ModelVersion("v3"),
        model_path=path,
        device=device,
        random_state=seed,
        n_estimators=_ENSEMBLE_SIZE,
        ignore_pretraining_limits=True,
        fit_mode="low_memory",
        memory_saving_mode=True,
        n_preprocessing_jobs=1,
        show_progress_bar=False,
        inference_config={"SUBSAMPLE_SAMPLES": None},
    )
    if n_classes <= 10:
        return _fit_tabpfn(base, X, y)

    from tabpfn_extensions.many_class import ManyClassClassifier

    return ManyClassClassifier(
        estimator=_FullContextClassifier(base, len(X)),
        alphabet_size=10,
        n_estimators=4,
        random_state=seed,
    ).fit(X, y)


def _tabicl(X, y, n_classes, path, name, device, seed):
    try:
        from tabicl import TabICLClassifier, TabICLRegressor
    except ModuleNotFoundError as exc:
        if exc.name != "tabicl":
            raise
        raise ImportError(
            "TabICLv2 requires the tabicl extra. From the repository, run "
            'python -m pip install ".[tabicl]".'
        ) from exc

    cls = TabICLClassifier if n_classes else TabICLRegressor
    options = {}
    if n_classes:
        options.update(
            norm_methods=None,
            feat_shuffle_method="latin",
            class_shuffle_method="shift",
            outlier_threshold=4.0,
            softmax_temperature=0.9,
            average_logits=True,
            support_many_classes=True,
        )
    model = cls(
        n_estimators=_ENSEMBLE_SIZE,
        batch_size=1,
        kv_cache=False,
        model_path=path,
        allow_auto_download=False,
        checkpoint_version=name,
        device=device,
        offload_mode="auto",
        random_state=seed,
        verbose=False,
        **options,
    ).fit(X, y)
    generator = model.ensemble_generator_
    if not (len(generator.X_) == len(generator.y_) == model.n_samples_in_ == len(X)):
        raise RuntimeError("TabICL reduced the training context.")
    effective = sum(map(len, generator.ensemble_configs_.values()))
    if effective != _ENSEMBLE_SIZE:
        raise RuntimeError(
            f"TabICL used {effective} estimators, expected {_ENSEMBLE_SIZE}."
        )
    return model


def fit_backbone(X, y, *, n_classes, backbone, checkpoint, device, seed):
    """Fit the selected frozen model on the complete shuffled context."""
    path, name = checkpoint
    with _seeded_fit(seed, device):
        if backbone == "tabpfn3":
            model = _tabpfn(X, y, n_classes, path, device, seed)
        else:
            model = _tabicl(X, y, n_classes, path, name, device, seed)
    if n_classes and not np.array_equal(model.classes_, np.arange(n_classes)):
        raise RuntimeError("Unexpected class coverage or probability column order.")
    return model
