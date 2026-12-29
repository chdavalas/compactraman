"""Training-only linear projections followed by a frozen tabular model."""

from numbers import Integral

import numpy as np
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    RegressorMixin,
    TransformerMixin,
    is_classifier,
)
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, check_scalar, validate_data

from ._backbones import fit_backbone, resolve_checkpoint


def _fit_projection(X, y, method, width, n_classes, seed):
    if method == "pca":
        return PCA(
            n_components=width,
            svd_solver="randomized",
            iterated_power=7,
            random_state=seed,
            whiten=False,
        ).fit(X)

    # PLS-DA uses all class indicators, including both columns for binary data.
    response = (
        np.eye(n_classes, dtype=np.float64)[y]
        if n_classes
        else y.astype(np.float64).reshape(-1, 1)
    )
    return PLSRegression(n_components=width, scale=False, max_iter=500, tol=1e-6).fit(
        X, response
    )


def _scores(projection, X):
    # In particular, randomized PCA.fit_transform can differ from fit + transform.
    Z = np.asarray(projection.transform(X), dtype=np.float32)
    if Z.shape != (len(X), projection.n_components) or not np.isfinite(Z).all():
        raise ValueError("Invalid shape or non-finite values in projected spectra.")
    return Z


class _CompactRamanBase(TransformerMixin, BaseEstimator):
    def __init__(
        self,
        *,
        method="pca",
        n_components=None,
        backbone="tabpfn3",
        model_path=None,
        device="cuda",
        random_state=42,
    ):
        self.method = method
        self.n_components = n_components
        self.backbone = backbone
        self.model_path = model_path
        self.device = device
        self.random_state = random_state

    def __sklearn_is_fitted__(self):
        return hasattr(self, "model_")

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags.preserves_dtype = ["float32"]
        return tags

    def fit(self, X, y):
        """Fit on all supplied training rows, with one label or response per row.

        X is a finite, dense matrix of shape (n_spectra, n_channels).
        Split the data before calling fit. No internal holdout is taken.
        """
        for attr in ("model_", "projection_", "classes_", "n_components_"):
            self.__dict__.pop(attr, None)

        classification = is_classifier(self)
        X, y = validate_data(
            self,
            X,
            y,
            dtype=np.float32,
            order="C",
            ensure_min_samples=2,
            y_numeric=not classification,
        )
        if self.method not in ("pca", "pls"):
            raise ValueError("method must be 'pca' or 'pls'.")
        seed = check_scalar(
            self.random_state, "random_state", Integral, min_val=0, max_val=2**32 - 1
        )
        width = self.n_components
        if width is None:
            width = 96 if classification else 48
        limit = min(len(X) - 1, X.shape[1])
        check_scalar(width, "n_components", Integral, min_val=1, max_val=limit)

        n_classes = 0
        if classification:
            check_classification_targets(y)
            classes, y = np.unique(y, return_inverse=True)
            y = y.astype(np.int64, copy=False)
            n_classes = len(classes)
            if n_classes < 2:
                raise ValueError("Classification requires at least two classes.")
        else:
            y = y.astype(np.float32, copy=False)
            if not np.isfinite(y).all():
                raise ValueError("Regression targets must be finite float32 values.")

        checkpoint = resolve_checkpoint(
            self.backbone, n_classes, self.model_path, self.device
        )
        projection = _fit_projection(
            X, y, self.method, int(width), n_classes, int(seed)
        )
        Z = _scores(projection, X)
        # The study shuffles the context only after fitting the projection.
        order = np.random.default_rng(seed).permutation(len(X))
        model = fit_backbone(
            Z[order],
            y[order],
            n_classes=n_classes,
            backbone=self.backbone,
            checkpoint=checkpoint,
            device=self.device,
            seed=int(seed),
        )
        self.projection_ = projection
        self.n_components_ = int(width)
        if classification:
            self.classes_ = classes
        self.model_ = model
        return self

    def transform(self, X):
        """Return float32 PCA or PLS scores in the supplied row order."""
        check_is_fitted(self)
        X = validate_data(self, X, reset=False, dtype=np.float32, order="C")
        return _scores(self.projection_, X)


class CompactRamanClassifier(ClassifierMixin, _CompactRamanBase):
    """Classify Raman spectra with CompactRaman.

    Parameters
    ----------
    method : {"pca", "pls"}, default="pca"
        Projection fitted on training spectra. PLS uses one-hot labels.
    n_components : int or None, default=None
        Number of projected features. None selects 96 for classification.
    backbone : {"tabpfn3", "tabicl"}, default="tabpfn3"
        Frozen predictor. TabPFN-3 uses four ECOC submodels for 11–36 classes.
    model_path : str or path-like, default=None
        Local classifier checkpoint. None searches the study cache location.
    device : {"cuda", "cpu"}, default="cuda"
        Inference device. The paper used CUDA.
    random_state : int, default=42
        Seed for PCA, training context order and the backbone.

    Attributes
    ----------
    classes_ : ndarray
        Original class labels in probability column order.
    projection_ : PCA or PLSRegression
        Fitted projection used for both training and prediction.
    model_ : estimator
        Fitted backbone receiving projected spectra and integer class codes.
    n_components_ : int
        Number of features passed to the backbone.
    """

    def predict(self, X):
        """Return one original class label per spectrum."""
        Z = self.transform(X)
        codes = np.asarray(self.model_.predict(Z))
        return self.classes_[codes]

    def predict_proba(self, X):
        """Return probabilities with columns ordered as in classes_."""
        Z = self.transform(X)
        return np.asarray(self.model_.predict_proba(Z))


class CompactRamanRegressor(RegressorMixin, _CompactRamanBase):
    """Predict one scalar response per Raman spectrum.

    Parameters are the same as for CompactRamanClassifier, except that
    n_components=None selects 48 features and model_path points to a regressor
    checkpoint. PLS uses the scalar training response, including when y is
    integer-valued. Fit a separate estimator for each response column.

    The fitted projection_, model_ and n_components_ attributes expose the
    projection, backbone and resolved feature width.
    """

    def predict(self, X):
        """Return a one-dimensional array of predicted responses."""
        Z = self.transform(X)
        prediction = np.asarray(self.model_.predict(Z)).reshape(-1)
        if len(prediction) != len(Z) or not np.isfinite(prediction).all():
            raise RuntimeError("Invalid regression predictions from the backbone.")
        return prediction
