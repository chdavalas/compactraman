# CompactRaman

**CompactRaman** classifies Raman spectra and predicts scalar responses with a
training-only PCA or PLS projection followed by a frozen tabular foundation model.
This is the scikit-learn implementation of
[Davalas et al., *CompactRaman: Efficient and Accurate Raman Prediction with Tabular Foundation Models*](https://arxiv.org/abs/2612.42847v1).

**Built with PriorLabs-TabPFN**

[Credits and citations](#credits-and-citations) · [Third-party notices](THIRD_PARTY_NOTICES.md)

| Estimator | Default projection | Default width | Default backbone |
| --- | --- | ---: | --- |
| `CompactRamanClassifier` | PCA | 96 | TabPFN-3 |
| `CompactRamanRegressor` | PCA | 48 | TabPFN-3 |

## Installation

From the repository root, use Python 3.10 or later with PyTorch for your device.
Choose one command. Installation adds the Python libraries and a checkpoint
setup command. **No model weights or credentials are bundled.**

| Setup | Command |
| --- | --- |
| Main paper configuration with TabPFN-3 | `python -m pip install .` |
| Add TabICLv2 for the quick start | `python -m pip install ".[tabicl]"` |
| All supported backbones | `python -m pip install ".[all]"` |

TabPFN is the base dependency, so `[tabicl]` and `[all]` currently install the
same libraries. Selecting TabICLv2 requires no Prior Labs sign-in.

## Quick start with public weights

Run this example with the `[tabicl]` or `[all]` installation. It downloads the
[public TabICLv2 classifier](https://huggingface.co/jingang/TabICL) if missing,
then classifies synthetic Raman spectra on CPU.

```bash
compactraman-weights tabicl classifier --download
python examples/quickstart.py --backbone tabicl --device cpu
```

For your own data, set `backbone="tabicl"` explicitly.

```python
from compactraman import CompactRamanClassifier

model = CompactRamanClassifier(backbone="tabicl", device="cpu")
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

## Choosing a backbone and obtaining weights

**TabPFN-3** is the default for the main results. The
[pinned TabPFN downloader](https://pypi.org/project/tabpfn/8.0.3/) uses a
Prior Labs account and license acceptance. Run only the command for your task
and follow the browser prompts.

```bash
compactraman-weights tabpfn3 classifier --download
compactraman-weights tabpfn3 regressor --download
```

**TabICLv2** is the alternative evaluated in Section 4.6. To use it for
regression, run `compactraman-weights tabicl regressor --download`.
The same PCA and PLS projections work with either backbone.

Omit `--download` to check the local cache. Both estimators run locally and
require a cached checkpoint or an explicit `model_path`. They never fetch
missing weights or silently change the backbone. CUDA is the paper default.
Use `device="cpu"` explicitly for small CPU examples.

See the [model access guide](docs/model-access.md) for **Prior Labs login,
headless use with `TABPFN_TOKEN`, offline files, cache locations and access errors**.
Keep weights, tokens and fitted models outside the repository.

## Fit and predict

Use a finite matrix `X` of shape `(n_spectra, n_channels)` and a one-dimensional
target `y`. Keep the channel positions and their order fixed. Split your rows
before calling `fit`. Every row passed to `fit` enters the model context.

```python
from compactraman import CompactRamanClassifier, CompactRamanRegressor

classifier = CompactRamanClassifier()
classifier.fit(X_train, labels_train)
labels = classifier.predict(X_test)
probabilities = classifier.predict_proba(X_test)  # columns follow classifier.classes_

regressor = CompactRamanRegressor(method="pls", n_components=48)
regressor.fit(X_train, concentration_train)
concentration = regressor.predict(X_test)
```

`CompactRaman` is a short alias for `CompactRamanClassifier`. Choose the regressor
explicitly for numeric responses, including integer concentrations. Fit one
estimator per regression target.

### Parameters and fitted attributes

| Parameter | Meaning |
| --- | --- |
| `method` | `"pca"` (default) or `"pls"`. |
| `n_components` | `None` uses the task default. An explicit width must be between 1 and `min(n_train - 1, n_channels)` in every fold. Infeasible widths raise an error. |
| `backbone` | `"tabpfn3"` (default) or `"tabicl"`. |
| `model_path` | Local checkpoint path, or `None` for cache lookup. |
| `device` | `"cuda"` (default) or `"cpu"`. |
| `random_state` | Integer seed, default 42, shared by PCA, the context permutation and the backbone. |

`transform(X)` returns the projected spectra in input order. Inspect
`projection_` for the fitted scikit-learn PCA or PLS object, `n_components_` for
the resolved width and `model_` for the fitted backbone. The classifier returns
the original labels. The regressor returns a vector. The inherited `score` is
accuracy for classification and R² for regression.

### Cross-validation and persistence

Cloning, parameter search and pipelines use the standard scikit-learn API.
Keep projection fitting inside each fold. For example, to choose a PLS width on
the training partition, use

```python
import joblib
from sklearn.model_selection import GridSearchCV
from compactraman import CompactRamanRegressor

search = GridSearchCV(
    CompactRamanRegressor(method="pls"),
    {"n_components": [8, 24, 48]},
    scoring="neg_root_mean_squared_error",
    cv=3,
    n_jobs=1,
)
search.fit(X_train, y_train)
joblib.dump(search.best_estimator_, "raman.joblib")
restored = joblib.load("raman.joblib")
predictions = restored.predict(X_test)
```

Use the same software versions and keep the checkpoint accessible when
reloading, especially for many-class prediction. Fitted objects can contain
training data and model weights. Load only trusted files.

## Reproducing the method

For the study versions, use Python 3.11 and a CUDA build of PyTorch 2.11.0.
Install CompactRaman and the packages pinned in [requirements.txt](requirements.txt)
from the repository root.

```bash
python -m pip install -r requirements.txt ".[all]"
```

If you already have your spectra as arrays, use
`python -m pip install -c requirements.txt ".[all]"` to apply the same pins
without installing the study's `raman-data` dataset loader.

CompactRaman implements the workflow described in Sections 3 and 4 of the
[paper](https://arxiv.org/abs/2612.42847v1).

1. Spectra and regression targets enter as float32. There is no baseline
   correction, channel scaling, interpolation, imputation or row removal.
2. Fit on training data only. PCA is centred, randomized, unwhitened and uses
   seven power iterations. PLS uses `scale=False`, `max_iter=500` and
   `tol=1e-6`. Its response is a float64 one-hot matrix for classification
   or a single float64 column for regression.
3. Apply the fitted projection separately to training and query spectra.
   Cast scores to float32. For PLS the backbone receives the latent scores.
   Shuffle only the training scores and their labels together with
   `np.random.default_rng(seed).permutation(n_train)`.
4. Keep the full context and require eight effective estimators. TabPFN-3 uses
   low-memory inference with sample subsampling disabled. For 11–36 classes it
   uses four error-correcting output-code submodels with an alphabet of ten
   and eight estimators each. Larger class counts fall outside that protocol.
   TabICLv2 uses its native many-class support, batch size one and no KV cache.

### Study splits and metrics

[examples/paper_protocol.py](examples/paper_protocol.py) evaluates one target
at a fixed width. Save the original, unsplit rows with
`np.savez("target.npz", X=X, y=y)`. Use numeric or fixed-width string labels.
Run the command that matches the target.

```bash
python examples/paper_protocol.py target.npz --task classification --method pca
python examples/paper_protocol.py target.npz --task regression --method pls
```

The example uses `torch.randperm` with seeds 42, 43 and 44, holding out
`floor(0.2 * n_spectra)` rows per repeat. It reports per-split accuracy and
macro-F1 or RMSE and MAE, plus means and sample standard deviations. Study
widths were 8, 24, 48, 96, 184 and 368 where feasible. For direct comparison,
use the same row order, targets, checkpoints, package versions and device.

The catalogue encoded labels in order of first appearance **before** splitting.
The example reproduces this step. For ordinary scikit-learn use the estimator
encodes the sorted classes found in `fit`, so string labels work directly.
For exact replay of staged data, pass the original integer codes.

The study split individual spectra. If several spectra come from the same
sample, use group-aware validation to estimate performance on unseen samples.
The example covers both CompactRaman variants. The full dataset catalogue,
comparison methods and timing harness are outside the scope of this package.

## Tests

```bash
python -m pip install -e ".[test,tabicl]"
python -m pytest -q
```

Tests use small randomly initialized models and synthetic spectra, so they
require no pretrained checkpoints. Pytest skips the optional comparison tests
when the reference implementation is unavailable. Reproducing the paper's
reported scores requires the original datasets and pretrained checkpoints.

## Credits and citations

The CompactRaman paper studies how a single projection fitted on the training
spectra works with a frozen tabular predictor. It compares predictive accuracy,
runtime and peak GPU memory across 63 targets from 31 Raman datasets. This
package implements that workflow using the methods and software credited below.

Please cite the CompactRaman paper, scikit-learn, the projection you used and
the relevant backbone papers. For TabICLv2, the authors request both papers.

| Component | Role in CompactRaman | References |
| --- | --- | --- |
| Principal component analysis (PCA) | Unsupervised projection of spectra | [Jolliffe & Cadima (2016), review](https://doi.org/10.1098/rsta.2015.0202) |
| Partial least squares (PLS) | Projection learned from spectra and training labels or responses | [Wold, Sjöström & Eriksson (2001)](https://doi.org/10.1016/S0169-7439(01)00155-1) |
| scikit-learn | `PCA`, `PLSRegression` and the estimator API | [Pedregosa et al. (2011)](https://www.jmlr.org/papers/v12/pedregosa11a.html) |
| TabPFN and TabPFN-3 | Frozen predictor for the main experiments | [Hollmann et al. (2023)](https://arxiv.org/abs/2207.01848), [Hollmann et al. (2025)](https://doi.org/10.1038/s41586-024-08328-6) and [Grinsztajn et al. (2026)](https://arxiv.org/abs/2605.13986) |
| TabPFN Extensions | Error-correcting output codes for 11–36 classes with TabPFN-3 | [Prior Labs (2026), version 0.4.2](https://github.com/PriorLabs/tabpfn-extensions) |
| TabICL and TabICLv2 | Frozen predictor for the comparison in Section 4.6 | [Qu et al. (2025)](https://proceedings.mlr.press/v267/qu25d.html) and [Qu et al. (2026)](https://proceedings.mlr.press/v306/qu26a.html) |

[CITATION.cff](CITATION.cff) identifies the paper as the preferred citation for
this software. [references.bib](references.bib) contains all the entries above
and the following BibTeX for CompactRaman.

```bibtex
@misc{davalas2026compactraman,
  title = {{CompactRaman}: Efficient and Accurate Raman Prediction with Tabular Foundation Models},
  author = {Davalas, Charalampos and Levantinos, Georgios and Dimitriou, Anastasios and
            Papanikolaou, Nikolaos and Papadopoulos, Georgios Th. and Michail, Dimitrios},
  year = {2026},
  eprint = {2612.42847},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url = {https://arxiv.org/abs/2612.42847v1}
}
```

## License

The [MIT license](LICENSE) covers CompactRaman's own code. Dependencies and
pretrained weights retain their own licenses. The [third-party notices](THIRD_PARTY_NOTICES.md)
include the pinned software licenses and explain the attribution requirements.

Review the [TabPFN-3 model license](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE)
before downloading weights. Its grant covers specified non-commercial,
non-production uses. The [TabICL model card](https://huggingface.co/jingang/TabICL)
lists the public TabICLv2 weights under BSD-3-Clause.
