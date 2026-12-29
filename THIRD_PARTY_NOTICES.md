# CompactRaman third-party notices

**Built with PriorLabs-TabPFN**

The [MIT license](LICENSE) covers CompactRaman's own code. CompactRaman fits a
PCA or PLS projection on training spectra and passes the scores to a frozen
predictor. The contributors listed below developed the underlying software and
models. Their licenses continue to apply to their work.

The CompactRaman distributions include the notices and license texts below.
The installer resolves the libraries separately. Users obtain checkpoints
directly from the model providers. Neither distribution includes a pretrained
model, a fitted estimator or a dataset.

## Projection and prediction software

These are the license files from the exact Python releases used by the paper.
Consult the files for the full conditions, copyright notices and disclaimers.

| Software and contributors | Use in CompactRaman | License shipped with the release |
| --- | --- | --- |
| [scikit-learn 1.7.2](https://pypi.org/project/scikit-learn/1.7.2/) · The scikit-learn developers | `PCA`, `PLSRegression`, estimator interfaces, validation and metrics | [BSD-3-Clause and accompanying notices](licenses/scikit-learn-1.7.2.txt) |
| [TabPFN 8.0.3](https://pypi.org/project/tabpfn/8.0.3/) · Prior Labs and contributors | TabPFN-3 classifier, regressor and checkpoint access | [Prior Labs License v1.2](licenses/tabpfn-8.0.3.txt) |
| [TabPFN Extensions 0.4.2](https://github.com/PriorLabs/tabpfn-extensions) · Prior Labs GmbH | `ManyClassClassifier` for the TabPFN-3 experiments with 11–36 classes | [Apache-2.0](licenses/tabpfn-extensions-0.4.2.txt) |
| [TabICL 2.2.0](https://github.com/soda-inria/tabicl) · Soda team at Inria | TabICLv2 classifier and regressor | [BSD-3-Clause and accompanying notices](licenses/tabicl-2.2.0.txt) |

The TabICL license also records Apache-2.0 terms for the forecasting code
derived from TabPFN-TS. CompactRaman uses the tabular classification and
regression interfaces only.

### TabPFN software attribution

The [license for TabPFN 8.0.3](licenses/tabpfn-8.0.3.txt) adds Section 10 to
the Apache 2.0 terms. For distributions and services covered by that section,
include the license and display **Built with PriorLabs-TabPFN** prominently on
the relevant pages, interfaces and documentation.

Section 10 also sets a naming condition. If you use TabPFN source, weights or
outputs to create or improve an AI model and make that model available, its
name must begin with **TabPFN**. Review the full section before releasing a
model. CompactRaman distributes a Python interface that calls the installed
libraries and loads separately obtained checkpoints.

## Pretrained weights

**TabPFN-3** © 2026 Prior Labs GmbH. Read the
[TabPFN-3 Non-Commercial License v1.0](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE)
before accessing or using the model. The license permits specified
non-commercial research, testing and evaluation subject to its eligibility
and use restrictions. It also restricts how you may use outputs. Commercial
or production use and hosting the model or a derivative as a service, even
for free, require a separate commercial license from Prior Labs.

Section 3 specifies the license copy and attribution notice required when
distributing the model or a derivative, along with additional conditions for
modifications. A saved estimator can contain weights and training data.
Review its contents and the provider's terms before sharing it.

**TabICLv2**. The [TabICL model card](https://huggingface.co/jingang/TabICL)
lists BSD-3-Clause for the public checkpoints and requests citations to both
the TabICL and TabICLv2 papers by Qu and colleagues. Preserve the applicable
copyright notice, license conditions and disclaimer when redistributing.

## Supporting libraries and tools

| Project | Use | License and contributors |
| --- | --- | --- |
| [NumPy](https://github.com/numpy/numpy) | Arrays and training-row permutations | [BSD-3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt) · NumPy Developers |
| [PyTorch](https://github.com/pytorch/pytorch) | Model inference and study splits | [BSD-style license and third-party notices](https://github.com/pytorch/pytorch/blob/main/LICENSE) · PyTorch contributors and the copyright holders listed there |
| [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) | Checkpoint lookup and download | [Apache-2.0](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) · Hugging Face and contributors |
| [pandas](https://github.com/pandas-dev/pandas) | Study label encoding and tests | [BSD-3-Clause](https://github.com/pandas-dev/pandas/blob/main/LICENSE) · pandas contributors |
| [joblib](https://github.com/joblib/joblib) | Persistence example | [BSD-3-Clause](https://github.com/joblib/joblib/blob/main/LICENSE.txt) · joblib developers |
| [pytest](https://github.com/pytest-dev/pytest) | Test suite | [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) · Holger Krekel and contributors |
| [setuptools](https://github.com/pypa/setuptools) | Package builds | [MIT](https://github.com/pypa/setuptools/blob/main/LICENSE) · Python Packaging Authority and contributors |

For academic attribution, see the [CompactRaman paper](https://arxiv.org/abs/2612.42847v1)
and the [bibliography](https://github.com/chdavalas/compactraman/blob/main/references.bib).
The wheel installs `CITATION.cff` and `references.bib` under `share/compactraman`
in the installation prefix.
