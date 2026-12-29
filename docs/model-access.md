# Model access

CompactRaman runs prediction locally. The package contains the projection and
estimator code. Each researcher obtains the pretrained weights directly from the
provider and keeps them outside the checkout. The estimator takes a file path
or finds an existing cached file. It never needs a key as a constructor argument.

| Goal | Backbone | Access |
| --- | --- | --- |
| Try a small example or repeat the Section 4.6 ablation | `backbone="tabicl"` | [Public TabICLv2 checkpoints](https://huggingface.co/jingang/TabICL/tree/main) |
| Repeat the main comparisons in the paper | `backbone="tabpfn3"` (default) | [Prior Labs TabPFN-3 license and sign-in](https://pypi.org/project/tabpfn/8.0.3/#installation-setup) |

Install from the repository root in an activated Python environment.
`compactraman-weights` checks the local cache and prints the path. Adding
`--download` lets the provider fetch a missing checkpoint. Pick the classifier
or regressor command for your task. You only need both files if you run both tasks.
You can also use `python -m compactraman.checkpoints` in place of `compactraman-weights`.

## Start with TabICLv2

The [TabICLv2 model card](https://huggingface.co/jingang/TabICL) lists the
weights under BSD-3-Clause. These commands use the public Hugging Face
repository anonymously. No Prior Labs account or token is needed.

```bash
python -m pip install ".[tabicl]"
compactraman-weights tabicl classifier --download
python examples/quickstart.py --backbone tabicl --device cpu
```

For regression, run `compactraman-weights tabicl regressor --download`.
Select the alternative explicitly in Python, including when both backbones
are installed.

```python
from compactraman import CompactRamanRegressor

model = CompactRamanRegressor(backbone="tabicl", device="cpu")
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

Switching the backbone keeps the projection and training-row order fixed.
Report the backbone alongside your results since its predictions and resource
use can differ from TabPFN-3.

## Use TabPFN-3 for the main experiments

**Built with PriorLabs-TabPFN**

CompactRaman uses the local [`tabpfn==8.0.3` package](https://pypi.org/project/tabpfn/8.0.3/).
Its downloader checks your Prior Labs account and license before requesting a
missing checkpoint. Prediction uses the local file. You do not need to configure
the hosted `tabpfn-client` API or send spectra to that service.

The [software license](../licenses/tabpfn-8.0.3.txt) and the
[TabPFN-3 model license](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE)
have different terms. See the [third-party notices](../THIRD_PARTY_NOTICES.md)
before sharing a fitted estimator or deploying a service. See
[references.bib](../references.bib) for citations for both backbones.

### Interactive setup

1. Review the [TabPFN-3 license](https://huggingface.co/Prior-Labs/tabpfn_3/blob/main/LICENSE).
   It covers specified non-commercial uses. Contact Prior Labs about commercial or
   production use.
2. Run the following in a terminal on a machine with a browser.

   ```bash
   python -m pip install .
   compactraman-weights tabpfn3 classifier --download
   ```

3. If prompted, sign in or register with [Prior Labs](https://ux.priorlabs.ai).
   Review and accept the TabPFN-3 terms in **Licenses** if you agree and are
   authorized to do so. Return to the terminal. The command prints the path when
   the download completes.
4. For regression, run `compactraman-weights tabpfn3 regressor --download`.
   Confirm the cache at any time with `compactraman-weights tabpfn3 regressor`.

With the classifier cached, `python examples/quickstart.py` uses TabPFN-3 on
CUDA. For a small CPU example add `--device cpu`.

### Headless setup on SSH or CI

Sign in from a browser, review [Licenses](https://ux.priorlabs.ai/account/licenses),
and obtain an API key from your [Prior Labs account](https://ux.priorlabs.ai/account).
Supply it as **`TABPFN_TOKEN`** through your job's secret manager. Set
`TABPFN_NO_BROWSER=1` for the download process. For an interactive Bash session
the following reads the key without echoing it or putting it in the command history.

```bash
(
  set +x
  umask 077
  read -r -s -p "Prior Labs API key " TABPFN_TOKEN || exit 1
  printf '\n'
  export TABPFN_TOKEN TABPFN_NO_BROWSER=1
  compactraman-weights tabpfn3 classifier --download
)
```

The subshell limits the environment variable to that session. TabPFN 8.0.3
can also cache a verified token in `~/.cache/tabpfn/auth_token`, even when it
came from an environment variable. Use a private user account or a disposable
private home directory on CI. Do not copy the whole cache into an artifact.
Keep credentials out of notebooks, logs, source files and commits.

## Use an existing checkpoint

For an offline machine, prepare the required file on an authorized machine
and make the file available to your own runtime in accordance with the provider's
terms. Pass the file directly to skip cache lookup. Use only a trusted checkpoint.

```python
from pathlib import Path
from compactraman import CompactRamanClassifier

weights = Path.home() / "models" / "tabpfn-v3-classifier-v3_default.ckpt"
model = CompactRamanClassifier(backbone="tabpfn3", model_path=weights)
model.fit(X_train, y_train)
labels = model.predict(X_test)
```

An explicit `model_path` always takes precedence. A missing file raises an error
even if another checkpoint is cached. Keep it accessible for later predictions,
particularly with the many-class wrapper. Serialized estimators can include
training examples and model weights. Keep them private.

| Provider | Task | Study filename |
| --- | --- | --- |
| [Prior Labs](https://huggingface.co/Prior-Labs/tabpfn_3/tree/main) | Classification | `tabpfn-v3-classifier-v3_default.ckpt` |
| Prior Labs | Regression | `tabpfn-v3-regressor-v3_default.ckpt` |
| [TabICL](https://huggingface.co/jingang/TabICL/tree/main) | Classification | `tabicl-classifier-v2-20260212.ckpt` |
| TabICL | Regression | `tabicl-regressor-v2-20260212.ckpt` |

### Cache locations

Set any custom locations **before** starting Python, outside the project. Use
the same environment for setup and inference.

- **TabPFN** uses [the library's cache](https://pypi.org/project/tabpfn/8.0.3/).
  Set `TABPFN_MODEL_CACHE_DIR` to override it. The usual locations are
  `~/.cache/tabpfn` on Linux, `~/Library/Caches/tabpfn` on macOS and
  `%APPDATA%\tabpfn` on Windows.
- **TabICL** uses the [Hugging Face Hub cache](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhubcache),
  normally `~/.cache/huggingface/hub`. Set `HF_HUB_CACHE` to override it.
  The lookup uses the cached main revision, or a single matching snapshot
  when the main reference is missing.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Prior Labs cannot verify access | Confirm that the account associated with `TABPFN_TOKEN` accepted the **v3** license. An expired environment token can override a valid local login. Renew the secret or unset it and repeat interactive setup. |
| Hugging Face reports HTTP 401 or 403 | Check the [model page](https://huggingface.co/Prior-Labs/tabpfn_3) for account access requirements. If required, use [`hf auth login`](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-auth-login) or a Hugging Face read token in `HF_TOKEN`. This is a separate credential from `TABPFN_TOKEN`. |
| Missing file after setup | Check the selected task, user account, cache settings and path. Run the cache check without `--download` from the inference environment, or supply `model_path`. |
| No network on the compute node | Prepare the checkpoint ahead of time. Check that the job can read the file. |
| TabICL import error | Install `python -m pip install ".[tabicl]"` in the same environment. |
| CUDA unavailable | Use `device="cpu"` explicitly for a small example. The study used CUDA. |
