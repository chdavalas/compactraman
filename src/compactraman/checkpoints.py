"""Locate local weights and provide an explicit, separate download command."""

import argparse
from pathlib import Path

_TABICL_REPO = "jingang/TabICL"
_BACKBONES = ("tabicl", "tabpfn3")
_KINDS = ("classifier", "regressor")


def _filename(backbone, kind):
    if backbone not in _BACKBONES or kind not in _KINDS:
        raise ValueError(
            "Select 'tabicl' or 'tabpfn3' and 'classifier' or 'regressor'."
        )
    if backbone == "tabpfn3":
        return f"tabpfn-v3-{kind}-v3_default.ckpt"
    return f"tabicl-{kind}-v2-20260212.ckpt"


def _cached_path(backbone, name):
    if backbone == "tabpfn3":
        from tabpfn.model_loading import get_cache_dir

        return get_cache_dir().expanduser() / name

    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.constants import HF_HUB_CACHE

    # Prefer the revision selected by the Hub's local main ref. A manually
    # staged snapshot may have no ref, so retain the study's single-file lookup.
    cached = try_to_load_from_cache(_TABICL_REPO, name)
    if isinstance(cached, str):
        return Path(cached)
    snapshots = Path(HF_HUB_CACHE) / "models--jingang--TabICL" / "snapshots"
    candidates = [p for p in snapshots.glob(f"*/{name}") if p.is_file()]
    if len(candidates) > 1:
        raise ValueError(
            f"Multiple cached copies of {name} under {snapshots}. "
            "Choose one explicitly with model_path."
        )
    return candidates[0] if candidates else None


def _download(backbone, kind, name, path):
    if backbone == "tabicl":
        from huggingface_hub import hf_hub_download

        # Public weights. Do not send a user's cached Hugging Face token.
        try:
            return Path(hf_hub_download(_TABICL_REPO, name, token=False))
        except Exception as error:
            raise RuntimeError(
                f"Could not download {name} from {_TABICL_REPO} "
                f"({type(error).__name__}). Check your connection, HF_HUB_OFFLINE "
                "and cache permissions, or use model_path with a local file."
            ) from error

    from tabpfn.constants import ModelVersion
    from tabpfn.errors import TabPFNLicenseError
    from tabpfn.model_loading import download_model

    # The pinned TabPFN library handles login, consent, locking and download.
    result = download_model(
        to=path, version=ModelVersion.V3, which=kind, model_name=name
    )
    if result != "ok":
        if any(isinstance(error, TabPFNLicenseError) for error in result):
            raise RuntimeError(
                "Prior Labs could not verify access. Sign in at https://ux.priorlabs.ai "
                "and review the TabPFN-3 license. On a headless machine, supply "
                "TABPFN_TOKEN through your environment. See docs/model-access.md."
            )
        raise RuntimeError(
            f"TabPFN could not download {name}. Check your network, cache permissions "
            "and access to Prior-Labs/tabpfn_3. See docs/model-access.md."
        )
    return path


def checkpoint_path(backbone, kind, model_path=None, *, download=False):
    """Return a local checkpoint path and its canonical study filename."""
    name = _filename(backbone, kind)
    if model_path is not None:
        path = Path(model_path).expanduser()
    else:
        path = _cached_path(backbone, name)
        if download and (path is None or not path.exists()):
            path = _download(backbone, kind, name, path)

    if path is None or not path.is_file():
        location = f" at {path}" if path is not None else " in the Hugging Face cache"
        raise FileNotFoundError(
            f"Missing {name}{location}. Pass model_path pointing to the local file "
            f"or run 'compactraman-weights {backbone} {kind} --download'. "
            "See docs/model-access.md."
        )
    return str(path.resolve()), name


def main():
    """Report a cache hit, or prepare one checkpoint on explicit request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=_BACKBONES)
    parser.add_argument("kind", choices=_KINDS)
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing weights from the provider. TabPFN may prompt for login.",
    )
    args = parser.parse_args()
    try:
        path, _ = checkpoint_path(args.backbone, args.kind, download=args.download)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(path)


if __name__ == "__main__":
    main()
