"""Use isolated caches and exercise provider setup without live credentials."""

import sys
from pathlib import Path

import pytest

from compactraman import CompactRamanClassifier, CompactRamanRegressor, checkpoints


@pytest.fixture
def caches(tmp_path, monkeypatch):
    from huggingface_hub import constants
    from tabpfn import model_loading

    tabpfn = tmp_path / "tabpfn"
    hub = tmp_path / "hub"
    monkeypatch.setattr(model_loading, "get_cache_dir", lambda: tabpfn)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(hub))
    return tabpfn, hub


@pytest.mark.parametrize("backbone", ["tabicl", "tabpfn3"])
@pytest.mark.parametrize("kind", ["classifier", "regressor"])
def test_cache_miss_never_downloads_during_fit(
    caches, spectra, monkeypatch, backbone, kind
):
    def unexpected(*args, **kwargs):
        pytest.fail("A fit attempted a download")

    monkeypatch.setattr(checkpoints, "_download", unexpected)
    cls = CompactRamanClassifier if kind == "classifier" else CompactRamanRegressor
    y = (spectra[:, 0] > 0).astype(int) if kind == "classifier" else spectra[:, 0]
    with pytest.raises(
        FileNotFoundError, match=f"compactraman-weights {backbone} {kind} --download"
    ):
        cls(backbone=backbone, device="cpu").fit(spectra, y)


def test_cli_tabicl_download_is_explicit_and_anonymous(caches, monkeypatch, capsys):
    import huggingface_hub

    _, hub = caches
    filename = "tabicl-classifier-v2-20260212.ckpt"
    target = hub / "models--jingang--TabICL" / "snapshots" / "revision" / filename
    calls = []

    def download(repo_id, name, *, token):
        calls.append((repo_id, name, token))
        target.parent.mkdir(parents=True)
        target.touch()
        return str(target)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    args = ["compactraman-weights", "tabicl", "classifier"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        checkpoints.main()
    assert exc.value.code == 2 and not calls
    monkeypatch.setattr(sys, "argv", [*args, "--download"])
    checkpoints.main()
    assert capsys.readouterr().out.strip() == str(target)
    checkpoints.main()
    assert calls == [("jingang/TabICL", filename, False)]


def test_prior_labs_download_uses_v3_and_handles_license_error(caches, monkeypatch):
    from tabpfn import model_loading
    from tabpfn.constants import ModelVersion
    from tabpfn.errors import TabPFNLicenseError

    cache, _ = caches
    name = "tabpfn-v3-regressor-v3_default.ckpt"
    calls = []

    def download(*, to, version, which, model_name):
        calls.append((to, version, which, model_name))
        if len(calls) == 1:
            return [TabPFNLicenseError("provider response")]
        to.parent.mkdir()
        to.touch()
        return "ok"

    monkeypatch.setattr(model_loading, "download_model", download)
    with pytest.raises(RuntimeError, match="TABPFN_TOKEN") as error:
        checkpoints.checkpoint_path("tabpfn3", "regressor", download=True)
    assert "provider response" not in str(error.value)
    for _ in range(2):
        result = checkpoints.checkpoint_path("tabpfn3", "regressor", download=True)
        assert result == (str(cache / name), name)
    assert calls == [(cache / name, ModelVersion.V3, "regressor", name)] * 2


def test_explicit_path_wins_even_with_cached_file(caches, tmp_path):
    cache, _ = caches
    cache.mkdir()
    (cache / "tabpfn-v3-classifier-v3_default.ckpt").touch()
    local = tmp_path / "custom.ckpt"
    with pytest.raises(FileNotFoundError, match="custom.ckpt"):
        checkpoints.checkpoint_path("tabpfn3", "classifier", local)
    local.touch()
    path, _ = checkpoints.checkpoint_path("tabpfn3", "classifier", local)
    assert Path(path) == local


def test_multiple_snapshots_prefer_main_or_require_an_explicit_path(caches):
    _, hub = caches
    repo = hub / "models--jingang--TabICL"
    name = "tabicl-regressor-v2-20260212.ckpt"
    for revision in ["first", "second"]:
        target = repo / "snapshots" / revision / name
        target.parent.mkdir(parents=True)
        target.touch()
    with pytest.raises(ValueError, match="model_path"):
        checkpoints.checkpoint_path("tabicl", "regressor")
    (repo / "refs").mkdir()
    (repo / "refs/main").write_text("second")
    assert checkpoints.checkpoint_path("tabicl", "regressor") == (str(target), name)
