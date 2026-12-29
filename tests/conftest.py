"""Small offline fixtures. These weights are for software tests only."""

import os
from dataclasses import asdict

import numpy as np
import pytest
import torch

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")


@pytest.fixture(scope="session", autouse=True)
def limit_threads():
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        yield


@pytest.fixture
def spectra():
    return np.random.default_rng(42).standard_normal((150, 128)).astype(np.float32)


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")

    def build(kind, backbone="tabpfn3"):
        path = folder / f"{backbone}-{kind}-v3.ckpt"
        if path.exists():
            return path
        classification = kind == "classifier"
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            if backbone == "tabpfn3":
                from tabpfn.architectures.tabpfn_v3 import (
                    TabPFNV3Config,
                    get_architecture,
                )

                config = TabPFNV3Config(
                    max_num_classes=10 if classification else -1,
                    num_buckets=32,
                    embed_dim=32,
                    dist_embed_num_blocks=1,
                    dist_embed_num_inducing_points=8,
                    feat_agg_num_blocks=1,
                    nlayers=1,
                    decoder_head_dim=8,
                    decoder_num_heads=2,
                )
                state = dict(
                    architecture_name="tabpfn_v3",
                    config=asdict(config),
                    state_dict=get_architecture(config).state_dict(),
                    inference_config={"PREPROCESS_TRANSFORMS": [{"name": "none"}]},
                )
            else:
                pytest.importorskip("tabicl")
                from tabicl._model.tabicl import TabICL

                config = dict(
                    max_classes=10 if classification else 0,
                    embed_dim=32,
                    col_num_blocks=1,
                    col_num_inds=8,
                    row_num_blocks=1,
                    icl_num_blocks=1,
                )
                state = dict(config=config, state_dict=TabICL(**config).state_dict())
            torch.save(state, path)
        return path

    return build
