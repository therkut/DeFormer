# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Shape and size checks for DeFormer on a short segment (CPU)."""
import pytest
import torch

from deformer.config import load_group
from deformer.model import DeFormer, DeFormerConfig, count_parameters

SMALL = dict(segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1)


def test_forward_shapes():
    model = DeFormer(DeFormerConfig(**SMALL)).eval()
    mix = torch.randn(2, 2, 44100) * 0.1
    stems, probe = model(mix, additivity_mask=torch.ones(2, 12))
    assert stems.shape == (2, 12, 2, 44100)
    assert probe.shape == (2, 2, 44100)


def test_latent_shape_matches_encoder():
    cfg = DeFormerConfig(**SMALL)
    model = DeFormer(cfg)
    spec = model._stft(torch.nn.functional.pad(torch.zeros(1, 2, 44100), (0, cfg.stft_padding())))
    latent, _ = model._encode(spec)
    assert tuple(latent.shape[-2:]) == cfg.latent_shape()


def test_wrong_length_is_rejected():
    model = DeFormer(DeFormerConfig(**SMALL))
    with pytest.raises(AssertionError):
        model(torch.zeros(1, 2, 1000))


@pytest.mark.parametrize("name,expected", [("deformer_s", 46.0e6), ("deformer_m", 152.5e6),
                                           ("deformer_paper", 155.8e6)])
def test_released_sizes(name, expected):
    model = DeFormer(DeFormerConfig(**dict(load_group("model", name))))
    assert abs(count_parameters(model) - expected) < 0.05e6


def test_chunked_inference_matches_unchunked(monkeypatch):
    torch.manual_seed(0)
    model = DeFormer(DeFormerConfig(**SMALL)).eval()
    mix = torch.randn(2, 2, 44100) * 0.1
    with torch.no_grad():
        monkeypatch.setenv("DEFORMER_INFER_CHUNK", "0")
        ref = model(mix)
        monkeypatch.setenv("DEFORMER_INFER_CHUNK", "4")
        got = model(mix)
    assert torch.allclose(ref, got, atol=1e-5)


def test_selective_slot_decoding_matches_full(monkeypatch):
    torch.manual_seed(1)
    model = DeFormer(DeFormerConfig(**SMALL)).eval()
    mix = torch.randn(2, 2, 44100) * 0.1
    idx = [2, 0, 1]
    with torch.no_grad():
        monkeypatch.setenv("DEFORMER_INFER_CHUNK", "0")
        full = model(mix)
        sub = model(mix, slot_indices=idx)
    assert sub.shape == (2, len(idx), 2, 44100)
    assert torch.allclose(sub, full[:, idx], atol=1e-5)

