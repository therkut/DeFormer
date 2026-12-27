# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Overlap-add covers every sample exactly, at any overlap and length."""
import pytest
import torch

from deformer.inference import Separator
from deformer.model import DeFormerConfig


class Copy(torch.nn.Module):
    """Stand-in model: every slot returns the input window."""

    def __init__(self):
        super().__init__()
        self.cfg = DeFormerConfig(segment_samples=1000)
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x[:, None].repeat(1, 12, 1, 1)


@pytest.mark.parametrize("n,overlap", [(999, 0.5), (1000, 0.0), (4321, 0.5), (4321, 0.75), (10000, 0.25)])
def test_overlap_add_is_exact(n, overlap):
    wav = torch.randn(2, n)
    out = Separator(Copy(), overlap=overlap, batch_size=3).separate_tensor(wav)
    assert out.shape == (12, 2, n)
    assert torch.allclose(out[0], wav, atol=1e-5)


def test_export_round_trip(tmp_path):
    """A release checkpoint holds the format version, the architecture config and the weights, nothing else."""
    from deformer.inference import TRAINING_ONLY_FIELDS, export_checkpoint, load_model
    from deformer.model import DeFormer
    cfg = DeFormerConfig(dims=[4, 16, 32], slot_width=32, n_demix_layers=1, n_checkpointed=1, checkpoint_fusion=True)
    model = DeFormer(cfg)
    path = tmp_path / "deformer_tiny.pt"
    export_checkpoint(model, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert set(state) == {"format_version", "config", "model"}
    assert not set(TRAINING_ONLY_FIELDS) & set(state["config"])
    assert set(state["model"]) == set(model.state_dict())
    assert not hasattr(state["model"], "_metadata")
    back = load_model(path)
    assert back.cfg.n_checkpointed == 0 and not back.cfg.checkpoint_fusion
    assert all(torch.equal(back.state_dict()[k], v) for k, v in model.state_dict().items())


def test_progress_and_cancel():
    wav = torch.randn(2, 4321)
    events = []
    sep = Separator(Copy(), overlap=0.5, batch_size=2)
    out = sep.separate_tensor(wav, progress_cb=lambda done, total: events.append((done, total)))
    assert out.shape == (12, 2, 4321)
    assert events and events[-1][0] == events[-1][1]
    assert all(d1 <= d2 for (d1, _), (d2, _) in zip(events, events[1:]))

    calls = 0

    def cancel_after_one():
        nonlocal calls
        calls += 1
        return calls >= 2

    with pytest.raises(InterruptedError):
        sep.separate_tensor(wav, cancel_check=cancel_after_one)


def test_separator_selective_stems_matches_full():
    from deformer.model import DeFormer
    torch.manual_seed(0)
    cfg = DeFormerConfig(segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1)
    sep = Separator(DeFormer(cfg).eval(), overlap=0.5, batch_size=2)
    wav = torch.randn(2, 50000) * 0.1
    full = sep.separate(wav, 44100)
    sub = sep.separate(wav, 44100, stems=["vocals", "drums"])
    assert list(sub.keys()) == ["vocals", "drums"]
    for name in ("vocals", "drums"):
        assert torch.allclose(sub[name], full[name], atol=1e-5)
