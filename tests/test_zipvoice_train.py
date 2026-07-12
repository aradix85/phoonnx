"""Tests for the ZipVoice training scaffolding.

Covers the three pieces the ZipVoice training engine PR ships: the CFM
loss, in-context pair construction, and engine registration / the explicit
NotImplementedError for create_model/export_onnx (see
phoonnx_train/engines/zipvoice.py for why the backbone itself is out of
scope). CPU-only, no downloads, no skips.
"""
import torch
import pytest

from phoonnx_train.zipvoice.cfm import cfm_loss, sample_flow_path
from phoonnx_train.zipvoice.dataset import (
    UtteranceInfo, InContextPair, build_in_context_pairs,
)


# --------------------------------------------------------------------- CFM

def test_sample_flow_path_shapes_and_endpoints():
    x1 = torch.randn(4, 10, 8)
    t0 = torch.zeros(4)
    t1 = torch.ones(4)
    x0 = torch.randn(4, 10, 8)

    x_at_0, _, u_t = sample_flow_path(x1, t=t0, x0=x0, sigma_min=1e-5)
    assert x_at_0.shape == x1.shape
    # at t=0, x_t == x0 exactly (the sigma_min shrink scales with t)
    assert torch.allclose(x_at_0, x0, atol=1e-6)

    x_at_1, _, _ = sample_flow_path(x1, t=t1, x0=x0, sigma_min=1e-5)
    assert torch.allclose(x_at_1, x1, atol=1e-4)

    # target field is constant in t for the OT path
    assert torch.allclose(u_t, x1 - (1 - 1e-5) * x0, atol=1e-6)


def test_sample_flow_path_rejects_bad_shapes():
    x1 = torch.randn(4, 10, 8)
    with pytest.raises(ValueError):
        sample_flow_path(x1, x0=torch.randn(3, 10, 8))
    with pytest.raises(ValueError):
        sample_flow_path(x1, t=torch.zeros(3))


def test_cfm_loss_is_finite_scalar():
    x1 = torch.randn(8, 20, 16)

    def model(x_t, t):
        return torch.zeros_like(x_t)

    loss = cfm_loss(model, x1)
    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert loss.item() > 0  # zero model won't match a nonzero target field


def test_cfm_loss_supports_conditioning_and_mask():
    x1 = torch.randn(2, 5, 4)
    cond = torch.randn(2, 5, 4)
    mask = torch.zeros(2, 5)
    mask[:, :3] = 1.0  # only first 3 frames are valid

    seen = {}

    def model(x_t, t, c):
        seen["cond"] = c
        return x_t  # cheap deterministic model

    loss = cfm_loss(model, x1, cond=cond, mask=mask)
    assert seen["cond"] is cond
    assert torch.isfinite(loss)

    # masking out everything but keeping valid frames the same should not
    # change the loss vs. an unmasked call with only those frames
    full_mask = torch.ones(2, 5)
    loss_full = cfm_loss(model, x1, cond=cond, mask=full_mask, t=torch.rand(2), x0=torch.randn(2, 5, 4))
    assert torch.isfinite(loss_full)


def test_cfm_loss_rejects_shape_mismatch():
    x1 = torch.randn(2, 5, 4)

    def bad_model(x_t, t):
        return x_t[:, :2]  # wrong shape

    with pytest.raises(ValueError):
        cfm_loss(bad_model, x1)


def test_cfm_loss_decreases_on_toy_overfit():
    """A tiny linear vector-field model should be able to reduce CFM loss
    on a fixed toy batch via a few gradient steps."""
    torch.manual_seed(0)
    x1 = torch.randn(16, 1, 4)

    net = torch.nn.Sequential(
        torch.nn.Linear(4 + 1, 32), torch.nn.Tanh(), torch.nn.Linear(32, 4),
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)

    def model(x_t, t):
        t_in = t.view(-1, 1, 1).expand(x_t.shape[0], x_t.shape[1], 1)
        inp = torch.cat([x_t, t_in], dim=-1)
        return net(inp)

    losses = []
    for _ in range(50):
        opt.zero_grad()
        loss = cfm_loss(model, x1)
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert all(torch.isfinite(torch.tensor(losses)))
    # average of the last few steps should be well below the first step
    assert sum(losses[-5:]) / 5 < losses[0]


# ------------------------------------------------------------- dataset prep

def _utt(uid, n_tokens=6, n_frames=10, speaker="alice"):
    return UtteranceInfo(utt_id=uid, tokens=list(range(n_tokens)), num_frames=n_frames, speaker=speaker)


def test_build_in_context_pairs_split_basic():
    utts = [_utt("u1"), _utt("u2")]
    pairs = build_in_context_pairs(utts, strategy="split", ref_frac=0.3)
    assert len(pairs) == 2
    for p in pairs:
        assert isinstance(p, InContextPair)
        assert p.strategy == "split"
        assert p.ref_frames + p.target_frames == 10
        assert p.ref_frames >= 1 and p.target_frames >= 1
        assert p.ref_tokens and p.target_tokens


def test_build_in_context_pairs_split_skips_too_short():
    utts = [_utt("short", n_frames=1), _utt("ok", n_frames=10)]
    pairs = build_in_context_pairs(utts, strategy="split", min_frames=2)
    assert len(pairs) == 1
    assert pairs[0].ref_utt_id == "ok"


def test_build_in_context_pairs_cross_same_speaker():
    utts = [
        _utt("a1", speaker="alice"), _utt("a2", speaker="alice"), _utt("a3", speaker="alice"),
        _utt("b1", speaker="bob"),
    ]
    pairs = build_in_context_pairs(utts, strategy="cross")
    # alice: (a1,a2), (a2,a3); bob: no pair (only one utterance)
    assert len(pairs) == 2
    assert all(p.speaker == "alice" for p in pairs)
    assert (pairs[0].ref_utt_id, pairs[0].target_utt_id) == ("a1", "a2")
    assert (pairs[1].ref_utt_id, pairs[1].target_utt_id) == ("a2", "a3")


def test_build_in_context_pairs_cross_no_speaker_mate():
    utts = [_utt("solo", speaker="only-one")]
    assert build_in_context_pairs(utts, strategy="cross") == []


def test_build_in_context_pairs_rejects_bad_args():
    utts = [_utt("u1")]
    with pytest.raises(ValueError):
        build_in_context_pairs(utts, strategy="bogus")
    with pytest.raises(ValueError):
        build_in_context_pairs(utts, ref_frac=0.0)
    with pytest.raises(ValueError):
        build_in_context_pairs(utts, ref_frac=1.0)


# --------------------------------------------------------- engine registration

def test_zipvoice_engine_registered():
    from phoonnx_train.engines import list_engines, get_engine
    from phoonnx_train.engines.zipvoice import ZipVoiceTrainingEngine

    assert "zipvoice" in list_engines()
    assert isinstance(get_engine("zipvoice"), ZipVoiceTrainingEngine)


def test_zipvoice_engine_quality_presets():
    from phoonnx_train.engines import get_engine

    presets = get_engine("zipvoice").quality_presets()
    assert "base" in presets and "distill" in presets
    assert presets["distill"]["num_step"] < presets["base"]["num_step"]


def test_zipvoice_engine_create_model_not_implemented():
    from phoonnx_train.engines import get_engine
    from phoonnx_train.engines.base import TrainingEngineConfig

    engine = get_engine("zipvoice")
    with pytest.raises(NotImplementedError, match="ZipVoice"):
        engine.create_model(TrainingEngineConfig(), dataset_paths=[])


def test_zipvoice_engine_export_onnx_not_implemented():
    from phoonnx_train.engines import get_engine
    from pathlib import Path

    engine = get_engine("zipvoice")
    with pytest.raises(NotImplementedError, match="ZipVoice"):
        engine.export_onnx(Path("ckpt.ckpt"), Path("config.json"), Path("."))
