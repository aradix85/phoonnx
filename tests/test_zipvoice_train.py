"""Tests for the ZipVoice training engine: the CFM objective, in-context
pair construction, the vendored ZipVoice model (Zipformer text encoder +
flow-matching decoder), ScaledAdam/Eden wiring, Trainer.fit, and the
two-graph ONNX export. CPU-only, tiny dims, no downloads, no skips.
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
    assert "base" in presets and "low" in presets
    assert presets["base"] == {}  # upstream ZipVoice defaults


def _synthetic_dataset(tmp_path, n_utts=4, sr=24000):
    """Build a tiny shared-format dataset dir (dataset.jsonl + audio caches)."""
    import json

    lines = []
    for i in range(n_utts):
        audio = torch.sin(torch.linspace(0, 200, sr // 4))  # 0.25 s
        norm_path = tmp_path / f"utt{i}.norm.pt"
        spec_path = tmp_path / f"utt{i}.spec.pt"
        torch.save(audio, norm_path)
        torch.save(torch.zeros(5, 5), spec_path)  # unused by zipvoice
        lines.append(json.dumps({
            "phoneme_ids": [1 + (i + j) % 30 for j in range(8)],
            "audio_norm_path": str(norm_path),
            "audio_spec_path": str(spec_path),
        }))
    (tmp_path / "dataset.jsonl").write_text("\n".join(lines) + "\n")
    return tmp_path


def _tiny_module(tmp_path):
    from phoonnx_train.engines import get_engine
    from phoonnx_train.engines.base import TrainingEngineConfig

    engine = get_engine("zipvoice")
    cfg = TrainingEngineConfig(num_symbols=32, sample_rate=24000,
                               extra={"quality": "low", "batch_size": 2,
                                      "num_workers": 0,
                                      "validation_split": 0.25})
    return engine.create_model(cfg, dataset_paths=[tmp_path])


def test_zipvoice_training_step(tmp_path):
    module = _tiny_module(_synthetic_dataset(tmp_path))
    module.setup()
    batch = next(iter(module.train_dataloader()))
    loss = module._fm_loss(batch, is_training=True)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in module.model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_zipvoice_trainer_fit(tmp_path):
    import pytorch_lightning as pl

    module = _tiny_module(_synthetic_dataset(tmp_path))
    trainer = pl.Trainer(fast_dev_run=True, accelerator="cpu", devices=1,
                         logger=False, enable_checkpointing=False,
                         enable_progress_bar=False)
    trainer.fit(module)


def test_zipvoice_scaled_adam_and_eden(tmp_path):
    from phoonnx_train.zipvoice.lr_scheduler import Eden
    from phoonnx_train.zipvoice.optim import ScaledAdam

    module = _tiny_module(_synthetic_dataset(tmp_path))
    out = module.configure_optimizers()
    assert isinstance(out["optimizer"], ScaledAdam)
    assert isinstance(out["lr_scheduler"]["scheduler"], Eden)
    module.setup()
    batch = next(iter(module.train_dataloader()))
    loss = module._fm_loss(batch, is_training=True)
    loss.backward()
    out["optimizer"].step()  # ScaledAdam handles a real step
    out["lr_scheduler"]["scheduler"].step_batch(1)


def test_zipvoice_export_onnx(tmp_path):
    import json

    import numpy as np
    import onnxruntime as ort
    import pytorch_lightning as pl

    module = _tiny_module(_synthetic_dataset(tmp_path))
    ckpt_path = tmp_path / "tiny.ckpt"
    trainer = pl.Trainer(max_epochs=0, accelerator="cpu", devices=1,
                         logger=False, enable_progress_bar=False,
                         enable_checkpointing=False, num_sanity_val_steps=0)
    trainer.fit(module)
    trainer.save_checkpoint(ckpt_path)

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"phoneme_id_map": {"a": 1}}))

    from phoonnx_train.engines import get_engine
    out = get_engine("zipvoice").export_onnx(ckpt_path, cfg_path,
                                             tmp_path / "onnx")
    assert out.name == "fm_decoder.onnx" and out.exists()
    text_path = out.parent / "text_encoder.onnx"
    assert text_path.exists()

    # run both graphs with the adapter's input contract
    text_sess = ort.InferenceSession(str(text_path))
    cond = text_sess.run(None, {
        "tokens": np.array([[2, 3, 4, 5]], dtype=np.int64),
        "prompt_tokens": np.array([[1, 2]], dtype=np.int64),
        "prompt_features_len": np.array(10, dtype=np.int64),
        "speed": np.array(1.0, dtype=np.float32),
    })[0]
    assert cond.ndim == 3 and cond.shape[2] == 100

    fm_sess = ort.InferenceSession(str(out))
    seq = cond.shape[1]
    v = fm_sess.run(None, {
        "t": np.array(0.5, dtype=np.float32),
        "x": np.random.randn(1, seq, 100).astype(np.float32),
        "text_condition": cond.astype(np.float32),
        "speech_condition": np.zeros((1, seq, 100), dtype=np.float32),
        "guidance_scale": np.array(1.0, dtype=np.float32),
    })[0]
    assert v.shape == (1, seq, 100)
    assert np.isfinite(v).all()


def test_vocos_fbank_matches_config():
    from phoonnx_train.zipvoice.feature import VocosFbank

    fb = VocosFbank()
    mel = fb.extract(torch.randn(24000), 24000)
    assert mel.shape[1] == 100
    assert abs(mel.shape[0] - 24000 / 256) <= 1


# ----------------------------------------------------------------------
# prompt-region masking and CFG condition dropout
# ----------------------------------------------------------------------

def test_cfm_loss_excludes_prompt_region():
    """The loss must cover only the target region: with condition_mask the
    reference/prompt frames cannot contribute."""
    import torch
    from phoonnx_train.zipvoice.cfm import cfm_loss, target_region_mask

    torch.manual_seed(0)
    b, frames, dim = 2, 10, 4
    x1 = torch.randn(b, frames, dim)
    ref_frames = torch.tensor([3, 5])
    cmask = target_region_mask(ref_frames, frames)
    assert cmask.shape == (b, frames)
    assert not cmask[0, :3].any() and cmask[0, 3:].all()
    assert not cmask[1, :5].any() and cmask[1, 5:].all()

    # a model that is perfect on the target region but wrong on the prompt
    def model(x_t, t):
        u_t = x1 - (1 - 1e-5) * (x_t - t.view(-1, 1, 1) * x1) / (
            1 - (1 - 1e-5) * t.view(-1, 1, 1))
        wrong = u_t + 100.0
        return torch.where(cmask.unsqueeze(-1), u_t, wrong)

    t = torch.full((b,), 0.5)
    x0 = torch.randn(b, frames, dim)
    loss_masked = cfm_loss(model, x1, condition_mask=cmask, t=t, x0=x0)
    loss_unmasked = cfm_loss(model, x1, t=t, x0=x0)
    assert loss_masked < 1e-6  # prompt errors excluded
    assert loss_unmasked > 100  # unmasked loss is polluted by the prompt


def test_cfm_loss_condition_and_padding_masks_combine():
    import torch
    from phoonnx_train.zipvoice.cfm import cfm_loss, target_region_mask

    torch.manual_seed(0)
    b, frames, dim = 2, 8, 3
    x1 = torch.randn(b, frames, dim)
    pad_mask = torch.tensor([[1] * 8, [1] * 6 + [0] * 2], dtype=torch.bool)
    cmask = target_region_mask(torch.tensor([2, 2]), frames)
    loss = cfm_loss(lambda x_t, t: torch.zeros_like(x_t), x1,
                    mask=pad_mask, condition_mask=cmask)
    assert torch.isfinite(loss)


def test_drop_condition():
    import torch
    from phoonnx_train.zipvoice.cfm import drop_condition

    cond = torch.ones(1000, 4)
    torch.manual_seed(0)
    dropped = drop_condition(cond, drop_ratio=0.3, training=True)
    frac = (dropped.sum(dim=1) == 0).float().mean().item()
    assert 0.2 < frac < 0.4  # ~30% of items fully zeroed
    # rows are either fully kept or fully zeroed
    assert set((dropped.sum(dim=1)).unique().tolist()) <= {0.0, 4.0}
    # no-ops
    assert drop_condition(cond, 0.3, training=False) is cond
    assert drop_condition(cond, 0.0) is cond


def test_vits_high_preset_full_generator():
    """--quality high selects the full-size HiFi-GAN generator."""
    from phoonnx_train.engines.vits import VitsTrainingEngine

    high = VitsTrainingEngine().quality_presets()["high"]
    assert high["resblock"] == "1"
    assert high["upsample_initial_channel"] == 512
    assert high["upsample_rates"] == (8, 8, 2, 2)
    assert high["upsample_kernel_sizes"] == (16, 16, 4, 4)


def test_engine_name_case_insensitive_cli():
    from phoonnx_train.train import _validate_engine

    assert _validate_engine(None, None, "VITS") == "vits"
    assert _validate_engine(None, None, "ZipVoice") == "zipvoice"
    import click
    import pytest as _pytest
    with _pytest.raises(click.BadParameter):
        _validate_engine(None, None, "nope")
