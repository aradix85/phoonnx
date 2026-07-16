"""Smoke tests for the Mixer-TTS training module.

Verifies the vendored training pipeline wires up under phoonnx_train: the
Lightning module builds the model + GAN critic, exposes two optimizers, and the
inference path (used for ONNX export) runs. Full convergence needs a preprocessed
dataset + GPU and is out of scope for unit tests.
"""
import torch


def _module(train_gan=True):
    from phoonnx_train.mixertts.models.mixer_tts import net_config
    from phoonnx_train.mixertts.lightning import MixerTTSModel
    return MixerTTSModel(net_config=dict(net_config), symbols_embedding_dim=80, train_gan=train_gan)


def test_lightning_builds():
    lm = _module()
    assert sum(p.numel() for p in lm.model.parameters()) > 1_000_000
    assert hasattr(lm.model, "_metrics") and hasattr(lm.model, "infer")


def test_gan_two_optimizers():
    opts = _module(train_gan=True).configure_optimizers()
    assert isinstance(opts, list) and len(opts) == 2  # generator + discriminator


def test_single_optimizer_without_gan():
    lm = _module(train_gan=False)
    assert lm.critic is None
    opts = lm.configure_optimizers()
    assert not isinstance(opts, list)


def test_inference_path_runs():
    lm = _module()
    x = torch.randint(1, 170, (1, 30))  # >= max encoder kernel size
    with torch.no_grad():
        mel = lm.forward(x)
    assert mel.ndim == 3 and mel.shape[1] in (1, 80) or mel.shape[-1] == 80


# ----------------------------------------------------------------------
# binarization-loss warmup schedule (driven by the LightningModule)
# ----------------------------------------------------------------------

def test_bin_loss_ramps_via_lightning_hook():
    import types

    model = _module(train_gan=False)
    # off at construction — no full-strength hard attention from step 0
    assert model.model.add_bin_loss is False
    assert model.model.bin_loss_scale == 0.0

    model.model.bin_loss_start_ratio = 0.2
    model.model.bin_loss_warmup_epochs = 10

    scales = {}
    type(model).current_epoch = property(
        lambda self: getattr(self, "_current_epoch_override", 0))
    try:
        for epoch in (0, 19, 20, 25, 30, 60):
            model._current_epoch_override = epoch
            model.trainer = types.SimpleNamespace(max_epochs=100)
            model.on_train_epoch_start()
            scales[epoch] = (model.model.add_bin_loss,
                             model.model.bin_loss_scale)
    finally:
        del type(model).current_epoch

    assert scales[0] == (False, 0.0)
    assert scales[19] == (False, 0.0)
    assert scales[20][0] is True and scales[20][1] == 0.0  # ramp starts
    assert 0.0 < scales[25][1] < 1.0
    assert scales[30][1] == 1.0  # saturated after warmup
    assert scales[60][1] == 1.0


# ----------------------------------------------------------------------
# ONNX export matches the MixerTTSAdapter contract
# ----------------------------------------------------------------------

def test_export_onnx_adapter_contract(tmp_path):
    import numpy as np
    import onnxruntime as ort

    model = _module(train_gan=False)
    out = model.export_onnx(tmp_path / "mixertts.onnx")
    sess = ort.InferenceSession(str(out))
    in_names = {i.name for i in sess.get_inputs()}
    assert in_names == {"text", "pace", "speaker", "emotion", "pitch_mul",
                        "pitch_add"}

    feed = {
        "text": np.random.randint(1, 30, size=(1, 12)).astype(np.int64),
        "pace": np.ones(1, dtype=np.float32),
        "speaker": np.zeros(1, dtype=np.int64),
        "emotion": np.zeros(1, dtype=np.int64),
        "pitch_mul": np.ones(1, dtype=np.float32),
        "pitch_add": np.zeros(1, dtype=np.float32),
    }
    (mel,) = sess.run(None, feed)
    assert mel.ndim == 3 and np.isfinite(mel).all()

    # the pitch controls are live graph inputs
    (mel_shift,) = sess.run(
        None, {**feed, "pitch_add": np.full(1, 3.0, dtype=np.float32)})
    assert not np.allclose(mel_shift, mel)
