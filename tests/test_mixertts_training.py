"""Smoke tests for the Mixer-TTS training module.

Verifies the vendored training pipeline wires up under phoonnx_train: the
Lightning module builds the model + GAN critic, exposes two optimizers, and the
inference path (used for ONNX export) runs. Full convergence needs a preprocessed
dataset + GPU and is out of scope for unit tests.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pytorch_lightning")
pytest.importorskip("einops")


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
