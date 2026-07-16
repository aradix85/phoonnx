"""ZipVoice training engine (``--engine zipvoice``).

Full port of the `k2-fsa/ZipVoice <https://github.com/k2-fsa/ZipVoice>`_
(Apache-2.0) flow-matching TTS recipe onto the phoonnx training framework.
The upstream model/optimizer code is vendored in ``phoonnx_train/zipvoice/``
(``model.py`` = ZipVoice with the TTSZipformer text encoder + flow-matching
decoder, ``zipformer.py``/``scaling.py``/``solver.py``, ``optim.py`` =
ScaledAdam, ``lr_scheduler.py`` = Eden) with imports made package-relative
and lhotse-only utilities replaced (``feature.py`` keeps the exact
Vocos-fbank math).

Training follows upstream ``train_zipvoice.py``: per batch, sample
``t ~ U(0,1)`` and Gaussian noise, the model masks a random 70–100% span of
each utterance as the generation target (the rest acts as speech prompt),
drops the text condition for ``condition_drop_ratio`` of items
(classifier-free guidance) and regresses the straight-line vector field;
the loss covers only target ∩ non-padded frames. Optimizer is ScaledAdam +
Eden with the Zipformer batch-count schedule.

Dataset: the shared ``preprocess.py`` output (``dataset.jsonl`` +
``config.json``); audio is resampled to 24 kHz and turned into the 100-bin
Vocos log-mel features ZipVoice expects (cached next to the audio cache).

Export (``export_onnx``) produces the two-graph contract
``phoonnx.engines.zipvoice.ZipVoiceAdapter`` consumes —
``text_encoder.onnx`` (tokens + prompt_tokens + prompt_features_len +
speed → text_condition) and the classifier-free-guidance-folded
``fm_decoder.onnx`` (t, x, text_condition, speech_condition,
guidance_scale → v), as upstream ``onnx_export.py``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytorch_lightning as pl
import torch

from phoonnx_train.engines.base import BaseTrainingEngine, TrainingEngineConfig

LOG = logging.getLogger(__name__)

_ONNX_OPSET = 13  # upstream onnx_export.py

# upstream train_zipvoice.py defaults
_TRAIN_DEFAULTS: Dict[str, Any] = dict(
    base_lr=0.02,
    lr_batches=7500,
    lr_epochs=10,
    condition_drop_ratio=0.2,
    clipping_scale=2.0,
)

# model-size presets: "base" = upstream ZipVoice defaults; "low" is a tiny
# CI/smoke tier (architecture only, not a quality recommendation)
_QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "base": {},
    "low": {
        "fm_decoder_dim": 64,
        "fm_decoder_feedforward_dim": 96,
        "fm_decoder_num_heads": 2,
        "fm_decoder_num_layers": [1, 1, 1],
        "fm_decoder_downsampling_factor": [1, 2, 1],
        "fm_decoder_cnn_module_kernel": [7, 7, 7],
        "text_encoder_dim": 32,
        "text_encoder_feedforward_dim": 48,
        "text_encoder_num_layers": 1,
        "query_head_dim": 8,
        "value_head_dim": 8,
        "pos_head_dim": 4,
        "pos_dim": 16,
        "time_embed_dim": 32,
        "text_embed_dim": 32,
    },
}

_MODEL_KEYS = {
    "fm_decoder_downsampling_factor", "fm_decoder_num_layers",
    "fm_decoder_cnn_module_kernel", "fm_decoder_feedforward_dim",
    "fm_decoder_num_heads", "fm_decoder_dim", "text_encoder_num_layers",
    "text_encoder_feedforward_dim", "text_encoder_cnn_module_kernel",
    "text_encoder_num_heads", "text_encoder_dim", "time_embed_dim",
    "text_embed_dim", "query_head_dim", "value_head_dim", "pos_head_dim",
    "pos_dim", "feat_dim", "vocab_size", "pad_id",
}


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

class ZipVoiceDataset(torch.utils.data.Dataset):
    """Shared-``dataset.jsonl`` utterances → (token ids, Vocos fbank)."""

    def __init__(self, dataset_paths: List[Path], sample_rate: int = 24000,
                 source_sample_rate: Optional[int] = None,
                 max_phoneme_ids: Optional[int] = None,
                 cache_features: bool = True):
        from phoonnx_train.vits.dataset import PhoonnxDataset
        from phoonnx_train.zipvoice.feature import VocosFbank, VocosFbankConfig

        jsonl_paths = []
        for p in dataset_paths:
            p = Path(p)
            jsonl_paths.append(p / "dataset.jsonl" if p.is_dir() else p)
        self._inner = PhoonnxDataset(jsonl_paths,
                                     max_phoneme_ids=max_phoneme_ids)
        self.sample_rate = sample_rate
        self.source_sample_rate = source_sample_rate or sample_rate
        self.cache_features = cache_features
        self.fbank = VocosFbank(VocosFbankConfig(sampling_rate=sample_rate))

    def __len__(self) -> int:
        return len(self._inner)

    def _features(self, utt) -> torch.Tensor:
        import numpy as np

        cache = Path(str(utt.audio_norm_path)).with_suffix(
            f".zipvoice-fbank-{self.sample_rate}.npy")
        if self.cache_features and cache.is_file():
            return torch.from_numpy(np.load(cache))
        audio = torch.load(utt.audio_norm_path)  # normalized audio tensor
        if audio.dim() > 1:
            audio = audio.reshape(-1)
        if self.source_sample_rate != self.sample_rate:
            import torchaudio
            audio = torchaudio.functional.resample(
                audio, self.source_sample_rate, self.sample_rate)
        feats = self.fbank.extract(audio, self.sample_rate)  # (T, n_mels)
        if self.cache_features:
            try:
                np.save(cache, feats.numpy())
            except OSError:
                pass
        return feats

    def __getitem__(self, idx: int):
        utt = self._inner.utterances[idx]
        return list(utt.phoneme_ids), self._features(utt)


def collate_zipvoice(batch):
    tokens = [b[0] for b in batch]
    feats = [b[1] for b in batch]
    lens = torch.tensor([f.size(0) for f in feats], dtype=torch.int64)
    max_len = int(lens.max())
    dim = feats[0].size(1)
    features = torch.zeros(len(batch), max_len, dim)
    for i, f in enumerate(feats):
        features[i, :f.size(0)] = f
    return tokens, features, lens


# ----------------------------------------------------------------------
# LightningModule
# ----------------------------------------------------------------------

class ZipVoiceModule(pl.LightningModule):
    """Lightning port of upstream ``train_zipvoice.py``'s loop."""

    def __init__(self, num_symbols: int, sample_rate: int = 24000,
                 source_sample_rate: Optional[int] = None,
                 dataset: Optional[List[str]] = None,
                 batch_size: int = 8, num_workers: int = 2,
                 validation_split: float = 0.05,
                 max_phoneme_ids: Optional[int] = None,
                 model_params: Optional[Dict[str, Any]] = None,
                 base_lr: float = _TRAIN_DEFAULTS["base_lr"],
                 lr_batches: float = _TRAIN_DEFAULTS["lr_batches"],
                 lr_epochs: float = _TRAIN_DEFAULTS["lr_epochs"],
                 condition_drop_ratio: float = _TRAIN_DEFAULTS["condition_drop_ratio"],
                 clipping_scale: float = _TRAIN_DEFAULTS["clipping_scale"],
                 **_ignored: Any):
        super().__init__()
        from phoonnx_train.zipvoice.model import ZipVoice

        self.save_hyperparameters()
        params = dict(model_params or {})
        params.setdefault("vocab_size", num_symbols)
        self.model = ZipVoice(**params)
        self._dataset_paths = [Path(p) for p in (dataset or [])]
        self._train_set = None
        self._val_set = None

    # ------------------------------------------------------------------
    def setup(self, stage: Optional[str] = None):
        if self._train_set is not None or not self._dataset_paths:
            return
        full = ZipVoiceDataset(
            self._dataset_paths, sample_rate=self.hparams.sample_rate,
            source_sample_rate=self.hparams.source_sample_rate,
            max_phoneme_ids=self.hparams.max_phoneme_ids)
        n_val = max(1, int(len(full) * self.hparams.validation_split)) \
            if len(full) > 1 else 0
        n_train = len(full) - n_val
        gen = torch.Generator().manual_seed(1234)
        if n_val:
            self._train_set, self._val_set = torch.utils.data.random_split(
                full, [n_train, n_val], generator=gen)
        else:
            self._train_set, self._val_set = full, None

    def _loader(self, ds, shuffle: bool):
        kwargs: Dict[str, Any] = dict(
            batch_size=self.hparams.batch_size, shuffle=shuffle,
            drop_last=shuffle, collate_fn=collate_zipvoice,
            num_workers=self.hparams.num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=self.hparams.num_workers > 0)
        if self.hparams.num_workers > 0:
            kwargs["prefetch_factor"] = 4
        return torch.utils.data.DataLoader(ds, **kwargs)

    def train_dataloader(self):
        return self._loader(self._train_set, shuffle=True)

    def val_dataloader(self):
        if self._val_set is None:
            return None
        return self._loader(self._val_set, shuffle=False)

    # ------------------------------------------------------------------
    def _fm_loss(self, batch, is_training: bool) -> torch.Tensor:
        tokens, features, features_lens = batch
        b = features.size(0)
        noise = torch.randn_like(features)
        if is_training:
            t = torch.rand(b, 1, 1, device=features.device)
        else:
            # deterministic time grid for stable validation numbers
            t = (torch.arange(b, device=features.device) / max(b, 1)) \
                .view(b, 1, 1)
        return self.model(
            tokens=tokens, features=features, features_lens=features_lens,
            noise=noise, t=t,
            condition_drop_ratio=(self.hparams.condition_drop_ratio
                                  if is_training else 0.0))

    def training_step(self, batch, batch_idx):
        from phoonnx_train.zipvoice.common import set_batch_count
        set_batch_count(self.model, float(self.global_step))
        loss = self._fm_loss(batch, is_training=True)
        self.log("train/fm_loss", loss, prog_bar=True,
                 batch_size=batch[1].size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._fm_loss(batch, is_training=False)
        self.log("val_loss", loss, prog_bar=True, batch_size=batch[1].size(0))

    def configure_optimizers(self):
        from phoonnx_train.zipvoice.lr_scheduler import Eden
        from phoonnx_train.zipvoice.optim import ScaledAdam

        params = [{"params": list(self.model.parameters()),
                   "names": [n for n, _ in self.model.named_parameters()]}]
        opt = ScaledAdam(params, lr=self.hparams.base_lr,
                         clipping_scale=self.hparams.clipping_scale)
        sched = Eden(opt, lr_batches=self.hparams.lr_batches,
                     lr_epochs=self.hparams.lr_epochs)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def on_train_epoch_start(self):
        sched = self.lr_schedulers()
        if sched is not None and hasattr(sched, "step_epoch"):
            sched.step_epoch(self.current_epoch)

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step_batch(self.global_step)


# ----------------------------------------------------------------------
# ONNX export (upstream onnx_export.py wrappers, verbatim math)
# ----------------------------------------------------------------------

class _OnnxTextModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.embed = model.embed
        self.text_encoder = model.text_encoder
        self.pad_id = model.pad_id

    def forward(self, tokens, prompt_tokens, prompt_features_len, speed):
        cat_tokens = torch.cat([prompt_tokens, tokens], dim=1)
        cat_tokens = torch.nn.functional.pad(cat_tokens, (0, 1),
                                             value=self.pad_id)
        tokens_len = cat_tokens.shape[1] - 1
        padding_mask = (torch.arange(tokens_len + 1) == tokens_len).unsqueeze(0)

        embed = self.embed(cat_tokens)
        embed = self.text_encoder(x=embed, t=None, padding_mask=padding_mask)

        features_len = torch.ceil(
            (prompt_features_len / prompt_tokens.shape[1] * tokens_len / speed)
        ).to(dtype=torch.int64)
        token_dur = torch.div(features_len, tokens_len,
                              rounding_mode="floor").to(dtype=torch.int64)
        # rank-0 (see upstream onnx_export.py: rank-1 scalars break ORT Concat)
        token_dur = token_dur.reshape(())
        features_len = features_len.reshape(())

        text_condition = embed[:, :-1, :].unsqueeze(2).expand(-1, -1, token_dur, -1)
        text_condition = text_condition.reshape(embed.shape[0], -1, embed.shape[2])
        text_condition = torch.cat(
            [text_condition,
             embed[:, -1:, :].expand(-1, features_len - text_condition.shape[1], -1)],
            dim=1)
        return text_condition


class _OnnxFlowMatchingModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.fm_decoder = model.fm_decoder
        self.model_func = model.forward_fm_decoder
        self.feat_dim = model.feat_dim

    def forward(self, t, x, text_condition, speech_condition, guidance_scale):
        x = x.repeat(2, 1, 1)
        text_condition = torch.cat(
            [torch.zeros_like(text_condition), text_condition], dim=0)
        speech_condition = torch.cat(
            [torch.where(t > 0.5, torch.zeros_like(speech_condition),
                         speech_condition),
             speech_condition], dim=0)
        guidance_scale = torch.where(t > 0.5, guidance_scale,
                                     guidance_scale * 2.0)
        data_uncond, data_cond = self.model_func(
            t=t, xt=x, text_condition=text_condition,
            speech_condition=speech_condition).chunk(2, dim=0)
        return (1 + guidance_scale) * data_cond - guidance_scale * data_uncond


def _add_meta(path: Path, meta: Dict[str, str]) -> None:
    import onnx

    model = onnx.load(str(path))
    while len(model.metadata_props):
        model.metadata_props.pop()
    for key, value in meta.items():
        prop = model.metadata_props.add()
        prop.key, prop.value = key, str(value)
    onnx.save(model, str(path))


# ----------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------

class ZipVoiceTrainingEngine(BaseTrainingEngine):
    """Flow-matching (ZipVoice) training engine."""

    def create_model(self, config: TrainingEngineConfig,
                     dataset_paths: List[Path], **kwargs: Any) -> pl.LightningModule:
        extra = dict(config.extra)
        quality = extra.pop("quality", "base")
        preset = dict(_QUALITY_PRESETS.get(quality, {}))
        model_params = {**preset, **extra.pop("model_params", {})}
        for key in list(extra):
            if key in _MODEL_KEYS:
                model_params[key] = extra.pop(key)
        return ZipVoiceModule(
            num_symbols=config.num_symbols,
            sample_rate=24000,  # ZipVoice features are defined at 24 kHz
            source_sample_rate=config.sample_rate,
            dataset=[str(p) for p in dataset_paths],
            model_params=model_params,
            **extra, **kwargs)

    def export_onnx(self, checkpoint_path: Path, config_path: Path,
                    output_dir: Path, **kwargs: Any) -> Path:
        checkpoint_path = Path(checkpoint_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        module = ZipVoiceModule.load_from_checkpoint(
            str(checkpoint_path), map_location="cpu", dataset=None)
        model = module.model.eval()
        # swap training-only scaled modules (SwooshL/R, balancers, ...) for
        # export-friendly equivalents, as upstream onnx_export.py
        from phoonnx_train.zipvoice.scaling_converter import \
            convert_scaled_to_non_scaled
        convert_scaled_to_non_scaled(model, inplace=True, is_onnx=True)

        import inspect
        export_kwargs: Dict[str, Any] = {}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False

        # text encoder graph
        text_model = _OnnxTextModel(model).eval()
        tokens = torch.tensor([[2, 3, 4, 5]], dtype=torch.int64)
        prompt_tokens = torch.tensor([[0, 1]], dtype=torch.int64)
        prompt_features_len = torch.tensor(10, dtype=torch.int64)
        speed = torch.tensor(1.0, dtype=torch.float32)
        text_path = output_dir / "text_encoder.onnx"
        # check_trace=False: the graph is shape-dynamic (token-duration
        # expand); the exported ONNX is validated by running it instead
        traced = torch.jit.trace(
            text_model, (tokens, prompt_tokens, prompt_features_len, speed),
            check_trace=False)
        torch.onnx.export(
            traced, (tokens, prompt_tokens, prompt_features_len, speed),
            str(text_path), verbose=False, opset_version=_ONNX_OPSET,
            input_names=["tokens", "prompt_tokens", "prompt_features_len",
                         "speed"],
            output_names=["text_condition"],
            dynamic_axes={"tokens": {0: "N", 1: "T"},
                          "prompt_tokens": {0: "N", 1: "T"},
                          "text_condition": {0: "N", 1: "T"}},
            **export_kwargs)
        _add_meta(text_path, {"version": "1",
                              "comment": "ZipVoice text encoder",
                              "use_espeak": "1"})

        # flow-matching decoder graph (CFG folded in, as upstream)
        fm_model = _OnnxFlowMatchingModel(model).eval()
        feat_dim = model.feat_dim
        seq_len = 200
        t = torch.tensor(0.5, dtype=torch.float32)
        x = torch.randn(1, seq_len, feat_dim)
        cond = torch.randn(1, seq_len, feat_dim)
        speech = torch.randn(1, seq_len, feat_dim)
        guidance = torch.tensor(1.0, dtype=torch.float32)
        fm_path = output_dir / "fm_decoder.onnx"
        traced = torch.jit.trace(fm_model, (t, x, cond, speech, guidance),
                                 check_trace=False)
        torch.onnx.export(
            traced, (t, x, cond, speech, guidance), str(fm_path),
            verbose=False, opset_version=_ONNX_OPSET,
            input_names=["t", "x", "text_condition", "speech_condition",
                         "guidance_scale"],
            output_names=["v"],
            dynamic_axes={"x": {0: "N", 1: "T"},
                          "text_condition": {0: "N", 1: "T"},
                          "speech_condition": {0: "N", 1: "T"},
                          "v": {0: "N", 1: "T"}},
            **export_kwargs)
        _add_meta(fm_path, {
            "version": "1", "comment": "ZipVoice flow-matching decoder",
            "feat_dim": str(feat_dim), "sample_rate": "24000",
            "n_fft": "1024", "hop_length": "256", "window_length": "1024",
            "num_mels": "100"})

        # phoneme map for the adapter, if the dataset config is available
        if Path(config_path).is_file():
            with open(config_path, "r", encoding="utf-8") as fh:
                dataset_config = json.load(fh)
            (output_dir / "config.json").write_text(json.dumps({
                "engine": "zipvoice",
                "sample_rate": 24000,
                "num_mels": 100,
                "phoneme_id_map": dataset_config.get("phoneme_id_map", {}),
            }, ensure_ascii=False))
        return fm_path

    def quality_presets(self) -> Dict[str, Dict[str, Any]]:
        return _QUALITY_PRESETS

    def load_checkpoint(self, model: pl.LightningModule, checkpoint_path: Path,
                        **kwargs: Any) -> pl.LightningModule:
        ckpt = torch.load(checkpoint_path, map_location="cpu",
                          weights_only=True)
        state = ckpt.get("state_dict", ckpt.get("model", ckpt))
        stripped = {}
        for k, v in state.items():
            for prefix in ("model.", "module."):
                if k.startswith(prefix):
                    k = k[len(prefix):]
            stripped[k] = v
        model_state = model.model.state_dict()
        filtered = {k: v for k, v in stripped.items()
                    if k in model_state and v.shape == model_state[k].shape}
        model.model.load_state_dict(filtered, strict=False)
        LOG.info("loaded %d/%d tensors from %s", len(filtered),
                 len(model_state), checkpoint_path)
        return model
