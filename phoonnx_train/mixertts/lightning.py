"""
Mixer-TTS training as a PyTorch-Lightning module.

Wraps the (vendored) Mixer-TTS model — which carries its own training forward and
``_metrics`` (mel / duration / pitch / energy / CTC / binarization losses with an
unsupervised aligner) — plus an optional LSGAN PatchDiscriminator on mel chunks,
following nipponjo/mixer-tts-pytorch. Uses manual optimization (two optimizers)
like the upstream GAN loop.
"""
from typing import Any, Dict, Optional

import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from phoonnx_train.mixertts.models.mixer_tts.mixer_tts import MixerTTSModel as _MixerTTS
from phoonnx_train.mixertts.models.mixer_tts.modules.data_function import TTSCollate, batch_to_gpu
from phoonnx_train.mixertts.models.common.loss import (
    PatchDiscriminator, extract_chunks, calc_feature_match_loss)
from phoonnx_train.mixertts.models.symbols import symbols
from phoonnx_train.mixertts.utils.lj_dataset import DynBatchDataset


class MixerTTSModel(pl.LightningModule):
    def __init__(
        self,
        dataset_dir: str = "",
        net_config: Optional[Dict[str, Any]] = None,
        symbols_embedding_dim: int = 384,
        n_speakers: int = 16,
        n_emotions: int = 16,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-6,
        train_gan: bool = True,
        gan_chunk_len: int = 128,
        batch_size: int = 16,
        num_workers: int = 4,
        bin_loss_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        nc = dict(net_config or {})
        nc.update(num_tokens=len(symbols), padding_idx=0,
                  symbols_embedding_dim=symbols_embedding_dim,
                  n_speakers=n_speakers, n_emotions=n_emotions)
        self.model = _MixerTTS(**nc)
        # binarization loss ramps in via on_train_epoch_start (hard
        # attention against a still-random soft alignment destabilizes the
        # aligner); bin_loss_scale is the post-warmup ceiling
        self.model.add_bin_loss = False
        self.model.bin_loss_scale = 0.0
        self._bin_loss_max_scale = bin_loss_scale
        self.train_gan = train_gan
        self.critic = PatchDiscriminator(1, 32) if train_gan else None
        self.tar_len = gan_chunk_len

    def on_train_epoch_start(self):
        # the vendored model defines this schedule but is a plain nn.Module,
        # so Lightning never calls its hook — drive it from here
        import numpy as np

        max_epochs = max(1, self.trainer.max_epochs or 1)
        start_epoch = int(np.ceil(self.model.bin_loss_start_ratio * max_epochs))
        if not self.model.add_bin_loss and self.current_epoch >= start_epoch:
            self.model.add_bin_loss = True
        if self.model.add_bin_loss:
            self.model.bin_loss_scale = self._bin_loss_max_scale * min(
                (self.current_epoch - start_epoch)
                / self.model.bin_loss_warmup_epochs, 1.0)

    # inference / export hook
    def forward(self, x, pace=1.0, speaker=0, emotion=0):
        return self.model.infer(x, pace=pace, speaker=speaker, emotion=emotion)

    def export_onnx(self, output_path, opset_version: int = 15):
        """Export the ONNX graph the MixerTTSAdapter consumes:
        text + pace + speaker + emotion + pitch_mul + pitch_add -> mel."""
        import inspect

        model = self.model.eval()

        class _ExportWrapper(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, text, pace, speaker, emotion, pitch_mul,
                        pitch_add):
                text_mask = (text != self.m.tokenizer_pad).unsqueeze(2)

                def pitch_transform(pitch, lens, mean, std):
                    return pitch * pitch_mul + pitch_add

                spect = self.m.infer(
                    text=text, text_mask=text_mask, pace=pace,
                    speaker=speaker, emotion=emotion,
                    pitch_transform=pitch_transform)
                return spect.transpose(1, 2).to(torch.float)

        wrapper = _ExportWrapper(model).eval()
        text = torch.randint(1, model.tokenizer_pad + 32, (1, 20),
                             dtype=torch.long)
        args = (text,
                torch.ones(1), torch.zeros(1, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int64), torch.ones(1),
                torch.zeros(1))
        export_kwargs = {}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(
                wrapper, args, str(output_path), verbose=False,
                opset_version=opset_version,
                input_names=["text", "pace", "speaker", "emotion",
                             "pitch_mul", "pitch_add"],
                output_names=["mel"],
                dynamic_axes={"text": {0: "batch", 1: "tokens"},
                              "mel": {0: "batch", 2: "frames"}},
                **export_kwargs)
        return output_path

    def _generator_metrics(self, batch):
        (text, text_len, mel, mel_len, pitch, energy, speaker, emotion, attn_prior, _), _, _ = batch_to_gpu(batch)
        preds = self.model(text=text, text_len=text_len, pitch=pitch[:, 0], energy=energy,
                           spect=mel, spect_len=mel_len, attn_prior=attn_prior, lm_tokens=None,
                           speaker=speaker, emotion=emotion)
        pred_spect, _, pred_log_durs, pred_pitch, pred_energy, attn_soft, attn_logprob, attn_hard, attn_hard_dur = preds
        m = self.model._metrics(
            pred_durs=pred_log_durs, pred_pitch=pred_pitch, pred_energy=pred_energy,
            true_durs=attn_hard_dur, true_text_len=text_len, true_pitch=pitch[:, 0],
            true_energy=energy, true_spect=mel, pred_spect=pred_spect, true_spect_len=mel_len,
            attn_logprob=attn_logprob, attn_soft=attn_soft, attn_hard=attn_hard, attn_hard_dur=attn_hard_dur)
        return m[0], m[7], pred_spect, mel, mel_len  # loss, mel_loss, pred, target, lengths

    def training_step(self, batch, batch_idx):
        opts = self.optimizers()
        opt_g, opt_d = (opts if isinstance(opts, (list, tuple)) else (opts, None))
        gen_loss, mel_loss, pred_spect, mel, mel_len = self._generator_metrics(batch)

        if self.train_gan and opt_d is not None:
            tl = int(min(mel_len.min().item(), self.tar_len))
            ofx = (torch.rand(mel_len.size(), device=self.device) * (mel_len + tl / 2) - tl / 2) \
                .clamp(mel_len * 0, mel_len - tl - 1).long()
            org = (extract_chunks(mel, ofx, mel_ids=None, chunk_len=tl).unsqueeze(1) + 4.5) / 2.5
            gen = (extract_chunks(pred_spect.transpose(1, 2), ofx, mel_ids=None, chunk_len=tl).unsqueeze(1) + 4.5) / 2.5
            # discriminator (LSGAN)
            d_org, fmaps_org = self.critic(org)
            d_gen, _ = self.critic(gen.detach())
            loss_d = 0.5 * (d_org - 1).square().mean() + 0.5 * d_gen.square().mean()
            opt_d.zero_grad(); self.manual_backward(loss_d)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1000.0); opt_d.step()
            # generator adversarial + feature match
            d_gen2, fmaps_gen = self.critic(gen)
            loss_g_adv = 0.5 * (d_gen2 - 1).square().mean()
            loss_fm = calc_feature_match_loss(fmaps_gen, fmaps_org)
            gen_loss = gen_loss + loss_g_adv + loss_fm
            self.log("loss_d", loss_d, prog_bar=True)

        opt_g.zero_grad(); self.manual_backward(gen_loss)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1000.0); opt_g.step()
        self.log_dict({"loss": gen_loss, "mel_loss": mel_loss}, prog_bar=True)
        return gen_loss

    def configure_optimizers(self):
        opt_g = torch.optim.AdamW(self.model.parameters(), lr=self.hparams.learning_rate,
                                  betas=(0.0, 0.99) if self.train_gan else (0.9, 0.98),
                                  weight_decay=self.hparams.weight_decay)
        if self.train_gan:
            opt_d = torch.optim.AdamW(self.critic.parameters(), lr=1e-4, betas=(0.0, 0.99),
                                      weight_decay=self.hparams.weight_decay)
            return [opt_g, opt_d]
        return opt_g

    def train_dataloader(self):
        ds = DynBatchDataset(
            audio_dir=f"{self.hparams.dataset_dir}/wavs",
            textfile_path=f"{self.hparams.dataset_dir}/metadata.txt",
            pitch_dir=f"{self.hparams.dataset_dir}/pitch",
            rms_db=None, f_cutoff=None)
        collate = TTSCollate()
        return DataLoader(ds, batch_size=1, collate_fn=lambda x: collate(x[0]),
                          shuffle=True, drop_last=True, num_workers=self.hparams.num_workers)
