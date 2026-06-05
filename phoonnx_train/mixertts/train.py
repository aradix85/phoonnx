"""Mixer-TTS training CLI (Lightning).

Expects a preprocessed dataset directory with ``wavs/``, ``metadata.txt`` and a
``pitch/`` dir of precomputed pitch (see the upstream phonemize/pitch step). The
three quality tiers map to the symbol-embedding dim (1.74M / 3.17M / 20.6M params).
"""
import logging

import click
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from phoonnx_train.mixertts.lightning import MixerTTSModel

_LOGGER = logging.getLogger(__package__)

_DIM = {"x-low": 80, "medium": 128, "high": 384}


@click.command(context_settings=dict(ignore_unknown_options=True))
@click.option("--dataset-dir", required=True, type=click.Path(exists=True, file_okay=False),
              help="Preprocessed dataset dir (wavs/, metadata.txt, pitch/)")
@click.option("--quality", default="medium", type=click.Choice(list(_DIM)),
              help="Model size: x-low=1.74M, medium=3.17M, high=20.6M")
@click.option("--batch-size", default=16, type=int)
@click.option("--max-epochs", default=1000, type=int)
@click.option("--learning-rate", default=1e-4, type=float)
@click.option("--train-gan/--no-gan", default=True, help="LSGAN PatchDiscriminator refinement")
@click.option("--n-speakers", default=1, type=int)
@click.option("--num-workers", default=4, type=int)
@click.option("--checkpoint-epochs", default=1, type=int)
@click.option("--accelerator", default="auto")
@click.option("--devices", default=1)
@click.option("--precision", default=32)
@click.option("--default-root-dir", type=click.Path(file_okay=False), default=None)
@click.option("--resume-from-checkpoint", default=None)
def main(dataset_dir, quality, batch_size, max_epochs, learning_rate, train_gan, n_speakers,
         num_workers, checkpoint_epochs, accelerator, devices, precision, default_root_dir,
         resume_from_checkpoint):
    model = MixerTTSModel(
        dataset_dir=dataset_dir, symbols_embedding_dim=_DIM[quality],
        n_speakers=max(n_speakers, 1), learning_rate=learning_rate, train_gan=train_gan,
        batch_size=batch_size, num_workers=num_workers)
    trainer = Trainer(
        max_epochs=max_epochs, accelerator=accelerator, devices=devices, precision=precision,
        default_root_dir=default_root_dir,
        callbacks=[ModelCheckpoint(every_n_epochs=checkpoint_epochs, save_top_k=-1, save_last=True)])
    trainer.fit(model, ckpt_path=resume_from_checkpoint)


if __name__ == "__main__":
    main()
