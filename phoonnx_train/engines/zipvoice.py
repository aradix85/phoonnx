"""ZipVoice training engine adapter — scaffolding, not a full backbone.

Registers ``"zipvoice"`` in the shared training-engine registry so the CLI
(``train.py --engine zipvoice``) recognizes the architecture and gives a
clear, actionable error instead of silently falling through to VITS or
failing on an unrelated attribute error.

Why this is scaffolding and not a full LightningModule: upstream ZipVoice
(https://github.com/k2-fsa/ZipVoice) trains its Zipformer + flow-matching
backbone through a ``lhotse``-based recipe distributed only via git clone.
The PyPI package literally named ``zipvoice`` is an unrelated empty
placeholder — installing it pulls in only a ``warnings.filterwarnings()``
call, no model code (verified 2026-07 by installing it into a clean venv
and inspecting ``dir(zipvoice)``). Vendoring the actual Zipformer encoder
is a project of its own scope; see ``docs/zipvoice.md`` for the fine-tuning
path this engine defers to instead (upstream repo + the
``k2-fsa/ZipVoice`` HF checkpoint, converted back with
``scripts/conversion/zipvoice/``).

What *is* implemented and tested here, independent of the backbone:

- :mod:`phoonnx_train.zipvoice.cfm` — the CFM training objective.
- :mod:`phoonnx_train.zipvoice.dataset` — in-context pair construction.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

if TYPE_CHECKING:
    import pytorch_lightning as pl

from phoonnx_train.engines.base import BaseTrainingEngine, TrainingEngineConfig

_LOG = logging.getLogger(__name__)

_NOT_IMPLEMENTED_MSG = (
    "The 'zipvoice' training engine does not vendor the ZipVoice Zipformer "
    "backbone (see phoonnx_train/engines/zipvoice.py module docstring and "
    "docs/zipvoice.md for why, and for the CFM loss + dataset-prep pieces "
    "that ARE implemented and tested). To fine-tune ZipVoice today:\n"
    "  1. git clone https://github.com/k2-fsa/ZipVoice and follow its "
    "     fine-tuning recipe, starting from the k2-fsa/ZipVoice checkpoint "
    "     on HuggingFace.\n"
    "  2. Convert the resulting checkpoint to the phoonnx ONNX runtime "
    "     convention with scripts/conversion/zipvoice/ (see its README.md), "
    "     the same conversion export_zipvoice_onnx.py-style scripts use to "
    "     produce the text_encoder / fm_decoder / mel graphs this repo's "
    "     ZipVoiceAdapter (phoonnx/engines/zipvoice.py) consumes.\n"
)

# Quality tier -> hyper-parameter overrides. Mirrors upstream ZipVoice /
# ZipVoice-Distill checkpoint sizes so a future full implementation has a
# ready-made preset table; unused until create_model() is implemented.
_QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "base": {
        "num_step": 16,
        "guidance_scale": 1.0,
        "feat_dim": 100,
    },
    "distill": {
        "num_step": 4,
        "guidance_scale": 1.0,
        "feat_dim": 100,
    },
}


class ZipVoiceTrainingEngine(BaseTrainingEngine):
    """Registers 'zipvoice'; fails loudly and informatively rather than
    pretending to train a model that isn't implemented."""

    def create_model(
        self,
        config: TrainingEngineConfig,
        dataset_paths: List[Path],
        **kwargs: Any,
    ) -> pl.LightningModule:
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    def export_onnx(
        self,
        checkpoint_path: Path,
        config_path: Path,
        output_dir: Path,
        **kwargs: Any,
    ) -> Path:
        raise NotImplementedError(_NOT_IMPLEMENTED_MSG)

    def quality_presets(self) -> Dict[str, Dict[str, Any]]:
        return _QUALITY_PRESETS
