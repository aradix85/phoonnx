"""ZipVoice training scaffolding.

ZipVoice (k2-fsa, arXiv:2506.13053) is a 123M flow-matching TTS with a
Zipformer text-audio backbone and in-context (infilling) zero-shot cloning.
The upstream training code (https://github.com/k2-fsa/ZipVoice) is a
``lhotse``/``piper_phonemize`` based recipe distributed only via git clone —
the ``zipvoice`` PyPI package is an unrelated empty placeholder (see
``docs/zipvoice.md`` for the verification). Vendoring the full Zipformer
backbone plus lhotse-based data pipeline is out of scope for a single PR.

What lives here instead, and is fully implemented and tested:

- :mod:`phoonnx_train.zipvoice.cfm` — the conditional flow-matching (CFM)
  objective ZipVoice trains with, as a standalone, architecture-agnostic
  torch loss. It works with any ``model(x_t, t, cond) -> v_t`` callable.
- :mod:`phoonnx_train.zipvoice.dataset` — in-context pair construction:
  turns a speaker's utterances into (reference, target) chunks the way
  ZipVoice's infilling objective consumes them.

The backbone (Zipformer encoder) itself is **not** implemented here — see
``phoonnx_train/engines/zipvoice.py`` and ``docs/zipvoice.md`` for the
recommended fine-tuning path (upstream ZipVoice repo, checkpoint from
``k2-fsa/ZipVoice`` on HuggingFace) and how the resulting checkpoint is
brought back into phoonnx via ``scripts/conversion/zipvoice/``.
"""
