# ZipVoice Engine

**ZipVoice** is a compact (~123M parameter) **flow-matching**, zero-shot
text-to-speech model from [k2-fsa](https://github.com/k2-fsa) (the team behind
sherpa-onnx / icefall / next-gen Kaldi). It does **in-context voice cloning**: given a
short reference clip *and its transcription*, it speaks new text in that voice with
state-of-the-art speaker similarity. It is phoonnx's first **iterative** engine — instead
of a single `tokens → graph → audio` pass, it runs a short ODE sampling loop over a
flow-matching vector field.

## Upstream

| | |
|---|---|
| Repo | <https://github.com/k2-fsa/ZipVoice> |
| Paper | *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching* — [arXiv:2506.13053](https://arxiv.org/abs/2506.13053) |
| Dialogue variant | *ZipVoice-Dialog* — [arXiv:2507.09318](https://arxiv.org/abs/2507.09318) |
| Languages | English, Chinese |
| ONNX weights | [`k2-fsa/ZipVoice`](https://huggingface.co/k2-fsa/ZipVoice) (text encoder + flow decoder), Vocos vocoder on HF |

## Architecture

ZipVoice pairs a **Zipformer** backbone (k2-fsa's efficient Transformer — the "Zip" in
ZipVoice) with **conditional flow matching**. Rather than a speaker encoder / d-vector,
cloning is **in-context (infilling)**: the reference mel + reference text are prepended
to the target, the model reconstructs the reference region and generates the target
region in the same voice. The reference's text is the alignment anchor between its audio
and phonemes.

Three ONNX graphs make up the runtime pipeline:

```
text  ─ espeak / pypinyin ─►  tokens ─┐
ref.wav ─► mel (VocosFbank) ──────────┤
                                       ▼
            text_encoder ─► text_condition ─┐
            speech_condition (prompt mel) ──┼─► fm_decoder ×N (Euler ODE) ─► mel ─► Vocos ─► audio
            x₀ ~ N(0,1) ────────────────────┘
```

### ONNX I/O

**`text_encoder`** — `tokens, prompt_tokens, prompt_features_len, speed → text_condition`

| Name | Type | Shape |
|---|---|---|
| `tokens` | int64 | `[1, T_text]` |
| `prompt_tokens` | int64 | `[1, T_prompt_text]` |
| `prompt_features_len` | int64 | scalar |
| `speed` | float32 | scalar |
| → `text_condition` | float32 | `[1, T, 100]` |

**`fm_decoder`** — the flow-matching vector field (classifier-free guidance is internal)

| Name | Type | Shape |
|---|---|---|
| `t` | float32 | scalar (current ODE time) |
| `x` | float32 | `[1, T, 100]` (current sample) |
| `text_condition` | float32 | `[1, T, 100]` |
| `speech_condition` | float32 | `[1, T, 100]` (prompt mel, padded) |
| `guidance_scale` | float32 | scalar |
| → `v` | float32 | `[1, T, 100]` (the vector field) |

**Vocos vocoder** — `mels[1, 100, T] → mag, x, y` (STFT coefficients, inverted by the
existing [`vocos` vocoder](vocoders.md) in the registry).

### The sampling loop

Flow matching integrates `x` from noise (`t=0`) to data (`t=1`):

```python
steps = linspace(0, 1, num_step + 1)
x = randn(1, T, 100)
for i in range(num_step):
    v = fm_decoder(t=steps[i], x, text_condition, speech_condition, guidance_scale)
    x = x + v * (steps[i+1] - steps[i])      # forward Euler
```

`num_step` defaults to **16** (configurable); **ZipVoice-Distill** is trained for few-step
sampling and runs well at **4–8**.

### The mel front end

The reference mel is the yl4579/Vocos log-mel — `log(clamp(MelSpectrogram(24 kHz,
n_fft 1024, hop 256, n_mels 100, power=1), 1e-7))` — reimplemented in
`scripts/conversion/zipvoice/export_mel.py` as a conv1d-DFT ONNX so the runtime needs no
torch (numerically identical to torchaudio, cosine 1.0).

> **Two normalization constants matter.** The prompt wav is RMS-normalized to
> `target_rms = 0.1` before the mel, and the model works in feature space scaled by
> `feat_scale = 0.1` — the prompt mel is multiplied by it and the generated mel is
> **divided** by it before the vocoder. Both are handled inside the adapter.

## The adapter

`ZipVoiceAdapter` (`phoonnx/engines/zipvoice.py`) overrides
`BaseOnnxAdapter.synthesize()` — the hook that lets an engine replace the default
single-graph `build_feed_dict → run → parse_outputs` with its own multi-ONNX loop. The
voice's primary session is the `fm_decoder`; the mel + text-encoder graphs and the Vocos
vocoder are loaded from `engine_params` in `configure()`:

```python
engine_params = {
    "text_encoder_path": "text_encoder.onnx",
    "mel_path": "zipvoice_mel.onnx",
    "vocoder_path": "vocos_24khz.onnx",
    "vocoder_type": "vocos",
}
```

## Cloning

ZipVoice is an in-context engine, so it needs the reference **and its transcription**:

```python
voice.synthesize("A line the reference never spoke.", SynthesisConfig(
    speaker_reference="alice.wav",
    speaker_reference_text="hello, this is the reference clip",
    speaker_reference_lang="en",   # set for a non-target-language reference
))
```

See [Voice Cloning](cloning.md) for the full API, cross-lingual cloning, and how it
contrasts with the d-vector engines (YourTTS, StyleTTS2).

## Variants

| Variant | Notes |
|---|---|
| **ZipVoice** | base flow-matching model (`num_step` ~16) |
| **ZipVoice-Distill** | distilled for few-step sampling (`num_step` 4–8), minimal quality loss |
| **ZipVoice-Dialog** | two-party spoken-dialogue generation ([arXiv:2507.09318](https://arxiv.org/abs/2507.09318)) |

## Training

**Status: scaffolding, not a working trainer.** `phoonnx_train --engine zipvoice`
registers and fails with a clear `NotImplementedError` pointing at the fine-tuning path
below, instead of silently no-oping or producing a checkpoint that looks trained but
isn't. Two pieces the eventual full engine needs *are* implemented and unit-tested —
see below — the missing piece is the Zipformer backbone itself.

### Why there's no full engine yet

Every other phoonnx training engine (`phoonnx_train/engines/vits.py`, …) wraps a
LightningModule for its architecture, vendored or pip-installed. ZipVoice doesn't fit
either path cleanly:

- The PyPI package literally named `zipvoice` is **not** k2-fsa's model — installing it
  (`pip install zipvoice`) pulls in only a two-line `__init__.py`
  (`warnings.filterwarnings(...)`), no training or model code at all. It is an
  unrelated placeholder, not a broken or outdated release.
- The real upstream, [k2-fsa/ZipVoice](https://github.com/k2-fsa/ZipVoice), ships its
  training recipe as a git-clone-only repo built on `lhotse` (dataset manifests),
  `piper_phonemize`, and a Zipformer encoder implementation with no independent
  package boundary from the rest of the recipe. It does **not**, contrary to older
  Icefall-family recipes, require `k2`/`icefall` themselves — but pulling in `lhotse` +
  its manifest/webdataset pipeline as a `pyproject.toml` dependency of phoonnx would
  mean carrying a second, incompatible dataset abstraction alongside
  `phoonnx_train/preprocess.py`'s own `dataset.jsonl` pipeline, and a git-ref
  dependency breaks `pip`/`uv` installability and PyPI publishing for phoonnx itself.
  Vendoring the Zipformer + flow-matching backbone into pure `torch` (no `lhotse`) is a
  substantial, separate undertaking — larger than the scope of the PR that introduced
  this scaffolding.

Given that, and that **fine-tuning from the released 123M checkpoint** (not training
from scratch) is the realistic use case, the recommended path today is to fine-tune
with upstream directly and bring the result back into phoonnx through the existing
conversion path — not to wait on a phoonnx-native trainer.

### What's implemented

- **`phoonnx_train/zipvoice/cfm.py`** — the conditional flow-matching (CFM) objective
  ZipVoice trains with (`sample_flow_path`, `cfm_loss`), as a standalone,
  architecture-agnostic `torch` function: `model(x_t, t, cond) -> v_t`, straight-line
  (optimal-transport) probability path, optional padding mask. This is the same math as
  the `fm_decoder` ODE loop in `phoonnx/engines/zipvoice.py`'s adapter, just the
  training-time counterpart instead of the inference-time integrator.
- **`phoonnx_train/zipvoice/dataset.py`** — in-context (infilling) pair construction:
  `build_in_context_pairs()` turns a speaker's utterances into `(reference, target)`
  chunks, either by splitting a single utterance (`strategy="split"`) or pairing
  consecutive same-speaker utterances (`strategy="cross"`) — matching how ZipVoice's
  reference-conditioned objective consumes data, without depending on the actual
  encoder.
- **`phoonnx_train/engines/zipvoice.py`** — registers `"zipvoice"` in the training
  engine registry (`phoonnx_train.engines.get_engine("zipvoice")`,
  `list_engines()`), with a `quality_presets()` table (`base` / `distill`, mirroring the
  upstream checkpoint variants) ready for a future full implementation.
  `create_model()` / `export_onnx()` raise `NotImplementedError` with the fine-tuning
  path below, rather than a bare/opaque error.

### Fine-tuning from the released checkpoint (recommended path today)

1. `git clone https://github.com/k2-fsa/ZipVoice` and follow its fine-tuning recipe,
   initializing from the `k2-fsa/ZipVoice` checkpoint on HuggingFace (not from scratch).
2. Prepare your fine-tuning data in upstream's `lhotse` manifest format (reference +
   target text/audio pairs — the same in-context framing
   `phoonnx_train/zipvoice/dataset.py` models, just in their manifest shape rather than
   phoonnx's `dataset.jsonl`).
3. Run upstream's training entry point to produce a fine-tuned checkpoint.
4. Export to the phoonnx ONNX runtime convention with `scripts/conversion/zipvoice/`
   (see its `README.md`) — the same `text_encoder` / `fm_decoder` / mel graphs
   `ZipVoiceAdapter` (`phoonnx/engines/zipvoice.py`) already consumes at inference time.
5. Point a phoonnx voice config's `engine_params` at the exported graphs (see
   [The adapter](#the-adapter) above) — no phoonnx-side training code is on the path
   from a fine-tuned checkpoint to a usable voice.

### Downstream config

Nothing changes for inference/downstream consumers: a ZipVoice voice — whether the
stock HF checkpoint or a fine-tune produced via the path above — is configured exactly
as described in [The adapter](#the-adapter) and [Cloning](cloning.md); training status
has no bearing on the runtime `engine_params` shape.
