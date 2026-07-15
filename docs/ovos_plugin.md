# OVOS Plugin

phoonnx ships with a TTS plugin for the [OpenVoiceOS](https://openvoiceos.com/) ecosystem via `PhoonnxTTSPlugin`.


## Configuration

In your OpenVoiceOS `mycroft.conf` or skills config, set:

```json
{
  "tts": {
    "module": "phoonnx",
    "phoonnx": {
      "lang": "en-US",
      "voice": "OpenVoiceOS/pipertts_en-US_miro"
    }
  }
}
```

If `voice` is omitted or set to `"default"`, the plugin selects a default voice for the configured language.

### Multi-speaker voices

Some models bundle several speakers in one voice (e.g. the Catalan multiaccent
matxa model `OpenVoiceOS/matxa-cat-multiaccent-wavenext`, which carries the four
dialects × two genders). Pick a speaker with `speaker_id` (an integer index) or
`speaker` (a name resolved against the model's `speaker_id_map`, given bare or
accent-qualified). `speaker_id` wins if both are set; single-speaker voices
ignore both.

```json
{
  "tts": {
    "module": "ovos-tts-plugin-phoonnx",
    "ovos-tts-plugin-phoonnx": {
      "voice": "OpenVoiceOS/matxa-cat-multiaccent-wavenext",
      "speaker_id": 3
    }
  }
}
```

For the Catalan multiaccent model the indices are: `quim` 0 / `olga` 1 (balear),
`grau` 2 / `elia` 3 (central), `pere` 4 / `emma` 5 (nord-occidental),
`lluc` 6 / `gina` 7 (valencià).

### Execution providers

`onnx_providers` takes an ordered list of ONNX Runtime execution providers; the
first one available on the machine runs the models, with `CPUExecutionProvider`
always kept as a final fallback. Unset, providers come from the
`PHOONNX_ONNX_PROVIDERS` environment variable or are auto-detected.

```json
{
  "tts": {
    "module": "ovos-tts-plugin-phoonnx",
    "ovos-tts-plugin-phoonnx": {
      "onnx_providers": ["ROCMExecutionProvider", "CPUExecutionProvider"]
    }
  }
}
```

Running on a GPU needs the matching ONNX Runtime build (`onnxruntime-rocm`,
`onnxruntime-gpu`, `onnxruntime-directml`, ...) — see
[configuration.md](configuration.md#execution-providers).

### Audio super-resolution

An optional `super_resolution` block upscales synthesized audio to 48 kHz after
synthesis, using [`audiosronnx`](https://github.com/TigreGotico/audiosronnx)
(pure-ONNX, no torch at runtime). It is **off by default** — when disabled the
plugin streams audio unchanged; when enabled the full signal is collected,
upscaled, then returned.

```json
{
  "tts": {
    "module": "ovos-tts-plugin-phoonnx",
    "ovos-tts-plugin-phoonnx": {
      "super_resolution": {"enabled": true, "engine": "novasr"}
    }
  }
}
```

The default engine is `novasr`, which extends the high band in a way that tracks
the speech harmonics and sounds natural on TTS output. Other engines are
available (`lavasr`, `hifiganbwe`, `apbwe`) — see the
[audiosronnx](https://github.com/TigreGotico/audiosronnx) engine table — but
`lavasr` tends to add audible high-frequency noise on already-wideband (≥22 kHz)
TTS voices, so it is better suited to genuinely low-rate inputs. Super-resolution
gives the biggest quality win on low-sample-rate voices, where there is a real
missing band to reconstruct.

Install the extra (pulls `audiosronnx`, which fetches its models from HuggingFace
on first use):

```bash
pip install phoonnx[audiosr]
```

If `super_resolution` is enabled but `audiosronnx` is not installed, the plugin
logs a warning and falls back to the native (un-upscaled) path.

The upscaling lives in the core `TTSVoice`, so it also applies to direct library
use — set `super_resolution` on the `SynthesisConfig`:

```python
from phoonnx.config import SynthesisConfig
from phoonnx.voice import TTSVoice

voice = TTSVoice.load("model.onnx", "config.json")
cfg = SynthesisConfig(super_resolution={"enabled": True, "engine": "novasr"})
for chunk in voice.synthesize("hello", cfg):
    ...  # chunk.sample_rate is 48000
```

## How It Works

`PhoonnxTTSPlugin` extends the `ovos-plugin-manager` `TTS` base class. On initialization, it:

1. Creates a `TTSModelManager` and loads the local voice cache
2. Merges in default bundled voices
3. Loads the configured voice (or the default voice for the language) into memory

### Voice Caching

Loaded voices are cached in memory (`self.voices` dict) to avoid re-loading on every utterance. The first call for a new voice ID triggers a download if needed.

### Refreshing Voices

Call `refresh_voices()` to reload the voice list from the model manager:

```python
plugin.refresh_voices(force=True)
```

## Plugin Class Reference

```python
from phoonnx.opm import PhoonnxTTSPlugin

plugin = PhoonnxTTSPlugin(config={
    "lang": "gl-ES",
    "voice": "OpenVoiceOS/phoonnx_gl-ES_miro_unicode",
})
```

## Key methods:

| Method | Description |
|--------|-------------|
| `get_tts(utterance, wav_file)` | Synthesize utterance and write to WAV file path |
| `get_default_voice(lang)` | Returns the default `TTSModelInfo` for a language |
| `refresh_voices(force=False)` | Refresh the voice catalog from the model manager |

## Supported Voices

All voices available through `TTSModelManager` are accessible to the plugin. Run the CLI to see available options:

```bash
phoonnx_cli.py update-cache
phoonnx_cli.py list-voices --lang en-US
```
