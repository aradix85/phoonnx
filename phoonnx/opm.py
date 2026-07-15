# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import wave
from typing import Dict, List, Optional

import numpy as np
from ovos_utils.log import LOG
from ovos_plugin_manager.templates.tts import TTS

from phoonnx.model_manager import TTSModelManager, TTSModelInfo
from phoonnx.voice import TTSVoice, SynthesisConfig


class PhoonnxTTSPlugin(TTS):
    """Interface to Phoonnx TTS."""
    engines = {}

    def __init__(self, config=None):
        """
        Initialize the PhoonnxTTSPlugin and prepare its model manager and initial voice cache.
        
        Creates a TTSModelManager, loads models, merges default voices into the manager, and caches either the configured non-default voice or the default voice for the plugin language.
        
        Parameters:
        	config (dict | None): Optional configuration passed to the base TTS initializer.
        """
        super().__init__(config=config)
        # optional post-synthesis audio super-resolution (audiosronnx), loaded
        # lazily on first use and cached here. ``_sr_loaded`` guards the one-time
        # import/model load so a missing package or failed load is not retried
        # per-utterance; ``_sr_engine`` stays None when SR is off/unavailable.
        self._sr_engine = None
        self._sr_loaded = False

        self.model_manager = TTSModelManager()
        self.model_manager.load()
        self.model_manager.merge_default_voices()

        self.voices: Dict[str, TTSVoice] = {}
        if self.voice and self.voice != "default":
            self.voices[self.voice] = self.get_model(self.voice)
        else:
            default = self.get_default_voice(self.lang)
            self.voices[default.voice_id] = self.get_model(default.voice_id)

    def _cfg_opt(self, default, *keys):
        """
        Read a synthesis option from the plugin config, accepting any of the
        given key aliases.

        Historically some option keys drifted from what the docs advertise
        (e.g. ``noise-scale`` vs ``noise_scale``). The documented underscore
        names are listed first; legacy hyphenated names are kept as fallbacks
        so existing configs keep working.

        Parameters:
            default: Value returned when none of the keys are present.
            *keys (str): Config keys to try, in priority order.

        Returns:
            The first present config value, otherwise ``default``.
        """
        for key in keys:
            if key in self.config:
                return self.config[key]
        return default

    def _providers(self) -> Optional[List[str]]:
        """
        Read the ONNX Runtime execution providers from the plugin config.

        ``onnx_providers`` (or ``providers``) takes an ordered list, e.g.
        ``["ROCMExecutionProvider", "CPUExecutionProvider"]``; a bare string is
        accepted for a single provider. Unset, providers come from
        ``PHOONNX_ONNX_PROVIDERS`` or auto-detection.
        """
        providers = self._cfg_opt(None, "onnx_providers", "providers")
        if isinstance(providers, str):
            return [providers]
        return list(providers) if providers else None

    def _resolve_speaker(self, voice_info) -> Optional[int]:
        """
        Resolve the speaker index for multi-speaker voices from the plugin config.

        Accepts either ``speaker_id`` (an integer index, or its digit string) or
        ``speaker`` (a name resolved against the voice's ``speaker_id_map``). The
        name may be given bare (``"elia"``) or accent-qualified
        (``"central/elia"``); the trailing segment is tried when the full string
        is not a map key.

        Returns:
            int | None: The speaker index, or None for single-speaker voices /
            when nothing is configured (the engine then defaults to speaker 0).
        """
        spk = self._cfg_opt(None, "speaker_id", "speaker")
        if spk is None or isinstance(spk, bool):  # bools are ints in python
            return None
        if isinstance(spk, int):
            return spk
        if isinstance(spk, str):
            if spk.lstrip("-").isdigit():
                return int(spk)
            smap = getattr(voice_info.config, "speaker_id_map", None) or {}
            if spk in smap:
                return smap[spk]
            bare = spk.split("/")[-1]
            if bare in smap:
                return smap[bare]
            LOG.warning(f"Unknown speaker '{spk}' for voice "
                        f"{voice_info.voice_id}; known speakers: "
                        f"{sorted(smap.keys())}")
        return None

    def _load_super_resolution(self):
        """
        Lazily load the audio super-resolution engine when enabled in config.

        Reads the optional ``super_resolution`` block, e.g.::

            "super_resolution": {"enabled": false, "engine": "lavasr"}

        Off by default. When enabled, ``audiosronnx`` is imported lazily (phoonnx
        has no hard dependency on it) and the chosen engine is loaded once and
        cached on the instance. If the package is not installed or the engine
        fails to load, a warning is logged and None is returned so synthesis
        falls through to the voice's native sample rate instead of crashing.

        Returns:
            The loaded SR engine, or None when disabled/unavailable.
        """
        sr_cfg = self.config.get("super_resolution") or {}
        if not sr_cfg.get("enabled"):
            return None
        if self._sr_loaded:
            return self._sr_engine

        self._sr_loaded = True
        engine = sr_cfg.get("engine", "lavasr")
        try:
            from audiosronnx import load_sr
        except ImportError:
            LOG.warning(
                "super_resolution is enabled but audiosronnx is not installed; "
                "install the optional extra (pip install phoonnx[audiosr]). "
                "Falling back to the voice's native sample rate."
            )
            return None
        try:
            self._sr_engine = load_sr(engine=engine)
            LOG.info(f"Audio super-resolution enabled (engine={engine}); "
                     "output will be upscaled to 48 kHz")
        except Exception as exc:
            LOG.warning(f"Failed to load super-resolution engine '{engine}': "
                        f"{exc}. Falling back to the voice's native sample rate.")
            self._sr_engine = None
        return self._sr_engine

    @staticmethod
    def _write_float_wav(wav_file: str, audio: np.ndarray, sample_rate: int) -> None:
        """
        Write a mono float32 numpy array to ``wav_file`` as 16-bit PCM.

        Used by the super-resolution path, where the audio exists as a single
        upscaled array rather than being streamed chunk-by-chunk. The output
        sample rate is whatever SR returned (48 kHz), not a hardcoded value.
        """
        audio_int16 = np.clip(
            audio * 32767.0, -32767.0, 32767.0
        ).astype(np.int16)
        with wave.open(wav_file, "wb") as wav_out:
            wav_out.setframerate(sample_rate)
            wav_out.setsampwidth(2)
            wav_out.setnchannels(1)
            wav_out.writeframes(audio_int16.tobytes())

    def refresh_voices(self, force=False):
        """
        Refresh available voices from the model manager when none are loaded or when forcing an update.
        
        Parameters:
        	force (bool): If True, force a refresh even if voices are already present.
        """
        if not self.model_manager.voices or force:
            try:
                self.model_manager.merge_default_voices()
            except Exception as exc:
                LOG.warning(f"Voice refresh failed: {exc}")

    def get_default_voice(self, lang: str) -> TTSModelInfo:
        """
        Selects the default TTS model for the given language.
        
        Parameters:
        	lang (str): Language tag used to look up available voices (e.g., "en-US", "pt-PT").
        
        Returns:
        	TTSModelInfo: The first/default voice model info for the specified language.
        
        Raises:
        	ValueError: If no voices are available for the given language.
        """
        voices = self.model_manager.get_lang_voices(lang)
        if not voices:
            LOG.info(f"{lang} voices not found - refreshing voice list")
            self.refresh_voices(force=True)
            voices = self.model_manager.get_lang_voices(lang)
            if not voices:
                raise ValueError(f"No voices available for language: {lang}")
        return voices[0]

    def get_model(self, voice_id: str) -> TTSVoice:
        """
        Retrieve and cache the TTSVoice instance for a given voice identifier.
        
        Parameters:
            voice_id (str): Identifier of the voice to load.
        
        Returns:
            TTSVoice: The loaded voice model corresponding to `voice_id`.
        
        Raises:
            Exception: If `voice_id` is not found after refreshing available voices.
        """
        if voice_id in self.voices:
            return self.voices[voice_id]
        if voice_id not in self.model_manager.voices:
            LOG.info(f"{voice_id} not found - refreshing voice list")
            self.refresh_voices(force=True)
            if voice_id not in self.model_manager.voices:
                raise Exception(f"Unknown voice: {voice_id}")
        LOG.debug(f"Using voice: {voice_id}")
        self.voices[voice_id] = self.model_manager.voices[voice_id].load(providers=self._providers())
        return self.voices[voice_id]

    def get_tts(self, sentence, wav_file, lang=None, voice=None):
        """
        Synthesize the given text into speech and write the result to the specified WAV file.
        
        Parameters:
            sentence (str): Text to synthesize.
            wav_file (str): Path where the WAV audio will be written.
            lang (str, optional): Language hint used to select a default voice when `voice` is not provided.
            voice (str, optional): Specific voice identifier to use; treat `None` or `"default"` as no explicit selection.
        
        Returns:
            tuple: (`wav_file`, `phonemes`) where `wav_file` is the path to the written WAV file and `phonemes` is `None` when no phoneme output is produced.
        """
        if voice and voice != "default":
            # load first so the model manager is refreshed if the voice
            # isn't cached yet, then read its info (avoids a KeyError when a
            # configured voice hasn't been fetched before)
            model = self.get_model(voice)
            voice_info = self.model_manager.voices[voice]
        else:
            voice_info = self.get_default_voice(lang or self.lang)
            model = self.get_model(voice_info.voice_id)

        synth_params = SynthesisConfig(
            # speaker selection for multi-speaker voices (e.g. the Catalan
            # multiaccent matxa model). ``speaker_id`` (int) or ``speaker``
            # (name via the voice's speaker_id_map); ignored by single-speaker
            # voices, which only have speaker 0.
            speaker_id=self._resolve_speaker(voice_info),
            enable_phonetic_spellings=self._cfg_opt(
                voice_info.config.enable_phonetic_spellings
                if hasattr(voice_info.config, "enable_phonetic_spellings") else True,
                "enable_phonetic_spellings", "enable_phonetic_spelling"),
            add_diacritics=self._cfg_opt(
                voice_info.config.add_diacritics,  # arabic and hebrew only
                "add_diacritics"),
            noise_scale=self._cfg_opt(
                voice_info.config.noise_scale,  # generator noise
                "noise_scale", "noise-scale"),
            length_scale=self._cfg_opt(
                voice_info.config.length_scale,  # phoneme length
                "length_scale", "length-scale"),
            noise_w_scale=self._cfg_opt(
                voice_info.config.noise_w_scale,  # phoneme width noise
                "noise_w_scale", "noise_w", "noise-w"),
            # zero-shot voice cloning. A path to a reference wav; cloning engines turn
            # it into the conditioning signal. In-context engines (ZipVoice) also need
            # the reference's transcription + its language, e.g.:
            #   {"ref_wav": "/home/user/me.wav", "ref_text": "olá tudo bem",
            #    "ref_lang": "pt"}   ->   clone a Portuguese voice speaking English
            speaker_reference=self._cfg_opt(
                None, "speaker_reference", "ref_wav", "clone_voice"),
            speaker_reference_text=self._cfg_opt(
                None, "speaker_reference_text", "ref_text"),
            speaker_reference_lang=self._cfg_opt(
                None, "speaker_reference_lang", "ref_lang"),
        )
        sr = self._load_super_resolution()
        if sr is None:
            # default path — write the voice's native sample rate, unchanged
            with wave.open(wav_file, "wb") as wav_out:
                model.synthesize_wav(sentence, wav_out, synth_params)
            return wav_file, None

        # super-resolution path — collect the full synthesized signal, upscale it
        # to 48 kHz, then write. sentence_silence is 0s in synthesize_wav, so the
        # concatenation matches the streamed output exactly.
        chunks = list(model.synthesize(sentence, syn_config=synth_params))
        if not chunks:
            # nothing to synthesize; still emit a valid (empty) WAV
            self._write_float_wav(wav_file, np.zeros(0, dtype=np.float32),
                                  model.config.sample_rate)
            return wav_file, None

        audio = (chunks[0].audio_float_array if len(chunks) == 1
                 else np.concatenate([c.audio_float_array for c in chunks]))
        in_sr = chunks[0].sample_rate
        try:
            audio48k, out_sr = sr.upscale(audio.astype(np.float32), in_sr)
        except Exception as exc:
            LOG.warning(f"Super-resolution failed ({exc}); writing native "
                        f"{in_sr} Hz audio instead")
            audio48k, out_sr = audio, in_sr
        # keep the output contract intact: write at the returned sample rate
        self._write_float_wav(wav_file, audio48k, out_sr)

        return wav_file, None


if __name__ == "__main__":
    utterance = "Guimarães é uma das mais importantes cidades históricas do país, estando o seu centro histórico inscrito na lista de Património Mundial da UNESCO desde 2001, o que a torna definitivamente num dos maiores centros turísticos da região. As suas ruas e monumentos respiram história e encantam quem a visita."
    #utterance = "Um arco-íris, também popularmente denominado arco-da-velha, é um fenômeno óptico e meteorológico que separa a luz do sol em seu espectro contínuo quando o sol brilha sobre gotículas de água suspensas no ar."

    tts = PhoonnxTTSPlugin()
    tts.get_tts(utterance, "tmiro-pt-PT.wav",
                voice="OpenVoiceOS/phoonnx_pt-PT_miro_tugaphone")
    tts.get_tts(utterance, "tdii-pt-PT.wav",
                voice="OpenVoiceOS/phoonnx_pt-PT_dii_tugaphone")
    tts.get_tts(utterance, "miro-pt-PT.wav",
                voice="OpenVoiceOS/pipertts_pt-PT_miro")
    tts.get_tts(utterance, "dii-pt-PT.wav",
                voice="OpenVoiceOS/pipertts_pt-PT_dii")