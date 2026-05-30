"""Tests for phoneme alignment feature (PhonemeAlignment, AudioChunk, TTSVoice.synthesize).

All tests are hermetic — no real ONNX models, no network, no audio files.
The ONNX session is mocked so we can control what the model returns (audio only,
or audio + phoneme-duration tensor), and verify the alignment reconstruction logic.
"""
import unittest
from unittest.mock import MagicMock, patch
from dataclasses import fields

import numpy as np

from phoonnx.config import VoiceConfig, SynthesisConfig, DEFAULT_HOP_LENGTH, PhonemeType
from phoonnx.voice import AudioChunk, PhonemeAlignment, TTSVoice


class _Input:
    """Minimal stand-in for an onnxruntime model input with a .name attribute."""
    def __init__(self, name):
        self.name = name


# ---------------------------------------------------------------------------
# Minimal VoiceConfig / TTSVoice factory
# ---------------------------------------------------------------------------

def _voice_config(**kwargs):
    """Return a minimal VoiceConfig adequate for unit tests."""
    defaults = dict(
        lang_code="en-US",
        sample_rate=22050,
        num_speakers=1,
        phoneme_type=PhonemeType.UNICODE,
        phoneme_id_map={
            "_": 0,   # pad
            "^": 1,   # bos
            "$": 2,   # eos
            "h": 3,
            "e": 4,
            "l": 5,
            "o": 6,
        },
        pad_token="_",
        bos_token="^",
        eos_token="$",
    )
    defaults.update(kwargs)
    cfg = MagicMock(spec=VoiceConfig)
    for k, v in defaults.items():
        setattr(cfg, k, v)
    # noise/scale defaults
    cfg.noise_scale = 0.667
    cfg.length_scale = 1.0
    cfg.noise_w_scale = 0.8
    cfg.hop_length = defaults.get("hop_length", DEFAULT_HOP_LENGTH)
    cfg.enable_phonetic_spellings = False
    cfg.add_diacritics = False
    cfg.tokenizer = MagicMock()
    return cfg


def _fake_audio(n=100):
    return np.linspace(-0.5, 0.5, n, dtype=np.float32)


def _make_voice(session_outputs, phonemize_result=None, tokenize_result=None):
    """Build a TTSVoice whose ONNX session returns session_outputs (list of arrays).

    ``voice.phonemize`` is patched to return ``phonemize_result`` directly so
    tests don't need a real phonemizer backend (and avoid the add_diacritics path).
    """
    session = MagicMock()
    session.get_inputs.return_value = [_Input("input"), _Input("input_lengths")]
    session.run.return_value = session_outputs

    cfg = _voice_config()

    # Tokenizer: maps phoneme → id using cfg.phoneme_id_map
    id_map = cfg.phoneme_id_map
    if phonemize_result is None:
        phonemize_result = [["h", "e", "l", "l", "o"]]
    if tokenize_result is None:
        sentence = phonemize_result[0] if phonemize_result else []
        tokenize_result = [id_map.get(p, 0) for p in sentence]
    cfg.tokenizer.tokenize.return_value = tokenize_result

    voice = TTSVoice.__new__(TTSVoice)
    voice.session = session
    voice.config = cfg
    voice.phonemizer = MagicMock()
    voice.phonetic_spellings = None
    # Patch phonemize at the instance level so we bypass all text-processing paths
    voice.phonemize = MagicMock(return_value=phonemize_result)
    voice.phonemes_to_ids = MagicMock(return_value=tokenize_result)
    return voice


# ---------------------------------------------------------------------------
# PhonemeAlignment dataclass
# ---------------------------------------------------------------------------

class TestPhonemeAlignment(unittest.TestCase):
    def test_fields(self):
        pa = PhonemeAlignment(phoneme="a", num_samples=512)
        self.assertEqual(pa.phoneme, "a")
        self.assertEqual(pa.num_samples, 512)

    def test_is_dataclass(self):
        from dataclasses import is_dataclass
        self.assertTrue(is_dataclass(PhonemeAlignment))

    def test_equality(self):
        self.assertEqual(
            PhonemeAlignment("b", 100),
            PhonemeAlignment("b", 100),
        )
        self.assertNotEqual(
            PhonemeAlignment("b", 100),
            PhonemeAlignment("b", 200),
        )


# ---------------------------------------------------------------------------
# AudioChunk new fields
# ---------------------------------------------------------------------------

class TestAudioChunkFields(unittest.TestCase):
    def _make_chunk(self, phonemes=None, ids=None, id_samples=None, alignments=None):
        return AudioChunk(
            sample_rate=22050,
            sample_width=2,
            sample_channels=1,
            audio_float_array=_fake_audio(),
            phonemes=phonemes or [],
            phoneme_ids=ids or [],
            phoneme_id_samples=id_samples,
            phoneme_alignments=alignments,
        )

    def test_phonemes_and_ids_stored(self):
        chunk = self._make_chunk(phonemes=["h", "i"], ids=[3, 4])
        self.assertEqual(chunk.phonemes, ["h", "i"])
        self.assertEqual(chunk.phoneme_ids, [3, 4])

    def test_optional_fields_default_none(self):
        chunk = self._make_chunk()
        self.assertIsNone(chunk.phoneme_id_samples)
        self.assertIsNone(chunk.phoneme_alignments)

    def test_alignment_objects_stored(self):
        aligns = [PhonemeAlignment("h", 256), PhonemeAlignment("i", 512)]
        chunk = self._make_chunk(alignments=aligns)
        self.assertEqual(len(chunk.phoneme_alignments), 2)
        self.assertEqual(chunk.phoneme_alignments[0].phoneme, "h")

    def test_id_samples_array_stored(self):
        samples = np.array([100, 200, 300], dtype=np.int64)
        chunk = self._make_chunk(id_samples=samples)
        np.testing.assert_array_equal(chunk.phoneme_id_samples, samples)


# ---------------------------------------------------------------------------
# VoiceConfig hop_length
# ---------------------------------------------------------------------------

class TestHopLength(unittest.TestCase):
    def test_default_hop_length_constant(self):
        self.assertEqual(DEFAULT_HOP_LENGTH, 256)

    def test_hop_length_field_default(self):
        cfg = VoiceConfig.__new__(VoiceConfig)
        # Check the class-level default
        hop_field = next(f for f in fields(VoiceConfig) if f.name == "hop_length")
        self.assertEqual(hop_field.default, DEFAULT_HOP_LENGTH)

    def _phoonnx_config(self, **extra):
        """Minimal phoonnx-style config recognised by VoiceConfig.from_dict."""
        cfg = {
            "phoonnx_version": "0.0.1",
            "phoneme_type": "espeak",
            "alphabet": "ipa",
            "audio": {"sample_rate": 22050},
            "inference": {},
            "phoneme_id_map": {"_": [0], "^": [1], "$": [2]},
        }
        cfg.update(extra)
        return cfg

    def test_from_dict_parses_hop_length(self):
        cfg = VoiceConfig.from_dict(self._phoonnx_config(hop_length=512))
        self.assertEqual(cfg.hop_length, 512)

    def test_from_dict_hop_length_default(self):
        cfg = VoiceConfig.from_dict(self._phoonnx_config())
        self.assertEqual(cfg.hop_length, DEFAULT_HOP_LENGTH)


# ---------------------------------------------------------------------------
# phoneme_ids_to_audio — return-value shape
# ---------------------------------------------------------------------------

class TestPhonemeIdsToAudio(unittest.TestCase):
    def _voice(self, n_outputs):
        audio = _fake_audio()
        outputs = [audio[np.newaxis, np.newaxis, :]]
        if n_outputs == 2:
            # duration tensor: one float per phoneme id
            outputs.append(np.ones((1, 5), dtype=np.float32))
        return _make_voice(outputs), audio

    def test_without_alignments_returns_ndarray(self):
        voice, _ = self._voice(1)
        result = voice.phoneme_ids_to_audio([3, 4, 5], include_alignments=False)
        self.assertIsInstance(result, np.ndarray)

    def test_with_alignments_model_no_second_output_returns_tuple_none(self):
        voice, audio = self._voice(1)
        result = voice.phoneme_ids_to_audio([3, 4, 5], include_alignments=True)
        self.assertIsInstance(result, tuple)
        audio_out, samples = result
        self.assertIsInstance(audio_out, np.ndarray)
        self.assertIsNone(samples)

    def test_with_alignments_model_two_outputs_returns_tuple_array(self):
        voice, audio = self._voice(2)
        result = voice.phoneme_ids_to_audio([3, 4, 5, 6, 7], include_alignments=True)
        self.assertIsInstance(result, tuple)
        audio_out, samples = result
        self.assertIsInstance(audio_out, np.ndarray)
        self.assertIsInstance(samples, np.ndarray)
        self.assertEqual(samples.dtype, np.int64)

    def test_hop_length_scales_duration_output(self):
        """Duration output from model is scaled by hop_length."""
        audio = _fake_audio()
        raw_durations = np.array([[2.0, 3.0, 1.0, 4.0, 2.0]], dtype=np.float32)
        voice = _make_voice([audio[np.newaxis, np.newaxis, :], raw_durations])
        voice.config.hop_length = 100
        _, samples = voice.phoneme_ids_to_audio([1, 2, 3, 4, 5], include_alignments=True)
        np.testing.assert_array_equal(samples, np.array([200, 300, 100, 400, 200], dtype=np.int64))


# ---------------------------------------------------------------------------
# synthesize — integration of alignment into AudioChunk
# ---------------------------------------------------------------------------

class TestSynthesizeAlignments(unittest.TestCase):
    def _synth(self, include_alignments, n_outputs=1, phonemes=None, ids=None):
        """Run synthesize() and return list of AudioChunks."""
        audio = _fake_audio()
        outputs = [audio[np.newaxis, np.newaxis, :]]
        if n_outputs == 2:
            n_ids = len(ids) if ids else 5
            outputs.append(np.ones((1, n_ids), dtype=np.float32))

        phoneme_result = phonemes or [["h", "e", "l", "l", "o"]]
        token_ids = ids or [3, 4, 5, 5, 6]
        voice = _make_voice(outputs, phonemize_result=phoneme_result,
                            tokenize_result=token_ids)
        # Make phonemize on the voice call the mock phonemizer correctly
        voice.config.tokenizer.tokenize.return_value = token_ids

        chunks = list(voice.synthesize("hello", include_alignments=include_alignments))
        return chunks

    def test_no_alignments_requested_fields_are_none(self):
        chunks = self._synth(include_alignments=False)
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertIsNone(chunk.phoneme_id_samples)
        self.assertIsNone(chunk.phoneme_alignments)

    def test_no_alignments_requested_phonemes_populated(self):
        chunks = self._synth(include_alignments=False)
        chunk = chunks[0]
        self.assertEqual(chunk.phonemes, ["h", "e", "l", "l", "o"])
        self.assertEqual(chunk.phoneme_ids, [3, 4, 5, 5, 6])

    def test_alignments_model_not_supported_id_samples_none(self):
        chunks = self._synth(include_alignments=True, n_outputs=1)
        chunk = chunks[0]
        self.assertIsNone(chunk.phoneme_id_samples)
        self.assertIsNone(chunk.phoneme_alignments)

    def test_alignments_supported_id_samples_populated(self):
        chunks = self._synth(include_alignments=True, n_outputs=2)
        chunk = chunks[0]
        self.assertIsNotNone(chunk.phoneme_id_samples)

    def test_chunk_sample_rate_from_config(self):
        chunks = self._synth(include_alignments=False)
        self.assertEqual(chunks[0].sample_rate, 22050)

    def test_chunk_sample_width_and_channels(self):
        chunks = self._synth(include_alignments=False)
        chunk = chunks[0]
        self.assertEqual(chunk.sample_width, 2)
        self.assertEqual(chunk.sample_channels, 1)


# ---------------------------------------------------------------------------
# Alignment reconstruction logic
# ---------------------------------------------------------------------------

class TestAlignmentReconstruction(unittest.TestCase):
    """Test the per-phoneme alignment reconstruction in synthesize()."""

    def _synth_with_custom_ids(self, phonemes, phoneme_ids, id_map, duration_values):
        """Run synthesize with fine-grained control over phoneme_id_map and durations."""
        audio = _fake_audio()
        duration_array = np.array([duration_values], dtype=np.float32)
        voice = _make_voice(
            [audio[np.newaxis, np.newaxis, :], duration_array],
            phonemize_result=[phonemes],
            tokenize_result=phoneme_ids,
        )
        voice.config.phoneme_id_map = id_map
        voice.config.hop_length = 1  # 1:1 so samples == raw duration values
        return list(voice.synthesize("x", include_alignments=True))

    def test_alignment_length_mismatch_returns_none(self):
        """If id_samples length != phoneme_ids length, alignments stay None."""
        audio = _fake_audio()
        # 3 duration values but 5 phoneme ids → mismatch
        voice = _make_voice(
            [audio[np.newaxis, np.newaxis, :],
             np.array([[1.0, 2.0, 3.0]], dtype=np.float32)],
            phonemize_result=[["h", "e", "l", "l", "o"]],
            tokenize_result=[3, 4, 5, 5, 6],
        )
        voice.config.hop_length = 1
        chunks = list(voice.synthesize("hello", include_alignments=True))
        self.assertIsNone(chunks[0].phoneme_alignments)

    def test_empty_text_yields_no_chunks(self):
        audio = _fake_audio()
        voice = _make_voice(
            [audio[np.newaxis, np.newaxis, :]],
            phonemize_result=[[]],
            tokenize_result=[],
        )
        chunks = list(voice.synthesize("", include_alignments=True))
        self.assertEqual(chunks, [])

    def test_include_alignments_false_session_called_without_extra_output(self):
        """When include_alignments=False, the model is still called normally."""
        audio = _fake_audio()
        voice = _make_voice([audio[np.newaxis, np.newaxis, :]])
        list(voice.synthesize("hello", include_alignments=False))
        self.assertTrue(voice.session.run.called)


if __name__ == "__main__":
    unittest.main()
