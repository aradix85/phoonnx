"""Tests for the alphacep vosk-tts Russian voice support (phonemizer + config)."""
import os
import tempfile

import pytest

from phoonnx.config import VoiceConfig, Engine, Alphabet, PhonemeType, get_phonemizer
from phoonnx.phonemizers.ru import VoskPhonemizer
from phoonnx.thirdparty.vosk_g2p import convert, load_dictionary


# A minimal vosk phoneme inventory (piper-shaped: id is a 1-element list).
# Order/ids only need to be internally consistent for the tests.
_VOSK_PHONES = [
    "_", "^", "$", " ", ",", ".", "-",
    "a0", "a1", "e0", "e1", "i0", "i1", "o0", "o1", "u0", "u1", "y0", "y1",
    "b", "bj", "c", "ch", "d", "dj", "f", "g", "h", "j", "k", "l", "lj",
    "m", "mj", "n", "nj", "p", "r", "rj", "s", "sch", "sh", "sj", "t", "tj",
    "v", "vj", "z", "zh",
]


def _vosk_config():
    return {
        "audio": {"sample_rate": 22050},
        "espeak": {"voice": "ru"},
        "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
        "num_speakers": 1,
        "phoneme_id_map": {p: [i] for i, p in enumerate(_VOSK_PHONES)},
    }


# --------------------------------------------------------------------------- #
# config detection / construction
# --------------------------------------------------------------------------- #
def test_is_vosk_detects_inventory():
    assert VoiceConfig.is_vosk(_vosk_config()) is True


def test_is_vosk_rejects_non_vosk():
    # piper espeak config: no a0/sch markers
    assert VoiceConfig.is_vosk({"phoneme_id_map": {"a": [0], "b": [1]}}) is False
    # explicit non-vosk engine wins over shape sniffing
    cfg = _vosk_config()
    cfg["engine"] = "piper"
    assert VoiceConfig.is_vosk(cfg) is False


def test_from_dict_builds_vosk_voice():
    cfg = VoiceConfig.from_dict(_vosk_config())
    assert cfg.engine == Engine.VOSK
    assert cfg.phoneme_type == PhonemeType.VOSK
    assert cfg.alphabet == Alphabet.VOSK
    assert cfg.sample_rate == 22050
    # tokenizer must not greedily fold neighbouring single-char tokens
    assert cfg.tokenizer.fold_compounds is False


def test_get_phonemizer_returns_vosk():
    ph = get_phonemizer(PhonemeType.VOSK, Alphabet.VOSK)
    assert isinstance(ph, VoskPhonemizer)


# --------------------------------------------------------------------------- #
# rule-based g2p
# --------------------------------------------------------------------------- #
def test_convert_stress_and_palatalization():
    # '+' before a vowel marks stress (a1 vs a0); soft vowels palatalise
    assert convert("прив+ет") == "p rj i0 vj e1 t"


def test_convert_consonant_clusters_not_merged():
    # 'сходить' -> s h ...  (NOT 'sh'); 'счастье' -> s ch ... (NOT 'sch')
    assert convert("сходить").split()[:2] == ["s", "h"]
    assert convert("сч+астье").split()[:2] == ["s", "ch"]


# --------------------------------------------------------------------------- #
# phonemizer output
# --------------------------------------------------------------------------- #
def test_phonemizer_keeps_punctuation_and_spaces():
    ph = VoskPhonemizer()
    chunks = ph.phonemize("привет, мир", "ru-RU")
    flat = [t for c in chunks for t in c]
    assert "," in flat and " " in flat
    # no BOS/EOS/blank emitted by the phonemizer
    assert "^" not in flat and "$" not in flat and "_" not in flat


def test_phonemizer_unknown_lang_raises():
    with pytest.raises(ValueError):
        VoskPhonemizer().phonemize("hello", "en-US")


# --------------------------------------------------------------------------- #
# tokenizer parity: phoonnx must reproduce vosk's id stream exactly
# --------------------------------------------------------------------------- #
def _vosk_reference_ids(tokens, char2idx):
    """Replicate vosk_tts g2p_noembed: ^ 0 p 0 p ... 0 $ (blank id 0)."""
    phones = ["^"] + tokens + ["$"]
    ids = [char2idx[phones[0]]]
    for p in phones[1:]:
        ids += [0, char2idx[p]]
    return ids


def test_tokenizer_matches_vosk_id_stream():
    cfg = VoiceConfig.from_dict(_vosk_config())
    char2idx = {p: i for i, p in enumerate(_VOSK_PHONES)}
    # the cluster case that compound-folding would corrupt
    tokens = ["s", "h", "o0", "dj", "i1", "tj", " ", "s", "ch", "a1"]
    expected = _vosk_reference_ids(tokens, char2idx)
    assert cfg.tokenizer.tokenize(tokens) == expected
    # explicitly: 's' 'h' did not collapse into the 'sh' id
    assert char2idx["sh"] not in cfg.tokenizer.tokenize(tokens)


def test_fold_compounds_flag_changes_behaviour():
    # guard: with folding on (default), adjacent s+h WOULD merge to 'sh'
    cfg = _vosk_config()
    from phoonnx.tokenizer import TTSTokenizer
    folding = TTSTokenizer.from_piper_config(cfg)  # fold_compounds defaults True
    assert folding.fold_compounds is True
    char2idx = {p: i for i, p in enumerate(_VOSK_PHONES)}
    assert char2idx["sh"] in folding.tokenize(["s", "h"])


# --------------------------------------------------------------------------- #
# dictionary loader (both on-disk formats)
# --------------------------------------------------------------------------- #
def test_load_dictionary_both_formats():
    with tempfile.TemporaryDirectory() as d:
        old = os.path.join(d, "old")
        with open(old, "w", encoding="utf-8") as f:
            f.write("привет p rj i0 vj e1 t\n")
        assert load_dictionary(old)["привет"] == ["p", "rj", "i0", "vj", "e1", "t"]

        new = os.path.join(d, "new")
        with open(new, "w", encoding="utf-8") as f:
            f.write("мир 0.3 mj i0 r\n")
            f.write("мир 0.9 mj i1 r\n")  # higher prob wins
        assert load_dictionary(new)["мир"] == ["mj", "i1", "r"]


def test_load_dictionary_missing_path():
    assert load_dictionary(None) == {}
    assert load_dictionary("/no/such/file") == {}
