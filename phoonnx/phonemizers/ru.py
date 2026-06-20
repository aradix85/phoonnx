import os
import re
from typing import List, Optional

from quebra_frases import sentence_tokenize

from phoonnx.config import Alphabet
from phoonnx.phonemizers.base import BasePhonemizer, PhonemizedChunks
from phoonnx.thirdparty.vosk_g2p import convert, load_dictionary
from phoonnx.util import normalize


class VoskPhonemizer(BasePhonemizer):
    """
    Russian phonemizer for the Vosk-TTS voices (alphacep).

    It reproduces ``vosk_tts``'s grapheme-to-phoneme exactly: each word is
    looked up in the shipped pronunciation ``dictionary`` (word -> phonemes),
    falling back to the rule-based :func:`convert` for out-of-dictionary words.
    Spaces and punctuation are kept as their own tokens (Vosk feeds them to the
    model as short/long pauses); the BOS ``^`` / EOS ``$`` markers and the
    inter-phoneme blanks are added by the tokenizer, so they are *not* emitted
    here.

    The output is the Vosk phoneme inventory (``a0``, ``bj``, ``sch`` …), not
    IPA, so the voice's ``alphabet`` is :attr:`Alphabet.VOSK`. The dictionary is
    optional: without it the rules alone still produce usable Russian (only the
    curated stress/exceptions are lost).

    Args:
        model (Optional[str]): path to the voice's ``dictionary`` file. When
            absent or missing, only the rule-based fallback is used.
    """

    # Matches the per-character split used by vosk_tts: spaces and punctuation
    # are captured so they survive as standalone pause tokens.
    _SPLIT = re.compile(r'([,.?!;:"() ])')

    def __init__(self, model: Optional[str] = None,
                 alphabet: Alphabet = Alphabet.VOSK):
        self._dict_path = model
        self._dictionary = None  # lazy: dictionaries are large (~2M entries)
        super().__init__(alphabet)

    @property
    def dictionary(self) -> dict:
        if self._dictionary is None:
            self._dictionary = load_dictionary(self._dict_path)
        return self._dictionary

    @classmethod
    def get_lang(cls, target_lang: str) -> str:
        return cls.match_lang(target_lang, ["ru-RU"])

    def _g2p_tokens(self, text: str) -> List[str]:
        """Word/punctuation stream -> Vosk phoneme tokens (no BOS/EOS/blanks)."""
        tokens: List[str] = []
        for word in self._SPLIT.split(text.lower()):
            if word == "":
                continue
            if self._SPLIT.match(word) or word == "-":
                # space or punctuation: kept verbatim as a pause token
                tokens.append(word)
            elif word in self.dictionary:
                tokens.extend(self.dictionary[word])
            else:
                tokens.extend(convert(word).split())
        return tokens

    def phonemize(self, text: str, lang: str) -> PhonemizedChunks:
        """
        Phonemize Russian text into per-sentence lists of Vosk phoneme tokens.

        Punctuation is preserved (it drives pausing); each sentence becomes one
        synthesis chunk.
        """
        self.get_lang(lang)
        if not text:
            return [[]]
        text = normalize(text, lang)
        text = text.replace("—", "-")
        results: PhonemizedChunks = []
        for sentence in sentence_tokenize(text):
            tokens = self._g2p_tokens(sentence)
            if tokens:
                results.append(tokens)
        return results or [[]]

    def phonemize_to_list(self, text: str, lang: str) -> List[str]:
        return self._g2p_tokens(text.lower())

    def phonemize_string(self, text: str, lang: str) -> str:
        return " ".join(self._g2p_tokens(text.lower()))
