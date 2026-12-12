"""Optional Nepali-to-English text translation."""

from __future__ import annotations

import os
import re
from typing import Callable

DEVANAGARI = re.compile(r"[\u0900-\u097f]")
NEPALI_TEXT = re.compile(r"[^\W\d_]+(?:[^\W\d_]*[ \t]*[^\W\d_]*)*", re.UNICODE)
PROTECTED = re.compile(
    r"(?<!\w)(?:NPR|Rs\.?|रु\.?|USD|\$|€|£|¥|[+\-]?[०-९\d]+(?:[,./:][०-९\d]+)*(?:[.%])?)",
    re.IGNORECASE,
)


def contains_nepali(text: str) -> bool:
    return bool(DEVANAGARI.search(text or ""))


class _ArgosTranslator:
    def __init__(self) -> None:
        import argostranslate.package
        import argostranslate.translate

        installed = argostranslate.translate.get_installed_languages()
        source = next((lang for lang in installed if lang.code in ("ne", "nep")), None)
        target = next((lang for lang in installed if lang.code == "en"), None)
        if source is None or target is None:
            raise RuntimeError(
                "Argos Nepali-English package is not installed. "
                "Install it with `argospm install translate-ne_en`."
            )
        self._translation = source.get_translation_from(target)

    def translate(self, text: str) -> str:
        return self._translation.translate(text)


def make_translator(enabled: bool | None = None) -> Callable[[str], str]:
    """Create a lazy Nepali-to-English translator.

    Set NEPSE_TRANSLATOR=argos (default), marian, libre, or none.
    Numbers, currency symbols, and punctuation are kept unchanged.
    """
    if enabled is False:
        return lambda text: text

    backend = (os.environ.get("NEPSE_TRANSLATOR") or "argos").strip().lower()
    if backend in ("", "none", "off", "false"):
        return lambda text: text

    if backend == "argos":
        try:
            translator = _ArgosTranslator()
            return lambda text: translate_preserving_numbers(text, translator.translate)
        except (ImportError, RuntimeError):
            return lambda text: text

    if backend == "marian":
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            model_name = os.environ.get("NEPSE_MARIAN_MODEL") or "facebook/nllb-200-distilled-600M"
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

            def translate(text: str) -> str:
                inputs = tokenizer(text, return_tensors="pt")
                forced = None
                if hasattr(tokenizer, "convert_tokens_to_ids"):
                    forced = tokenizer.convert_tokens_to_ids("eng_Latn")
                output = model.generate(**inputs, forced_bos_token_id=forced, max_new_tokens=512)
                return tokenizer.decode(output[0], skip_special_tokens=True)

            return lambda text: translate_preserving_numbers(text, translate)
        except Exception:
            return lambda text: text

    if backend == "libre":
        try:
            from deep_translator import LibreTranslateTranslator

            url = os.environ.get("NEPSE_LIBRE_URL") or "https://libretranslate.com"
            translator = LibreTranslateTranslator(source="ne", target="en", base_url=url)
            return lambda text: translate_preserving_numbers(text, translator.translate)
        except Exception:
            return lambda text: text

    return lambda text: text


def translate_preserving_numbers(text: str, translate: Callable[[str], str]) -> str:
    """Translate only Nepali prose while retaining numbers and financial symbols."""
    if not text or not contains_nepali(text):
        return text

    placeholders: dict[str, str] = {}

    def protect(match: re.Match[str]) -> str:
        key = f"@@NEPSE_PROTECTED_{len(placeholders)}@@"
        placeholders[key] = match.group(0)
        return key

    protected = PROTECTED.sub(protect, text)
    translated = translate(protected)
    if not translated:
        translated = protected
    for key, value in placeholders.items():
        translated = translated.replace(key, value)
    return translated
