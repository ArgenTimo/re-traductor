"""Language names for prompts (TRANSLATION §2.1): Hy-MT2 needs full English names."""

from __future__ import annotations

# Hy-MT2 supported languages (model card "Supported Languages")
HYMT2: dict[str, str] = {
    "zh": "Chinese", "en": "English", "fr": "French", "pt": "Portuguese", "es": "Spanish", "ja": "Japanese",
    "tr": "Turkish", "ru": "Russian", "ar": "Arabic", "ko": "Korean", "th": "Thai", "it": "Italian",
    "de": "German", "vi": "Vietnamese", "ms": "Malay", "id": "Indonesian", "tl": "Filipino", "hi": "Hindi",
    "zh-hant": "Traditional Chinese", "pl": "Polish", "cs": "Czech", "nl": "Dutch", "km": "Khmer",
    "my": "Burmese", "fa": "Persian", "gu": "Gujarati", "ur": "Urdu", "te": "Telugu", "mr": "Marathi",
    "he": "Hebrew", "bn": "Bengali", "ta": "Tamil", "uk": "Ukrainian", "bo": "Tibetan", "kk": "Kazakh",
    "mn": "Mongolian", "ug": "Uyghur", "yue": "Cantonese",
}

# Extra names for Claude backends (any language Claude knows)
OTHER: dict[str, str] = {
    "bg": "Bulgarian", "da": "Danish", "el": "Greek", "et": "Estonian", "fi": "Finnish", "hr": "Croatian",
    "hu": "Hungarian", "lt": "Lithuanian", "lv": "Latvian", "nb": "Norwegian Bokmål", "nn": "Norwegian Nynorsk",
    "no": "Norwegian", "ro": "Romanian", "sk": "Slovak", "sl": "Slovenian", "sv": "Swedish", "sr": "Serbian",
    "be": "Belarusian", "ka": "Georgian", "hy": "Armenian", "az": "Azerbaijani", "uz": "Uzbek", "ca": "Catalan",
    "eu": "Basque", "gl": "Galician", "is": "Icelandic", "ga": "Irish", "sw": "Swahili", "af": "Afrikaans",
}


def _key(code: str) -> str:
    return code.lower()


def name(code: str) -> str:
    k = _key(code)
    if k == "auto":
        return "the speaker's language"
    return HYMT2.get(k) or OTHER.get(k) or HYMT2.get(k.split("-")[0]) or OTHER.get(k.split("-")[0]) or code


def hymt2_supports(code: str) -> bool:
    k = _key(code)
    if k == "auto":
        return True  # Hy-MT2 prompts name only the target language
    return k in HYMT2 or k.split("-")[0] in HYMT2


def short_tag(code: str) -> str:
    """Overlay label tag, e.g. "EN"."""
    return code.split("-")[0].upper()
