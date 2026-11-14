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
    "hu": "Hungarian", "lt": "Lithuanian", "lv": "Latvian", "nb": "Norwegian Bokmal", "nn": "Norwegian Nynorsk",
    "no": "Norwegian", "ro": "Romanian", "sk": "Slovak", "sl": "Slovenian", "sv": "Swedish", "sr": "Serbian",
    "be": "Belarusian", "ka": "Georgian", "hy": "Armenian", "az": "Azerbaijani", "uz": "Uzbek", "ca": "Catalan",
    "eu": "Basque", "gl": "Galician", "is": "Icelandic", "ga": "Irish", "sw": "Swahili", "af": "Afrikaans",
}


# Regional variants named in prompts (the model writes that variety: "vos", local words)
REGIONAL: dict[str, str] = {
    "es-ar": "Spanish (Argentina, Rioplatense)", "es-mx": "Spanish (Mexico)", "es-es": "Spanish (Spain)",
    "pt-br": "Portuguese (Brazil)", "pt-pt": "Portuguese (Portugal)", "en-us": "English (US)",
    "en-gb": "English (UK)", "fr-ca": "French (Canada)",
}


def _key(code: str) -> str:
    return code.lower()


def name(code: str) -> str:
    k = _key(code)
    if k == "auto":
        return "the speaker's language"
    base = k.split("-")[0]
    return REGIONAL.get(k) or HYMT2.get(k) or OTHER.get(k) or HYMT2.get(base) or OTHER.get(base) or code


def hymt2_name(code: str) -> str:
    """Hy-MT2 was trained on its own list of names: a regional variant is named as its language."""
    k = _key(code)
    return HYMT2.get(k) or name(k.split("-")[0])


def hymt2_supports(code: str) -> bool:
    k = _key(code)
    if k == "auto":
        return True  # Hy-MT2 prompts name only the target language
    return k in HYMT2 or k.split("-")[0] in HYMT2


def same(src: str, dst: str) -> bool:
    """Speech already in the reader's language (a regional variant counts as the same language)."""
    return src != "auto" and src.split("-")[0].lower() == dst.split("-")[0].lower()


def short_tag(code: str) -> str:
    """Overlay label tag, e.g. "EN"."""
    return code.split("-")[0].upper()
