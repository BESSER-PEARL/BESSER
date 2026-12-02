"""The languages personalization can target, in one place.

The editor offers the same names (``PERSONALIZATION_OPTIONS.language`` in the Web Modeling
Editor). Everything on this side that lists, validates or translates a language reads this table,
so a language added here is accepted, recommended, translated and applied to GUI text alike.
"""

# Language name as the editor sends it -> ISO 639-1 code.
PERSONALIZATION_LANGUAGE_CODES: dict[str, str] = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "portuguese": "pt",
    "luxembourgish": "lb",
    "italian": "it",
}

# ``original`` keeps the language as authored.
PERSONALIZATION_LANGUAGES: tuple[str, ...] = ("original", *PERSONALIZATION_LANGUAGE_CODES)
