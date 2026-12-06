"""Pure-stdlib wake-phrase parsing & slugification helpers (ZERO torch / numpy imports)."""
from __future__ import annotations

import logging
import re
from typing import Sequence
import unicodedata

LOGGER = logging.getLogger("hark")

SUPPORTED_LANGUAGES = ("de", "en", "sv", "fr", "es", "it", "nl", "pl")
LEGACY_LANGUAGES = ("de", "en")
_LANG_TAG = re.compile(r"^[A-Za-z]{2,3}$")
_ALLOWED_PUNCTUATION = set(" -'\u2019.,!?")


def slugify_phrase(phrase: str, language: str) -> str:
    folded = unicodedata.normalize("NFKD", phrase.strip().lower())
    ascii_only = "".join(ch for ch in folded if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_only).strip("_")
    return f"{slug}_{language}" if slug else f"wake_{language}"


def _validate_phrase_text(text: str, spec: str) -> str:
    phrase = " ".join(text.split())
    if not phrase:
        raise ValueError(f"Empty wake phrase in {spec!r}")
    for ch in phrase:
        if ch.isdigit() or ch in _ALLOWED_PUNCTUATION:
            continue
        if ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN"):
            continue
        raise ValueError(
            f"Unsupported character {ch!r} in wake phrase {spec!r}; use Latin-script words"
        )
    if not any(ch.isalpha() for ch in phrase):
        raise ValueError(f"Wake phrase {spec!r} contains no letters")
    return phrase


def parse_phrase_spec(spec: str, default_language: str = "en") -> tuple[str, str]:
    raw = spec.strip()
    if not raw:
        raise ValueError("Empty wake phrase specification")
    if default_language not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language '{default_language}' (supported: {', '.join(SUPPORTED_LANGUAGES)})"
        )
    if ":" in raw:
        text, _, tag = raw.rpartition(":")
        if _LANG_TAG.match(tag.strip()):
            lang = tag.strip().lower()
            if lang not in SUPPORTED_LANGUAGES:
                raise ValueError(
                    f"Unsupported language '{tag.strip()}' in {spec!r}; "
                    f"Hark supports {', '.join(':' + l for l in SUPPORTED_LANGUAGES)}"
                )
            return _validate_phrase_text(text, spec), lang
        tag, _, text = raw.partition(":")
        if tag.strip().lower() in SUPPORTED_LANGUAGES:
            return _validate_phrase_text(text, spec), tag.strip().lower()
    LOGGER.debug('No language tag on wake phrase "%s"; using %s.', raw, default_language)
    return _validate_phrase_text(raw, spec), default_language


def split_phrase_specs(raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        return [part.strip() for part in re.split(r"[;\n]+", raw) if part.strip()]
    items: list[str] = []
    for entry in raw:
        items.extend(part.strip() for part in re.split(r"[;\n]+", str(entry)) if part.strip())
    return items


def parse_phrase_list(raw: str | Sequence[str], default_language: str = "en") -> list[tuple[str, str]]:
    return [parse_phrase_spec(item, default_language=default_language) for item in split_phrase_specs(raw)]
