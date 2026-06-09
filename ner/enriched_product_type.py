"""Shared enriched_product_type fast-path (WordNet canonical key lookup)."""

from __future__ import annotations

import logging
import os

from ner.utils.text_processing import lemmatize_text_wordnet

logger = logging.getLogger(__name__)

_DEFAULT_ENRICHED_REL = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "dict_extractor",
    "lookUpDictionaries",
    "enriched_product_type",
)


def enriched_product_type_path() -> str:
    return os.environ.get("ENRICHED_PRODUCT_TYPE_PATH", _DEFAULT_ENRICHED_REL)


def load_enriched_product_type_map(path: str | None = None) -> dict[str, str]:
    """Map canonical key -> first original line from the enriched_product_type file."""
    lookup_path = path or enriched_product_type_path()
    if not os.path.isfile(lookup_path):
        logger.warning("enriched_product_type lookup file not found at %s", lookup_path)
        return {}

    out: dict[str, str] = {}
    with open(lookup_path, encoding="utf-8") as handle:
        for line in handle:
            entry = line.strip()
            if not entry:
                continue
            key = lemmatize_text_wordnet(entry).replace(" ", "")
            if key not in out:
                out[key] = entry
    return out


def lookup_original(text: str, enriched_map: dict[str, str]) -> str | None:
    if not text:
        return None
    key = lemmatize_text_wordnet(text).replace(" ", "")
    return enriched_map.get(key)
