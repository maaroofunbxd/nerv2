"""Shared product_type fast-path lookup (WordNet canonical key lookup)."""

from __future__ import annotations

import logging
import os

from ner.utils.text_processing import lemmatize_text_wordnet

logger = logging.getLogger(__name__)

_DEFAULT_DATA_DIR = "/app/data"


def product_type_lookup_path(site_key: str) -> str:
    """Per-site product_type dict on the PVC: /app/data/gliner/{site_key}/data/processed/product_type."""
    data_dir = os.environ.get("GLINER_DATA_DIR", _DEFAULT_DATA_DIR)
    return os.path.join(data_dir, "gliner", site_key, "data", "processed", "product_type")


def load_enriched_product_type_map(site_key: str, path: str | None = None) -> dict[str, str]:
    """Map canonical key -> first original line from the site product_type lookup file."""
    lookup_path = path or product_type_lookup_path(site_key)
    if not os.path.isfile(lookup_path):
        logger.warning("product_type lookup file not found at %s", lookup_path)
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
