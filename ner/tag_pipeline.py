"""Shared /tag response building: stemming, enriched lookup, BIO tuples, understandings."""

from __future__ import annotations

import logging
import os
from typing import Any

from ner.enriched_product_type import load_enriched_product_type_map, lookup_original
from ner.utils.text_processing import clean_text_minimal
from ner.utils.understandings import get_understandings

logger = logging.getLogger(__name__)

_ENRICHED_MAPS: dict[str, dict[str, str]] = {}


def ensure_nltk() -> None:
    import nltk

    checks = [
        ("punkt", lambda: nltk.data.find("tokenizers/punkt")),
        ("punkt_tab", lambda: nltk.data.find("tokenizers/punkt_tab")),
        ("wordnet", lambda: nltk.data.find("corpora/wordnet")),
        ("omw-1.4", lambda: nltk.data.find("corpora/omw-1.4")),
    ]
    for name, finder in checks:
        try:
            finder()
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as err:
                logger.warning("NLTK resource %s may be missing: %s", name, err)


def enriched_map(site_key: str) -> dict[str, str]:
    if site_key not in _ENRICHED_MAPS:
        loaded = load_enriched_product_type_map(site_key)
        _ENRICHED_MAPS[site_key] = loaded
        logger.info("Loaded %d product_type lookup keys for site %s", len(loaded), site_key)
    return _ENRICHED_MAPS[site_key]


def stem_query(q: str) -> str:
    default_vertical = os.environ.get("GLINER_DEFAULT_VERTICAL", "apparel")
    return clean_text_minimal(q) or default_vertical


def enriched_bio_tuples(text: str, site_key: str) -> list[tuple[str, str, float]] | None:
    """Fast-path BIO tuples when query matches the site product_type lookup dict."""
    original = lookup_original(text, enriched_map(site_key))
    if original is None:
        return None
    tokens = original.split()
    if not tokens:
        return None
    tuples: list[tuple[str, str, float]] = []
    for idx, token in enumerate(tokens):
        prefix = "B" if idx == 0 else "I"
        tuples.append((token, f"{prefix}-PRODUCT_TYPE", 1.0))
    return tuples


def flat_entities_to_bio_tuples(text: str, entities: list[Any]) -> list[tuple[str, str, float]]:
    """Convert phrase-level NER entities into token BIO tuples for get_understandings."""
    tokens = text.split()
    if not tokens:
        return []

    best_score = [-1.0] * len(tokens)
    best_label: list[str | None] = [None] * len(tokens)

    for ent in entities:
        if isinstance(ent, dict):
            ent_text = str(ent.get("text", ""))
            ent_label = str(ent.get("label", "")).upper()
            ent_score = float(ent.get("score", ent.get("confidence", 1.0)))
        else:
            ent_text = str(getattr(ent, "text", ""))
            ent_label = str(getattr(ent, "label", "")).upper()
            ent_score = float(getattr(ent, "score", 1.0))

        ent_tokens = ent_text.split()
        if not ent_tokens:
            continue

        for start in range(len(tokens) - len(ent_tokens) + 1):
            if tokens[start : start + len(ent_tokens)] != ent_tokens:
                continue
            for offset in range(len(ent_tokens)):
                idx = start + offset
                if ent_score >= best_score[idx]:
                    best_score[idx] = ent_score
                    best_label[idx] = ent_label
            break

    result: list[tuple[str, str, float]] = []
    prev_label: str | None = None
    for idx, token in enumerate(tokens):
        label = best_label[idx]
        if label is None:
            result.append((token, "OTHER", -1.0))
            prev_label = None
            continue
        is_begin = idx == 0 or label != prev_label
        prefix = "B" if is_begin else "I"
        result.append((token, f"{prefix}-{label}", best_score[idx]))
        prev_label = label
    return result


def tags_from_entities(text: str, entities: list[Any], site_key: str) -> list[dict[str, object]]:
    bio = enriched_bio_tuples(text, site_key)
    if bio is None:
        bio = flat_entities_to_bio_tuples(text, entities)
    return get_understandings(bio)


def build_tag_payload(
    q: str,
    stemmed_query: str,
    entities: list[Any],
    diagnostics: dict[str, object],
    site_key: str,
) -> dict[str, object]:
    return {
        "data": {
            "query": q,
            "stemmedQuery": stemmed_query,
            "tags": tags_from_entities(stemmed_query, entities, site_key),
        },
        "diagnostics": diagnostics,
    }
