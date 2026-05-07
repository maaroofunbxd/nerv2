"""Minimal text helpers for GLiNER (ported from entity-extraction ner/utils/textProcessing.py)."""

from __future__ import annotations

import re

import nltk
from nltk import word_tokenize
from nltk.stem.wordnet import WordNetLemmatizer

STEM_EXCLUDES = [
    "legging",
    "jegging",
    "wedding",
    "drawstring",
    "batwing",
    "shorts",
    "glasses",
    "earring",
    "sparkly",
    "beaded",
    "rose",
    "end",
]

lmtzr = WordNetLemmatizer()
try:
    lmtzr.lemmatize("roots")
except Exception:
    pass


def remove_special_characters(text: str, remove_digits: bool = False) -> str:
    special_char_pattern = re.compile(r"([{.(-)!}])")
    text = special_char_pattern.sub(" \\1 ", text)

    pattern = r"[^a-zA-z0-9\s]" if not remove_digits else r"[^a-zA-z\s]"
    text = re.sub(pattern, " ", text)
    text = re.sub(r"\\{1,}", "", text)
    text = text.replace("\n", "")
    return text


def lemmatize_text_wordnet(text: str, stem_excludes: list[str] | None = None) -> str:
    stem_excludes = stem_excludes or STEM_EXCLUDES
    try:
        text = " ".join(
            [
                lmtzr.lemmatize(word) if word not in stem_excludes else word
                for word in word_tokenize(text)
            ]
        )
    except Exception as e:
        print(f"could not lemmatize query : {text} with error: {e}")
    return text


def clean_text_minimal(text: str, remove_digits: bool = False) -> str:
    """
    Minimal cleaner for zero-shot NER: lowercase, special-char removal, collapse spaces.
    Ported as cleanTextMinimal from entity-extraction.
    """
    if not text:
        return ""
    text = text.lower().strip()
    text = remove_special_characters(text, remove_digits).strip()
    text = re.sub(r" +", " ", text).strip()
    return text
