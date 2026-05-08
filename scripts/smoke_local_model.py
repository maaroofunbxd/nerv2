#!/usr/bin/env python3
"""
Local GLiNER smoke test (adapted from entity-extraction scripts/test_glinner.py).

Layout: GLINER_NER_BASE_PATH / GLINER_DEPLOYMENT_ID / (config.json, ...)

  uv run python scripts/smoke_local_model.py
  uv run python scripts/smoke_local_model.py --model-dir /path/to/v0 --query "red shirt"
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ner.gliner_ner.gliner_model import GLiNERNER  # noqa: E402
from ner.utils.understandings import get_understandings  # noqa: E402

GLINER_NER_BASE_PATH = os.environ.get(
    "GLINER_NER_BASE_PATH", "/home/worker/NER/gliner_ner"
)
DEFAULT_DEPLOYMENT_ID = os.environ.get("GLINER_DEPLOYMENT_ID", "v0")

DEFAULT_QUERIES = ["mango icecream", "red running shoes"]
DEFAULT_LABELS = "product_type,brand,color,size,material"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smoke test GLiNER ONNX (nerv2 repo).")
    p.add_argument(
        "--model-dir",
        default=str(Path(GLINER_NER_BASE_PATH) / DEFAULT_DEPLOYMENT_ID),
        help="Directory with ONNX artifacts (contains config.json).",
    )
    p.add_argument(
        "--labels",
        default=DEFAULT_LABELS,
        help="Comma-separated entity labels for extract_entities.",
    )
    p.add_argument(
        "--query",
        action="append",
        dest="queries",
        help="Query (repeatable). Defaults to built-in samples.",
    )
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("smoke_local_model")

    args = parse_args()
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        log.error("Model directory missing: %s", model_dir)
        return 1

    labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    queries = args.queries or DEFAULT_QUERIES

    log.info("Model dir: %s", model_dir)
    log.info("Labels: %s", labels)

    t0 = time.monotonic()
    ner = GLiNERNER(str(model_dir))
    log.info("Loaded wrapper in %.2fs", time.monotonic() - t0)

    for i, query in enumerate(queries, start=1):
        log.info("--- Query %d: %r ---", i, query)
        bio = ner.predict(query, entity_labels=labels, clean_text=False)
        log.info("BIO tuples: %s", bio)
        tags = get_understandings(bio)
        log.info("Structured tags: %s", tags)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
