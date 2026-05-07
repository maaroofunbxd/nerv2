"""
Minimal GLiNER NER HTTP service: GET /tag only.

Extracted from entity-extraction (GLiNER work from cc21ee1213fe29eb6196ded722d1433470f248d7 onward).
No Albus, no CRF/distilbert, no Datadog.

Environment:
  GLINER_NER_MODEL_DIR   — directory containing ONNX model files (required at runtime).
                           If unset: GLINER_NER_BASE_PATH/GLINER_DEPLOYMENT_ID (defaults match worker layout).
  GLINER_ENTITY_LABELS   — comma-separated zero-shot labels (e.g. product_type,brand,color).
  GLINER_DEFAULT_VERTICAL — fallback string when query preprocesses to empty (default: apparel).
  ENRICHED_PRODUCT_TYPE_PATH — optional synonym file for product_type fast-path (see ner/data/).
"""

from __future__ import annotations

import datetime
import logging
import os

from flask import Flask, jsonify, request

from gliner2_onnx.exceptions import ConfigurationError

from ner.gliner_ner.gliner_model import GLiNERNER
from ner.utils.text_processing import clean_text_minimal
from ner.utils.understandings import get_understandings

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("nerv2.server")

app = Flask(__name__)


def _model_dir() -> str:
    explicit = os.environ.get("GLINER_NER_MODEL_DIR")
    if explicit:
        return explicit.rstrip("/") + "/"
    base = os.environ.get("GLINER_NER_BASE_PATH", "/home/worker/NER/gliner_ner").rstrip("/")
    dep = os.environ.get("GLINER_DEPLOYMENT_ID", "v0").strip("/")
    return f"{base}/{dep}/"


def _entity_labels() -> list[str]:
    raw = os.environ.get("GLINER_ENTITY_LABELS", "").strip()
    if not raw:
        return [
            "product_type",
            "brand",
            "color",
            "gender",
            "material",
            "pattern",
            "size",
        ]
    return [x.strip().lower() for x in raw.split(",") if x.strip()]


def _ensure_nltk() -> None:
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
            except Exception as e:
                logger.warning("NLTK resource %s may be missing: %s", name, e)


_ensure_nltk()
NER = GLiNERNER(_model_dir())
_ENTITY_LABELS = _entity_labels()


@app.route("/tag", methods=["GET"])
def tag_query():
    start = datetime.datetime.now()
    query = request.args.get("q") or ""
    model = (request.args.get("model") or "").strip().lower()
    if model and model != "gliner_ner":
        return jsonify({"error": "Only model=gliner_ner is supported."}), 400

    default_vertical = os.environ.get("GLINER_DEFAULT_VERTICAL", "apparel")
    clean_q = clean_text_minimal(query) or default_vertical

    try:
        tagged_tuples = NER.predict(clean_q, entity_labels=_ENTITY_LABELS, clean_text=False)
    except ConfigurationError as e:
        logger.warning("GLiNER configuration error: %s", e)
        return jsonify({"error": str(e)}), 503
    understandings = get_understandings(tagged_tuples)

    elapsed_ms = int((datetime.datetime.now() - start).total_seconds() * 1000)
    return jsonify(
        {
            "query": query,
            "stemmedQuery": clean_q,
            "bestUnderstandings": understandings,
            "fieldMapping": None,
            "msTaken": elapsed_ms,
        }
    )


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, threaded=True)


if __name__ == "__main__":
    main()
