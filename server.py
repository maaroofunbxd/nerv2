"""
Minimal GLiNER NER HTTP service: GET /tag only.

Extracted from entity-extraction (GLiNER work from cc21ee1213fe29eb6196ded722d1433470f248d7 onward).
No Albus, no CRF/distilbert, no Datadog.

Environment:
  GLINER_NER_MODEL_DIR   — explicit ONNX directory (contains config.json). Overrides base+deployment.
  GLINER_NER_BASE_PATH / GLINER_DEPLOYMENT_ID — default layout; image includes empty mount dirs under /models/gliner_ner/v0 (populate via volume or sync).
  GLINER_ENTITY_LABELS   — comma-separated zero-shot labels (default: product_type,modifier per ner repo).
  GLINER_DEFAULT_VERTICAL — fallback string when query preprocesses to empty (default: apparel).
  ENRICHED_PRODUCT_TYPE_PATH — override path to enriched_product_type (default: ner/dict_extractor/lookUpDictionaries/enriched_product_type, same as entity-extraction).
  GLINER_ONNX_PROVIDERS — comma-separated ONNX Runtime providers (default: CUDAExecutionProvider,CPUExecutionProvider).
  GLINER_PRELOAD_MODEL — if true, load ONNX at process start (recommended with gunicorn).
"""

from __future__ import annotations

import datetime
import logging
import os

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse

from gliner2_onnx.exceptions import ConfigurationError, ModelNotFoundError

from ner.gliner_ner.gliner_model import DEFAULT_ENTITY_LABELS, GLiNERNER
from ner.utils.text_processing import clean_text_minimal
from ner.utils.understandings import get_understandings

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
logger = logging.getLogger("nerv2.server")

app = FastAPI()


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
        return list(DEFAULT_ENTITY_LABELS)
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

if os.environ.get("GLINER_PRELOAD_MODEL", "true").lower() in ("1", "true", "yes"):
    logger.info(
        "Preloading GLiNER ONNX model at startup (model_dir=%s, GLINER_ONNX_PROVIDERS=%s)",
        _model_dir(),
        os.environ.get("GLINER_ONNX_PROVIDERS", "CUDAExecutionProvider,CPUExecutionProvider"),
    )
    preload_sec = NER.preload()
    logger.info("GLiNER ONNX preload complete in %.2fs", preload_sec)


@app.get("/tag")
def tag_query(q: str = Query(default="")):
    start = datetime.datetime.now()

    default_vertical = os.environ.get("GLINER_DEFAULT_VERTICAL", "apparel")
    clean_q = clean_text_minimal(q) or default_vertical

    try:
        tagged_tuples = NER.predict(clean_q, entity_labels=_ENTITY_LABELS, clean_text=False)
    except (ConfigurationError, ModelNotFoundError) as e:
        logger.warning("GLiNER model unavailable: %s", e)
        return JSONResponse({"error": str(e)}, status_code=503)

    understandings = get_understandings(tagged_tuples)
    elapsed_ms = int((datetime.datetime.now() - start).total_seconds() * 1000)

    return {
        "data": {
            "query": q,
            "stemmedQuery": clean_q,
            "tags": understandings,
        },
        "diagnostics": {"executionTime": elapsed_ms},
    }


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
